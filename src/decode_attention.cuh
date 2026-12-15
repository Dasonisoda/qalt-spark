#pragma once
#include <algorithm>
#include "platform.hpp"

namespace tc {

inline int sparkAttnSMs(){
    static const int sms=[]{
        int dev=0,n=0;
        if(cudaGetDevice(&dev)==cudaSuccess &&
           cudaDeviceGetAttribute(&n,cudaDevAttrMultiProcessorCount,dev)==cudaSuccess && n>0)
            return n;
        return 48;
    }();
    return sms;
}

__device__ __forceinline__ float4 sum32x4(float a,float b,float c,float d){
    #pragma unroll
    for(int s=16;s;s>>=1){
        a+=__shfl_down_sync(0xffffffff,a,s);
        b+=__shfl_down_sync(0xffffffff,b,s);
        c+=__shfl_down_sync(0xffffffff,c,s);
        d+=__shfl_down_sync(0xffffffff,d,s);
    }
    return make_float4(a,b,c,d);
}

__device__ __forceinline__ void unpackPairKV(
    AttentionScratch* __restrict__ a,const Timeline* __restrict__ kv,
    int pos,int l,int src,int n,bool useSelected,int r,int col,float* __restrict__ sRow){
    float2 v;
    if(l>=L){
        const FP8Row& row=kv->ring[l][(pos+5-n+r)%RING_CAP];
        unsigned short pair=__ldg(reinterpret_cast<const unsigned short*>(&row.x[2*col]));
        float sc=__ldg(&row.scale[col>>4]);
        v=make_float2(unpack8(uint8_t(pair&0xffu))*sc,unpack8(uint8_t(pair>>8))*sc);
    }else if(r<n){
        const FP8Row& row=kv->ring[l][((pos/W)*W+r-(r>pos%W?W:0))%RING_CAP];
        unsigned short pair=__ldg(reinterpret_cast<const unsigned short*>(&row.x[2*col]));
        float sc=__ldg(&row.scale[col>>4]);
        v=make_float2(unpack8(uint8_t(pair&0xffu))*sc,unpack8(uint8_t(pair>>8))*sc);
    }else{
        int idx=useSelected?__ldg(&kv->selected[pos%CHUNK][r-n]):(r-n);
        const NVRow& row=kv->banks.longkv[src][idx];
        float2 z=unpack4(__ldg(&row.x[col]));
        float sc=unpack8(__ldg(&row.scale[col>>3]));
        v=make_float2(z.x*sc,z.y*sc);
    }
    *reinterpret_cast<float2*>(&sRow[2*col])=v;
    *reinterpret_cast<float2*>(&a->rows[r][2*col])=v;
}

// Fused unpack + multi-head/multi-row exact score.
// 512 threads (16 warps, 4 heads/warp) keep all 64 query heads in registers,
// unpack each KV row once into shared memory + AttentionScratch::rows, and
// compute 4x4 interleaved FMA dots in the exact original lane/sum32 order.
template<bool MultiRow>
__global__ __launch_bounds__(512,1)
void unpackScoreKV(const State* __restrict__ t,AttentionScratch* __restrict__ a,
                   const Timeline* __restrict__ kv,int pos,int l,int src,int n,int count){
    static_assert(HD==512&&(W+TOP)%4==0);
    if constexpr(MultiRow){
        t+=blockIdx.z;a+=blockIdx.z;pos+=blockIdx.z;
        n=min(W,pos+1);
        count=visibleRows(pos,l);
    }
    const int numQuads=(count+3)>>2;
    const int qStart=(int(blockIdx.x)*numQuads)/int(gridDim.x);
    const int qEnd=((int(blockIdx.x)+1)*numQuads)/int(gridDim.x);
    const int rStart=qStart<<2;
    const int rEnd=min(count,qEnd<<2);
    if(rStart>=rEnd)return;

    const int tid=threadIdx.x;
    const int warp=tid>>5,lane=tid&31;
    const int h0=warp*4;
    const int grp=tid>>8,col=tid&255;
    const bool useSelected=(l>=2&&l<L&&(pos+1)/(l<20?2:1)>TOP);
    const float invSqrtHD=rsqrtf(float(HD));

    float qReg[4][16];
    #pragma unroll
    for(int u=0;u<4;++u){
        const float* qp=t->q+(h0+u)*HD+lane;
        #pragma unroll
        for(int k=0;k<16;++k)qReg[u][k]=__ldg(qp+k*32);
    }

    __shared__ __align__(16) float sK[4][HD];

    for(int rBase=rStart;rBase<rEnd;rBase+=4){
        const int tileRows=min(4,rEnd-rBase);
        if(grp<tileRows)unpackPairKV(a,kv,pos,l,src,n,useSelected,rBase+grp,col,sK[grp]);
        if(grp+2<tileRows)unpackPairKV(a,kv,pos,l,src,n,useSelected,rBase+grp+2,col,sK[grp+2]);
        __syncthreads();

        if(tileRows==4){
            float dot[4][4];
            #pragma unroll
            for(int u=0;u<4;++u){
                dot[u][0]=0.f;dot[u][1]=0.f;dot[u][2]=0.f;dot[u][3]=0.f;
            }
            #pragma unroll
            for(int k=0;k<16;++k){
                const int j=lane+k*32;
                const float kv0=sK[0][j],kv1=sK[1][j],kv2=sK[2][j],kv3=sK[3][j];
                #pragma unroll
                for(int u=0;u<4;++u){
                    const float qv=qReg[u][k];
                    dot[u][0]=fmaf(qv,kv0,dot[u][0]);
                    dot[u][1]=fmaf(qv,kv1,dot[u][1]);
                    dot[u][2]=fmaf(qv,kv2,dot[u][2]);
                    dot[u][3]=fmaf(qv,kv3,dot[u][3]);
                }
            }
            #pragma unroll
            for(int u=0;u<4;++u){
                float4 d=sum32x4(dot[u][0],dot[u][1],dot[u][2],dot[u][3]);
                if(!lane){
                    *reinterpret_cast<float4*>(&a->scores[h0+u][rBase])=
                        make_float4(d.x*invSqrtHD,d.y*invSqrtHD,d.z*invSqrtHD,d.w*invSqrtHD);
                }
            }
        }else{
            for(int m=0;m<tileRows;++m){
                float d0=0.f,d1=0.f,d2=0.f,d3=0.f;
                #pragma unroll
                for(int k=0;k<16;++k){
                    const float kvv=sK[m][lane+k*32];
                    d0=fmaf(qReg[0][k],kvv,d0);
                    d1=fmaf(qReg[1][k],kvv,d1);
                    d2=fmaf(qReg[2][k],kvv,d2);
                    d3=fmaf(qReg[3][k],kvv,d3);
                }
                float4 d=sum32x4(d0,d1,d2,d3);
                if(!lane){
                    a->scores[h0+0][rBase+m]=d.x*invSqrtHD;
                    a->scores[h0+1][rBase+m]=d.y*invSqrtHD;
                    a->scores[h0+2][rBase+m]=d.z*invSqrtHD;
                    a->scores[h0+3][rBase+m]=d.w*invSqrtHD;
                }
            }
        }
        if(rBase+4<rEnd)__syncthreads();
    }
}

// Single-read register-cached exact softmax preserving the 256-way reduction tree.
template<bool MultiRow>
__global__ __launch_bounds__(256,4)
void softmaxKVFast(AttentionScratch* __restrict__ a,int count,const float* __restrict__ sink,int pos=0,int l=0){
    static_assert(W+TOP<=768);
    if constexpr(MultiRow){a+=blockIdx.z;count=visibleRows(pos+blockIdx.z,l);}
    const int h=blockIdx.x,i=threadIdx.x,lane=i&31,warp=i>>5;
    float* __restrict__ z=a->scores[h];
    const float s0=__ldg(sink+h);
    float best=s0;
    float z0=0.f,z1=0.f,z2=0.f;
    const bool b0=i<count,b1=(i+256)<count,b2=(i+512)<count;
    if(b0){z0=z[i];best=fmaxf(best,z0);}
    if(b1){z1=z[i+256];best=fmaxf(best,z1);}
    if(b2){z2=z[i+512];best=fmaxf(best,z2);}

    __shared__ float peaks[8],sums[8];
    #pragma unroll
    for(int d=16;d;d>>=1)best=fmaxf(best,__shfl_xor_sync(~0u,best,d));
    if(!lane)peaks[warp]=best;
    __syncthreads();
    best=peaks[i&7];
    #pragma unroll
    for(int d=4;d;d>>=1)best=fmaxf(best,__shfl_xor_sync(~0u,best,d));

    float sum=0.f;
    if(b0){float v=expf(z0-best);z[i]=v;sum+=v;}
    if(b1){float v=expf(z1-best);z[i+256]=v;sum+=v;}
    if(b2){float v=expf(z2-best);z[i+512]=v;sum+=v;}
    sum=sum32(sum);
    if(!lane)sums[warp]=sum;
    __syncthreads();
    if(i<32){
        sum=sum32(i<8?sums[i]:0.f);
        if(!i)a->inv[h]=1.f/(sum+expf(s0-best));
    }
}

__device__ __forceinline__ void loadAttendTile(
    const AttentionScratch* __restrict__ a,int count,int hBase,int cBase,
    int rBase,int vr,int vc,int ph,int pr,
    float4& v0,float4& v1,float4& p0,float4& p1){
    v0=(rBase+vr<count)?__ldg(reinterpret_cast<const float4*>(&a->rows[rBase+vr][cBase+vc]))
                       :make_float4(0.f,0.f,0.f,0.f);
    v1=(rBase+vr+16<count)?__ldg(reinterpret_cast<const float4*>(&a->rows[rBase+vr+16][cBase+vc]))
                          :make_float4(0.f,0.f,0.f,0.f);
    p0=__ldg(reinterpret_cast<const float4*>(&a->scores[hBase+ph][rBase+pr]));
    p1=__ldg(reinterpret_cast<const float4*>(&a->scores[hBase+ph+8][rBase+pr]));
}

__device__ __forceinline__ void storeAttendTile(
    float (&sV)[32][16],float (&sP)[32][20],int vr,int vc,int ph,int pr,
    const float4& v0,const float4& v1,const float4& p0,const float4& p1){
    *reinterpret_cast<float4*>(&sV[vr][vc])=v0;
    *reinterpret_cast<float4*>(&sV[vr+16][vc])=v1;
    sP[pr+0][ph]=p0.x;sP[pr+1][ph]=p0.y;sP[pr+2][ph]=p0.z;sP[pr+3][ph]=p0.w;
    sP[pr+0][ph+8]=p1.x;sP[pr+1][ph+8]=p1.y;sP[pr+2][ph+8]=p1.z;sP[pr+3][ph+8]=p1.w;
}

// Shared-tiled value aggregation: 16 heads x 16 cols per CTA (128 CTAs total),
// 32-row software-pipelined tiles, 4 interleaved head accumulators per thread,
// preserving the exact sequential r = 0..count-1 FMA order.
template<bool MultiRow>
__global__ __launch_bounds__(64,4)
void attendTiled(State* __restrict__ t,const AttentionScratch* __restrict__ a,int count,int pos=0,int l=0){
    static_assert(HD%16==0&&(W+TOP)%32==0);
    if constexpr(MultiRow){t+=blockIdx.z;a+=blockIdx.z;count=visibleRows(pos+blockIdx.z,l);}
    const int cBase=int(blockIdx.x)*16;
    const int hBase=int(blockIdx.y)*16;
    const int tid=threadIdx.x;
    const int warp=tid>>5,lane=tid&31;
    const int sub=lane>>4,col=lane&15;
    const int hLocal=warp*8+sub*4;

    const int vr=tid>>2,vc=(tid&3)*4;
    const int ph=tid>>3,pr=(tid&7)*4;

    __shared__ __align__(16) float sV[32][16];
    __shared__ __align__(16) float sP[32][20];

    float acc0=0.f,acc1=0.f,acc2=0.f,acc3=0.f;
    if(count>0){
        float4 v0,v1,p0,p1;
        loadAttendTile(a,count,hBase,cBase,0,vr,vc,ph,pr,v0,v1,p0,p1);
        storeAttendTile(sV,sP,vr,vc,ph,pr,v0,v1,p0,p1);
        __syncthreads();

        for(int rBase=0;rBase<count;rBase+=32){
            const int nextR=rBase+32;
            const bool hasNext=nextR<count;
            if(hasNext)loadAttendTile(a,count,hBase,cBase,nextR,vr,vc,ph,pr,v0,v1,p0,p1);
            const int tileR=hasNext?32:(count-rBase);
            if(tileR==32){
                #pragma unroll 8
                for(int rr=0;rr<32;++rr){
                    const float v=sV[rr][col];
                    const float4 p=*reinterpret_cast<const float4*>(&sP[rr][hLocal]);
                    acc0=fmaf(p.x,v,acc0);
                    acc1=fmaf(p.y,v,acc1);
                    acc2=fmaf(p.z,v,acc2);
                    acc3=fmaf(p.w,v,acc3);
                }
            }else{
                for(int rr=0;rr<tileR;++rr){
                    const float v=sV[rr][col];
                    const float4 p=*reinterpret_cast<const float4*>(&sP[rr][hLocal]);
                    acc0=fmaf(p.x,v,acc0);
                    acc1=fmaf(p.y,v,acc1);
                    acc2=fmaf(p.z,v,acc2);
                    acc3=fmaf(p.w,v,acc3);
                }
            }
            if(hasNext){
                __syncthreads();
                storeAttendTile(sV,sP,vr,vc,ph,pr,v0,v1,p0,p1);
                __syncthreads();
            }
        }
    }

    const int h0=hBase+hLocal;
    const int outCol=cBase+col;
    t->o[(h0+0)*HD+outCol]=acc0*__ldg(&a->inv[h0+0]);
    t->o[(h0+1)*HD+outCol]=acc1*__ldg(&a->inv[h0+1]);
    t->o[(h0+2)*HD+outCol]=acc2*__ldg(&a->inv[h0+2]);
    t->o[(h0+3)*HD+outCol]=acc3*__ldg(&a->inv[h0+3]);
}

inline void decodeAttentionSpark(State* t,Timeline* kv,int pos,int l,int src,int n,int nc,
                                 const float* sink,AttentionScratch* a,cudaStream_t stream,int rows=1){
    const int sms=sparkAttnSMs();
    if(rows>1){
        int last=pos+rows;
        int width=std::min(W,last)+(l<2?0:std::min(TOP,last/(l<20?2:1)));
        int quads=(width+3)/4;
        int blocks=std::max(1,std::min(std::max(1,sms/rows),quads));
        unpackScoreKV<true><<<dim3(blocks,1,rows),512,0,stream>>>(t,a,kv,pos,l,src,n,width);
        softmaxKVFast<true><<<dim3(64,1,rows),256,0,stream>>>(a,width,sink,pos,l);
        attendTiled<true><<<dim3(HD/16,64/16,rows),64,0,stream>>>(t,a,width,pos,l);
        return;
    }
    int count=n+std::min(nc,512);
    int quads=(count+3)/4;
    int blocks=std::max(1,std::min(sms,quads));
    unpackScoreKV<false><<<blocks,512,0,stream>>>(t,a,kv,pos,l,src,n,count);
    softmaxKVFast<false><<<64,256,0,stream>>>(a,count,sink);
    attendTiled<false><<<dim3(HD/16,64/16),64,0,stream>>>(t,a,count);
}

}
