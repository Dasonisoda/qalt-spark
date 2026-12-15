#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "index.hpp"
namespace tc {
#include "iq_tables.cuh"
using Byte=unsigned char;
using Word=unsigned long long;
__device__ __forceinline__ unsigned u16(const Byte* b){return *reinterpret_cast<const unsigned short*>(b);}
__device__ __forceinline__ float f16(unsigned h){return __half2float(__ushort_as_half((unsigned short)h));}
// GGML Q3_K: eight 32-value planes, with a signed scale per 16 values.
__device__ __forceinline__ float q3kValue(const Byte* b,int i){
    int plane=i>>5, lane=i&31, group=i>>4;
    int lo=(b[32+(plane>>2)*32+lane]>>(2*(plane&3)))&3;
    int q=lo-((b[lane]&(1<<plane))?0:4);
    int low=(b[96+(group&7)]>>(4*(group>>3)))&15;
    int high=(b[104+(group&3)]>>(2*(group>>2)))&3;
    return f16(u16(b+108))*float(((low|(high<<4))-32)*q);
}
// Keep the same padded staging pitch as IQ4_NL across all prefill/decode paths.
template<class Row> __global__ void q3kEngram(Row* t){
    t+=blockIdx.y;
    int i=threadIdx.x;
    t->egx[blockIdx.x*256+i]=q3kValue(t->eg+144*blockIdx.x,i);
}
__device__ __forceinline__ float sum32(float a){
    #pragma unroll
    for(int d=16;d;d>>=1)a+=__shfl_down_sync(0xffffffff,a,d);
    return a;
}
// Each lane owns eight adjacent weights in one block of 256.
// Only quantized bytes cross PCIe. The expanded matrix is never stored.
struct IntTile { int a,b;float scale,bias; };
template<int Q,bool packed=false>
__device__ __forceinline__ void unpack8(const Byte* b,int lane,float* v,IntTile* dst=nullptr){
    [[maybe_unused]] int g=lane/4,s=lane%4;
    float scale=0,bias=0;
    [[maybe_unused]] Word table=0,high=0;
    [[maybe_unused]] unsigned signs=0;
    if constexpr(Q==8){
        b+=34*g;
        scale=f16(u16(b));
        auto q=b+2+8*s;
        table=Word(u16(q))|(Word(u16(q+2))<<16)|(Word(u16(q+4))<<32)|(Word(u16(q+6))<<48);
    } else if constexpr(Q==13){
        auto p=b+4;
        int mult=g<4?p[g]&63:(p[g+4]&15)|((p[g-4]>>6)<<4);
        int shift=g<4?p[4+g]&63:(p[g+4]>>4)|((p[g]>>6)<<4);
        scale=f16(u16(b))*mult; bias=-f16(u16(b+2))*shift;
        // 176-byte blocks and both payloads are 16-byte aligned.
        uint4 lo=__ldg(reinterpret_cast<const uint4*>(b+48)+2*(g/2)+s/2);
        uint4 hi=__ldg(reinterpret_cast<const uint4*>(b+16)+s/2);
        table=(s&1)?(Word(lo.z)|(Word(lo.w)<<32)):(Word(lo.x)|(Word(lo.y)<<32));
        high=(s&1)?(Word(hi.z)|(Word(hi.w)<<32)):(Word(hi.x)|(Word(hi.y)<<32));
        table=((table>>(4*(g&1)))&0x0f0f0f0f0f0f0f0full)|
              (((high>>g)&0x0101010101010101ull)<<4);
    } else if constexpr(Q==19){
        unsigned meta=u16(b+34+2*g);
        table=__ldg(iq1s_grid+(b[2+lane]+(((meta>>(3*s))&7)<<8)));
        scale=f16(u16(b))*(1+2*((meta>>12)&7));
        bias=scale*((meta&32768)?-0.125f:0.125f);
    } else if constexpr(Q==29){
        unsigned h=0;
        #pragma unroll
        for(int j=0;j<4;j++)h|=(b[49+2*j]>>4)<<(4*j);
        unsigned meta=b[32+lane/2]>>(4*(lane&1));
        table=__ldg(iq1s_grid+(b[lane]+((meta&7)<<8)));
        scale=f16(h)*(1+2*((u16(b+48+2*(lane/8))>>(3*((lane/2)&3)))&7));
        bias=scale*((meta&8)?-0.125f:0.125f);
    } else if constexpr(Q==16){
        auto p=b+2+8*g;
        unsigned m=u16(p+4)|(u16(p+6)<<16);
        table=__ldg(iq2xxs_grid+(p[s]));
        signs=(m>>(7*s))&127;
        signs|=(__popc(signs)&1)<<7;
        scale=f16(u16(b))*(float(m>>28)+0.5f)*0.25f;
    } else if constexpr(Q==17){
        unsigned code=u16(b+2+2*lane);
        table=__ldg(iq2xs_grid+(code&511));
        signs=code>>9;
        signs|=(__popc(signs)&1)<<7;
        scale=f16(u16(b))*(((b[66+g]>>(4*(s/2)))&15)+0.5f)*0.25f;
    } else if constexpr(Q==18){
        auto p=b+66+4*g;
        unsigned m=u16(p)|(u16(p+2)<<16);
        table=__ldg(iq3xxs_grid+b[2+2*lane])|(Word(__ldg(iq3xxs_grid+b[3+2*lane]))<<32);
        signs=(m>>(7*s))&127;
        signs|=(__popc(signs)&1)<<7;
        scale=f16(u16(b))*(float(m>>28)+0.5f)*0.5f;
    } else if constexpr(Q==22){
        table=__ldg(iq2s_grid+(b[2+lane]+(((b[66+g]>>(2*s))&3)<<8)));
        signs=b[34+lane];
        scale=f16(u16(b))*(((b[74+g]>>(4*(s/2)))&15)+0.5f)*0.25f;
    }
    if constexpr(packed){
        int a=int(table),b=int(table>>32);
        if constexpr(Q!=13&&Q!=8&&Q!=19&&Q!=29){
            // Expand the 8 sign bits without a per-weight branch.
            unsigned m=signs*0x01010101u;
            unsigned l=__vcmpne4(m&0x08040201u,0u);
            unsigned h=__vcmpne4(m&0x80402010u,0u);
            a=__vsub4(a^l,l);b=__vsub4(b^h,h);
        }
        *dst={a,b,scale,bias};
    }else{
    #pragma unroll
    for(int j=0;j<8;j++){
        int q;
        if constexpr(Q==13){
            q=(table>>(8*j))&31;
        } else if constexpr(Q==19||Q==29) q=(signed char)(table>>(8*j));
        else {
            q=(table>>(8*j))&255;
            if((signs>>j)&1) q=-q;
        }
        v[j]=scale*q+bias;
    }
    }
}
__device__ __forceinline__ float consume8(const float* v,const float* x){
    const float4* ptr=reinterpret_cast<const float4*>(x);
    float4 a=__ldg(ptr),b=__ldg(ptr+1);
    float z=fmaf(v[0],a.x,0.f);
    z=fmaf(v[1],a.y,z);z=fmaf(v[2],a.z,z);z=fmaf(v[3],a.w,z);
    z=fmaf(v[4],b.x,z);z=fmaf(v[5],b.y,z);z=fmaf(v[6],b.z,z);
    return fmaf(v[7],b.w,z);
}
template<int Q>
__device__ __forceinline__ float dot8(const Byte* b,int lane,const float* x){
    float v[8];unpack8<Q>(b,lane,v);
    return consume8(v,x);
}
template<int Q>
__device__ __forceinline__ float rowdot(const Byte* w,const float* x,int n,int row){
    constexpr int bytes=Q==19?50:Q==29?56:Q==16?66:Q==17?74:Q==18?98:Q==22?82:176;
    int lane=threadIdx.x%32;
    float t=0;
    #pragma unroll 3
    for(int b=0;b<n/256;b++)
        t+=dot8<Q>(w+(row*(n/256)+b)*bytes,lane,x+256*b+8*lane);
    return sum32(t);
}
struct Jobs { const Byte* p[K+1][3]; int active[K]; };
struct Route {int id[K];float w[K];};
// One input load for two dot products. Vector loads are safe because
// all activations are 16-byte aligned, even for 50/66/74-byte IQ blocks.
template<int Q,bool Staged=false>
__device__ __forceinline__ float2 gatePair(const Byte* gate,const Byte* up,const float* x,int row){
    constexpr int bytes=Q==19?50:Q==29?56:Q==16?66:Q==17?74:Q==18?98:Q==22?82:176;
    int lane=threadIdx.x%32;
    float a=0,b=0;
    #pragma unroll 2
    for(int i=0;i<D/256;++i){
        int off=(row*(D/256)+i)*bytes;
        auto z=x+256*i+8*lane;
        float g[8],u[8];
        unpack8<Q>(gate+off,lane,g);
        unpack8<Q>(up+off,lane,u);
        // One pair of aligned loads feeds both FP32 dot products.
        auto ptr=reinterpret_cast<const float4*>(z);
        float4 lo=Staged?ptr[0]:__ldg(ptr),hi=Staged?ptr[1]:__ldg(ptr+1);
        float v[8]={lo.x,lo.y,lo.z,lo.w,hi.x,hi.y,hi.z,hi.w};
        float ga=0,upv=0;
        #pragma unroll
        for(int k=0;k<8;k++){ga=fmaf(g[k],v[k],ga);upv=fmaf(u[k],v[k],upv);}
        a+=ga;b+=upv;
    }
    return make_float2(sum32(a),sum32(b));
}
template<int Q,bool First,bool paired=true,bool staged=false>
__global__ void gemv(Jobs jobs,int start,const float* in,float* out){
    int row=blockIdx.x*4+threadIdx.x/32;
    int e=start<0?jobs.active[blockIdx.y]:start+int(blockIdx.y);
    if constexpr(First){
        float a,b;
        if constexpr(paired){
            if constexpr(staged){
                __shared__ float4 tile[D/4];
                for(int k=threadIdx.x;k<D/4;k+=blockDim.x)tile[k]=__ldg((const float4*)in+k);
                __syncthreads();
                in=(const float*)tile;
            }
            auto ab=gatePair<Q,staged>(jobs.p[e][0],jobs.p[e][1],in,row);
            a=ab.x;b=ab.y;
        }else{
            a=rowdot<Q>(jobs.p[e][0],in,D,row);
            b=rowdot<Q>(jobs.p[e][1],in,D,row);
        }
        if((threadIdx.x&31)==0){
            a=fminf(a,10.f);b=fminf(10.f,fmaxf(-10.f,b));
            out[e*H+row]=a*b/(1.f+expf(-a));
        }
    }else{
        float y=rowdot<Q>(jobs.p[e][2],in+e*H,H,row);
        if((threadIdx.x&31)==0)out[e*D+row]=y;
    }
}
__global__ void activate(const float* x,float* out){
    int i=blockIdx.x*256+threadIdx.x;
    x+=blockIdx.y*2*H;out+=blockIdx.y*H;
    float a=fminf(10.f,x[i]),b=fminf(10.f,fmaxf(-10.f,x[i+H]));
    out[i]=a*b/(1.f+expf(-a));
}
__global__ void rms(const float* x,const float* norm,float* out){
    __shared__ float a[256];
    int i=threadIdx.x;
    float t=0;
    for(int j=i;j<D;j+=256)t=fmaf(x[j],x[j],t);
    a[i]=t; __syncthreads();
    for(int d=128;d;d/=2){
        if(i<d)a[i]+=a[i+d];
        __syncthreads();
    }
    float s=rsqrtf(a[0]/D+1.e-20f);
    for(int j=i;j<D;j+=256)out[j]=x[j]*s*norm[j];
}
__device__ __forceinline__ void rankRoute(volatile float* scores,const float* bias,Route* out,const Byte* allowed){
    int lane=threadIdx.x%32;
    float local[N/32];
    #pragma unroll
    for(int j=0;j<N/32;++j)local[j]=allowed&&!allowed[j*32+lane]?-1.e30f:scores[j*32+lane]+bias[j*32+lane];
    for(int r=0;r<K;r++){
        float best=local[0];int id=lane;
        #pragma unroll
        for(int j=1;j<N/32;j++)if(local[j]>best){best=local[j];id=j*32+lane;}
        #pragma unroll
        for(int d=16;d;d/=2){
            float other=__shfl_xor_sync(~0u,best,d);
            int target=__shfl_xor_sync(~0u,id,d);
            if(other>best||(other==best&&target<id)){best=other;id=target;}
        }
        if(!lane)out->id[r]=id;
        #pragma unroll
        for(int j=0;j<N/32;++j)if(id==j*32+lane)local[j]=-CUDART_INF_F;
    }
    if(!lane){
        float sum=0;
        for(int j=0;j<K;j++)if(!allowed||allowed[out->id[j]])sum+=scores[out->id[j]];
        for(int j=0;j<K;j++)out->w[j]=allowed&&!allowed[out->id[j]]?0.f:1.5f*scores[out->id[j]]/(sum+1.e-20f);
    }
}
// The last CTA owns selection. Publish each warp's logit before the
// block ticket. One warp keeps 12 candidates/lane, with stable ID ties.
__device__ __forceinline__ float routerValue(unsigned short v){return __uint_as_float(unsigned(v)<<16);}
__device__ __forceinline__ float routerValue(float v){return v;}
template<class T> __device__ __forceinline__ void selectRoute(const T* bf,const float* x,volatile float* scores,
                       const float* bias,Route* out,unsigned* tickets,const Byte* allowed=nullptr){
    int lane=threadIdx.x%32,i=blockIdx.x*4+threadIdx.x/32;
    float t=0;
    #pragma unroll 8
    for(int j=lane;j<D;j+=32)t=fmaf(routerValue(bf[i*D+j]),x[j],t);
    t=sum32(t);
    if(!lane){
        scores[i]=sqrtf(t>20.f?t:log1pf(expf(t)));
        __threadfence();
    }
    __shared__ bool last;
    __syncthreads();
    if(!threadIdx.x)last=atomicInc(tickets,N/4-1)==N/4-1;
    __syncthreads();
    if(!last||threadIdx.x>=32)return;
    rankRoute(scores,bias,out,allowed);
}
template<class T> __global__ void route6(const T* bf,const float* x,volatile float* scores,
                       const float* bias,Route* out,unsigned* tickets){
    selectRoute(bf,x,scores,bias,out,tickets);
}
inline void routeOne(const Byte* p,int type,const float* x,volatile float* scores,
                     const float* bias,Route* out,unsigned* tickets,cudaStream_t s){
    if(type==0)route6<<<N/4,128,0,s>>>((const float*)p,x,scores,bias,out,tickets);
    else route6<<<N/4,128,0,s>>>((const unsigned short*)p,x,scores,bias,out,tickets);
}
__global__ void combine(const float* parts,const Route* route,float* out){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    float y=parts[K*D+i];
    for(int e=0;e<K;++e)y=fmaf(parts[e*D+i],route->w[e],y);
    out[i]=y;
}
}
