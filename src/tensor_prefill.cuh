#pragma once
#include <type_traits>
#include <cublas_v2.h>
namespace tc {
// Overlay the two phases of a row. The FFN input is written into dead
// query storage. Neither the residual nor the ticket can alias this write.
struct RowFields {
    union {float q[32768];float egkv[5*D];};
    float h[4*D],x[D],tmp[D],qr[1280];
    union {float oa[8192];float egx[6144];};
    union {float indexQ[32][128];Byte eg[24*144];};
    float indexWeights[32],c[HD],g[HD],key[HD];
    Mix a,b;
};
struct alignas(16) PrefillRow:RowFields { Byte pad[sizeof(Work)-sizeof(RowFields)]; };
static_assert(sizeof(PrefillRow)==sizeof(Work)&&sizeof(RowFields)<=offsetof(Work,tickets));
static_assert(offsetof(Work,x)+sizeof(Work::x)<=sizeof(RowFields::q));
static_assert(offsetof(RowFields,indexQ)%16==0&&sizeof(PrefillRow)%16==0);
constexpr int stridePF=sizeof(Work)/4;
template<bool save>
__global__ void swapResidual(PrefillRow* rows,Residual* res,Work* w,bool capture){
    int k=blockIdx.y,i=blockIdx.x*256+threadIdx.x;
    auto h=(float4*)rows[k].h,r=(float4*)res[k].h;
    if constexpr(save){
        r[i]=h[i];
        if(!i)res[k].mix=rows[k].b;
        if(capture)w[k].in[i]=rows[k].x[i];
    }else{
        h[i]=r[i];if(!i)rows[k].b=res[k].mix;
    }
}
template<int Q,class T>
__global__ void unpackTC(const Byte* p,const Byte* up,T* out,int size){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=size/8)return;
    if(blockIdx.y){p=up;out+=size;}
    [[maybe_unused]] constexpr int bytes=Q==19?50:Q==29?56:Q==16?66:Q==17?74:Q==18?98:Q==22?82:176;
    float v[8];
    if constexpr(Q==8){
        auto b=p+i/4*34;
        for(int j=0;j<8;j++)v[j]=f16(u16(b))*(signed char)b[2+i%4*8+j];
    }else if constexpr(Q==0){
        for(int j=0;j<8;j++)v[j]=((const float*)p)[i*8+j];
    }else if constexpr(Q==30){
        for(int j=0;j<8;j++)v[j]=__uint_as_float(unsigned(((const uint16_t*)p)[i*8+j])<<16);
    }else unpack8<Q>(p+i/32*bytes,i%32,v);
    alignas(16) T a[8];
    #pragma unroll
    for(int j=0;j<8;j++)a[j]=T(v[j]);
    ((int4*)out)[i]=*(int4*)a;
    if constexpr(std::is_same_v<T,__nv_bfloat16>){
        for(int j=0;j<8;j++)a[j]=T(v[j]-float(a[j]));
        ((int4*)(out+size*gridDim.y))[i]=*(int4*)a;
    }
}
struct RowMap {uint16_t pos,slot;};
}
#include "spark_expert_i8.cuh"
namespace tc {
template<class T>
__global__ void gatherTC(const float* x,T* y,int n,const RowMap* map,int stride=stridePF){
    int j=blockIdx.y;
    int i=blockIdx.x*256+threadIdx.x;
    if(i<n){
        float v=x[(map?map[j].pos:j)*stride+i];
        y[j*n+i]=T(v);
        if constexpr(std::is_same_v<T,__nv_bfloat16>)y[(gridDim.y+j)*n+i]=T(v-float(y[j*n+i]));
    }
}
template<class T>
__global__ void activateTC(const float* x,T* y){
    int i=blockIdx.x*256+threadIdx.x;
    x+=blockIdx.y*2*H;
    float a=fminf(x[i],10.f),u=fminf(10.f,fmaxf(-10.f,x[i+H]));
    float v=a*u/(1.f+expf(-a));
    y[blockIdx.y*H+i]=T(v);
    if constexpr(std::is_same_v<T,__nv_bfloat16>)y[(blockIdx.y+gridDim.y)*H+i]=T(v-float(y[blockIdx.y*H+i]));
}
__global__ void scatterTC(Work* w,const float* x,const RowMap* map){
    int j=blockIdx.y,i=blockIdx.x*256+threadIdx.x;
    // Disjoint slots, deterministic weighted reduction in finishRows.
    w[map?map[j].pos:j].parts[(map?map[j].slot:K)*D+i]=x[j*D+i];
}
__global__ void gatherQ81TC(const Work* w,const RowMap* map,Q81* x){
    int j=blockIdx.y,b=blockIdx.x*8+threadIdx.x/32;
    pack32(w[map[j].pos].x+b*32,x+j*(D/32)+b);
}
// One output row per warp. Adjacent CTAs process different token strips
// of the same four rows so the compressed weights can stay in cache.
template<int Q,bool Gate,int TM>
__global__ void fusedExpertTC(const Byte* p,const Byte* up,const Q81* x,float* hidden,
                              Work* w,const RowMap* map,int n){
    constexpr int width=Gate?D:H;
    int row=blockIdx.y*4+threadIdx.x/32,lane=threadIdx.x%32;
    int first=blockIdx.x*TM,count=n-first;
    x+=first*(width/32)+lane/4;
    float acc[TM]{};
    [[maybe_unused]] float upAcc[TM]{};
    // Unroll only the token loop to keep one pair of IntTiles live.
    // Gate and up share the same eight activation bytes.
    #pragma unroll 1
    for(int b=0;b<width/256;b++){
        int index=row*(width/256)+b;
        auto v=ints<Q>(p,index,lane);
        [[maybe_unused]] IntTile u;
        if constexpr(Gate)u=ints<Q>(up,index,lane);
        #pragma unroll
        for(int k=0;k<TM;k++)if(k<count){
            const auto& q=x[k*(width/32)+8*b];
            acc[k]+=dotQ<Q>(v,q,lane);
            if constexpr(Gate)upAcc[k]+=dotQ<Q>(u,q,lane);
        }
    }
    #pragma unroll
    for(int k=0;k<TM;k++)if(k<count){
        int j=first+k;
        float v=sum32(acc[k]);
        if constexpr(Gate){
            float a=fminf(10.f,v),u=fminf(10.f,fmaxf(-10.f,sum32(upAcc[k])));
            if(!lane)hidden[j*H+row]=a*u/(1.f+expf(-a));
        }else if(!lane){
            auto dst=map[j];
            w[dst.pos].parts[dst.slot*D+row]=v;
        }
    }
}
__global__ void rankTC(Work* w,const float* bias,Route* routes,const Byte* mask){
    auto scores=w[blockIdx.x].score;
    for(int i=threadIdx.x;i<N;i+=blockDim.x){
        float v=scores[i];
        scores[i]=sqrtf(v>20.f?v:log1pf(expf(v)));
    }
    __syncthreads();
    if(threadIdx.x<32)rankRoute(scores,bias,routes+blockIdx.x,mask);
}
// Only the first unpaired even row can come from an earlier chunk. Publish
// the trailing even row separately after the old pair has been consumed.
__global__ void compressTC(PrefillRow* t,Timeline* kv,int src,int pos,bool save){
    int j=blockIdx.x*2+(1-(pos&1)),i=threadIdx.x;
    if(save){
        int at=pos+2*blockIdx.x;
        auto& pair=kv->prior[src][(at/2)%(RING_CAP/2)];
        pair[0][i]=t[2*blockIdx.x].c[i];pair[1][i]=t[2*blockIdx.x].g[i];return;
    }
    auto& pair=kv->prior[src][((pos+j)/2)%(RING_CAP/2)];
    float old=j?t[j-1].c[i]:pair[0][i],g=j?t[j-1].g[i]:pair[1][i];
    float a=1.f/(1+expf(t[j].g[i]-g));
    t[j].c[i]=old*a+(1-a)*t[j].c[i];
}
__global__ void scoresTC(const PrefillRow* t,Timeline* kv,int src,int pos,int ratio,int l,float* scores,int stride){
    int r=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;
    pos+=blockIdx.y;t+=blockIdx.y;scores+=size_t(blockIdx.y)*stride;
    int count=(pos+1)/ratio;
    if(count<=TOP||r>=count)return;
    if(l>20&&count>KEEP_BLOCKS*BLOCK_KEYS&&!kv->candidates[pos%CHUNK][r/BLOCK_KEYS]){
        if(!lane)scores[r]=-CUDART_INF_F;
        return;
    }
    float key[4],score=0;
    for(int j=0;j<4;j++)key[j]=kv->banks.indexKeys[src][r].x[lane+j*32];
    for(int h=0;h<32;h++){
        float dot=0;
        for(int j=0;j<4;j++)dot=fmaf(key[j],t->indexQ[h][lane+j*32],dot);
        dot=sum32(dot);
        if(!lane)score=fmaf(fmaxf(0.f,dot),t->indexWeights[h]/64.f,score);
    }
    if(!lane)scores[r]=score;
}
// Exact bitwise sum32 leaf/tree step for 2 heads x 2 keys x 4 channels.
// Mode: 0 = assign L(BOff), 1 = acc += L(BOff), 2 = acc += (t1 + L(BOff)),
//       3 = acc += (t2 + (t1 + L(BOff))).
template<int Mode,int BOff>
__device__ __forceinline__ void indexStep4(
    const float4 (&sKey)[32][65],int lane,
    const float4* __restrict__ q0,const float4* __restrict__ q1,
    float (&acc)[2][2][4],[[maybe_unused]] const float (&t1)[2][2][4],
    [[maybe_unused]] const float (&t2)[2][2][4]){
    float4 a0[2],a1[2],a2[2],a3[2];
    a0[0]=__ldg(q0+(BOff>>2));
    a1[0]=__ldg(q0+((BOff+32)>>2));
    a2[0]=__ldg(q0+((BOff+64)>>2));
    a3[0]=__ldg(q0+((BOff+96)>>2));
    a0[1]=__ldg(q1+(BOff>>2));
    a1[1]=__ldg(q1+((BOff+32)>>2));
    a2[1]=__ldg(q1+((BOff+64)>>2));
    a3[1]=__ldg(q1+((BOff+96)>>2));
    #pragma unroll
    for(int c=0;c<4;c++){
        float4 k0=sKey[BOff+c][lane];
        float4 k1=sKey[BOff+c][lane+32];
        #pragma unroll
        for(int u=0;u<2;u++){
            float qx=c==0?a0[u].x:c==1?a0[u].y:c==2?a0[u].z:a0[u].w;
            float qy=c==0?a1[u].x:c==1?a1[u].y:c==2?a1[u].z:a1[u].w;
            float qz=c==0?a2[u].x:c==1?a2[u].y:c==2?a2[u].z:a2[u].w;
            float qw=c==0?a3[u].x:c==1?a3[u].y:c==2?a3[u].z:a3[u].w;
            float d0=fmaf(k0.x,qx,0.f);
            d0=fmaf(k0.y,qy,d0);
            d0=fmaf(k0.z,qz,d0);
            d0=fmaf(k0.w,qw,d0);
            float d1=fmaf(k1.x,qx,0.f);
            d1=fmaf(k1.y,qy,d1);
            d1=fmaf(k1.z,qz,d1);
            d1=fmaf(k1.w,qw,d1);
            if constexpr(Mode==0){
                acc[u][0][c]=d0;
                acc[u][1][c]=d1;
            }else if constexpr(Mode==1){
                acc[u][0][c]=__fadd_rn(acc[u][0][c],d0);
                acc[u][1][c]=__fadd_rn(acc[u][1][c],d1);
            }else if constexpr(Mode==2){
                acc[u][0][c]=__fadd_rn(acc[u][0][c],__fadd_rn(t1[u][0][c],d0));
                acc[u][1][c]=__fadd_rn(acc[u][1][c],__fadd_rn(t1[u][1][c],d1));
            }else{
                acc[u][0][c]=__fadd_rn(acc[u][0][c],__fadd_rn(t2[u][0][c],__fadd_rn(t1[u][0][c],d0)));
                acc[u][1][c]=__fadd_rn(acc[u][1][c],__fadd_rn(t2[u][1][c],__fadd_rn(t1[u][1][c],d1)));
            }
        }
    }
}
// Full-scoring tiled kernel (opt-in TC_SPARK_INDEX_TILE=1, unmasked batches only).
// Loads 64 keys once into shared memory for up to 8*QM queries and evaluates each
// head in a single lane with exact bitwise FMA and sum32 reduction tree order.
template<int QM>
__global__ __launch_bounds__(256,2)
void scoresTiledTC(const PrefillRow* __restrict__ t,const Timeline* __restrict__ kv,
                   int src,int pos,int ratio,int z,float* __restrict__ scores,int stride){
    constexpr int BK=64,BQ=8*QM;
    int rBase=blockIdx.x*BK,qBase=blockIdx.y*BQ;
    int tileMaxCount=(pos+min(qBase+BQ,z))/ratio;
    if(tileMaxCount<=TOP||rBase>=tileMaxCount)return;
    __shared__ float4 sKey[32][BK+1];
    int warp=threadIdx.x>>5,lane=threadIdx.x&31;
    const IndexKey* keys=kv->banks.indexKeys[src];
    #pragma unroll
    for(int k=0;k<8;k++){
        int localK=warp*8+k,r=rBase+localK;
        float4 v=make_float4(0.f,0.f,0.f,0.f);
        if(r<tileMaxCount){
            const float* kp=keys[r].x;
            v.x=__ldg(kp+lane);
            v.y=__ldg(kp+lane+32);
            v.z=__ldg(kp+lane+64);
            v.w=__ldg(kp+lane+96);
        }
        sKey[lane][localK]=v;
    }
    __syncthreads();
    #pragma unroll 1
    for(int m=0;m<QM;m++){
        int qIdx=qBase+m*8+warp;
        if(qIdx>=z)break;
        int qCount=(pos+qIdx+1)/ratio;
        if(qCount<=TOP||rBase>=qCount)continue;
        const PrefillRow* row=t+qIdx;
        float score0=0.f,score1=0.f;
        #pragma unroll 1
        for(int h=0;h<32;h+=2){
            const float4* q0=reinterpret_cast<const float4*>(row->indexQ[h]);
            const float4* q1=reinterpret_cast<const float4*>(row->indexQ[h+1]);
            float acc[2][2][4],a4[2][2][4],tmp[2][2][4];
            indexStep4<0, 0>(sKey,lane,q0,q1,acc,tmp,a4);
            indexStep4<1,16>(sKey,lane,q0,q1,acc,tmp,a4);
            indexStep4<0, 8>(sKey,lane,q0,q1,tmp,tmp,a4);
            indexStep4<2,24>(sKey,lane,q0,q1,acc,tmp,a4);
            indexStep4<0, 4>(sKey,lane,q0,q1, a4,tmp,a4);
            indexStep4<1,20>(sKey,lane,q0,q1, a4,tmp,a4);
            indexStep4<0,12>(sKey,lane,q0,q1,tmp,tmp,a4);
            indexStep4<3,28>(sKey,lane,q0,q1,acc,tmp,a4);
            #pragma unroll
            for(int u=0;u<2;u++){
                float w=__ldg(row->indexWeights+h+u)/64.f;
                float dot0=__fadd_rn(__fadd_rn(acc[u][0][0],acc[u][0][2]),
                                     __fadd_rn(acc[u][0][1],acc[u][0][3]));
                float dot1=__fadd_rn(__fadd_rn(acc[u][1][0],acc[u][1][2]),
                                     __fadd_rn(acc[u][1][1],acc[u][1][3]));
                score0=fmaf(fmaxf(0.f,dot0),w,score0);
                score1=fmaf(fmaxf(0.f,dot1),w,score1);
            }
        }
        float* dst=scores+size_t(qIdx)*stride;
        int r0=rBase+lane,r1=rBase+32+lane;
        if(r0<qCount)dst[r0]=score0;
        if(r1<qCount)dst[r1]=score1;
    }
}
inline void launchScoresTiled(const PrefillRow* t,const Timeline* kv,int src,int pos,
                              int ratio,int z,int count,float* scores,int stride,cudaStream_t s){
    int keyTiles=(count+63)/64;
    if(z>=32&&size_t(keyTiles)*size_t((z+31)/32)>=192)
        scoresTiledTC<4><<<dim3(keyTiles,(z+31)/32),256,0,s>>>(t,kv,src,pos,ratio,z,scores,stride);
    else if(z>=16&&size_t(keyTiles)*size_t((z+15)/16)>=96)
        scoresTiledTC<2><<<dim3(keyTiles,(z+15)/16),256,0,s>>>(t,kv,src,pos,ratio,z,scores,stride);
    else
        scoresTiledTC<1><<<dim3(keyTiles,(z+7)/8),256,0,s>>>(t,kv,src,pos,ratio,z,scores,stride);
}
struct IndexTilePlan {int start,step;};
inline IndexTilePlan planIndexTile(int pos,int n,int ratio,int l,size_t spaceBytes){
    int firstActive=std::max(0,(TOP+1)*ratio-1-pos);
    if(firstActive>=n)return {n,1};
    int active=n-firstActive;
    int maxCount=(pos+n)/ratio;
    bool needBlocks=l==20&&maxCount>KEEP_BLOCKS*BLOCK_KEYS;
    size_t perRow=size_t(maxCount)+(needBlocks?size_t((maxCount+BLOCK_KEYS-1)/BLOCK_KEYS):0);
    size_t spaceFloats=spaceBytes/sizeof(float);
    int maxStep=std::max(1,int(std::min<size_t>(size_t(active),std::min<size_t>(size_t(CHUNK),spaceFloats/perRow))));
    int tiles=(active+maxStep-1)/maxStep;
    int balanced=(active+tiles-1)/tiles;
    if(tiles>1){
        int align32=(balanced+31)&~31;
        int align8=(balanced+7)&~7;
        if(align32<=maxStep&&active-(tiles-1)*align32>=(align32+1)/2)balanced=align32;
        else if(align8<=maxStep&&active-(tiles-1)*align8>=(align8+1)/2)balanced=align8;
    }
    return {firstActive,balanced};
}
}
#include "spark_index_i8.cuh"
#include "spark_fused.cuh"
namespace tc {
// The fused path edits the residual in place. Only the 24-float mix crosses to the row.
template<bool save>
__global__ void moveMix(PrefillRow* rows,Residual* res){
    auto a=(float*)&rows[blockIdx.x].b,b=(float*)&res[blockIdx.x].mix;
    const int i=threadIdx.x;
    if constexpr(save)b[i]=a[i];else a[i]=b[i];
}
__global__ void blocksTC(const float* scores,float* out,int stride,int pos,int outStride=CTX/BLOCK_KEYS){
    int j=blockIdx.y,b=blockIdx.x*256+threadIdx.x,first=b*BLOCK_KEYS,count=pos+j+1;
    if(first>=count)return;
    float peak=-CUDART_INF_F;
    for(int i=first;i<min(first+BLOCK_KEYS,count);i++)peak=fmaxf(peak,scores[size_t(j)*stride+i]);
    out[size_t(j)*outStride+b]=first+BLOCK_KEYS>=count?CUDART_INF_F:peak;
}
constexpr int Span=W+TOP;
__global__ void packKVTC(const Timeline* kv,int pos,int l,int src,__half* out,int width){
    int j=blockIdx.y,r=blockIdx.x,i=threadIdx.x;
    pos+=j;
    int n=min(W,pos+1),nc=l<2?0:(pos+1)/(l<20?2:1);
    // Decode each NVFP4 pair once and write both half values together.
    // Padded rows must not read selector entries past the visible prefix.
    float2 pair={0,0};
    if(r<n){
        pair.x=cached(kv,pos,l,src,n,r,2*i);
        pair.y=cached(kv,pos,l,src,n,r,2*i+1);
    }else if(r-n<min(nc,TOP)){
        int at=nc>TOP?kv->selected[pos%CHUNK][r-n]:r-n;
        auto& row=kv->banks.longkv[src][at];
        pair=unpack4(row.x[i]);
        float scale=unpack8(row.scale[i/8]);
        pair.x*=scale;pair.y*=scale;
    }
    ((__half2*)out)[(j*width+r)*(HD/2)+i]=__floats2half2_rn(pair.x,pair.y);
}
__global__ void probsTC(const float* scores,__half* out,const float* sinks,int pos,int l,int width){
    int j=blockIdx.y,h=blockIdx.x,i=threadIdx.x;
    pos+=j;
    int count=min(W,pos+1)+(l<2?0:min(TOP,(pos+1)/(l<20?2:1)));
    int start=(j*64+h)*width;
    float best=sinks[h];
    for(int r=i;r<count;r+=256)best=fmaxf(best,scores[start+r]);
    __shared__ float peaks[8];
    for(int d=16;d;d/=2)best=fmaxf(best,__shfl_xor_sync(~0u,best,d));
    if(!(i%32))peaks[i/32]=best;
    __syncthreads();
    best=peaks[i%8];
    for(int d=4;d;d/=2)best=fmaxf(best,__shfl_xor_sync(~0u,best,d));
    float sum=0,v[3]{};
    for(int r=i;r<count;r+=256){v[r/256]=expf(scores[start+r]-best);sum+=v[r/256];}
    float inv=1.f/(reduce(sum)+expf(sinks[h]-best));
    for(int r=i;r<width;r+=256)out[start+r]=v[r/256]*inv;
}
struct TensorPrefill {
    // 300 MiB Engram weights + 24 MiB packed input at the largest chunk.
    static constexpr size_t spaceBytes=324*MiB;
    Arena space{spaceBytes},mapping{CHUNK*K*sizeof(RowMap)},hostMap{CHUNK*K*sizeof(RowMap),true};
    int mapped=0,threshold=1,fusedLimit=16;
    bool sparkIndex=false,sparkIndexTile=false,int8Index=false,int8Experts=false,fusedNorm=false;
    int attnTile=W;
    cublasHandle_t blas{};
    cudaStream_t s;
    PrefillTimes& times;
    static void ok(cublasStatus_t x){require(x==CUBLAS_STATUS_SUCCESS,"prefill cuBLAS status "+std::to_string(int(x)));}
    TensorPrefill(cudaStream_t stream,PrefillTimes& pf):s(stream),times(pf){
        auto envOn=[](const char* name){
            auto v=qalt_os::env_str(name);
            return !v.empty()&&v!="0";
        };
        sparkIndex=envOn("TC_SPARK_INDEX");
        sparkIndexTile=envOn("TC_SPARK_INDEX_TILE");
        int8Index=envOn("TC_SPARK_INT8_INDEX");
        int8Experts=envOn("TC_SPARK_INT8_EXPERTS");
        fusedNorm=envOn("TC_SPARK_FUSED_NORM");
        auto tile=qalt_os::env_str("TC_SPARK_ATTN_TILE");
        if(!tile.empty()){
            require(tile.size()<4&&tile.find_first_not_of("0123456789")==std::string::npos,"invalid attention tile");
            attnTile=std::stoi(tile);
            require(attnTile>=1&&attnTile<=W,"invalid attention tile");
        }
        auto val=qalt_os::env_str("TC_PREFILL_THRESHOLD");
        if(!val.empty()){
            require(val.size()<12,"invalid threshold");threshold=std::stoi(val);
            require(threshold>=1&&threshold<=U*B,"invalid threshold");
        }
        if(qalt_os::env_str("TC_FUSED_PREFILL")=="0")fusedLimit=0;
        else{
            val=qalt_os::env_str("TC_FUSED_PREFILL_MAX");
            if(!val.empty()){
                fusedLimit=std::stoi(val);
                require(fusedLimit>=1&&fusedLimit<=CHUNK,"invalid fused prefill limit");
            }
        }
        ok(cublasCreate(&blas));ok(cublasSetStream(blas,s));
        // Resolve the lazy cuBLAS kernels at model load, before first TTFT.
        auto a=(__half*)space.ptr;
        check(cudaMemsetAsync(a,0,2*512*512*sizeof(__half),s));
        gemm(a,a+512*512,(float*)(a+2*512*512),512,512,512,512);
        check(cudaStreamSynchronize(s));
        times.next=0;
    }
    ~TensorPrefill(){cublasDestroy(blas);}
    template<class T>
    void dequant(const Byte* p,const Byte* up,T* dst,int q,int size){
        dim3 grid((size+2047)/2048,up?2:1);
        switch(q){
#define UNPACK(Q) case Q: unpackTC<Q><<<grid,256,0,s>>>(p,up,dst,size);break
            UNPACK(0);UNPACK(8);UNPACK(13);UNPACK(16);UNPACK(17);UNPACK(18);UNPACK(19);UNPACK(22);UNPACK(29);UNPACK(30);
#undef UNPACK
            default:throw std::runtime_error("unsupported tensor format");
        }
    }
    template<class T>
    void gemm(const T* a,const T* b,float* c,int m,int n,int k,int ldc,int groups=1){
        float one=1,zero=0;
        constexpr auto dtype=(std::is_same<T,__half>::value)?CUDA_R_16F:CUDA_R_16BF;
        times.startGemm(s);
        if(groups==1)ok(cublasGemmEx(blas,CUBLAS_OP_T,CUBLAS_OP_N,m,n,k,&one,a,dtype,k,b,dtype,k,&zero,
            c,CUDA_R_32F,ldc,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
        else ok(cublasGemmStridedBatchedEx(blas,CUBLAS_OP_T,CUBLAS_OP_N,m,n,k,&one,a,dtype,k,m*k,
            b,dtype,k*groups,k,&zero,c,CUDA_R_32F,ldc,m,groups,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
        // The smaller BF16 significand can change which gates saturate.
        // Retain first-order rounding residuals for BF16 expert products.
        if constexpr(std::is_same<T,__nv_bfloat16>::value){
            for(int i=0;i<2;i++)ok(cublasGemmEx(blas,CUBLAS_OP_T,CUBLAS_OP_N,m,n,k,&one,
                a+(i?m*k:0),dtype,k,b+(i?0:n*k),dtype,k,&one,c,CUDA_R_32F,ldc,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
        }
        times.stopGemm(s);
    }
    void project(const Byte* p,const float* x,float* y,int k,int m,int n,int q=13,int groups=1,
                 int stride=stridePF,int outStride=stridePF){
        auto a=(__half*)space.ptr,b=a+k*m;
        dequant(p,nullptr,a,q,m*k);
        if(stride==stridePF)gatherTC<<<dim3((k*groups+255)/256,n),256,0,s>>>(x,b,k*groups,nullptr);
        else gatherTC<<<dim3((k+255)/256,n),256,0,s>>>(x,b,k,nullptr,stride);
        gemm(a,b,y,m/groups,n,k,outStride,groups);
    }
    void route(const Byte* p,Work* w,const float* bias,Route* routes,const Byte* mask,int n,int kind=30){
        project(p,w->x,w->score,D,N,n,kind);
        rankTC<<<n,128,0,s>>>(w,bias,routes,mask);
    }
    RowMap* append(const Item* items,int n){
        require(mapped+n<=CHUNK*K,"expert map overflow");
        auto host=(RowMap*)hostMap.ptr+mapped;
        auto map=(RowMap*)mapping.ptr+mapped;
        for(int j=0;j<n;j++)host[j]={items[j/B].pos[j%B],items[j/B].slot[j%B]};
        mapped+=n;
        return map;
    }
    void publish(){
        if(mapped)check(cudaMemcpyAsync(mapping.ptr,hostMap.ptr,mapped*sizeof(RowMap),cudaMemcpyHostToDevice,s));
    }
    // Explicit precision requests always use the tensor-core implementation.
    template<class T>
    void expert(const Byte* const* p,int gate,int down,const RowMap* map,int n,Work* w){
        constexpr int limbs=(std::is_same<T,__nv_bfloat16>::value)?2:1;
        auto a=(T*)space.ptr,b=a+limbs*2*H*D;
        auto c=(float*)(b+limbs*D*CHUNK);
        gatherTC<<<dim3(D/256,n),256,0,s>>>(w->x,b,D,map);
        dequant(p[0],p[1],a,gate,H*D);
        gemm(a,b,c,2*H,n,D,2*H);
        activateTC<<<dim3(H/256,n),256,0,s>>>(c,b);
        dequant(p[2],nullptr,a,down,H*D);
        gemm(a,b,c,D,n,H,D);
        scatterTC<<<dim3(D/256,n),256,0,s>>>(w,c,map);
    }
    static bool fusedType(int q){
        return q==13||q==16||q==17||q==18||q==19||q==22||q==29;
    }
    template<bool Gate,int TM>
    void fusedProject(int type,const Byte* p,const Byte* up,const Q81* x,float* hidden,
                      Work* w,const RowMap* map,int n){
        dim3 grid((n+TM-1)/TM,(Gate?H:D)/4);
        switch(type){
#define FUSED(Q) case Q: fusedExpertTC<Q,Gate,TM><<<grid,128,0,s>>>(p,up,x,hidden,w,map,n);break
            FUSED(13);FUSED(16);FUSED(17);FUSED(18);FUSED(19);FUSED(22);FUSED(29);
#undef FUSED
            default:throw std::runtime_error("unsupported fused prefill type");
        }
    }
    template<int TM>
    void fusedExpert(const Byte* const* p,int gate,int down,const RowMap* map,int n,Work* w){
        // Gate/up retires on s before quantRows reuses the larger Q81 buffer.
        static_assert(D>=H&&D%256==0&&H%256==0);
        static_assert(CHUNK*((D/32)*sizeof(Q81)+H*sizeof(float))<=spaceBytes);
        auto x=(Q81*)space.ptr;
        auto hidden=(float*)(x+n*(D/32));
        gatherQ81TC<<<dim3(D/256,n),256,0,s>>>(w,map,x);
        fusedProject<true,TM>(gate,p[0],p[1],x,hidden,nullptr,nullptr,n);
        quantRows<<<dim3(H/256,n),256,0,s>>>(hidden,x,H,H);
        fusedProject<false,TM>(down,p[2],nullptr,x,nullptr,w,map,n);
    }
    void expert(const Byte* const* p,int gate,int down,const RowMap* map,int n,Work* w){
        if(!map||n>fusedLimit||!fusedType(gate)||!fusedType(down))
            return expert<__half>(p,gate,down,map,n,w);
        if(n<=4)fusedExpert<4>(p,gate,down,map,n,w);
        else if(n<=8)fusedExpert<8>(p,gate,down,map,n,w);
        else fusedExpert<16>(p,gate,down,map,n,w);
    }
    // INT8 batches. The quantized token table and the batch rows live behind the
    // widest FP16 expert layout, so both paths can serve one layer.
    static constexpr int i8Rows=2*CHUNK;
    static constexpr size_t i8Start=176*MiB,i8Row=D+D/8+D/64;
    static_assert(i8Start>=size_t(2)*(2*H*D+D*CHUNK)*sizeof(__half)+std::max(2*H,D)*CHUNK*sizeof(float));
    static_assert(i8Start+(CHUNK+i8Rows)*i8Row+size_t(i8Rows)*H*sizeof(float)<=spaceBytes);
    static_assert(D/8==D/32*sizeof(float)&&D/64==D/256*sizeof(float));
    static I8Tokens tokensI8(Byte* p,int rows){
        return {(int2*)p,(float*)(p+size_t(rows)*D),(float*)(p+size_t(rows)*(D+D/8))};
    }
    struct I8Queue {I8Batch batch; int jobs=0,rows=0,widest=0;} queues[classesI8];
    int tableRows=0,gateType=0,downType=0;
    bool beginExperts(int gate,int down,int n){
        // An exception may have left jobs of another layer behind.
        for(auto& q:queues)q.jobs=q.rows=q.widest=0;
        tableRows=n;gateType=gate;downType=down;
        return int8Experts&&typeI8(gate)&&typeI8(down);
    }
    void flushExperts(Work* w,int cls){
        auto& q=queues[cls];
        if(!q.jobs)return;
        const auto table=tokensI8(space.ptr+i8Start,CHUNK),x=tokensI8(space.ptr+i8Start+CHUNK*i8Row,i8Rows);
        const auto hidden=(float*)(space.ptr+i8Start+(CHUNK+i8Rows)*i8Row);
        // Every expert reads the same token activations. Quantize them once per layer.
        if(tableRows)tableI8<<<dim3(D/256,tableRows),256,0,s>>>(w->x,table,D,stridePF);
        tableRows=0;
        const int strips=(q.widest+capacityI8[cls]-1)/capacityI8[cls];
        tilesI8<<<dim3(D/256,(q.widest+7)/8,q.jobs),256,0,s>>>(q.batch,table,x,D);
        launchI8<true>(gateType,cls,q.batch,strips,q.jobs,x,hidden,w,s);
        // The gate has consumed the D tiles. Reuse their rows for the H tiles.
        hiddenI8<<<dim3(H/256,q.rows),256,0,s>>>(hidden,x,H);
        launchI8<false>(downType,cls,q.batch,strips,q.jobs,x,nullptr,w,s);
        q.jobs=q.rows=q.widest=0;
    }
    void flushExperts(Work* w){for(int c=0;c<classesI8;c++)flushExperts(w,c);}
    // Experts with a similar token count share one launch. Their parts slots are disjoint.
    void queueExpert(const Byte* const* p,const RowMap* map,int n,Work* w){
        int cls=0;while(cls<classesI8-1&&n>capacityI8[cls])++cls;
        auto& q=queues[cls];
        const int rows=(n+7)/8*8;
        if(q.jobs==I8Batch::limit||q.rows+rows>i8Rows)flushExperts(w,cls);
        q.batch.job[q.jobs++]={{p[0],p[1],p[2]},map,n,q.rows};
        q.rows+=rows;q.widest=std::max(q.widest,n);
    }
    template<class Block>
    void attention(int l,const Block& b,int pos,int n,PrefillRow* t,Timeline* kv,const Banks& banks,
                   const float* freq,Work* w,const float* fn,Residual* r,Byte* eg,bool capture,bool q3=false,bool bankOnly=false){
        dim3 grid(D/256,n);
        // Captures still need the row copy of the residual.
        const bool fused=fusedNorm&&!capture;
        constexpr int hStride=sizeof(Residual)/4;
        static_assert(sizeof(Residual)%4==0&&sizeof(Mix)==96);
        if(fused)moveMix<false><<<n,24,0,s>>>(t,r);
        else swapResidual<false><<<grid,256,0,s>>>(t,r,w,capture);
        if(b.eg){
            check(cudaMemcpy2DAsync(t->eg,sizeof(Work),eg,sizeof(t->eg),sizeof(t->eg),n,cudaMemcpyHostToDevice,s));
            decodeEngram(t,n,q3,s);
            project(b.eg,t->egx,t->egkv,6144,5*D,n);
            if(fused)augmentAt<<<dim3(4,n),256,0,s>>>(t,r->h,hStride,b.en);
            else augment<<<dim3(4,n),256,0,s>>>(t,b.en);
            times.mark(s,PrefillTimes::Embed);
        }
        if(fused)launchMixNorm<false>(t,r->h,hStride,b.af,b.as,b.ab,b.an,w,n,s);
        else mixNorm<false><<<dim3(25,n),256,0,s>>>(t,b.af,b.as,b.ab,b.an,w);
        if(!bankOnly){
            project(b.qa,t->x,t->qr,D,1280,n,8);
            norm<<<dim3(1,n),256,0,s>>>(t->qr,b.qn,1280,stridePF);
            project(b.qb,t->qr,t->q,1280,32768,n);
        }
        project(b.kv,t->x,t->key,D,HD,n,8);
        norm<<<dim3(1,n),256,0,s>>>(t->key,b.kn,HD,stridePF);
        if(!bankOnly&&!fused)rotate<<<dim3(64,n),512,0,s>>>(t->q,freq,pos,0,false,nullptr,nullptr,stridePF);
        times.mark(s,PrefillTimes::Dense);
        int src=l<8?0:l<14?1:l<20?2:3,ratio=l<20?2:1;
        if(b.ck){
            project(b.ck,t->x,t->c,D,HD,n,30);
            int first=pos/ratio,rows=(pos+n)/ratio-first;
            if(b.cg){
                project(b.cg,t->x,t->g,D,HD,n,30);
                if(rows)compressTC<<<rows,HD,0,s>>>(t,kv,src,pos,false);
                // Preserve all live even positions for short prefix rewinds.
                int start=(std::max(pos,pos+n-RING_CAP)+1)&~1;
                int keep=(pos+n-start+1)/2;
                if(keep)compressTC<<<keep,HD,0,s>>>(t+start-pos,kv,src,start,true);
            }
            if(rows){
                auto c=t[ratio-1-pos%ratio].c;
                auto key=banks.indexKeys[src][first].x;
                norm<<<dim3(1,rows),256,0,s>>>(c,b.cn,HD,stridePF*ratio);
                project(b.ik,c,key,HD,128,rows,30,1,stridePF*ratio,128);
                norm<<<dim3(1,rows),256,0,s>>>(key,b.ikNorm,128,128);
                indexRound<<<dim3(1,rows),128,0,s>>>(key,freq,first*ratio,128,ratio);
                rotate<<<dim3(1,rows),512,0,s>>>(c,freq,first*ratio,2,false,nullptr,banks.longkv[src]+first,stridePF*ratio,ratio);
            }
        }
        if(bankOnly){
            // Layer 20 is the last source of global keys. Future queries also
            // need its last local window, but no earlier decoder outputs.
            require(l==20&&b.ck&&b.ik&&!b.eg,"invalid CED source");
            int rows=std::min(n,W),first=n-rows;
            rotate<<<dim3(1,rows),512,0,s>>>((t+first)->key,freq,pos+first,1,false,
                kv->ring[l],nullptr,stridePF,1,pos+first);
            check(cudaGetLastError());
            return;
        }
        if(b.iq&&(pos+n)/ratio>TOP){
            project(b.iq,t->qr,t->indexQ[0],1280,4096,n,30);
            project(b.iw,t->x,t->indexWeights,D,32,n,30);
            indexRound<<<dim3(32,n),128,0,s>>>(t->indexQ[0],freq,pos,stridePF);
            constexpr int idxStep = (spaceBytes / (sizeof(float) * (size_t(CTX) + size_t(CTX / BLOCK_KEYS)))) < 512
                ? int(spaceBytes / (sizeof(float) * (size_t(CTX) + size_t(CTX / BLOCK_KEYS))))
                : 512;
            static_assert(idxStep >= 1);
            const bool compact=sparkIndex||int8Index;
            IndexTilePlan plan=int8Index?planIndexTileI8(pos,n,ratio,l,spaceBytes)
                :sparkIndex?planIndexTile(pos,n,ratio,l,spaceBytes):IndexTilePlan{0,idxStep};
            for(int i=plan.start;i<n;i+=plan.step){
                int z=std::min(n-i,plan.step),count=(pos+i+z)/ratio;
                if(count<=TOP)continue;
                auto scores=(float*)space.ptr;
                bool useBlocks=l==20&&count>KEEP_BLOCKS*BLOCK_KEYS;
                int blockStride=compact?(count+BLOCK_KEYS-1)/BLOCK_KEYS:(CTX/BLOCK_KEYS);
                size_t scoresFloats=compact?size_t(z)*size_t(count):size_t(idxStep)*size_t(CTX);
                if(compact&&useBlocks){
                    size_t alignedEnd=(scoresFloats+31)&~size_t(31);
                    if(alignedEnd+size_t(z)*size_t(blockStride)<=spaceBytes/sizeof(float))
                        scoresFloats=alignedEnd;
                }
                size_t end=scoresFloats+(useBlocks?size_t(z)*size_t(blockStride):0);
                // Packed INT8 tiles follow the score and block matrices.
                const size_t packed=(end+3)&~size_t(3);
                if(int8Index)end=packed+indexI8Scratch(count,z);
                require(end<=spaceBytes/sizeof(float),"index scratch overflow");
                auto blocks=scores+scoresFloats;
                bool fullScoring=l<=20||count<=KEEP_BLOCKS*BLOCK_KEYS;
                if(int8Index)
                    launchScoresI8(t+i,kv,banks.indexKeys[src],src,pos+i,ratio,l,z,count,scores,count,scores+packed,s);
                else if(sparkIndexTile&&fullScoring&&z>=4)
                    launchScoresTiled(t+i,kv,src,pos+i,ratio,z,count,scores,count,s);
                else
                    scoresTC<<<dim3((count+3)/4,z),128,0,s>>>(t+i,kv,src,pos+i,ratio,l,scores,count);
                if(useBlocks){
                    blocksTC<<<dim3((count+2047)/2048,z),256,0,s>>>(scores,blocks,count,pos+i,blockStride);
                    indexSelect<<<z,512,0,s>>>(blocks,0,nullptr,kv->candidates[0],blockStride,pos+i,1,kv);
                }
                indexSelect<<<z,512,0,s>>>(scores,0,nullptr,nullptr,count,pos+i,ratio,kv);
            }
        }
        // Publish at most W new keys at once, preserving the preceding W
        // in the physical 2W ring. Every query masks future and padded rows.
        // Tiles below W repeat nothing: keys and values stay in L2 between the two products.
        for(int i=0;i<n;i+=attnTile){
            int z=std::min(n-i,attnTile),at=pos+i;
            auto row=t+i;
            rotate<<<dim3(1,z),512,0,s>>>(row->key,freq,at,1,false,kv->ring[l],nullptr,stridePF,1,at);
            int width=(std::min(W,at+z)+(l<2?0:std::min(TOP,(at+z)/ratio))+15)/16*16;
            auto a=(__half*)space.ptr,q=a+z*width*HD,p=q+z*64*HD;
            auto scores=(float*)(p+z*64*width);
            packKVTC<<<dim3(width,z),HD/2,0,s>>>(kv,at,l,src,a,width);
            if(fused)launchRotateGather(row->q,freq,at,q,z,stridePF,s);
            else gatherTC<<<dim3(128,z),256,0,s>>>(row->q,q,64*HD,nullptr);
            float scale=1.f/sqrtf(float(HD)),one=1,zero=0;
            times.startGemm(s);
            ok(cublasGemmStridedBatchedEx(blas,CUBLAS_OP_T,CUBLAS_OP_N,width,64,HD,&scale,
                a,CUDA_R_16F,HD,width*HD,q,CUDA_R_16F,HD,64*HD,&zero,scores,CUDA_R_32F,width,width*64,
                z,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
            times.stopGemm(s);
            probsTC<<<dim3(64,z),256,0,s>>>(scores,p,b.sink,at,l,width);
            times.startGemm(s);
            ok(cublasGemmStridedBatchedEx(blas,CUBLAS_OP_N,CUBLAS_OP_N,HD,64,width,&one,
                a,CUDA_R_16F,HD,width*HD,p,CUDA_R_16F,width,width*64,&zero,row->q,CUDA_R_32F,HD,stridePF,
                z,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
            times.stopGemm(s);
        }
        if(fused){
            times.mark(s,PrefillTimes::Attn);
            // Same layout as project(): 8 groups of 4096 inputs behind the FP16 matrix.
            auto a=(__half*)space.ptr,x=a+size_t(4096)*8192;
            dequant(b.oa,nullptr,a,13,4096*8192);
            launchRotateRoundGather(t->q,freq,pos,x,n,stridePF,s);
            gemm(a,x,t->oa,1024,n,4096,stridePF,8);
        }else{
            rotate<<<dim3(64,n),512,0,s>>>(t->q,freq,pos,1,true,nullptr,nullptr,stridePF);
            times.mark(s,PrefillTimes::Attn);
            project(b.oa,t->q,t->oa,4096,8192,n,13,8);
        }
        project(b.ob,t->oa,t->tmp,8192,D,n);
        if(fused){
            expandAt<<<grid,256,0,s>>>(t,r->h,hStride);
            launchMixNorm<true>(t,r->h,hStride,b.ff,b.fs,b.fb,fn,w,n,s);
            moveMix<true><<<n,24,0,s>>>(t,r);
        }else{
            expand<<<grid,256,0,s>>>(t->h,&t->a,t->tmp,stridePF);
            mixNorm<true><<<dim3(25,n),256,0,s>>>(t,b.ff,b.fs,b.fb,fn,w);
            swapResidual<true><<<grid,256,0,s>>>(t,r,w,capture);
        }
        check(cudaGetLastError());
    }
};
}
