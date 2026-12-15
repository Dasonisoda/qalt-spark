#pragma once
// Included inside tc after Work. Each warp quantizes 32 activations. A
// Q8_1 record also holds the scaled sum for Q5_K's minimum correction.
__device__ __forceinline__ void pack32(const float* x,signed char* dst,__half2* ds){
    int lane=threadIdx.x%32;
    float v=x[lane],peak=fabsf(v);
    #pragma unroll
    for(int d=16;d;d/=2)peak=fmaxf(peak,__shfl_xor_sync(~0u,peak,d));
    float scale=peak/127.f;
    int q=scale?__float2int_rn(v/scale):0;
    dst[lane]=static_cast<signed char>(q);
    int sum=__reduce_add_sync(~0u,q);
    if(!lane)*ds=__floats2half2_rn(scale,scale*sum);
}
__device__ __forceinline__ void pack32(const float* x,Q81* dst){
    pack32(x,reinterpret_cast<signed char*>(dst->q),&dst->ds);
}
__global__ void quantRows(const float* in,Q81* out,int n,int stride){
    int b=blockIdx.x*8+threadIdx.x/32;
    pack32(in+blockIdx.y*stride+b*32,out+blockIdx.y*(n/32)+b);
}
__global__ void quantWork(Work* w){
    auto& t=w[blockIdx.y];
    int b=blockIdx.x*8+threadIdx.x/32;
    pack32(t.x+32*b,t.qx+b);
}
__global__ void quantHidden(Work* w,const __grid_constant__ Group group){
    auto& it=group.items[blockIdx.y];
    int i=blockIdx.z;
    if(i>=it.size)return;
    auto& t=w[it.pos[i]];
    int b=it.slot[i]*(H/32)+blockIdx.x*8+threadIdx.x/32;
    pack32(t.hidden+32*b,t.qh+b);
}
template<int Q>
__device__ __forceinline__ IntTile ints(const Byte* p,int b,int lane){
    constexpr int stride=Q==8?272:Q==19?50:Q==29?56:Q==16?66:Q==17?74:Q==18?98:Q==22?82:176;
    IntTile v;
    unpack8<Q,true>(p+b*stride,lane,nullptr,&v);
    return v;
}
template<int Q>
__device__ __forceinline__ float dotQ(IntTile w,const Q81& x,int lane){
    int j=(lane%4)*2;
    int a=x.q[j],b=x.q[j+1];
    int v=__dp4a(w.b,b,__dp4a(w.a,a,0));
    float2 ds=__half22float2(x.ds);
    if constexpr(Q==13)return w.scale*ds.x*v+(j==0?w.bias*ds.y:0);
    if constexpr(Q==19||Q==29){
        int sum=__dp4a(0x01010101,b,__dp4a(0x01010101,a,0));
        return ds.x*(w.scale*v+w.bias*sum);
    }
    return w.scale*ds.x*v;
}
// The row is traversed once per register tile. Each warp evaluates eight
// weights per lane, retaining their integer representation across columns.
template<int Q,int M>
__global__ void mmqDense(const Byte* p,const Q81* x,float* y,int n,int count,int stride,bool sliced){
    int row=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;
    int offset=sliced?(row/1024)*(4096/32):0;
    int step=(sliced?32768:n)/32;
    float sum[M]={};
    for(int b=0;b<n/256;b++){
        auto v=ints<Q>(p,row*(n/256)+b,lane);
        #pragma unroll
        for(int k=0;k<M;k++)if(k<count)
            sum[k]+=dotQ<Q>(v,x[k*step+offset+8*b+lane/4],lane);
    }
    #pragma unroll
    for(int k=0;k<M;k++)if(k<count){
        float r=sum32(sum[k]);
        if(!lane)y[k*stride+row]=r;
    }
}
// MLA Q-A and KV consume the same activation. Quantize it once, and
// dispatch both projections in a single grid across the verifier rows.
template<int M>
__global__ void mmqQKV(const Byte* qa,const Byte* kv,const Q81* x,float* q,float* key,
                       int count,int stride){
    int row=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;
    bool isKey=row>=1280;
    if(isKey)row-=1280;
    float sum[M]{};
    #pragma unroll 2
    for(int b=0;b<D/256;b++){
        auto v=ints<8>(isKey?kv:qa,row*(D/256)+b,lane);
        #pragma unroll
        for(int k=0;k<M;k++)if(k<count)
            sum[k]+=dotQ<8>(v,x[k*(D/32)+8*b+lane/4],lane);
    }
    #pragma unroll
    for(int k=0;k<M;k++)if(k<count){
        float r=sum32(sum[k]);
        if(!lane)(isKey?key:q)[k*stride+row]=r;
    }
}
inline void fastQKV(const Byte* qa,const Byte* kv,const float* x,float* q,float* key,
                    int rows,int stride,Q81* tmp,cudaStream_t s){
    quantRows<<<dim3(D/256,rows),256,0,s>>>(x,tmp,D,stride);
    constexpr int blocks=(1280+512)/4;
    if(rows==1)mmqQKV<1><<<blocks,128,0,s>>>(qa,kv,tmp,q,key,rows,stride);
    else if(rows<=4)mmqQKV<4><<<blocks,128,0,s>>>(qa,kv,tmp,q,key,rows,stride);
    else mmqQKV<B><<<blocks,128,0,s>>>(qa,kv,tmp,q,key,rows,stride);
}
#include "spark_q5.cuh"
inline void fastDense(const Byte* p,const float* x,float* y,int n,int m,int kind,
                      int count,int stride,Q81* tmp,cudaStream_t s){
    static const bool spark=qalt_os::env_str("TC_SPARK_Q5")=="1";
    if(spark&&sparkDense(p,x,y,n,m,kind,count,stride,tmp,s))return;
    int input=kind==113?32768:n;
    quantRows<<<dim3(input/256,count),256,0,s>>>(x,tmp,input,stride);
#define MM(Q,T) mmqDense<Q,T><<<m/4,128,0,s>>>(p,tmp,y,n,count,stride,kind==113)
    if(kind==8){
        if(count==1)MM(8,1);else MM(8,B);
    }else{
        if(count==1)MM(13,1);else if(count==2)MM(13,2);else if(count<=4)MM(13,4);else MM(13,B);
    }
#undef MM
}
template<int Q,bool gate,int M>
__global__ void mmqExpert(const __grid_constant__ Group group,Work* w){
    auto& it=group.items[blockIdx.y];
    int row=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;
    constexpr int n=gate?D:H;
    const Q81* x[M];
    float a[M]={};[[maybe_unused]] float u[M]={};
    #pragma unroll
    for(int k=0;k<M;k++){
        auto& t=w[it.pos[k]];
        x[k]=gate?t.qx:t.qh+it.slot[k]*(H/32);
    }
    for(int b=0;b<n/256;b++){
        int index=row*(n/256)+b;
        auto v=ints<Q>(it.p[gate?0:2],index,lane);
        [[maybe_unused]] IntTile up;
        if constexpr(gate)up=ints<Q>(it.p[1],index,lane);
        #pragma unroll
        for(int k=0;k<M;k++)if(M==1||k<it.size){
            auto& q=x[k][b*8+lane/4];
            a[k]+=dotQ<Q>(v,q,lane);
            if constexpr(gate)u[k]+=dotQ<Q>(up,q,lane);
        }
    }
    #pragma unroll
    for(int k=0;k<M;k++)if(M==1||k<it.size){
        auto& t=w[it.pos[k]];
        float v=sum32(a[k]);
        if constexpr(gate){
            float b=fmaxf(-10.f,fminf(10.f,sum32(u[k])));
            v=fminf(10.f,v);
            if(!lane)t.hidden[it.slot[k]*H+row]=v*b/(1.f+expf(-v));
        }else if(!lane)t.parts[it.slot[k]*D+row]=v;
    }
}
template<bool gate>
inline void fastExperts(int type,const Group& g,int count,Work* w,cudaStream_t s){
    int width=1,rows=1;
    for(int i=0;i<count;i++){
        auto& it=g.items[i];
        width=std::max(width,it.size);
        for(int j=0;j<it.size;j++)rows=std::max(rows,1+int(it.pos[j]));
    }
    if constexpr(gate){
        // Shared FFN runs first on each layer. Routed work reuses qx.
        if(g.items[0].slot[0]==K)quantWork<<<dim3(D/256,rows),256,0,s>>>(w);
    }else quantHidden<<<dim3(H/256,count,width),256,0,s>>>(w,g);
    dim3 grid((gate?H:D)/4,count);
    switch(type){
#define SEND(Q) case Q: if(width==1)mmqExpert<Q,gate,1><<<grid,128,0,s>>>(g,w); \
                        else if(width<=5)mmqExpert<Q,gate,5><<<grid,128,0,s>>>(g,w); \
                     else mmqExpert<Q,gate,B><<<grid,128,0,s>>>(g,w);break
        SEND(13);SEND(16);SEND(17);SEND(18);SEND(19);SEND(22);SEND(29);
#undef SEND
        default:throw std::runtime_error("invalid MMQ type");
    }
    check(cudaGetLastError());
}
