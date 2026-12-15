#pragma once
// Included inside tc by mmq.cuh. Opt-in (TC_SPARK_Q5=1) Q5_K x Q8_1 decode
// for GB10. Same weights, __dp4a, rounding and reduction order as mmqDense<13>;
// only loads differ. Activations use the Q81 scratch bytes as two aligned
// arrays, all int8 values and then all half2 scales, in the same total size.
constexpr int sparkQ5Unroll=1; // blocks in flight per warp, see tests/decode_q5.cu
__global__ void sparkQuant(const float* in,signed char* q,__half2* ds,int n,int stride){
    int b=blockIdx.x*8+threadIdx.x/32;
    pack32(in+blockIdx.y*stride+b*32,q+blockIdx.y*n+b*32,ds+blockIdx.y*(n/32)+b);
}
template<int N,int M,bool sliced,int U>
__global__ void sparkQ5(const Byte* p,const uint2* q,const __half2* ds,float* y,int count,int stride){
    constexpr int blocks=N/256,step=sliced?32768:N;
    const int row=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32,g=lane/4,s=lane%4;
    p+=size_t(row)*blocks*176;
    q+=lane;ds+=g;
    if constexpr(sliced){q+=row/1024*(4096/8);ds+=row/1024*(4096/32);}
    float sum[M]={};
    #pragma unroll U
    for(int b=0;b<blocks;b++){
        // Five loads, each lane fetching only the bytes it consumes.
        auto t=p+b*176;
        uint4 h=__ldg(reinterpret_cast<const uint4*>(t));
        uint2 hi=__ldg(reinterpret_cast<const uint2*>(t+16)+s);
        uint2 lo=__ldg(reinterpret_cast<const uint2*>(t+48)+4*(g/2)+s);
        int r=8*(g%4),n4=4*(g&1);
        unsigned a=h.y>>r,c=h.z>>r,e=h.w>>r;
        int mult=g<4?a&63:(e&15)|((a>>2)&48);
        int shift=g<4?c&63:((e>>4)&15)|((c>>2)&48);
        float scale=__fmul_rn(f16(h.x&65535),float(mult));
        float bias=__fmul_rn(-f16(h.x>>16),float(shift));
        // Rotating by g-4 puts plane g at bit 4 of every byte.
        int wa=int(((lo.x>>n4)&0x0f0f0f0fu)|(__funnelshift_r(hi.x,hi.x,g+28)&0x10101010u));
        int wb=int(((lo.y>>n4)&0x0f0f0f0fu)|(__funnelshift_r(hi.y,hi.y,g+28)&0x10101010u));
        #pragma unroll
        for(int k=0;k<M;k++)if(M==1||k<count){
            uint2 x=__ldg(q+k*(step/8)+b*32);
            float2 d=__half22float2(ds[k*(step/32)+b*8]);
            int v=__dp4a(wb,int(x.y),__dp4a(wa,int(x.x),0));
            float z=s?0.f:__fmul_rn(bias,d.y);
            sum[k]=__fadd_rn(sum[k],__fmaf_rn(__fmul_rn(scale,d.x),float(v),z));
        }
    }
    #pragma unroll
    for(int k=0;k<M;k++)if(M==1||k<count){
        float v=sum32(sum[k]);
        if(!lane)y[k*stride+row]=v;
    }
}
template<int N,bool sliced=false,int U=sparkQ5Unroll>
inline void sparkRows(const Byte* p,const float* x,float* y,int m,int count,int stride,
                      Q81* tmp,cudaStream_t s){
    constexpr int input=sliced?32768:N;
    auto q=reinterpret_cast<signed char*>(tmp);
    auto ds=reinterpret_cast<__half2*>(q+size_t(count)*input);
    sparkQuant<<<dim3(input/256,count),256,0,s>>>(x,q,ds,input,stride);
    auto v=reinterpret_cast<const uint2*>(q);
    if(count==1)sparkQ5<N,1,sliced,U><<<m/4,128,0,s>>>(p,v,ds,y,count,stride);
    else if(count==2)sparkQ5<N,2,sliced,U><<<m/4,128,0,s>>>(p,v,ds,y,count,stride);
    else if(count<=4)sparkQ5<N,4,sliced,U><<<m/4,128,0,s>>>(p,v,ds,y,count,stride);
    else sparkQ5<N,B,sliced,U><<<m/4,128,0,s>>>(p,v,ds,y,count,stride);
}
// False means an unlisted shape; nothing was launched and the caller falls back.
inline bool sparkDense(const Byte* p,const float* x,float* y,int n,int m,int kind,
                       int count,int stride,Q81* tmp,cudaStream_t s){
    if(kind==113&&n==4096){sparkRows<4096,true>(p,x,y,m,count,stride,tmp,s);return true;}
    if(kind!=13)return false;
    switch(n){
#define ROWS(N) case N: sparkRows<N>(p,x,y,m,count,stride,tmp,s);return true
        ROWS(1280);ROWS(5120);ROWS(6144);ROWS(8192);
#undef ROWS
    }
    return false;
}
