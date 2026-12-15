#pragma once
namespace qalt {
using namespace tc;
#include "iq3s.cuh"
__device__ inline float sigmoid(float x){return 1.f/(1.f+expf(-x));}
__device__ inline float silu(float x){return x*sigmoid(x);}
__device__ inline float nonlin(int q){
    // IQ4_NL codebook, indexed in registers (little-endian signed bytes).
    unsigned lo=q<8?0xbfad9881u:0x26190d01u;
    unsigned hi=q<8?0xf6eaddcfu:0x71594535u;
    return float((signed char)__byte_perm(lo,hi,q&7));
}
__device__ __forceinline__ float scalar(const Byte* p,int t,int j){
    if(t==30)return __uint_as_float(unsigned(u16(p+2*j))<<16);
    if(t==0)return ((const float*)p)[j];
    if(t==1)return f16(u16(p+2*j));
    if(t==8){p+=34*(j/32);return f16(u16(p))*((const signed char*)p)[2+j%32];}
    if(t==42){p+=18*(j/64);return f16(u16(p))*(int((p[2+(j%64)/4]>>(2*(j%4)))&3)-1);}
    if(t==20){p+=18*(j/32);return f16(u16(p))*nonlin((p[2+j%16]>>(4*((j/16)%2)))&15);}
    int g=(j/32)%8,k=j%32;
    if(t==23){
        p+=136*(j/256);
        int s=((p[4+g/2]>>(4*(g%2)))&15)|(((u16(p+2)>>(2*g))&3)<<4);
        return f16(u16(p))*(s-32)*nonlin((p[8+16*g+k%16]>>(4*(k/16)))&15);
    }
    if(t==14){
        p+=210*(j/256);
        int h=g%4;
        int lo=(p[64*(g/4)+32*(h%2)+k]>>(4*(h/2)))&15;
        int hi=(p[128+32*(g/4)+k]>>(2*h))&3;
        return f16(u16(p+208))*((const signed char*)p)[192+2*g+k/16]*(lo+16*hi-32);
    }
    if(t==12){
        p+=144*(j/256);
        auto s=p+4;
        int a=g<4?s[g]&63:(s[g+4]&15)|((s[g-4]>>6)<<4);
        int b=g<4?s[g+4]&63:(s[g+4]>>4)|((s[g]>>6)<<4);
        return f16(u16(p))*a*((p[16+32*(g/2)+k]>>(4*(g%2)))&15)-f16(u16(p+2))*b;
    }
    // IQ3_S has independent signs and an extra high bit per four weights.
    p+=110*(j/256);
    int ix=p[2+g*8+k/4]+256*((p[66+g]>>(k/4))&1);
    int a=(iq3s_grid[ix]>>(8*(k%4)))&255;
    int s=1+2*((p[106+g/2]>>(4*(g%2)))&15);
    return f16(u16(p))*s*(((p[74+4*g+k/8]>>(k%8))&1)?-a:a);
}
// Eight consecutive channels per lane. Superblocks have 2-byte alignment
// (98/110/210 bytes), so only use wider loads where the layout permits it.
template<int Q> __device__ __forceinline__ void channels(const Byte* p,int i,float* v){
    [[maybe_unused]] int lane=(i/8)%32,g=lane/4,k=i%32;
    if constexpr(Q==13||Q==16||Q==17||Q==18||Q==22){
        constexpr int bytes=Q==13?176:Q==16?66:Q==17?74:Q==18?98:82;
        unpack8<Q>(p+i/256*bytes,lane,v);
    }else if constexpr(Q==30){
        auto a=__ldg((const uint4*)p+i/8);
        unsigned u[]={a.x,a.y,a.z,a.w};
        #pragma unroll
        for(int j=0;j<4;j++){
            v[2*j]=__uint_as_float(u[j]<<16);
            v[2*j+1]=__uint_as_float(u[j]&0xffff0000u);
        }
    }else if constexpr(Q==21){
        p+=110*(i/256);
        float scale=f16(u16(p))*(1+2*((p[106+g/2]>>(4*(g%2)))&15));
        int signs=p[74+lane],ix=u16(p+2+2*lane),hi=p[66+g]>>(2*(lane%4));
        #pragma unroll
        for(int h=0;h<2;h++){
            unsigned code=__ldg(iq3s_grid+((ix>>(8*h))&255)+256*((hi>>h)&1));
            #pragma unroll
            for(int j=0;j<4;j++){
                int a=(code>>(8*j))&255;
                v[4*h+j]=scale*((signs>>(4*h+j))&1?-a:a);
            }
        }
    }else if constexpr(Q==42){
        p+=18*(i/64);
        float scale=f16(u16(p));
        unsigned bits=u16(p+2+2*((i/8)%8));
        #pragma unroll
        for(int j=0;j<8;j++)v[j]=scale*(int((bits>>(2*j))&3)-1);
    }else if constexpr(Q==8){
        p+=34*(i/32);
        float scale=f16(u16(p));
        #pragma unroll
        for(int j=0;j<4;j++){
            int q=u16(p+2+k+2*j);
            v[2*j]=scale*(signed char)q;v[2*j+1]=scale*(signed char)(q>>8);
        }
    }else if constexpr(Q==14){
        p+=210*(i/256);
        int h=g%4;
        float scale=f16(u16(p+208))*((const signed char*)p)[192+2*g+k/16];
        #pragma unroll
        for(int j=0;j<4;j++){
            int lo=(u16(p+64*(g/4)+32*(h%2)+k+2*j)>>(4*(h/2)))&0x0f0f;
            int hi=(u16(p+128+32*(g/4)+k+2*j)>>(2*h))&0x0303;
            int q=lo|(hi<<4);
            v[2*j]=scale*((q&63)-32);v[2*j+1]=scale*((q>>8)-32);
        }
    }else if constexpr(Q==20||Q==23){
        float scale;
        if constexpr(Q==20){p+=18*(i/32);scale=f16(u16(p));p+=2;}
        else{
            p+=136*(i/256);
            int a=((p[4+g/2]>>(4*(g%2)))&15)|(((u16(p+2)>>(2*g))&3)<<4);
            scale=f16(u16(p))*(a-32);p+=8+16*g;
        }
        #pragma unroll
        for(int j=0;j<4;j++){
            unsigned q=u16(p+k%16+2*j)>>(4*(k/16));
            v[2*j]=scale*nonlin(q&15);v[2*j+1]=scale*nonlin((q>>8)&15);
        }
    }else{
        #pragma unroll
        for(int j=0;j<8;j++)v[j]=scalar(p,Q,i+j);
    }
}
template<int Q> __device__ __forceinline__ float fixedDot(const Byte* p,int n,const float* x){
    float a=0;
    #pragma unroll 2
    for(int i=8*(threadIdx.x%32);i<n;i+=256){
        float v[8];channels<Q>(p,i,v);
        a+=consume8(v,x+i);
    }
    return sum32(a);
}
#define QW_TYPES(F) F(30) F(8) F(12) F(13) F(14) F(16) F(17) F(18) F(20) F(21) F(22) F(23) F(42)
template<int Q>
__global__ void rows(const Byte* w,int stride,int cols,int count,const float* x,float* y,int sx,int sy,int batch){
    int r=blockIdx.x*4+threadIdx.x/32;
    if(r>=count)return;
    auto p=w+size_t(r)*stride;
    int lane=threadIdx.x%32;
    if(gridDim.y==1&&batch>1){
        float sums[8]={};
        for(int i=8*lane;i<cols;i+=256){
            float v[8];channels<Q>(p,i,v);
            #pragma unroll
            for(int t=0;t<8;t++)if(t<batch)sums[t]+=consume8(v,x+t*sx+i);
        }
        #pragma unroll
        for(int t=0;t<8;t++)if(t<batch){
            float v=sum32(sums[t]);
            if(!lane)y[t*sy+r]=v;
        }
    }else{
        float v=fixedDot<Q>(p,cols,x+blockIdx.y*sx);
        if(!lane)y[blockIdx.y*sy+r]=v;
    }
}
__device__ inline float blockSum(float);
__global__ void longRows(const Byte* w,const float* x,float* y,int cols,int sx,int sy,const Byte* inject=nullptr,float* dst=nullptr,bool activate=false){
    int row=blockIdx.x;
    if(activate&&row>=320){row-=320;w=inject;y=dst;activate=false;}
    w+=2*cols*row;
    x+=blockIdx.y*sx;
    float sum=0;
    for(int i=threadIdx.x;i<cols/8;i+=256){
        auto packed=__ldg((const uint4*)w+i);
        unsigned words[]={packed.x,packed.y,packed.z,packed.w};
        auto a=__ldg((const float4*)x+2*i),b=__ldg((const float4*)x+2*i+1);
        float v[]={a.x,a.y,a.z,a.w,b.x,b.y,b.z,b.w};
        #pragma unroll
        for(int j=0;j<4;j++){
            sum=fmaf(__uint_as_float(words[j]<<16),v[j*2],sum);
            sum=fmaf(__uint_as_float(words[j]&0xffff0000u),v[j*2+1],sum);
        }
    }
    __shared__ float partial[8];
    sum=sum32(sum);
    if(!(threadIdx.x%32))partial[threadIdx.x/32]=sum;
    __syncthreads();
    if(threadIdx.x<32){
        sum=sum32(threadIdx.x<8?partial[threadIdx.x]:0.f);
        if(!threadIdx.x)y[blockIdx.y*sy+row]=activate?silu(.25f*sum):sum;
    }
}

// One 8-lane group per short row, a full CTA for long projections.
template<int N,int K,int T>
__global__ void bfRows(const Byte* matrix,const float* x,float* y,int n,int sx,int sy,
                       const Byte* inject=nullptr,float* extra=nullptr,bool activate=false){
    constexpr int threads=T<32?128:T;
    int r=blockIdx.x*(threads/T)+threadIdx.x/T,t=threadIdx.x%T;
    if(activate&&r>=320){r-=320;matrix=inject;y=extra;activate=false;}
    auto w=(const uint4*)matrix+r*(K/8);
    float sum[N]={};
    #pragma unroll 1
    for(int i=t;i<K/8;i+=T){
        uint4 v=__ldg(w+i);
        unsigned u[]={v.x,v.y,v.z,v.w};
        #pragma unroll
        for(int h=0;h<N;h++)if(h<n){
            auto p=(const float4*)(x+h*sx+8*i);
            auto a=__ldg(p),b=__ldg(p+1);
            float z[]={a.x,a.y,a.z,a.w,b.x,b.y,b.z,b.w};
            #pragma unroll
            for(int j=0;j<4;j++){
                sum[h]=fmaf(__uint_as_float(u[j]<<16),z[2*j],sum[h]);
                sum[h]=fmaf(__uint_as_float(u[j]&0xffff0000u),z[2*j+1],sum[h]);
            }
        }
    }
    if constexpr(T<32){
        #pragma unroll
        for(int h=0;h<N;h++)if(h<n){
            #pragma unroll
            for(int d=T/2;d;d/=2)sum[h]+=__shfl_down_sync(~0u,sum[h],d,T);
            if(!t)y[h*sy+r]=sum[h];
        }
    }else{
        __shared__ float tile[N][T/32];
        #pragma unroll
        for(int h=0;h<N;h++){
            float a=sum32(sum[h]);
            if(!(t%32))tile[h][t/32]=a;
        }
        __syncthreads();
        for(int h=t/32;h<n;h+=T/32){
            float a=sum32(t%32<T/32?tile[h][t%32]:0.f);
            if(!(t%32))y[h*sy+r]=activate?silu(.25f*a):a;
        }
    }
}

template<int N>
inline void mixDown(const Byte* down,const float* x,float* y,int n,int pitch,const Byte* inject,float* extra,cudaStream_t stream){
    bfRows<N,10240,256><<<inject?324:320,256,0,stream>>>(down,x,y,n,pitch,pitch,inject,extra,true);
}
template<int N>
inline void projectBf(const Weight& w,const float* x,float* y,int n,int sx,int sy,cudaStream_t stream){
    if(w.in==320)bfRows<N,320,8><<<w.out/16,128,0,stream>>>(w.ptr,x,y,n,sx,sy);
    else if(w.in==2560)bfRows<N,2560,128><<<w.out,128,0,stream>>>(w.ptr,x,y,n,sx,sy);
    else bfRows<N,10240,256><<<w.out,256,0,stream>>>(w.ptr,x,y,n,sx,sy);
}
inline void projectRows(const Weight& w,const float* x,float* y,int n,int sx,int sy,cudaStream_t stream){
    if(w.type==30&&n<=8&&((w.in==320&&w.out%16==0)||w.in==2560||w.in==10240)){
        if(n==1)projectBf<1>(w,x,y,n,sx,sy,stream);
        else if(n<=5)projectBf<5>(w,x,y,n,sx,sy,stream);
        else projectBf<8>(w,x,y,n,sx,sy,stream);
        return;
    }
    dim3 grid((w.out+3)/4,n<=8?1:n);
    switch(w.type){
#define RUN(Q) case Q: rows<Q><<<grid,128,0,stream>>>(w.ptr,int(w.bytes/w.out),w.in,w.out,x,y,sx,sy,n);break;
    QW_TYPES(RUN)
#undef RUN
    default:throw std::runtime_error("unsupported Qwen projection");
    }
}
__device__ inline float blockSum(float a){
    __shared__ float v[32];
    a=sum32(a);
    if(threadIdx.x%32==0)v[threadIdx.x/32]=a;
    __syncthreads();
    if(threadIdx.x<32){
        float t=sum32(threadIdx.x<blockDim.x/32?v[threadIdx.x]:0.f);
        if(threadIdx.x==0)v[0]=t;
    }
    __syncthreads();
    float s=v[0];__syncthreads();return s;
}
__global__ void norm(const float* x,const float* w,float* y,int n,int stride,int ws,bool l2=false,int pitch=0,int outPitch=0){
    x+=blockIdx.y*pitch;y+=blockIdx.y*(outPitch?outPitch:pitch);
    x+=blockIdx.x*stride;y+=blockIdx.x*stride;
    float a=0;
    for(int j=threadIdx.x;j<n;j+=blockDim.x)a+=x[j]*x[j];
    float scale=rsqrtf(blockSum(a)/(l2?1:n)+1.e-6f);
    for(int j=threadIdx.x;j<n;j+=blockDim.x)y[j]=x[j]*scale*(w?w[blockIdx.x*ws+j]:1.f);
}
}
