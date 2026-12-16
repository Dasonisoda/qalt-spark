#pragma once
#include <cstdint>
#include <cstring>

namespace tc {

// Warp-local Sinkhorn balance, bit-identical to balance() so several warps can
// finish distinct tokens in parallel without serializing through warp 0.
__device__ __forceinline__ void balanceWarp(const float* m,const float* scale,const float* bias,Mix* out){
    constexpr float eps=1e-6f;
    int lane=threadIdx.x&31,i=lane&15;
    if(lane<4){
        out->pre[i]=eps+1.f/(1+expf(-(m[i]*scale[0]+bias[i])));
        out->post[i]=2.f/(1+expf(-(m[i+4]*scale[1]+bias[4+i])));
    }
    float z=m[8+i]*scale[2]+bias[8+i],best=z;
    for(int k=1;k<4;k*=2)best=fmaxf(best,__shfl_xor_sync(~0u,best,k));
    z=expf(z-best);
    for(int k=0;k<40;k++){
        int hop=(k%2)?4:1;
        float total=z+__shfl_xor_sync(~0u,z,hop);
        total+=__shfl_xor_sync(~0u,total,2*hop);
        z=k==0?z/total+eps:z/(total+eps);
    }
    if(lane<16)out->comb[i]=z;
}

// Small-batch mixNorm (n<=48): 4 groups of 256 threads per token split the 24
// fn rows (6 each) while sharing h through SM L1, with zero main-loop barriers.
template<bool ffn>
__global__ __launch_bounds__(1024,1)
void mixNormSmall(PrefillRow* t,const float* h,int hStride,const float* fn,
                  const float* scale,const float* bias,const float* norm,Work* w){
    int tok=blockIdx.x,tid=threadIdx.x;
    int g=tid>>8,lane=tid&255,warp=lane>>5,wl=lane&31,gw=tid>>5;
    t+=tok;w+=tok;h+=size_t(tok)*hStride;

    float dot[6]{},cv[D/256]{},sqH=0.f;
    #pragma unroll 1
    for(int j=0;j<4;j++){
        float preJ=ffn?t->a.pre[j]:t->b.pre[j];
        #pragma unroll
        for(int k=0;k<D/256;k++){
            int i0=k*256+lane,i=j*D+i0;
            float z=__ldg(h+i);
            if(!g){
                sqH=fmaf(z,z,sqH);
                cv[k]=fmaf(z,preJ,cv[k]);
            }
            #pragma unroll
            for(int r=0;r<6;r++)dot[r]=fmaf(z,__ldg(fn+size_t(g*6+r)*(4*D)+i),dot[r]);
        }
    }

    __shared__ float sPart[25][8],sM[24],sSq[256];
    #pragma unroll
    for(int r=0;r<6;r++){
        float d=sum32(dot[r]);
        if(!wl)sPart[g*6+r][warp]=d;
    }
    if(!g){
        float s=sum32(sqH);
        if(!wl)sPart[24][warp]=s;
    }
    __syncthreads();

    if(gw<25){
        float v=sum32(wl<8?sPart[gw][wl]:0.f);
        if(!wl){
            if(gw<24)sM[gw]=v;
            else sSq[0]=rsqrtf(v/(4*D)+1e-20f);
        }
    }
    __syncthreads();

    if(!gw){
        float invH=sSq[0];
        if(wl<24)sM[wl]*=invH;
        __syncwarp();
        balanceWarp(sM,scale,bias,ffn?&t->b:&t->a);
    }
    __syncthreads();

    float sq=0.f;
    if(!g){
        #pragma unroll
        for(int k=0;k<D/256;k++){
            float vk=cv[k];
            if constexpr(ffn)t->x[k*256+lane]=vk;
            sq=fmaf(vk,vk,sq);
        }
    }
    if constexpr(ffn){
        if(!g)sSq[lane]=sq;
        __syncthreads();
        if(!gw){
            float a0=sSq[lane]+sSq[lane+128],a1=sSq[lane+32]+sSq[lane+160];
            float a2=sSq[lane+64]+sSq[lane+192],a3=sSq[lane+96]+sSq[lane+224];
            float tot=sum32((a0+a2)+(a1+a3));
            if(!lane)sSq[0]=tot;
        }
        __syncthreads();
        sq=sSq[0];
    }else{
        if(!g){
            float ws=sum32(sq);
            if(!wl)sSq[warp]=ws;
        }
        __syncthreads();
        if(!gw){
            float tot=sum32(lane<8?sSq[lane]:0.f);
            if(!lane)sSq[0]=tot;
        }
        __syncthreads();
        sq=sSq[0];
    }
    if(!g){
        float a=rsqrtf(sq/D+1.e-20f);
        #pragma unroll
        for(int k=0;k<D/256;k++){
            int i0=k*256+lane;
            float nw=__ldg(norm+i0);
            if constexpr(ffn)w->x[i0]=cv[k]*a*nw;
            else t->x[i0]=cv[k]*(a*nw);
        }
    }
}

// Chunk mixNorm (n>48): 256 threads handle TM=4 tokens in registers with zero
// spills, streaming h once (__ldcs keeps fn hot in L2), and exact 256-lane
// j-outer accumulation for bit-identical outputs on every field.
template<bool ffn,int TM=4>
__global__ __launch_bounds__(256,1)
void mixNormBatch(PrefillRow* t,const float* h,int hStride,const float* fn,
                  const float* scale,const float* bias,const float* norm,Work* w,int n){
    int base=blockIdx.x*TM,count=min(TM,n-base);
    if(count<=0)return;
    int lane=threadIdx.x,warp=lane>>5,wl=lane&31;

    float dot[TM][24]{},cv[TM][D/256]{},sqH[TM]{};
    #pragma unroll 1
    for(int j=0;j<4;j++){
        float preJ[TM];
        #pragma unroll
        for(int u=0;u<TM;u++)
            preJ[u]=u<count?(ffn?t[base+u].a.pre[j]:t[base+u].b.pre[j]):0.f;
        #pragma unroll
        for(int k=0;k<D/256;k++){
            int i0=k*256+lane,i=j*D+i0;
            float z[TM];
            #pragma unroll
            for(int u=0;u<TM;u++)
                z[u]=u<count?__ldcs(h+size_t(base+u)*hStride+i):0.f;
            #pragma unroll
            for(int u=0;u<TM;u++){
                sqH[u]=fmaf(z[u],z[u],sqH[u]);
                cv[u][k]=fmaf(z[u],preJ[u],cv[u][k]);
            }
            #pragma unroll
            for(int r=0;r<24;r++){
                float f=__ldg(fn+size_t(r)*(4*D)+i);
                #pragma unroll
                for(int u=0;u<TM;u++)dot[u][r]=fmaf(z[u],f,dot[u][r]);
            }
        }
    }

    __shared__ float sPart[TM][25][8],sM[TM][24],sInvH[TM],sSq[256];
    #pragma unroll
    for(int u=0;u<TM;u++)if(u<count){
        #pragma unroll
        for(int r=0;r<24;r++){
            float d=sum32(dot[u][r]);
            if(!wl)sPart[u][r][warp]=d;
        }
        float s=sum32(sqH[u]);
        if(!wl)sPart[u][24][warp]=s;
    }
    __syncthreads();

    for(int idx=warp;idx<count*25;idx+=8){
        int u=idx/25,r=idx%25;
        float v=sum32(wl<8?sPart[u][r][wl]:0.f);
        if(!wl){
            if(r==24)sInvH[u]=rsqrtf(v/(4*D)+1e-20f);
            else sM[u][r]=v;
        }
    }
    __syncthreads();

    for(int idx=lane;idx<count*24;idx+=256)sM[idx/24][idx%24]*=sInvH[idx/24];
    __syncthreads();

    for(int u=warp;u<count;u+=8)
        balanceWarp(sM[u],scale,bias,ffn?&t[base+u].b:&t[base+u].a);

    #pragma unroll
    for(int u=0;u<TM;u++)if(u<count){
        float sq=0.f;
        #pragma unroll
        for(int k=0;k<D/256;k++){
            float vk=cv[u][k];
            if constexpr(ffn)t[base+u].x[k*256+lane]=vk;
            sq=fmaf(vk,vk,sq);
        }
        if constexpr(ffn){
            sSq[lane]=sq;
            __syncthreads();
            if(lane<32){
                float a0=sSq[lane]+sSq[lane+128],a1=sSq[lane+32]+sSq[lane+160];
                float a2=sSq[lane+64]+sSq[lane+192],a3=sSq[lane+96]+sSq[lane+224];
                float tot=sum32((a0+a2)+(a1+a3));
                if(!lane)sSq[0]=tot;
            }
            __syncthreads();
            sq=sSq[0];
        }else{
            float ws=sum32(sq);
            if(!wl)sSq[warp]=ws;
            __syncthreads();
            if(lane<32){
                float tot=sum32(lane<8?sSq[lane]:0.f);
                if(!lane)sSq[0]=tot;
            }
            __syncthreads();
            sq=sSq[0];
        }
        float a=rsqrtf(sq/D+1.e-20f);
        #pragma unroll
        for(int k=0;k<D/256;k++){
            int i0=k*256+lane;
            float nw=__ldg(norm+i0);
            if constexpr(ffn)w[base+u].x[i0]=cv[u][k]*a*nw;
            else t[base+u].x[i0]=cv[u][k]*(a*nw);
        }
        __syncthreads();
    }
}

template<bool ffn>
inline void launchMixNorm(PrefillRow* t,const float* h,int hStride,const float* fn,
                          const float* scale,const float* bias,const float* norm,Work* w,int n,cudaStream_t s){
    if(n<=0)return;
    if(n<=48)mixNormSmall<ffn><<<n,1024,0,s>>>(t,h,hStride,fn,scale,bias,norm,w);
    else mixNormBatch<ffn,4><<<(n+3)/4,256,0,s>>>(t,h,hStride,fn,scale,bias,norm,w,n);
}

// Fused RoPE (+ optional inverse FP8 round-trip) and FP16 gather.
// Uses explicit fmaf(+-b,sin,__fmul_rn(a,cos)) to match rotate()'s exact FMA order.
template<bool Round>
__global__ void rotateGatherScalarTC(const float* q,const float* freq,int pos,__half* out,int stride){
    q+=size_t(blockIdx.y)*stride+blockIdx.x*HD;
    int i=threadIdx.x;
    float a=__ldcs(q+i),b=__shfl_xor_sync(~0u,a,1);
    if(i>=448){
        float theta=freq[(i-448)/2]*(pos+int(blockIdx.y))*(Round?-1:1);
        a=a*cosf(theta)+(i%2?b:-b)*sinf(theta);
    }
    if constexpr(Round){
        float peak=fabsf(a);
        for(int k=16;k;k/=2)peak=fmaxf(peak,__shfl_xor_sync(~0u,peak,k));
        float sc=exp2f(ceilf(log2f(fmaxf(peak,1e-4f)/448.f)));
        a=unpack8(pack8(a/sc))*sc;
    }
    out[(size_t(blockIdx.y)*64+blockIdx.x)*HD+i]=__half(a);
}

template<bool Round>
__global__ void rotateGatherVec4TC(const float* q,const float* freq,int pos,__half* out,int stride){
    // 8 heads per 1024-thread CTA (128 threads/head, 4 elements/thread).
    int head=blockIdx.x*8+(threadIdx.x>>7),p=threadIdx.x&127;
    q+=size_t(blockIdx.y)*stride+head*HD;
    float4 v=__ldcs(reinterpret_cast<const float4*>(q)+p);
    float a0=v.x,a1=v.y,a2=v.z,a3=v.w;
    if(p>=112){
        int fidx=(p-112)*2;
        float posF=float(pos+int(blockIdx.y));
        float t0=freq[fidx]*posF*(Round?-1:1);
        float c0=cosf(t0),s0=sinf(t0);
        float r0=fmaf(-a1,s0,__fmul_rn(a0,c0)),r1=fmaf(a0,s0,__fmul_rn(a1,c0));
        a0=r0;a1=r1;
        float t1=freq[fidx+1]*posF*(Round?-1:1);
        float c1=cosf(t1),s1=sinf(t1);
        float r2=fmaf(-a3,s1,__fmul_rn(a2,c1)),r3=fmaf(a2,s1,__fmul_rn(a3,c1));
        a2=r2;a3=r3;
    }
    if constexpr(Round){
        float peak=fmaxf(fmaxf(fabsf(a0),fabsf(a1)),fmaxf(fabsf(a2),fabsf(a3)));
        for(int k=4;k;k/=2)peak=fmaxf(peak,__shfl_xor_sync(~0u,peak,k));
        float sc=exp2f(ceilf(log2f(fmaxf(peak,1e-4f)/448.f)));
        a0=unpack8(pack8(a0/sc))*sc;
        a1=unpack8(pack8(a1/sc))*sc;
        a2=unpack8(pack8(a2/sc))*sc;
        a3=unpack8(pack8(a3/sc))*sc;
    }
    struct alignas(8) Half4 { __half2 a,b; } packed{__floats2half2_rn(a0,a1),__floats2half2_rn(a2,a3)};
    uint2 u;std::memcpy(&u,&packed,8);
    reinterpret_cast<uint2*>(out)[(size_t(blockIdx.y)*64+head)*(HD/4)+p]=u;
}

inline void launchRotateGather(const float* q,const float* freq,int pos,__half* out,int n,int stride,cudaStream_t s){
    if(n<=0)return;
    bool aligned4=((uintptr_t(q)&15)==0)&&((uintptr_t(out)&7)==0)&&((stride&3)==0);
    if(aligned4)rotateGatherVec4TC<false><<<dim3(8,n),1024,0,s>>>(q,freq,pos,out,stride);
    else rotateGatherScalarTC<false><<<dim3(64,n),512,0,s>>>(q,freq,pos,out,stride);
}

inline void launchRotateRoundGather(const float* q,const float* freq,int pos,__half* out,int n,int stride,cudaStream_t s){
    if(n<=0)return;
    bool aligned4=((uintptr_t(q)&15)==0)&&((uintptr_t(out)&7)==0)&&((stride&3)==0);
    if(aligned4)rotateGatherVec4TC<true><<<dim3(8,n),1024,0,s>>>(q,freq,pos,out,stride);
    else rotateGatherScalarTC<true><<<dim3(64,n),512,0,s>>>(q,freq,pos,out,stride);
}

template<class Row>
__global__ void expandAt(const Row* t,float* h,int hStride){
    t+=blockIdx.y;
    h+=size_t(blockIdx.y)*hStride;
    int i=blockIdx.x*256+threadIdx.x;
    float z[4];
    for(int k=0;k<4;k++)z[k]=h[k*D+i];
    for(int k=0;k<4;k++){
        float v=t->a.post[k]*t->tmp[i];
        for(int j=0;j<4;j++)v+=z[j]*t->a.comb[j*4+k];
        h[k*D+i]=v;
    }
}

template<class Row>
__global__ void augmentAt(const Row* t,float* h,int hStride,const float* gate){
    t+=blockIdx.y;
    h+=size_t(blockIdx.y)*hStride;
    int k=blockIdx.x*D;
    // Keep h in registers across the reduction to avoid a second global read.
    float u[D/256],a=0,b=0,c=0;
    #pragma unroll
    for(int m=0;m<D/256;m++){
        int i=m*256+threadIdx.x;
        float um=h[k+i],v=t->egkv[k+i];
        u[m]=um;
        a+=um*um;b+=v*v;c+=um*v*gate[k+i];
    }
    a=reduce(a);b=reduce(b);c=reduce(c);
    float d=c*rsqrtf(a/D+1e-20f)*rsqrtf(b/D+1e-20f)*rsqrtf(float(D));
    float weight=1.f/(1+expf(-copysignf(sqrtf(fmaxf(1e-6f,fabsf(d))),d)));
    #pragma unroll
    for(int m=0;m<D/256;m++){
        int i=m*256+threadIdx.x;
        h[k+i]=u[m]+weight*t->egkv[4*D+i];
    }
}

}
