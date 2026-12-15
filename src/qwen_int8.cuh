#pragma once
namespace qalt {
// One FP32 scale per symmetric block. No zero-point correction needed.
template<int K> struct alignas(16) Activation {
    int2 q[K/8];
    float d[K/32];
};
template<int K>
__device__ __forceinline__ void quantBlock(float a,int i,Activation<K>& dst){
    int t=threadIdx.x%32;
    float v=fabsf(a);
    #pragma unroll
    for(int j=16;j;j/=2)v=fmaxf(v,__shfl_xor_sync(~0u,v,j));
    float d=fmaxf(v*(1.f/127.f),1.e-30f);
    int q=__float2int_rn(a*__frcp_rn(d))&255;
    q|=__shfl_down_sync(~0u,q,1)<<8;
    q|=__shfl_down_sync(~0u,q,2)<<16;
    if(!(t%4))((int*)dst.q)[8*i+t/4]=q;
    if(!t)dst.d[i]=d;
}
template<int K>
__global__ void quantize_q8_1(const float* x,int sx,Activation<K>* dst){
    int i=blockIdx.x*8+threadIdx.x/32;
    if(i<K/32)quantBlock(x[blockIdx.y*sx+32*i+threadIdx.x%32],i,dst[blockIdx.y]);
}
// Align down within this row. The enclosing two 32-bit words must
// both belong to the payload, including at the final block.
__device__ __forceinline__ unsigned wordAt(const Byte* p){
    auto a=(const unsigned*)((uintptr_t)p&~uintptr_t(3));
    return ((uintptr_t)p&2)?__byte_perm(a[0],a[1],0x5432):a[0];
}
__device__ __forceinline__ IntTile packedQ8(const Byte* row,int i){
    auto b=row+34*(i/32);
    auto a=b+2+(i%32);
    return {int(wordAt(a)),int(wordAt(a+4)),f16(u16(b)),0};
}
// Four IQ4_NL bytes at a time. The low three bits select an entry
// from each half of the table, bit three selects the half.
__device__ __forceinline__ int iq4Bytes(unsigned v){
    unsigned k=(v&7)|((v>>4)&112)|((v>>8)&1792)|((v>>12)&28672);
    unsigned mask=__vcmpne4(v&0x08080808u,0u);
    return (__byte_perm(0xbfad9881u,0xf6eaddcfu,k)&~mask)|
           (__byte_perm(0x26190d01u,0x71594535u,k)&mask);
}
template<int Q> __device__ __forceinline__ IntTile packedTile(const Byte* row,int i){
    int lane=(i/8)%32;
    [[maybe_unused]] int g=lane/4,s=lane%4;
    if constexpr(Q==8)return packedQ8(row,i);
    else if constexpr(Q==21){
        auto p=row+(i/256)*110;
        unsigned code=u16(p+2+2*lane),hi=p[66+g]>>(2*s);
        unsigned signs=p[74+lane]*0x01010101u;
        unsigned a=__ldg(iq3s_grid+(code&255)+((hi&1)<<8));
        unsigned b=__ldg(iq3s_grid+(code>>8)+((hi&2)<<7));
        unsigned l=__vcmpne4(signs&0x08040201u,0u),h=__vcmpne4(signs&0x80402010u,0u);
        float d=f16(u16(p))*(1+2*((p[106+g/2]>>(4*(g%2)))&15));
        return {int(__vsub4(a^l,l)),int(__vsub4(b^h,h)),d,0};
    }else if constexpr(Q==42){
        auto p=row+18*(i/64);
        unsigned a=u16(p+2+2*(lane%8));
        // Spread each pair of bits into its own signed byte.
        unsigned b=(a&0x000fu)|((a&0x00f0u)<<12);
        unsigned h=((a>>8)&0x000fu)|((a&0xf000u)<<4);
        unsigned u=b|(b<<6),v=h|(h<<6);
        return {int(__vsub4(u&0x03030303u,0x01010101u)),int(__vsub4(v&0x03030303u,0x01010101u)),f16(u16(p)),0};
    }else if constexpr(Q==20||Q==23){
        auto p=row+(Q==20?18*(i/32):136*(i/256));
        float d=f16(u16(p));
        if constexpr(Q==23){
            int mult=((p[4+g/2]>>(4*(g%2)))&15)|(((u16(p+2)>>(2*g))&3)<<4);
            d*=mult-32;
            p+=8+16*g;
        }else p+=2;
        p+=8*(s%2);
        unsigned shift=4*(s/2);
        return {iq4Bytes(wordAt(p)>>shift),iq4Bytes(wordAt(p+4)>>shift),d,0};
    }else if constexpr(Q==12){
        auto p=row+144*(i/256),z=p+4;
        int m=g<4?z[g]&63:(z[g+4]&15)|((z[g-4]>>6)<<4);
        int b=g<4?z[g+4]&63:(z[g+4]>>4)|((z[g]>>6)<<4);
        auto a=(const uint2*)(p+16+32*(g/2)+8*s);
        return {int((a->x>>(4*(g%2)))&0x0f0f0f0fu),int((a->y>>(4*(g%2)))&0x0f0f0f0fu),f16(u16(p))*m,-f16(u16(p+2))*b};
    }else if constexpr(Q==14){
        auto p=row+210*(i/256);
        int h=g%4;
        auto l=p+64*(g/4)+32*(h%2)+8*s,u=p+128+32*(g/4)+8*s;
        int a[2];
        #pragma unroll
        for(int j=0;j<2;j++){
            unsigned v=((wordAt(l+j*4)>>(4*(h/2)))&0x0f0f0f0f)|(((wordAt(u+j*4)>>(2*h))&0x03030303)<<4);
            a[j]=__vsub4(v,0x20202020);
        }
        return {a[0],a[1],f16(u16(p+208))*((const signed char*)p)[192+2*g+s/2],0};
    }else{
        static_assert(Q==13||Q==16||Q==17||Q==18||Q==22);
        IntTile v;
        unpack8<Q,true>(row+(i/256)*(Q==13?176:Q==16?66:Q==17?74:Q==18?98:82),lane,nullptr,&v);
        return v;
    }
}
template<int Q,int K> __device__ __forceinline__ float dotPacked(IntTile w,const Activation<K>& x,int i,float acc){
    auto p=x.q[i/8];
    int d=__dp4a(w.b,p.y,__dp4a(w.a,p.x,0));
    float v=float(d)*w.scale;
    if constexpr(Q==12||Q==13){
        int sum=__dp4a(0x01010101,p.y,__dp4a(0x01010101,p.x,0));
        v=fmaf(float(sum),w.bias,v);
    }
    return fmaf(v,x.d[i/32],acc);
}
template<int K,int B,int Q=8>
__global__ void packedRows(const Byte* w,int stride,const Activation<K>* x,float* y,int n,int sy){
    constexpr int R=K==2560&&Q==8?2:1;
    int r=(blockIdx.x*4+threadIdx.x/32)*R,lane=threadIdx.x%32;
    float a[R][B]={};
    #pragma unroll 2
    for(int i=8*lane;i<K;i+=256){
        IntTile t[R];
        #pragma unroll
        for(int m=0;m<R;m++)t[m]=packedTile<Q>(w+size_t(r+m)*stride,i);
        #pragma unroll
        for(int j=0;j<B;j++)if(j<n){
            #pragma unroll
            for(int m=0;m<R;m++)a[m][j]=dotPacked<Q>(t[m],x[j],i,a[m][j]);
        }
    }
    #pragma unroll
    for(int j=0;j<B;j++)if(j<n){
        #pragma unroll
        for(int m=0;m<R;m++){
            auto v=sum32(a[m][j]);
            if(!lane)y[j*sy+r+m]=v;
        }
    }
}

// Only dispatch full rows made of pairs of 34-byte blocks. This also
// keeps the final wordAt() wholly inside the row.
template<int K>
inline void projectQ8Rows(const Weight& w,const Activation<K>* q,float* y,int n,int sy,cudaStream_t s){
    int blocks=w.out/(K==2560?8:4);
    int stride=K/32*34;
    if(n==1)packedRows<K,1><<<blocks,128,0,s>>>(w.ptr,stride,q,y,n,sy);
    else if(n<=5)packedRows<K,5><<<blocks,128,0,s>>>(w.ptr,stride,q,y,n,sy);
    else packedRows<K,8><<<blocks,128,0,s>>>(w.ptr,stride,q,y,n,sy);
}
template<int K>
inline void projectQ8(const Weight& w,const float* x,float* y,int n,int sx,int sy,Byte* scratch,cudaStream_t s,bool reuse=false){
    static_assert(K%64==0);
    auto q=(Activation<K>*)scratch;
    if(!reuse)quantize_q8_1<K><<<dim3((K+255)/256,n),256,0,s>>>(x,sx,q);
    projectQ8Rows(w,q,y,n,sy,s);
}
template<int K>
inline void projectPacked(const Weight& w,const Activation<K>* x,float* y,int n,int sy,cudaStream_t s){
    int stride=int(w.bytes/w.out);
    switch(w.type){
#define PROJECT(Q) case Q: \
        if(n==1)packedRows<K,1,Q><<<w.out/4,128,0,s>>>(w.ptr,stride,x,y,n,sy); \
        else packedRows<K,8,Q><<<w.out/4,128,0,s>>>(w.ptr,stride,x,y,n,sy); \
        break;
        PROJECT(12) PROJECT(13) PROJECT(14) PROJECT(21) PROJECT(23)
        default:throw std::runtime_error("unsupported packed projection");
#undef PROJECT
    }
}
}
