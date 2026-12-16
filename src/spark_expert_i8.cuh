#pragma once
// Routed experts on INT8 tensor cores. The IQ weights stay compressed in DRAM and
// are expanded 256 columns at a time, so no FP16 matrix is written out and read back.
// Activations use the Q8_1 rounding of the decode path (group peak / 127, half scale).
// On GB10 the weight reads bound small jobs: both kernels prefetch the next blocks.
namespace tc {
// first is the job's row in the token tiles and in the hidden scratch, a multiple of 8.
struct I8Job {const Byte* p[3]; const RowMap* map; int n,first;};
struct I8Batch {static constexpr int limit=16; I8Job job[limit];};
// Activations of one batch: bytes, one scale per 32 columns, one half sum per 256.
struct I8Tokens {int2* x; float* scale; float* half;};

__device__ __forceinline__ float quantI8(const float* x,int& q){
    float v=x[threadIdx.x%32],peak=fabsf(v);
    #pragma unroll
    for(int d=16;d;d/=2)peak=fmaxf(peak,__shfl_xor_sync(~0u,peak,d));
    float scale=peak/127.f;
    q=scale?__float2int_rn(v/scale):0;
    return __half2float(__float2half_rn(scale));
}
// Half the activation sum of 256 columns, see codesI8. Valid in thread 0.
__device__ __forceinline__ float halfSumI8(int q,float scale){
    __shared__ float part[8];
    #pragma unroll
    for(int d=16;d;d/=2)q+=__shfl_xor_sync(~0u,q,d);
    if(!(threadIdx.x%32))part[threadIdx.x/32]=.5f*scale*float(q);
    __syncthreads();
    float sum=0;
    if(!threadIdx.x)for(int i=0;i<8;i++)sum+=part[i];
    return sum;
}
// Lane 4t+g of an m16n8k32 B fragment holds bytes {4g..4g+3, 16+4g..19+4g} of
// token t only, so a 32-byte group in that order is four int2 fragments. This
// table keeps one row of D activations per token for every expert of the layer.
__global__ void tableI8(const float* in,I8Tokens out,int width,int stride){
    int j=blockIdx.y,b=blockIdx.x*8+threadIdx.x/32,lane=threadIdx.x%32,q;
    float scale=quantI8(in+size_t(j)*stride+b*32,q);
    reinterpret_cast<Byte*>(out.x)[size_t(j)*width+b*32+(lane%16)/4*8+lane/16*4+lane%4]=Byte(q);
    if(!lane)out.scale[size_t(j)*(width/32)+b]=scale;
    float half=halfSumI8(q,scale);
    if(!threadIdx.x)out.half[size_t(j)*(width/256)+blockIdx.x]=half;
}
// Token tiles [tile][32-column group][lane], scales [tile][group][token] and half
// sums [tile][256-column block][token]. Padding tokens repeat the last one. They pass
// through the gate so that hidden is always written, but never reach the outputs.
__global__ void tilesI8(const __grid_constant__ I8Batch batch,I8Tokens table,I8Tokens out,int width){
    const auto& job=batch.job[blockIdx.z];
    int tile=blockIdx.y,b=blockIdx.x*8+threadIdx.x/32,lane=threadIdx.x%32;
    if(tile*8>=job.n)return;
    int row=job.map[min(tile*8+lane/4,job.n-1)].pos;
    size_t at=size_t(job.first/8+tile)*(width/32)+b;
    out.x[at*32+lane]=table.x[(size_t(row)*(width/32)+b)*4+lane%4];
    if(lane%4)return;
    out.scale[at*8+lane/4]=table.scale[size_t(row)*(width/32)+b];
    if(!(b%8))out.half[at+lane/4]=table.half[size_t(row)*(width/256)+blockIdx.x];
}
__global__ void hiddenI8(const float* in,I8Tokens out,int width){
    int j=blockIdx.y,b=blockIdx.x*8+threadIdx.x/32,lane=threadIdx.x%32,q;
    float scale=quantI8(in+size_t(j)*width+b*32,q);
    size_t at=size_t(j/8)*(width/32)+b;
    reinterpret_cast<Byte*>(out.x)[at*256+((j%8)*4+(lane%16)/4)*8+lane/16*4+lane%4]=Byte(q);
    if(!lane)out.scale[at*8+j%8]=scale;
    float half=halfSumI8(q,scale);
    if(!threadIdx.x)out.half[at+j%8]=half;
}

// IQ2_XS and IQ2_S scale 16 columns each. They need two products per 32-column group.
template<int Q> constexpr int halvesI8=Q==17||Q==22?2:1;
// IQ1 weights are d/8*m*(8q+-1) with q in {-1,0,1} and odd m<=15. The odd integer
// m*(8q+-1) equals 2u+1 with u in [-68,67], so sum(w*a)=d/4*(sum(u*a)+sum(a)/2):
// one exact INT8 product per group although m changes every 16 columns, and a
// single scale d/4 per row and 256-column block. |2u+1|>=1 keeps the added half sum
// below sum|w*a|, so the FP32 error bound is that of a plain dot product.
template<int Q> constexpr bool oddI8=Q==19||Q==29;
template<int Q> constexpr int strideI8=Q==19?50:Q==29?56:Q==16?66:Q==17?74:Q==18?98:82;
// Words of a grid copy in shared memory. 32 random lanes touch up to 32 L1 lines of the
// device table but only a few words per bank here. 0 keeps the device table.
template<int Q> constexpr int gridI8=(oddI8<Q>)||Q==17?1024:Q==16?512:0;
template<int Q>
__device__ __forceinline__ void loadGridI8(unsigned* grid){
    if constexpr(oddI8<Q>){
        // q+1 in two bits: 4 KiB instead of 16.
        auto pack=[](unsigned t){
            t=((t&0x03030303u)+0x01010101u)&0x03030303u;
            return (t|(t>>6)|(t>>12)|(t>>18))&255;
        };
        for(int i=threadIdx.x;i<gridI8<Q>;i+=blockDim.x){
            const Word a=iq1s_grid[2*i],b=iq1s_grid[2*i+1];
            grid[i]=pack(unsigned(a))|(pack(unsigned(a>>32))<<8)|(pack(unsigned(b))<<16)|(pack(unsigned(b>>32))<<24);
        }
    }else{
        auto src=reinterpret_cast<const unsigned*>(Q==16?(const void*)iq2xxs_grid:(const void*)iq2xs_grid);
        for(int i=threadIdx.x;i<gridI8<Q>;i+=blockDim.x)grid[i]=src[i];
    }
    __syncthreads();
}
// Eight weights as signed bytes. grid is the shared copy, or null for the device table.
template<int Q,bool Local>
__device__ __forceinline__ IntTile codesI8(const Byte* p,int lane,const unsigned* grid){
    IntTile v;
    if constexpr(oddI8<Q>){
        unsigned code,ls,sign,a,b;
        if constexpr(Q==29){
            // 56-byte blocks stay 8-byte aligned. Their last word holds sixteen
            // 3-bit scales and, in the top nibbles, the FP16 block scale.
            const uint2 tail=__ldg(reinterpret_cast<const uint2*>(p+48));
            const unsigned meta=p[32+lane/2]>>(4*(lane&1));
            code=p[lane]+((meta&7)<<8);sign=meta&8;
            ls=((lane&16?tail.y:tail.x)>>(16*((lane/8)&1)+3*((lane/2)&3)))&7;
            v.scale=.25f*f16(((tail.x>>12)&0xfu)|((tail.x>>24)&0xf0u)|((tail.y>>4)&0xf00u)|((tail.y>>16)&0xf000u));
        }else{
            const unsigned meta=u16(p+34+2*(lane/4));
            code=p[2+lane]+(((meta>>(3*(lane%4)))&7)<<8);sign=meta&32768;
            ls=(meta>>12)&7;
            v.scale=.25f*f16(u16(p));
        }
        if constexpr(Local){
            auto spread=[](unsigned t){t=(t|(t<<12))&0x000f000fu;return (t|(t<<6))&0x03030303u;};
            code=reinterpret_cast<const unsigned short*>(grid)[code];
            a=spread(code&255);b=spread(code>>8);
        }else{
            const Word t=__ldg(iq1s_grid+code);
            a=((unsigned(t)&0x03030303u)+0x01010101u)&0x03030303u;
            b=((unsigned(t>>32)&0x03030303u)+0x01010101u)&0x03030303u;
        }
        // u=4mq+(ls or ~ls). Around the offset 128 the bytes stay in 60..195: no carries.
        const unsigned m4=8*ls+4,k=((sign?~ls:ls)-m4+128)*0x01010101u;
        v.a=(a*m4+k)^0x80808080u;v.b=(b*m4+k)^0x80808080u;
    }else if constexpr(Local&&gridI8<Q>){
        unsigned code,signs;float mult;
        if constexpr(Q==16){
            auto b=p+2+8*(lane/4);
            const unsigned m=u16(b+4)|(u16(b+6)<<16);
            code=b[lane%4];signs=(m>>(7*(lane%4)))&127;mult=float(m>>28);
        }else{
            code=u16(p+2+2*lane);signs=code>>9;code&=511;
            mult=float((p[66+lane/4]>>(4*(lane%4/2)))&15);
        }
        signs|=(__popc(signs)&1)<<7;
        // The product moves sign bit i to byte i. Grid magnitudes are at least 1, so ~x+1 never carries.
        const unsigned l=((signs&15)*0x00204081u)&0x01010101u,h=((signs>>4)*0x00204081u)&0x01010101u;
        const uint2 t=reinterpret_cast<const uint2*>(grid)[code];
        v.a=(t.x^(l*255u))+l;v.b=(t.y^(h*255u))+h;
        v.scale=f16(u16(p))*(mult+.5f)*.25f;
    }else unpack8<Q,true>(p,lane,nullptr,&v);
    return v;
}
__device__ __forceinline__ void aheadI8(const Byte* p){asm volatile("prefetch.global.L1 [%0];"::"l"(p));}
__device__ __forceinline__ void mmaI8(int* d,const uint4& a,int2 b){
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
        :"=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3])
        :"r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b.x),"r"(b.y),"r"(0));
}
// d holds rows g, g+8 by two tokens. s = their weight scales, x = the token scales.
__device__ __forceinline__ void addI8(float (&d)[4],const uint4& part,int2 b,float s0,float s1,float2 x){
    int z[4];
    mmaI8(z,part,b);
    d[0]=fmaf(s0*x.x,float(z[0]),d[0]);d[1]=fmaf(s0*x.y,float(z[1]),d[1]);
    d[2]=fmaf(s1*x.x,float(z[2]),d[2]);d[3]=fmaf(s1*x.y,float(z[3]),d[3]);
}
__device__ __forceinline__ void addI8(float (&d)[4],const uint4& part,int2 b,float2 x){
    int z[4];
    mmaI8(z,part,b);
    d[0]=fmaf(x.x,float(z[0]),d[0]);d[1]=fmaf(x.y,float(z[1]),d[1]);
    d[2]=fmaf(x.x,float(z[2]),d[2]);d[3]=fmaf(x.y,float(z[3]),d[3]);
}
__device__ __forceinline__ uint4 halfI8(const uint4& f,int h,int halves){
    return halves==1?f:h?make_uint4(0,0,f.z,f.w):make_uint4(f.x,f.y,0,0);
}
// acc[0] = gate or down, acc[1] = up, for rows row, row+8 and tokens tok, tok+1.
template<bool Gate>
__device__ __forceinline__ void storeI8(const I8Job& job,const float (&acc)[Gate?2:1][4],int tok,int row,float* hidden,Work* w){
    #pragma unroll
    for(int i=0;i<4;i++){
        int t=tok+(i&1),r=row+(i>>1)*8;
        if constexpr(Gate){
            if(t>=(job.n+7)/8*8)continue;
            float z=fminf(10.f,acc[0][i]),v=fminf(10.f,fmaxf(-10.f,acc[1][i]));
            hidden[size_t(job.first+t)*H+r]=z*v/(1.f+expf(-z));
        }else{
            if(t>=job.n)continue;
            auto dst=job.map[t];
            w[dst.pos].parts[dst.slot*D+r]=acc[0][i];
        }
    }
}
// Up to 16 tokens: every warp owns 16 rows and TW token tiles and decodes for itself.
// Each lane expands one code of rows g and g+8, then swaps one word with its neighbour
// to complete its A fragment. blockIdx = {token strip, 128 rows, job}.
template<int Q,bool Gate,int TW>
__global__ void expertI8(const __grid_constant__ I8Batch batch,I8Tokens x,float* hidden,Work* w){
    constexpr int width=Gate?D:H,nb=width/256,G=Gate?2:1,halves=halvesI8<Q>,stride=strideI8<Q>;
    const auto& job=batch.job[blockIdx.z];
    const int tiles=(job.n+7)/8,lane=threadIdx.x%32,g=lane>>2,q=lane&3,code=(q>>1)|((q&1)<<1);
    const int row0=(blockIdx.y*8+threadIdx.x/32)*16+g,tile0=blockIdx.x*TW;
    if(tile0>=tiles)return;
    const size_t base=size_t(job.first/8+tile0)*nb;
    const Byte* p[G];
    #pragma unroll
    for(int k=0;k<G;k++)p[k]=job.p[Gate?k:2]+size_t(row0)*nb*stride;
    float a[TW][G][4]{};
    #pragma unroll 1
    for(int b=0;b<nb;b++){
        if(b+1<nb){
            #pragma unroll
            for(int k=0;k<G;k++)
                #pragma unroll
                for(int i=0;i<2;i++)aheadI8(p[k]+(i*8*nb+b+1)*stride+q*((stride-2)/3));
        }
        // Odd formats sum a block with the token scales only, starting from the half sums.
        float z[TW][G][4],s[G][2][halves];
        if constexpr(oddI8<Q>){
            #pragma unroll
            for(int t=0;t<TW;t++){
                float2 half={0,0};
                if(tile0+t<tiles)half=__ldg(reinterpret_cast<const float2*>(x.half)+(base+size_t(t)*nb+b)*4+q);
                #pragma unroll
                for(int k=0;k<G;k++){z[t][k][0]=z[t][k][2]=half.x;z[t][k][1]=z[t][k][3]=half.y;}
            }
        }
        #pragma unroll
        for(int c=0;c<8;c++){
            int2 bf[TW];float2 sx[TW];
            #pragma unroll
            for(int t=0;t<TW;t++)if(tile0+t<tiles){
                const size_t at=(base+size_t(t)*nb+b)*8+c;
                bf[t]=__ldg(x.x+at*32+lane);sx[t]=__ldg(reinterpret_cast<const float2*>(x.scale)+at*4+q);
            }
            #pragma unroll
            for(int k=0;k<G;k++){
                uint4 f;
                #pragma unroll
                for(int i=0;i<2;i++){
                    auto v=codesI8<Q,false>(p[k]+(i*8*nb+b)*stride,4*c+code,nullptr);
                    unsigned o=__shfl_xor_sync(~0u,q&1?v.a:v.b,1),lo=q&1?o:v.a,hi=q&1?v.b:o;
                    if(i){f.y=lo;f.w=hi;}else{f.x=lo;f.z=hi;}
                    if constexpr(halves==1)s[k][i][0]=v.scale;
                    else{float e=__shfl_xor_sync(~0u,v.scale,1);s[k][i][0]=q&1?e:v.scale;s[k][i][1]=q&1?v.scale:e;}
                }
                #pragma unroll
                for(int t=0;t<TW;t++)if(tile0+t<tiles){
                    if constexpr(oddI8<Q>)addI8(z[t][k],f,bf[t],sx[t]);
                    else{
                        #pragma unroll
                        for(int h=0;h<halves;h++)addI8(a[t][k],halfI8(f,h,halves),bf[t],s[k][0][h],s[k][1][h],sx[t]);
                    }
                }
            }
        }
        if constexpr(oddI8<Q>){
            #pragma unroll
            for(int t=0;t<TW;t++)
                #pragma unroll
                for(int k=0;k<G;k++)
                    #pragma unroll
                    for(int i=0;i<4;i++)a[t][k][i]=fmaf(s[k][i>>1][0],z[t][k][i],a[t][k][i]);
        }
    }
    #pragma unroll
    for(int t=0;t<TW;t++)storeI8<Gate>(job,a[t],(tile0+t)*8+2*q,row0,hidden,w);
}
// More tokens: a CTA expands RT tiles of 16 rows once into shared memory for TC token
// tiles, and each warp multiplies RW x TW of them. blockIdx = {token strip, row block, job}.
template<int Q,bool Gate,int RT,int TC,int RW,int TW>
__global__ void expertI8(const __grid_constant__ I8Batch batch,I8Tokens x,float* hidden,Work* w){
    constexpr int split=TC/TW,warps=RT/RW*split,width=Gate?D:H,nb=width/256,G=Gate?2:1,rows=RT*16;
    constexpr int halves=halvesI8<Q>,span=4/halves,stride=strideI8<Q>;
    static_assert(RT%RW==0&&TC%TW==0&&rows%warps==0);
    const auto& job=batch.job[blockIdx.z];
    const int tiles=(job.n+7)/8,wp=threadIdx.x/32,lane=threadIdx.x%32,g=lane>>2,q=lane&3;
    const int row0=blockIdx.y*rows,tile0=blockIdx.x*TC+wp%split*TW,rt0=wp/split*RW;
    if(int(blockIdx.x)*TC>=tiles)return;
    __shared__ unsigned grid[(gridI8<Q>)?(gridI8<Q>):1];
    __shared__ uint4 A[8][G][RT][32];
    __shared__ float scale[(oddI8<Q>)?1:8][halves][G][rows];
    if constexpr(gridI8<Q>!=0)loadGridI8<Q>(grid);
    const size_t base=size_t(job.first/8+tile0)*nb;
    float a[TW][RW][G][4]{};
    #pragma unroll 1
    for(int b=0;b<nb;b++){
        #pragma unroll
        for(int k=0;k<G;k++){
            auto p=job.p[Gate?k:2]+(size_t(row0+wp)*nb+b)*stride;
            if(b+1<nb){
                #pragma unroll
                for(int i=0;i<rows/warps;i++)aheadI8(p+(i*warps*nb+1)*stride+lane*(stride-2)/31);
            }
            #pragma unroll
            for(int i=0;i<rows/warps;i++){
                const int r=i*warps+wp;
                auto v=codesI8<Q,gridI8<Q>!=0>(p+i*warps*nb*stride,lane,grid);
                // lane = 4*group + s covers columns 8s..8s+7 of its group.
                auto frag=reinterpret_cast<unsigned*>(&A[g][k][r/16][(r%8)*4+2*(q&1)])+(r%16)/8+2*(q/2);
                frag[0]=v.a;frag[4]=v.b;
                if constexpr(oddI8<Q>){if(!lane)scale[0][0][k][r]=v.scale;}
                else if(q%span==0)scale[g][q/span][k][r]=v.scale;
            }
        }
        __syncthreads();
        if constexpr(oddI8<Q>){
            #pragma unroll
            for(int t=0;t<TW;t++)if(tile0+t<tiles){
                const float2 half=__ldg(reinterpret_cast<const float2*>(x.half)+(base+size_t(t)*nb+b)*4+q);
                #pragma unroll
                for(int r=0;r<RW;r++)
                    #pragma unroll
                    for(int k=0;k<G;k++)
                        #pragma unroll
                        for(int i=0;i<4;i++)a[t][r][k][i]=fmaf(scale[0][0][k][(rt0+r)*16+g+(i>>1)*8],i&1?half.y:half.x,a[t][r][k][i]);
            }
        }
        #pragma unroll
        for(int c=0;c<8;c++){
            int2 bf[TW];float2 sx[TW];
            #pragma unroll
            for(int t=0;t<TW;t++)if(tile0+t<tiles){
                const size_t at=(base+size_t(t)*nb+b)*8+c;
                bf[t]=__ldg(x.x+at*32+lane);sx[t]=__ldg(reinterpret_cast<const float2*>(x.scale)+at*4+q);
            }
            #pragma unroll
            for(int r=0;r<RW;r++)
                #pragma unroll
                for(int k=0;k<G;k++){
                    const uint4 f=A[c][k][rt0+r][lane];
                    #pragma unroll
                    for(int h=0;h<halves;h++){
                        const float* s=scale[(oddI8<Q>)?0:c][h][k]+(rt0+r)*16+g;
                        const float s0=s[0],s1=s[8];
                        #pragma unroll
                        for(int t=0;t<TW;t++)if(tile0+t<tiles)
                            addI8(a[t][r][k],halfI8(f,h,halves),bf[t],s0,s1,sx[t]);
                    }
                }
        }
        __syncthreads();
    }
    #pragma unroll
    for(int t=0;t<TW;t++)
        #pragma unroll
        for(int r=0;r<RW;r++)storeI8<Gate>(job,a[t][r],(tile0+t)*8+2*q,row0+(rt0+r)*16+g,hidden,w);
}
// Token classes and the kernel shape that measured fastest for each on GB10.
constexpr int classesI8=6;
constexpr int capacityI8[classesI8]={8,16,32,64,128,256}; // tokens per strip
template<int Q,bool Gate,int RT,int TC,int RW,int TW>
void launchI8(const I8Batch& batch,int strips,int jobs,I8Tokens x,float* hidden,Work* w,cudaStream_t s){
    expertI8<Q,Gate,RT,TC,RW,TW><<<dim3(strips,(Gate?H:D)/(16*RT),jobs),RT/RW*(TC/TW)*32,0,s>>>(batch,x,hidden,w);
}
template<int Q,bool Gate>
void launchI8(int cls,const I8Batch& batch,int strips,int jobs,I8Tokens x,float* hidden,Work* w,cudaStream_t s){
    const dim3 own(strips,(Gate?H:D)/128,jobs);
    switch(cls){
        case 0:expertI8<Q,Gate,1><<<own,256,0,s>>>(batch,x,hidden,w);break;
        case 1:expertI8<Q,Gate,2><<<own,256,0,s>>>(batch,x,hidden,w);break;
        case 2:launchI8<Q,Gate,2,4,1,1>(batch,strips,jobs,x,hidden,w,s);break;
        case 3:launchI8<Q,Gate,2,8,2,1>(batch,strips,jobs,x,hidden,w,s);break;
        case 4:
            if constexpr(Gate)launchI8<Q,Gate,2,16,1,2>(batch,strips,jobs,x,hidden,w,s);
            else if constexpr(oddI8<Q>)launchI8<Q,Gate,4,16,4,2>(batch,strips,jobs,x,hidden,w,s);
            else launchI8<Q,Gate,2,16,2,2>(batch,strips,jobs,x,hidden,w,s);
            break;
        default:launchI8<Q,Gate,2,32,2,4>(batch,strips,jobs,x,hidden,w,s);
    }
}
inline bool typeI8(int q){return q==16||q==17||q==18||q==19||q==22||q==29;}
template<bool Gate>
void launchI8(int type,int cls,const I8Batch& batch,int strips,int jobs,I8Tokens x,float* hidden,Work* w,cudaStream_t s){
    switch(type){
#define IQ(Q) case Q: launchI8<Q,Gate>(cls,batch,strips,jobs,x,hidden,w,s);break
        IQ(16);IQ(17);IQ(18);IQ(19);IQ(22);IQ(29);
#undef IQ
        default:throw std::runtime_error("unsupported INT8 expert type");
    }
}
}
