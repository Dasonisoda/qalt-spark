#pragma once
// Exact INT8 tensor-core scoring of the long-KV index. E2M1 keys and queries are
// small integers times a power of two, so one m16n8k32 product replaces 32 FMAs per pair.
namespace tc {
namespace spark_i8 {
struct alignas(16) Keys {
    uint4 a[4][32];
    float scale[4][16];
    int slow[16];
};
struct alignas(16) QueryTile {
    int4 b[2][4][8];
    float4 scale[2][4];
    float2 weight[4];
};

// E2M1 gives v in (s/2)*Z and peak <= 6s, so u=2^(floor(log2(peak))-3)
// divides s/2 and |v/u| < 16. Since s >= 2^-126, max(u,2^-127) still
// divides s/2, even for a subnormal peak at the scale floor. Zero packs as 0.
__device__ __forceinline__ unsigned pack(float4 v,float& unit,bool& slow){
    float p=fmaxf(fmaxf(fabsf(v.x),fabsf(v.y)),fmaxf(fabsf(v.z),fabsf(v.w)));
    #pragma unroll
    for(int d=4;d;d>>=1)p=fmaxf(p,__shfl_xor_sync(~0u,p,d));
    int e=max(0,(__float_as_int(p)>>23)-3); // biased unit exponent
    unit=e?__int_as_float(e<<23):0x1p-127f;
    float inv=__int_as_float((254-e)<<23);
    // Rounding a finite input up to 4 * 2^126 can overflow. At e=252,
    // +/-8 units decode to the same infinities. The dot will use replay.
    if(e==252){
        v.x=fminf(8.f,fmaxf(-8.f,v.x*inv));v.y=fminf(8.f,fmaxf(-8.f,v.y*inv));
        v.z=fminf(8.f,fmaxf(-8.f,v.z*inv));v.w=fminf(8.f,fmaxf(-8.f,v.w*inv));
        inv=1.f;
    }
    int x=__float2int_rn(v.x*inv),y=__float2int_rn(v.y*inv);
    int z=__float2int_rn(v.z*inv),w=__float2int_rn(v.w*inv);
    // Sufficient for every partial sum in either tree to be exact:
    // 128 * 15^2 * 2^(4+4) < 2^24, with product units in [2^-126,2^112].
    int lo=p==0.f?256:e,hi=p==0.f?0:e;
    #pragma unroll
    for(int d=16;d>=8;d>>=1){
        lo=min(lo,__shfl_xor_sync(~0u,lo,d));
        hi=max(hi,__shfl_xor_sync(~0u,hi,d));
    }
    slow=lo<64||hi>183||hi-lo>4;
    return __byte_perm(__byte_perm(x,y,0x4440),__byte_perm(z,w,0x4440),0x5410);
}

__global__ void packKeys(const IndexKey* keys,Keys* dst,int count){
    int lane=threadIdx.x%32,r=blockIdx.x*8+threadIdx.x/32;
    int c=lane/8,k=lane%8,g=r%16;
    float4 v=r<count?reinterpret_cast<const float4*>(keys[r].x)[lane]:make_float4(0,0,0,0);
    float scale;bool slow;
    unsigned word=pack(v,scale,slow);
    Keys& t=dst[r/16];
    reinterpret_cast<unsigned*>(&t.a[c][(g%8)*4+k%4])[g/8+2*(k/4)]=word;
    if(!k)t.scale[c][g]=scale;
    if(!lane)t.slow[g]=slow;
}

// Lay out each quartet's head pairs together for coalesced B/scale loads.
// The unordered benchmark instead takes four consecutive pairs of one query.
template<bool Ordered>
__device__ __forceinline__ unsigned pairIndex(unsigned j,unsigned h){
    return Ordered?(j/4*16+h)*4+j%4:j*16+h;
}
template<bool Ordered>
__global__ void packQueries(const PrefillRow* t,QueryTile* dst,int* slow){
    int lane=threadIdx.x%32,j=blockIdx.x,c=lane/8,k=lane%8;
    bool any=false;
    #pragma unroll
    for(int h=threadIdx.x/32;h<32;h+=8){
        float4 v=reinterpret_cast<const float4*>(t[j].indexQ[h])[lane];
        float scale;bool bad;
        unsigned word=pack(v,scale,bad);
        any|=bad;
        unsigned idx=pairIndex<Ordered>(j,h/2);
        auto& pair=dst[idx/4].b[c/2][idx%4][(h%2)*4+k%4];
        reinterpret_cast<int*>(&pair)[2*(c%2)+k/4]=word;
        if(!k)reinterpret_cast<float*>(&dst[idx/4].scale[c/2][idx%4])[2*(c%2)+h%2]=scale;
    }
    if(threadIdx.x<32){
        unsigned idx=pairIndex<Ordered>(j,lane/2);
        reinterpret_cast<float*>(&dst[idx/4].weight[idx%4])[lane%2]=t[j].indexWeights[lane]/64.f;
    }
    int flag=__syncthreads_or(any);
    if(!threadIdx.x)slow[j]=flag;
}

__device__ __forceinline__ void mma(int (&d)[4],uint4 a,int2 b){
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
        :"=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3])
        :"r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b.x),"r"(b.y),"r"(0));
}

// Wide exponent spreads can round differently in a group-first dot. Replay
// only those pairs with the original lane order, including subnormal FMAs.
__device__ __noinline__ void replay(const PrefillRow* t,const IndexKey* keys,float* out,unsigned rows){
    int lane=threadIdx.x%32;
    while(rows){
        int r=__ffs(rows)-1;rows&=rows-1;
        float key[4],score=0;
        for(int i=0;i<4;i++)key[i]=keys[r].x[lane+32*i];
        #pragma unroll 1
        for(int h=0;h<32;h++){
            float dot=0;
            for(int i=0;i<4;i++)dot=fmaf(key[i],t->indexQ[h][lane+32*i],dot);
            dot=sum32(dot);
            if(!lane)score=fmaf(fmaxf(0.f,dot),t->indexWeights[h]/64.f,score);
        }
        if(!lane)out[r]=score;
    }
}

// A warp reuses 16 keys. Each four-lane group owns two rows and four
// queries. Adjacent heads of the same query stay in one lane, in FMA order.
template<bool Ordered,bool Masked>
__global__ void score(const Keys* __restrict__ a,const QueryTile* __restrict__ b,const int* slow,
                      const PrefillRow* t,const Timeline* kv,const IndexKey* keys,
                      int pos,int ratio,int z,int count,float* out,int stride){
    int tile=blockIdx.x*4+threadIdx.x/32,base=tile*16,lane=threadIdx.x%32;
    int first=blockIdx.y*32,g=lane/4,u=lane%4;
    if(base>=count)return;
    int j=first+lane,n=j<z?min(count,(pos+j+1)/ratio):0;
    bool active=n>TOP&&base<n,left=active,right=active&&base+8<n;
    if(Masked&&active&&n>KEEP_BLOCKS*BLOCK_KEYS){
        const Byte* candidates=kv->candidates[(pos+j)%CHUNK]+base/BLOCK_KEYS;
        left=candidates[0];right=right&&candidates[1];
    }
    // Bits are queries. Compact the union so fully hidden tiles need no MMA.
    unsigned lo=__ballot_sync(~0u,left),hi=__ballot_sync(~0u,right);
    unsigned live=lo|hi;
    if constexpr(Masked){
        unsigned hidden=__ballot_sync(~0u,active&&(!left||(!right&&base+8<n)));
        while(hidden){
            int i=__ffs(hidden)-1;hidden&=hidden-1;
            int end=__shfl_sync(~0u,n,i);
            if(lane<16&&base+lane<end&&!(((lane<8?lo:hi)>>i)&1))
                out[size_t(first+i)*stride+base+lane]=-CUDART_INF_F;
        }
    }
    if(!live)return;
    unsigned bad=__ballot_sync(~0u,active&&slow[j]);
    unsigned badKeys=__ballot_sync(~0u,lane<16&&a[tile].slow[lane]);
    if(bad||badKeys){
        unsigned todo=badKeys?live:live&bad;
        while(todo){
            int i=__ffs(todo)-1;todo&=todo-1;
            int end=min(16,__shfl_sync(~0u,n,i)-base);
            unsigned rows=(((lo>>i)&1)*0xffu|((hi>>i)&1)*0xff00u)&((1u<<end)-1);
            if(!((bad>>i)&1))rows&=badKeys;
            if(rows)replay(t+first+i,keys+base,out+size_t(first+i)*stride+base,rows);
        }
        live&=~bad;
        if(!live||badKeys==0xffffu)return;
    }
    uint4 key[4];float s0[4],s1[4];
    #pragma unroll
    for(int c=0;c<4;c++){
        key[c]=a[tile].a[c][lane];
        s0[c]=a[tile].scale[c][g];s1[c]=a[tile].scale[c][g+8];
    }
    #pragma unroll 1
    while(live){
        int start=__ffs(live)-1,i=start;
        live&=live-1;
        if constexpr(Ordered){
            #pragma unroll
            for(int k=1;k<4;k++){
                if(u==k)i=__ffs(live)-1;
                live&=live-1;
            }
        }
        // Empty slots duplicate a valid input, but never store a score.
        int q=first+(i<0?start:i),qb=Ordered?__shfl_sync(~0u,q,lane/8):q;
        float x=0,y=0;
        #pragma unroll
        for(int h=0;h<16;h+=Ordered?1:4){
            unsigned hb=pairIndex<Ordered>(qb,Ordered?h:h+lane/8);
            unsigned hq=pairIndex<Ordered>(q,Ordered?h:h+u);
            float dot[4]{};
            #pragma unroll
            for(int p=0;p<2;p++){
                int4 v=b[hb/4].b[p][hb%4][lane%8];
                float4 scale=b[hq/4].scale[p][hq%4];
                #pragma unroll
                for(int k=0;k<2;k++){
                    int c=2*p+k,r[4];
                    mma(r,key[c],k?make_int2(v.z,v.w):make_int2(v.x,v.y));
                    float2 sx=k?make_float2(scale.z,scale.w):make_float2(scale.x,scale.y);
                    dot[0]=fmaf(s0[c]*sx.x,float(r[0]),dot[0]);
                    dot[1]=fmaf(s0[c]*sx.y,float(r[1]),dot[1]);
                    dot[2]=fmaf(s1[c]*sx.x,float(r[2]),dot[2]);
                    dot[3]=fmaf(s1[c]*sx.y,float(r[3]),dot[3]);
                }
            }
            float2 w=b[hq/4].weight[hq%4];
            x=fmaf(fmaxf(0.f,dot[0]),w.x,x);x=fmaf(fmaxf(0.f,dot[1]),w.y,x);
            y=fmaf(fmaxf(0.f,dot[2]),w.x,y);y=fmaf(fmaxf(0.f,dot[3]),w.y,y);
        }
        if constexpr(!Ordered){
            for(int d=1;d<4;d*=2){
                x+=__shfl_xor_sync(~0u,x,d);y+=__shfl_xor_sync(~0u,y,d);
            }
        }
        int end=__shfl_sync(~0u,n,max(i,0));
        if(i>=0&&(Ordered||!u)){
            float* dst=out+size_t(q)*stride+base;
            if(((lo>>i)&1)&&base+g<end&&!((badKeys>>g)&1))dst[g]=x;
            if(((hi>>i)&1)&&base+g+8<end&&!((badKeys>>(g+8))&1))dst[g+8]=y;
        }
    }
}

template<bool Ordered>
inline void launch(const PrefillRow* t,Timeline* kv,const IndexKey* keys,int pos,int ratio,
                   int l,int z,int count,float* scores,int stride,float* scratch,cudaStream_t s){
    if(!z||count<=TOP)return;
    auto a=reinterpret_cast<Keys*>(scratch);
    auto b=reinterpret_cast<QueryTile*>(a+(count+15)/16);
    auto slow=reinterpret_cast<int*>(b+4*((z+3)&~3));
    packKeys<<<(count+15)/16*2,256,0,s>>>(keys,a,count);
    packQueries<Ordered><<<z,256,0,s>>>(t,b,slow);
    dim3 grid((count+63)/64,(z+31)/32);
    if(l>20&&count>KEEP_BLOCKS*BLOCK_KEYS)
        score<Ordered,true><<<grid,128,0,s>>>(a,b,slow,t,kv,keys,pos,ratio,z,count,scores,stride);
    else
        score<Ordered,false><<<grid,128,0,s>>>(a,b,slow,t,kv,keys,pos,ratio,z,count,scores,stride);
}
} // namespace spark_i8

inline size_t indexI8Scratch(int count,int z){
    size_t bytes=size_t((count+15)/16)*sizeof(spark_i8::Keys)+size_t((z+3)&~3)*4*sizeof(spark_i8::QueryTile);
    return (bytes+size_t(z)*sizeof(int))/sizeof(float);
}
inline void launchScoresI8(const PrefillRow* t,Timeline* kv,const IndexKey* keys,int src,int pos,int ratio,
                           int l,int z,int count,float* scores,int stride,float* scratch,cudaStream_t s){
    (void)src; // keys is the host-resolved banks.indexKeys[src].
    spark_i8::launch<true>(t,kv,keys,pos,ratio,l,z,count,scores,stride,scratch,s);
}

// In floats: z*count scores, then (only for layer 20 above the threshold)
// align to 32 and place z*ceil(count/8) block scores. Align the end to 4
// for scratch. Bound every step using the last step's count.
inline IndexTilePlan planIndexTileI8(int pos,int n,int ratio,int l,size_t spaceBytes){
    int count=(pos+n)/ratio;
    if(!n||count<=TOP)return {n,1};
    size_t blocks=l==20&&count>KEEP_BLOCKS*BLOCK_KEYS?(count+BLOCK_KEYS-1)/BLOCK_KEYS:0;
    auto fits=[&](int z){
        size_t end=size_t(z)*count;
        if(blocks)end=((end+31)&~size_t(31))+z*blocks;
        return ((end+3)&~size_t(3))+indexI8Scratch(count,z)<=spaceBytes/sizeof(float);
    };
    int low=0,high=std::min(CHUNK,n);
    while(low<high){
        int mid=(low+high+1)/2;
        if(fits(mid))low=mid;else high=mid-1;
    }
    require(low>0,"insufficient index INT8 scratch for one query");
    return planIndexTile(pos,n,ratio,l,size_t(low)*(count+blocks)*sizeof(float));
}
}
