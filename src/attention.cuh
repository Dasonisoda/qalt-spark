#pragma once
#include <cuda_bf16.h>
#include "low_precision.cuh"
namespace tc {
constexpr int CHUNK=2048;
constexpr int V=129280, W=128, CTX=1048576, HD=512, RING_CAP=256, TOP=512, BLOCK_KEYS=8, KEEP_BLOCKS=2048;
struct Mix { float pre[4],post[4],comb[16]; };
// Position-indexed rows survive a rejected suffix. Read the same 128 ring
// slots, in the same reduction order as the scalar implementation.
struct FP8Row {
    uint8_t x[HD];
    float scale[HD/32];
    __device__ float get(int j)const{return unpack8(x[j])*scale[j/32];}
};
struct NVRow {
    uint8_t x[HD/2];
    uint8_t scale[HD/16];
    __device__ float get(int j)const{
        float2 z=unpack4(x[j/2]);return (j%2?z.y:z.x)*unpack8(scale[j/16]);
    }
};
static_assert(sizeof(FP8Row)==576 && sizeof(NVRow)==288);
// The first three compressors emit one row per completed pair. Store
// rounded E2M1 keys as FP32 so scoring uses the original FMA sequence.
struct IndexKey {float x[128];};
struct Banks {
    NVRow* longkv[4];
    IndexKey* indexKeys[4];
    static size_t bytes(int ctx){return size_t(ctx+3*(ctx/2))*(sizeof(NVRow)+sizeof(IndexKey));}
    void bind(Byte* data,int ctx){
        for(int i=0;i<4;i++){
            int n=i==3?ctx:ctx/2;
            longkv[i]=(NVRow*)data;data+=n*sizeof(NVRow);
            indexKeys[i]=(IndexKey*)data;data+=n*sizeof(IndexKey);
        }
    }
};
using Pair=float[2][HD];
struct Timeline {
    Banks banks;
    Pair prior[3][RING_CAP/2];
    FP8Row ring[L+3][RING_CAP];
    // Up to CHUNK queries are in flight. Layer 20's candidate mask lives
    // until layer 36. One score buffer is shared on the compute stream.
    int selected[CHUNK][TOP];
    Byte candidates[CHUNK][CTX/BLOCK_KEYS];
    float blockScores[CTX/BLOCK_KEYS],indexScores[CTX];
};
struct KVStore {
    Arena header{sizeof(Timeline)},data;
    Timeline* kv=(Timeline*)header.ptr;
    Banks banks;
    explicit KVStore(int ctx):data(Banks::bytes(ctx)){
        banks.bind(data.ptr,ctx);
        check(cudaMemcpy(&kv->banks,&banks,sizeof banks,cudaMemcpyHostToDevice));
    }
};
struct alignas(16) State {
    float h[4*D],x[D],tmp[D],ff[D],qr[1280],q[64*HD],oa[8192],o[64*HD];
    float indexQ[32][128],indexWeights[32];
    float c[HD],g[HD],key[HD],taps[3*D];
    float egx[6144],egkv[5*D];
    // The output head is dead until all sparse attention layers finish.
    union {float head[V]; int selectedBlocks[KEEP_BLOCKS];};
    float freq[2][32];
    int winner;
    Mix a,b;
    Byte embed[3520],eg[24*144];
};
__device__ float reduce(float u){
    __shared__ float partial[32];
    int i=threadIdx.x;
    u=sum32(u);
    __syncthreads();
    if(!(i%32))partial[i/32]=u;
    __syncthreads();
    if(i<32){
        u=sum32(i<int(blockDim.x/32)?partial[i]:0.f);
        if(!i)partial[0]=u;
    }
    __syncthreads();return partial[0];
}
__global__ void dense(const Byte* p,const float* x,float* y,int n,int kind){
    int row=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;
    float z=0;
    if(kind==13||kind==113){
        // Eight independent group output projections in one launch.
        if(kind==113)x+=4096*(row/1024);
        z=rowdot<13>(p,x,n,row);
    }
    else{
        #pragma unroll 8
        for(int i=lane;i<n;i+=32){
            int j=row*n+i;
            float w;
            if(kind==8){
                auto b=p+34*(j/32);
                w=f16(u16(b))*(signed char)b[lane+2];
            }else w=__uint_as_float(unsigned(((const unsigned short*)p)[j])<<16);
            z=fmaf(w,x[i],z);
        }
        z=sum32(z);
    }
    if(!lane)y[row]=z;
}
// Stable first maximum, rejecting non-finite logits anywhere in the row.
// Keep the 505 KiB logits on device and return just the winning token.
__global__ void greedy(State* t,int* winners=nullptr){
    t+=blockIdx.x;
    __shared__ float values[512];
    __shared__ int ids[512];
    int lane=threadIdx.x,id=-1;
    float best=-CUDART_INF_F;
    bool invalid=false;
    for(int i=lane;i<V;i+=512){
        float a=t->head[i];
        invalid|=!isfinite(a);
        if(a>best){best=a;id=i;}
    }
    values[lane]=invalid?CUDART_INF_F:best;
    ids[lane]=invalid?-1:id;
    for(int k=256;k;k/=2){
        __syncthreads();
        if(lane<k){
            int j=lane+k;
            if(values[j]>values[lane]||(values[j]==values[lane]&&ids[j]<ids[lane])){
                values[lane]=values[j];ids[lane]=ids[j];
            }
        }
    }
    if(!lane){t->winner=ids[0];if(winners)winners[blockIdx.x]=ids[0];}
}
__global__ void embed(State* t){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int g=(i%256)/32,o=i%32;
    auto b=t->embed+176*(i/256);
    auto p=b+4;
    int m=g<4?p[g]&63:(p[g+4]&15)|((p[g-4]>>6)<<4);
    int a=g<4?p[4+g]&63:(p[g+4]>>4)|((p[g]>>6)<<4);
    int q=((b[48+32*(g/2)+o]>>(4*(g&1)))&15)+16*((b[16+o]>>g)&1);
    float z=__bfloat162float(__float2bfloat16(f16(u16(b))*m*q-f16(u16(b+2))*a));
    for(int k=0;k<4;++k)t->h[k*D+i]=z;
    if(i<4)t->b.pre[i]=float(i==0);
}
template<class Row> __global__ void iq4(Row* t){
    t+=blockIdx.y;
    constexpr signed char code[16]={-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
    int i=blockIdx.x*256+threadIdx.x;
    auto b=t->eg+18*(i/32);
    t->egx[i]=f16(u16(b))*code[(b[2+i%16]>>(4*((i/16)%2)))&15];
}
template<class Row> inline void decodeEngram(Row* t,int n,bool q3,cudaStream_t s){
    if(q3)q3kEngram<<<dim3(24,n),256,0,s>>>(t);
    else iq4<<<dim3(24,n),256,0,s>>>(t);
}
template<class Row> __global__ void augment(Row* t,const float* gate){
    t+=blockIdx.y;
    int k=blockIdx.x*D;
    float a=0,b=0,c=0;
    for(int i=threadIdx.x;i<D;i+=256){
        float u=t->h[k+i],v=t->egkv[k+i];
        a+=u*u;b+=v*v;c+=u*v*gate[k+i];
    }
    a=reduce(a);b=reduce(b);c=reduce(c);
    float d=c*rsqrtf(a/D+1e-20f)*rsqrtf(b/D+1e-20f)*rsqrtf(float(D));
    float weight=1.f/(1+expf(-copysignf(sqrtf(fmaxf(1e-6f,fabsf(d))),d)));
    for(int i=threadIdx.x;i<D;i+=256)t->h[k+i]+=weight*t->egkv[4*D+i];
}
__global__ void hcDot(const float* h,const float* fn,float* out){
    int r=blockIdx.x;
    float dot=0,sq=0;
    for(int i=threadIdx.x;i<4*D;i+=256){
        float z=h[i];dot+=z*fn[r*4*D+i];sq+=z*z;
    }
    dot=reduce(dot);sq=reduce(sq);
    if(!threadIdx.x)out[r]=dot*rsqrtf(sq/(4*D)+1e-20f);
}
__device__ void balance(const volatile float* m,const float* scale,const float* bias,Mix* out){
    constexpr float eps=1e-6f;
    int i=threadIdx.x%16;
    if(threadIdx.x<4){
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
    if(threadIdx.x<16)out->comb[i]=z;
}
__global__ void hcBalance(const float* m,const float* scale,const float* bias,Mix* out){
    balance(m,scale,bias,out);
}
// Balance writes the next mix. Collapse consumes the previous mix. FFN
// keeps the raw vector for traces and its distinct RMS reduction tree.
template<bool ffn,class Row>
__global__ void mixNorm(Row* t,const float* fn,const float* scale,const float* bias,const float* norm,Work* w){
    t+=blockIdx.y;w+=blockIdx.y;
    int lane=threadIdx.x;
    // 24 independent reductions publish to the last dot CTA. CTA 24
    // collapses the previous mix concurrently, preserving both RMS trees.
    if(blockIdx.x<24){
        float dot=0,sq=0;
        for(int i=lane;i<4*D;i+=256){
            float z=t->h[i];dot+=z*fn[blockIdx.x*4*D+i];sq+=z*z;
        }
        dot=reduce(dot);sq=reduce(sq);
        __shared__ bool last;
        if(!lane){
            ((volatile float*)t->tmp)[blockIdx.x]=dot*rsqrtf(sq/(4*D)+1e-20f);
            __threadfence();
            last=atomicInc(&w->tickets,23)==23;
        }
        __syncthreads();
        if(last&&lane<32)balance(t->tmp,scale,bias,ffn?&t->b:&t->a);
        return;
    }
    auto pre=ffn?t->a.pre:t->b.pre;
    float v[D/256],sq=0;
    #pragma unroll
    for(int k=0;k<D/256;k++){
        int i=k*256+lane;
        float z=0;
        for(int j=0;j<4;j++)z=fmaf(t->h[j*D+i],pre[j],z);
        if constexpr(ffn)t->x[i]=z;
        v[k]=z;sq=fmaf(z,z,sq);
    }
    if constexpr(ffn){
        __shared__ float sums[256];
        sums[lane]=sq;__syncthreads();
        for(int d=128;d;d/=2){
            if(lane<d)sums[lane]+=sums[lane+d];
            __syncthreads();
        }
        sq=sums[0];
    }else sq=reduce(sq);
    float a=rsqrtf(sq/D+1.e-20f);
    #pragma unroll
    for(int k=0;k<D/256;k++){
        int i=k*256+lane;
        if constexpr(ffn)w->x[i]=v[k]*a*norm[i];
        else t->x[i]=v[k]*(a*norm[i]);
    }
}
__global__ void collapse(const float* h,const Mix* mix,float* x){
    int i=blockIdx.x*256+threadIdx.x;
    float z=0;
    for(int k=0;k<4;k++)z+=h[k*D+i]*mix->pre[k];
    x[i]=z;
}
__global__ void expand(float* h,const Mix* mix,const float* y,int stride=0){
    h+=blockIdx.y*stride;y+=blockIdx.y*stride;mix=(const Mix*)((const float*)mix+blockIdx.y*stride);
    int i=blockIdx.x*256+threadIdx.x;
    float z[4];
    for(int k=0;k<4;k++)z[k]=h[k*D+i];
    for(int k=0;k<4;k++){
        float v=mix->post[k]*y[i];
        for(int j=0;j<4;j++)v+=z[j]*mix->comb[j*4+k];
        h[k*D+i]=v;
    }
}
__global__ void norm(float* v,const float* w,int n,int stride=0){
    v+=blockIdx.y*stride;
    float z=0;
    for(int i=threadIdx.x;i<n;i+=256)z+=v[i]*v[i];
    z=rsqrtf(reduce(z)/n+1e-20f);
    for(int i=threadIdx.x;i<n;i+=256)v[i]*=z*w[i];
}
__global__ void pool(State* t,Timeline* kv,int src,int pair,bool save){
    int i=threadIdx.x;
    float* old=kv->prior[src][pair%(RING_CAP/2)][0];float* score=kv->prior[src][pair%(RING_CAP/2)][1];
    if(save){old[i]=t->c[i];score[i]=t->g[i];}
    else{
        float a=1.f/(1+expf(t->g[i]-score[i]));
        t->c[i]=old[i]*a+(1-a)*t->c[i];
    }
}
__global__ void rotate(float* data,const float* freq,int pos,int quant,bool inv,FP8Row* out8=nullptr,NVRow* out4=nullptr,int stride=0,int step=1,int ring=-1){
    data+=blockIdx.y*stride;pos+=blockIdx.y*step;
    if(ring>=0)out8+=(ring+blockIdx.y)%RING_CAP;
    if(out4)out4+=blockIdx.y;
    int i=threadIdx.x;
    auto v=data+blockIdx.x*HD;
    float a=v[i],b=__shfl_xor_sync(~0u,a,1);
    if(i>=448){
        float theta=freq[(i-448)/2]*pos*(inv?-1:1);
        a=a*cosf(theta)+(i%2?b:-b)*sinf(theta);
    }
    if(quant){
        float peak=fabsf(a);
        for(int k=quant==1?16:8;k;k/=2)peak=fmaxf(peak,__shfl_xor_sync(~0u,peak,k));
        if(quant==1){
            float s=exp2f(ceilf(log2f(fmaxf(peak,1e-4f)/448.f)));
            auto q=pack8(a/s);
            if(out8){out8->x[i]=q;if(i%32==0)out8->scale[i/32]=s;return;}
            a=unpack8(q)*s;
        }else{
            float s=unpack8(pack8(fmaxf(peak/6.f,1.f/512)));
            float value=a/s,other=__shfl_xor_sync(~0u,value,1);
            if(!(i%2))out4->x[i/2]=pack4(value,other);
            if(!(i%16))out4->scale[i/16]=pack8(s);
            return;
        }
    }
    v[i]=a;
}
__device__ __forceinline__ float cached(const Timeline* kv,int pos,int l,int src,int n,int r,int j){
    if(l>=L)return kv->ring[l][(pos+5-n+r)%RING_CAP].get(j);
    if(r<n)return kv->ring[l][((pos/W)*W+r-(r>pos%W?W:0))%RING_CAP].get(j);
    return kv->banks.longkv[src][r-n].get(j);
}
// The GGUF indexer uses power-of-two scaled E2M1 in groups of 32.
__global__ void indexRound(float* p,const float* freq,int pos,int stride=0,int step=1){
    p+=blockIdx.y*stride;pos+=blockIdx.y*step;
    int i=threadIdx.x;
    p+=128*blockIdx.x;
    float v=p[i],other=__shfl_xor_sync(~0u,v,1);
    if(i>=64){
        float a=pos*freq[(i-64)/2];
        v=v*cosf(a)+(i%2?other:-other)*sinf(a);
    }
    float peak=fabsf(v);
    for(int d=16;d;d/=2)peak=fmaxf(peak,__shfl_xor_sync(~0u,peak,d));
    float s=exp2f(ceilf(log2f(fmaxf(peak/6.f,1.17549435e-38f))));
    p[i]=round4(v/s)*s;
}
__device__ __forceinline__ int sourceRow(int r,const int* groups){
    return groups?groups[r/BLOCK_KEYS]*BLOCK_KEYS+r%BLOCK_KEYS:r;
}
__global__ void indexScores(const State* d,Timeline* kv,int src,int count,const Byte* mask,const int* groups=nullptr){
    int r=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;
    if(r>=count)return;
    if(mask&&!mask[r/BLOCK_KEYS]){
        if(!lane)kv->indexScores[r]=-CUDART_INF_F;
        return;
    }
    float key[4],score=0;
    #pragma unroll
    for(int j=0;j<4;j++)key[j]=kv->banks.indexKeys[src][sourceRow(r,groups)].x[lane+j*32];
    for(int h=0;h<32;h++){
        float dot=0;
        #pragma unroll
        for(int j=0;j<4;j++)dot=fmaf(key[j],d->indexQ[h][lane+j*32],dot);
        dot=sum32(dot);
        if(!lane)score=fmaf(fmaxf(0.f,dot),d->indexWeights[h]/64.f,score);
    }
    if(!lane)kv->indexScores[r]=score;
}
__global__ void blockMax(Timeline* kv,int count){
    int b=blockIdx.x*256+threadIdx.x,first=b*BLOCK_KEYS;
    if(first>=count)return;
    float peak=-CUDART_INF_F;
    for(int i=first;i<min(first+BLOCK_KEYS,count);i++)peak=fmaxf(peak,kv->indexScores[i]);
    kv->blockScores[b]=first+BLOCK_KEYS>=count?CUDART_INF_F:peak;
}
__device__ __forceinline__ unsigned scoreKey(float x){
    unsigned u=x==0.f?0u:__float_as_uint(x);
    return u^((u>>31)?~0u:0x80000000u);
}
// Four radix passes find the exact threshold. Stable compaction takes
// the earliest threshold ties, then emits all winners in temporal order.
// A single CTA avoids any device-wide scratch or host synchronization.
__global__ void indexSelect(const float* scores,int count,int* rows,Byte* blocks=nullptr,
                            int stride=0,int pos=0,int ratio=1,Timeline* kv=nullptr,
                            int wanted=TOP,const int* groups=nullptr){
    if(stride){
        pos+=blockIdx.x;
        count=(pos+1)/ratio;
        scores+=size_t(stride)*blockIdx.x;
        if(blocks){
            if(count<=KEEP_BLOCKS*BLOCK_KEYS)return;
            count=(count+BLOCK_KEYS-1)/BLOCK_KEYS;
            blocks=kv->candidates[pos%CHUNK];
        }else{
            if(count<=TOP)return;
            rows=kv->selected[pos%CHUNK];
        }
    }
    __shared__ int bins[256],need,base,eq[16],gt[16];
    __shared__ unsigned prefix;
    int i=threadIdx.x,lane=i%32,warp=i/32;
    if(!i){need=blocks?KEEP_BLOCKS:wanted;prefix=0;base=0;}
    unsigned mask=0;
    for(int shift=24;shift>=0;shift-=8){
        if(i<256)bins[i]=0;
        __syncthreads();
        for(int j=i;j<count;j+=512){
            unsigned key=scoreKey(scores[j]);
            if((key&mask)==prefix){
                unsigned digit=(key>>shift)&255;
                unsigned peers=__match_any_sync(__activemask(),digit);
                if(lane==__ffs(peers)-1)atomicAdd(bins+digit,__popc(peers));
            }
        }
        __syncthreads();
        if(!i){
            int b=255;
            while(b>0&&need>bins[b]){need-=bins[b];--b;}
            prefix|=unsigned(b)<<shift;
        }
        mask|=255u<<shift;
        __syncthreads();
    }
    for(int start=0;start<count;start+=512){
        int j=start+i;
        unsigned key=j<count?scoreKey(scores[j]):0;
        unsigned higher=__ballot_sync(~0u,j<count&&key>prefix);
        unsigned same=__ballot_sync(~0u,j<count&&key==prefix);
        if(!lane){gt[warp]=__popc(higher);eq[warp]=__popc(same);}
        __syncthreads();
        int g=__popc(higher&((1u<<lane)-1)),e=__popc(same&((1u<<lane)-1));
        for(int w=0;w<warp;w++){g+=gt[w];e+=eq[w];}
        bool keep=key>prefix||(key==prefix&&e<need);
        if(j<count){
            if(blocks)blocks[j]=keep;
            else if(keep)rows[base+g+min(e,need)]=sourceRow(j,groups);
        }
        int left=need,offset=base;
        if(i==511){
            int ties=min(e+int(j<count&&key==prefix),left);
            offset+=g+int(j<count&&key>prefix)+ties;left-=ties;
        }
        __syncthreads();
        if(i==511){need=left;base=offset;}
        __syncthreads();
    }
}
__global__ void gatherScores(const float* scores,float* compact,const int* groups,int n){
    int r=blockIdx.x*blockDim.x+threadIdx.x;
    if(r<n)compact[r]=scores[sourceRow(r,groups)];
}
inline void selectRows(State* d,Timeline* kv,int l,int src,int pos,int count,cudaStream_t s,
                       int* compactGroups=nullptr){
    bool sparse=count>KEEP_BLOCKS*BLOCK_KEYS;
    if(sparse&&compactGroups){
        // A global top-512 key belongs to one of the 512 highest block
        // maxima (ties keep the earliest ID). Keep 2048, including the
        // forced final block, in temporal order. Only the last can be short.
        static_assert(KEEP_BLOCKS>TOP&&KEEP_BLOCKS*BLOCK_KEYS<=CTX/BLOCK_KEYS);
        int used=KEEP_BLOCKS*BLOCK_KEYS-(BLOCK_KEYS-count%BLOCK_KEYS)%BLOCK_KEYS;
        const float* scores=kv->indexScores;
        if(l<=20){
            indexScores<<<(count+3)/4,128,0,s>>>(d,kv,src,count,nullptr);
            int n=(count+BLOCK_KEYS-1)/BLOCK_KEYS;
            blockMax<<<(n+255)/256,256,0,s>>>(kv,count);
            indexSelect<<<1,512,0,s>>>(kv->blockScores,n,compactGroups,nullptr,0,0,1,nullptr,KEEP_BLOCKS);
            gatherScores<<<(used+255)/256,256,0,s>>>(scores,kv->blockScores,compactGroups,used);
            scores=kv->blockScores;
        }else{
            // Layer 20 already published the block IDs for this query.
            indexScores<<<(used+3)/4,128,0,s>>>(d,kv,src,used,nullptr,compactGroups);
        }
        indexSelect<<<1,512,0,s>>>(scores,used,kv->selected[pos%CHUNK],nullptr,0,0,1,nullptr,TOP,compactGroups);
        return;
    }
    auto mask=kv->candidates[pos%CHUNK];
    indexScores<<<(count+3)/4,128,0,s>>>(d,kv,src,count,l>20&&sparse?mask:nullptr);
    if(l==20&&sparse){
        int n=(count+BLOCK_KEYS-1)/BLOCK_KEYS;
        blockMax<<<(n+255)/256,256,0,s>>>(kv,count);
        indexSelect<<<1,512,0,s>>>(kv->blockScores,n,nullptr,mask);
    }
    indexSelect<<<1,512,0,s>>>(kv->indexScores,count,kv->selected[pos%CHUNK]);
}
// Split the score calculation across KV tiles. The same KV row is used
// by all 64 heads, so unpack once, not once per head and projection.
struct AttentionScratch {
    float rows[W+TOP][HD],scores[64][W+TOP],inv[64];
};
__device__ __forceinline__ int visibleRows(int pos,int l){
    return min(W,pos+1)+(l<2?0:min(TOP,(pos+1)/(l<20?2:1)));
}
__global__ void unpackKV(AttentionScratch* a,const Timeline* kv,int pos,int l,int src,int n){
    if(gridDim.z>1){
        a+=blockIdx.z;pos+=blockIdx.z;n=min(W,pos+1);
        if(blockIdx.x>=visibleRows(pos,l))return;
    }
    int r=blockIdx.x,i=threadIdx.x;
    int at=(l>=2&&l<L&&(pos+1)/(l<20?2:1)>TOP&&r>=n)?n+kv->selected[pos%CHUNK][r-n]:r;
    a->rows[r][i]=cached(kv,pos,l,src,n,at,i);
}
__global__ void scoreKV(const State* t,AttentionScratch* a,int count,int pos=0,int l=0){
    if(gridDim.z>1){t+=blockIdx.z;a+=blockIdx.z;count=visibleRows(pos+blockIdx.z,l);}
    int r=blockIdx.x*4+threadIdx.x/32,h=blockIdx.y,lane=threadIdx.x%32;
    if(r>=count)return;
    float dot=0;
    #pragma unroll
    for(int j=lane;j<HD;j+=32)dot=fmaf(t->q[h*HD+j],a->rows[r][j],dot);
    dot=sum32(dot);
    if(!lane)a->scores[h][r]=dot*rsqrtf(float(HD));
}
// Keep the original 256-way denominator reduction and ordered value
// accumulation. Merging online softmax chunks would reassociate both.
__global__ void softmaxKV(AttentionScratch* a,int count,const float* sink,int pos=0,int l=0){
    if(gridDim.z>1){a+=blockIdx.z;count=visibleRows(pos+blockIdx.z,l);}
    int h=blockIdx.x,i=threadIdx.x;
    auto z=a->scores[h];
    float best=sink[h];
    for(int r=i;r<count;r+=256)best=fmaxf(best,z[r]);
    __shared__ float peaks[8];
    for(int d=16;d;d/=2)best=fmaxf(best,__shfl_xor_sync(~0u,best,d));
    if(!(i%32))peaks[i/32]=best;
    __syncthreads();
    best=peaks[i%8];
    for(int d=4;d;d/=2)best=fmaxf(best,__shfl_xor_sync(~0u,best,d));
    float sum=0;
    for(int r=i;r<count;r+=256){float v=expf(z[r]-best);z[r]=v;sum+=v;}
    sum=reduce(sum);
    if(!i)a->inv[h]=1.f/(sum+expf(sink[h]-best));
}
__global__ void attend(State* t,const AttentionScratch* a,int count,int pos=0,int l=0){
    if(gridDim.z>1){t+=blockIdx.z;a+=blockIdx.z;count=visibleRows(pos+blockIdx.z,l);}
    int h=blockIdx.y,i=blockIdx.x*128+threadIdx.x;
    float acc=0;
    #pragma unroll 8
    for(int r=0;r<count;++r)acc=fmaf(a->scores[h][r],a->rows[r][i],acc);
    t->o[h*HD+i]=acc*a->inv[h];
}
}
#include "decode_attention.cuh"
namespace tc {
inline void decodeAttention(State* t,Timeline* kv,int pos,int l,int src,int n,int nc,
                            const float* sink,AttentionScratch* a,cudaStream_t stream,int rows=1){
    static const bool sparkAttn=qalt_os::env_str("TC_SPARK_ATTN")=="1";
    if(sparkAttn){
        decodeAttentionSpark(t,kv,pos,l,src,n,nc,sink,a,stream,rows);
        return;
    }
    if(rows>1){
        int last=pos+rows;
        int width=std::min(W,last)+(l<2?0:std::min(TOP,last/(l<20?2:1)));
        unpackKV<<<dim3(width,1,rows),HD,0,stream>>>(a,kv,pos,l,src,n);
        scoreKV<<<dim3((width+3)/4,64,rows),128,0,stream>>>(t,a,width,pos,l);
        softmaxKV<<<dim3(64,1,rows),256,0,stream>>>(a,width,sink,pos,l);
        attend<<<dim3(HD/128,64,rows),128,0,stream>>>(t,a,width,pos,l);
        return;
    }
    int count=n+std::min(nc,512);
    unpackKV<<<count,HD,0,stream>>>(a,kv,pos,l,src,n);
    scoreKV<<<dim3((count+3)/4,64),128,0,stream>>>(t,a,count);
    softmaxKV<<<64,256,0,stream>>>(a,count,sink);
    attend<<<dim3(HD/128,64),128,0,stream>>>(t,a,count);
}
}
