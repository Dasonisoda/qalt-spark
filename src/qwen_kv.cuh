#pragma once
namespace qw {
// Sixteen independent 32-channel quantizers in each of K and V. Indexer
// pooling is in float, including groups straddling a prefill boundary.
struct alignas(16) PackedKV {
    signed char k[512],v[512];
    __half ks[16],vs[16];
    __half idx[128];
};
static_assert(sizeof(PackedKV)==1344);
__global__ void packKV(const KV* src,PackedKV* dst,const int* current=nullptr){
    if(current)dst+=*current;
    int i=threadIdx.x,g=blockIdx.x;
    auto& d=dst[blockIdx.y];
    auto& x=src[blockIdx.y];
    int j=(g%16)*32+i;
    float v=g<16?x.k[j]:x.v[j];
    float a=fabsf(v);
    for(int s=16;s;s/=2)a=fmaxf(a,__shfl_xor_sync(~0u,a,s));
    float scale=fmaxf(a/127.f,1.e-30f);
    if(!i)(g<16?d.ks:d.vs)[g%16]=__float2half(scale);
    (g<16?d.k:d.v)[j]=(signed char)__float2int_rn(v/scale);
    if(g<4)d.idx[g*32+i]=__float2half(x.idx[g*32+i]);
}
__global__ void pooledIndex(const PackedKV* rows,KV* scratch,int first,const int* current=nullptr,int n=1){
    if(current){
        first=*current/4;
        if(first+blockIdx.x>=(*current+n)/4)return;
    }
    int t=4*(first+blockIdx.x),j=threadIdx.x;
    float sum=0;
    for(int i=0;i<4;i++)sum+=__half2float(rows[t+i].idx[j]);
    scratch[blockIdx.x].idx[j]=sum*.25f;
}
__global__ void commitIndex(PackedKV* rows,const KV* scratch,int first,const int* current=nullptr,int n=1){
    if(current){
        first=*current/4;
        if(first+blockIdx.x>=(*current+n)/4)return;
    }
    int j=threadIdx.x;
    rows[4*(first+blockIdx.x)+3].idx[j]=__float2half(scratch[blockIdx.x].idx[j]);
}
__global__ void scoreIndex(Work* b,const PackedKV* rows,int blocks,const int* current=nullptr){
    if(current)blocks=(*current+gridDim.y)/4;
    int lane=threadIdx.x%32,t=blockIdx.x*4+threadIdx.x/32;
    if(t>=blocks)return;
    b+=blockIdx.y;
    float score=0;
    for(int h=0;h<4;h++){
        float dot=0;
        for(int i=lane;i<128;i+=32)dot+=__half2float(rows[t*4+3].idx[i])*b->ik[h*128+i];
        score+=fmaxf(0.f,sum32(dot));
    }
    if(!lane)b->score[t]=score;
}
// Indexer has four queries per token and one key per completed group.
__global__ void gatherIndex(const Work* b,const PackedKV* rows,__half* keys,__half* queries,int blocks,int n){
    int i=blockIdx.x,j=threadIdx.x;
    if(i<blocks)keys[i*128+j]=rows[4*i+3].idx[j];
    if(i<n)for(int h=0;h<4;h++)queries[i*512+h*128+j]=__float2half(b[i].ik[h*128+j]);
}
__global__ void sumIndex(Work* b,const float* y,int blocks){
    int i=blockIdx.x*256+threadIdx.x,r=blockIdx.y;
    if(i>=blocks)return;
    float sum=0;
    for(int h=0;h<4;h++)sum+=fmaxf(y[(r*4+h)*blocks+i],0.f);
    b[r].score[i]=sum;
}
__device__ inline int prefixCount(int take,int* partial){
    int lane=threadIdx.x%32,warp=threadIdx.x/32;
    unsigned mask=__ballot_sync(~0u,take!=0);
    if(!lane)partial[warp]=__popc(mask);
    __syncthreads();
    int n=__popc(mask&(~0u>>(31-lane)));
    for(int j=0;j<warp;j++)n+=partial[j];
    return n;
}
// Stable radix selection for non-negative index scores. Break ties by
// ascending block id. Causal masking precedes the 512th order statistic.
__global__ void chooseBlocks(Work* b,int pos,const int* current=nullptr){
    if(current)pos=*current;
    int r=blockIdx.x,n=pos+r+1,k=n/4,i=threadIdx.x;
    if(k<=512)return;
    b+=r;
    __shared__ int hist[256],used,remaining;
    __shared__ unsigned prefix;
    if(!i){prefix=0;remaining=512;used=0;}
    __syncthreads();
    unsigned mask=0;
    for(int shift=24;shift>=0;shift-=8){
        hist[i]=0;
        __syncthreads();
        for(int j=i;j<k;j+=256){
            unsigned x=__float_as_uint(b->score[j]);
            if((x&mask)==prefix)atomicAdd(hist+((x>>shift)&255),1);
        }
        __syncthreads();
        // Exclusive count of greater buckets. Only one lane can own
        // the desired rank, including when the entire histogram ties.
        if(i<32){
            int target=remaining;
            #pragma unroll
            for(int base=255;base>=0;base-=32){
                int v=hist[base-i],sum=v;
                #pragma unroll
                for(int d=1;d<32;d*=2){
                    int u=__shfl_up_sync(~0u,sum,d);
                    if(i>=d)sum+=u;
                }
                int total=__shfl_sync(~0u,sum,31);
                if(target<=total){
                    if(sum-v<target&&target<=sum){
                        prefix|=unsigned(base-i)<<shift;
                        remaining=target-(sum-v);
                    }
                    break;
                }
                target-=total;
            }
        }
        mask|=255u<<shift;
        __syncthreads();
    }
    for(int base=0;base<k;base+=256){
        int j=base+i;
        unsigned x=j<k?__float_as_uint(b->score[j]):0;
        int eq=j<k&&x==prefix;
        int rank=prefixCount(eq,hist);
        int take=j<k&&(x>prefix||(eq&&rank<=remaining));
        int slot=prefixCount(take,hist+8);
        if(take)for(int d=0;d<4;d++)b->ids[4*(used+slot-1)+d]=4*j+d;
        __syncthreads();
        if(i==255){used+=slot;remaining-=rank;}
        __syncthreads();
    }
    if(i<n%4)b->ids[2048+i]=4*k+i;
}
__device__ inline int attended(int n){return n/4>512?2048+n%4:n;}
__device__ inline int sourceRow(const Work& b,int n,int i){return n/4>512?b.ids[i]:i;}
__global__ void packedScores(Work* b,const PackedKV* rows,int pos){
    int t=blockIdx.x*4+threadIdx.x/32,h=blockIdx.y,n=pos+blockIdx.z+1;
    if(t>=attended(n))return;
    b+=blockIdx.z;
    auto& kv=rows[sourceRow(*b,n,t)];
    float a=0;
    for(int j=threadIdx.x%32;j<256;j+=32){
        int i=h/12*256+j;
        a+=kv.k[i]*__half2float(kv.ks[i/32])*b->q[h*512+j];
    }
    a=sum32(a);
    if(threadIdx.x%32==0)b->probs[h*2052+t]=a/16;
}
__device__ inline float peak256(float v){
    __shared__ float peaks[8];
    int i=threadIdx.x;
    for(int d=16;d;d/=2)v=fmaxf(v,__shfl_xor_sync(~0u,v,d));
    if(!(i%32))peaks[i/32]=v;
    __syncthreads();
    v=peaks[i%8];
    for(int d=4;d;d/=2)v=fmaxf(v,__shfl_xor_sync(~0u,v,d));
    return v;
}
__global__ void packedAttend(Work* b,const PackedKV* rows,int pos){
    b+=blockIdx.y;
    int n=pos+blockIdx.y+1,h=blockIdx.x,j=threadIdx.x,k=attended(n);
    auto p=b->probs+h*2052;
    float a=-CUDART_INF_F;
    for(int t=j;t<k;t+=256)a=fmaxf(a,p[t]);
    a=peak256(a);
    float sum=0;
    for(int t=j;t<k;t+=256){p[t]=expf(p[t]-a);sum+=p[t];}
    sum=blockSum(sum);
    float y=0;
    int i=h/12*256+j;
    for(int t=0;t<k;t++){
        auto& kv=rows[sourceRow(*b,n,t)];
        y+=p[t]*(kv.v[i]*__half2float(kv.vs[i/32]));
    }
    b->context[h*256+j]=y/sum*sigmoid(b->q[h*512+256+j]);
}

// One block per head and selected KV tile. Keep a local maximum and
// unnormalized numerator so underflow in a distant tile is harmless.
constexpr int splitTokens=64, maxSplits=(2051+splitTokens-1)/splitTokens;
struct AttnPart {float y[256],peak,denom;};
__global__ void splitKV(const Work* b,const PackedKV* rows,int pos,AttnPart* partial,const int* current=nullptr){
    if(current)pos=*current;
    int h=blockIdx.y,tile=blockIdx.x,r=blockIdx.z,j=threadIdx.x;
    int n=pos+r+1,base=splitTokens*tile,k=min(splitTokens,attended(n)-base);
    if(k<=0)return;
    b+=r;
    __shared__ float scores[splitTokens];
    __shared__ int index[splitTokens];
    if(j<k)index[j]=sourceRow(*b,n,base+j);
    __syncthreads();
    int lane=j%32,off=h/12*256;
    float q[8];
    #pragma unroll
    for(int i=0;i<8;i++)q[i]=b->q[h*512+i*32+lane];
    for(int u=j/32;u<k;u+=8){
        auto& kv=rows[index[u]];
        float dot=0;
        #pragma unroll
        for(int i=0;i<8;i++)dot+=(kv.k[off+i*32+lane]*__half2float(kv.ks[off/32+i]))*q[i];
        dot=sum32(dot);
        if(!lane)scores[u]=dot/16;
    }
    __syncthreads();
    float a=j<k?scores[j]:-CUDART_INF_F;
    float peak=peak256(a),p=__expf(a-peak);
    if(j<k)scores[j]=p;
    float denom=blockSum(p);
    float y=0;
    #pragma unroll 8
    for(int u=0;u<k;u++){
        auto& kv=rows[index[u]];
        y+=scores[u]*(kv.v[off+j]*__half2float(kv.vs[(off+j)/32]));
    }
    auto& out=partial[(r*24+h)*maxSplits+tile];
    out.y[j]=y;
    if(!j){out.peak=peak;out.denom=denom;}
}
__global__ void mergeKV(Work* b,int pos,const AttnPart* partial,const int* current=nullptr){
    if(current)pos=*current;
    int h=blockIdx.x,r=blockIdx.y,j=threadIdx.x;
    int k=(attended(pos+r+1)+splitTokens-1)/splitTokens;
    partial+=(r*24+h)*maxSplits;
    __shared__ float weights[maxSplits];
    float peak=peak256(j<k?partial[j].peak:-CUDART_INF_F);
    float d=0;
    if(j<k){
        float w=__expf(partial[j].peak-peak);
        weights[j]=w;d=w*partial[j].denom;
    }
    float denom=blockSum(d),a=0;
    #pragma unroll 4
    for(int i=0;i<k;i++)a+=partial[i].y[j]*weights[i];
    b[r].context[h*256+j]=a/denom*sigmoid(b[r].q[h*512+256+j]);
}
inline void decodeKV(Work* b,const PackedKV* rows,int pos,int n,AttnPart* scratch,cudaStream_t stream,const int* current=nullptr){
    int tiles=current?maxSplits:(std::min(2051,pos+n)+splitTokens-1)/splitTokens;
    splitKV<<<dim3(tiles,24,n),256,0,stream>>>(b,rows,pos,scratch,current);
    mergeKV<<<dim3(24,n),256,0,stream>>>(b,pos,scratch,current);
}

// Reuse Tensor's expansion arenas. Pack both KV heads only once per
// chunk. Score tiles are bounded independently of the 64K timeline.
__global__ void expandKV(const PackedKV* rows,__half* k,__half* v,int len){
    int j=threadIdx.x,t=blockIdx.x,h=blockIdx.y,i=h*256+j;
    int a=(h*gridDim.x+t)*256+j;
    k[a]=__float2half(t<len?rows[t].k[i]*__half2float(rows[t].ks[i/32]):0.f);
    v[a]=__float2half(t<len?rows[t].v[i]*__half2float(rows[t].vs[i/32]):0.f);
}
__global__ void gatherQ(const Work* b,__half* q){
    int h=blockIdx.y,r=blockIdx.x,j=threadIdx.x;
    q[((h/12*gridDim.x+r)*12+h%12)*256+j]=__float2half(b[r].q[h*512+j]);
}
__global__ void normalizeQK(const Work* b,const float* scores,__half* p,int pos,int stride){
    int i=threadIdx.x,h=blockIdx.y,r=blockIdx.x,n=r+pos+1,k=attended(n);
    int base=((h/12*gridDim.x+r)*12+h%12)*stride;
    scores+=base;p+=base;
    float vals[9],peak=-CUDART_INF_F;
    #pragma unroll
    for(int d=0;d<9;d++){
        int t=i+d*256;
        vals[d]=t<k?scores[sourceRow(b[r],n,t)]/16:-CUDART_INF_F;
        peak=fmaxf(peak,vals[d]);
    }
    peak=peak256(peak);
    float sum=0;
    #pragma unroll
    for(int d=0;d<9;d++)sum+=(vals[d]=__expf(vals[d]-peak));
    sum=blockSum(sum);
    for(int t=i;t<stride;t+=256)p[t]=__float2half(0.f);
    __syncthreads();
    for(int t=i;t<k;t+=256)p[sourceRow(b[r],n,t)]=__float2half(vals[t/256]/sum);
}
__global__ void scatterAV(Work* b,const float* y){
    int h=blockIdx.y,r=blockIdx.x,j=threadIdx.x;
    b[r].context[h*256+j]=y[((h/12*gridDim.x+r)*12+h%12)*256+j]*sigmoid(b[r].q[h*512+256+j]);
}
}
