#pragma once
#include <cublas_v2.h>
#include "qwen_kv.cuh"
#include "qwen_int8.cuh"
#include "qwen_wy.cuh"
namespace qw {
constexpr int chunk=2048, scratchRows=1024, pitch=sizeof(Work)/4, kvPitch=sizeof(KV)/4, ffn=640;
struct Pair {int row,slot;};
struct Group {
    const Byte *gate,*up,*down;
    const Pair* map;
    int count;
};
struct Wave {Group g[10];};
struct Routing {float weights[10];int count;};

// Only the bounded, unmasked top ten feed admission. Keep the actual
// selected weights and expert addresses on device during decode.
struct Feedback {int ids[10],active,local,mask;};
struct Candidates {int ids[10];float values[10];};
struct Mask {unsigned bits[16]{};};
struct Address {const Byte* ptr;bool host;};
struct Selection {
    Wave local,remote;
    Pair map[10];
    const Byte* source[10];
    Routing route;
    int transfers;
};
__device__ inline bool topTen(const Work* b,int* ids,float* logits,const Mask* mask){
    int lane=threadIdx.x;
    float local[16];
    #pragma unroll
    for(int j=0;j<16;j++)local[j]=!mask||(mask->bits[j]&(1u<<lane))?b->router[32*j+lane]:-CUDART_INF_F;

    for(int k=0;k<10;k++){
        float best=-CUDART_INF_F;
        int id=512;
        #pragma unroll
        for(int j=0;j<16;j++){
            if(local[j]>best){best=local[j];id=32*j+lane;}
        }
        for(int d=16;d;d/=2){
            float a=__shfl_xor_sync(~0u,best,d);
            int i=__shfl_xor_sync(~0u,id,d);
            if(a>best||(a==best&&i<id)){best=a;id=i;}
        }
        if(id>=512)return false;
        ids[k]=id;logits[k]=best;
        #pragma unroll
        for(int j=0;j<16;j++)if(32*j+lane==id)local[j]=-CUDART_INF_F;
    }
    return true;
}
// Both resident decode paths protect the top three routes and all VRAM
// hits. Bound the total omitted host weight against the original top ten,
// then normalize once. Exact mode bypasses pruning.
__device__ inline float residentMassFloor(int policy){
    return policy==2?.80f:.98f;
}
// Build one group per distinct expert. The compacted slots retain the
// original top-ten order so accumulation matches a single-token launch.
struct UnionPlan {
    Group groups[80],cold[20];
    const Byte* src[20];
    Pair members[80][8];
    Routing routes[8];
    int ids[80];
};
__global__ void unionRoutes(const Work* b,const Address* table,UnionPlan* plan,int policy,Feedback* obs,int gpuPct=100){
    int r=blockIdx.x;
    int ids[10];float z[10];
    auto& route=plan->routes[r];
    if(!topTen(b+r,ids,z,nullptr)){
        if(!threadIdx.x){route.count=-1;obs[r].active=-1;}
        return;
    }
    if(threadIdx.x)return;
    float mass=0,peak=z[0];
    for(int i=0;i<10;i++){
        obs[r].ids[i]=ids[i];
        mass+=(z[i]=expf(z[i]-peak));
    }
    float kept=mass;
    if(policy)for(int i=9;i>=3;i--){
        if(table[ids[i]].host&&kept-z[i]>=mass*residentMassFloor(policy)){
            kept-=z[i];z[i]=0;
        }
    }
    int local=0,n=0,mask=0;
    for(int i=0;i<10;i++)if(z[i]>0){
        mask|=1<<i;
        // The same expert must have the same owner in every row.
        bool cpu=gpuPct<100&&table[ids[i]].host&&((unsigned(ids[i])*2654435769u)>>8)%100>=gpuPct;
        plan->ids[10*r+n]=cpu?~ids[i]:ids[i];
        local+=!table[ids[i]].host;
        route.weights[n++]=z[i]/kept;
    }
    route.count=n;
    obs[r].active=n;obs[r].local=local;obs[r].mask=mask;
}
__global__ void unionGroups(UnionPlan* plan,const Address* table,int gu,int rows,Byte* stage,int bytes){
    __shared__ int transfers,local;
    if(!threadIdx.x){transfers=0;local=0;}
    if(threadIdx.x<10*rows)plan->groups[threadIdx.x].count=0;
    if(threadIdx.x<20)plan->cold[threadIdx.x].count=0;
    __syncthreads();
    int i=threadIdx.x;
    if(i>=10*rows)return;
    if(i%10>=plan->routes[i/10].count)return;
    int id=plan->ids[i];
    if(id<0)return;
    auto list=plan->members[i];
    int n=0;
    for(int r=0;r<rows;r++){
        for(int j=0;j<plan->routes[r].count;j++)if(plan->ids[10*r+j]==id){
            if(r<i/10)return;
            list[n++]={r,j};
            break;
        }
    }
    auto p=table[id].ptr;
    if(stage&&table[id].host){
        int slot=atomicAdd(&transfers,1);
        if(slot<20){
            plan->src[slot]=p;
            p=stage+slot*bytes;
            plan->cold[slot]={p,p+gu,p+gu*2,list,n};
            return;
        }
    }
    plan->groups[atomicAdd(&local,1)]={p,p+gu,p+gu*2,list,n};
}
// Limit the number of CTAs stalled on PCIe. The cold prefix is compact.
__global__ void stageUnion(const UnionPlan* plan,int bytes){
    for(int i=0;i<20&&plan->cold[i].count;i++){
        auto src=(const uint4*)plan->src[i];
        auto dst=(uint4*)plan->cold[i].gate;
        for(int j=blockIdx.x*blockDim.x+threadIdx.x;j<bytes/16;j+=gridDim.x*blockDim.x)dst[j]=src[j];
    }
}
__global__ void candidates(const Work* b,Candidates* dst,Mask mask,bool filter){
    int ids[10];
    float values[10];
    bool valid=topTen(b+blockIdx.x,ids,values,filter?&mask:nullptr);
    auto& out=dst[blockIdx.x];
    if(threadIdx.x)return;
    if(!valid){out.ids[0]=-1;return;}
    for(int i=0;i<10;i++){out.ids[i]=ids[i];out.values[i]=values[i];}
}
__global__ void selectResident(Work* b,const Address* table,Selection* out,
                               Byte* stage,int gu,int bytes,int policy,Feedback* feedback=nullptr){
    int lane=threadIdx.x,ids[10];
    float logits[10];
    if(!topTen(b,ids,logits,nullptr)){
        if(!lane){*out={};out->route.count=-1;if(feedback)feedback->active=-1;}
        return;
    }
    if(lane)return;
    float w[10],sum=0;
    for(int i=0;i<10;i++)sum+=(w[i]=expf(logits[i]-logits[0]));
    float kept=sum;
    int n=10;
    if(policy)for(int i=n-1;i>=3;i--){
        if(table[ids[i]].host&&kept-w[i]>=residentMassFloor(policy)*sum){kept-=w[i];w[i]=0;}
    }
    int a=0,h=0;
    for(int i=0;i<n;i++)if(w[i]>0){
        auto addr=table[ids[i]];
        int slot=a+h;
        out->map[slot]={0,slot};
        out->route.weights[slot]=w[i]/kept;
        auto p=addr.ptr;
        if(stage&&addr.host){out->source[h]=p;p=stage+h*bytes;}
        auto& g=addr.host?out->remote.g[h++]:out->local.g[a++];
        g={p,p+gu,p+2*gu,out->map+slot,1};
    }
    if(feedback){
        for(int i=0;i<10;i++)feedback->ids[i]=ids[i];
        feedback->active=a+h;feedback->local=a;
    }
    out->route.count=a+h;out->transfers=h;
    for(int i=a;i<10;i++)out->local.g[i].count=0;
    for(int i=h;i<10;i++)out->remote.g[i].count=0;
}
__global__ void stageResident(const Selection* sel,Byte* stage,int bytes){
    int e=blockIdx.y;
    if(e>=sel->transfers)return;
    auto dst=(int4*)(stage+e*bytes);
    auto src=(const int4*)sel->source[e];
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<bytes/16;i+=gridDim.x*blockDim.x)dst[i]=src[i];
}


__global__ void startRows(Work* b,const Byte* table,int stride,const int* ids,int pos=0){
    int j=blockIdx.x*256+threadIdx.x,r=blockIdx.y;
    if(!j)b[r].position=pos+r;
    float v=scalar(table+size_t(ids[r])*stride,21,j);
    for(int h=0;h<4;h++)b[r].residual[h*width+j]=v;
}
__global__ void finishRows(Work* b,const Routing* routing,const int* owner=nullptr,const float* host=nullptr){
    int j=blockIdx.x*256+threadIdx.x;
    b+=blockIdx.y;
    auto& r=routing[blockIdx.y];
    float a=r.count<0?CUDART_NAN_F:b->y[j]*sigmoid(b->shared);
    for(int i=0;i<r.count;i++)if(!owner||owner[10*blockIdx.y+i]>=0)
        a=fmaf(r.weights[i],b->parts[i*width+j],a);
    if(host)a+=host[blockIdx.y*width+j];
    for(int h=0;h<4;h++)b->residual[h*width+j]+=2.f*sigmoid(.25f*b->inject[h])*a;
}
__global__ void sharedAct(Work* b){
    int j=blockIdx.x*128+threadIdx.x;b+=blockIdx.y;
    b->gate[j]=silu(b->gate[j])*b->up[j];
}
__global__ void packShared(const Work* b,Activation<ffn>* dst){
    int j=blockIdx.x*128+threadIdx.x;
    b+=blockIdx.y;
    quantBlock(silu(b->gate[j])*b->up[j],j/32,dst[blockIdx.y]);
}
// The two shared matrices can have different encodings in the same layer.
__device__ inline void sharedTile(const Byte* w,int type,int i,float* v){
    switch(type){
#define TILE(Q) case Q: channels<Q>(w,i,v);break;
        TILE(12) TILE(13) TILE(14) TILE(21) TILE(23)
#undef TILE
    }
}
__device__ __forceinline__ void accumulatePair(const float* v,const float* w,const float* input,float& g,float& u){
    auto x=(const float4*)input;
    auto lo=__ldg(x),hi=__ldg(x+1);
    float a[]={lo.x,lo.y,lo.z,lo.w,hi.x,hi.y,hi.z,hi.w};
    float y=0,z=0;
    #pragma unroll
    for(int j=0;j<8;j++){y=fmaf(a[j],v[j],y);z=fmaf(a[j],w[j],z);}
    g+=y;u+=z;
}
template<int B> __global__ void sharedPair(Work* b,const Byte* gate,int gt,const Byte* up,int ut,int n){
    int r=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;
    float g[B]={},u[B]={};
    for(int i=lane*8;i<width;i+=256){
        float v[8],w[8];
        sharedTile(gate,gt,r*width+i,v);
        sharedTile(up,ut,r*width+i,w);
        #pragma unroll
        for(int t=0;t<B;t++)if(t<n)accumulatePair(v,w,b[t].x+i,g[t],u[t]);
    }
    #pragma unroll
    for(int t=0;t<B;t++)if(t<n){
        float a=sum32(g[t]),z=sum32(u[t]);
        if(!lane)b[t].gate[r]=silu(a)*z;
    }
}

// Each CTA owns a 32-channel activation block. Reduce eight lanes per
// output and use one warp to quantize the entire SiLU product in place.
struct ExpertInputs {
    Activation<width> x[8];
    Activation<ffn> hidden[8][10];
};
template<int Q>
__global__ void packedGate(ExpertInputs* a,const Group* selected,int groups,int stride){
    int t=threadIdx.x,row=t/8,lane=t%8;
    __shared__ float block[2][32];
    for(int k=blockIdx.y;k<groups;k+=gridDim.y){
        auto g=selected[k];
        if(!g.count)return;
        int off=(blockIdx.x*32+row)*stride;
        for(int base=0;base<g.count;base+=2){
            bool pair=base+1<g.count;
            auto p=g.map[base],q=pair?g.map[base+1]:p;
            float u=0,v=0,w=0,z=0;
            #pragma unroll 4
            for(int i=8*lane;i<width;i+=64){
                auto gate=packedTile<Q>(g.gate+off,i),up=packedTile<Q>(g.up+off,i);
                u=dotPacked<Q>(gate,a->x[p.row],i,u);
                v=dotPacked<Q>(up,a->x[p.row],i,v);
                if(pair){
                    w=dotPacked<Q>(gate,a->x[q.row],i,w);
                    z=dotPacked<Q>(up,a->x[q.row],i,z);
                }
            }
            #pragma unroll
            for(int j=4;j;j/=2){
                u+=__shfl_down_sync(~0u,u,j,8);
                v+=__shfl_down_sync(~0u,v,j,8);
                w+=__shfl_down_sync(~0u,w,j,8);
                z+=__shfl_down_sync(~0u,z,j,8);
            }
            if(!lane){
                block[0][row]=silu(u)*v;
                if(pair)block[1][row]=silu(w)*z;
            }
            __syncthreads();
            if(t<32)quantBlock(block[0][t],blockIdx.x,a->hidden[p.row][p.slot]);
            if(pair&&t>=32&&t<64)quantBlock(block[1][t-32],blockIdx.x,a->hidden[q.row][q.slot]);
            __syncthreads();
        }
    }
}
template<int Q>
__global__ void packedDown(Work* b,const ExpertInputs* a,const Group* selected,int groups,int stride){
    int r=blockIdx.x*8+threadIdx.x/16,lane=threadIdx.x%16;
    for(int k=blockIdx.y;k<groups;k+=gridDim.y){
        auto g=selected[k];
        if(!g.count)return;
        for(int base=0;base<g.count;base+=2){
            bool pair=base+1<g.count;
            auto p=g.map[base],q=pair?g.map[base+1]:p;
            float u=0,v=0;
            #pragma unroll
            for(int i=8*lane;i<ffn;i+=128){
                auto w=packedTile<Q>(g.down+r*stride,i);
                u=dotPacked<Q>(w,a->hidden[p.row][p.slot],i,u);
                if(pair)v=dotPacked<Q>(w,a->hidden[q.row][q.slot],i,v);
            }
            #pragma unroll
            for(int j=8;j;j/=2){
                u+=__shfl_down_sync(~0u,u,j,16);
                v+=__shfl_down_sync(~0u,v,j,16);
            }
            if(!lane){
                b[p.row].parts[p.slot*width+r]=u;
                if(pair)b[q.row].parts[q.slot*width+r]=v;
            }
        }
    }
}
inline void packedWave(Work* b,ExpertInputs* x,const Group* selected,int groups,int gate,int down,cudaStream_t s){
    dim3 a(ffn/32,groups),d(width/8,std::min(groups,8));
    switch(gate){
#define GU(Q) case Q: packedGate<Q><<<a,256,0,s>>>(x,selected,groups,rowBytes(Q,width));break;
        GU(16) GU(17) GU(18) GU(21) GU(22)
#undef GU
        default:throw std::runtime_error("unsupported gate/up type");
    }
    switch(down){
#define DOWN(Q) case Q: packedDown<Q><<<d,128,0,s>>>(b,x,selected,groups,rowBytes(Q,ffn));break;
        DOWN(20) DOWN(42)
#undef DOWN
        default:throw std::runtime_error("unsupported down type");
    }
}

// A CTA owns four contiguous rows. Stage the two aligned spans once,
// including IQ3_S. Reuse each dequantized tile across up to eight routes.
// Keep a separate one-token specialization to bound register pressure.
template<int Q,bool down,int B=1>
__device__ __forceinline__ void applyGroup(Work* b,int stride,Group g,int first,int n){
    int r=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;
    float y[B]={},z[B]={};
    if constexpr(down){
        for(int i=lane*8;i<ffn;i+=256){
            float v[8];channels<Q>(g.down+r*stride,i,v);
            #pragma unroll
            for(int t=0;t<B;t++)if(t<n){
                auto p=g.map[first+t];
                y[t]+=consume8(v,b[p.row].gate+p.slot*ffn+i);
            }
        }
    }else{
        constexpr int bytes=Q==16?66:Q==17?74:Q==18?98:Q==21?110:82;
        constexpr int span=4*10*bytes;
        __shared__ uint4 tile[2*span/16];
        int base=blockIdx.x*span;
        for(int i=threadIdx.x;i<span/16;i+=128){
            tile[i]=__ldg((const uint4*)(g.gate+base)+i);
            tile[i+span/16]=__ldg((const uint4*)(g.up+base)+i);
        }
        __syncthreads();
        auto row=(const Byte*)tile+(r%4)*10*bytes;
        #pragma unroll 2
        for(int j=0;j<10;j++){
            int i=j*256+8*lane;
            float v[8],w[8];
            channels<Q>(row,i,v);
            channels<Q>(row+span,i,w);
            #pragma unroll
            for(int t=0;t<B;t++)if(t<n)
                accumulatePair(v,w,b[g.map[first+t].row].x+i,y[t],z[t]);
        }
    }
    #pragma unroll
    for(int t=0;t<B;t++)if(t<n){
        float a=sum32(y[t]);
        [[maybe_unused]] float d=down?0.f:sum32(z[t]);
        if(!lane){
            auto p=g.map[first+t];
            if constexpr(down)b[p.row].parts[p.slot*width+r]=a;
            else b[p.row].gate[p.slot*ffn+r]=silu(a)*d;
        }
    }
}
template<int Q,bool down,int B=1>
__global__ void routed(Work* b,Wave jobs,int stride,const Group* selected,int groups=0){
    if(!groups)groups=gridDim.y;
    // Device selections are compact. A fixed number of CTAs walks
    // through the populated prefix, rather than launching 80 full grids.
    int first=blockIdx.z*B;
    for(int i=blockIdx.y;i<groups;i+=gridDim.y){
        auto g=selected?selected[i]:jobs.g[i];
        int n=min(B,g.count-first);
        if(n<=0)return;
        if(n==1)applyGroup<Q,down,1>(b,stride,g,first,1);
        else applyGroup<Q,down,B>(b,stride,g,first,n);
        if constexpr(!down)if(i+gridDim.y<groups)__syncthreads();
    }
}
template<int B>
inline void tileWave(Work* b,Wave jobs,int groups,int n,int gateType,int downType,cudaStream_t stream=nullptr,const Group* selected=nullptr){
    int tiles=selected?std::min(groups,8):groups;
    dim3 a(ffn/4,tiles,(n+B-1)/B),d(width/4,tiles,(n+B-1)/B);
    switch(gateType){
#define GU(Q) case Q:routed<Q,false,B><<<a,128,0,stream>>>(b,jobs,rowBytes(Q,width),selected,groups);break;
        GU(16) GU(17) GU(18) GU(21) GU(22)
#undef GU
        default:throw std::runtime_error("unsupported gate/up type");
    }
    switch(downType){
        case 42:routed<42,true,B><<<d,128,0,stream>>>(b,jobs,rowBytes(42,ffn),selected,groups);break;
        case 20:routed<20,true,B><<<d,128,0,stream>>>(b,jobs,rowBytes(20,ffn),selected,groups);break;
        default:throw std::runtime_error("unsupported down type");
    }
}

inline void scalarWave(Work* b,Wave jobs,int groups,int n,int gateType,int downType,cudaStream_t stream=nullptr,const Group* selected=nullptr){
    if(n==1)tileWave<1>(b,jobs,groups,n,gateType,downType,stream,selected);
    else tileWave<8>(b,jobs,groups,n,gateType,downType,stream,selected);
}
template<int Q> __global__ void expandHalf(const Byte* src,Wave jobs,__half* out,int size,bool down){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=size/8)return;
    if(!src){
        auto g=jobs.g[blockIdx.y];
        src=down?g.down:(blockIdx.z?g.up:g.gate);
        out+=size*(blockIdx.y*gridDim.z+blockIdx.z);
    }
    float v[8];
    channels<Q>(src,i*8,v);
    alignas(16) __half h[8];
    #pragma unroll
    for(int j=0;j<8;j++)h[j]=__float2half_rn(v[j]);
    ((int4*)out)[i]=*(int4*)h;
}
__global__ void packInput(const float* x,__half* dst,int k){
    int i=blockIdx.x*256+threadIdx.x;
    if(i<k)dst[blockIdx.y*k+i]=__float2half(x[blockIdx.y*pitch+i]);
}
template<bool down,class T>
__global__ void gatherWave(Work* b,Wave jobs,const T* y,__half* dst){
    int j=blockIdx.x*128+threadIdx.x;
    auto g=jobs.g[blockIdx.z];
    int i=blockIdx.z*gridDim.y+blockIdx.y;
    float v=0;
    if(blockIdx.y<g.count){
        if constexpr(down)v=silu(float(y[2*ffn*i+j]))*float(y[2*ffn*i+ffn+j]);
        else v=b[g.map[blockIdx.y].row].x[j];
    }
    dst[i*(down?ffn:width)+j]=__float2half(v);
}
template<class T> __global__ void scatterWave(Work* b,Wave jobs,const T* y){
    int j=blockIdx.x*256+threadIdx.x;
    auto g=jobs.g[blockIdx.z];
    if(blockIdx.y>=g.count)return;
    auto p=g.map[blockIdx.y];
    b[p.row].parts[p.slot*width+j]=y[(blockIdx.z*gridDim.y+blockIdx.y)*width+j];
}
template<class T> __global__ void storeDense(float* y,const T* src,int m,int stride){
    int j=blockIdx.x*256+threadIdx.x;
    if(j<m)y[blockIdx.y*stride+j]=src[blockIdx.y*m+j];
}
// Keep the HC bottleneck in contiguous Tensor scratch. The up projection
// is consumed directly, without writing 10,240 intermediate floats per row.
__global__ void packHidden(const float* down,__half* hidden){
    int i=blockIdx.x*320+threadIdx.x;
    hidden[i]=__float2half(silu(.25f*down[i]));
}
__global__ void mixDense(Work* b,const float* up){
    int j=blockIdx.x*256+threadIdx.x;
    b+=blockIdx.y;
    up+=blockIdx.y*streams;
    float a=0;
    for(int i=j;i<streams;i+=width)a+=sigmoid(up[i])*b->normed[i];
    b->x[j]=a*.25f;
}
// The fast preset consumes normalized streams twice. Pack once for
// the tensor cores and reuse the packed rows for the final channel mix.
__global__ void packStreams(const Work* b,const float* scales,__half* normalized){
    int h=blockIdx.x*width;
    auto src=b[blockIdx.y].residual+h;
    float sum=0,v[10];
    #pragma unroll
    for(int i=0;i<10;i++){
        v[i]=src[threadIdx.x+256*i];
        sum+=v[i]*v[i];
    }
    float inv=rsqrtf(blockSum(sum)/width+1.e-6f);
    #pragma unroll
    for(int i=0;i<10;i++){
        int j=h+threadIdx.x+256*i;
        normalized[blockIdx.y*streams+j]=__float2half(v[i]*inv*scales[j]);
    }
}
__global__ void mixPacked(Work* b,const __half* up,const __half* normalized){
    int j=blockIdx.x*256+threadIdx.x;
    float a=0;
    for(int i=j;i<streams;i+=width){
        int off=blockIdx.y*streams+i;
        a+=sigmoid(float(up[off]))*float(normalized[off]);
    }
    b[blockIdx.y].x[j]=a*.25f;
}
struct Tensor {
    bool compact=false;
    bool halfAccum=false;
    Arena weights{size_t(10)*2*ffn*width*2},inputs{scratchRows*width*10*2},outputs{scratchRows*width*10*4};
    cublasHandle_t handle{};
    static void ok(cublasStatus_t r){require(r==CUBLAS_STATUS_SUCCESS,"Qwen cuBLAS error "+std::to_string(int(r)));}
    Tensor(){ok(cublasCreate(&handle));}
    ~Tensor(){cublasDestroy(handle);}
    void expand(int type,int size,const Byte* src,Wave jobs={},int groups=1,int parts=1){
        dim3 grid((size+1023)/1024,groups,parts);
        switch(type){
#define EXPAND(Q) case Q:expandHalf<Q><<<grid,128>>>(src,jobs,(__half*)weights.ptr,size,parts==1);break;
            QW_TYPES(EXPAND)
#undef EXPAND
            default:throw std::runtime_error("unsupported tensor type");
        }
    }
    template<class T> void multiply(T* y,int m,int n,int k,int ldc,int groups=1){
        float one=1,zero=0;
        constexpr auto format=sizeof(T)==2?CUDA_R_16F:CUDA_R_32F;
        if(sizeof(T)==2&&compact&&halfAccum){
            __half a=__float2half(1.f),b=__float2half(0.f);
            ok(cublasGemmStridedBatchedEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,m,n,k,&a,
                weights.ptr,CUDA_R_16F,k,m*k,inputs.ptr,CUDA_R_16F,k,k*n,&b,
                y,format,ldc,n*ldc,groups,CUBLAS_COMPUTE_16F,CUBLAS_GEMM_DEFAULT));
            return;
        }
        if(groups==1){
            ok(cublasGemmEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,m,n,k,&one,weights.ptr,CUDA_R_16F,k,
                inputs.ptr,CUDA_R_16F,k,&zero,y,format,ldc,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
            return;
        }
        ok(cublasGemmStridedBatchedEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,m,n,k,&one,
            weights.ptr,CUDA_R_16F,k,m*k,inputs.ptr,CUDA_R_16F,k,k*n,&zero,
            y,format,ldc,n*ldc,groups,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
    }
    void prime(){
        Stream s;
        ok(cublasSetStream(handle,s));
        check(cudaMemsetAsync(weights.ptr,0,2*2560*1280,s));
        check(cudaMemsetAsync(inputs.ptr,0,2*2560*32,s));
        multiply((float*)outputs.ptr,1280,32,2560,1280);
        multiply((float*)outputs.ptr,2560,16,640,2560,2);
        multiply((float*)outputs.ptr,320,8,10240,320);
        check(cudaStreamSynchronize(s));
        ok(cublasSetStream(handle,nullptr));
    }
    void dense(const Weight& w,const float* x,float* y,int n,int sy,bool packed=false){
        require(w.in*w.out<=10*2*ffn*width,"dense scratch too small");
        expand(w.type,w.in*w.out,w.ptr);
        if(!packed)packInput<<<dim3((w.in+255)/256,n),256>>>(x,(__half*)inputs.ptr,w.in);
        // Wide strides force a slower cuBLAS kernel on sm_120.
        // Keep the GEMM contiguous and scatter only its final rows.
        if(compact&&w.out>=640){
            auto out=(__half*)outputs.ptr;
            multiply(out,w.out,n,w.in,w.out);
            storeDense<<<dim3((w.out+255)/256,n),256>>>(y,out,w.out,sy);
            return;
        }
        auto out=(float*)outputs.ptr;
        multiply(out,w.out,n,w.in,w.out);
        storeDense<<<dim3((w.out+255)/256,n),256>>>(y,out,w.out,sy);
    }
    void fastMix(Work* b,const float* scales,const Weight& down,const Weight& up,const Weight& inject,int n){
        auto normalized=(__half*)inputs.ptr,hidden=normalized+n*streams;
        auto out=(float*)outputs.ptr;
        packStreams<<<dim3(4,n),256>>>(b,scales,normalized);
        dense(inject,b->normed,b->inject,n,pitch,true);
        expand(down.type,streams*320,down.ptr);
        multiply(out,320,n,streams,320);
        packHidden<<<n,320>>>(out,hidden);
        expand(up.type,streams*320,up.ptr);
        float one=1,zero=0;
        ok(cublasGemmEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,streams,n,320,&one,weights.ptr,CUDA_R_16F,320,
            hidden,CUDA_R_16F,320,&zero,out,CUDA_R_16F,streams,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
        mixPacked<<<dim3(width/256,n),256>>>(b,(__half*)out,normalized);
    }
    void mixRows(Work* b,const Weight& down,const Weight& up,const Weight& inject,int n){
        auto out=(float*)outputs.ptr;
        dense(inject,b->normed,b->inject,n,pitch);
        expand(down.type,streams*320,down.ptr);
        multiply(out,320,n,streams,320);
        packHidden<<<n,320>>>(out,(__half*)inputs.ptr);
        expand(up.type,streams*320,up.ptr);
        multiply(out,streams,n,320,streams);
        mixDense<<<dim3(width/256,n),256>>>(b,out);
    }
    void index(Work* b,const PackedKV* rows,int blocks,int n){
        auto keys=(__half*)weights.ptr,q=(__half*)inputs.ptr;
        auto out=(float*)outputs.ptr;
        gatherIndex<<<std::max(n,blocks),128>>>(b,rows,keys,q,blocks,n);
        multiply(out,blocks,n*4,128,blocks);
        sumIndex<<<dim3((blocks+255)/256,n),256>>>(b,out,blocks);
    }
    void attention(Work* b,const PackedKV* rows,int pos,int n){
        int len=(pos+n+15)&~15;
        require(len<=8192,"oversize GQA tile");
        auto k=(__half*)weights.ptr,v=k+2*len*256;
        auto q=(__half*)inputs.ptr;
        auto p=q+128*24*256;
        auto y=(float*)outputs.ptr;
        float one=1,zero=0;
        expandKV<<<dim3(len,2),256>>>(rows,k,v,pos+n);
        for(int r=0;r<n;r+=128){
            int nr=std::min(128,n-r),m=nr*12;
            int span=(pos+r+nr+15)&~15;
            dim3 tile(nr,24);
            gatherQ<<<tile,256>>>(b+r,q);
            ok(cublasGemmStridedBatchedEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,span,m,256,&one,
                k,CUDA_R_16F,256,len*256,q,CUDA_R_16F,256,m*256,&zero,
                y,CUDA_R_32F,span,span*m,2,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
            normalizeQK<<<tile,256>>>(b+r,y,p,pos+r,span);
            ok(cublasGemmStridedBatchedEx(handle,CUBLAS_OP_N,CUBLAS_OP_N,256,m,span,&one,
                v,CUDA_R_16F,256,len*256,p,CUDA_R_16F,span,m*span,&zero,
                y,CUDA_R_32F,256,m*256,2,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
            scatterAV<<<tile,256>>>(b+r,y);
        }
    }
    template<class T=float> void experts(Work* b,Wave jobs,int groups,int n,int gateType,int downType){
        if(sizeof(T)==2&&groups*((n+7)&~7)<=10*scratchRows)n=(n+7)&~7;
        require(n*groups<=10*scratchRows,"oversize expert wave");
        auto x=(__half*)inputs.ptr;
        auto y=(T*)outputs.ptr;
        expand(gateType,width*ffn,nullptr,jobs,groups,2);
        gatherWave<false><<<dim3(width/128,n,groups),128>>>(b,jobs,y,x);
        multiply(y,2*ffn,n,width,2*ffn,groups);
        expand(downType,width*ffn,nullptr,jobs,groups);
        gatherWave<true><<<dim3(ffn/128,n,groups),128>>>(b,jobs,y,x);
        multiply(y,width,n,ffn,width,groups);
        scatterWave<<<dim3(width/256,n,groups),256>>>(b,jobs,y);
    }
};
#undef QW_TYPES
}
