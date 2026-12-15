#pragma once
#include <climits>
#include "qalt_math.cuh"
#include "qwen_int8.cuh"

// Standard GQA/SwiGLU and the text backbone of hybrid Qwen3.5.
// All rows are token-major. GGUF matrices have the input dimension contiguous.
namespace generic {
using namespace qalt;
using Config=QaltGenericIndex;
constexpr int Batch=1024;
inline int blocks(int n){return (n+255)/256;}

__global__ void rms(const float* x,float* out,const float* w,int n,float eps,const float* gate=nullptr){
    int off=blockIdx.x*n;
    float sum=0;
    for(int j=threadIdx.x;j<n;j+=blockDim.x)sum+=x[off+j]*x[off+j];
    float scale=rsqrtf(blockSum(sum)/n+eps);
    for(int j=threadIdx.x;j<n;j+=blockDim.x)
        out[off+j]=x[off+j]*scale*w[j]*(gate?silu(gate[off+j]):1.f);
}
__global__ void combine(float* x,const float* y,int count,bool swiglu,float factor=1.f){
    int i=blockIdx.x*256+threadIdx.x;
    if(i<count)x[i]=swiglu?silu(x[i])*y[i]:x[i]+factor*y[i];
}
template<int Q>
__global__ void unpack(const Byte* w,__half* out,int n){
    int i=(blockIdx.x*256+threadIdx.x)*8;
    if(i>=n)return;
    float v[8];
    if constexpr(Q==12){
        auto t=packedTile<12>(w,i);
        #pragma unroll
        for(int j=0;j<8;j++)v[j]=t.bias+t.scale*(((j<4?t.a:t.b)>>(8*(j%4)))&15);
    }else channels<Q>(w,i,v);
    __half2 h[4];
    #pragma unroll
    for(int j=0;j<4;j++)h[j]=__floats2half2_rn(v[2*j],v[2*j+1]);
    *(uint4*)(out+i)=*(uint4*)h;
}
__global__ void halfInput(const float* x,__half* y,int n){
    int i=blockIdx.x*256+threadIdx.x;
    if(i<n)y[i]=__float2half(x[i]);
}
__global__ void readVector(Weight w,float* y,int n){
    int i=blockIdx.x*256+threadIdx.x;
    if(i<n)y[i]=scalar(w.ptr,w.type,i);
}
__global__ void embed(Weight w,const int* ids,float* x){
    int i=blockIdx.x*256+threadIdx.x;
    if(i>=w.in)return;
    auto p=w.ptr+ids[blockIdx.y]*(w.bytes/w.out);
    if(w.type==13){
        float v[8];channels<13>(p,i&~7,v);
        x[blockIdx.y*w.in+i]=v[i%8];
    }else x[blockIdx.y*w.in+i]=scalar(p,w.type,i);
}
__global__ void plainRows(Weight w,const float* x,float* y){
    int r=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;
    if(r>=w.out)return;
    float a=0;
    auto p=w.ptr+r*(w.bytes/w.out);
    for(int j=lane;j<w.in;j+=32)a+=scalar(p,w.type,j)*x[blockIdx.y*w.in+j];
    a=sum32(a);
    if(!lane)y[blockIdx.y*w.out+r]=a;
}

__device__ inline float absMax(float x){
    for(int d=16;d;d/=2)x=fmaxf(x,__shfl_xor_sync(~0u,x,d));
    return x;
}
// Activation sums fold the Q4_K zero point out of the inner dot loop.
template<int K> struct alignas(16) A4 {
    int4 q[K/16];
    float2 scale[K/32];
};
template<int K>
__global__ void packA4(const float* x,A4<K>* dst){
    int i=blockIdx.x*8+threadIdx.x/32,l=threadIdx.x%32;
    float a=x[32*i+l];
    float d=fmaxf(absMax(fabsf(a))/127.f,1.e-30f);
    int v=__float2int_rn(a/d)&255;
    v|=__shfl_down_sync(~0u,v,1)<<8;
    v|=__shfl_down_sync(~0u,v,2)<<16;
    if(!(l%4))((int*)dst->q)[8*i+l/4]=v;
    float total=sum32(float((signed char)v));
    if(!l)dst->scale[i]={d,total*d};
}
template<int K>
__global__ void q4Fast(const Byte* w,const A4<K>* x,float* y){
    int row=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;
    int l=lane%8,pair=l/2;
    auto p=w+size_t(row)*(K/256*144)+(lane/8)*144;
    float sum=0;
    #pragma unroll 4
    for(int i=0;i<K;i+=1024,p+=4*144){
        int j=i/32+(lane/8)*8+2*pair;
        auto packed=((const uint4*)(p+16))[l];
        unsigned u[]={packed.x,packed.y,packed.z,packed.w};
        int scales=u16(p+4+2*(pair%2)),mins=u16(p+8+2*(pair%2));
        if(pair>=2){
            unsigned z=u16(p+12+2*(pair%2));
            scales=((scales>>2)&0x3030)|(z&0x0f0f);
            mins=((mins>>2)&0x3030)|((z>>4)&0x0f0f);
        }
        float d=f16(u16(p)),m=f16(u16(p+2))*.5f;
        #pragma unroll
        for(int h=0;h<2;h++){
            auto a=x->q[(j+h)*2+l%2];
            int v[]={a.x,a.y,a.z,a.w};
            int dot=0;
            #pragma unroll
            for(int t=0;t<4;t++)dot=__dp4a(int((u[t]>>(4*h))&0x0f0f0f0f),v[t],dot);
            auto scale=x->scale[j+h];
            sum+=scale.x*d*(dot*((scales>>(8*h))&63))-scale.y*m*((mins>>(8*h))&63);
        }
    }
    sum=sum32(sum);
    if(!lane)y[row]=sum;
}

template<int K>
inline void packed(Weight w,const float* x,float* y,Byte* scratch,cudaStream_t s,bool reuse){
    auto a=(A4<K>*)scratch;
    if(!reuse)packA4<K><<<K/256,256,0,s>>>(x,a);
    q4Fast<K><<<w.out/4,128,0,s>>>(w.ptr,a,y);
}

__device__ inline void storeHead(Byte* dst,const float* x,int d,int bytes){
    int i=threadIdx.x;
    if(bytes==1){
        float scale=fmaxf(absMax(i<d?fabsf(x[i]):0.f)/127.f,1.e-30f);
        if(!(i%32))((float*)(dst+((d+3)&~3)))[i/32]=scale;
        if(i<d)((signed char*)dst)[i]=__float2int_rn(x[i]/scale);
    }else if(i<d){
        if(bytes==2)((__half*)dst)[i]=__float2half(x[i]);
        else ((float*)dst)[i]=x[i];
    }
}
__device__ inline float loadKV(const Byte* p,int i,int d,int bytes){
    if(bytes==1)return ((const signed char*)p)[i]*((const float*)(p+((d+3)&~3)))[i/32];
    if(bytes==2)return __half2float(((const __half*)p)[i]);
    return ((const float*)p)[i];
}
struct Attention {
    int heads,kv,d,rot,gated,bytes,stride,adjacent;
    float theta,eps;
};
__global__ void prepare(Attention a,float* q,float* k,float* v,const float* qn,const float* kn,
                        const float* qb,const float* kb,const float* vb,Byte* cache,const int* start){
    int r=blockIdx.y,h=blockIdx.x,i=threadIdx.x,d=a.d;
    bool key=h>=a.heads;
    int pos=*start+r;
    if(key)h-=a.heads;
    int id=key?r*a.kv+h:(r*a.heads+h)*(1+a.gated);
    auto x=(key?k:q)+id*d;
    auto w=key?kn:qn,b=key?kb:qb;
    __shared__ float tmp[256];
    float val=i<d?x[i]+(b?b[h*d+i]:0.f):0.f;
    if(w){
        float scale=rsqrtf(blockSum(val*val)/d+a.eps);
        if(i<d)val*=scale*w[i];
    }
    tmp[i]=val;
    __syncthreads();
    if(i<a.rot/2){
        int j=a.adjacent?2*i:i,l=a.adjacent?j+1:i+a.rot/2;
        float s,c;
        sincosf(pos*powf(a.theta,-2.f*i/a.rot),&s,&c);
        float u=tmp[j],z=tmp[l];
        tmp[j]=u*c-z*s;tmp[l]=u*s+z*c;
    }
    __syncthreads();
    if(!key){if(i<d)x[i]=tmp[i];return;}
    auto p=cache+size_t(pos*a.kv+h)*2*a.stride;
    storeHead(p,tmp,d,a.bytes);
    __syncthreads();
    if(i<d)tmp[i]=v[id*d+i]+(vb?vb[h*d+i]:0.f);
    __syncthreads();
    storeHead(p+a.stride,tmp,d,a.bytes);
}
// Online softmax. Decode partitions the history across warps. Prefill
// assigns neighboring query positions to the same CTA for KV locality.
template<int N>
__global__ void flash(Attention a,const float* q,const Byte* cache,const int* start,
                      float* y,float* parts,int n,int splits){
    int h=blockIdx.y,z=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;
    int r=z/splits,part=z%splits,d=a.d;
    if(r>=n)return;
    int row=r*a.heads+h;
    q+=row*d*(1+a.gated);
    float u[N],sum[N]={},peak=-CUDART_INF_F,mass=0;
    #pragma unroll
    for(int j=0;j<N;j++)u[j]=lane+32*j<d?q[lane+32*j]*rsqrtf(float(d)):0;
    for(int t=part;t<=*start+r;t+=splits){
        auto p=cache+size_t(t*a.kv+h/(a.heads/a.kv))*2*a.stride;
        float dot=0;
        #pragma unroll
        for(int j=0;j<N;j++)if(lane+32*j<d)dot+=u[j]*loadKV(p,lane+32*j,d,a.bytes);
        dot=__shfl_sync(~0u,sum32(dot),0);
        float hi=fmaxf(peak,dot),fade=__expf(peak-hi),prob=__expf(dot-hi);
        peak=hi;mass=mass*fade+prob;
        #pragma unroll
        for(int j=0;j<N;j++)if(lane+32*j<d)
            sum[j]=sum[j]*fade+prob*loadKV(p+a.stride,lane+32*j,d,a.bytes);
    }
    if(splits>1){
        parts+=(row*splits+part)*(d+2);
        if(!lane){parts[d]=peak;parts[d+1]=mass;}
    }
    #pragma unroll
    for(int j=0;j<N;j++){
        int i=lane+j*32;
        if(i<d){
            if(splits>1)parts[i]=sum[j];
            else y[row*d+i]=sum[j]/mass*(a.gated?sigmoid(q[d+i]):1.f);
        }
    }
}
__global__ void merge(Attention a,const float* q,const float* parts,float* y,int splits){
    int row=blockIdx.x,d=a.d,i=threadIdx.x;
    if(i>=d)return;
    parts+=row*splits*(d+2);
    float sum=0,mass=0,peak=-CUDART_INF_F;
    for(int j=0;j<splits;j++,parts+=d+2){
        if(!parts[d+1])continue;
        float hi=fmaxf(peak,parts[d]),fade=__expf(peak-hi),prob=__expf(parts[d]-hi);
        peak=hi;mass=mass*fade+prob*parts[d+1];sum=sum*fade+prob*parts[i];
    }
    y[row*d+i]=sum/mass*(a.gated?sigmoid(q[(2*row+1)*d+i]):1.f);
}

// Large prompts reuse the projection scratch between GQA projections.
// Unpack each KV row once, then use strided GEMMs across KV heads.
__global__ void unpackKV(Attention a,const Byte* cache,__half* k,__half* v,int size){
    int i=blockIdx.x*256+threadIdx.x;
    if(i>=size)return;
    auto src=cache+size_t(i/a.d)*2*a.stride;
    k[i]=__float2half(loadKV(src,i%a.d,a.d,a.bytes));
    v[i]=__float2half(loadKV(src+a.stride,i%a.d,a.d,a.bytes));
}
__global__ void queries(Attention a,const float* q,__half* x,int size){
    int i=blockIdx.x*256+threadIdx.x;
    if(i<size)x[i]=__float2half(q[i+(a.gated?i/a.d*a.d:0)]);
}
__global__ void gateHeads(const float* q,float* y,int size,int d){
    int i=blockIdx.x*256+threadIdx.x;
    if(i<size)y[i]*=sigmoid(q[i+(i/d+1)*d]);
}
__global__ void causal(__half* scores,int length,int n){
    int r=blockIdx.x%n,i=threadIdx.x,valid=length-n+r+1;
    auto p=scores+size_t(blockIdx.x)*length;
    float peak=-CUDART_INF_F;
    for(int j=i;j<valid;j+=256)peak=fmaxf(peak,float(p[j]));
    __shared__ float buf[8];
    for(int j=16;j;j/=2)peak=fmaxf(peak,__shfl_xor_sync(~0u,peak,j));
    if(!(i%32))buf[i/32]=peak;
    __syncthreads();
    peak=buf[i%8];
    for(int j=4;j;j/=2)peak=fmaxf(peak,__shfl_xor_sync(~0u,peak,j));
    float mass=0;
    for(int j=i;j<valid;j+=256)mass+=__expf(float(p[j])-peak);
    float inv=1.f/blockSum(mass);
    for(int j=i;j<length;j+=256)p[j]=__float2half(j<valid?__expf(float(p[j])-peak)*inv:0.f);
}

// Qwen35: 16 Q/K groups, 32 value heads, three raw causal taps.
// State is [value head, value channel, key channel].
constexpr int History=3*8192, State=History+32*128*128;
__global__ void convolve(const float* raw,const float* taps,float* mem,int n,float* out){
    int i=blockIdx.x*256+threadIdx.x;
    auto p=taps+4*i;
    float a=mem[i],b=mem[i+8192],c=mem[i+16384];
    for(int t=0;t<n;t++){
        float x=raw[t*8192+i];
        out[t*8192+i]=silu(a*p[0]+b*p[1]+c*p[2]+x*p[3]);
        a=b;b=c;c=x;
    }
    mem[i]=a;mem[i+8192]=b;mem[i+16384]=c;
}
__global__ void l2(float* q){
    int i=threadIdx.x;
    q+=blockIdx.y*8192+blockIdx.x*128;
    float x=q[i];
    q[i]=x*rsqrtf(blockSum(x*x)+1.e-6f);
}
__global__ void recurrence(const float* qkv,const float* alpha,const float* beta,
                           const float* coef,const float* bias,float* mem,int n,float* out){
    int h=blockIdx.y,j=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;
    mem+=(h*128+j)*128;
    float state[4];
    #pragma unroll
    for(int u=0;u<4;u++)state[u]=mem[lane+32*u];
    for(int t=0;t<n;t++,qkv+=8192){
        auto q=qkv+(h%16)*128;
        float a=alpha[t*32+h]+bias[h];
        float fade=expf(coef[h]*(fmaxf(a,0.f)+log1pf(expf(-fabsf(a)))));
        float dot=0,k[4];
        #pragma unroll
        for(int u=0;u<4;u++){
            k[u]=q[2048+lane+32*u];
            state[u]*=fade;dot+=state[u]*k[u];
        }
        dot=__shfl_sync(~0u,sum32(dot),0);
        float err=sigmoid(beta[t*32+h])*(qkv[4096+h*128+j]-dot),y=0;
        #pragma unroll
        for(int u=0;u<4;u++){
            state[u]+=k[u]*err;
            y+=q[lane+32*u]*state[u];
        }
        y=sum32(y);
        if(!lane)out[t*4096+h*128+j]=y*rsqrtf(128.f);
    }
    #pragma unroll
    for(int u=0;u<4;u++)mem[lane+32*u]=state[u];
}

struct Directory {
    std::unordered_map<std::string,Weight> map;
    std::vector<std::ifstream> files;
    std::unique_ptr<Arena> pool;
    std::vector<std::unique_ptr<Arena>> vectors;
    void read(Weight w,Byte* dest,size_t bytes,size_t offset=0){
        auto& file=files[w.file];
        require(offset<=w.bytes&&bytes<=w.bytes-offset,"invalid GGUF read");
        file.seekg(w.offset+offset);
        file.read((char*)dest,bytes);
        require(bool(file),"short GGUF read");
    }
    size_t init(const Config& c,size_t budget){
        require(c.files>0&&c.files<=256&&c.paths&&c.sizes&&c.base.tensors&&c.base.count>0,"invalid GGUF index");
        for(int i=0;i<c.files;i++){
            auto path=std::filesystem::u8path(qalt_os::wstr_to_utf8(c.paths[i]));
            files.emplace_back(path,std::ios::binary|std::ios::ate);
            require(files.back()&&uint64_t(files.back().tellg())==c.sizes[i],"GGUF missing or changed");
        }
        size_t total=0;
        std::vector<std::string> order;
        for(int i=0;i<c.base.count;i++){
            auto& t=c.base.tensors[i];
            Weight w{t.offset,t.size,t.file,t.kind,t.dims[0],std::max(1,t.dims[1]),std::max(1,t.dims[2])};
            require(t.name&&w.file>=0&&w.file<c.files&&w.offset<=c.sizes[w.file]&&
                    w.bytes<=c.sizes[w.file]-w.offset&&w.in>0&&w.in<=131072&&w.out<=1048576&&w.count<=1024&&
                    (w.type==0||w.type==1||w.type==30||(w.type==8&&w.in%32==0)||
                     (w.type>=12&&w.type<=14&&w.in%256==0))&&
                    uint64_t(rowBytes(w.type,w.in))*w.out*w.count==w.bytes,"invalid GGUF tensor");
            require(map.emplace(t.name,w).second,"duplicate GGUF tensor");
            if(!t.dims[2]){
                total+=(w.bytes+255)&~size_t(255);
                require(total<=budget,"dense tensors exceed GPU budget");
                order.emplace_back(t.name);
            }
        }
        pool.reset(new Arena(total));
        auto dst=pool->ptr;
        RamSlab staging(16*MiB,true);
        for(auto& name:order){
            auto& w=map.at(name);
            w.ptr=dst;
            for(size_t i=0;i<w.bytes;i+=16*MiB){
                auto bytes=std::min<size_t>(w.bytes-i,16*MiB);
                read(w,staging.ptr,bytes,i);
                check(cudaMemcpy(dst+i,staging.ptr,bytes,cudaMemcpyHostToDevice));
            }
            dst+=(w.bytes+255)&~size_t(255);
        }
        return total;
    }
    Weight get(const std::string& name,int in,int out=1,int count=1,bool stacked=false){
        auto it=map.find(name);
        require(it!=map.end(),"missing "+name);
        auto w=it->second;
        require(w.in==in&&w.out==out&&w.count==count&&bool(w.ptr)!=stacked,"invalid shape "+name);
        return w;
    }
    const float* vec(const std::string& name,int n,bool optional=false,int rows=1){
        if(optional&&!map.count(name))return nullptr;
        auto w=get(name,n,rows);
        if(w.type==0)return w.fp();
        require(w.type==1||w.type==30,"expected floating point "+name);
        vectors.emplace_back(new Arena(4*n*rows));
        auto ptr=(float*)vectors.back()->ptr;
        readVector<<<blocks(n*rows),256>>>(w,ptr,n*rows);
        return ptr;
    }
};

// Runtime-shaped counterpart of ExpertCache<Experts,Top>. Reuse QALT's
// epoch-protected ExpertTier and RamSlab without a 2 MiB matrix limit.
struct ExpertCache {
    ExpertTier<1024> gpu,host;
    std::unique_ptr<Arena> dev;
    std::unique_ptr<RamSlab> ram;
    Weight matrix[3];
    size_t part[3],bytes=0;
    uint64_t epoch=0;
    void init(Directory& dir,const std::string& p,const Config& c,size_t g,size_t h,QaltStats& stats){
        matrix[0]=dir.get(p+"ffn_gate_exps.weight",c.width,c.ffn,c.experts,true);
        matrix[1]=dir.get(p+"ffn_up_exps.weight",c.width,c.ffn,c.experts,true);
        matrix[2]=dir.get(p+"ffn_down_exps.weight",c.ffn,c.width,c.experts,true);
        for(int i=0;i<3;i++)bytes+=(part[i]=matrix[i].bytes/c.experts);
        auto cap=std::min<size_t>(c.experts,g/bytes);
        require(cap>=size_t(c.top),"GPU budget must fit one top-k window per layer");
        gpu.slots.resize(cap);
        dev.reset(new Arena(cap*bytes));
        stats.gpu_bytes+=cap*bytes;
        if(cap<size_t(c.experts)&&h){
            host.slots.resize(std::min<size_t>(c.experts,h/bytes));
            require(!host.empty(),"RAM budget must fit one expert per offloaded layer");
            ram.reset(new RamSlab(host.size()*bytes,false));
            host.aging=true;
            stats.host_bytes+=host.size()*bytes;
        }
    }
    void fetch(Directory& dir,const int* ids,int n,Weight* result,QaltStats& stats,cudaStream_t stream){
        ++epoch;host.begin();
        for(int i=0;i<n;i++)gpu.touch(ids[i],epoch);
        for(int i=0;i<n;i++){
            int id=ids[i],slot=gpu.loc[id];
            if(slot<0){
                // Cache replacement cannot race previously submitted kernels.
                check(cudaStreamSynchronize(stream));
                TwinResult change{};
                slot=gpu.put(id,epoch,&change);
                if(!change.evictions)stats.gpu_experts++;
                int h=host.touch(id,epoch*1024+i);
                bool miss=h<0;
                if(miss&&!host.empty()){
                    TwinResult ev{};
                    h=host.put(id,epoch*1024+i,&ev);
                    if(!ev.evictions)stats.host_experts++;
                }
                std::vector<Byte> tmp;
                if(h<0)tmp.resize(bytes);
                Byte* src=h<0?tmp.data():ram->ptr+h*bytes;
                if(miss){
                    for(int j=0;j<3;j++){
                        dir.read(matrix[j],src,part[j],id*part[j]);
                        src+=part[j];
                    }
                    src-=bytes;stats.disk_bytes+=bytes;
                }
                check(cudaMemcpyAsync(dev->ptr+slot*bytes,src,bytes,cudaMemcpyHostToDevice,stream));
                check(cudaStreamSynchronize(stream));
            }
            auto ptr=dev->ptr+slot*bytes;
            for(int j=0;j<3;j++){
                auto& w=result[i*3+j];
                w=matrix[j];w.bytes=part[j];w.count=1;w.ptr=ptr;
                ptr+=part[j];
            }
        }
    }
};

struct Layer {
    Weight q{},k{},v{},o{},alpha{},beta{},gate{},up{},down{},router{},sharedGate{};
    const float *pre,*post,*qn=nullptr,*kn=nullptr,*qb=nullptr,*kb=nullptr,*vb=nullptr;
    const float *conv=nullptr,*coef=nullptr,*dt=nullptr,*scale=nullptr;
    std::unique_ptr<ExpertCache> cache;
};
struct BlasHandle {
    cublasHandle_t h=nullptr;
    ~BlasHandle(){if(h)cublasDestroy(h);}
};
struct arch_generic_gguf final:ArchRunner {
    Config c;
    Attention att;
    Directory dir;
    Weight embedding,output;
    const float* finalNorm;
    std::vector<Layer> layers;
    std::vector<std::unique_ptr<Arena>> arenas;
    Stream stream;
    BlasHandle blas;
    cudaGraphExec_t graph=nullptr;
    qw::Winner* best;
    float *x,*z,*q,*k,*v,*ctx,*proj,*gate,*up,*scores,*logits,*parts,*memory=nullptr,*backup=nullptr;
    __half *matrix,*inputs;
    Byte* timeline;
    int *ids,*position,saved=0;
    int policy=0;
    bool tensor=false;
    size_t matrixElements=0,stateBytes=0,rowBytesKV=0;
    std::vector<int> tokens;
    std::string archName;
    void* alloc(size_t size){
        arenas.emplace_back(new Arena(size));stats.gpu_bytes+=size;
        return arenas.back()->ptr;
    }
    float* floats(size_t n){return (float*)alloc(n*4);}
    arch_generic_gguf(const char* arch,const char* model,const char* quant,const Config& cfg,int limit,int gpu,int ram)
        :ArchRunner(model,quant,{arch,model,quant,cfg.layers,cfg.width,cfg.experts,cfg.top,cfg.ffn,cfg.shared,cfg.vocab,limit}),
         c(cfg),archName(arch){
        spec.arch_name=archName.c_str();
        // Descriptors and path strings are borrowed only while opening.
        c.base={};c.paths=nullptr;c.sizes=nullptr;
        int d=c.dim,w=c.width,f=c.ffn;
        require(c.layers>0&&c.layers<=256&&w>0&&w<=32768&&c.heads>0&&c.heads<=256&&c.kv>0&&
            c.heads%c.kv==0&&d>0&&d<=256&&c.rot>0&&c.rot<=d&&c.rot%2==0&&f>0&&f<=131072&&
            c.vocab>0&&c.vocab<=1048576&&c.experts>=0&&c.experts<=1024&&c.top>=0&&c.top<=c.experts&&
            bool(c.top)==bool(c.experts)&&c.shared>=0&&c.shared<=131072&&
            (c.cache==1||c.cache==2||c.cache==4)&&c.eps>0&&std::isfinite(c.eps)&&
            c.theta>0&&std::isfinite(c.theta)&&(!c.hybrid||(c.hybrid==1&&c.layers%4==0&&!c.experts)),
            "unsupported Transformer geometry");
        int hd=c.heads*d,kd=c.kv*d,ff=std::max(f,c.shared);
        int stride=c.cache==1?((d+3)&~3)+4*((d+31)/32):d*c.cache;
        att={c.heads,c.kv,d,c.rot,c.hybrid,c.cache,stride,c.adjacent,c.theta,c.eps};
        size_t total;
        size_t budget=std::min(gpu*MiB,availableDeviceBytes(total));
        stats.gpu_bytes=dir.init(cfg,budget);
        embedding=dir.get("token_embd.weight",w,c.vocab);
        output=dir.map.count("output.weight")?dir.get("output.weight",w,c.vocab):embedding;
        finalNorm=dir.vec("output_norm.weight",w);
        int full=c.hybrid?c.layers/4:c.layers;
        stateBytes=size_t(c.layers-full)*State*4;
        rowBytesKV=size_t(kd/d)*stride*2*full;
        stats.kv_bytes=rowBytesKV*limit+2*stateBytes;
        require(stats.kv_bytes<=budget-stats.gpu_bytes,"KV exceeds budget, reduce ctx");
        timeline=(Byte*)alloc(rowBytesKV*limit);
        if(stateBytes){
            memory=(float*)alloc(stateBytes);
            backup=(float*)alloc(stateBytes);
        }
        int qmax=std::max(hd*(1+c.hybrid),c.hybrid?8192:0),kvmax=std::max(kd,c.hybrid?4096:0);
        int scratch=std::max({w,qmax,kvmax,ff,c.experts});
        size_t elements=size_t(scratch)*w;
        require(elements<=INT_MAX&&2*elements<=budget-stats.gpu_bytes,"GEMM scratch exceeds budget");
        matrixElements=elements;
        matrix=(__half*)alloc(elements*2);
        inputs=(__half*)alloc(size_t(Batch)*scratch*2);
        x=floats(Batch*w);z=floats(Batch*w);proj=floats(Batch*w);
        q=floats(Batch*qmax);k=floats(Batch*kvmax);v=floats(Batch*kvmax);
        ctx=floats(Batch*std::max(hd,c.hybrid?8192:0));
        gate=floats(Batch*std::max(ff,32));up=floats(Batch*std::max(ff,32));
        parts=floats(c.heads*64*(d+2));
        scores=floats(Batch*(c.experts+1));
        logits=floats(c.vocab);
        best=(qw::Winner*)alloc(sizeof(qw::Winner)*(blocks(c.vocab)+1));
        ids=(int*)alloc((Batch+1)*4);position=ids+Batch;
        require(stats.gpu_bytes<=budget,"workspace exceeds GPU budget");
        size_t per=(budget-stats.gpu_bytes)/c.layers;
        for(int l=0;l<c.layers;l++){
            layers.emplace_back();
            auto& b=layers.back();
            auto p="blk."+std::to_string(l)+".";
            b.pre=dir.vec(p+"attn_norm.weight",w);
            b.post=dir.vec(p+(dir.map.count(p+"ffn_norm.weight")?"ffn_norm.weight":"post_attention_norm.weight"),w);
            if(c.hybrid&&l%4!=3){
                b.q=dir.get(p+"attn_qkv.weight",w,8192);
                b.k=dir.get(p+"attn_gate.weight",w,4096);
                b.alpha=dir.get(p+"ssm_alpha.weight",w,32);
                b.beta=dir.get(p+"ssm_beta.weight",w,32);
                b.conv=dir.vec(p+"ssm_conv1d.weight",4,false,8192);
                b.coef=dir.vec(p+"ssm_a",32);
                b.dt=dir.vec(p+"ssm_dt.bias",32);
                b.scale=dir.vec(p+"ssm_norm.weight",128);
                b.o=dir.get(p+"ssm_out.weight",4096,w);
            }else{
                b.q=dir.get(p+"attn_q.weight",w,hd*(1+c.hybrid));
                b.k=dir.get(p+"attn_k.weight",w,kd);
                b.v=dir.get(p+"attn_v.weight",w,kd);
                b.qn=dir.vec(p+"attn_q_norm.weight",d,true);
                b.kn=dir.vec(p+"attn_k_norm.weight",d,true);
                b.qb=dir.vec(p+"attn_q.bias",hd,true);
                b.kb=dir.vec(p+"attn_k.bias",kd,true);
                b.vb=dir.vec(p+"attn_v.bias",kd,true);
                b.o=dir.get(p+"attn_output.weight",hd,w);
            }
            if(c.experts){
                b.router=dir.get(p+"ffn_gate_inp.weight",w,c.experts);
                b.cache.reset(new ExpertCache);
                b.cache->init(dir,p,c,per,ram*MiB/c.layers,stats);
                if(c.shared&&dir.map.count(p+"ffn_gate_inp_shexp.weight"))
                    b.sharedGate=dir.get(p+"ffn_gate_inp_shexp.weight",w);
            }
            if(!c.experts||c.shared){
                auto suffix=c.experts?"_shexp.weight":".weight";
                int mid=c.experts?c.shared:f;
                b.gate=dir.get(p+"ffn_gate"+suffix,w,mid);
                b.up=dir.get(p+"ffn_up"+suffix,w,mid);
                b.down=dir.get(p+"ffn_down"+suffix,mid,w);
            }
        }
        check(cudaDeviceSynchronize());
        reset();
        std::fprintf(stderr,"generic_gguf gpu_cache_mib=%zu ram_actual_mib=%zu gpu_experts=0 host_experts=0 timeline_bytes=%zu\n",
            size_t(stats.gpu_bytes/MiB),size_t(stats.host_bytes/MiB),size_t(stats.kv_bytes));
    }
    ~arch_generic_gguf(){if(graph)cudaGraphExecDestroy(graph);}
    bool packedInput(Weight w,int n)const{
        return n==1&&policy==2&&w.out%4==0&&(w.in==4096||w.in==12288)&&w.type==12;
    }
    void mul(Weight w,const float* in,float* out,int n,bool head=false,bool reuse=false){
        int m=w.out,k=w.in;
        auto s=stream.s;
        if(n>=16&&tensor&&!head&&k%8==0&&m%8==0){
            switch(w.type){
#define EXPAND(Q) case Q: unpack<Q><<<blocks(m*k/8),256,0,s>>>(w.ptr,matrix,m*k);break;
                EXPAND(0) EXPAND(1) EXPAND(8) EXPAND(12) EXPAND(13) EXPAND(14) EXPAND(30)
#undef EXPAND
            }
            halfInput<<<blocks(n*k),256,0,s>>>(in,inputs,n*k);
            float one=1,zero=0;
            Blas::ok(cublasGemmEx(blas.h,CUBLAS_OP_T,CUBLAS_OP_N,m,n,k,&one,
                     matrix,CUDA_R_16F,k,inputs,CUDA_R_16F,k,&zero,out,CUDA_R_32F,m,
                     CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
        }else if(packedInput(w,n)){
            auto a=(Byte*)inputs;
            if(k==4096)packed<4096>(w,in,out,a,s,reuse);
            else packed<12288>(w,in,out,a,s,reuse);
        }else if(w.type<=1||k%8!=0||(w.type==30&&n>8))plainRows<<<dim3((m+3)/4,n),128,0,s>>>(w,in,out);
        else projectRows(w,in,out,n,k,m,s);
    }
    void linear(Layer& b,int n,float* mem){
        auto s=stream.s;
        mul(b.q,z,q,n);
        bool reuse=packedInput(b.q,n);
        mul(b.k,z,k,n,false,reuse);
        reuse|=packedInput(b.k,n);
        mul(b.alpha,z,gate,n,false,reuse);
        mul(b.beta,z,up,n,false,reuse||packedInput(b.alpha,n));
        convolve<<<32,256,0,s>>>(q,b.conv,mem,n,ctx);
        l2<<<dim3(32,n),128,0,s>>>(ctx);
        recurrence<<<dim3(32,32),128,0,s>>>(ctx,gate,up,b.coef,b.dt,mem+History,n,q);
        rms<<<32*n,128,0,s>>>(q,ctx,b.scale,128,c.eps,k);
    }
    bool batchAttention(int n,Byte* cache){
        if(!tensor||n<128||c.dim%8)return false;
        int length=int(tokens.size())+n;
        int d=c.dim,hd=c.heads*d,kd=c.kv*d,groups=c.heads/c.kv;
        size_t total=size_t(n)*hd+size_t(length)*(2*kd+n*c.kv);
        if(total>matrixElements)return false;
        auto qh=matrix,kh=qh+n*hd,vh=kh+length*kd,p=vh+length*kd;
        unpackKV<<<blocks(length*kd),256,0,stream>>>(att,cache,kh,vh,length*kd);
        queries<<<blocks(n*hd),256,0,stream>>>(att,q,qh,n*hd);
        float scale=1.f/std::sqrt(float(d)),one=1,zero=0;
        for(int i=0;i<groups;i++){
            Blas::ok(cublasGemmStridedBatchedEx(blas.h,CUBLAS_OP_T,CUBLAS_OP_N,length,n,d,&scale,
                kh,CUDA_R_16F,kd,d,qh+i*d,CUDA_R_16F,hd,d*groups,&zero,
                p,CUDA_R_16F,length,length*n,c.kv,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
            causal<<<n*c.kv,256,0,stream>>>(p,length,n);
            Blas::ok(cublasGemmStridedBatchedEx(blas.h,CUBLAS_OP_N,CUBLAS_OP_N,d,n,length,&one,
                vh,CUDA_R_16F,kd,d,p,CUDA_R_16F,length,length*n,&zero,
                ctx+i*d,CUDA_R_32F,hd,d*groups,c.kv,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
        }
        if(c.hybrid)gateHeads<<<blocks(n*hd),256,0,stream>>>(q,ctx,n*hd,d);
        return true;
    }
    void attention(Layer& b,int n,Byte* cache){
        auto s=stream.s;
        mul(b.q,z,q,n);
        mul(b.k,z,k,n,false,packedInput(b.q,n));
        mul(b.v,z,v,n,false,packedInput(b.q,n)||packedInput(b.k,n));
        int threads=(c.dim+31)&~31;
        prepare<<<dim3(c.heads+c.kv,n),threads,0,s>>>(att,q,k,v,b.qn,b.kn,b.qb,b.kb,b.vb,cache,position);
        if(batchAttention(n,cache))return;
        int splits=n==1?64:1;
        dim3 grid((n*splits+3)/4,c.heads);
        if(c.dim<=128)flash<4><<<grid,128,0,s>>>(att,q,cache,position,ctx,parts,n,splits);
        else flash<8><<<grid,128,0,s>>>(att,q,cache,position,ctx,parts,n,splits);
        if(splits>1)merge<<<c.heads,threads,0,s>>>(att,q,parts,ctx,splits);
    }
    void swiglu(Weight g,Weight u,Weight down,int n,float* src,float* dest,float factor=1.f){
        mul(g,src,gate,n);mul(u,src,up,n,false,packedInput(g,n));
        combine<<<blocks(n*g.out),256,0,stream>>>(gate,up,n*g.out,true);
        mul(down,gate,proj,n);
        combine<<<blocks(n*c.width),256,0,stream>>>(dest,proj,n*c.width,false,factor);
    }

    void moe(Layer& b,int n){
        int e=c.experts;
        mul(b.router,z,scores,n);
        if(b.sharedGate.ptr)mul(b.sharedGate,z,scores+n*e,n);
        std::vector<float> host(n*(e+1));
        check(cudaMemcpyAsync(host.data(),scores,n*(e+int(bool(b.sharedGate.ptr)))*4,cudaMemcpyDeviceToHost,stream));
        check(cudaStreamSynchronize(stream));
        std::vector<int> order(e);
        std::vector<Weight> weights(3*c.top);
        for(int r=0;r<n;r++){
            auto a=host.data()+r*e;
            std::iota(order.begin(),order.end(),0);
            for(int j=0;j<e;j++)require(std::isfinite(a[j]),"nonfinite router score");
            std::partial_sort(order.begin(),order.begin()+c.top,order.end(),
                [&](int i,int j){return a[i]==a[j]?i<j:a[i]>a[j];});
            float peak=a[order[0]],mass=0;
            for(int i=0;i<(c.renorm?c.top:e);i++)mass+=std::exp(a[order[i]]-peak);
            b.cache->fetch(dir,order.data(),c.top,weights.data(),stats,stream);
            auto src=z+r*c.width,dst=x+r*c.width;
            for(int i=0;i<c.top;i++){
                auto w=weights.data()+3*i;
                swiglu(w[0],w[1],w[2],1,src,dst,std::exp(a[order[i]]-peak)/mass);
            }
            if(c.shared)swiglu(b.gate,b.up,b.down,1,src,dst,
                b.sharedGate.ptr?1.f/(1.f+std::exp(-host[n*e+r])):1.f);
        }
    }
    void forward(int n){
        auto s=stream.s;
        int w=c.width,full=0,recurrent=0;
        embed<<<dim3(blocks(w),n),256,0,s>>>(embedding,ids,x);
        for(auto& b:layers){
            rms<<<n,256,0,s>>>(x,z,b.pre,w,c.eps);
            if(b.conv)linear(b,n,memory+recurrent++*State);
            else attention(b,n,timeline+size_t(full++)*spec.max_ctx*c.kv*2*att.stride);
            mul(b.o,ctx,proj,n);
            combine<<<blocks(n*w),256,0,s>>>(x,proj,n*w,false);
            rms<<<n,256,0,s>>>(x,z,b.post,w,c.eps);
            if(b.cache)moe(b,n);
            else swiglu(b.gate,b.up,b.down,n,z,x);
        }
    }
    void head(int row){
        rms<<<1,256,0,stream>>>(x+row*c.width,z,finalNorm,c.width,c.eps);
        mul(output,z,logits,1,true);
    }
    void run(const int* input,int n,float* out,bool all=false,int* choice=nullptr){
        require(n>0&&n<=Batch&&tokens.size()+n<=spec.max_ctx,"invalid GGUF token window");
        int pos=int(tokens.size());
        for(int i=0;i<n;i++)require(unsigned(input[i])<unsigned(c.vocab),"invalid token id");
        auto s=stream.s;
        check(cudaMemcpyAsync(ids,input,n*4,cudaMemcpyHostToDevice,s));
        check(cudaMemcpyAsync(position,&pos,4,cudaMemcpyHostToDevice,s));
        if(n==1&&!c.experts&&(out||choice)){
            if(!graph){
                check(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
                forward(1);head(0);
                cudaGraph_t captured=nullptr;
                check(cudaStreamEndCapture(s,&captured));
                auto status=cudaGraphInstantiate(&graph,captured,0);
                cudaGraphDestroy(captured);
                check(status);
            }
            check(cudaGraphLaunch(graph,s));
        }else{
            forward(n);
            if(out||choice)for(int i=all?0:n-1;i<n;i++){
                head(i);
                if(i+1<n)check(cudaMemcpyAsync(out+size_t(i)*c.vocab,logits,4*c.vocab,cudaMemcpyDeviceToHost,s));
            }
        }
        qw::Winner winner{};
        if(choice){
            auto result=best+blocks(c.vocab);
            qw::winners(logits,c.vocab,1,best,result,s);
            check(cudaMemcpyAsync(&winner,result,sizeof(winner),cudaMemcpyDeviceToHost,s));
        }
        if(out)check(cudaMemcpyAsync(out+(all?size_t(n-1)*c.vocab:0),logits,c.vocab*4,cudaMemcpyDeviceToHost,s));
        check(cudaGetLastError());
        check(cudaStreamSynchronize(s));
        if(choice){
            require(winner.id>=0&&std::isfinite(winner.peak)&&std::isfinite(winner.sum),"invalid GGUF logits");
            *choice=winner.id;
        }
        tokens.insert(tokens.end(),input,input+n);
        stats.tokens+=n;
    }
    void save(){
        if(stateBytes){
            check(cudaMemcpyAsync(backup,memory,stateBytes,cudaMemcpyDeviceToDevice,stream));
            saved=int(tokens.size());
        }
    }
    int prepare_prefix(const int* seq,int n) override{
        int common=0;
        while(common<n-1&&common<int(tokens.size())&&seq[common]==tokens[common])common++;
        if(stateBytes&&common<int(tokens.size())){
            if(!saved||saved>common)return reset();
            common=saved;
            check(cudaMemcpyAsync(memory,backup,stateBytes,cudaMemcpyDeviceToDevice,stream));
        }
        tokens.resize(common);
        return common;
    }
    int prefill(const int* seq,int n,float* out,TwinResult*,uint64_t*) override{
        require(tokens.size()+n<=spec.max_ctx,"invalid GGUF suffix");
        while(n>Batch){run(seq,Batch,nullptr);seq+=Batch;n-=Batch;}
        run(seq,n,out);
        save();
        return int(std::max_element(out,out+c.vocab)-out);
    }
    int eval(const int* seq,int n,float* out) override{run(seq,n,out,true);return 0;}
    int greedy(int token){
        int choice;
        run(&token,1,nullptr,false,&choice);
        return choice;
    }
    int step(int token,TwinResult*) override{save();run(&token,1,nullptr);return -2;}
    int finish_turn() override{return int(tokens.size());}
    int reset() override{
        tokens.clear();saved=0;
        if(stateBytes)check(cudaMemsetAsync(memory,0,stateBytes,stream));
        return 0;
    }
    int set_policy(int p,int,int tc) override{
        require(p>=0&&p<=2,"invalid GGUF policy");
        if(tc&&!blas.h){
            Blas::ok(cublasCreate(&blas.h));Blas::ok(cublasSetStream(blas.h,stream));
        }
        if(graph&&policy!=p){check(cudaGraphExecDestroy(graph));graph=nullptr;}
        policy=p;tensor=tc!=0;
        return 0;
    }
    std::vector<int> pending;
    int verify(const int* seq,int n,float* out,int* choices){
        require(n>=1&&n<=8&&seq&&choices,"bad GGUF draft");
        if(n==1&&!out){
            pending.assign(seq,seq+1);
            *choices=greedy(*seq);
            return 0;
        }
        std::vector<float> tmp;
        if(!out){tmp.resize(size_t(n)*c.vocab);out=tmp.data();}
        pending.assign(seq,seq+n);
        if(n>1)save();
        run(seq,n,out,true);
        for(int i=0;i<n;i++){
            auto row=out+i*c.vocab;
            choices[i]=int(std::max_element(row,row+c.vocab)-row);
        }
        return 0;
    }
    int commit(int n){
        require(n>=1&&n<=int(pending.size()),"bad GGUF commit");
        if(n<int(pending.size())){
            tokens.resize(tokens.size()-pending.size());
            if(stateBytes)check(cudaMemcpyAsync(memory,backup,stateBytes,cudaMemcpyDeviceToDevice,stream));
            run(pending.data(),n,nullptr);
        }
        pending.clear();
        return 0;
    }
    size_t sizeFor(size_t count)const{return 24+(4+rowBytesKV)*count+2*stateBytes;}
    size_t kv_size() override{return sizeFor(tokens.size());}
    int transfer(Byte* data,size_t bytes,bool restore){
        require(data&&bytes>=24,"invalid GGUF snapshot");
        int header[6]={0x544c4151,1,2303,spec.max_ctx,int(tokens.size()),int(tokens.size())};
        if(restore){
            std::memcpy(header,data,24);
            require(header[0]==0x544c4151&&header[1]==1&&header[2]==2303&&header[3]==spec.max_ctx&&
                header[4]>=0&&header[4]<=spec.max_ctx&&header[5]>=0&&header[5]<=header[4]&&
                sizeFor(header[4])==bytes,"incompatible GGUF snapshot");
            tokens.resize(header[4]);saved=header[5];
            std::memcpy(tokens.data(),data+24,tokens.size()*4);
        }else{
            require(bytes==kv_size(),"invalid GGUF snapshot size");
            if(stateBytes&&saved>=int(tokens.size())-16)header[5]=saved;
            std::memcpy(data,header,24);
            std::memcpy(data+24,tokens.data(),tokens.size()*4);
        }
        data+=24+tokens.size()*4;
        auto copy=[&](void* ptr,size_t n){
            if(restore)check(cudaMemcpyAsync(ptr,data,n,cudaMemcpyHostToDevice,stream));
            else check(cudaMemcpyAsync(data,ptr,n,cudaMemcpyDeviceToHost,stream));
            data+=n;
        };
        size_t stride=2*c.kv*att.stride;
        for(size_t i=0;i<rowBytesKV;i+=stride)copy(timeline+i*spec.max_ctx,stride*tokens.size());
        if(stateBytes){
            copy(memory,stateBytes);
            copy(!restore&&header[5]==header[4]?memory:backup,stateBytes);
        }
        check(cudaStreamSynchronize(stream));
        return 0;
    }
    int kv_export(void* p,size_t n) override{return transfer((Byte*)p,n,false);}
    int kv_import(const void* p,size_t n) override{return transfer((Byte*)p,n,true);}
};
}
