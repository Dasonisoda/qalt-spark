#include "twin.h"
#include <math_constants.h>
#include "compute.cuh"
#include "platform.hpp"
#include "router_pack.hpp"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <mutex>
namespace tc {
void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
inline std::filesystem::path envPath(const char* name){
#ifdef _WIN32
    return qalt_os::env_wstr(name);
#else
    return qalt_os::env_str(name);
#endif
}
// Linux can reclaim file cache for an integrated GPU. The two figures
// describe the same physical memory, so never add them together.
inline size_t availableDeviceBytes(size_t& total){
    size_t free;
    check(cudaMemGetInfo(&free,&total));
#ifdef __linux__
    int device;
    cudaDeviceProp props{};
    check(cudaGetDevice(&device));
    check(cudaGetDeviceProperties(&props,device));
    if(props.integrated||qalt_os::env_has("QALT_UNIFIED_MEM"))
        free=std::max(free,size_t(qalt_os::host_mem_available_bytes()));
#endif
    return free;
}
// Router results are awaited once per layer, so never yield or block the
// waiting thread. Best effort: an existing context may keep its own flags.
inline void spinSync(){
    static std::once_flag once;
    std::call_once(once,[]{
        bool enabled=qalt_os::env_has("QALT_UNIFIED_MEM");
#ifdef __linux__
        enabled=true;
#endif
        if(!enabled||qalt_os::env_str("TC_SPIN_SYNC")=="0")return;
        (void)cudaSetDeviceFlags(cudaDeviceScheduleSpin);
        (void)cudaGetLastError();
    });
}
struct Stream {
    cudaStream_t s{};
    Stream(){check(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));}
    ~Stream(){cudaStreamDestroy(s);}
    operator cudaStream_t()const{return s;}
};
struct Event {
    cudaEvent_t e{};
    Event(){check(cudaEventCreateWithFlags(&e,cudaEventDisableTiming));}
    ~Event(){cudaEventDestroy(e);}
    void mark(cudaStream_t s){check(cudaEventRecord(e,s));}
    void block(cudaStream_t s){check(cudaStreamWaitEvent(s,e,0));}
    void await(){check(cudaEventSynchronize(e));}
};
// Diagnostics are off for production timing. Compute-stream intervals include
// idle gaps. Host read waits may overlap GPU work, so keep them separate.
struct Profile {
    using Clock=std::chrono::steady_clock;
    std::ofstream file;
    // Keep one token of markers. Collect only at the normal token barrier.
    enum Stage {Attention,Router,Hit,Disk,Copy,Miss,Join,Stages};
    struct Row {
        cudaEvent_t stamps[32]{};
        Stage phases[32]{};
        int used=0;
        double wall=0,io=0,eg=0,host_wait=0,host_start=0;
    } rows[L];
    Row* row=nullptr;
    cudaEvent_t* events=rows[0].stamps;
    double waits=0,engramWait=0;
    Clock::time_point origin=Clock::now();
    void open(const std::filesystem::path& path){
        file.exceptions(std::ios::badbit|std::ios::failbit);
        file.open(path/"timing.csv");
        file<<"pos,layer,attn_ms,route_ms,experts_ms,file_wait_ms,layer_ms,read_bytes,h2d_bytes,engram_wait_ms,"
              "shared_hit_ms,ssd_exposed_ms,h2d_exposed_ms,miss_ms,join_ms,gap_ms,host_router_wait_ms,host_start_us,cuda_start_us,host_submit_ms\n";
        for(auto& r:rows)for(auto& ev:r.stamps)check(cudaEventCreate(&ev));
    }
    ~Profile(){for(auto& r:rows)for(auto ev:r.stamps)if(ev)cudaEventDestroy(ev);}
    void begin(int l,cudaStream_t s){
        if(!events[0])return;
        row=&rows[l];row->used=1;
        row->host_start=std::chrono::duration<double,std::micro>(Clock::now()-origin).count();
        check(cudaEventRecord(row->stamps[0],s));
    }
    void end(Stage phase,cudaStream_t s){
        if(!row)return;
        int i=row->used++;
        require(i<32,"profile overflow");
        row->phases[i]=phase;
        check(cudaEventRecord(row->stamps[i],s));
    }
    void save(double wall){
        if(!row)return;
        row->wall=wall;row->io=waits;row->eg=engramWait;
        waits=engramWait=0;
    }
    void flush(int pos,const TwinResult* results){
        if(!row)return;
        auto delta=[](cudaEvent_t a,cudaEvent_t b){
            float ms;check(cudaEventElapsedTime(&ms,a,b));return ms;
        };
        auto first=rows[0].stamps[0],prev=first;
        for(int l=0;l<L;l++){
            const auto& r=rows[l];auto t=r.stamps;
            double ms[Stages]{};
            for(int i=1;i<r.used;i++)ms[r.phases[i]]+=delta(t[i-1],t[i]);
            auto last=t[r.used-1];
            file<<pos<<","<<l<<","<<ms[Attention]<<","<<ms[Router]<<","<<delta(t[2],last)<<","<<r.io
                <<","<<delta(t[0],last)<<","<<results[l].disk_bytes<<","<<results[l].upload_bytes<<","<<r.eg;
            for(int i=Hit;i<Stages;i++)file<<","<<ms[i];
            file<<","<<delta(prev,t[0])<<","<<r.host_wait<<","<<std::fixed<<r.host_start
                <<","<<1000*delta(first,t[0])<<","<<r.wall<<"\n";
            prev=last;
        }
    }
};
struct Arena {
    Byte* ptr=nullptr;bool host;
    Arena(size_t size,bool cpu=false):host(cpu){
        static const bool audit=qalt_os::env_has("TC_QWEN_ALLOC");
        size_t before,total,after;
        if(audit)check(cudaMemGetInfo(&before,&total));
        if(cpu)check(cudaMallocHost(&ptr,size));else check(cudaMalloc(&ptr,size));
        if(audit){
            auto status=cudaMemGetInfo(&after,&total);
            if(status==cudaSuccess)std::fprintf(stderr,"arena kind=%s bytes=%zu free_before=%zu free_after=%zu\n",cpu?"pinned":"gpu",size,before,after);
        }
    }
    ~Arena(){if(host)cudaFreeHost(ptr);else cudaFree(ptr);}
};
constexpr size_t MiB=1ull<<20;
struct Slot {
    int file=-1;
    uint64_t off=0,at=0,hold=0;
    bool matches(Ref r)const{return file==r.file&&off==r.off;}
};
struct Pool {
    std::vector<Slot> slots;
    Arena data;
    bool compact=false;
    size_t rowBytes=3*unit+2*D*N;
    Pool(unsigned mb,bool pinned):slots(mb*MiB/unit),data(slots.size()*unit,pinned){}
    int find(Ref r)const{
        for(int i=0;i<int(slots.size());i++)if(slots[i].matches(r))return i;
        return -1;
    }
    int replace(uint64_t pinned,int type=0)const{
        int pick=-1;
        for(int i=0;i<int(slots.size());i++){
            if(compact&&((i%4==3)!=(type==30||type==0)))continue;
            if(pinned && slots[i].hold==pinned)continue;
            if(pick<0 || slots[i].at<slots[pick].at)pick=i;
        }
        require(pick>=0,"cache exhausted");return pick;
    }
    Byte* at(int i){
        // One BF16 or F32 router and three shared matrices per layer.
        return data.ptr+(compact?size_t(i/4)*rowBytes+(i%4)*unit:size_t(i)*unit);
    }
};
struct Item {
    const Byte* p[3]{};
    int size=0;
    uint16_t pos[B]{}; Byte slot[B]{};
    void add(int at,int e){pos[size]=uint16_t(at);slot[size]=Byte(e);++size;}
};
struct Group {Item items[U];};
struct Q81 { int q[8];__half2 ds; };
static_assert(sizeof(Q81)==36);
struct alignas(16) Work {
    Q81 qx[D/32],qh[(K+1)*H/32];
    float in[D],norm[D],x[D],bias[N],score[N],hidden[7*H],parts[7*D],sum[D];
    Route route;
    unsigned tickets;
};
// Pass the adjusted weights by value. Skipped slots contain stale data.
__global__ void combineSelected(const float* parts,Route r,float* out){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    float y=parts[K*D+i];
    for(int e=0;e<K;e++)if(r.w[e]>0)y=fmaf(parts[e*D+i],r.w[e],y);
    out[i]=y;
}
#include "mmq.cuh"
template<bool gate>
void project(int type,Jobs j,int first,int n,Work* w,cudaStream_t s){
    dim3 grid((gate?H:D)/4,n);
    auto in=gate?w->x:w->hidden;
    auto out=gate?w->hidden:w->parts;
    switch(type){
#define CASE(Q) case Q: gemv<Q,gate><<<grid,128,0,s>>>(j,first,in,out); break
        CASE(13);CASE(16);CASE(17);CASE(18);CASE(19);CASE(22);CASE(29);
#undef CASE
        default:throw std::runtime_error("unknown type");
    }
    check(cudaGetLastError());
}
}
#include "stripes.hpp"
#include "worker.hpp"
using namespace tc;
static_assert(sizeof(TwinResult)==88, "C ABI mismatch");
// Keep CUDA expf in the exact scalar operation sequence. MSVC expf
// differs by an ulp on common inputs, enough to change greedy routing.
struct HostActivation {
    Stream stream;
    Arena data{9*H*4};
    static void apply(void* ctx,float* buf,int count){
        auto& a=*static_cast<HostActivation*>(ctx);
        check(cudaSetDevice(0));
        auto p=(float*)a.data.ptr;
        check(cudaMemcpyAsync(p,buf,count*2*H*4,cudaMemcpyHostToDevice,a.stream));
        activate<<<dim3(H/256,count),256,0,a.stream>>>(p,p+6*H);
        check(cudaMemcpyAsync(buf,p+6*H,count*H*4,cudaMemcpyDeviceToHost,a.stream));
        check(cudaStreamSynchronize(a.stream));
    }
};
struct Twin {
    Index index;
    Stream transfer,compute;
    Event ready,selected,uploaded[K];
    Pool host,gpu;
    std::unique_ptr<Event[]> sent;
    Arena workspace{B*sizeof(Work)+B*sizeof(Route)},reply{B*sizeof(Route),true};
    uint64_t tick=0,epoch=0;
    std::mutex mutex;
    bool poisoned=false;
    std::unique_ptr<Striped> stripe;
    Profile prof;
    Arena norms{sizeof(float)*D*L},biases{sizeof(float)*N*L};
    std::unique_ptr<Arena> cpuData;
    int cpuLimit=0;
    bool turbo=false;
    const bool narrowRouters=qalt_os::env_str("TC_SPARK_ROUTER")=="1";
    bool packedRouter[L]{};
    int routerType(int l)const{return packedRouter[l]?30:index.router[l].type;}
    const Byte* loadRouter(int l,TwinResult& result){return load(index.router[l],result,l);}
    uint64_t routedHits=0,routedRam=0,routedCount=0;
    bool mmq=qalt_os::env_has("TC_MMQ");
    template<bool gate> void runExperts(int type,const Jobs& jobs,int start,int n,Work* w,cudaStream_t s){
        if(!mmq)return project<gate>(type,jobs,start,n,w,s);
        Group g{};
        for(int i=0;i<n;i++){
            int e=start<0?jobs.active[i]:start+i;
            g.items[i].add(0,e);
            std::copy_n(jobs.p[e],3,g.items[i].p);
        }
        fastExperts<gate>(type,g,n,w,s);
    }
    bool adaptive=false;
    unsigned trials=0;
    uint64_t trialWait=0,trialBytes=0;
    std::unique_ptr<HostActivation> activation;
    std::unique_ptr<HostWorker> worker;
    uint64_t cpuCount=0,cpuWait=0;
    Twin(const char* path,unsigned v,unsigned h):index(path),host(h,true),gpu(v,false),sent(new Event[host.slots.size()]){
        check(cudaMemset(workspace.ptr,0,B*sizeof(Work)));
        check(cudaMemcpy(norms.ptr,index.norm.data(),sizeof(float)*D*L,cudaMemcpyHostToDevice));
        check(cudaMemcpy(biases.ptr,index.bias.data(),sizeof(float)*N*L,cudaMemcpyHostToDevice));
        for(int l=0;l<L;l++)require(index.expert[l][0].type==index.expert[l][1].type,"mixed gate/up type");
    }
    ~Twin(){
        cudaStreamSynchronize(transfer);cudaStreamSynchronize(compute);
        if(worker)std::fprintf(stderr,"host_experts=%llu host_join_us=%llu\n",
            (unsigned long long)cpuCount,(unsigned long long)cpuWait);
    }
    const Byte* load(Ref r,TwinResult& result,int router=-1){
        auto d=gpu.find(r);
        if(d>=0){
            ++result.vram_hits;
            gpu.slots[d].at=++tick;
            gpu.slots[d].hold=epoch;
            return gpu.at(d);
        }
        d=gpu.replace(epoch,r.type);
        result.evictions+=gpu.slots[d].file>=0;
        int h=host.find(r);
        if(h<0){
            h=host.replace(0);
            if(host.slots[h].file>=0)sent[h].await();
            index.read(r,host.at(h));
            if(router>=0&&narrowRouters&&r.type==0)
                packedRouter[router]=packRouter(host.at(h),size_t(D)*N);
            result.reads++;result.disk_bytes+=r.bytes;
            host.slots[h]={r.file,r.off,++tick,0};
        }else{
            result.ram_hits++;
            host.slots[h].at=++tick;
        }
        // Keep original slot geometry so this never changes expert admission.
        size_t bytes=router>=0&&packedRouter[router]?r.bytes/2:r.bytes;
        check(cudaMemcpyAsync(gpu.at(d),host.at(h),bytes,cudaMemcpyHostToDevice,transfer));
        sent[h].mark(transfer);
        gpu.slots[d]={r.file,r.off,++tick,epoch};
        result.upload_bytes+=bytes;
        return gpu.at(d);
    }
    void joinCpu(int count,int l){
        using Clock=std::chrono::steady_clock;
        auto startWait=Clock::now();
        worker->join();
        auto elapsed=std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-startWait).count();
        cpuWait+=elapsed;cpuCount+=count;
        // Cold prefill can mask all CPU latency. Recheck every 32 jobs
        // against the saved transfer time as more experts become resident.
        if(!adaptive)return;
        trialWait+=elapsed;trialBytes+=count*(stripe->layers[l].bytes-(D+2*H)*4);
        if(++trials==32){
            if(trialWait>trialBytes/23900)cpuLimit=0;
            trials=0;trialWait=trialBytes=0;
        }
    }
    void run(int l,const float* x,float* y,TwinResult& result,bool device=false,bool defer=false){
        using Clock=std::chrono::steady_clock;
        auto start=Clock::now();
        ++epoch;
        result={};
        auto w=reinterpret_cast<Work*>(workspace.ptr);
        auto answer=reinterpret_cast<Route*>(reply.ptr);
        Jobs j{};
        auto route=loadRouter(l,result);
        bool loadingRouter=result.upload_bytes!=0;
        if(loadingRouter)ready.mark(transfer);
        if(!device)check(cudaMemcpyAsync(w->in,x,4*D,cudaMemcpyHostToDevice,compute));
        if(!device)rms<<<1,256,0,compute>>>(w->in,(float*)norms.ptr+l*D,w->x);
        if(loadingRouter)ready.block(compute);
        routeOne(route,routerType(l),w->x,w->score,(float*)biases.ptr+l*N,&w->route,&w->tickets,compute);
        check(cudaGetLastError());
        check(cudaMemcpyAsync(answer,&w->route,sizeof(Route),cudaMemcpyDeviceToHost,compute));
        const bool cpuReady=cpuLimit!=0;
        if(cpuReady)check(cudaMemcpyAsync(cpuData->ptr,w->x,D*4,cudaMemcpyDeviceToHost,compute));
        selected.mark(compute);prof.end(Profile::Router,compute);
        // Router runs while the shared expert is loaded. Keep every slot of
        // this invocation until completion, including the shared expert.
        for(int a=0;a<3;a++)j.p[K][a]=load(index.matrix(l,N,a),result);
        if(result.upload_bytes){ready.mark(transfer);ready.block(compute);}
        runExperts<true>(13,j,K,1,w,compute);
        runExperts<false>(13,j,K,1,w,compute);
        auto pollStart=Clock::now();
        selected.await();
        if(prof.row)prof.row->host_wait=std::chrono::duration<double,std::milli>(Clock::now()-pollStart).count();
        bool dynamic=stripe&&stripe->policy.floor<K;
        if(dynamic)stripe->policy.select(stripe->layers[l],answer,1);
        for(int e=0;e<K;e++){
            int id=answer->id[e];
            require(id>=0&&id<N&&std::isfinite(answer->w[e])&&answer->w[e]>=0,"bad router output");
            for(int prev=0;prev<e;prev++)require(answer->id[prev]!=id,"duplicate route");
            result.id[e]=id;result.weight[e]=answer->w[e];
        }
        bool miss[K]{};
        if(stripe)stripe->prepare(l,result.id,j,epoch,result,miss,cpuLimit);
        HostWorker::Job jobs[3];
        int slots[3],count=0;
        if(cpuReady){
            auto offsets=stripe->layers[l].offset;
            auto data=(float*)cpuData->ptr;
            for(int e=0;e<K;e++)if(stripe->offload[e]){
                auto p=stripe->incoming[e];
                slots[count]=e;
                jobs[count]={p,p+offsets[1],p+offsets[2],data,data+(count+1)*D};
                ++count;
            }
            if(count)worker->begin(jobs,count,index.expert[l][0].type,index.expert[l][2].type);
        }
        if(stripe){
            int hot=0;
            for(int e=0;e<K;e++)if(!miss[e]&&(!dynamic||answer->w[e]))j.active[hot++]=e;
            if(hot){
                runExperts<true>(index.expert[l][0].type,j,-1,hot,w,compute);
                runExperts<false>(index.expert[l][2].type,j,-1,hot,w,compute);
            }
            prof.end(Profile::Hit,compute);
            auto consume=[&](int e){
                result.upload_bytes+=stripe->layers[l].bytes;
                uploaded[e].mark(transfer);
                uploaded[e].block(compute);
                prof.end(Profile::Copy,compute);
                runExperts<true>(index.expert[l][0].type,j,e,1,w,compute);
                runExperts<false>(index.expert[l][2].type,j,e,1,w,compute);
                prof.end(Profile::Miss,compute);
            };
            for(int e=0;e<K;e++)if(miss[e]&&!stripe->offload[e]&&!stripe->needsRead[e]){
                stripe->sendPart(l,e,transfer,0,stripe->layers[l].bytes);
                consume(e);
            }
            stripe->drain(l,K,transfer,prof,[&](int e){
                prof.end(Profile::Disk,compute);
                consume(e);
            });
        }else{
            for(int e=0;e<K;e++){
                for(int a=0;a<3;a++)j.p[e][a]=load(index.matrix(l,result.id[e],a),result);
                ready.mark(transfer);ready.block(compute);
                runExperts<true>(index.expert[l][0].type,j,e,1,w,compute);
                runExperts<false>(index.expert[l][2].type,j,e,1,w,compute);
            }
        }
        if(count){
            joinCpu(count,l);
            for(int i=0;i<count;i++){
                check(cudaMemcpyAsync(w->parts+slots[i]*D,jobs[i].output,D*4,cudaMemcpyHostToDevice,compute));
                result.upload_bytes+=(D+(mmq?0:2*H))*4;
            }
        }
        if(dynamic)combineSelected<<<D/256,256,0,compute>>>(w->parts,*answer,device?y:w->sum);
        else combine<<<D/256,256,0,compute>>>(w->parts,&w->route,device?y:w->sum);
        check(cudaGetLastError());
        if(!device)check(cudaMemcpyAsync(y,w->sum,4*D,cudaMemcpyDeviceToHost,compute));
        prof.end(Profile::Join,compute);
        // Striped slots belong to distinct layers. Before any staging memory
        // can be reused, the next selected.await() has drained this stream.
        if(!device||!stripe||!defer)check(cudaStreamSynchronize(compute));
        if(!device)for(int i=0;i<D;i++)require(std::isfinite(y[i]),"non-finite FFN output");
        result.wall_ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
    }
};
static thread_local std::string why;
#include "attention.cuh"
#include "multi.cuh"
#include "decoder.cuh"
extern "C" const char* twin_error(){return why.c_str();}

#include "arch.hpp"
#include "arch_deepseek41.hpp"
#include "arch_qwen_moe.cuh"
#include "arch_generic_gguf.cuh"
extern "C" ArchRunner* qalt_open(const char* arch,const char* model,const char* quant,
        const char* weights,const char* pack,const QaltIndex* index,int ctx,int gpu,int ram){
    try{
        why.clear();
        require(arch&&model&&quant&&ctx>=1&&ctx<=1048576&&gpu>=0&&ram>=0,"invalid model options");
        spinSync();
        if(std::strcmp(arch,"deepseek41")==0&&weights&&pack)
            return new arch_deepseek41(model,quant,weights,pack,ctx,gpu,ram);
        if(std::strcmp(arch,"qwen_moe")==0&&index)
            return new qw::arch_qwen_moe(model,quant,*index,ctx,gpu,ram);
        if(genericArch(arch)&&index&&index->pad==-2303)
            return new generic::arch_generic_gguf(arch,model,quant,*reinterpret_cast<const QaltGenericIndex*>(index),ctx,gpu,ram);
        throw std::runtime_error("unknown architecture or missing model");
    }catch(const std::exception& e){why=e.what();return nullptr;}
}
extern "C" const ModelSpec* qalt_spec(ArchRunner* r){return r?&r->spec:nullptr;}
extern "C" void qalt_close(ArchRunner* r){delete r;}
template<class F> static int invokeRunner(ArchRunner* r,F fn){
    try{why.clear();require(r!=nullptr,"missing runner");return fn();}
    catch(const std::exception& e){why=e.what();return -1;}
}
extern "C" int qalt_stats(ArchRunner* r,QaltStats* out){
    if(!r||!out)return -1;
    *out=r->snapshot();return 0;
}
extern "C" int qalt_prepare_prefix(ArchRunner* r,const int* x,int n){
    return invokeRunner(r,[&]{require(x&&n>0&&n<=r->spec.max_ctx,"invalid prefix");return r->prepare_prefix(x,n);});
}
extern "C" int qalt_prefill(ArchRunner* r,const int* x,int n,float* y,TwinResult* t,uint64_t* s){
    return invokeRunner(r,[&]{require(x&&y&&n>0&&n<=r->spec.max_ctx,"invalid suffix");return r->prefill(x,n,y,t,s);});
}
extern "C" int qalt_prefill_ced(ArchRunner* r,const int* x,int n,float* y,int (*progress)(int)){
    return invokeRunner(r,[&]{
        auto ds=dynamic_cast<arch_deepseek41*>(r);
        require(ds&&x&&y&&n>0,"invalid CED prefill");
        return ds->prefillSegment(x,n,y,progress);
    });
}
extern "C" int qalt_eval(ArchRunner* r,const int* x,int n,float* y){
    return invokeRunner(r,[&]{require(x&&y&&n>0,"invalid eval");return r->eval(x,n,y);});
}
extern "C" int qalt_step(ArchRunner* r,int x,int predict,TwinResult* t){
    return invokeRunner(r,[&]{
        if(predict)if(auto g=dynamic_cast<generic::arch_generic_gguf*>(r))return g->greedy(x);
        require(!predict,"use qalt_eval for logits");
        return r->step(x,t);
    });
}
extern "C" int qalt_finish_turn(ArchRunner* r){return invokeRunner(r,[&]{return r->finish_turn();});}
extern "C" int qalt_reset(ArchRunner* r){return invokeRunner(r,[&]{return r->reset();});}
extern "C" int qalt_set_policy(ArchRunner* r,int p,int b,int tc){
    return invokeRunner(r,[&]{return r->set_policy(p,b,tc);});
}
extern "C" size_t qalt_kv_export_size(ArchRunner* r){return r?r->kv_size():0;}
extern "C" int qalt_kv_export(ArchRunner* r,void* b,size_t n){
    return invokeRunner(r,[&]{return r->kv_export(b,n);});
}
extern "C" int qalt_kv_import(ArchRunner* r,const void* b,size_t n){
    return invokeRunner(r,[&]{return r->kv_import(b,n);});
}

static qw::arch_qwen_moe& qwenRunner(ArchRunner* r){
    auto a=dynamic_cast<qw::arch_qwen_moe*>(r);
    require(a!=nullptr,"Qwen runner required");
    return *a;
}
extern "C" int qalt_draft_status(ArchRunner* r,uint64_t* hits,uint64_t* routes){
    return invokeRunner(r,[&]{
        if(auto ds=dynamic_cast<arch_deepseek41*>(r))return ds->status(hits,routes);
        if(dynamic_cast<generic::arch_generic_gguf*>(r)){
            if(hits)*hits=0;
            if(routes)*routes=0;
            return 0;
        }
        auto& a=qwenRunner(r);
        if(hits)*hits=a.routedHits;
        if(routes)*routes=a.routedCount;
        return a.mtp?(a.mtp->valid?2:1):0;
    });
}
extern "C" int qalt_draft(ArchRunner* r,int x,int depth,float* logits,float* confidence){
    return invokeRunner(r,[&]{
        if(auto ds=dynamic_cast<arch_deepseek41*>(r))return ds->propose(x,depth,logits,confidence);
        auto& a=qwenRunner(r);
        require(a.mtp&&!a.pendingRows&&depth>=0&&a.tokens.size()+depth<a.spec.max_ctx,"MTP unavailable");
        return a.mtp->propose(x,depth,logits,confidence,a.compute);
    });
}
extern "C" int qalt_verify(ArchRunner* r,const int* x,int n,float* logits,int* choices){
    return invokeRunner(r,[&]{
        require(x&&choices&&n>=1&&n<=8,"invalid verification window");
        if(auto ds=dynamic_cast<arch_deepseek41*>(r))return ds->verify(x,n,logits,choices);
        if(auto g=dynamic_cast<generic::arch_generic_gguf*>(r))return g->verify(x,n,logits,choices);
        qwenRunner(r).run(x,n,logits,false,choices);
        return 0;
    });
}
extern "C" int qalt_verify_sample(ArchRunner* r,const int* x,int n,double temp,double top_p,
                                  const double* u_rand,const QaltPenalties* penalties,
                                  int* emitted,int* matched,int* u_consumed){
    return invokeRunner(r,[&]{
        require(x&&emitted&&matched&&n>=1&&n<=8,"invalid sample verification window");
        if(auto ds=dynamic_cast<arch_deepseek41*>(r))
            return ds->verifySample(x,n,temp,top_p,u_rand,penalties,emitted,matched,u_consumed);
        return -2;
    });
}
extern "C" int qalt_accept(ArchRunner* r,int n){
    return invokeRunner(r,[&]{
        if(auto ds=dynamic_cast<arch_deepseek41*>(r))return ds->commit(n);
        if(auto g=dynamic_cast<generic::arch_generic_gguf*>(r))return g->commit(n);
        return qwenRunner(r).commit(n);
    });
}
extern "C" int qalt_deepseek_ram_hits(ArchRunner* r,uint64_t* hits){
    return invokeRunner(r,[&]{
        auto ds=dynamic_cast<arch_deepseek41*>(r);
        require(ds&&hits,"expected DeepSeek RAM counter");
        *hits=ds->d->t.routedRam;
        return 0;
    });
}
