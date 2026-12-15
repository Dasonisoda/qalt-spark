#pragma once
#include <numeric>
#include <sstream>
#include <array>
#include <future>
#include "gguf_loader.hpp"
#include "qwen_math.cuh"
#include "qwen_batch.cuh"
#include "qwen_mtp.cuh"
#include "worker.hpp"

namespace qw {
constexpr int recurrent=36*state+9*streams;
struct arch_qwen_moe final:ArchRunner {
    GGUF gg;
    struct PleHash {
        int pad;
        uint64_t multipliers[3];
        uint32_t offsets[16],moduli[16];
    } hash{};
    ExpertCache<512,10> cache[48];
    Arena workspace{std::max(chunk*sizeof(Work),8*sizeof(Work)+size_t(7)*recurrent*4)},output{8*248320*4},memory{recurrent*4},checkpoint{recurrent*4},timeline;
    Work* b=(Work*)workspace.ptr;
    float* mem=(float*)memory.ptr;
    std::vector<int> tokens;
    int saved=-1,policy=0;
    std::unique_ptr<Mtp> mtp;
    Arena combined{sizeof(UnionPlan)},best{8*1025*sizeof(Winner)};
    int pendingRows=0,undo=0;
    uint64_t routedHits=0,routedCount=0;
    // Decode borrows the unused prefill workspace for per-row rollback.
    float* snapshots(){return (float*)(b+8);}
    void enableDraft(){
        wchar_t dir[32768];
        auto n=GetEnvironmentVariableW(L"TC_QWEN_MTP_DIR",dir,32768);
        if(!n||n>=32768)return;
        try{
            mtp.reset(new Mtp(dir,gg,spec.max_ctx));
        }catch(const std::exception& err){
            std::fprintf(stderr,"MTP disabled (%s)\n",err.what());
            cudaGetLastError();
        }
    }
    std::string prefix;
    Weight w(const std::string& key,int cols,int rows=1,int type=-1){
        return gg.get(prefix+key+".weight",cols,rows,1,type);
    }
    const float* scale(const char* name,int n){return w(name,n,1,0).fp();}
    arch_qwen_moe(const char* model,const char* quant,const QaltIndex& idx,int ctx,int gpu,int host):
        ArchRunner(model,quant,{"qwen_moe",model,quant,48,width,512,10,640,640,248320,ctx}),
        gg(idx),timeline(12ull*ctx*sizeof(PackedKV)){
        hash.pad=idx.pad;
        std::copy_n(idx.multipliers,3,hash.multipliers);
        std::copy_n(idx.moduli,16,hash.moduli);
        std::copy_n(idx.offsets,16,hash.offsets);
        for(int i=0;i<16;i++)require(hash.moduli[i]&&uint64_t(hash.offsets[i])+hash.moduli[i]<=320001536,"invalid PLE");
        for(int l=0;l<48;l++){
            auto p="blk."+std::to_string(l)+".ffn_";
            auto& c=cache[l];
            c.matrix[0]=gg.get(p+"gate_exps.weight",width,640,512);
            c.matrix[1]=gg.get(p+"up_exps.weight",width,640,512);
            c.matrix[2]=gg.get(p+"down_exps.weight",640,width,512);
            require(c.matrix[0].type==c.matrix[1].type,"mixed gate/up");
        }
        enableDraft();
        size_t free,total,all=0;
        check(cudaMemGetInfo(&free,&total));
        MEMORYSTATUSEX ms{};ms.dwLength=sizeof(ms);
        require(GlobalMemoryStatusEx(&ms),"host memory query failed");
        // After dense, 64K timeline, recurrent states and chunk rows.
        // Reserve a shared 2*Top staging ring, TC scratch and WDDM headroom.
        for(auto& c:cache)for(auto& w:c.matrix)all+=w.bytes;
        size_t maxBytes=0;
        for(auto& c:cache)maxBytes=std::max(maxBytes,size_t((c.matrix[0].bytes+c.matrix[1].bytes+c.matrix[2].bytes)/512));
        // Include cuBLAS allocations and allocator granularity in the budget.
        size_t reserve=20*maxBytes+800*MiB;
        staging.reset(new Arena(20*maxBytes));
        require(free>reserve,"insufficient free VRAM for Qwen");
        size_t g=std::min(gpu*MiB,free-reserve);
        size_t h=std::min(host*MiB,size_t(ms.ullAvailPhys>5120*MiB?ms.ullAvailPhys-5120*MiB:0));
        // Keep a fixed hot prefix when mirroring the entire 40 GiB payload
        // would leave little working memory for Windows and the application.
        if(ms.ullAvailPhys<all+12288*MiB&&g<all)h=std::min(h,std::max(all-g+all/512,all*448/512));
        require(h>=all*10/512,"insufficient host RAM for Qwen staging");
        ranks.resize(48*512);
        for(int l=0;l<48;l++)std::iota(ranks.begin()+l*512,ranks.begin()+(l+1)*512,0);
        warm=GetEnvironmentVariableW(L"TC_PREWARM_RAM",nullptr,0)!=0;
        wchar_t path[4096];
        DWORD len=GetEnvironmentVariableW(L"TC_QWEN_RANK",path,4096);
        if(warm&&len){
            require(len<4096,"invalid rank path");
            std::ifstream in{std::filesystem::path(path)};
            for(int& e:ranks)require(bool(in>>e),"invalid expert rank file");
        }
        for(int l=0;l<48;l++){
            bool seen[512]{};
            for(int i=0;i<512;i++){
                int e=ranks[l*512+i];
                require(e>=0&&e<512&&!seen[e],"invalid Qwen expert ranking");
                seen[e]=true;
            }
        }
        auto start=std::chrono::steady_clock::now();
        std::future<void> init;
        if(GetEnvironmentVariableW(L"TC_TENSOR_PREFILL",nullptr,0)){
            tensor.reset(new Tensor);
            int device;check(cudaGetDevice(&device));
            init=std::async(std::launch::async,[this,device]{
                check(cudaSetDevice(device));
                tensor->prime();
            });
        }
        for(int l=0;l<48;l++){
            auto& c=cache[l];
            size_t layer=0;
            for(auto& w:c.matrix)layer+=w.bytes;
            // Share the budget between equal depth and equal bytes, so
            // smaller encodings can keep more distinct experts. Only do
            // this with sufficient host backing for every other expert.
            size_t quota=size_t(double(g)*layer/all);
            if(warm&&adaptive&&h>=all*7/8&&g>=all/3&&g<all/2)
                quota=(3*quota+5*(g/48))/8;
            c.init(quota,size_t(double(h)*layer/all),warm&&adaptive);
            if(warm)c.seed(gg,ranks.data()+512*l,stats);
        }
        if(init.valid())init.get();
        cudaDeviceProp props{};
        int device;check(cudaGetDevice(&device));check(cudaGetDeviceProperties(&props,device));
        if(warm&&props.canMapHostMemory&&props.unifiedAddressing&&
           stats.gpu_experts+stats.host_experts==spec.total_experts){
            directory.reset(new RamSlab(spec.total_experts*sizeof(Address),true));
            require(directory->pinned&&observations.pinned,"cannot pin Qwen routing feedback");
            check(cudaHostGetDevicePointer(&feedback,observations.ptr,0));
            auto table=(Address*)directory->ptr;
            if(adaptive)borrowUnusedKV(gpu*MiB);
            for(int l=0;l<48;l++){
                auto& c=cache[l];
                Byte* mapped=nullptr;
                check(cudaHostGetDevicePointer(&mapped,c.ram->ptr,0));
                c.mapped=mapped;
                for(int i=0;i<512;i++){
                    c.gpu.freq[ranks[l*512+i]]=i<32?8:i<96?4:i<c.capacity?1:0;
                    int d=c.gpu.loc[i],h=c.host.loc[i];
                    table[l*512+i]={d>=0?c.deviceSlot(d):mapped+h*c.bytes,d<0};
                }
            }
            address.reset(new Arena(spec.total_experts*sizeof(Address)));
            check(cudaMemcpy(address->ptr,table,spec.total_experts*sizeof(Address),cudaMemcpyHostToDevice));
            if(timer.enabled){
                size_t lent=0;
                for(auto& c:cache)lent+=c.borrowed.size()*c.bytes;
                std::fprintf(stderr,"cache dedicated_bytes=%zu borrowed_kv_bytes=%zu protect_until=%zu\n",stats.gpu_bytes-lent,lent,exclusive);
            }
        }
        gg.readBytes=0;
        double sec=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
        std::fprintf(stderr,"timeline_bytes=%llu gpu_cache_mib=%llu ram_actual_mib=%llu gpu_experts=%llu host_experts=%llu prewarm_s=%.3f\n",
            12ull*ctx*sizeof(PackedKV),stats.gpu_bytes/MiB,stats.host_bytes/MiB,stats.gpu_experts,stats.host_experts,warm?sec:0);
        std::fflush(stderr);
        if(timer.enabled){
            size_t left,totalNow,dense=0;
            check(cudaMemGetInfo(&left,&totalNow));
            for(auto& it:gg.weights)if(it.second.ptr&&(!gg.embedding||it.first!="token_embd.weight"))dense+=it.second.bytes;
            std::fprintf(stderr,"MiB total=%.3f free_before_staging=%.3f dense=%.3f timeline=%.3f workspace=%.3f memory=%.3f checkpoint=%.3f staging=%.3f reserve_incl_staging=%.3f tensor=%.3f metadata_output=%.3f logical_gpu_cache=%.3f free_after=%.3f host_available_before=%.3f\n",
              double(totalNow)/MiB,double(free)/MiB,double(dense)/MiB,12.*ctx*sizeof(PackedKV)/MiB,double(std::max(chunk*sizeof(Work),8*sizeof(Work)+size_t(7)*recurrent*4))/MiB,4.*recurrent/MiB,4.*recurrent/MiB,20.*maxBytes/MiB,double(reserve)/MiB,
              tensor?(10.*4*ffn*width+scratchRows*width*60.)/MiB:0.,
              (8.*248320*4+sizeof(UnionPlan)+8*1025*sizeof(Winner)+8*24*maxSplits*sizeof(AttnPart)+chunk*(sizeof(KV)+sizeof(Candidates))+48*sizeof(Selection)+chunk*(10*sizeof(Pair)+sizeof(Routing)+4)+(address?24576*sizeof(Address):0))/MiB,double(stats.gpu_bytes)/MiB,double(left)/MiB,double(ms.ullAvailPhys)/MiB);
        }
        reset();
    }
    std::unique_ptr<Arena> staging;
    bool trace=GetEnvironmentVariableW(L"TC_QWEN_TRACE",nullptr,0)!=0;
    std::unique_ptr<Arena> address;
    bool wyEnabled=!GetEnvironmentVariableW(L"TC_QWEN_SERIAL",nullptr,0);
    bool adaptive=!GetEnvironmentVariableW(L"TC_QWEN_STATIC",nullptr,0);
    bool direct=GetEnvironmentVariableW(L"TC_QWEN_DIRECT",nullptr,0)!=0;
    bool reportHits=GetEnvironmentVariableW(L"TC_QWEN_HITS",nullptr,0)!=0;
    std::unique_ptr<RamSlab> directory;
    RamSlab observations{48*8*sizeof(Feedback),true};
    Feedback* feedback=nullptr;
    Arena shortlist{chunk*sizeof(Candidates)};
    // The old route immediately falls back to its immutable host copy.
    // Publish incoming slots only when DMA has completed. An unfinished
    // generation cannot force a compute wait or race a second replacement.
    struct Admission {int layer,id,slot;};
    std::vector<Admission> pending;
    Event published;
    Stream promotionDma;
    bool changed=false;
    // The timeline is fully allocated at open. Keep the first 8K
    // positions exclusive to KV, and lend the tail to immutable mirrors.
    // Four consecutive MoE layers share one attention timeline.
    size_t exclusive=0;
    void borrowUnusedKV(size_t budgetBytes){
        if(spec.max_ctx<=8192||stats.gpu_bytes>=budgetBytes)return;
        exclusive=8192;
        for(int l=0;l<48;l++){
            auto& c=cache[l];
            size_t slice=size_t(spec.max_ctx-exclusive)*sizeof(PackedKV)/4;
            auto end=(Byte*)(kv(l/4)+spec.max_ctx)-(l%4)*slice;
            while(slice>=c.bytes&&c.capacity<512&&stats.gpu_bytes+c.bytes<=budgetBytes){
                int id=ranks[512*l+c.capacity],src=c.host.loc[id];
                require(src>=0&&c.gpu.loc[id]<0,"invalid KV cache mirror");
                slice-=c.bytes;end-=c.bytes;
                check(cudaMemcpyAsync(end,c.ram->ptr+src*c.bytes,c.bytes,cudaMemcpyHostToDevice));
                c.borrowed.push_back(end);
                c.gpu.slots.push_back({id,0});
                c.gpu.loc[id]=c.capacity++;
                ++c.resident;++stats.gpu_experts;--stats.host_experts;
                stats.gpu_bytes+=c.bytes;
            }
        }
        check(cudaStreamSynchronize(nullptr));
    }
    void reserveKV(size_t n){
        if(!exclusive||n<=exclusive)return;
        // Finish any in-flight slot writes before returning that memory
        // to KV. Do not re-lend it on reset or during speculative rollback.
        if(!pending.empty()){published.await();settle();}
        auto table=(Address*)directory->ptr;
        for(int l=0;l<48;l++){
            auto& c=cache[l];
            auto end=(Byte*)(kv(l/4)+n);
            while(!c.borrowed.empty()&&c.borrowed.back()<end){
                int id=c.gpu.slots.back().id;
                require(id>=0,"unfinished KV cache write");
                int src=c.host.loc[id];
                require(src>=0,"unbacked KV cache mirror");
                c.gpu.loc[id]=-1;
                c.gpu.slots.pop_back();c.borrowed.pop_back();
                --c.capacity;--c.resident;--stats.gpu_experts;++stats.host_experts;
                stats.gpu_bytes-=c.bytes;
                table[l*512+id]={c.mapped+src*c.bytes,true};
                changed=true;
            }
        }
        exclusive=n;
    }
    void settle(){
        if(!pending.empty()){
            auto rc=cudaEventQuery(published.e);
            if(rc!=cudaErrorNotReady){
                check(rc);
                auto table=(Address*)directory->ptr;
                for(auto a:pending){
                    auto& c=cache[a.layer];
                    c.gpu.loc[a.id]=a.slot;
                    c.gpu.slots[a.slot].id=a.id;
                    table[a.layer*512+a.id]={c.deviceSlot(a.slot),false};
                }
                pending.clear();
                changed=true;
            }
        }
    }
    void publish(){
        settle();
        if(changed){
            check(cudaMemcpyAsync(address->ptr,directory->ptr,spec.total_experts*sizeof(Address),cudaMemcpyHostToDevice,stream));
            changed=false;
        }
    }
    int accesses[48][512]{};
    int rawHits=0,promotions=0,cycle=0,round=0;

    // Called only after the last reader of this chunk has finished. The
    // pinned directory stays immutable until that reader completes.
    void observe(){
        for(int l=0;l<48;l++){
            auto& c=cache[l];
            auto& tier=c.gpu;
            bool measured[512]{};
            for(int row=0;row<count;row++){
                auto& f=((Feedback*)observations.ptr)[count==1?l:l*8+row];
                require(f.active>0,"non-finite Qwen routing");
                timer.active+=f.active;timer.local+=f.local;
                if(timer.enabled){
                    if(count==1){
                        timer.traffic[0]+=c.bytes*f.local;
                        timer.traffic[1]+=c.bytes*(f.active-f.local);
                    }else for(int j=0;j<10;j++)if(f.mask&(1<<j)){
                        int id=f.ids[j];
                        if(!measured[id])timer.traffic[tier.loc[id]<0]+=c.bytes;
                        measured[id]=true;
                    }
                }
            }
        }
    }
    void adapt(bool prefill,int accepted){
        // Only committed decode routes train the cache. Prompt length
        // must not decay frequency counters or replace the ranked set.
        if(prefill||!address)return;
        auto table=(Address*)directory->ptr;
        cycle+=accepted;
        bool decay=cycle>=32;
        cycle%=32;
        bool admit=pending.empty()&&adaptive;
        // Rotate on admission opportunities, independent of DMA latency.
        if(admit)round=(round+1)%2;
        for(int l=0;l<48;l++){
            auto& c=cache[l];
            auto& tier=c.gpu;
            auto freq=tier.freq;
            auto seen=accesses[l];
            for(int row=0;row<accepted;row++){
                auto& f=((Feedback*)observations.ptr)[count==1?l:l*8+row];
                for(int id:f.ids)seen[id]++;
            }
            int limit=((round+l)%2==0)+(accepted+1)/3;
            limit=admit?std::min(limit,std::max(0,c.capacity-10)):0;
            std::array<int,512> incoming,outgoing;
            int ni=0,no=0;
            for(int i=0;i<512;i++){
                int slot=tier.loc[i];
                if(slot>=0)rawHits+=seen[i];
                if(decay)freq[i]/=2;
                freq[i]=std::min(128,freq[i]+std::min(8,seen[i]));
                if(limit&&c.fixed<c.capacity){
                    // Fast admits topic-specific experts into the back half.
                    // Always protect slots without a host copy.
                    if(slot>=std::max(c.fixed,policy==2?c.capacity/2:c.capacity*3/4))outgoing[no++]=i;
                    if(slot<0&&freq[i]>=2)incoming[ni++]=i;
                }
                seen[i]=0;
            }
            limit=std::min({limit,ni,no});
            if(!limit)continue;
            auto less=[&](int a,int b){return freq[a]!=freq[b]?freq[a]<freq[b]:a>b;};
            std::partial_sort(incoming.begin(),incoming.begin()+limit,incoming.begin()+ni,[&](int a,int b){return less(b,a);});
            std::partial_sort(outgoing.begin(),outgoing.begin()+limit,outgoing.begin()+no,less);
            for(int j=0;j<limit;j++){
                int hot=incoming[j],cold=outgoing[j],slot=tier.loc[cold];
                if(freq[hot]<=freq[cold]+1)break;
                int src=c.host.loc[hot],backing=c.host.loc[cold];
                require(src>=0&&backing>=0,"unbacked Qwen replacement");
                auto dst=c.deviceSlot(slot);
                check(cudaMemcpyAsync(dst,c.ram->ptr+src*c.bytes,c.bytes,cudaMemcpyHostToDevice,promotionDma));
                pending.push_back({l,hot,slot});
                tier.loc[cold]=-1;tier.slots[slot].id=-1;
                table[l*512+cold]={c.mapped+backing*c.bytes,true};
                promotions++;
            }
        }
        if(promotions){
            changed=true;
            published.mark(promotionDma);
        }
        if(reportHits)std::fprintf(stderr,"cache n=%d raw=%d total=%d hits=%d routes=%d promotions=%d\n",
            count,rawHits,count*480,timer.local,timer.active,promotions);
        rawHits=promotions=0;
    }
    Arena splitScratch{8*24*maxSplits*sizeof(AttnPart)};
    Arena kvScratch{chunk*sizeof(KV)};
    Arena selection{48*sizeof(Selection)};
    Event routedReady,staged;
    Stream dma,compute;
    GraphSegment attnGraph[2][8][48],sharedGraph[48],expertGraph[3][48];
    cudaStream_t stream=nullptr;
    Event ready[2],consumed[2];
    Arena pairs{sizeof(Pair)*chunk*10},routes{sizeof(Routing)*chunk},inputIds{chunk*4};
    RamSlab routeHost{chunk*(sizeof(Candidates)+sizeof(Routing)+10*sizeof(Pair)),true};
    RamSlab lookup{chunk*16*90,true};
    std::unique_ptr<Tensor> tensor;
    // Four-way set associative LRU. An offset always identifies a
    // single row within this model's one PLE tensor.
    struct PleEntry {uint64_t pos=0,used=0;Byte data[90];};
    struct PleSet {PleEntry ways[4];};
    std::vector<PleSet> pleCache=std::vector<PleSet>(1u<<17);
    uint64_t pleClock=0;
    PleEntry* findPle(uint64_t pos,bool insert){
        size_t i=((pos/90)*11400714819323198485ull)>>(64-17);
        auto& ways=pleCache[i].ways;
        auto victim=ways;
        for(auto& e:ways){
            if(e.used&&e.pos==pos){e.used=++pleClock;return &e;}
            if(e.used<victim->used)victim=&e;
        }
        if(!insert)return nullptr;
        victim->pos=pos;victim->used=++pleClock;
        return victim;
    }
    // CUDA intervals include submission gaps. Bytes are disjoint compressed
    // expert payloads. Physical disk traffic includes aligned PLE reads.
    struct Timer {
        cudaEvent_t stamps[8192]{};
        int phase[8192],used=0;
        double sync=0,sort=0;
        int local=0,active=0;
        using Clock=std::chrono::steady_clock;
        static double now(){return std::chrono::duration<double,std::milli>(Clock::now().time_since_epoch()).count();}
        std::vector<cudaEvent_t> copies;
        int ci=0;
        void copyMark(cudaStream_t s){
            if(!enabled)return;
            if(ci==copies.size()){cudaEvent_t e;check(cudaEventCreate(&e));copies.push_back(e);}
            check(cudaEventRecord(copies[ci++],s));
        }
        uint64_t traffic[3]{};
        bool enabled=GetEnvironmentVariableW(L"TC_QWEN_PROFILE",nullptr,0)!=0;
        ~Timer(){for(auto e:copies)cudaEventDestroy(e);for(auto e:stamps)if(e)cudaEventDestroy(e);}
        void end(int i,cudaStream_t stream){
            if(!enabled)return;
            require(used<8192,"Qwen profile event limit");
            if(!stamps[used])check(cudaEventCreate(stamps+used));
            phase[used]=i;check(cudaEventRecord(stamps[used++],stream));
        }
        void report(int n){
            if(enabled){
                double ms[16]{};
                for(int i=0;i<ci;i+=2){
                    float t;check(cudaEventElapsedTime(&t,copies[i],copies[i+1]));ms[12]+=t;
                }
                for(int i=1;i<used;i++){
                    float t;check(cudaEventElapsedTime(&t,stamps[i-1],stamps[i]));
                    ms[phase[i]]+=t;
                }
                ms[6]+=ms[13];ms[1]+=ms[14];
                double total=std::accumulate(ms,ms+12,0.);
                std::fprintf(stderr,"qwen n=%d embed=%.3f ple=%.3f delta=%.3f gqa=%.3f router=%.3f shared=%.3f moe_other=%.3f head=%.3f dense=%.3f local=%.3f remote=%.3f hc=%.3f dma=%.3f host_wait=%.3f host_sort=%.3f hits=%d routes=%d gpu_MB=%.3f ram_MB=%.3f disk_MB=%.3f total_ms=%.3f dma_wait=%.3f ple_io=%.3f\n",
                    n,ms[0],ms[1],ms[2],ms[3],ms[4],ms[5],ms[6],ms[7],ms[8],ms[9],ms[10],ms[11],ms[12],sync,sort,local,active,
                    traffic[0]/1e6,traffic[1]/1e6,traffic[2]/1e6,total,ms[13],ms[14]);
                ci=local=active=0;sync=sort=0;
            }
            used=0;std::fill_n(traffic,3,0);
        }
    } timer;
    int count=1,budget=-2;
    bool tcMode=false,warm=false;
    float* save=nullptr;
    std::vector<int> ranks;
    bool batch()const{return count>1&&tcMode;}
    void project(const Weight& w,const float* x,float* y,int stride=pitch){
        if(batch()&&count>8)tensor->dense(w,x,y,count,stride);
        // The output arena is idle until the final vocabulary projection.
        else if(policy==2&&count<=8&&w.type==8&&w.in==inner&&w.out==width)
            projectQ8<inner>(w,x,y,count,pitch,stride,output.ptr,stream);
        else projectRows(w,x,y,count,pitch,stride,stream);
    }
    // Call only for consecutive projections of the same b->x; any
    // operation using Tensor inputs between them invalidates this reuse.
    void projectAgain(const Weight& w,float* y,int stride=pitch){
        if(batch()&&count>8)tensor->dense(w,b->x,y,count,stride,true);
        else project(w,b->x,y,stride);
    }
    void ple(const int* ids){
        double start=timer.enabled?Timer::now():0;
        auto bytes=gg.readBytes;
        auto table=gg.get("per_layer_token_embd.weight",160,320001536,1,20);
        uint64_t off[GGUF::pleLanes];
        Byte* dst[GGUF::pleLanes];
        int pending=0;
        auto drain=[&]{
            for(int j=0;j<pending;j++){
                auto src=gg.finish(table.file,off[j],90,j);
                std::memcpy(dst[j],src,90);
                std::memcpy(findPle(off[j],true)->data,src,90);
            }
            pending=0;
        };
        for(int r=0;r<count;r++){
            auto prev=[&](int d){
                if(r>=d)return ids[r-d];
                return tokens.size()>=d-r?tokens[tokens.size()+r-d]:hash.pad;
            };
            uint64_t code=ids[r]*hash.multipliers[0]^(prev(1)*hash.multipliers[1]);
            for(int j=0;j<16;j++){
                if(j==8)code^=(prev(1)==hash.pad?hash.pad:prev(2))*hash.multipliers[2];
                auto pos=table.offset+90ull*(hash.offsets[j]+code%hash.moduli[j]);
                auto p=lookup.ptr+(r*16+j)*90;
                if(auto hit=findPle(pos,false)){std::memcpy(p,hit->data,90);continue;}
                dst[pending]=p;off[pending]=pos;
                gg.start(table.file,pos,90,pending);
                if(++pending==GGUF::pleLanes)drain();
            }
        }
        drain();
        if(timer.enabled)std::fprintf(stderr,"ple_lookup n=%d host_ms=%.4f aligned_bytes=%llu\n",count,Timer::now()-start,gg.readBytes-bytes);
        // One contiguous upload. The logits arena is unused until the head.
        check(cudaMemcpyAsync(output.ptr,lookup.ptr,count*16*90,cudaMemcpyHostToDevice,stream));
        timer.end(14,stream);
        pleLookup<<<dim3(10,count),256,0,stream>>>(b,output.ptr);
        project(w("ple_key",width,streams),b->x,b->mix);
        projectAgain(w("ple_value",width,width),b->y);
        norm<<<dim3(4,count),256,0,stream>>>(b->mix,scale("ple_norm_key",streams),b->mix,width,width,width,false,pitch);
        norm<<<dim3(4,count),256,0,stream>>>(b->residual,scale("ple_norm_query",streams),b->normed,width,width,width,false,pitch);
        pleGate<<<dim3(4,count),256,0,stream>>>(b);
        norm<<<dim3(4,count),256,0,stream>>>(b->mix,scale("ple_norm_conv",streams),b->normed,width,width,width,false,pitch);
        pleConv<<<40,256,0,stream>>>(b,(const __half*)w("ple_conv1d",4,streams,1).ptr,mem+36*state,count,save?save+36*state:nullptr,undo);
    }
    void mixStreams(const std::string& p,bool last=false){
        auto scales=scale((p+"norm").c_str(),streams);
        auto down=w(p+"down",streams,320),up=w(p+"up",320,streams);
        auto linear=last?Weight{}:w(p+"inject",streams,4);
        if(batch()&&count>8&&!last&&tensor->compact){
            tensor->fastMix(b,scales,down,up,linear,count);
            return;
        }
        norm<<<dim3(4,count),256,0,stream>>>(b->residual,scales,b->normed,width,width,width,false,pitch);
        if(count<=8&&down.type==30&&up.type==30&&(last||linear.type==30)){
            if(count==1)mixDown<1>(down.ptr,b->normed,b->hidden,count,pitch,linear.ptr,b->inject,stream);
            else if(count<=5)mixDown<5>(down.ptr,b->normed,b->hidden,count,pitch,linear.ptr,b->inject,stream);
            else mixDown<8>(down.ptr,b->normed,b->hidden,count,pitch,linear.ptr,b->inject,stream);
            project(up,b->hidden,b->mix);
            mix<<<dim3(10,count),256,0,stream>>>(b);
            return;
        }
        if(batch()&&count>8&&!last){
            tensor->mixRows(b,down,up,linear,count);
            return;
        }
        project(down,b->normed,b->hidden);
        bottleneck<<<dim3(1,count),320,0,stream>>>(b);
        project(up,b->hidden,b->mix);
        if(!last)project(linear,b->normed,b->inject);
        mix<<<dim3(10,count),256,0,stream>>>(b);
    }
    void attentionInput(const Weight& w,float* y,int stride=pitch,bool first=false){
        if(policy==2&&count<=8){
            if(first)packInputRows();
            switch(w.type){
                case 12:case 13:case 14:case 21:case 23:
                    return projectPacked(w,inputs()->x,y,count,stride,stream);
            }
        }
        if(first)project(w,b->x,y,stride);
        else projectAgain(w,y,stride);
    }
    void linear(int l){
        auto m=mem+l*state;
        attentionInput(w("attn_qkv",width,streams),b->q,pitch,true);
        attentionInput(w("attn_gate",width,inner),b->z);
        projectAgain(w("ssm_alpha",width,48),b->alpha);
        projectAgain(w("ssm_beta",width,48),b->beta);
        timer.end(8,stream);
        auto taps=w("ssm_conv1d",4,streams,0).fp();
        if(count>=4&&!undo){
            parallelConv<<<dim3(40,count),256,0,stream>>>(b,taps,m);
            updateHistory<<<40,256,0,stream>>>(b,m,count,save?save+l*state:nullptr);
            copyConv<<<dim3(40,count),256,0,stream>>>(b);
        }else conv<<<40,256,0,stream>>>(b,taps,m,count,save?save+l*state:nullptr,undo);
        norm<<<dim3(32,count),128,0,stream>>>(b->q,nullptr,b->q,128,128,0,true,pitch);
        auto coef=gg.get(prefix+"ssm_a",48,1,1,0).fp();
        auto bias=gg.get(prefix+"ssm_dt.bias",48,1,1,0).fp();
        auto snapshot=save?save+l*state+history:nullptr;
        for(int first=0;first<count;first+=scratchRows){
            int n=std::min(count-first,scratchRows);
            auto backup=first+n==count?snapshot:nullptr;
            if(wyEnabled&&batch()&&n>64)
                wy::run(tensor->handle,b+first,m+history,coef,bias,n,backup,(__half*)tensor->weights.ptr,
                    (__half*)tensor->inputs.ptr,(float*)tensor->outputs.ptr);
            else delta<<<dim3(32,48),128,0,stream>>>(b+first,m+history,coef,bias,n,backup,undo);
        }
        norm<<<dim3(48,count),128,0,stream>>>(b->context,scale("ssm_norm",128),b->context,128,128,0,false,pitch);
        gate<<<dim3(24,count),256,0,stream>>>(b);
        timer.end(2,stream);
        project(w("ssm_out",inner,width),b->context,b->y);
    }
    PackedKV* kv(int layer){return (PackedKV*)timeline.ptr+size_t(layer)*spec.max_ctx;}
    // Replay a fixed grid per context range. Positions, causal bounds and
    // four-token pool completion must be read anew at every graph launch.
    GraphSegment gqaGraph[2][3][8][12];
    void attention(int l,int pos,const int* current=nullptr){
        auto rows=kv(l);
        auto cur=(KV*)kvScratch.ptr;
        attentionInput(w("attn_q",width,12288),b->q,pitch,true);
        attentionInput(w("attn_k",width,512),cur->k,kvPitch);
        attentionInput(w("attn_v",width,512),cur->v,kvPitch);
        timer.end(8,stream);
        norm<<<dim3(24,count),256,0,stream>>>(b->q,scale("attn_q_norm",256),b->q,256,512,0,false,pitch);
        norm<<<dim3(2,count),256,0,stream>>>(cur->k,scale("attn_k_norm",256),cur->k,256,256,0,false,kvPitch);
        rotate<<<dim3(24,count),32,0,stream>>>(b->q,512,pos,pitch,1,current);
        rotate<<<dim3(2,count),32,0,stream>>>(cur->k,256,pos,kvPitch,1,current);
        projectAgain(w("indexer.k_proj",width,128),cur->idx,kvPitch);
        packKV<<<dim3(32,count),32,0,stream>>>(cur,current?rows:rows+pos,current);
        int blocks=(pos+count)/4,first=pos/4,added=blocks-first;
        if(current)added=(count+3)/4;
        if(added){
            pooledIndex<<<added,128,0,stream>>>(rows,cur,first,current,count);
            norm<<<dim3(1,added),128,0,stream>>>(cur->idx,scale("indexer.k_norm",128),cur->idx,128,128,0,false,kvPitch);
            rotate<<<dim3(1,added),32,0,stream>>>(cur->idx,128,first*4,kvPitch,4,current);
            commitIndex<<<added,128,0,stream>>>(rows,cur,first,current,count);
        }
        if(blocks>512){
            projectAgain(w("indexer.q_proj",width,512),b->ik);
            norm<<<dim3(4,count),128,0,stream>>>(b->ik,scale("indexer.q_norm",128),b->ik,128,128,0,false,pitch);
            rotate<<<dim3(4,count),32,0,stream>>>(b->ik,128,pos,pitch,1,current);
            if(batch()&&count>=32&&blocks<=2048)tensor->index(b,rows,blocks,count);
            else{
                int bound=current?(blocks<=2048?2048:spec.max_ctx/4):blocks;
                scoreIndex<<<dim3((bound+3)/4,count),128,0,stream>>>(b,rows,blocks,current);
            }
            chooseBlocks<<<count,256,0,stream>>>(b,pos,current);
        }
        if(current||undo||(count<=8&&pos+count>64))decodeKV(b,rows,pos,count,(AttnPart*)splitScratch.ptr,stream,current);
        else if(batch()&&pos+count<=8192)tensor->attention(b,rows,pos,count);
        else{
            packedScores<<<dim3((std::min(2051,pos+count)+3)/4,24,count),128,0,stream>>>(b,rows,pos);
            packedAttend<<<dim3(24,count),256,0,stream>>>(b,rows,pos);
        }
        timer.end(3,stream);
        project(w("attn_output",inner,width),b->context,b->y);
    }
    // These temporaries expire before the vocabulary projection.
    ExpertInputs* inputs(){return (ExpertInputs*)output.ptr;}
    void packInputRows(){
        quantize_q8_1<width><<<dim3(width/256,count),256,0,stream>>>(b->x,pitch,inputs()->x);
    }
    void shared(bool packed=false){
        project(w("ffn_gate_inp_shexp",width),b->x,&b->shared);
        auto g=w("ffn_gate_shexp",width,640),u=w("ffn_up_shexp",width,640);
        auto fused=[](int t){return t==12||t==13||t==14||t==21||t==23;};
        auto d=w("ffn_down_shexp",ffn,width);
        if(packed&&d.type==8&&fused(g.type)&&fused(u.type)){
            projectPacked(g,inputs()->x,b->gate,count,pitch,stream);
            projectPacked(u,inputs()->x,b->up,count,pitch,stream);
            auto scratch=output.ptr+sizeof(ExpertInputs);
            packShared<<<dim3(ffn/128,count),128,0,stream>>>(b,(Activation<ffn>*)scratch);
            projectQ8Rows<ffn>(d,(const Activation<ffn>*)scratch,b->y,count,pitch,stream);
            return;
        }else if(count<=8&&fused(g.type)&&fused(u.type)){
            if(count==1)sharedPair<1><<<ffn/4,128,0,stream>>>(b,g.ptr,g.type,u.ptr,u.type,count);
            else sharedPair<8><<<ffn/4,128,0,stream>>>(b,g.ptr,g.type,u.ptr,u.type,count);
        }
        else{
            projectAgain(g,b->gate);
            projectAgain(u,b->up);
            sharedAct<<<dim3(5,count),128,0,stream>>>(b);
        }
        project(d,b->gate,b->y);
    }
    void expertWave(const ExpertCache<512,10>& c,int size,const Group* groups){
        int g=c.matrix[0].type,d=c.matrix[2].type;
        if(policy==2)packedWave(b,inputs(),groups,size,g,d,stream);
        else scalarWave(b,{},size,count,g,d,stream,groups);
    }
    void resident(int l){
        auto& c=cache[l];
        auto jobs=(Selection*)selection.ptr+l;
        selectResident<<<1,32,0,stream>>>(b,(Address*)address->ptr+512*l,jobs,direct?nullptr:staging->ptr,int(c.part[0]),int(c.bytes),policy,feedback+l);
        timer.end(4,stream);
        if(!direct){
            routedReady.mark(stream);routedReady.block(dma);
            timer.copyMark(dma);
            stageResident<<<dim3(12,10),256,0,dma>>>(jobs,staging->ptr,int(c.bytes));
            timer.copyMark(dma);staged.mark(dma);
        }
        if(policy==2)packInputRows();
        shared(policy==2);
        timer.end(5,stream);
        expertWave(c,10,jobs->local.g);
        timer.end(9,stream);if(!direct)staged.block(stream);timer.end(13,stream);
        expertWave(c,10,jobs->remote.g);
        timer.end(10,stream);
        finishRows<<<10,256,0,stream>>>(b,&jobs->route);
    }
    struct Hybrid {
        QwenCpuMoe pool;
        RamSlab meta{sizeof(UnionPlan),true},input{8*width*4,true},sum{8*width*4,true};
        Arena output{8*width*4};
        Event ready;
        void submit(Work* b,UnionPlan* plan,int n,cudaStream_t s){
            check(cudaMemcpyAsync(meta.ptr,plan,sizeof(UnionPlan),cudaMemcpyDeviceToHost,s));
            check(cudaMemcpy2DAsync(input.ptr,width*4,b->x,sizeof(Work),width*4,n,cudaMemcpyDeviceToHost,s));
            ready.mark(s);
        }
        void join(ExpertCache<512,10>& c,int n,cudaStream_t s){
            ready.await();
            auto plan=(UnionPlan*)meta.ptr;
            QwenCpuMoe::Job jobs[80];
            int k=0;
            for(int r=0;r<n;r++)for(int j=0;j<plan->routes[r].count;j++){
                int id=plan->ids[10*r+j];
                if(id>=0)continue;
                int slot=c.host.loc[~id];
                require(slot>=0,"missing CPU expert");
                auto p=c.ram->ptr+slot*c.bytes;
                jobs[k++]={p,p+c.part[0],p+2*c.part[0],(float*)input.ptr+width*r,r,plan->routes[r].weights[j]};
            }
            pool.compute(jobs,k,c.matrix[0].type,c.matrix[2].type,(float*)sum.ptr,n);
            check(cudaMemcpyAsync(output.ptr,sum.ptr,n*width*4,cudaMemcpyHostToDevice,s));
        }
    };
    std::unique_ptr<Hybrid> hybrid;
    int gpuPct=100;
    GraphSegment unionGraph[3][8][48];
    void verifyExperts(int l,bool split){
        auto& c=cache[l];
        auto plan=(UnionPlan*)combined.ptr;
        auto table=(Address*)address->ptr+512*l;
        unionRoutes<<<count,32,0,stream>>>(b,table,plan,policy,feedback+(count==1?l:8*l),split?gpuPct:100);
        unionGroups<<<1,96,0,stream>>>(plan,table,int(c.part[0]),count,direct?nullptr:staging->ptr,int(c.bytes));
        timer.end(4,stream);
        if(!direct){
            routedReady.mark(stream);routedReady.block(dma);
            timer.copyMark(dma);
            stageUnion<<<16,256,0,dma>>>(plan,int(c.bytes));
            timer.copyMark(dma);
            staged.mark(dma);
        }
        if(split)hybrid->submit(b,plan,count,stream);
        if(policy==2)packInputRows();
        shared(policy==2);
        timer.end(5,stream);
        expertWave(c,10*count,plan->groups);
        timer.end(9,stream);
        if(!direct){
            staged.block(stream);
            timer.end(13,stream);
            expertWave(c,20,plan->cold);
            timer.end(10,stream);
        }
        if(split){
            hybrid->join(c,count,stream);
            finishRows<<<dim3(10,count),256,0,stream>>>(b,plan->routes,plan->ids,(float*)hybrid->output.ptr);
        }else finishRows<<<dim3(10,count),256,0,stream>>>(b,plan->routes);
    }
    void moe(int l,bool prefill){
        bool split=policy&&hybrid&&!prefill&&gpuPct<100;
        if((undo||split)&&address){
            // Cross-stream staging and its join are captured together.
            // The experimental CPU split needs a real host rendezvous.
            return unionGraph[policy][count-1][l].run(stream,!timer.enabled&&!split,[&]{
                verifyExperts(l,split);
            });
        }
        if(!prefill&&address)return expertGraph[policy][l].run(stream,!timer.enabled,[&]{resident(l);});
        auto& c=cache[l];
        auto top=(Candidates*)routeHost.ptr;
        auto routing=(Routing*)(top+chunk);
        auto map=(Pair*)(routing+chunk);
        int limit=prefill?budget:-2;
        bool allowed[512]{};
        int order[512],active=0;
        for(int i=0;i<512;i++){
            int id=ranks[l*512+i];
            if(limit==-2||c.gpu.loc[id]>=0||(c.host.loc[id]>=0&&limit!=0)){
                allowed[id]=true;
                if(c.gpu.loc[id]<0&&limit>0)--limit;
            }
        }
        for(int i=0;i<512;i++)if(allowed[i])order[active++]=i;
        require(active>=10,"prefill tier has fewer than ten resident experts");
        Mask mask{};
        for(int i=0;i<active;i++)mask.bits[order[i]/32]|=1u<<(order[i]%32);
        candidates<<<count,32,0,stream>>>(b,(Candidates*)shortlist.ptr,mask,active<512);
        check(cudaMemcpyAsync(top,shortlist.ptr,count*sizeof(Candidates),cudaMemcpyDeviceToHost,stream));
        ready[0].mark(stream);timer.end(4,stream);
        sharedGraph[l].run(stream,!prefill&&!undo&&!timer.enabled,[&]{shared();});
        timer.end(5,stream);
        double start=timer.enabled?Timer::now():0;
        ready[0].await();
        if(timer.enabled){timer.sync+=Timer::now()-start;start=Timer::now();}
        std::array<std::vector<Pair>,512> groups;
        for(int r=0;r<count;r++){
            auto ids=top[r].ids;
            require(ids[0]>=0,"invalid Qwen top ten");
            auto& route=routing[r];
            float sum=0;
            for(int i=0;i<10;i++)sum+=(route.weights[i]=std::exp(top[r].values[i]-top[r].values[0]));
            require(std::isfinite(sum),"non-finite router");
            float kept=sum;
            int n=10;
            // Never mask a strong cold route during decode. Apply a stricter
            // tail threshold to pinned hits than to actual SSD misses.
            while(policy&&n>1){
                int e=ids[n-1];
                bool cold=c.gpu.loc[e]<0&&c.host.loc[e]<0;
                float mass=cold?(policy==1?.96f:.90f):(policy==1?.995f:.98f);
                if(kept-route.weights[n-1]<sum*mass)break;
                kept-=route.weights[--n];
            }
            // Fast prefill can also trim a weak local tail, retaining at
            // least six choices and 85% of the original top-ten mass.
            if(prefill&&policy==2&&count>=128)
                while(n>6&&kept-route.weights[n-1]>=sum*.85f)kept-=route.weights[--n];
            if(!prefill&&policy==2){
                // Prefer dropping low-mass transfers to dropping local work.
                // Protect the three strongest and at least 85% of Top-10 mass.
                for(int i=n-1;i>=3;i--){
                    if(c.gpu.loc[ids[i]]>=0||kept-route.weights[i]<sum*.85f)continue;
                    kept-=route.weights[i];
                    for(int j=i+1;j<n;j++){ids[j-1]=ids[j];route.weights[j-1]=route.weights[j];}
                    --n;
                }
            }
            route.count=n;
            for(int i=0;i<n;i++){
                route.weights[i]/=kept;
                groups[ids[i]].push_back({r,i});
            }
        }
        if(trace){
            std::ostringstream row;row<<"route "<<l;
            for(auto& v:groups)row<<" "<<v.size();
            std::fprintf(stderr,"%s\n",row.str().c_str());
        }
        int off[512],size=0;
        std::vector<int> device,host,cold;
        for(int i=0;i<512;i++)if(!groups[i].empty()){
            off[i]=size;
            for(auto p:groups[i])map[size++]=p;
            (c.gpu.loc[i]>=0?device:c.host.loc[i]>=0?host:cold).push_back(i);
        }
        if(timer.enabled)timer.sort+=Timer::now()-start;
        timer.active+=size;
        for(auto e:device)timer.local+=int(groups[e].size());
        check(cudaMemcpyAsync(pairs.ptr,map,size*sizeof(Pair),cudaMemcpyHostToDevice,stream));
        check(cudaMemcpyAsync(routes.ptr,routing,count*sizeof(Routing),cudaMemcpyHostToDevice,stream));
        auto sort=[&](std::vector<int>& v){
            std::sort(v.begin(),v.end(),[&](int a,int b){return groups[a].size()>groups[b].size();});
        };
        timer.traffic[0]+=device.size()*c.bytes;
        timer.traffic[1]+=host.size()*c.bytes;
        timer.traffic[2]+=cold.size()*c.bytes;
        sort(device);sort(host);sort(cold);
        int bank=0;
        auto launch=[&](const std::vector<int>& list,bool copy,bool misses,auto overlap){
            for(int i=0;i<int(list.size());){
                Wave jobs{};
                int n=int(groups[list[i]].size());
                bool tc=batch()&&count>8&&n>=8;
                int k=1;
                while(k<10&&(k+1)*n<=10*scratchRows&&i+k<list.size()&&(!tc||groups[list[i+k]].size()>=std::max(8,n*4/5)))k++;
                Byte* ptr[10];
                if(copy){
                    if(misses)check(cudaStreamSynchronize(dma));
                    consumed[bank].block(dma);
                    timer.copyMark(dma);
                    c.fetch(gg,list.data()+i,k,ptr,stats,dma,staging->ptr+bank*10*c.bytes);
                    timer.copyMark(dma);ready[bank].mark(dma);
                    if(!i)overlap();
                    ready[bank].block(stream);
                }
                for(int j=0;j<k;j++){
                    int e=list[i+j];
                    auto p=copy?ptr[j]:c.deviceSlot(c.gpu.loc[e]);
                    jobs.g[j]={p,p+c.part[0],p+c.part[0]+c.part[1],(Pair*)pairs.ptr+off[e],int(groups[e].size())};
                }
                timer.end(6,stream);
                if(tc&&policy)tensor->experts<__half>(b,jobs,k,n,c.matrix[0].type,c.matrix[2].type);
                else if(tc)tensor->experts(b,jobs,k,n,c.matrix[0].type,c.matrix[2].type);
                else scalarWave(b,jobs,k,n,c.matrix[0].type,c.matrix[2].type,stream);
                timer.end(copy?10:9,stream);
                if(copy){consumed[bank].mark(stream);bank^=1;}
                i+=k;
            }
        };
        auto idle=[]{};
        auto gpu=[&]{launch(device,false,false,idle);};
        // A different expert residency used to change the GEMM batch
        // dimensions and hence cuBLAS reduction order on fresh prefills.
        // Keep identical wave membership across cache promotions in exact
        // mode. fetch returns a device pointer directly for a local hit.
        if(!policy&&batch()&&count>8){
            std::vector<int> canonical;
            for(int e=0;e<512;e++)if(!groups[e].empty())canonical.push_back(e);
            sort(canonical);
            launch(canonical,true,!cold.empty(),idle);
        }else{
            if(host.empty())gpu();
            else launch(host,true,false,gpu);
            launch(cold,true,true,idle);
        }
        if(!cold.empty())check(cudaStreamSynchronize(dma));
        finishRows<<<dim3(10,count),256,0,stream>>>(b,(Routing*)routes.ptr);
    }
    GraphSegment stackGraph[3][3][8];
    void run(const int* x,int n,float* logits,bool prefill=false,int* choices=nullptr){
        require(!pendingRows,"commit outstanding Qwen verification first");
        undo=choices&&n>1?recurrent:0;
        require(n>=1&&n<=chunk&&tokens.size()+n<=spec.max_ctx,"invalid Qwen context");
        for(int i=0;i<n;i++)require(x[i]>=0&&x[i]<spec.vocab_size,"invalid token");
        count=n;
        if(tensor)tensor->halfAccum=prefill&&n>=128;
        stream=prefill?nullptr:compute.s;
        reserveKV(tokens.size()+n);
        publish();
        // Intermediate chunks have no reusable last-token checkpoint.
        save=prefill?(logits?(float*)checkpoint.ptr:nullptr):undo?snapshots():nullptr;
        prefix.clear();
        auto e=w("token_embd",width,248320,21);
        timer.used=0;timer.ci=0;timer.end(0,stream);
        check(cudaMemcpyAsync(inputIds.ptr,x,n*4,cudaMemcpyHostToDevice,stream));
        startRows<<<dim3(10,n),256,0,stream>>>(b,e.ptr,int(e.bytes/e.out),(int*)inputIds.ptr,int(tokens.size()));
        auto layer=[&](int l,bool fused){
            prefix="blk."+std::to_string(l)+".";
            if(l==0)timer.end(0,stream);
            if(l%4==3){
                int pos=int(tokens.size()),blocks=(pos+n)/4;
                bool replay=!prefill&&!timer.enabled;
                gqaGraph[policy==2][blocks<=512?0:blocks<=2048?1:2][replay?n-1:0][l/4].run(stream,replay&&!fused,[&]{
                    mixStreams("hc_attn_");
                    timer.end(11,stream);attention(l/4,pos,replay?&b->position:nullptr);
                });
            }
            attnGraph[policy==2][prefill?0:n-1][l].run(stream,!fused&&!prefill&&!timer.enabled,[&]{
                if(l%4!=3){mixStreams("hc_attn_");timer.end(11,stream);linear(l-l/4);}
                timer.end(8,stream);
                inject<<<dim3(40,n),256,0,stream>>>(b);
                mixStreams("hc_ffn_");
                timer.end(11,stream);
                project(w("ffn_gate_inp",width,512),b->x,b->router);
            });
            timer.end(4,stream);
            if(fused){
                if(undo)verifyExperts(l,false);
                else resident(l);
            }else moe(l,prefill);
            timer.end(6,stream);
        };
        // PLE needs a host lookup after embedding. Keep its upload
        // outside capture. Only the context bucket changes the GQA grid.
        layer(0,false);
        prefix="blk.1.";
        ple(x);timer.end(1,stream);
        bool fuse=address&&!prefill&&!timer.enabled&&gpuPct==100;
        int blocks=int(tokens.size()+n)/4;
        stackGraph[policy][blocks<=512?0:blocks<=2048?1:2][fuse?n-1:0].run(stream,fuse,[&]{
            for(int l=1;l<48;l++)layer(l,fuse);
        });
        if(choices){
            prefix.clear();
            mixStreams("output_hc_",true);
            project(w("output",width,248320),b->x,(float*)output.ptr,spec.vocab_size);
            Winner host[8];
            auto tmp=(Winner*)best.ptr;
            winners((float*)output.ptr,spec.vocab_size,n,tmp,tmp+8192,stream);
            timer.end(7,stream);
            check(cudaMemcpyAsync(host,tmp+8192,n*sizeof(Winner),cudaMemcpyDeviceToHost,stream));
            if(logits)check(cudaMemcpyAsync(logits,output.ptr,4*n*spec.vocab_size,cudaMemcpyDeviceToHost,stream));
            check(cudaStreamSynchronize(stream));
            for(int i=0;i<n;i++){
                require(host[i].id>=0&&std::isfinite(host[i].sum)&&std::isfinite(host[i].peak),"nonfinite verification");
                choices[i]=host[i].id;
            }
        }else if(logits){
            prefix.clear();count=1;b+=n-1;
            try{
                mixStreams("output_hc_",true);
                project(w("output",width,248320),b->x,(float*)output.ptr);
            }catch(...){b-=n-1;throw;}
            b-=n-1;timer.end(7,stream);
            check(cudaStreamSynchronize(stream));
            check(cudaMemcpy(logits,output.ptr,4*spec.vocab_size,cudaMemcpyDeviceToHost));
            for(int i=0;i<spec.vocab_size;i++)require(std::isfinite(logits[i]),"non-finite logits");
        }else check(cudaDeviceSynchronize());
        count=n;
        if(!prefill&&address)observe();
        if(!choices)adapt(prefill,n);
        if(!prefill){routedHits+=timer.local;routedCount+=timer.active;}
        if(!choices&&mtp){
            mtp->remember(b,(int*)inputIds.ptr,n,(KV*)kvScratch.ptr,prefill&&tcMode?tensor.get():nullptr,stream);
            check(cudaStreamSynchronize(stream));
        }
        timer.report(n);timer.local=timer.active=0;
        if(choices){pendingRows=n;std::copy_n(x,n,proposal);return;}
        tokens.insert(tokens.end(),x,x+n);stats.tokens+=n;stats.disk_bytes=gg.readBytes;stats.kv_bytes=kv_size();
        if(prefill)saved=save?int(tokens.size())-1:-1;
    }
    int proposal[8]{};
    int commit(int n){
        require(n>=1&&n<=pendingRows,"invalid accepted Qwen prefix");
        if(n<pendingRows)check(cudaMemcpyAsync(mem,snapshots()+(n-1)*recurrent,4*recurrent,cudaMemcpyDeviceToDevice,stream));
        if(mtp)mtp->remember(b,(int*)inputIds.ptr,n,(KV*)kvScratch.ptr,nullptr,stream);
        check(cudaStreamSynchronize(stream));
        // Feedback is indexed by the original verify width even when
        // only a single row survives. Rejected routes never train the cache.
        adapt(false,n);
        tokens.insert(tokens.end(),proposal,proposal+n);
        stats.tokens+=n;stats.disk_bytes=gg.readBytes;stats.kv_bytes=kv_size();
        pendingRows=undo=0;
        return 0;
    }
    ~arch_qwen_moe(){cudaStreamSynchronize(promotionDma);cudaStreamSynchronize(dma);cudaStreamSynchronize(compute);}
    int reset() override{
        tokens.clear();saved=-1;pendingRows=undo=0;if(mtp)mtp->reset();stats.kv_bytes=kv_size();check(cudaMemset(mem,0,4*recurrent));
        check(cudaStreamSynchronize(nullptr));return 0;
    }
    int prepare_prefix(const int* x,int n) override{
        int common=0;
        while(common<n-1&&common<tokens.size()&&tokens[common]==x[common])common++;
        if(common==tokens.size())return common;
        if(saved>0&&saved<=common){
            check(cudaMemcpy(mem,checkpoint.ptr,4*recurrent,cudaMemcpyDeviceToDevice));
            check(cudaStreamSynchronize(nullptr));
            if(mtp)mtp->reset();
            tokens.resize(saved);return saved;
        }
        return reset();
    }
    int eval(const int* x,int n,float* y) override{require(n==1,"single token expected");run(x,1,y);return 0;}
    int step(int x,TwinResult*) override{run(&x,1,nullptr);return -2;}
    int prefill(const int* x,int n,float* y,TwinResult*,uint64_t*) override{
        require(tokens.size()+n<=spec.max_ctx,"invalid Qwen suffix");
        while(n>chunk){run(x,chunk,nullptr,true);x+=chunk;n-=chunk;}
        run(x,n,y,true);return int(std::max_element(y,y+spec.vocab_size)-y);
    }
    int finish_turn() override{return int(tokens.size());}
    int set_policy(int p,int cap,int tc) override{
        require(p>=0&&p<3&&cap>=-2&&cap<=512&&(p||cap==-2),"invalid Qwen policy");
        require(cap==-2||warm,"Qwen masked prefill requires prewarming");
        if(tc&&!tensor)tensor.reset(new Tensor);
        // Leave GPU-only scheduling free of per-layer CPU barriers.
        wchar_t value[32];
        DWORD size=GetEnvironmentVariableW(L"TC_QWEN_PCIE_FRAC",value,32);
        gpuPct=100;
        if(p&&size){
            require(size<32,"invalid PCIe fraction");
            wchar_t* end=nullptr;
            double f=std::wcstod(value,&end);
            require(end!=value&&!*end&&f>=0&&f<=1,"invalid PCIe fraction");
            gpuPct=int(f*100+.5);
            if(gpuPct<100&&address&&!hybrid)hybrid.reset(new Hybrid);
        }
        if(tensor)tensor->compact=p==2;
        policy=p;budget=cap;tcMode=tc!=0;return 0;
    }
    size_t sizeFor(size_t n){return 24+4*n+4*recurrent+12*n*sizeof(PackedKV);}
    size_t kv_size() override{return sizeFor(tokens.size());}
    int transfer(Byte* buf,size_t len,bool load){
        require(buf&&len>=24,"short KV buffer");
        int n=int(tokens.size());
        int hdr[]={0x544c4151,1,0x51574e35,spec.max_ctx,n,n};
        if(load){
            std::memcpy(hdr,buf,24);n=hdr[4];
            require(hdr[0]==0x544c4151&&hdr[1]==1&&hdr[2]==0x51574e35&&hdr[3]==spec.max_ctx&&
                    n>0&&n<=spec.max_ctx&&hdr[5]==n&&sizeFor(n)==len,"invalid Qwen KV");
            if(mtp)mtp->reset();
            reserveKV(n);
            tokens.resize(n);stats.kv_bytes=kv_size();saved=-1;std::memcpy(tokens.data(),buf+24,4*n);
            for(int t:tokens)require(t>=0&&t<spec.vocab_size,"invalid KV token");
        }else{
            require(len>=kv_size(),"small KV buffer");
            std::memcpy(buf,hdr,24);std::memcpy(buf+24,tokens.data(),4*n);
        }
        buf+=24+4*n;
        auto copy=[&](void* p,size_t bytes){
            if(load)check(cudaMemcpy(p,buf,bytes,cudaMemcpyHostToDevice));
            else check(cudaMemcpy(buf,p,bytes,cudaMemcpyDeviceToHost));
            buf+=bytes;
        };
        copy(mem,4*recurrent);
        for(int l=0;l<12;l++)copy(kv(l),n*sizeof(PackedKV));
        if(load)check(cudaStreamSynchronize(nullptr));
        return 0;
    }
    int kv_export(void* p,size_t n) override{return transfer((Byte*)p,n,false);}
    int kv_import(const void* p,size_t n) override{return transfer((Byte*)p,n,true);}
};
}
