#pragma once
#include "async_disk.hpp"
#include "expert_cache.hpp"
namespace tc {
using Tier=ExpertTier<N>;
struct Striped {
    static constexpr int maxDrives=4;
    int count=2;
    struct Layer {
        Byte* device=nullptr;
        uint64_t start[maxDrives]{},part[maxDrives]{},base[maxDrives]{},bytes=0,offset[3]{};
        Tier entries,host;
        std::unique_ptr<RamSlab> ram,overflow;
        size_t first=0;
        bool seen[N]{};
        int priority[N]{};
        Byte* cpuPtr(size_t i){
            return i<first?ram->ptr+i*bytes:overflow->ptr+(i-first)*bytes;
        }
        bool pageable(Byte* src)const{
            return ram&&(!ram->pinned||(overflow&&uintptr_t(src)-uintptr_t(overflow->ptr)<(host.size()-first)*bytes));
        }
        void begin(){entries.begin();host.begin();}
    } layers[L];
    std::unique_ptr<Arena> stage;
    AsyncDisk disks[maxDrives];
    bool pending()const{
        for(int i=0;i<count;i++)if(disks[i].active)return true;
        return false;
    }
    void enqueue(Layer& r,int id,int lane,Byte* dst){
        for(int k=0;k<count;k++)disks[k].enqueue(lane,r.start[k]+id*r.part[k],
            DWORD(r.part[k]),dst+r.base[k]);
    }
    Byte* incoming[U]{},*destination[U]{};
    // A queued miss is still cold even before a drive has issued ReadFile.
    bool needsRead[U]{};
    bool offload[K]{};
    int width=B,bypassed=0;
    Byte* streaming=nullptr;
    Byte* extraSlots=nullptr;
    int extraCount=0;
    uint64_t bypasses=0;
    ~Striped(){if(streaming)std::fprintf(stderr,"admission_bypasses=%llu\n",bypasses);}
    explicit Striped(Index& idx,Pool& gpu){
        size_t reserve=4*L;
        require(gpu.slots.size()>reserve,"stripe mode needs a larger cache");
        gpu.compact=true;
        for(auto& router:idx.router)gpu.rowBytes=std::max<size_t>(gpu.rowBytes,3*unit+router.bytes);
        size_t core=L*gpu.rowBytes;
        size_t ring=0;
        if(GetEnvironmentVariableW(L"TC_ADMISSION",nullptr,0)){
            // A single scratch ring is safe across layers because selected.await
            // drains the previous layer before reserveSlot can run again.
            ring=K*12*MiB;
            streaming=gpu.data.ptr+core;
        }
        char prefill[8]{};
        auto len=GetEnvironmentVariableA("TC_PREFILL",prefill,sizeof prefill);
        bool wide=len==1&&prefill[0]=='8';
        if(wide||GetEnvironmentVariableW(L"TC_SPARK_TWO",nullptr,0)){
            // Reuse across layers only after the next router barrier.
            extraSlots=gpu.data.ptr+core+ring;
            extraCount=12;
            ring+=extraCount*12*MiB;
        }
        require(gpu.slots.size()*unit>core+ring,"insufficient cache");
        size_t base=core+ring;
        uint64_t slice=(gpu.slots.size()*unit-base)/L/4096*4096;
        uint64_t total[maxDrives]{},largest=0;
        char option[32]{};
        auto opt=[&](const char* key,unsigned fallback){
            DWORD n=GetEnvironmentVariableA(key,option,sizeof option);
            require(n<sizeof option,"bad cache setting");
            return n?unsigned(std::stoul(option)):fallback;
        };
        unsigned share=opt("TC_STRIPE_A_PERCENT",50),mb=opt("TC_RAM_MIB",0);
        count=opt("TC_STRIPE_COUNT",2);
        require(count>=1&&count<=maxDrives&&mb<=45056,"bad stripe count or cache size");
        unsigned cumulative[maxDrives]{},sum=0;
        for(int i=0;i<count;i++){
            auto key="TC_STRIPE_PCT_"+std::to_string(i);
            auto pct=opt(key.c_str(),count==1?100:i?100-share:share);
            require(pct>0&&pct<=100,"invalid stripe share");
            cumulative[i]=sum+=pct;
        }
        require(sum==100,"stripe percentages must sum to 100");
        bool aging=opt("TC_LFU",1)!=0;
        for(int l=0;l<L;l++){
            auto& r=layers[l];
            uint64_t len=0;
            for(int k=0;k<3;k++){
                r.offset[k]=len;
                len+=((idx.expert[l][k].bytes+255)/256)*256+8192;
            }
            r.bytes=((len+8191)/8192)*8192;
            largest=std::max(largest,r.bytes);
            uint64_t previous=0;
            for(int i=0;i<count;i++){
                auto end=(r.bytes/4096*cumulative[i]+50)/100*4096;
                require(end>previous,"empty stripe");
                r.base[i]=previous;r.part[i]=end-previous;
                r.start[i]=total[i];total[i]+=N*r.part[i];
                previous=end;
            }
            r.device=gpu.data.ptr+base+l*slice;
            r.entries.aging=r.host.aging=aging;
            r.entries.slots.resize(std::min<uint64_t>(N,slice/r.bytes));
            require(r.entries.size()>=K,"stripe cache too small");
        }
        // An IQ2_XS layer can use larger blocks than its neighbours.
        // Keep equal byte slices when possible. If a full window would
        // overflow, redistribute by slot count instead of losing routes.
        uint64_t cycle=0,availableBytes=slice*L;
        bool shortLayer=false;
        for(auto& r:layers){cycle+=r.bytes;shortLayer|=r.entries.size()<U;}
        if(shortLayer){
            auto ptr=gpu.data.ptr+base;
            size_t slots=std::min<uint64_t>(N,availableBytes/cycle);
            // Distribute the remainder by cumulative byte budget.
            // This depends only on tensor sizes, never on observed routes.
            uint64_t remainder=availableBytes-slots*cycle,credit=0;
            for(auto& r:layers){
                credit+=remainder;
                size_t count=slots;
                if(credit>=L*r.bytes&&slots<N){
                    ++count;credit-=L*r.bytes;
                }
                r.device=ptr;ptr+=count*r.bytes;
                r.entries.slots.resize(count);
            }
            size_t routed=0;
            for(auto& r:layers)routed+=r.entries.size();
            std::fprintf(stderr,"gpu_expert_slots=%zu unused_mib=%zu\n",routed,size_t(credit/L/MiB));
            width=std::min(B,int((slots+extraCount)/K));
        }
        stage=std::make_unique<Arena>(U*largest+4096,true);
        for(int i=0;i<count;i++){
            auto key=L"TC_STRIPE_"+std::to_wstring(i);
            wchar_t path[2048]{};
            DWORD n=GetEnvironmentVariableW(key.c_str(),path,2048);
            require(n&&n<2048,"missing or invalid stripe path");
            disks[i].open(path,total[i]);
        }
        gpu.slots.resize(reserve);
        MEMORYSTATUSEX m{};m.dwLength=sizeof m;
        constexpr size_t margin=4096*MiB;
        require(GlobalMemoryStatusEx(&m),"RAM query failed");
        auto available=std::min(m.ullAvailPhys,m.ullAvailPageFile);
        unsigned extra=opt("TC_PAGE_MIB",0);
        require(extra<=10240,"pageable cache budget");
        size_t budget=std::min<size_t>((mb+extra)*MiB,available>margin?available-margin:0);
        if(streaming||extraSlots)require(largest<=12*MiB,"expert too large for bypass ring");
        size_t allocated=0,pinned=0;
        bool tryPin=true;
        for(auto& r:layers){
            size_t count=std::min<size_t>(N,budget/L/r.bytes);
            if(count<K)break;
            size_t bytes=count*r.bytes;
            require(GlobalMemoryStatusEx(&m),"RAM query failed");
            if(std::min(m.ullAvailPhys,m.ullAvailPageFile)<margin+bytes)break;
            // WDDM pinning can also consume commit. Keep the remainder
            // pageable when there is only enough commit for the backing store.
            if(m.ullAvailPageFile<margin+budget-allocated+bytes)tryPin=false;
            r.first=std::min(count,mb*MiB/L/r.bytes);
            r.ram=std::make_unique<RamSlab>(r.first*r.bytes,tryPin);
            tryPin=r.ram->pinned;
            if(count>r.first)r.overflow=std::make_unique<RamSlab>((count-r.first)*r.bytes,false);
            r.host.slots.resize(count);
            width=std::min(width,int(count/K));
            allocated+=bytes;
            if(tryPin)pinned+=r.first*r.bytes;
        }
        std::fprintf(stderr,"ram_actual_mib=%zu pinned_mib=%zu policy=%s stripe_a_pct=%u\n",
                     allocated/MiB,pinned/MiB,aging?"lfu":"lru",cumulative[0]);
    }
    Byte* buffer(){return (Byte*)((uintptr_t(stage->ptr)+4095)&~uintptr_t(4095));}
    Byte* reserveSlot(Layer& r,int id,int lane,uint64_t epoch,TwinResult& result,int extra=-1){
        // Remember one previous miss. Once full, protect the resident set
        // against one-offs. A second miss admits the expert normally.
        bool bypass=streaming&&bypassed<K&&!r.seen[id]&&r.entries.slots.back().id>=0;
        r.seen[id]=bypass;
        Byte* target;
        if(extra>=0){
            require(extra<extraCount,"unavailable verification slot");
            target=extraSlots+extra*12*MiB;
        }else if(bypass){target=streaming+(bypassed++)*12*MiB;++bypasses;}
        else target=r.device+r.entries.put(id,epoch,&result)*r.bytes;
        needsRead[lane]=!incoming[lane];
        if(needsRead[lane]){
            result.reads+=3;result.disk_bytes+=r.bytes;
            auto dst=r.host.empty()?buffer()+lane*r.bytes:r.cpuPtr(r.host.put(id,epoch));
            incoming[lane]=dst;
            enqueue(r,id,lane,dst);
        }
        destination[lane]=target;
        return target;
    }
    // Select on the pre-eviction snapshot. The router selects with correction
    // bias but combines with unbiased weights, so protect both leaders.
    struct Policy {
        int floor=K,cap=K;
        float tau=1,ram=1;
        Policy(){
            auto read=[](const char* name,float fallback){
                char buf[32]{};
                auto n=GetEnvironmentVariableA(name,buf,sizeof buf);
                require(n<sizeof buf,"bad dynamic option");
                return n?std::stof(buf):fallback;
            };
            floor=int(read("TC_DYN_K",K));
            cap=int(read("TC_DYN_MAX_MISS",K));
            tau=read("TC_DYN_TAU",0);
            ram=read("TC_DYN_RAM_TAU",tau);
            require(floor>=1&&floor<=K&&cap>=0&&cap<=K&&tau>=0&&ram>=tau&&ram<=1,"bad routing policy");
        }
        void select(const Layer& layer,Route* routes,int count)const{
            bool selected[N]{};
            for(int j=0;j<count;j++){
                auto& r=routes[j];
                int rank[K]{};
                for(int i=0;i<K;i++){
                    require(r.id[i]>=0&&r.id[i]<N&&std::isfinite(r.w[i])&&r.w[i]>=0,"bad dynamic route");
                    int a=i;
                    while(a&&r.w[rank[a-1]]<r.w[i]){rank[a]=rank[a-1];--a;}
                    rank[a]=i;
                }
                float mass=0;
                int cold=0;
                for(int i=0;i<K;i++){
                    int e=rank[i],id=r.id[e];
                    bool hot=layer.entries.loc[id]>=0,host=layer.host.loc[id]>=0;
                    if(i<floor||e==0||hot||(mass<1.5f*(host?ram:tau)&&(host||cold<cap))){
                        selected[id]=true;
                        mass+=r.w[e];
                        cold+=!hot&&!host;
                    }
                }
            }
            for(int j=0;j<count;j++){
                auto& r=routes[j];
                float sum=0;bool dropped=false;
                for(int i=0;i<K;i++){
                    if(selected[r.id[i]])sum+=r.w[i];
                    else{r.w[i]=0;dropped=true;}
                }
                require(sum>0,"empty dynamic route");
                if(dropped)for(float& w:r.w)w*=1.5f/sum;
            }
        }
    } policy;
    void prepare(int l,const int* ids,Jobs& j,uint64_t epoch,TwinResult& result,bool* miss,int limit){
        auto& r=layers[l];r.begin();bypassed=0;
        std::fill_n(offload,K,false);
        for(int e=0;e<K;e++){
            incoming[e]=nullptr;
            if(policy.floor<K&&!result.weight[e])continue;
            int i=r.entries.touch(ids[e],epoch);
            int h=r.host.touch(ids[e],epoch);
            if(i<0){
                miss[e]=true;
                if(h>=0){incoming[e]=r.cpuPtr(h);result.ram_hits+=3;}

            }else{
                result.vram_hits+=3;
                for(int k=0;k<3;k++)j.p[e][k]=r.device+i*r.bytes+r.offset[k];
            }
        }
        // Prefer low-frequency RAM hits. Bypass GPU admission entirely.
        while(limit-->0){
            int best=-1;
            for(int e=0;e<K;e++)if(incoming[e]&&!offload[e]&&
                (best<0||r.host.freq[ids[e]]<r.host.freq[ids[best]]))best=e;
            if(best<0)break;
            offload[best]=true;
        }
        for(int e=0;e<K;e++)if(miss[e]&&!offload[e]){
            auto dst=reserveSlot(r,ids[e],e,epoch,result);
            for(int k=0;k<3;k++)j.p[e][k]=dst+r.offset[k];
        }
    }
    // At most 3 requests per drive are in flight. A lane can retire
    // in either order. wait() also starts the next queued request.
    template<class Complete>
    void drain(int l,int lanes,cudaStream_t stream,Profile& profile,Complete complete){
        unsigned pieces[U]{};
        auto& r=layers[l];
        while(pending()){
            HANDLE events[maxDrives*AsyncDisk::depth];
            int ids[maxDrives*AsyncDisk::depth],n=0;
            for(int e=0;e<lanes;e++)for(int k=0;k<count;k++)if(disks[k].pending[e]){
                ids[n]=e*maxDrives+k;
                events[n++]=disks[k].requests[e].hEvent;
            }
            auto start=Profile::Clock::now();
            auto i=WaitForMultipleObjects(n,events,FALSE,INFINITE)-WAIT_OBJECT_0;
            require(i<DWORD(n),"stripe wait failed");
            int e=ids[i]/maxDrives,k=ids[i]%maxDrives;
            disks[k].wait(e,DWORD(r.part[k]));
            if(profile.row)profile.waits+=std::chrono::duration<double,std::milli>(Profile::Clock::now()-start).count();
            sendPart(l,e,stream,r.base[k],r.part[k]);
            if(++pieces[e]==count)complete(e);
        }
    }
    void sendPart(int l,int e,cudaStream_t stream,size_t offset,size_t bytes){
        auto& r=layers[l];
        auto ptr=incoming[e]+offset;
        if(r.pageable(incoming[e])){
            auto tmp=buffer()+r.bytes*e+offset;
            if(tmp!=ptr)std::memcpy(tmp,ptr,bytes);
            ptr=tmp;
        }
        check(cudaMemcpyAsync(destination[e]+offset,ptr,bytes,cudaMemcpyHostToDevice,stream));
    }
};
}
