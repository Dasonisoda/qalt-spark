#pragma once
// Preserve only the residual and FFN mix across attention tiles. All large
// attention temporaries and vocabulary logits stay in the original B states.
namespace tc {
struct Residual {float h[4*D]; Mix mix;};
// Keep only the prompt tail used by the draft, in tap_mean order.
constexpr int DraftTail=64;
__global__ void promptTap(const Residual* r,float* dst){
    int i=blockIdx.x*256+threadIdx.x;
    auto h=r[blockIdx.y].h;
    dst[blockIdx.y*2*D+i]=.25f*(h[i]+h[i+D]+h[i+2*D]+h[i+3*D]);
}
template<bool save>
__global__ void moveRows(State* d,Residual* r,Work* rows,const Work* tile,bool capture=false){
    int k=blockIdx.y,i=blockIdx.x*256+threadIdx.x;
    if constexpr(save){
        ((float4*)r[k].h)[i]=((float4*)d[k].h)[i];
        if(!i)r[k].mix=d[k].b;
        if(rows)rows[k].x[i]=tile[k].x[i];
        if(capture)rows[k].in[i]=d[k].x[i];
    }else{
        ((float4*)d[k].h)[i]=((float4*)r[k].h)[i];
        if(!i)d[k].b=r[k].mix;
    }
}
__global__ void finishRows(Residual* r,Work* w,const Route* routes,bool capture){
    int k=blockIdx.y,i=blockIdx.x*256+threadIdx.x;
    auto& mix=r[k].mix;
    auto& p=w[k].parts;
    float y=p[K*D+i];
    for(int e=0;e<K;e++)if(routes[k].w[e]>0)y=fmaf(p[e*D+i],routes[k].w[e],y);
    if(capture)w[k].sum[i]=y;
    float z[4];
    for(int a=0;a<4;a++)z[a]=r[k].h[a*D+i];
    for(int a=0;a<4;a++){
        float v=mix.post[a]*y;
        for(int j=0;j<4;j++)v+=z[j]*mix.comb[j*4+a];
        r[k].h[a*D+i]=v;
    }
}

// Wait for all pieces before publishing a host slot. Each drive refills
// its own QD3 as soon as a piece completes, independent of the other drive.
template<class Done>
void readPairs(Striped& pool,int n,Done done){
    int pieces[U]{};
    while(pool.pending()){
        auto [k,i]=AsyncDisk::wait_any(pool.disks,pool.count,n);
        auto& disk=pool.disks[k];
        disk.wait(i,disk.queue[i].bytes);
        if(++pieces[i]==pool.count)done(i);
    }
}
inline void queuePair(Striped& pool,Striped::Layer& layer,int id,int i,Byte* ptr){
    pool.enqueue(layer,id,i,ptr);
}

inline void prewarm(Twin& t,const std::filesystem::path& path){
    auto start=Profile::Clock::now();
    std::ifstream file(path,std::ios::binary);
    unsigned char header[36];
    constexpr unsigned char expected[]={'H','O','T','1',
        0x45,0x0e,0x06,0x6b,0x93,0xee,0x55,0x70,0xe6,0xf2,0x97,0x45,0x0c,0xdd,0xff,0x2b,
        0xe6,0xc8,0x6d,0x31,0xfe,0x3b,0x09,0x22,0xa4,0xd2,0x3d,0x03,0xdc,0xce,0xe0,0x20};
    std::vector<uint16_t> order(L*N);
    file.read((char*)header,sizeof header);
    file.read((char*)order.data(),order.size()*2);
    require(file&&file.peek()==EOF&&!memcmp(expected,header,sizeof header),"invalid general manifest");
    std::vector<bool> seen(L*N);
    for(int x:order){require(x<L*N&&!seen[x],"invalid manifest rank");seen[x]=true;}
    auto& pool=*t.stripe;
    auto epoch=++t.epoch;
    // Disjoint tiers extend the resident set. The per-layer quotas are
    // bounded by the actual allocation, including machines with less RAM.
    const bool fill=qalt_os::env_has("TC_FILL_CACHE");
    int nh=0,ng=0,h[L]{},g[L]{};
    size_t hostBytes=0,deviceBytes=0;
    struct Load {Byte *src,*dst; size_t bytes;};
    Load loads[U]{};
    size_t stride=0;
    for(auto& layer:pool.layers)stride=std::max<size_t>(stride,layer.bytes);
    int used=0;
    auto flush=[&](){
        readPairs(pool,used,[&](int i){
            auto job=loads[i];
            if(job.dst)check(cudaMemcpyAsync(job.dst,job.src,job.bytes,cudaMemcpyHostToDevice,t.transfer));
        });
        check(cudaStreamSynchronize(t.transfer));
        used=0;
    };
    int rank=0;
    for(int x:order){
        int l=x/N,id=x%N;
        auto& layer=pool.layers[l];
        layer.priority[id]=rank++;
        Byte *src,*dst=nullptr;
        if((fill||ng<1700)&&g[l]<int(layer.entries.size())){
            dst=layer.device+layer.entries.put(id,epoch)*layer.bytes;
            src=pool.buffer()+used*stride;
            ++ng;++g[l];deviceBytes+=layer.bytes;
        }else if((fill||nh<4400)&&h[l]<int(layer.host.size())&&hostBytes+layer.bytes<=42*1024*MiB){
            src=layer.cpuPtr(layer.host.put(id,epoch));
            ++nh;++h[l];hostBytes+=layer.bytes;
        }else continue;
        loads[used]={src,dst,layer.bytes};
        queuePair(pool,layer,id,used,src);
        if(++used==U)flush();
    }
    flush();
    if(qalt_os::env_has("TC_TENSOR_PREFILL")){
        // Warm the fixed shared/router pool too. Do not charge the first
        // user prompt for a one-time shared weight transfer.
        for(int l=0;l<L;l++){
            TwinResult row{};
            t.loadRouter(l,row);
            for(int a=0;a<3;a++)t.load(t.index.matrix(l,N,a),row);
        }
        check(cudaStreamSynchronize(t.transfer));
    }
    std::fprintf(stderr,"prewarm_s=%.6f host_experts=%d host_bytes=%zu gpu_experts=%d gpu_bytes=%zu\n",
        std::chrono::duration<double>(Profile::Clock::now()-start).count(),nh,hostBytes,ng,deviceBytes);
}

// Compute-stream partition. Wait includes submission gaps. DMA is timed
// separately since it overlaps compute. Recycle markers at layer barriers.
struct PrefillTimes {
    enum Stage {Embed,Dense,Attn,Shared,Expert,Wait,Head,Count};
    bool enabled=qalt_os::env_has("TC_PREFILL_PROFILE");
    struct Stamp {cudaEvent_t e; Stage stage;};
    std::vector<Stamp> stamps;
    size_t used=0;
    double total[Count]{},gemm=0,dma=0;
    std::vector<cudaEvent_t> transfers;
    size_t copies=0;
    void transfer(cudaStream_t s){
        if(!enabled)return;
        if(copies==transfers.size()){cudaEvent_t e;check(cudaEventCreate(&e));transfers.push_back(e);}
        check(cudaEventRecord(transfers[copies++],s));
    }
    std::vector<cudaEvent_t> ops;
    size_t next=0;
    void startGemm(cudaStream_t s){
        if(!enabled)return;
        if(next==ops.size()){cudaEvent_t e;check(cudaEventCreate(&e));ops.push_back(e);}
        check(cudaEventRecord(ops[next++],s));
    }
    void stopGemm(cudaStream_t s){startGemm(s);}
    ~PrefillTimes(){for(auto e:transfers)cudaEventDestroy(e);for(auto e:ops)cudaEventDestroy(e);for(auto a:stamps)cudaEventDestroy(a.e);}
    void mark(cudaStream_t s,Stage stage){
        if(!enabled)return;
        if(used==stamps.size()){
            cudaEvent_t e;check(cudaEventCreate(&e));stamps.push_back({e,stage});
        }
        auto& a=stamps[used++];a.stage=stage;check(cudaEventRecord(a.e,s));
    }
    void flush(cudaStream_t s,bool last=false){
        if(!used)return;
        check(cudaEventSynchronize(stamps[used-1].e));
        for(size_t i=1;i<used;i++){
            float ms;check(cudaEventElapsedTime(&ms,stamps[i-1].e,stamps[i].e));
            total[stamps[i].stage]+=ms;
        }
        for(size_t i=0;i<next;i+=2){
            float ms;check(cudaEventElapsedTime(&ms,ops[i],ops[i+1]));gemm+=ms;
        }
        for(size_t i=0;i<copies;i+=2){
            float ms;check(cudaEventElapsedTime(&ms,transfers[i],transfers[i+1]));dma+=ms;
        }
        copies=next=used=0;
        if(last){
            std::fprintf(stderr,"prefill_ms embed=%.4f dense=%.4f attn=%.4f shared=%.4f expert=%.4f wait=%.4f head=%.4f gemm=%.4f dma=%.4f\n",
                total[0],total[1],total[2],total[3],total[4],total[5],total[6],gemm,dma);gemm=dma=0;
            std::fill_n(total,Count,0.);
        }else mark(s,Wait);
    }
};
}
#include "tensor_prefill.cuh"
namespace tc {
struct LayerPrefill {
    PrefillTimes times;
    static constexpr int lanes=8, wave=U/2;
    bool tensor=qalt_os::env_has("TC_TENSOR_PREFILL");
    int capacity=tensor?CHUNK:256;
    int cap=-1;
    std::unique_ptr<TensorPrefill> tc;
    Arena state{capacity*sizeof(Residual)},work{capacity*sizeof(Work)},routes{CHUNK*sizeof(Route)+N};
    Arena host{CHUNK*sizeof(Route)+N,true},eg{2*CHUNK*sizeof(State::eg),true};
    Residual* r=(Residual*)state.ptr;
    Work* w=(Work*)work.ptr;
    Route *packed=(Route*)routes.ptr,*reply=(Route*)host.ptr;
    std::unique_ptr<Arena> scratch;
    Byte* ring;
    Event consumed[lanes],stageFree[2];
    bool zero=qalt_os::env_has("TC_PREFILL_ZERO_SSD");
    explicit LayerPrefill(Twin& t){
        auto option=qalt_os::env_str("TC_PREFILL_RAM_CAP");
        if(!option.empty()){
            require(option.size()<16,"invalid RAM cap");
            cap=std::stoi(option);
            require(cap>=0&&cap<=N&&!zero&&qalt_os::env_has("TC_PREWARM_RAM"),"invalid resident budget");
            zero=true;
        }
        if(tensor)tc=std::make_unique<TensorPrefill>(t.compute.s,times);
        require(!zero||t.stripe->policy.floor<K,"zero SSD requires dynamic routing");
        for(auto& layer:t.stripe->layers)require(layer.bytes<=12*MiB,"prefill scratch too small");
        if(t.stripe->extraCount>=lanes)ring=t.stripe->extraSlots;
        else{scratch=std::make_unique<Arena>(lanes*12*MiB);ring=scratch->ptr;}
        check(cudaMemset(work.ptr,0,sizeof(Work)*capacity));
    }
    Byte* engram(int j,int i){return eg.ptr+(j*CHUNK+i)*sizeof(State::eg);}
    struct Job {
        int id,host,device;
        RowMap* map=nullptr;
        std::vector<Item> tiles;
        void add(int k,int e){
            if(tiles.empty()||tiles.back().size==B)tiles.emplace_back();
            tiles.back().add(k,e);
        }
        int size()const{return int(tiles.size()-1)*B+tiles.back().size;}
    };
    void run(Twin& t,int l,int n,TwinResult* reports,uint64_t* stats,bool capture){
        auto& pool=*t.stripe;
        auto& layer=pool.layers[l];
        auto& v=layer.entries;auto& h=layer.host;
        auto s=t.compute.s,copy=t.transfer.s;
        auto epoch=++t.epoch;
        auto& first=reports[l];
        auto router=t.loadRouter(l,first);
        if(first.upload_bytes){t.ready.mark(copy);t.ready.block(s);}
        Byte* mask=nullptr;
        if(zero){
            auto allow=(Byte*)(reply+CHUNK);
            int available=0;
            std::vector<int> eligible;
            if(cap>0){
                for(int i=0;i<N;i++)if(v.loc[i]<0&&h.loc[i]>=0)eligible.push_back(i);
                std::sort(eligible.begin(),eligible.end(),[&](int a,int b){return layer.priority[a]<layer.priority[b];});
                if(eligible.size()>size_t(cap))eligible.resize(cap);
            }
            for(int i=0;i<N;i++){
                allow[i]=v.loc[i]>=0||(cap<0?h.loc[i]>=0:std::find(eligible.begin(),eligible.end(),i)!=eligible.end());
                available+=allow[i];
            }
            require(cap<0||available>=K,"insufficient resident experts");
            // A cold layer needs one ordinary chunk to seed its caches.
            if(available>=pool.policy.floor){
                mask=(Byte*)(packed+CHUNK);
                check(cudaMemcpyAsync(mask,allow,N,cudaMemcpyHostToDevice,s));
            }
        }
        int routerType=t.routerType(l);
        if(tc)tc->route(router,w,(float*)t.biases.ptr+l*N,packed,mask,n,routerType);
        else if(routerType==0)routeWindow<<<dim3(N/4,n),128,0,s>>>((const float*)router,w,
            (float*)t.biases.ptr+l*N,packed,mask);
        else routeWindow<<<dim3(N/4,n),128,0,s>>>((const unsigned short*)router,w,
            (float*)t.biases.ptr+l*N,packed,mask);
        check(cudaMemcpyAsync(reply,packed,n*sizeof(Route),cudaMemcpyDeviceToHost,s));
        t.selected.mark(s);
        Group shared{};
        int groups=tc?1:(n+B-1)/B;
        for(int a=0;a<3;a++){
            auto p=t.load(t.index.matrix(l,N,a),first);
            for(int j=0;j<groups;j++)shared.items[j].p[a]=p;
        }
        if(!tc)for(int i=0;i<n;i++)shared.items[i/B].add(i,K);
        if(first.upload_bytes){t.ready.mark(copy);t.ready.block(s);}
        if(tc)tc->expert(shared.items[0].p,13,13,nullptr,n,w);
        else{
            dispatch<true>(13,shared,groups,w,s);
            dispatch<false>(13,shared,groups,w,s);
        }
        times.mark(s,PrefillTimes::Shared);
        t.selected.await();
        if(tc)tc->mapped=0;
        bool dynamic=pool.policy.floor<K;
        if(dynamic&&!mask)pool.policy.select(layer,reply,n);
        if(dynamic&&!mask)check(cudaMemcpyAsync(packed,reply,n*sizeof(Route),cudaMemcpyHostToDevice,s));
        // Long prompts (and short suffixes when TinyLFU decode cache protection
        // is active) stream misses through the ring without aging decode LFU.
        bool preserve=t.turbo&&(n>=64||pool.tinyLfu);
        if(!preserve)layer.begin();
        std::array<Job,N> jobs{};
        std::vector<Job*> hot,ram,cold;
        for(int k=0;k<n;k++){
            auto& out=reports[k*L+l];
            if(k)out.vram_hits=4;
            for(int e=0;e<K;e++){
                int id=reply[k].id[e];
                float weight=reply[k].w[e];
                require(id>=0&&id<N&&std::isfinite(weight)&&weight>=0,"invalid layer route");
                for(int j=0;j<e;j++)require(out.id[j]!=id,"duplicate route");
                out.id[e]=id;out.weight[e]=weight;
                if(dynamic&&!weight)continue;
                auto& job=jobs[id];
                if(job.tiles.empty()){
                    ++stats[0];
                    job.id=id;
                    job.device=preserve?v.loc[id]:v.touch(id,epoch);
                    job.host=preserve?h.loc[id]:h.touch(id,epoch);
                    if(job.device>=0){hot.push_back(&job);out.vram_hits+=3;}
                    else if(job.host>=0){ram.push_back(&job);out.ram_hits+=3;}
                    else{
                        require(!mask,"nonresident zero-SSD route");
                        cold.push_back(&job);out.disk_bytes+=layer.bytes;out.reads+=3;
                    }
                    if(job.device<0)out.upload_bytes+=layer.bytes;
                }else{
                    ++stats[1];stats[2]+=layer.bytes;out.vram_hits+=3;
                }
                job.add(k,e);
            }
        }
        if(tc){
            // Each active (token, slot) appears once, including singleton jobs.
            // With fusion off, only an explicit threshold opts into scalar jobs.
            for(auto& job:jobs)if(!job.tiles.empty()&&(tc->fusedLimit>0||job.size()>=tc->threshold))
                job.map=tc->append(job.tiles.data(),job.size());
            tc->publish();
        }
        const bool int8=tc&&tc->beginExperts(t.index.expert[l][0].type,t.index.expert[l][2].type,n);
        // The caller flushes before it publishes a fence for the weights.
        auto execute=[&](Job& job,Byte* ptr){
            if(job.map){
                const Byte* p[3];
                for(int a=0;a<3;a++)p[a]=ptr+layer.offset[a];
                if(int8)return tc->queueExpert(p,job.map,job.size(),w);
                tc->expert(p,t.index.expert[l][0].type,t.index.expert[l][2].type,job.map,job.size(),w);
                return;
            }
            Group g{};
            int count=int(job.tiles.size());
            for(int j=0;j<count;j++){
                g.items[j]=job.tiles[j];
                for(int a=0;a<3;a++)g.items[j].p[a]=ptr+layer.offset[a];
            }
            dispatch<true>(t.index.expert[l][0].type,g,count,w,s);
            dispatch<false>(t.index.expert[l][2].type,g,count,w,s);
        };
        // Keep the DMA ring busy while resident jobs run. Interleave the
        // latter with staged jobs so slots retire throughout the layer.
        size_t served=0;
        auto resident=[&](size_t stop){
            while(served<stop){
                auto job=hot[served++];
                execute(*job,layer.device+job->device*layer.bytes);
            }
            if(int8)tc->flushExperts(w);
        };
        times.mark(s,PrefillTimes::Wait);
        bool direct=tc&&layer.ram&&layer.ram->pinned&&!layer.overflow&&!ram.empty();
        if(!direct)resident(hot.size());
        times.mark(s,PrefillTimes::Expert);
        auto byUse=[](Job* a,Job* b){return a->size()>b->size();};
        std::stable_sort(ram.begin(),ram.end(),byUse);
        std::stable_sort(cold.begin(),cold.end(),byUse);
        int freeHost=0,freeGpu=0;
        for(auto slot:h.slots)freeHost+=slot.used!=epoch;
        for(auto slot:v.slots)freeGpu+=slot.used!=epoch;
        if(preserve){
            freeGpu=freeHost=0;
            // Opt-in: the most used cold routes may take unused slots and
            // upload in place. Residents keep their slot, age and count. Skip
            // zero-SSD budgets, where a seeded layer would turn on the mask.
            if(pool.fillEmpty&&!zero)admitEmpty(v,cold,[&](Job& job){
                layer.seen[job.id]=false;
                job.device=v.put(job.id,epoch,&reports[job.tiles[0].pos[0]*L+l]);
            });
        }
        // Protect every hit for this epoch. Admit frequent cold routes first.
        // Remaining experts stream through independent host and device rings.
        for(auto job:cold){
            if(freeGpu>0){
                --freeGpu;
                job->device=v.put(job->id,epoch,&reports[job->tiles[0].pos[0]*L+l]);
            }else if(freeHost>0){
                --freeHost;
                job->host=h.put(job->id,epoch);
            }
        }
        int serial=0;
        auto upload=[&](Job& job,Byte* src,Byte* tmp){
            int slot=serial++%lanes;
            auto dst=job.device>=0?layer.device+job.device*layer.bytes:ring+slot*12*MiB;
            if(job.host>=0&&layer.pageable(src)){std::memcpy(tmp,src,layer.bytes);src=tmp;}
            if(job.device<0)consumed[slot].block(copy);
            times.transfer(copy);
            check(cudaMemcpyAsync(dst,src,layer.bytes,cudaMemcpyHostToDevice,copy));
            times.transfer(copy);
            t.ready.mark(copy);
            if(direct&&serial<=int(ram.size())){
                resident((serial*hot.size()+ram.size()-1)/ram.size());
                times.mark(s,PrefillTimes::Expert);
            }
            t.ready.block(s);
            times.mark(s,PrefillTimes::Wait);
            execute(job,dst);
            if(int8)tc->flushExperts(w);
            times.mark(s,PrefillTimes::Expert);
            if(job.device<0)consumed[slot].mark(s);
        };
        // Pinned staging halves must not be reused until their last DMA retires.
        int batch=0;
        auto staging=[&](){
            stageFree[batch%2].await();
            return pool.buffer()+(batch%2)*wave*layer.bytes;
        };
        auto release=[&](){stageFree[batch++%2].mark(copy);};
        for(int i=0;i<int(ram.size());i+=wave){
            if(layer.ram->pinned&&!layer.overflow){
                for(int j=i;j<std::min(i+wave,int(ram.size()));j++)
                    upload(*ram[j],layer.cpuPtr(ram[j]->host),nullptr);
                continue;
            }
            auto tmp=staging();
            for(int j=i;j<std::min(i+wave,int(ram.size()));j++)
                upload(*ram[j],layer.cpuPtr(ram[j]->host),tmp+(j-i)*layer.bytes);
            release();
        }
        for(int i=0;i<int(cold.size());i+=wave){
            auto tmp=staging();
            int count=std::min(wave,int(cold.size())-i);
            for(int j=0;j<count;j++){
                auto& job=*cold[i+j];
                auto src=job.host>=0?layer.cpuPtr(job.host):tmp+j*layer.bytes;
                queuePair(pool,layer,job.id,j,src);
            }
            readPairs(pool,count,[&](int j){
                auto& job=*cold[i+j];
                auto stage=tmp+j*layer.bytes;
                upload(job,job.host>=0?layer.cpuPtr(job.host):stage,stage);
            });
            release();
        }
        times.mark(s,PrefillTimes::Wait);
        finishRows<<<dim3(D/256,n),256,0,s>>>(r,w,packed,capture);
        check(cudaGetLastError());
        times.mark(s,PrefillTimes::Expert);
        times.flush(s);
    }
};
}
