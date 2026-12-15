#pragma once
#include "expert_cache.hpp"
#include "async_disk.hpp"
namespace qalt {
using namespace tc;
struct Weight {
    uint64_t offset,bytes;
    int file,type,in,out,count;
    Byte* ptr=nullptr;
    const float* fp()const{return reinterpret_cast<float*>(ptr);}
};
inline int rowBytes(int t,int n){
    switch(t){
        case 0:return 4*n;case 1:case 30:return 2*n;
        case 8:return n/32*34; case 20:return n/32*18;case 42:return n/64*18;
        case 12:return n/256*144;case 13:return n/256*176;case 14:return n/256*210;
        case 16:return n/256*66;case 17:return n/256*74;case 18:return n/256*98;
        case 21:return n/256*110;case 22:return n/256*82;case 23:return n/256*136;
        default:throw std::runtime_error("unknown GGML type");
    }
}
// Each lane reads a separate aligned envelope. Keep the unaligned payload
// offset even for the final sector of a shard. No mappings or writable handles.
struct GGUF {
    static constexpr size_t stride=2*MiB, lanes=32, pleLanes=8*16;
    // Extra PLE lanes cover at most two sectors, even across boundaries.
    RamSlab io{lanes*stride+(pleLanes-lanes)*8192,true};
    OverlappedFile<pleLanes> disk[2];
    Byte* buffer(int lane){
        return lane<lanes?io.ptr+lane*stride:io.ptr+lanes*stride+(lane-lanes)*8192;
    }
    std::unordered_map<std::string,Weight> weights;
    std::vector<std::unique_ptr<Arena>> dense;
    std::unique_ptr<RamSlab> embedding;
    uint64_t readBytes=0;
    explicit GGUF(const QaltIndex& idx){
        require(idx.count==1224&&idx.tensors,"bad tensor count");
        // Suballocate aligned tensor views. Individually allocating each
        // matrix rounded many 6.25 MiB tensors to 8 MiB under WDDM.
        size_t poolBytes=0;
        auto aligned=[](size_t size){return (size+255)&~size_t(255);};
        for(int i=0;i<idx.count;i++){
            auto& t=idx.tensors[i];
            require(t.name,"missing tensor name");
            if(t.dims[2]<=1&&std::strcmp(t.name,"per_layer_token_embd.weight")&&std::strcmp(t.name,"token_embd.weight")){
                require(t.size<=512*MiB,"oversize dense tensor");
                poolBytes+=aligned(t.size);
            }
        }
        require(poolBytes>0,"empty dense directory");
        dense.emplace_back(new Arena(poolBytes));
        auto cursor=dense.front()->ptr;
        for(int f=0;f<2;f++)if(idx.sizes[f])disk[f].open(idx.paths[f],idx.sizes[f]);
        for(int i=0;i<idx.count;i++){
            auto& t=idx.tensors[i];
            require(t.file>=0&&t.file<2&&t.offset<=idx.sizes[t.file]&&t.size<=idx.sizes[t.file]-t.offset,
                    "bad GGUF offset");
            Weight w{t.offset,t.size,t.file,t.kind,t.dims[0],std::max(1,t.dims[1]),std::max(1,t.dims[2])};
            require(w.in>0&&w.in<=12288&&w.out<=320001536&&w.count<=512&&
                    uint64_t(rowBytes(w.type,w.in))*w.out*w.count==w.bytes,"bad GGUF size");
            require(t.name&&w.in%((w.type<=1||w.type==30)?1:(w.type==8||w.type==20)?32:w.type==42?64:256)==0,
                    "misaligned quantized row");
            if(w.count==1&&std::string(t.name)!="per_layer_token_embd.weight"){
                require(w.bytes<=512*MiB,"oversize dense tensor");
                // Only one compressed row per token is needed, so keep the
                // input embedding on the host when mapped memory is available.
                bool mapped=false;
                if(std::string(t.name)=="token_embd.weight"){
                    int device,canMap;
                    check(cudaGetDevice(&device));
                    check(cudaDeviceGetAttribute(&canMap,cudaDevAttrCanMapHostMemory,device));
                    if(canMap){
                        embedding.reset(new RamSlab(w.bytes,true));
                        if(embedding->pinned){
                            check(cudaHostGetDevicePointer(&w.ptr,embedding->ptr,0));
                            mapped=true;
                        }else embedding.reset();
                    }
                }
                if(!mapped){
                    if(std::string(t.name)=="token_embd.weight"){
                        dense.emplace_back(new Arena(w.bytes));
                        w.ptr=dense.back()->ptr;
                    }else{
                        w.ptr=cursor;
                        cursor+=aligned(w.bytes);
                    }
                }
                for(size_t off=0;off<w.bytes;){
                    size_t end=off;
                    for(int i=0;i<lanes&&end<w.bytes;i++){
                        auto n=std::min<size_t>(w.bytes-end,stride-8192);
                        start(w.file,w.offset+end,n,i);
                        end+=n;
                    }
                    for(int i=0;off<end;i++){
                        auto n=std::min<size_t>(end-off,stride-8192);
                        auto src=finish(w.file,w.offset+off,n,i);
                        if(mapped)std::memcpy(embedding->ptr+off,src,n);
                        else check(cudaMemcpyAsync(w.ptr+off,src,n,cudaMemcpyHostToDevice));
                        off+=n;
                    }
                    check(cudaStreamSynchronize(nullptr));
                }
            }
            require(weights.emplace(t.name,w).second,"duplicate weight");
        }
        readBytes=0;
    }
    Weight get(const std::string& name,int cols,int rows=1,int count=1,int type=-1){
        auto it=weights.find(name);
        require(it!=weights.end(),"missing "+name);
        auto w=it->second;
        require(w.in==cols&&w.out==rows&&w.count==count&&(type==-1||type==w.type),"invalid "+name);
        return w;
    }
    void start(int file,uint64_t off,size_t n,int lane){
        size_t bytes=((off%4096)+n+4095)&~size_t(4095);
        require(lane>=0&&lane<pleLanes&&bytes<=(lane<lanes?stride:8192),"invalid GGUF read");
        readBytes+=bytes;
        disk[file].start(lane,off&~4095ull,uint32_t(bytes),buffer(lane));
    }
    Byte* finish(int file,uint64_t off,size_t n,int lane){
        disk[file].wait(lane,uint32_t(n+off%4096),true);
        return buffer(lane)+off%4096;
    }
};

// For fully resident prewarm, spend spare host budget on immutable
// backing for replaceable VRAM slots. Unbacked slots remain fixed.
template<int Experts,int Top> struct ExpertCache {
    ExpertTier<Experts> gpu,host;
    std::unique_ptr<RamSlab> ram;
    std::unique_ptr<Arena> dev;
    Weight matrix[3];
    size_t bytes=0,part[3]{};
    int resident=0,capacity=0,fixed=0;
    // Optional host-backed slots borrowed from the unused end of KV.
    // Highest slot is retired first as the sequence grows.
    std::vector<Byte*> borrowed;
    Byte* deviceSlot(int i)const{
        int base=capacity-int(borrowed.size());
        return i<base?dev->ptr+i*bytes:borrowed[i-base];
    }
    Byte* mapped=nullptr;
    uint64_t epoch=0;
    void init(size_t g,size_t h,bool mirror=false){
        for(int i=0;i<3;i++){bytes+=(part[i]=matrix[i].bytes/Experts);}
        capacity=int(std::min<size_t>(Experts,g/bytes));
        gpu.slots.resize(capacity);
        if(h)host.slots.resize(std::max<size_t>(Top,std::min<size_t>(mirror?Experts:Experts-capacity,h/bytes)));
        fixed=std::min(capacity,Experts-int(host.size()));
        host.aging=true;
        if(capacity)dev.reset(new Arena(capacity*bytes));
        if(!host.empty()){
            ram.reset(new RamSlab(host.size()*bytes,true));
            require(ram->pinned,"cannot pin expert cache, reduce ram_mib");
        }
    }
    // Read independent aligned GGUF ranges in file order. Assign disjoint
    // destinations before issuing I/O. Each matrix is read only once.
    void seed(GGUF& gg,const int* rank,QaltStats& stats){
        Byte* dst[Experts]{};
        bool device[Experts]{};
        int total=std::min<int>(Experts,capacity+int(host.size()));
        for(int i=0;i<total;i++){
            int e=rank[i];
            require(e>=0&&e<Experts&&!dst[e],"invalid prewarm permutation");
            if(i<capacity){
                gpu.slots[i]={e,0};gpu.loc[e]=i;resident++;
                dst[e]=dev->ptr+i*bytes;device[e]=true;
                stats.gpu_experts++;stats.gpu_bytes+=bytes;
            }
            if(i>=fixed){
                int slot=i-fixed;
                host.slots[slot]={e,0};host.loc[e]=slot;
                if(!device[e]){dst[e]=ram->ptr+slot*bytes;stats.host_experts++;}
                stats.host_bytes+=bytes;
            }
        }
        for(int j=0;j<3;j++){
            auto& w=matrix[j];
            constexpr int lanes=GGUF::lanes;
            Event used[lanes];
            for(int e=0;e<Experts+lanes;e++){
                int lane=e%lanes;
                if(e>=lanes&&dst[e-lanes]){
                    int id=e-lanes;
                    auto src=gg.finish(w.file,w.offset+id*part[j],part[j],lane);
                    if(device[id]){
                        if(host.loc[id]>=0){
                            size_t offset=dst[id]-(dev->ptr+gpu.loc[id]*bytes);
                            std::memcpy(ram->ptr+host.loc[id]*bytes+offset,src,part[j]);
                        }
                        check(cudaMemcpyAsync(dst[id],src,part[j],cudaMemcpyHostToDevice));
                        used[lane].mark(nullptr);
                    }else std::memcpy(dst[id],src,part[j]);
                    dst[id]+=part[j];
                }
                // Refill behind the consumer, leaving half the lanes for DMA.
                int next=e-lanes/2;
                if(next>=0&&next<Experts&&dst[next]){
                    int slot=next%lanes;
                    if(next>=lanes&&device[next-lanes])used[slot].await();
                    gg.start(w.file,w.offset+next*part[j],part[j],slot);
                }
            }
            check(cudaStreamSynchronize(nullptr));
        }
    }
    void fetch(GGUF& gg,const int* ids,int n,Byte** out,QaltStats& stats,cudaStream_t dma,Byte* stage){
        ++epoch;host.begin();
        int slots[Top]; bool miss[Top]{};
        for(int i=0;i<n;i++){
            int id=ids[i];
            require(id>=0&&id<Experts,"router index out of bounds");
            int a=gpu.touch(id,epoch);
            out[i]=a<0?nullptr:deviceSlot(a);
            slots[i]=host.touch(id,epoch);
        }
        for(int i=0;i<n;i++)if(!out[i]&&(miss[i]=slots[i]<0)){
            for(int j=0;j<3;j++){
                auto& w=matrix[j];
                gg.start(w.file,w.offset+ids[i]*part[j],part[j],3*i+j);
            }
        }
        for(int i=0;i<n;i++)if(!out[i]){
            bool promote=miss[i]&&resident<capacity;
            int s=0;
            if(promote){
                s=gpu.put(ids[i],epoch);resident++;
                stats.gpu_experts++;stats.gpu_bytes+=bytes;
            }else if(miss[i]&&!host.empty()){
                TwinResult r{};
                slots[i]=host.put(ids[i],epoch,&r);
                if(!r.evictions){stats.host_bytes+=bytes;stats.host_experts++;}
            }
            auto dst=out[i]=promote?dev->ptr+s*bytes:stage+i*bytes;
            // Without host backing, stream cold experts from the existing
            // aligned GGUF read lanes into the device staging ring.
            auto src=slots[i]<0?nullptr:ram->ptr+slots[i]*bytes;
            if(miss[i])for(int j=0;j<3;j++){
                auto& w=matrix[j];
                auto p=gg.finish(w.file,w.offset+ids[i]*part[j],part[j],3*i+j);
                if(!src)check(cudaMemcpyAsync(dst,p,part[j],cudaMemcpyHostToDevice,dma));
                else{std::memcpy(src,p,part[j]);src+=part[j];}
                dst+=part[j];
            }
            if(slots[i]>=0)check(cudaMemcpyAsync(out[i],ram->ptr+slots[i]*bytes,bytes,cudaMemcpyHostToDevice,dma));
        }
    }
};
}
