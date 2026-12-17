#pragma once
#include "async_disk.hpp"
namespace tc {
// All addresses depend only on token history. Submit both layers before
// layer 0. An unbuffered request can straddle two physical pages.
struct EngramReads {
    static constexpr int columns=24, lanes=2*B*columns, maxWorkers=64;
    static constexpr size_t row=144; // in-memory pitch
    uint64_t start=0,rowsCount=0;
    unsigned width=0;
    void open(){
        auto setting=[](const char* key){
            auto value=qalt_os::env_wstr(key);
            require(!value.empty()&&value.size()<32768,"missing Engram descriptor");
            return value;
        };
        auto path=setting("TC_ENGRAM_PATH");
        auto size=std::stoull(setting("TC_ENGRAM_SIZE"));
        auto kind=std::stoull(setting("TC_ENGRAM_KIND"));
        start=std::stoull(setting("TC_ENGRAM_OFFSET"));
        rowsCount=std::stoull(setting("TC_ENGRAM_ROWS"));
        require(kind==11||kind==20,"unsupported Engram type");
        width=kind==11?110:144;
        require(start&&start<size&&rowsCount&&rowsCount<=(size-start)/width,"bad Engram extent");
        // Three 4 KiB reads in flight leave the drive at 30K IOPS. GB10 reaches
        // 200K with 64, so the rows stop limiting a prefill chunk.
        auto workers=qalt_os::env_str("TC_SPARK_ENGRAM_IO");
        require(workers.size()<4&&workers.find_first_not_of("0123456789")==std::string::npos,"invalid Engram I/O depth");
        file.workerCount=workers.empty()?3:std::stoi(workers);
        file.open(path.c_str(),size);
    }
    static constexpr int assocSets=65536,assocWays=4;
    const bool associative=qalt_os::env_str("TC_SPARK_ENGRAM_CACHE")=="1";
    Arena slab{lanes*8192+4096,true},stage{lanes*row,true};
    OverlappedFile<lanes,maxWorkers> file; // drains before the pinned slabs are freed
    struct Entry {uint64_t offset=0;Byte data[row];};
    Arena rows{(associative?size_t(assocSets*assocWays)*row:65536*sizeof(Entry)),true};
    Entry* cache=associative?nullptr:(Entry*)rows.ptr;
    std::vector<uint64_t> assocTags;
    std::vector<uint8_t> assocHands;
    EngramReads(){
        if(associative){
            assocTags.assign(assocSets*assocWays,0);
            assocHands.assign(assocSets,0);
            std::memset(rows.ptr,0,size_t(assocSets*assocWays)*row);
        }else{
            std::fill_n(cache,65536,Entry{});
        }
    }
    ~EngramReads(){cancelAnchor();}
    uint64_t address[lanes]{};
    int duplicate[lanes]{};
    bool anchorReady=false;
    uint64_t anchorAddr[columns]{};
    Byte* page(int i){return (Byte*)((uintptr_t(slab.ptr)+4095)&~uintptr_t(4095))+i*8192;}
    uint64_t reads=0,hits=0,probes=0,merged=0;
    unsigned occupied=0;
    void cancelAnchor(){
        if(!anchorReady)return;
        Profile none{};
        collect(0,0,none);
        anchorReady=false;
    }
    void clear(){
        cancelAnchor();
        if(associative)return;
        occupied=0;
        std::fill_n(cache,65536,Entry{});
    }
    void trimIfNeeded(){
        if(!associative&&occupied>57344)clear();
    }
    static unsigned setIndex(uint64_t offset){
        return unsigned(((offset/16)*11400714819323198485ull)>>48)&(assocSets-1);
    }
    Byte* assocPayload(unsigned set,unsigned way){
        return rows.ptr+size_t(set*assocWays+way)*row;
    }
    const Byte* findCached(uint64_t offset){
        if(associative){
            unsigned set=setIndex(offset);
            const uint64_t* t=&assocTags[set*assocWays];
            for(unsigned w=0;w<assocWays;++w){
                if(t[w]==offset){probes+=w;return assocPayload(set,w);}
            }
            probes+=assocWays;
            return nullptr;
        }
        auto& e=slot(offset);
        return e.offset==offset?e.data:nullptr;
    }
    const Byte* insertAssoc(uint64_t offset,const Byte* src){
        unsigned set=setIndex(offset);
        uint64_t* t=&assocTags[set*assocWays];
        unsigned way=assocWays;
        for(unsigned w=0;w<assocWays;++w){
            if(t[w]==offset){way=w;break;}
            if(!t[w]&&way==assocWays)way=w;
        }
        if(way==assocWays){
            way=assocHands[set]&(assocWays-1);
            assocHands[set]=uint8_t((way+1)&(assocWays-1));
        }else if(!t[way]){
            ++occupied;
            assocHands[set]=uint8_t((way+1)&(assocWays-1));
        }
        t[way]=offset;
        Byte* dst=assocPayload(set,way);
        std::memcpy(dst,src,width);
        if(width<row)std::memset(dst+width,0,row-width);
        return dst;
    }
    Entry& slot(uint64_t offset){
        // Zero is never an address (GGUF data follows its directory).
        // One 1024-position request touches at most 49152 distinct rows.
        // Also bound probes for multi-document offline extraction.
        auto home=((offset/16)*11400714819323198485ull)>>48;
        for(unsigned i=0;i<65536;++i){
            auto& e=cache[(home+i)&65535];
            if(!e.offset||e.offset==offset){probes+=i;return e;}
        }
        throw std::runtime_error("Engram table full");
    }
    void issue(int layer,int index,int column,uint64_t offset){
        int i=(layer*B+index)*columns+column;
        // Only rejected speculative tails can exceed one context's bound.
        // Clear between windows, never between issue and collect.
        if(!layer&&!index&&!column)trimIfNeeded();
        address[i]=offset;
        duplicate[i]=-1;
        if(const Byte* cached=findCached(offset)){
            ++hits;
            std::memcpy(stage.ptr+i*row,cached,row);
        }else {
            for(int p=i-columns;p>=layer*B*columns;p-=columns)
                if(file.pending[p]&&address[p]==offset){
                    duplicate[i]=p;++hits;++merged;return;
                }
            ++reads;
            file.start(i,offset&~4095ull,(offset%4096+width>4096)?8192:4096,page(i));
        }
    }
    Byte* collect(int layer,int index,Profile& profile){
        int first=(layer*B+index)*columns;
        for(int i=first;i<first+columns;i++)if(duplicate[i]>=0){
            // Both clients collect positions in increasing order.
            require(!file.pending[duplicate[i]],"Engram rows collected out of order");
            std::memcpy(stage.ptr+i*row,stage.ptr+duplicate[i]*row,row);
        }else if(file.pending[i]){
            auto off=address[i];
            bool blocked=profile.events[0]&&!file.completed(i);
            auto t=Profile::Clock::now();
            file.wait(i,uint32_t(off%4096+width),true);
            if(blocked)profile.engramWait+=std::chrono::duration<double,std::milli>(Profile::Clock::now()-t).count();
            if(associative){
                const Byte* dst=insertAssoc(off,page(i)+off%4096);
                std::memcpy(stage.ptr+i*row,dst,row);
            }else{
                auto& hit=slot(off);
                occupied+=!hit.offset;
                hit.offset=off;
                std::memcpy(hit.data,page(i)+off%4096,width);
                std::memcpy(stage.ptr+i*row,hit.data,row);
            }
        }
        return stage.ptr+first*row;
    }
};
}
