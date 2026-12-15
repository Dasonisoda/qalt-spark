#pragma once
#include "async_disk.hpp"
namespace tc {
// All addresses depend only on token history. Submit both layers before
// layer 0. An unbuffered request can straddle two physical pages.
struct EngramReads {
    static constexpr int columns=24, lanes=2*B*columns;
    static constexpr size_t row=144; // in-memory pitch
    uint64_t start=0,rowsCount=0;
    unsigned width=0;
    void open(){
        auto setting=[](const wchar_t* key){
            DWORD n=GetEnvironmentVariableW(key,nullptr,0);
            require(n>1&&n<=32768,"missing Engram descriptor");
            std::vector<wchar_t> value(n);
            require(GetEnvironmentVariableW(key,value.data(),n)==n-1,"bad Engram descriptor");
            return std::wstring(value.data());
        };
        auto path=setting(L"TC_ENGRAM_PATH");
        auto size=std::stoull(setting(L"TC_ENGRAM_SIZE"));
        auto kind=std::stoull(setting(L"TC_ENGRAM_KIND"));
        start=std::stoull(setting(L"TC_ENGRAM_OFFSET"));
        rowsCount=std::stoull(setting(L"TC_ENGRAM_ROWS"));
        require(kind==11||kind==20,"unsupported Engram type");
        width=kind==11?110:144;
        require(start&&start<size&&rowsCount&&rowsCount<=(size-start)/width,"bad Engram extent");
        file.open(path.c_str(),size);
    }
    Arena slab{lanes*8192+4096,true},stage{lanes*row,true};
    OverlappedFile<lanes> file; // drains before the pinned slabs are freed
    struct Entry {uint64_t offset=0;Byte data[row];};
    Arena rows{65536*sizeof(Entry),true};
    Entry* cache=(Entry*)rows.ptr;
    EngramReads(){std::fill_n(cache,65536,Entry{});}
    uint64_t address[lanes]{};
    int duplicate[lanes]{};
    Byte* page(int i){return (Byte*)((uintptr_t(slab.ptr)+4095)&~uintptr_t(4095))+i*8192;}
    uint64_t reads=0,hits=0,probes=0,merged=0;
    unsigned occupied=0;
    void clear(){
        occupied=0;
        std::fill_n(cache,65536,Entry{});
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
        if(!layer&&!index&&!column&&occupied>57344)clear();
        auto& hit=slot(offset);
        address[i]=offset;
        duplicate[i]=-1;
        if(hit.offset==offset){++hits;std::memcpy(stage.ptr+i*row,hit.data,row);}
        else {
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
            bool blocked=profile.events[0]&&!HasOverlappedIoCompleted(&file.requests[i]);
            auto t=Profile::Clock::now();
            file.wait(i,DWORD(off%4096+width),true);
            if(blocked)profile.engramWait+=std::chrono::duration<double,std::milli>(Profile::Clock::now()-t).count();
            auto& hit=slot(off);
            occupied+=!hit.offset;
            hit.offset=off;
            std::memcpy(hit.data,page(i)+off%4096,width);
            std::memcpy(stage.ptr+i*row,hit.data,row);
        }
        return stage.ptr+first*row;
    }
};
}
