#pragma once
#include "platform.hpp"
#include <algorithm>
#include <vector>
namespace tc {
// Independent, non-destructive tiers. Slots touched by any position in
// this window are protected until the following router synchronization.
template<int Experts> struct ExpertTier {
    struct Entry {int id=-1;uint64_t used=0;};
    std::vector<Entry> slots;
    int loc[Experts],freq[Experts]{},visits=0,decayPeriod=32;
    uint64_t mutations=1;
    bool aging=false;
    ExpertTier(){std::fill_n(loc,Experts,-1);}
    size_t size()const{return slots.size();}
    bool empty()const{return slots.empty();}
    void begin(){
        if(aging&&decayPeriod>0&&++visits%decayPeriod==0)for(auto& f:freq)f/=2;
    }
    void noteAccess(int id){
        if(aging)freq[id]=std::min(255,freq[id]+1);
    }
    int touch(int id,uint64_t epoch){
        int i=loc[id];
        if(i>=0){
            slots[i].used=epoch;
            if(aging)freq[id]=std::min(255,freq[id]+1);
        }
        return i;
    }
    int chooseVictim(uint64_t epoch)const{
        int choice=-1;
        for(int i=0;i<int(size());i++){
            auto x=slots[i];
            if(x.id<0)return i;
            if(x.used==epoch)continue;
            if(choice<0){choice=i;continue;}
            auto y=slots[choice];
            bool compareCounts=aging&&freq[x.id]!=freq[y.id];
            if(compareCounts?freq[x.id]<freq[y.id]:x.used<y.used)choice=i;
        }
        return choice;
    }
    int peekVictimFreq(uint64_t epoch)const{
        int choice=chooseVictim(epoch);
        if(choice<0||slots[choice].id<0)return -1;
        return freq[slots[choice].id];
    }
    int put(int id,uint64_t epoch,TwinResult* result=nullptr){
        int choice=chooseVictim(epoch);
        require(choice>=0,"cache window exceeds tier capacity");
        auto& slot=slots[choice];
        if(slot.id>=0){loc[slot.id]=-1;if(result)result->evictions+=3;}
        slot={id,epoch};
        ++mutations;
        return loc[id]=choice;
    }
};
struct RamSlab {
    Byte *ptr=nullptr,*allocation=nullptr;
    bool pinned=false;
    RamSlab(size_t bytes,bool tryPin){
        if(tryPin){
            auto status=cudaMallocHost(&allocation,bytes+4095);
            if(status==cudaSuccess){
                ptr=(Byte*)((uintptr_t(allocation)+4095)&~uintptr_t(4095));
                pinned=true;
                return;
            }
            if(status!=cudaErrorMemoryAllocation)check(status);
            cudaGetLastError();
        }
        ptr=(Byte*)qalt_os::aligned_alloc_bytes(4096,bytes);
        require(ptr!=nullptr,"RAM cache commit failed");
    }
    ~RamSlab(){if(pinned)cudaFreeHost(allocation);else qalt_os::aligned_free_bytes(ptr);}
};
}
