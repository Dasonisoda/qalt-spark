#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>
// Host-only placement rules for a VRAM-only expert pool. Keep this header free
// of CUDA and model types so tests/prefill_cache.cpp runs on any machine.
namespace tc {
// Layers 0..19 compress the prompt. Layer 20 publishes the global long KV.
constexpr int EncoderLayers=21;

// Reserve `least` slots in every layer, then raise the first `encoder` layers
// evenly towards `most`. The other layers share what remains. Counts within a
// group differ by at most one, so its layers keep equal resident fractions.
// Returns false and leaves `slots` alone when the reserve does not fit.
template<size_t Layers>
constexpr bool encoderFirst(const std::array<uint64_t,Layers>& bytes,uint64_t budget,size_t encoder,
                            size_t least,size_t most,std::array<size_t,Layers>& slots,size_t encoderMost=0){
    size_t firstCap=encoderMost?encoderMost:most;
    uint64_t cycle=0;
    for(auto size:bytes)cycle+=size;
    if(!cycle||encoder>Layers||least>firstCap||firstCap>most||budget/cycle<least)return false;
    budget-=least*cycle;
    for(auto& n:slots)n=least;
    auto raise=[&](size_t first,size_t last,size_t cap){
        uint64_t group=0;
        for(size_t l=first;l<last;l++)group+=bytes[l];
        if(!group||cap<=least)return;
        auto more=size_t(std::min<uint64_t>(cap-least,budget/group));
        budget-=more*group;
        // Less than one full round is left unless the group is already full.
        for(size_t l=first;l<last;l++){
            slots[l]+=more;
            if(slots[l]<cap&&bytes[l]<=budget){++slots[l];budget-=bytes[l];}
        }
    };
    raise(0,encoder,firstCap);
    raise(encoder,Layers,most);
    return true;
}

// Admit the most used cold jobs into slots that never held an expert. `cold`
// is sorted by descending use. `put` must prefer an empty slot, as
// ExpertTier::put does, so no resident is evicted, touched or aged.
// Eviction breaks ties towards the lowest slot and put() fills upwards. Place
// the least used admitted job first so decode replaces it before the others.
template<class Tier,class Job,class Put>
int admitEmpty(const Tier& tier,const std::vector<Job*>& cold,Put put){
    int count=0;
    for(auto& slot:tier.slots)count+=slot.id<0;
    count=std::min(count,int(cold.size()));
    for(int i=count;i--;)put(*cold[i]);
    return count;
}
}
