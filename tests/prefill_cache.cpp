// Host-only checks for the VRAM expert layout and empty-slot admission.
// c++ -std=c++17 -Wall -Wextra tests/prefill_cache.cpp -o /tmp/prefill_cache && /tmp/prefill_cache
#include "../src/twin.h"
#include "../src/index.hpp"
// Admission has to match the real ExpertTier. Only the pinned slab declared
// beside it calls CUDA, so stub those entry points.
enum cudaError_t {cudaSuccess,cudaErrorMemoryAllocation};
template<class T> cudaError_t cudaMallocHost(T**,size_t){return cudaErrorMemoryAllocation;}
inline cudaError_t cudaFreeHost(void*){return cudaSuccess;}
inline cudaError_t cudaGetLastError(){return cudaSuccess;}
namespace tc {using Byte=unsigned char;inline void check(cudaError_t){}}
#include "../src/expert_cache.hpp"
#include "../src/prefill_cache.hpp"
#include <iostream>
using namespace tc;

#define EXPECT(x) require(bool(x),"line "+std::to_string(__LINE__)+": " #x)
using Sizes=std::array<uint64_t,L>;
using Slots=std::array<size_t,L>;
constexpr uint64_t GiB=1ull<<30;

constexpr uint64_t total(const Sizes& bytes,size_t slots,int first=0,int last=L){
    uint64_t sum=0;
    for(int l=first;l<last;l++)sum+=bytes[l]*slots;
    return sum;
}
// Actual 1214 IQ2_XXS pack. Per-expert spans including stripe padding, in 8 KiB units.
constexpr Sizes production(){
    Sizes bytes={948,948,948,948,948,948,948,1005,1005,948,1117,1061,1061,948,948,1061,948,1151,1117,1151,
                 948,948,1117,1162,1061,1117,1162,1151,1117,1061,948,1061,1061,1162,1151,1151,1061,1061,1207,1252};
    for(auto& n:bytes)n*=8192;
    return bytes;
}
constexpr Sizes uneven(){
    Sizes bytes{};
    for(int l=0;l<L;l++)bytes[l]=8192*(948+uint64_t(l)*37%170);
    return bytes;
}
// Properties every accepted layout must have, whatever the budget.
constexpr bool valid(const Sizes& bytes,uint64_t budget,const Slots& slots){
    uint64_t used=0,largest=0,later=0;
    size_t low[2]{size_t(N),size_t(N)},high[2]{};
    for(int l=0;l<L;l++){
        if(slots[l]<size_t(U)||slots[l]>size_t(N))return false;
        int group=l>=EncoderLayers;
        low[group]=std::min(low[group],slots[l]);
        high[group]=std::max(high[group],slots[l]);
        largest=std::max(largest,bytes[l]);
        used+=slots[l]*bytes[l];
        if(group)later+=(slots[l]-U)*bytes[l];
    }
    bool even=high[0]-low[0]<=1&&high[1]-low[1]<=1;
    // Later layers only collect crumbs until the encoder is complete.
    bool priority=low[0]==size_t(N)||later<largest;
    // Less than one expert is wasted unless everything already fits.
    bool filled=used==total(bytes,N)||budget-used<largest;
    return used<=budget&&even&&priority&&filled;
}
// Budgets from the bare reserve up to a pool that holds every expert.
constexpr bool sweep(const Sizes& bytes,int steps){
    const auto low=total(bytes,U),high=total(bytes,N);
    for(int i=0;i<=steps;i++){
        Slots slots{};
        auto budget=low+(high-low)/steps*i;
        if(!encoderFirst(bytes,budget,EncoderLayers,U,N,slots)||!valid(bytes,budget,slots))return false;
    }
    return true;
}
constexpr bool uniform(const Slots& slots,size_t encoder,size_t decoder){
    for(int l=0;l<L;l++)if(slots[l]!=(l<EncoderLayers?encoder:decoder))return false;
    return true;
}
constexpr Slots split(const Sizes& bytes,uint64_t budget){
    Slots slots{};
    for(auto& n:slots)n=7;
    // A refused budget must leave the caller's values alone.
    return encoderFirst(bytes,budget,EncoderLayers,U,N,slots)||uniform(slots,7,7)?slots:Slots{};
}
constexpr uint64_t encoderBytes=total(production(),N,0,EncoderLayers);
constexpr uint64_t productionPool=(105220177920ull-40*(3*8110080+5120*384*4)-12*12*1048576)/L/4096*4096*L;
// The encoder completes exactly when the other layers still have U slots.
constexpr uint64_t complete=encoderBytes+total(production(),U,EncoderLayers,L);
static_assert(encoderBytes*100/GiB==6183);
static_assert(valid(production(),productionPool,split(production(),productionPool)));
static_assert(split(production(),productionPool)[0]==N&&split(production(),productionPool)[EncoderLayers-1]==N);
static_assert(split(production(),productionPool)[EncoderLayers]==218&&split(production(),productionPool)[L-1]==217);
static_assert(uniform(split(production(),complete),N,U));
static_assert(split(production(),complete-1)[EncoderLayers-1]==N-1);
static_assert(uniform(split(production(),total(production(),U)),U,U));
static_assert(uniform(split(production(),~uint64_t(0)),N,N));
// Too small for U everywhere: the caller keeps its existing layout.
static_assert(uniform(split(production(),total(production(),U)-1),7,7));
static_assert(uniform(split(production(),0),7,7));
static_assert(sweep(production(),16)&&sweep(uneven(),16));

static void layout(){
    for(const auto& bytes:{production(),uneven()})EXPECT(sweep(bytes,9973));
    auto slots=split(production(),productionPool);
    size_t later=0;
    for(int l=EncoderLayers;l<L;l++)later+=slots[l];
    EXPECT(later==4127);
    std::cout<<"100352 MiB pool: layers 0..20 hold "<<slots[0]<<" experts, layers 21..39 average "
             <<double(later)/(L-EncoderLayers)<<"\n";
}

struct Job {int id,device=-1;};
static std::vector<Job*> pointers(std::vector<Job>& jobs){
    std::vector<Job*> result;
    for(auto& job:jobs)result.push_back(&job);
    return result;
}
static void sameResident(const ExpertTier<N>& a,const ExpertTier<N>& b,int id){
    int slot=a.loc[id];
    EXPECT(slot>=0&&b.loc[id]==slot&&b.slots[slot].id==id);
    EXPECT(b.slots[slot].used==a.slots[slot].used&&b.freq[id]==a.freq[id]);
}
static void admission(){
    ExpertTier<N> tier;
    tier.aging=true;
    tier.slots.resize(6);
    for(int id:{10,11,12}){tier.put(id,id);tier.touch(id,id+10);}
    const auto before=tier;
    // Sorted by descending use, as LayerPrefill::run provides them.
    std::vector<Job> jobs{{20},{21},{22},{23},{24}};
    TwinResult report{};
    auto put=[&](Job& job){job.device=tier.put(job.id,50,&report);};
    EXPECT(admitEmpty(tier,pointers(jobs),put)==3);
    for(int i=0;i<5;i++)EXPECT((jobs[i].device>=0)==(i<3));
    for(int i=0;i<3;i++)EXPECT(tier.loc[jobs[i].id]==jobs[i].device);
    for(int id:{10,11,12})sameResident(before,tier,id);
    EXPECT(std::equal(tier.freq,tier.freq+N,before.freq)&&tier.visits==before.visits);
    EXPECT(!report.evictions);

    // A full tier admits nothing and stays exactly as it was.
    const auto full=tier;
    std::vector<Job> late{{30}};
    EXPECT(admitEmpty(tier,pointers(late),put)==0&&late[0].device<0);
    for(int id:{10,11,12,20,21,22})sameResident(full,tier,id);

    // Decode replaces prompt experts first, starting with the least used.
    for(int id:{22,21,20}){
        tier.put(100+id,82-id,&report);
        EXPECT(tier.loc[id]<0);
        for(int kept:{10,11,12})EXPECT(tier.loc[kept]>=0);
    }
    EXPECT(report.evictions==9);

    // Spare slots remain spare, and the last one still marks a full tier.
    ExpertTier<N> roomy;
    roomy.slots.resize(4);
    std::vector<Job> few{{1},{2}};
    EXPECT(admitEmpty(roomy,pointers(few),[&](Job& job){job.device=roomy.put(job.id,1);})==2);
    EXPECT(roomy.slots[2].id<0&&roomy.slots.back().id<0);

    ExpertTier<N> absent;
    EXPECT(admitEmpty(absent,pointers(few),[](Job&){throw std::runtime_error("no slots");})==0);
}
static void decodeCachePolicy(){
    // Layer-20 FFN reallocation (encLayers=20) and default 320 encoder cap (~285 decoder slots/layer).
    Slots s20{},s320{};
    EXPECT(encoderFirst(production(),productionPool,20,U,N,s20));
    EXPECT(s20[0]==N&&s20[19]==N&&s20[20]>218);
    EXPECT(encoderFirst(production(),productionPool,20,U,N,s320,320));
    EXPECT(s320[0]==320&&s320[19]==320&&s320[20]>=284);
    // Invalid encoderMost bounds must be rejected without touching slots.
    Slots untouched{};
    for(auto& x:untouched)x=9;
    EXPECT(!encoderFirst(production(),productionPool,20,U,N,untouched,U-1)&&untouched[0]==9);
    EXPECT(!encoderFirst(production(),productionPool,20,U,N,untouched,N+1)&&untouched[0]==9);

    // 512-visit LFU decay preserves single-touch frequency across 32..511 visits.
    ExpertTier<N> tier;
    tier.aging=true;
    tier.decayPeriod=512;
    tier.slots.resize(2);
    uint64_t m0=tier.mutations;
    tier.put(5,1);
    tier.put(6,2);
    EXPECT(tier.mutations==m0+2);
    tier.touch(5,3);
    for(int v=0;v<200;v++)tier.begin();
    EXPECT(tier.freq[5]==1&&tier.peekVictimFreq(205)==0);
    tier.noteAccess(42);
    tier.noteAccess(42);
    EXPECT(tier.freq[42]==2);
}
int main(){
    try{
        layout();
        admission();
        decodeCachePolicy();
        std::cout<<"expert layout and empty-slot admission PASS\n";
    }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
}
