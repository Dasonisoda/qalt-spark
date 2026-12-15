#pragma once
// Called between decoder steps only. Reuse the idle selector scratch to
// gather the physical ring into one transfer. No persistent GPU allocation.
namespace kvstate {
constexpr int rewindRows=16; // terminal token replay + short template edits
constexpr int maxRows=W+rewindRows;
constexpr int ringLayers=L+3; // main L layers + 3 DSpark draft layers
static_assert(ringLayers*maxRows*sizeof(FP8Row)+3*(rewindRows/2+1)*sizeof(Pair)<=sizeof(Timeline::selected));
struct Header {
    uint32_t magic,version,quant,ctx,pos,floor;
    int rows()const{return std::min(int(pos),int(pos-floor)+W);}
    int pairs()const{return int((pos+1)/2-floor/2);}
    size_t tail()const{return ringLayers*rows()*sizeof(FP8Row)+3*pairs()*sizeof(Pair);}
    size_t size()const{return sizeof(Header)+pos*sizeof(int)+Banks::bytes(pos)+tail();}
};
static Header header(Decoder* d){
    require(!d->t.poisoned&&(!d->draft||d->layer)&&!d->dump&&!d->t.prof.events[0],"unsupported KV session");
    uint32_t quant=2166136261u;
    for(auto& layer:d->t.index.expert)for(auto& ref:layer)quant=(quant^ref.type)*16777619u;
    return {0x544c4151,1,quant,unsigned(d->maxCtx),unsigned(d->pos),
            unsigned(std::max(d->liveFloor,d->pos-rewindRows))};
}
template<bool restore>
__global__ void pack(Timeline* kv,int end,int rows,int pairs){
    int b=blockIdx.x;
    auto target=(int4*)kv->selected;
    int4* source;
    int n=sizeof(FP8Row)/16;
    if(b<ringLayers*rows){
        int at=end-1-b%rows;
        source=(int4*)&kv->ring[b/rows][at%RING_CAP];
        target+=b*n;
    }else{
        b-=ringLayers*rows;target+=ringLayers*rows*n;
        n=sizeof(Pair)/16;
        int at=(end-1)/2-b%pairs;
        source=(int4*)&kv->prior[b/pairs][at%(RING_CAP/2)];
        target+=b*n;
    }
    for(int i=threadIdx.x;i<n;i+=blockDim.x){
        if(restore)source[i]=target[i];else target[i]=source[i];
    }
}
template<bool restore>
static void transfer(Decoder* d,Byte* host,Header h){
    auto stream=d->t.compute.s;
    auto copy=[&](void* device,size_t bytes){
        if(!bytes)return;
        if(restore)check(cudaMemcpyAsync(device,host,bytes,cudaMemcpyHostToDevice,stream));
        else check(cudaMemcpyAsync(host,device,bytes,cudaMemcpyDeviceToHost,stream));
        host+=bytes;
    };
    for(int j=0;j<4;j++){
        int n=j==3?h.pos:h.pos/2;
        copy(d->store.banks.longkv[j],n*sizeof(NVRow));
        copy(d->store.banks.indexKeys[j],n*sizeof(IndexKey));
    }
    if(h.pos){
        auto kv=d->timeline;
        if(restore)copy(kv->selected,h.tail());
        pack<restore><<<ringLayers*h.rows()+3*h.pairs(),64,0,stream>>>(kv,h.pos,h.rows(),h.pairs());
        check(cudaGetLastError());
        if(!restore)copy(kv->selected,h.tail());
    }
    check(cudaStreamSynchronize(stream));
}
}
extern "C" size_t decoder_kv_export_size(Decoder* d){
    try{
        why.clear();require(d,"null decoder");
        std::lock_guard<std::mutex> lock(d->guard);
        return kvstate::header(d).size();
    }catch(const std::exception& e){why=e.what();return 0;}
}
extern "C" int decoder_kv_export(Decoder* d,void* buf,size_t cap){
    try{
        why.clear();require(d&&buf,"bad KV export");
        std::lock_guard<std::mutex> lock(d->guard);
        auto h=kvstate::header(d);
        require(cap>=h.size(),"short KV buffer");
        check(cudaSetDevice(0));
        auto ids=(Byte*)buf+sizeof(h);
        std::memcpy(buf,&h,sizeof(h));
        std::memcpy(ids,d->history.data(),h.pos*sizeof(int));
        kvstate::transfer<false>(d,ids+h.pos*sizeof(int),h);
        return 0;
    }catch(const std::exception& e){why=e.what();return -1;}
}
extern "C" int decoder_kv_import(Decoder* d,const void* buf,size_t len){
    try{
        why.clear();require(d&&buf&&len>=sizeof(kvstate::Header),"short KV header");
        std::lock_guard<std::mutex> lock(d->guard);
        auto expected=kvstate::header(d);
        kvstate::Header h;
        std::memcpy(&h,buf,sizeof(h));
        require(h.magic==expected.magic&&h.version==expected.version&&h.quant==expected.quant&&
                h.ctx==expected.ctx&&h.pos<=h.ctx&&h.floor<=h.pos&&h.pos-h.floor<=kvstate::rewindRows&&
                h.size()==len,"incompatible KV state");
        auto ids=(const Byte*)buf+sizeof(h);
        std::vector<int> history(h.pos);
        if(h.pos)std::memcpy(history.data(),ids,h.pos*sizeof(int));
        for(int id:history)if(id<0||id>=V)throw std::runtime_error("invalid KV token");
        check(cudaSetDevice(0));
        try{
            // As in reset(), unpublished absolute positions are overwritten
            // before use. Drop old checkpoints and invalidate speculative IDs.
            // Engram reads are keyed by immutable model offsets, so their
            // host cache remains valid across timelines.
            d->pos=d->liveFloor=0;
            if(d->draft)d->draft->reset();
            if(d->spark){d->sparkPos=-1;d->sparkSeededPos=-1;}
            d->trimCheckpoints(0);
            kvstate::transfer<true>(d,const_cast<Byte*>(ids)+h.pos*sizeof(int),h);
            std::copy(history.begin(),history.end(),d->history.begin());
            std::fill(d->history.begin()+h.pos,d->history.end(),-1);
            d->restorePos(h.pos);d->liveFloor=h.floor;
        }catch(...){d->t.poisoned=true;throw;}
        return 0;
    }catch(const std::exception& e){why=e.what();return -1;}
}
extern "C" void* decoder_host_alloc(size_t bytes){
    void* p=nullptr;
    if(!bytes||cudaMallocHost(&p,bytes)!=cudaSuccess){cudaGetLastError();return nullptr;}
    return p;
}
extern "C" void decoder_host_free(void* p){if(p)cudaFreeHost(p);}
extern "C" int decoder_set_policy(Decoder* d,int preset,int budget,int tensor){
    try{
        why.clear();require(d,"null decoder");
        std::lock_guard<std::mutex> lock(d->guard);
        require(!d->t.poisoned&&d->t.stripe&&preset>=0&&preset<=2&&
                (budget==-2||budget==-1||budget==0||budget==16)&&(tensor==0||tensor==1)&&
                (preset||(!tensor&&budget==-2)),"invalid policy");
        auto layer=d->layer.get();
        require((layer||budget==-2)&&(!tensor||(layer&&layer->tensor)),"prefill unavailable");
        if(budget>=0)require(qalt_os::env_has("TC_PREWARM_RAM"),"requires prewarm");
        if(layer){
            if(!tensor&&layer->tc)d->parked=std::move(layer->tc);
            if(tensor&&d->parked)layer->tc=std::move(d->parked);
            layer->capacity=tensor?CHUNK:256;
            layer->zero=budget!=-2;
            layer->cap=std::max(-1,budget);
        }
        auto& p=d->t.stripe->policy;
        p.floor=preset==0?K:preset==1?3:2;
        p.cap=preset==2?0:K;
        p.tau=preset==0?0.f:preset==1?.55f:.40f;
        p.ram=preset==0?0.f:preset==1?.70f:.55f;
        return 0;
    }catch(const std::exception& e){why=e.what();return -1;}
}
