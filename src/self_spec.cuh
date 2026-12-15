#pragma once
namespace tc {
// The draft only observes the slot map. No aging, reserve, eviction,
// disk queue or transfer-stream operation is permitted in this path.
struct ResidentMap {
    const Byte* base;
    size_t bytes,up,down;
    int loc[N];
};
struct SpecResult {int token,hits;float probability;};
struct CachedRows {const Byte* row[24]{};};
__global__ void fetchCached(State* d,CachedRows rows){
    int j=blockIdx.x,k=threadIdx.x;
    auto p=rows.row[j];
    if(k<144)d->eg[j*144+k]=p?p[k]:0;
}
__global__ void mappedEmbedding(State* d,const Byte* p){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<sizeof(d->embed))d->embed[i]=p[i];
}
__global__ void residentSelect(const __grid_constant__ ResidentMap map,Route* route,Jobs* jobs,SpecResult* stats){
    float sum=0;
    for(int i=0;i<K;i++){
        int slot=map.loc[route->id[i]];
        if(slot<0){
            jobs->p[i][0]=nullptr;route->w[i]=0;
        }else{
            auto p=map.base+slot*map.bytes;
            jobs->p[i][0]=p;jobs->p[i][1]=p+map.up;jobs->p[i][2]=p+map.down;
            sum+=route->w[i];stats->hits++;
        }
    }
    if(sum>0)for(int i=0;i<K;i++)route->w[i]*=1.5f/sum;
}
template<int Q,bool gate>
__global__ void residentGemv(const Jobs* jobs,Work* w){
    int e=blockIdx.y,r=blockIdx.x*4+threadIdx.x/32;
    auto p=jobs->p[e];
    if(!p[0])return;
    if constexpr(gate){
        auto ab=gatePair<Q>(p[0],p[1],w->x,r);
        float a=fminf(10.f,ab.x),b=fminf(10.f,fmaxf(-10.f,ab.y));
        if(!(threadIdx.x%32))w->hidden[e*H+r]=a*b/(1.f+expf(-a));
    }else{
        float z=rowdot<Q>(p[2],w->hidden+e*H,H,r);
        if(!(threadIdx.x%32))w->parts[e*D+r]=z;
    }
}
template<bool gate>
void runResident(int type,const Jobs* p,Work* w,cudaStream_t s){
    dim3 grid((gate?H:D)/4,K);
    switch(type){
#define SEND(Q) case Q: residentGemv<Q,gate><<<grid,128,0,s>>>(p,w);break
        SEND(16);SEND(17);SEND(18);SEND(19);SEND(22);SEND(29);
#undef SEND
        default:throw std::runtime_error("unsupported draft type");
    }
}
__global__ void residentSum(Work* w,float* out){
    int i=blockIdx.x*256+threadIdx.x;
    float y=w->parts[K*D+i];
    for(int e=0;e<K;e++)if(w->route.w[e]>0)y=fmaf(w->parts[e*D+i],w->route.w[e],y);
    out[i]=y;
}
__global__ void draftProbability(State* d,SpecResult* reply){
    if(d->winner<0){if(!threadIdx.x)reply->token=-1;return;}
    float peak=d->head[d->winner],z=0;
    for(int i=threadIdx.x;i<V;i+=256)z+=expf(d->head[i]-peak);
    float total=reduce(z);
    if(!threadIdx.x){reply->token=d->winner;reply->probability=1.f/total;}
}
inline const Byte* residentWeight(Twin& t,Ref ref){
    int i=t.gpu.find(ref);
    require(i>=0,"draft before exact prefill");
    return t.gpu.at(i);
}
inline void draftFfn(Twin& t,State* d,int l,SpecResult* reply){
    auto s=t.compute.s;
    auto w=(Work*)t.workspace.ptr;
    auto& layer=t.stripe->layers[l];
    auto router=residentWeight(t,t.index.router[l]);
    routeOne(router,t.index.router[l].type,w->x,w->score,(float*)t.biases.ptr+l*N,&w->route,&w->tickets,s);
    ResidentMap map{layer.device,layer.bytes,layer.offset[1],layer.offset[2]};
    std::copy_n(layer.entries.loc,N,map.loc);
    // In device decode, Work::in is unused after mixNorm has produced x.
    static_assert(sizeof(Jobs)<=sizeof(Work::in));
    auto jobs=(Jobs*)w->in;
    residentSelect<<<1,1,0,s>>>(map,&w->route,jobs,reply);
    Jobs shared{};
    for(int i=0;i<3;i++)shared.p[K][i]=residentWeight(t,t.index.matrix(l,N,i));
    project<true>(13,shared,K,1,w,s);project<false>(13,shared,K,1,w,s);
    runResident<true>(t.index.expert[l][0].type,jobs,w,s);
    runResident<false>(t.index.expert[l][2].type,jobs,w,s);
    residentSum<<<D/256,256,0,s>>>(w,d->ff);
}
}