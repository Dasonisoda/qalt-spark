#pragma once
namespace tc {
// Each grid row has its own score and ticket arrays. Pack results contiguously
// so one ordered D2H copy covers the entire verification/prefill window.
template<class T> __global__ void routeWindow(const T* bf,Work* work,const float* bias,Route* packed,const Byte* allowed=nullptr){
    auto& w=work[blockIdx.y];
    selectRoute(bf,w.x,w.score,bias,packed+blockIdx.y,&w.tickets,allowed);
}
// One router row per warp. Keep the scalar FMA and reduction order
// for each token, and rank only after every warp has published its score.
template<int M,class T>
__global__ void routeBatch(const T* bf,Work* w,int count){
    int row=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;
    float dot[M]{};
    for(int i=lane;i<D;i+=32){
        float a=routerValue(bf[row*D+i]);
        #pragma unroll
        for(int k=0;k<M;k++)if(k<count)dot[k]=fmaf(a,w[k].x[i],dot[k]);
    }
    #pragma unroll
    for(int k=0;k<M;k++)if(k<count){
        float t=sum32(dot[k]);
        if(!lane)w[k].score[row]=sqrtf(t>20.f?t:log1pf(expf(t)));
    }
}
__global__ void rankBatch(Work* w,const float* bias,Route* routes){
    rankRoute(w[blockIdx.x].score,bias,routes+blockIdx.x,nullptr);
}
struct Products {float v[B];};
// Eight quantized weights are decoded once for all positions using the row.
// Each position follows the scalar FMA and lane reduction order.
template<int Q,int Limit>
__device__ __forceinline__ Products together(const Byte* matrix,const float* const* x,int n,int row,int count){
    constexpr int bytes=Q==19?50:Q==29?56:Q==16?66:Q==17?74:Q==18?98:Q==22?82:176;
    int lane=threadIdx.x%32;
    Products sums{};
    for(int b=0;b<n/256;b++){
        float v[8];
        unpack8<Q>(matrix+(row*(n/256)+b)*bytes,lane,v);
        #pragma unroll
        for(int k=0;k<Limit;k++)if(k<count)sums.v[k]+=consume8(v,x[k]+b*256+lane*8);
    }
    #pragma unroll
    for(int k=0;k<Limit;k++)if(k<count)sums.v[k]=sum32(sums.v[k]);
    return sums;
}
template<int Q,bool gate,int Limit>
__global__ void grouped(const __grid_constant__ Group g,Work* works){
    int row=blockIdx.x*4+threadIdx.x/32;
    const Item& it=g.items[blockIdx.y];
    if(it.size==1){
        // Avoid per-position loops and register arrays on singleton routes.
        Work& w=works[it.pos[0]];
        int slot=it.slot[0];
        if constexpr(gate){
            auto z=gatePair<Q>(it.p[0],it.p[1],w.x,row);
            float a=fminf(z.x,10.f),b=fminf(10.f,fmaxf(-10.f,z.y));
            if(!(threadIdx.x%32))w.hidden[slot*H+row]=a*b/(1.f+expf(-a));
        }else{
            float y=rowdot<Q>(it.p[2],w.hidden+slot*H,H,row);
            if(!(threadIdx.x%32))w.parts[slot*D+row]=y;
        }
        return;
    }
    const float* x[Limit];
    #pragma unroll
    for(int k=0;k<Limit;k++){
        auto& w=works[it.pos[k]];
        x[k]=gate?w.x:w.hidden+it.slot[k]*H;
    }
    if constexpr(gate){
        // Decode both gate matrices per block. Every selected position
        // shares the weights, and each activation vector feeds both sums.
        constexpr int bytes=Q==19?50:Q==29?56:Q==16?66:Q==17?74:Q==18?98:Q==22?82:176;
        Products a{},b{};
        int lane=threadIdx.x%32;
        for(int t=0;t<D/256;t++){
            float g[8],u[8];
            int off=(row*(D/256)+t)*bytes;
            unpack8<Q>(it.p[0]+off,lane,g);unpack8<Q>(it.p[1]+off,lane,u);
            #pragma unroll
            for(int k=0;k<Limit;k++)if(k<it.size){
                auto v=x[k]+256*t+8*lane;
                a.v[k]+=consume8(g,v);b.v[k]+=consume8(u,v);
            }
        }
        #pragma unroll
        for(int k=0;k<Limit;k++)if(k<it.size){a.v[k]=sum32(a.v[k]);b.v[k]=sum32(b.v[k]);}
        if((threadIdx.x&31)==0){
            #pragma unroll
            for(int k=0;k<Limit;k++)if(k<it.size){
                float z=fminf(a.v[k],10.f),u=fminf(10.f,fmaxf(-10.f,b.v[k]));
                works[it.pos[k]].hidden[it.slot[k]*H+row]=z*u/(1.f+expf(-z));
            }
        }
    }else{
        auto a=together<Q,Limit>(it.p[2],x,H,row,it.size);
        if((threadIdx.x&31)==0){
            #pragma unroll
            for(int k=0;k<Limit;k++)if(k<it.size)works[it.pos[k]].parts[it.slot[k]*D+row]=a.v[k];
        }
    }
}
template<bool gate>
void dispatch(int type,const Group& g,int count,Work* w,cudaStream_t s){
    if(!count)return;
    dim3 grid((gate?H:D)/4,count);
    int width=1;
    for(int i=0;i<count;i++)width=std::max(width,g.items[i].size);
    switch(type){
#define SEND(Q) case Q: if(width<=2)grouped<Q,gate,2><<<grid,128,0,s>>>(g,w); \
                     else if(width<=5)grouped<Q,gate,5><<<grid,128,0,s>>>(g,w); \
                     else grouped<Q,gate,B><<<grid,128,0,s>>>(g,w);break
        SEND(13);SEND(16);SEND(17);SEND(18);SEND(19);SEND(22);SEND(29);
#undef SEND
        default:throw std::runtime_error("unknown grouped quantization");
    }
    check(cudaGetLastError());
}
template<int Limit=B>
__global__ void denseGroup(const Byte* p,const float* x0,float* y0,int n,int count,bool sliced){
    int row=blockIdx.x*4+threadIdx.x/32;
    const float* x[Limit];
    #pragma unroll
    for(int k=0;k<Limit;k++)x[k]=(const float*)((const Byte*)x0+sizeof(State)*k)+(sliced?4096*(row/1024):0);
    auto z=together<13,Limit>(p,x,n,row,count);
    #pragma unroll
    for(int k=0;k<Limit;k++)if(k<count&&!(threadIdx.x%32))
        ((float*)((Byte*)y0+sizeof(State)*k))[row]=z.v[k];
}
}
// A window owns a single route table per layer. The GPU cache protects the
// union of *all* requested experts before selecting any eviction targets.
struct Window {
    uint64_t unique=0,reused=0,avoided=0;
    struct Request {
        int id=0;
        tc::Item job;
        Byte* dst=nullptr;
        int ram=-1,slot=-1;
        uint64_t gpuAge=0,ramAge=0;
        bool hot=false,cpu=false;
    };
    void run(Twin& t,State* d,int l,int count,TwinResult* reports){
        auto& pool=*t.stripe;
        auto& layer=pool.layers[l];
        auto& v=layer.entries;auto& h=layer.host;
        auto s=t.compute.s;auto copy=t.transfer.s;
        auto epoch=++t.epoch;
        auto w=(Work*)t.workspace.ptr;
        auto reply=(Route*)t.reply.ptr;
        auto& first=reports[l];
        auto router=t.loadRouter(l,first);
        if(first.upload_bytes){t.ready.mark(copy);t.ready.block(s);}
        require(count>=1&&count<=B,"bad routing window");
        auto packed=reinterpret_cast<Route*>(w+B);
        auto bias=(float*)t.biases.ptr+l*N;
        auto launchRouter=[&](auto p){
            if(count>=2&&t.turbo){
                if(count<=4)routeBatch<4><<<N/4,128,0,s>>>(p,w,count);
                else routeBatch<B><<<N/4,128,0,s>>>(p,w,count);
                rankBatch<<<count,32,0,s>>>(w,bias,packed);
            }else routeWindow<<<dim3(N/4,count),128,0,s>>>(p,w,bias,packed);
        };
        if(t.routerType(l)==0)launchRouter((const float*)router);
        else launchRouter((const unsigned short*)router);
        check(cudaMemcpyAsync(reply,packed,count*sizeof(Route),cudaMemcpyDeviceToHost,s));
        if(t.cpuLimit)for(int k=0;k<count;k++)
            check(cudaMemcpyAsync((float*)t.cpuData->ptr+k*D,w[k].x,D*4,cudaMemcpyDeviceToHost,s));
        t.selected.mark(s);
        Group shared{};
        for(int a=0;a<3;a++)shared.items[0].p[a]=t.load(t.index.matrix(l,N,a),first);
        for(int k=0;k<count;k++)shared.items[0].add(k,K);
        if(first.upload_bytes){t.ready.mark(copy);t.ready.block(s);}
        auto execute=[&](int a,int b,const Group& g,int n){
            if(t.mmq){fastExperts<true>(a,g,n,w,s);fastExperts<false>(b,g,n,w,s);}
            else{dispatch<true>(a,g,n,w,s);dispatch<false>(b,g,n,w,s);}
        };
        execute(13,13,shared,1);
        t.selected.await();
        bool dynamic=pool.policy.floor<K;
        // Future draft rows cannot add experts to an earlier token.
        if(dynamic&&t.turbo){
            for(int i=0;i<count;i++)pool.policy.select(layer,reply+i,1);
        }else if(dynamic)pool.policy.select(layer,reply,count);
        Request req[U]{};
        int total=0;
        layer.begin();pool.bypassed=0;
        for(int k=0;k<count;k++){
            auto& out=reports[k*L+l];
            if(k)out.vram_hits+=4;
            for(int e=0;e<K;e++){
                int id=reply[k].id[e];
                require(id>=0&&id<N&&std::isfinite(reply[k].w[e]),"invalid verification route");
                for(int m=0;m<e;m++)require(out.id[m]!=id,"duplicate expert");
                out.id[e]=id;out.weight[e]=reply[k].w[e];
                if(dynamic&&!out.weight[e])continue;
                int i=0;while(i<total&&req[i].id!=id)++i;
                auto& r=req[i];
                if(i==total){r.id=id;++total;}
                else{out.vram_hits+=3;reused++;avoided+=layer.bytes;}
                r.job.add(k,e);
            }
        }
        unique+=total;
        int overflow=total-int(v.size());
        require(overflow<=pool.extraCount,"increase GPU cache for verification");
        for(int i=0;i<total;i++){
            auto& r=req[i];auto& out=reports[r.job.pos[0]*L+l];
            // Pin tentative hits only for this dispatch. Restore both ages
            // after slot reservation. Only commit() trains the decode LFU.
            bool tentative=t.turbo&&r.job.pos[0]>0;
            int slot=r.slot=tentative?v.loc[r.id]:v.touch(r.id,epoch);
            if(!tentative&&slot<0&&pool.tinyLfu)v.noteAccess(r.id);
            r.ram=tentative?h.loc[r.id]:h.touch(r.id,epoch);
            if(tentative){
                if(slot>=0){r.gpuAge=v.slots[slot].used;v.slots[slot].used=epoch;}
                if(r.ram>=0){r.ramAge=h.slots[r.ram].used;h.slots[r.ram].used=epoch;}
            }
            t.routedCount+=r.job.size;
            t.routedHits+=r.job.size-(slot<0);
            t.routedRam+=slot<0&&r.ram>=0;
            pool.incoming[i]=nullptr;
            if(slot>=0){
                r.hot=true;r.dst=layer.device+slot*layer.bytes;
                out.vram_hits+=3;
            }else if(r.ram>=0){
                pool.incoming[i]=layer.cpuPtr(r.ram);
                out.ram_hits+=3;
            }
        }
        HostWorker::Job host[3];
        Request* target[3];
        int nh=0;
        // A shared route is always cheaper to decode once on GPU.
        for(int i=0;i<total&&nh<t.cpuLimit;i++){
            auto& r=req[i];
            if(r.hot||r.ram<0||r.job.size!=1)continue;
            auto p=pool.incoming[i];
            auto data=(float*)t.cpuData->ptr;
            r.cpu=true;target[nh]=&r;
            host[nh]={p,p+layer.offset[1],p+layer.offset[2],data+r.job.pos[0]*D,data+(B+nh)*D};
            nh++;
        }
        Group jobs{};int used=0;
        auto launch=[&](){
            if(!used)return;
            execute(t.index.expert[l][0].type,t.index.expert[l][2].type,jobs,used);
            used=0;
        };
        int pending[U],misses=0;
        for(int i=0;i<total;i++){
            auto& r=req[i];
            if(r.cpu)continue;
            if(!r.hot){pending[misses++]=i;continue;}
            for(int a=0;a<3;a++)r.job.p[a]=r.dst+layer.offset[a];
            jobs.items[used++]=r.job;
        }
        if(nh)t.worker->begin(host,nh,t.index.expert[l][0].type,t.index.expert[l][2].type);
        auto consume=[&](int i){
            auto& job=req[i].job;
            reports[job.pos[0]*L+l].upload_bytes+=layer.bytes;
            jobs.items[used++]=job;
            // The wait captures this recording, even when ready is
            // subsequently recorded for another expert.
            t.ready.mark(copy);t.ready.block(s);launch();
        };
        // Only the anchor is guaranteed to be consumed. Draft-only misses
        // use the existing pinned slab and device ring, never an LFU slot.
        // A stream dependency guards ring reuse without a host barrier.
        int next=0;
        do{
            int begin=next,lane=0;
            if(begin){t.ready.mark(s);t.ready.block(copy);}
            while(next<misses){
                int i=pending[next];
                auto& r=req[i];
                auto& report=reports[r.job.pos[0]*L+l];
                if(t.turbo&&r.job.pos[0]>0){
                    if(lane==pool.extraCount)break;
                    r.dst=pool.destination[i]=pool.extraSlots+lane++*12*MiB;
                    if(r.ram<0){
                        report.reads+=3;report.disk_bytes+=layer.bytes;
                        pool.incoming[i]=pool.buffer()+i*layer.bytes;
                        pool.enqueue(layer,r.id,i,pool.incoming[i]);
                    }
                }else{
                    int extra=overflow>0?--overflow:-1;
                    r.dst=pool.reserveSlot(layer,r.id,i,epoch,report,extra);
                    if(extra>=0)lane=std::max(lane,extra+1);
                }
                for(int a=0;a<3;a++)r.job.p[a]=r.dst+layer.offset[a];
                next++;
            }
            require(next>begin||!misses,"missing speculative DMA ring");
            if(!begin){
                if(t.turbo)for(int i=0;i<total;i++){
                    auto& r=req[i];
                    if(!r.job.pos[0])continue;
                    if(r.slot>=0)v.slots[r.slot].used=r.gpuAge;
                    if(r.ram>=0)h.slots[r.ram].used=r.ramAge;
                }
                launch();
            }
            for(int j=begin;j<next;j++){
                int i=pending[j];
                if(req[i].ram<0)continue;
                pool.sendPart(l,i,copy,0,layer.bytes);
                consume(i);
            }
            pool.drain(l,total,copy,t.prof,consume);
        }while(next<misses);
        if(nh){
            t.joinCpu(nh,l);
            for(int i=0;i<nh;i++){
                auto& job=target[i]->job;
                int k=job.pos[0];
                check(cudaMemcpyAsync(w[k].parts+job.slot[0]*D,host[i].output,D*4,cudaMemcpyHostToDevice,s));
                reports[k*L+l].upload_bytes+=(D+(t.mmq?0:2*H))*4;
            }
        }
        for(int k=0;k<count;k++){
            if(dynamic)combineSelected<<<D/256,256,0,s>>>(w[k].parts,reply[k],d[k].ff);
            else combine<<<D/256,256,0,s>>>(w[k].parts,packed+k,d[k].ff);
        }
        check(cudaGetLastError());
    }
};
