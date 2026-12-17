#pragma once
struct arch_deepseek41 final:ArchRunner {
    Decoder* d;
    arch_deepseek41(const char* m,const char* q,const char* w,const char* p,int ctx,int gpu,int ram):
        ArchRunner(m,q,{"deepseek41",m,q,tc::L,tc::D,tc::N,tc::K,tc::H,tc::H,V,ctx}),
        d(openDecoder(w,p,gpu,"",ctx,ram)){require(d!=nullptr,why);
        stats.kv_bytes=sizeof(Timeline)+Banks::bytes(ctx);
        initial=requested();
        d->t.turbo=(!std::strcmp(q,"IQ2_XS")||!std::strcmp(q,"IQ2_XXS"))&&d->layer&&d->t.stripe->extraCount>0;
        if(d->t.turbo){
            d->graphs=true;
            d->t.mmq=d->t.stripe->policy.floor<K;
        }
    }
    uint64_t initial=0;
    uint64_t requested()const{
        auto bytes=d->lookups.file.requestedBytes;
        if(d->t.stripe)for(auto& disk:d->t.stripe->disks)bytes+=disk.requestedBytes;
        return bytes;
    }
    QaltStats snapshot()const override{
        QaltStats result=stats;
        result.disk_bytes=requested()-initial;
        if(d->t.stripe)for(auto& layer:d->t.stripe->layers){
            for(auto& e:layer.entries.slots)if(e.id>=0){result.gpu_experts++;result.gpu_bytes+=layer.bytes;}
            for(auto& e:layer.host.slots)if(e.id>=0){result.host_experts++;result.host_bytes+=layer.bytes;}
        }
        return result;
    }
    TwinResult reports[B*L]{};
    int pending=0;
    void idle()const{require(!pending&&!d->t.poisoned,"pending or failed DeepSeek verifier");}
    int status(uint64_t* hits,uint64_t* routes)const{
        if(hits)*hits=d->t.routedHits;
        if(routes)*routes=d->t.routedCount;
        if(d->spark&&d->layer)return d->pos>0?2:1;
        if(!d->draft||!d->layer)return 0;
        return d->pos>0&&d->draft->end==d->pos?2:1;
    }
    int propose(int x,int depth,float* logits,float* confidence){
        std::lock_guard<std::mutex> lock(d->guard);
        idle();
        require(status(nullptr,nullptr)==2&&depth>=0&&depth<d->maxCtx-d->pos,"DeepSeek MTP unavailable");
        check(cudaSetDevice(0));
        if(d->spark){
            require(!logits,"DSpark returns greedy tokens and confidence only");
            if(depth==0&&(d->sparkPos!=d->pos||d->sparkAnchor!=x)){
                // The previous committed row already seeded pos-1. x is
                // the unverified anchor at pos, not another committed row.
                require(x>=0&&x<V&&d->sparkSeededPos==d->pos-1,"invalid DSpark anchor");
                int n=std::min({tc::T,d->maxCtx-d->pos-1,d->t.stripe->width-1});
                require(n>0,"no room to verify DSpark proposals");
                d->sparkPos=-1;
                d->written(d->pos+tc::T); // Even a short head writes five draft KV rows.
                d->spark->propose(d->embeddings.ptr,d->head,d->pos,x,n,d->sparkOut,d->sparkConf);
                d->sparkCount=n;d->sparkAnchor=x;d->sparkPos=d->pos;
            }
            require(d->sparkPos==d->pos&&depth<d->sparkCount,"invalid DSpark depth");
            if(confidence)*confidence=d->sparkConf[depth];
            return d->sparkOut[depth];
        }
        return d->draft->next(d->pos,x,depth,logits,confidence);
    }
    int verify(const int* x,int n,float* logits,int* choices){
        std::lock_guard<std::mutex> lock(d->guard);
        idle();
        check(cudaSetDevice(0));
        uint64_t reuse[3];
        try{pending=d->window(x,n,true,choices,reports,reuse,false,true,logits);}
        catch(...){d->t.poisoned=true;throw;}
        return 0;
    }
    int verifySample(const int* x,int n,double temp,double top_p,const double* u_rand,
                     const QaltPenalties* penalties,int* emitted,int* matched,int* u_consumed){
        std::lock_guard<std::mutex> lock(d->guard);
        idle();
        tc::SamplePenalties sp{};
        const tc::SamplePenalties* spPtr=nullptr;
        if(penalties){
            sp={penalties->ids,penalties->counts,penalties->count,penalties->new_draft_mask,
                penalties->presence,penalties->frequency,penalties->repetition};
            spPtr=&sp;
        }
        tc::validateSampleArgs(x,n,V,temp,top_p,u_rand,spPtr,emitted,matched);
        check(cudaSetDevice(0));
        uint64_t reuse[3];
        Decoder::SampleRequest req{temp,top_p,u_rand,spPtr,emitted,matched,u_consumed,0};
        try{pending=d->window(x,n,true,nullptr,reports,reuse,false,true,nullptr,&req);}
        catch(...){d->t.poisoned=true;throw;}
        return req.emittedCount;
    }
    int commit(int n){
        std::lock_guard<std::mutex> lock(d->guard);
        require(n>=1&&n<=pending,"invalid accepted DeepSeek prefix");
        check(cudaSetDevice(0));
        // The anchor was already admitted. Only actually consumed rows
        // may refresh resident experts or publish draft taps.
        for(int i=0;i<n;i++){
            if(i&&d->t.turbo)for(int l=0;l<L;l++){
                auto& layer=d->t.stripe->layers[l];
                auto& r=reports[i*L+l];
                for(int k=0;k<K;k++)if(r.weight[k]>0){
                    if(layer.entries.touch(r.id[k],d->t.epoch)<0&&d->t.stripe->tinyLfu)
                        layer.entries.noteAccess(r.id[k]);
                    layer.host.touch(r.id[k],d->t.epoch);
                }
            }
            if(d->spark)d->seedSpark(d->d+i,d->pos+i);
            if(d->draft)d->draft->publish(d->d+i,d->pos+i,d->history[d->pos+i]);
        }
        d->pos+=n;stats.tokens+=n;pending=0;
        return 0;
    }
    ~arch_deepseek41(){decoder_close(d);}
    int prepare_prefix(const int* x,int n) override{idle();return decoder_prepare_prefix(d,x,n);}
    int prefillSegment(const int* x,int n,float* y,int (*progress)(int)){
        std::lock_guard<std::mutex> lock(d->guard);
        idle();
        require(d->layer&&d->layer->tc&&d->t.turbo&&!d->spark&&!d->draft&&
                n<=d->maxCtx-d->pos,"CED requires target-only DeepSeek tensor prefill");
        static_assert(L==40&&W==128&&RING_CAP==256);
        check(cudaSetDevice(0));
        int start=d->pos,end=start+n,split=tc::cedSplit(start,end,CHUNK);
        bool ahead=n>CHUNK&&qalt_os::env_str("TC_SPARK_READ_AHEAD")=="1";
        if(ahead){
            // Hashing the next chunk needs an immutable, validated token span.
            for(int i=0;i<n;i++)require(x[i]>=0&&x[i]<V,"bad prompt id");
            std::copy_n(x,n,d->history.data()+start);
            if(!d->nextEngram)d->nextEngram=std::make_unique<Arena>(2*CHUNK*sizeof(State::eg),true);
        }
        std::vector<TwinResult> rows(std::min(n,CHUNK)*L);
        try{
            while(d->pos<end){
                int at=d->pos,count=std::min(end-at,CHUNK-at%CHUNK);
                if(at==split&&split>start){
                    // Stale keys from previous requests must not seed the tail.
                    // The initial rows age out before the retained boundary.
                    check(cudaMemsetAsync(d->timeline->ring+21,0,(L-21)*sizeof(d->timeline->ring[0]),d->t.compute));
                }
                uint64_t reuse[3];
                d->prefill(x+(at-start),count,y,rows.data(),reuse,at<split,
                           split==start||at+count==end,ahead&&at>start,
                           ahead?std::min(CHUNK,end-at-count):0);
                if(progress&&progress(d->pos-start)){
                    d->reset();
                    return -2;
                }
            }
        }catch(...){d->t.poisoned=true;throw;}
        stats.tokens+=n;
        return split-start;
    }
    int prefill(const int* x,int n,float* y,TwinResult* r,uint64_t* s) override{idle();int rc=decoder_prefill(d,x,n,y,r,s);if(rc>=0)stats.tokens+=n;return rc;}
    int eval(const int* x,int n,float* y) override{idle();int rc=decoder_eval(d,x,n,y);if(rc==0)stats.tokens++;return rc;}
    int step(int x,TwinResult* r) override{idle();int rc=decoder_step(d,x,0,r);if(rc==-2)stats.tokens++;return rc;}
    int finish_turn() override{idle();return decoder_finish_turn(d);}
    int reset() override{pending=0;return decoder_reset(d);}
    int set_policy(int p,int b,int t) override{
        idle();int rc=decoder_set_policy(d,p,b,t);
        if(!rc&&d->t.turbo)d->t.mmq=p!=0;
        return rc;
    }
    size_t kv_size() override{if(pending)return 0;return decoder_kv_export_size(d);}
    int kv_export(void* b,size_t n) override{idle();return decoder_kv_export(d,b,n);}
    int kv_import(const void* b,size_t n) override{idle();return decoder_kv_import(d,b,n);}
};
