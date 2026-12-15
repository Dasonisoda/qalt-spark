#pragma once
struct arch_deepseek41 final:ArchRunner {
    Decoder* d;
    arch_deepseek41(const char* m,const char* q,const char* w,const char* p,int ctx,int gpu):
        ArchRunner(m,q,{"deepseek41",m,q,tc::L,tc::D,tc::N,tc::K,tc::H,tc::H,V,ctx}),
        d(decoder_open_ctx(w,p,gpu,"",ctx)){require(d!=nullptr,why);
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
        if(!d->draft||!d->layer)return 0;
        return d->pos>0&&d->draft->end==d->pos?2:1;
    }
    int propose(int x,int depth,float* logits,float* confidence){
        std::lock_guard<std::mutex> lock(d->guard);
        idle();
        require(status(nullptr,nullptr)==2&&d->pos+depth<d->maxCtx,"DeepSeek MTP unavailable");
        check(cudaSetDevice(0));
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
    int commit(int n){
        std::lock_guard<std::mutex> lock(d->guard);
        require(n>=1&&n<=pending,"invalid accepted DeepSeek prefix");
        check(cudaSetDevice(0));
        // The anchor was already admitted. Only actually consumed rows
        // may refresh resident experts or publish EAGLE taps.
        for(int i=0;i<n;i++){
            if(i&&d->t.turbo)for(int l=0;l<L;l++){
                auto& layer=d->t.stripe->layers[l];
                auto& r=reports[i*L+l];
                for(int k=0;k<K;k++)if(r.weight[k]>0){
                    layer.entries.touch(r.id[k],d->t.epoch);
                    layer.host.touch(r.id[k],d->t.epoch);
                }
            }
            if(d->draft)d->draft->publish(d->d+i,d->pos+i,d->history[d->pos+i]);
        }
        d->pos+=n;stats.tokens+=n;pending=0;
        return 0;
    }
    ~arch_deepseek41(){decoder_close(d);}
    int prepare_prefix(const int* x,int n) override{idle();return decoder_prepare_prefix(d,x,n);}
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
