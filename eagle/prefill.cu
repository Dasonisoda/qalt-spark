// One model, one cache slice for all 384 routed experts of the current layer.
// Preserve only the four residual streams, mix and sequence-private timeline.
#include "../src/core.cu"
#include <iostream>
struct Carry { float h[4*D]; Mix mix; };
struct Doc { std::vector<int> ids; size_t start; };
int main(int argc,char** argv) try {
    require(argc==3 && std::string(argv[1])=="--dump-prefill","--dump-prefill NEWFILE < token_ids");
    std::vector<Doc> docs;
    size_t total=0;
    int n;
    while(std::cin>>n){
        require(n>0&&n<=CTX&&total+n<=50000&&docs.size()<200,"invalid sequence size or batch");
        Doc doc{std::vector<int>(n),total};
        for(int& id:doc.ids)require(bool(std::cin>>id)&&id>=0&&id<V,"invalid ID");
        docs.push_back(std::move(doc));total+=n;
    }
    require(total&&std::cin.eof(),"invalid token stream");
    auto start=Profile::Clock::now();
    auto elapsed=[&]{return std::chrono::duration<double>(Profile::Clock::now()-start).count();};
    HiddenWriter out(std::filesystem::u8path(argv[2]).c_str());
    auto model=getenv("TC_MODEL_DIR"),aux=getenv("TC_AUX_DIR");
    require(model&&aux,"use extract.py to validate package");
    auto dec=std::make_unique<Decoder>(model,aux,6656,nullptr);
    auto& t=dec->t;
    auto& pool=*t.stripe;
    require(!t.mmq&&!pool.streaming&&!dec->dump&&!t.cpuLimit&&pool.layers[0].host.empty(),"unexpected runtime flags");
    auto base=pool.layers[0].device;
    Arena states(total*sizeof(Carry)),timelines(docs.size()*sizeof(Timeline));
    std::unique_ptr<Arena> taps;
    if(out.multi)taps=std::make_unique<Arena>(total*2*D*sizeof(float));
    auto carry=(Carry*)states.ptr;
    auto s=t.compute.s;
    auto d=dec->d;
    check(cudaMemsetAsync(timelines.ptr,0,docs.size()*sizeof(Timeline),s));
    std::cerr<<"positions "<<total<<" documents "<<docs.size()<<" loaded "<<elapsed()<<"\n";
    for(int l=0;l<L;++l){
        auto& layer=pool.layers[l];
        require(size_t(base-t.gpu.data.ptr)+layer.bytes*N<=6656*MiB/unit*unit,"layer overflow");
        layer.device=base;
        layer.entries.slots.resize(N);
        auto& b=dec->blocks[l];
        Window win;
        for(size_t z=0;z<docs.size();z++){
            auto& doc=docs[z];
            dec->timeline=((Timeline*)timelines.ptr)+z;
            if(b.eg){
                // The production cache is sized for a single context. Don't
                // let earlier documents saturate its open-addressed table.
                dec->lookups.clear();
                for(size_t i=0;i<doc.ids.size();++i)dec->history[i]=dec->remap[doc.ids[i]];
            }
            for(int p=0;p<int(doc.ids.size());p+=B){
                int count=std::min(B,int(doc.ids.size())-p);
                dec->pos=p;
                auto c=carry+doc.start+p;
                int j=l==1?0:1;
                if(b.eg)for(int i=0;i<count;i++)
                    dec->forRows(j,p+i,[&](int col,uint64_t off){dec->lookups.issue(j,i,col,off);});
                for(int i=0;i<count;i++){
                    if(!l){
                        auto ptr=dec->embeddings.ptr+doc.ids[p+i]*sizeof(State::embed);
                        check(cudaMemcpyAsync(d[i].embed,ptr,sizeof(State::embed),cudaMemcpyHostToDevice,s));
                        embed<<<20,256,0,s>>>(d+i);
                    }else{
                        check(cudaMemcpyAsync(d[i].h,c[i].h,sizeof(c[i].h),cudaMemcpyDeviceToDevice,s));
                        check(cudaMemcpyAsync(&d[i].b,&c[i].mix,sizeof(Mix),cudaMemcpyDeviceToDevice,s));
                    }
                    if(b.eg)dec->engram(b,j,i);
                }
                dec->attention(l,b,count);
                TwinResult reports[B*L]{};
                win.run(t,d,l,count,reports);
                for(int i=0;i<count;i++){
                    expand<<<20,256,0,s>>>(d[i].h,&d[i].b,d[i].ff);
                    if(taps&&(l==37||l==38)){
                        tap_mean<<<20,256,0,s>>>(d+i,0);
                        auto dst=(float*)taps->ptr+((doc.start+p+i)*2+l-37)*D;
                        check(cudaMemcpyAsync(dst,d[i].taps,D*sizeof(float),cudaMemcpyDeviceToDevice,s));
                    }
                    if(l<L-1){
                        check(cudaMemcpyAsync(c[i].h,d[i].h,sizeof(c[i].h),cudaMemcpyDeviceToDevice,s));
                        check(cudaMemcpyAsync(&c[i].mix,&d[i].b,sizeof(Mix),cudaMemcpyDeviceToDevice,s));
                    }else{
                        collapse<<<20,256,0,s>>>(d[i].h,&d[i].b,d[i].x);
                        norm<<<1,256,0,s>>>(d[i].x,dec->out_norm,D);
                    }
                }
                if(l==L-1){
                    dec->matrix(dec->head,d->x,d->head,D,V,count);
                    auto ids=(int*)dec->winners.ptr;
                    for(int i=0;i<count;i++){
                        greedy<<<1,512,0,s>>>(d+i);
                        check(cudaMemcpyAsync(ids+i,&d[i].winner,4,cudaMemcpyDeviceToHost,s));
                    }
                    check(cudaStreamSynchronize(s));
                    for(int i=0;i<count;i++){
                        require(ids[i]>=0,"invalid winner");
                        auto ptr=taps?(float*)taps->ptr+(doc.start+p+i)*2*D:nullptr;
                        out.append(d+i,doc.ids[p+i],ids[i],ptr);
                    }
                }
            }
        }
        check(cudaStreamSynchronize(s));
        std::cerr<<"layer "<<l+1<<" elapsed "<<elapsed()<<" s\n";
    }
    std::cerr<<"total "<<elapsed()<<" s rate "<<total/elapsed()<<" tok/s\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
