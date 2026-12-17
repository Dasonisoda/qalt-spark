#pragma once
#include <filesystem>
#include <future>
#include "spark.cuh"
#include "eagle.cuh"
#include "engram.hpp"
#include "ced_prefill.hpp"
#include "layer_prefill.cuh"
#include "self_spec.cuh"
#include "spark_sample.cuh"
#include "spark_dispatch.cuh"
#include "hidden.hpp"
#ifdef TWIN_BLAS
#include "blas.cuh"
#endif
// Store only the previous window and the unpaired compressor inputs.
// Pack into one DMA transfer even when the circular window straddles zero.
struct Snapshot {
    FP8Row ring[L+3][W];
    Pair pending[3];
};
template<bool restore>
__global__ void copyWindow(Timeline* kv,Snapshot* cp,int end){
    int r=blockIdx.x%W,l=blockIdx.x/W,i=threadIdx.x;
    if(l<L+3){
        int at=end-1-r;
        if(at<0||i>=sizeof(FP8Row)/16)return;
        auto a=(int4*)&kv->ring[l][at%RING_CAP];
        auto b=(int4*)&cp->ring[l][r];
        if(restore)a[i]=b[i];else b[i]=a[i];
    }else if((end&1)&&r<3){
        auto a=(int4*)&kv->prior[r][(end/2)%(RING_CAP/2)];
        auto b=(int4*)&cp->pending[r];
        for(;i<sizeof(Pair)/16;i+=blockDim.x){
            if(restore)a[i]=b[i];else b[i]=a[i];
        }
    }
}
// Load each BF16 weight once for up to M contiguous State rows. Every row
// keeps dense(...,30)'s lane accumulation and warp reduction, bit for bit.
template<int M>
__global__ void denseBF16Batch(const Byte* p,const float* x,float* y,int n,int count){
    constexpr int stride=sizeof(State)/sizeof(float);
    int row=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;
    auto w=(const unsigned short*)p+row*n;
    float z[M]{};
    #pragma unroll 8
    for(int i=lane;i<n;i+=32){
        float a=__uint_as_float(unsigned(w[i])<<16);
        #pragma unroll
        for(int k=0;k<M;k++)if(k<count)z[k]=fmaf(a,x[k*stride+i],z[k]);
    }
    #pragma unroll
    for(int k=0;k<M;k++)if(k<count){
        float v=sum32(z[k]);
        if(!lane)y[k*stride+row]=v;
    }
}
struct Decoder {
    std::unique_ptr<eagle::Draft> draft;
    std::unique_ptr<Arena> promptTaps;
#ifdef TWIN_BLAS
    std::unique_ptr<Blas> blas;
#endif
    Twin t;
    // Spark and SparkDispatch borrow Twin streams and must release their graphs first.
    std::unique_ptr<Spark> spark;
    std::unique_ptr<SparkDispatch> gpuDispatch;
    const bool sparkGpuDispatch=qalt_os::env_str("TC_SPARK_GPU_DISPATCH")=="1";
    int sparkSeededPos=-1,sparkPos=-1,sparkAnchor=-1,sparkCount=0;
    int sparkOut[T]{};
    float sparkConf[T]{};
    std::unique_ptr<LayerPrefill> layer;
    std::unique_ptr<TensorPrefill> parked;
    Arena quant{sizeof(Q81)*B*(32768/32)};
    State* d;
    Arena attnTmp{B*sizeof(AttentionScratch)},gpu{B*sizeof(State)},staging{16*MiB,true};
    const int maxCtx;
    KVStore store;
    Timeline* timeline=store.kv;
    Arena snapshot{sizeof(Snapshot)};
    struct Checkpoint {int end;std::unique_ptr<Arena> host;};
    std::vector<Checkpoint> checkpoints;
    std::vector<std::unique_ptr<Arena>> storage;
    struct Block {
        const float *an,*kn,*qn,*sink,*af,*as,*ab,*ff,*fs,*fb,*en,*cn;
        const Byte *ik,*iq,*iw;
        const float* ikNorm;
        const Byte *qa,*qb,*kv,*oa,*ob,*eg,*ck,*cg;
    };
    Block blocks[L]{};
    const Byte* head;
    const float* out_norm;
    Arena embeddings{V*sizeof(State::embed),true};
    // Only capture fixed addresses. KV lengths and absolute positions
    // change on every call and stay outside these width- and precision-specific graphs.
    GraphSegment prefix[2][B][L],suffix[2][B][L];
    bool graphs=qalt_os::env_has("TC_GRAPHS");
    const bool compactIndex=qalt_os::env_str("TC_SPARK_COMPACT_INDEX")=="1";
    EngramReads lookups;
    std::unique_ptr<Arena> nextEngram;
    std::ofstream trace;
    std::filesystem::path tracePath;
    bool savedPrompt=false,logitsSaved=false;
    std::array<int32_t,V> remap;
    uint64_t firstRow[2]{},salts[2][4],prime[2][24],base[2][24];
    int pos=0,liveFloor=0;
    std::vector<int> history;
    // Only committed rows advance the draft ring. All writes and the next
    // proposal use the compute stream, so no extra host barrier is needed.
    void seedSpark(State* row,int at,int rows=1){
        require(at==sparkSeededPos+1&&(rows==1||rows==T),"DSpark seed out of sequence");
        spark->seed(row,at,rows);
        sparkSeededPos=at+rows-1;
        sparkPos=-1;
    }
    int restorePos(int end){
        // Both the live ring and Snapshot contain all L+3 layers.
        sparkPos=-1;
        sparkSeededPos=end-1;
        return pos=end;
    }
    void written(int end){
        // Include rejected verification rows and DSpark's padded T rows.
        liveFloor=std::max(liveFloor,end-(RING_CAP-W));
    }
    // cudaFreeHost is a synchronizing operation on Windows. Recycle the
    // bounded checkpoint pool across resets and timeline changes.
    std::vector<std::unique_ptr<Arena>> spareCheckpoints;
    void trimCheckpoints(int end){
        while(!checkpoints.empty()&&checkpoints.back().end>end){
            spareCheckpoints.push_back(std::move(checkpoints.back().host));
            checkpoints.pop_back();
        }
    }
    void saveTurn(){
        if(!pos||(!checkpoints.empty()&&checkpoints.back().end==pos))return;
        std::unique_ptr<Arena> host;
        if(checkpoints.size()==16){
            host=std::move(checkpoints.front().host);
            checkpoints.erase(checkpoints.begin());
        }else if(!spareCheckpoints.empty()){
            host=std::move(spareCheckpoints.back());
            spareCheckpoints.pop_back();
        }else host=std::make_unique<Arena>(sizeof(Snapshot),true);
        auto s=t.compute.s;
        copyWindow<false><<<(L+3)*W+3,64,0,s>>>(timeline,(Snapshot*)snapshot.ptr,pos);
        check(cudaMemcpyAsync(host->ptr,snapshot.ptr,sizeof(Snapshot),cudaMemcpyDeviceToHost,s));
        check(cudaStreamSynchronize(s));
        checkpoints.push_back({pos,std::move(host)});
    }
    void reset(){
        check(cudaStreamSynchronize(t.transfer));
        check(cudaStreamSynchronize(t.compute));
        liveFloor=0;restorePos(0);trimCheckpoints(0);
        if(draft)draft->reset();
        // Every KV, key, selection and even pair is written before use.
        logEngram();lookups.clear();
    }
    int prepare(const int* ids,int n){
        int reuse=0;
        while(reuse<pos&&reuse<n-1&&history[reuse]==ids[reuse])++reuse;
        if(reuse==pos)return restorePos(pos);
        // EAGLE also needs the previous verified hidden state, which
        // isn't in a target snapshot. Rebuild when re-entering its range.
        if(draft&&layer)draft->reset();
        if(!reuse||(draft&&!layer&&reuse<eagle::DraftLimit)){reset();return 0;}
        trimCheckpoints(reuse);
        if(reuse>=liveFloor)return restorePos(reuse);
        if(checkpoints.empty()){reset();return 0;}
        auto& cp=checkpoints.back();
        if(draft&&!layer&&cp.end<eagle::DraftLimit){reset();return 0;}
        auto s=t.compute.s;
        check(cudaMemcpyAsync(snapshot.ptr,cp.host->ptr,sizeof(Snapshot),cudaMemcpyHostToDevice,s));
        copyWindow<true><<<(L+3)*W+3,64,0,s>>>(timeline,(Snapshot*)snapshot.ptr,cp.end);
        check(cudaStreamSynchronize(s));
        liveFloor=cp.end;
        return restorePos(cp.end);
    }
    std::mutex guard;
    Arena winners{B*sizeof(int),true},deviceWinners{B*sizeof(int)};
    Arena sampleHost{sizeof(SampleHostReply)+8192,true};
    struct SampleRequest {
        double temp=0.0,top_p=1.0;
        const double* u_rand=nullptr;
        const SamplePenalties* pen=nullptr;
        int* emitted=nullptr;
        int* matched=nullptr;
        int* u_consumed=nullptr;
        int emittedCount=0;
    };
    std::unique_ptr<HiddenWriter> dump;
    Ref ref(std::string key,int type,int n,int m=1){
        auto it=t.index.dir.find(key+".weight");
        require(it!=t.index.dir.end(),"missing "+key);
        auto& a=it->second;
        size_t count=size_t(n)*m;
        size_t len=type==0?count*4:type==8?count/32*34:type==13?count/256*176:count*2;
        require(a.type==type&&a.bytes==((len+31)&~size_t(31))&&a.shape[0]==n&&
                (m==1?a.shape.size()==1:(a.shape.size()==2&&a.shape[1]==m)),"unsupported tensor "+key);
        return {a.file,type,a.off,len};
    }
    const Byte* load(std::string key,int type,int n,int m=1){
        auto a=ref(key,type,n,m);
        auto& buf=storage.emplace_back(std::make_unique<Arena>(a.bytes));
        Byte* dst=buf->ptr;
        while(a.bytes){
            size_t size=std::min<size_t>(16*MiB,a.bytes);
            t.index.read({a.file,type,a.off,size},staging.ptr);
            check(cudaMemcpy(dst,staging.ptr,size,cudaMemcpyHostToDevice));
            a.bytes-=size;a.off+=size;dst+=size;
        }
        return buf->ptr;
    }
    Decoder(const char* root,const char* pack,unsigned v,const char* capture,int ctx,int ramMiB,
            Spark::File* sparkFile,bool layerPrefill):
        // A router and three shared matrices still need upload staging.
        t(root,v,ramMiB==0?32:256),maxCtx(ctx),store(ctx),history(ctx){
        auto path=qalt_os::env_wstr("TC_DUMP_HIDDEN");
        if(!path.empty())dump=std::make_unique<HiddenWriter>(path.c_str());
        d=(State*)gpu.ptr;
#ifdef TWIN_BLAS
        if(qalt_os::env_has("TC_BLAS")){
            require(!graphs,"BLAS validation cannot use graphs");
            blas=std::make_unique<Blas>();
        }
#endif
        if(capture&&*capture){
            trace.exceptions(std::ios::badbit|std::ios::failbit);
            tracePath=std::filesystem::u8path(capture);
            if(qalt_os::env_has("TC_PROFILE"))t.prof.open(tracePath);
            trace.open(tracePath/"first.ffn",std::ios::binary);
        }
        lookups.open();
        std::ifstream f(std::filesystem::u8path(pack)/"engram.bin",std::ios::binary);
        f.exceptions(std::ios::failbit|std::ios::badbit);
        int hdr[7];f.read((char*)hdr,sizeof hdr);
        require(!memcmp(hdr,"DSE1",4)&&hdr[1]==V&&hdr[2]==2&&hdr[3]==4&&hdr[4]==8&&hdr[5]==256&&hdr[6]==2,"bad Engram metadata");
        f.read((char*)remap.data(),sizeof(remap));f.read((char*)salts,sizeof salts);
        f.read((char*)prime,sizeof prime);f.read((char*)base,sizeof base);
        uint64_t next=0;
        for(int j=0;j<2;j++){
            firstRow[j]=next;
            for(int k=0;k<24;k++){
                require(base[j][k]==next-firstRow[j]&&prime[j][k]&&prime[j][k]<=lookups.rowsCount-next,"bad Engram range");
                next+=prime[j][k];
            }
        }
        require(next==lookups.rowsCount,"Engram row count mismatch");
        float freqs[2][32];
        auto correction=[](double rot){return 32*log(65536/(6.283185307179586*rot))/log(160000.);};
        double low=floor(correction(32)),high=ceil(correction(1));
        for(int i=0;i<32;i++){
            double r=std::clamp((i-low)/(high-low),0.,1.);
            freqs[0][i]=float(pow(10000.,-i/32.));
            freqs[1][i]=float(pow(160000.,-i/32.)*(1-r+r/16));
        }
        for(int k=0;k<B;k++)check(cudaMemcpy(d[k].freq,freqs,sizeof freqs,cudaMemcpyHostToDevice));
        if(sparkFile)spark=std::make_unique<Spark>(*sparkFile,timeline,d,t.compute,t.transfer);
        if(sparkGpuDispatch)gpuDispatch=std::make_unique<SparkDispatch>();
        t.index.read(ref("token_embd",13,D,V),embeddings.ptr);
        head=load("output",13,D,V);
        out_norm=(const float*)load("output_norm",0,D);
        if(qalt_os::env_has("TC_EAGLE")){
            bool share=qalt_os::env_has("TC_LAYER_PREFILL")&&
                       qalt_os::env_has("TC_TENSOR_PREFILL");
            draft=std::make_unique<eagle::Draft>(embeddings.ptr,head,out_norm,t.compute.s,share);
        }
        for(int l=0;l<L;l++){
            auto& b=blocks[l];auto prefix="blk."+std::to_string(l)+".";
            auto fp=[&](std::string key,int n,int m=1){return (const float*)load(prefix+key,0,n,m);};
            b.af=fp("hc_attn_fn",4*D,24);b.as=fp("hc_attn_scale",3);b.ab=fp("hc_attn_base",24);
            b.ff=fp("hc_ffn_fn",4*D,24);b.fs=fp("hc_ffn_scale",3);b.fb=fp("hc_ffn_base",24);
            b.an=fp("attn_norm",D);b.kn=fp("attn_kv_a_norm",512);b.qn=fp("attn_q_a_norm",1280);
            b.sink=fp("attn_sinks",64);
            b.qa=load(prefix+"attn_q_a",8,D,1280);b.qb=load(prefix+"attn_q_b",13,1280,32768);
            b.kv=load(prefix+"attn_kv",8,D,512);
            b.oa=load(prefix+"attn_output_a",13,4096,8192);b.ob=load(prefix+"attn_output_b",13,8192,D);
            if(l==1||l==14){b.eg=load(prefix+"engram_kv",13,6144,5*D);b.en=fp("engram_gate",D,4);}
            if(l==2||l==8||l==14||l==20){
                b.ik=load(prefix+"indexer.attn_k",30,HD,128);
                b.ikNorm=fp("indexer.k_norm",128);
            }
            if(l==2||l==8||l==14||(l>=20&&l%4==0)){
                b.iq=load(prefix+"indexer.attn_q_b",30,1280,4096);
                b.iw=load(prefix+"indexer.proj",30,D,32);
            }
            if(l==2||l==8||l==14||l==20){
                b.ck=load(prefix+"attn_compressor_kv",30,D,HD);
                if(l<20)b.cg=load(prefix+"attn_compressor_gate",30,D,HD);
                b.cn=fp("attn_compressor_norm",HD);
            }
        }
        {
            t.stripe=std::make_unique<Striped>(t.index,t.gpu,ramMiB);
            auto setting=qalt_os::env_str("TC_CPU_WORKER");
            if(!setting.empty()){
                require(!t.stripe->layers[0].host.empty(),"worker needs RAM cache");
                require(setting.size()<16,"bad CPU worker setting");
                t.adaptive=setting=="auto";
                t.cpuLimit=t.adaptive?1:std::stoi(setting);
                require(t.cpuLimit>=1&&t.cpuLimit<=3,"bad CPU worker count");
                t.cpuData=std::make_unique<Arena>(((B+3)*D+6*H)*4,true);
                t.activation=std::make_unique<HostActivation>();
                t.worker=std::make_unique<HostWorker>(HostActivation::apply,t.activation.get(),
                    (float*)t.cpuData->ptr+(B+3)*D,t.mmq);
            }
        }
        if(layerPrefill){
            require(!dump&&!t.mmq&&!t.prof.events[0]&&!t.cpuLimit,"unsupported layer prefill configuration");
            if(draft)promptTaps=std::make_unique<Arena>(DraftTail*2*D*sizeof(float));
            layer=std::make_unique<LayerPrefill>(t);
            if(spark)promptTaps=std::make_unique<Arena>(layer->capacity*sizeof(State::taps));
            if(draft&&layer->tc){
                static_assert(eagle::WeightBytes<=TensorPrefill::spaceBytes);
                draft->stageWeights(layer->tc->space.ptr);
            }
        }
        auto manifest=envPath("TC_PREWARM_RAM");
        require(manifest.native().size()<2048,"bad manifest path");
        if(!manifest.empty())prewarm(t,manifest);
        size_t total;
        size_t free=availableDeviceBytes(total);
        std::fprintf(stderr,"gpu_cache_mib=%u free_vram_mib=%zu\n",v,free/MiB);
        size_t routed=0;
        for(auto& r:t.stripe->layers)routed+=r.entries.size()*r.bytes;
        std::fprintf(stderr,"ctx=%d pool_bytes=%zu routed_bytes=%zu timeline_bytes=%zu longkv_bytes=%zu keys_bytes=%zu ring_bytes=%zu prior_bytes=%zu selection_bytes=%zu score_bytes=%zu state_bytes=%zu states=%d attention_bytes=%zu snapshot_bytes=%zu\n",
            ctx,size_t(v*MiB/unit)*unit,routed,sizeof(Timeline)+Banks::bytes(ctx),sizeof(NVRow)*(ctx+3*(ctx/2)),
            sizeof(IndexKey)*(ctx+3*(ctx/2)),sizeof(Timeline::ring),sizeof(Timeline::prior),sizeof(Timeline::selected),
            sizeof(Timeline::indexScores),sizeof(State),B,sizeof(AttentionScratch),sizeof(Snapshot));
        require(free>=(qalt_os::env_has("TC_ROOMY")?576:1536)*MiB,"insufficient VRAM headroom");
    }
    ~Decoder(){
        logEngram();
        cudaStreamSynchronize(t.compute);cudaStreamSynchronize(t.transfer);
#ifdef TWIN_BLAS
        if(blas){
            unsigned long long mismatches=0;
            if(cudaMemcpy(&mismatches,blas->errors.ptr,8,cudaMemcpyDeviceToHost)==cudaSuccess)
                std::fprintf(stderr,"blas_corrected_values=%llu\n",mismatches);
        }
#endif
    }
    void logEngram(){
        std::fprintf(stderr,"engram_reads=%llu engram_hits=%llu engram_extra_probes=%llu engram_coalesced=%llu\n",
                     (unsigned long long)lookups.reads,(unsigned long long)lookups.hits,
                     (unsigned long long)lookups.probes,(unsigned long long)lookups.merged);
        lookups.reads=lookups.hits=lookups.probes=lookups.merged=0;
    }
    void project(const Byte* w,const float* x,float* y,int n,int m,int q=13){
#ifdef TWIN_BLAS
        if(blas)return blas->project(w,x,y,n,m,1,q,t.compute);
#endif
        if(t.mmq&&q!=30)return fastDense(w,x,y,n,m,q,1,sizeof(State)/4,(Q81*)quant.ptr,t.compute);
        dense<<<m/4,128,0,t.compute>>>(w,x,y,n,q);
    }
    template<class F> void forRows(int j,int pos,F visit){
        uint64_t hash=0;
        for(int k=0;k<4;k++){
            hash^=salts[j][k]*uint64_t(pos>=k?remap[history[pos-k]]:2);
            if(k==0)continue;
            for(int c=(k-1)*8;c<k*8;c++){
                uint64_t id=base[j][c]+hash%prime[j][c];
                visit(c,lookups.start+(firstRow[j]+id)*lookups.width);
            }
        }
    }
    void prefetchNextAnchor(int nextPos,int nextTok){
        if(!lookups.associative||nextTok<=1||nextTok>=V||nextPos<=0||nextPos>=maxCtx)return;
        lookups.cancelAnchor();
        uint64_t hash=0;
        for(int k=0;k<4;k++){
            int tok=k==0?nextTok:(nextPos>=k?history[nextPos-k]:-1);
            hash^=salts[0][k]*uint64_t(tok>=0?remap[tok]:2);
            if(k==0)continue;
            for(int c=(k-1)*8;c<k*8;c++){
                uint64_t id=base[0][c]+hash%prime[0][c];
                uint64_t off=lookups.start+(firstRow[0]+id)*lookups.width;
                lookups.anchorAddr[c]=off;
                lookups.issue(0,0,c,off);
            }
        }
        lookups.anchorReady=true;
    }
    void prefetchEngramLayer(int j,int count){
        for(int i=0;i<count;i++){
            if(j==0&&i==0&&lookups.anchorReady){
                uint64_t want[EngramReads::columns]{};
                forRows(0,pos,[&](int c,uint64_t off){want[c]=off;});
                bool same=true;
                for(int c=0;c<EngramReads::columns;++c){
                    if(want[c]!=lookups.anchorAddr[c]){same=false;break;}
                }
                if(same){
                    lookups.anchorReady=false;
                    continue;
                }
                lookups.cancelAnchor();
            }
            forRows(j,pos+i,[&](int c,uint64_t off){lookups.issue(j,i,c,off);});
        }
    }
    void prefetchEngram(int count){
        lookups.cancelAnchor();
        for(int j=0;j<2;j++)for(int i=0;i<count;i++)
            forRows(j,pos+i,[&](int c,uint64_t off){lookups.issue(j,i,c,off);});
    }
    void engram(const Block& b,int j,int index){
        auto d=this->d+index;
        auto stage=lookups.collect(j,index,t.prof);
        auto s=t.compute.s;
        check(cudaMemcpyAsync(d->eg,stage,sizeof(d->eg),cudaMemcpyHostToDevice,s));
        decodeEngram(d,1,lookups.width==110,s);
        project(b.eg,d->egx,d->egkv,6144,5*D);
        augment<<<4,256,0,s>>>(d,b.en);
    }
    void matrix(const Byte* w,const float* x,float* y,int n,int m,int rows,int q=13){
#ifdef TWIN_BLAS
        if(blas)return blas->project(w,x,y,n,m,rows,q,t.compute);
#endif
        if(t.mmq&&q!=30)return fastDense(w,x,y,n,m,q,rows,sizeof(State)/4,(Q81*)quant.ptr,t.compute);
        if(q==8){
            constexpr int stride=sizeof(State)/sizeof(float);
            for(int k=0;k<rows;k++)project(w,x+k*stride,y+k*stride,n,m,q);
        }else if(rows==1)project(w,x,y,n,m,q);
        else if(rows==2)denseGroup<2><<<m/4,128,0,t.compute>>>(w,x,y,n,rows,q==113);
        else if(rows<=5)denseGroup<5><<<m/4,128,0,t.compute>>>(w,x,y,n,rows,q==113);
        else denseGroup<B><<<m/4,128,0,t.compute>>>(w,x,y,n,rows,q==113);
    }
    void projectBF16(const Byte* w,const float* x,float* y,int n,int m,int rows){
#ifdef TWIN_BLAS
        if(blas){
            constexpr int stride=sizeof(State)/sizeof(float);
            for(int k=0;k<rows;k++)project(w,x+k*stride,y+k*stride,n,m,30);
            return;
        }
#endif
        if(rows==1)project(w,x,y,n,m,30);
        else if(rows==2)denseBF16Batch<2><<<m/4,128,0,t.compute>>>(w,x,y,n,rows);
        else if(rows<=4)denseBF16Batch<4><<<m/4,128,0,t.compute>>>(w,x,y,n,rows);
        else denseBF16Batch<B><<<m/4,128,0,t.compute>>>(w,x,y,n,rows);
    }
    void attention(int l,const Block& b,int rows,int tail=0,PrefillTimes* pf=nullptr){
        auto s=t.compute.s;
        auto freq=d->freq[l>=2];
        constexpr int stride=sizeof(State)/sizeof(float);
        prefix[t.mmq][rows-1][l].run(s,graphs,[&]{
            mixNorm<false><<<dim3(25,rows),256,0,s>>>(d,b.af,b.as,b.ab,b.an,(Work*)t.workspace.ptr);
            if(t.mmq)fastQKV(b.qa,b.kv,d->x,d->qr,d->key,rows,stride,(Q81*)quant.ptr,s);
            else{
                matrix(b.qa,d->x,d->qr,D,1280,rows,8);
                matrix(b.kv,d->x,d->key,D,HD,rows,8);
            }
            norm<<<dim3(1,rows),256,0,s>>>(d->key,b.kn,HD,stride);
            norm<<<dim3(1,rows),256,0,s>>>(d->qr,b.qn,1280,stride);
            matrix(b.qb,d->qr,d->q,1280,32768,rows);
        });
        if(pf)pf->mark(s,PrefillTimes::Dense);
        // The physical ring holds W plus the entire uncommitted tail.
        // Publish keys together, then mask each query at its absolute position.
        static_assert(W+B<=RING_CAP);
        int at=pos+tail,src=l<8?0:l<14?1:l<20?2:3;
        rotate<<<dim3(64,rows),512,0,s>>>(d->q,freq,at,0,false,nullptr,nullptr,stride);
        rotate<<<dim3(1,rows),512,0,s>>>(d->key,freq,at,1,false,timeline->ring[l],nullptr,stride,1,at);
        const int ratio=l<20?2:1;
        if(b.ck){
            projectBF16(b.ck,d->x,d->c,D,HD,rows);
            if(b.cg)projectBF16(b.cg,d->x,d->g,D,HD,rows);
            for(int i=0;i<rows;i++){
                auto d=this->d+i;int pos=at+i;
                int nc=(pos+1)/ratio;
                if(b.cg)pool<<<1,HD,0,s>>>(d,timeline,src,pos/2,pos%2==0);
                if((pos+1)%ratio)continue;
                auto row=&store.banks.longkv[src][nc-1];
                norm<<<1,256,0,s>>>(d->c,b.cn,HD);
                if(b.ik){
                    auto key=store.banks.indexKeys[src][nc-1].x;
                    project(b.ik,d->c,key,HD,128,30);
                    norm<<<1,256,0,s>>>(key,b.ikNorm,128);
                    indexRound<<<1,128,0,s>>>(key,freq,(nc-1)*ratio);
                }
                rotate<<<1,512,0,s>>>(d->c,freq,(nc-1)*ratio,2,false,nullptr,row);
            }
        }
        // All keys are published above. Each query scores only its own first
        // nc keys, and a later row always writes at or beyond that count.
        if(b.iq){
            int first=0;
            while(first<rows&&(at+first+1)/ratio<=TOP)first++;
            if(int n=rows-first){
                auto q=d+first;
                projectBF16(b.iq,q->qr,q->indexQ[0],1280,4096,n);
                projectBF16(b.iw,q->x,q->indexWeights,D,32,n);
                indexRound<<<dim3(32,n),128,0,s>>>(q->indexQ[0],freq,at+first,stride);
                for(int i=first;i<rows;i++)
                    selectRows(d+i,timeline,l,src,at+i,(at+i+1)/ratio,s,
                               compactIndex?d[i].selectedBlocks:nullptr);
            }
        }
        decodeAttention(d,timeline,at,l,src,std::min(W,at+1),l<2?0:(at+1)/(l<20?2:1),
                        b.sink,(AttentionScratch*)attnTmp.ptr,s,rows);
        rotate<<<dim3(64,rows),512,0,s>>>(d->o,freq,at,1,true,nullptr,nullptr,stride);
        if(pf)pf->mark(s,PrefillTimes::Attn);
        suffix[t.mmq][rows-1][l].run(s,graphs,[&]{
            matrix(b.oa,d->o,d->oa,4096,8192,rows,113);
            matrix(b.ob,d->oa,d->tmp,8192,D,rows);
            expand<<<dim3(20,rows),256,0,s>>>(d->h,&d->a,d->tmp,stride);
            mixNorm<true><<<dim3(25,rows),256,0,s>>>(d,b.ff,b.fs,b.fb,(float*)t.norms.ptr+l*D,(Work*)t.workspace.ptr);
        });
        check(cudaGetLastError());
    }
    // Absolute position addressing isolates the uncommitted tail. The
    // verifier overwrites each position before a later query can use it.
    int speculate(int last,int n,int layers,float cutoff,int* ids,float* probs,int* hits){
        auto s=t.compute.s;
        lookups.cancelAnchor();
        written(pos+n);
        auto stats=(SpecResult*)((Work*)t.workspace.ptr)->norm;
        auto host=(SpecResult*)winners.ptr;
        for(int j=0;j<n;j++){
            int at=pos+j;
            history[at]=last;
            check(cudaMemsetAsync(stats,0,sizeof(SpecResult),s));
            mappedEmbedding<<<14,256,0,s>>>(d,embeddings.ptr+last*sizeof(d->embed));
            embed<<<20,256,0,s>>>(d);
            for(int l=0;l<layers;l++){
                auto& b=blocks[l];
                if(b.eg){
                    CachedRows rows{};
                    forRows(l==1?0:1,at,[&](int c,uint64_t off){
                        rows.row[c]=lookups.findCached(off);
                    });
                    fetchCached<<<24,160,0,s>>>(d,rows);
                    decodeEngram(d,1,lookups.width==110,s);
                    project(b.eg,d->egx,d->egkv,6144,5*D);
                    augment<<<4,256,0,s>>>(d,b.en);
                }
                attention(l,b,1,j);
                draftFfn(t,d,l,stats);
                expand<<<20,256,0,s>>>(d->h,&d->b,d->ff);
            }
            collapse<<<20,256,0,s>>>(d->h,&d->b,d->x);
            norm<<<1,256,0,s>>>(d->x,out_norm,D);
            project(head,d->x,d->head,D,V);
            greedy<<<1,512,0,s>>>(d);
            draftProbability<<<1,256,0,s>>>(d,stats);
            check(cudaMemcpyAsync(host,stats,sizeof(*host),cudaMemcpyDeviceToHost,s));
            check(cudaStreamSynchronize(s));
            require(host->token>=0&&std::isfinite(host->probability),"invalid self draft");
            last=ids[j]=host->token;probs[j]=host->probability;hits[j]=host->hits;
            if(last==1||probs[j]<cutoff)return j+1;
        }
        return n;
    }
    int window(const int* tokens,int count,bool predict,int* output,TwinResult* reports,uint64_t* stats,bool scoreOnly=false,bool defer=false,float* logits=nullptr,SampleRequest* sampleReq=nullptr){
        require(count>=(defer?1:2)&&count<=B&&pos>0&&pos+count<=maxCtx&&t.stripe&&count<=t.stripe->width,"bad verification window");
        if(sampleReq)validateSampleArgs(tokens,count,V,sampleReq->temp,sampleReq->top_p,sampleReq->u_rand,sampleReq->pen,sampleReq->emitted,sampleReq->matched);
        else require(output!=nullptr,"missing window output");
        auto s=t.compute.s;
        written(pos+count);
        std::fill_n(reports,count*L,TwinResult{});
        for(int i=0;i<count;i++){
            int token=tokens[i];
            require(token>=0&&token<V,"token out of range");
            history[pos+i]=token;
            auto input=embeddings.ptr+token*sizeof(d->embed);
            check(cudaMemcpyAsync(d[i].embed,input,sizeof(d->embed),cudaMemcpyHostToDevice,s));
            embed<<<20,256,0,s>>>(d+i);
        }
        prefetchEngramLayer(0,count);
        Window window;
        bool useGpuDispatch=gpuDispatch&&t.stripe&&t.turbo&&t.mmq&&t.cpuLimit==0&&!t.prof.events[0]&&!trace.is_open()&&!dump
#ifdef TWIN_BLAS
            &&!blas
#endif
            &&gpuDispatch->prepareFixedWeights(t);
        if(useGpuDispatch){
            auto* w=(Work*)t.workspace.ptr;
            gpuDispatch->beginWindow(t,pos,count,s);
            bool engramCollected[2]{};
            int inflight[2]{};
            int nInflight=0;
            auto layerNeedsTaps=[&](int l){
                return l>=37&&(spark||(draft&&l<39)||(dump&&dump->multi&&predict));
            };
            auto retireOldest=[&]()->int{
                int m=inflight[0];
                inflight[0]=inflight[1];
                --nInflight;
                gpuDispatch->layerDone[m].await();
                int st=gpuDispatch->hostReplies[m].status;
                require(st!=SparkInvalid,"invalid verification route");
                if(st==SparkHit){
                    gpuDispatch->replayHitLayer(t,m,count,reports,window);
                    return -1;
                }
                if(nInflight>0){
                    check(cudaStreamSynchronize(s));
                    nInflight=0;
                }
                gpuDispatch->restoreSnapshot(m,count,d,w,timeline,compactIndex,s);
                window.run(t,d,m,count,reports);
                expand<<<dim3(20,count),256,0,s>>>(d->h,&d->b,d->ff,sizeof(State)/4);
                if(layerNeedsTaps(m))
                    tap_mean<<<dim3(D/256,count),256,0,s>>>(d,d->taps+(m-37)*D,sizeof(State)/sizeof(float));
                gpuDispatch->syncDirtyLayers(t,s,false);
                return m+1;
            };
            int l=0;
            while(l<L){
                if(nInflight==2){
                    int resumeAt=retireOldest();
                    if(resumeAt>=0){l=resumeAt;continue;}
                }
                auto& b=blocks[l];
                if(b.eg){
                    int j=l==1?0:1;
                    if(!engramCollected[j]){
                        for(int i=0;i<count;i++)lookups.collect(j,i,t.prof);
                        if(j==0)prefetchEngramLayer(1,count);
                        engramCollected[j]=true;
                    }
                    check(cudaMemcpy2DAsync(d->eg,sizeof(State),lookups.stage.ptr+j*B*sizeof(d->eg),sizeof(d->eg),
                                            sizeof(d->eg),count,cudaMemcpyHostToDevice,s));
                    decodeEngram(d,count,lookups.width==110,s);
                    matrix(b.eg,d->egx,d->egkv,6144,5*D,count);
                    augment<<<dim3(4,count),256,0,s>>>(d,b.en);
                }
                attention(l,b,count);
                gpuDispatch->submitLayer(t,d,w,timeline,compactIndex,l,count,layerNeedsTaps(l),graphs,s);
                inflight[nInflight++]=l;
                ++l;
                if(l==L){
                    while(nInflight>0){
                        int resumeAt=retireOldest();
                        if(resumeAt>=0){l=resumeAt;break;}
                    }
                }
            }
        }else{
            for(int l=0;l<L;l++){
                auto& b=blocks[l];
                if(b.eg){
                    int j=l==1?0:1;
                    for(int i=0;i<count;i++)lookups.collect(j,i,t.prof);
                    if(j==0)prefetchEngramLayer(1,count);
                    check(cudaMemcpy2DAsync(d->eg,sizeof(State),lookups.stage.ptr+j*B*sizeof(d->eg),sizeof(d->eg),
                                            sizeof(d->eg),count,cudaMemcpyHostToDevice,s));
                    decodeEngram(d,count,lookups.width==110,s);
                    matrix(b.eg,d->egx,d->egkv,6144,5*D,count);
                    augment<<<dim3(4,count),256,0,s>>>(d,b.en);
                }
                attention(l,b,count);
                window.run(t,d,l,count,reports);
                expand<<<dim3(20,count),256,0,s>>>(d->h,&d->b,d->ff,sizeof(State)/4);
                if(l>=37&&(spark||(draft&&l<39)||(dump&&dump->multi&&predict)))
                    tap_mean<<<dim3(D/256,count),256,0,s>>>(d,d->taps+(l-37)*D,sizeof(State)/sizeof(float));
            }
        }
        stats[0]=window.unique;stats[1]=window.reused;stats[2]=window.avoided;
        if(spark&&!predict)for(int i=0;i<count;i++)seedSpark(d+i,pos+i);
        if(!predict&&!draft){check(cudaStreamSynchronize(s));pos+=count;return count;}
        for(int i=0;i<count;i++){
            collapse<<<20,256,0,s>>>(d[i].h,&d[i].b,d[i].x);
            norm<<<1,256,0,s>>>(d[i].x,out_norm,D);
        }
        if(!predict){
            for(int i=0;i<count;i++)draft->commit(d+i,pos+i,tokens[i]);
            check(cudaStreamSynchronize(s));pos+=count;return count;
        }
        matrix(head,d->x,d->head,D,V,count);
        if(sampleReq){
            static_assert(sizeof(SampleScratch)<=B*sizeof(AttentionScratch));
            int rc=sampleVerifyRows(
                d->head,sizeof(State)/sizeof(float),V,tokens,count,
                sampleReq->temp,sampleReq->top_p,sampleReq->u_rand,sampleReq->pen,
                attnTmp.ptr,sampleHost.ptr,(int*)deviceWinners.ptr,(int*)winners.ptr,
                sampleReq->emitted,sampleReq->matched,sampleReq->u_consumed,s);
            sampleReq->emittedCount=rc;
            if(rc>=1)prefetchNextAnchor(pos+rc,sampleReq->emitted[rc-1]);
            return rc;
        }
        auto ids=(int*)winners.ptr;
        greedy<<<count,512,0,s>>>(d,(int*)deviceWinners.ptr);
        check(cudaMemcpyAsync(ids,deviceWinners.ptr,count*sizeof(int),cudaMemcpyDeviceToHost,s));
        if(logits)check(cudaMemcpy2DAsync(logits,V*4,d->head,sizeof(State),V*4,count,cudaMemcpyDeviceToHost,s));
        check(cudaStreamSynchronize(s));
        if(defer){
            for(int i=0;i<count;i++){
                require(ids[i]>=0,"invalid verification logits");
                output[i]=ids[i];
            }
            if(count==1)prefetchNextAnchor(pos+1,output[0]);
            return count;
        }
        // Future KV, compression pairs and token ids are addressed by absolute
        // position. Rejected positions are overwritten before being read again.
        int kept=0;
        for(int i=0;i<count;i++){
            require(ids[i]>=0,"invalid verification logits");
            output[i]=ids[i];
            ++kept;
            if(output[i]==1||(i+1<count&&output[i]!=tokens[i+1]))break;
        }
        if(scoreOnly)kept=1;
        if(spark)for(int i=0;i<kept;i++)seedSpark(d+i,pos+i);
        if(draft)for(int i=0;i<kept;i++)draft->commit(d+i,pos+i,tokens[i]);
        if(dump)for(int i=0;i<kept;i++)dump->append(d+i,tokens[i],output[i]);
        pos+=kept;return kept;
    }
    int prefill(const int* tokens,int n,float* logits,TwinResult* reports,uint64_t* stats,
                bool encoderOnly=false,bool publish=true,bool staged=false,int following=0){
        require(layer&&n>0&&n<=maxCtx-pos,"invalid layer prefill");
        auto s=t.compute.s;
        lookups.cancelAnchor();
        auto tile=(Work*)t.workspace.ptr;
        for(int i=0;i<n;i++)require(tokens[i]>=0&&tokens[i]<V,"bad prompt id");
        std::copy_n(tokens,n,history.data()+pos);
        std::fill_n(reports,n*L,TwinResult{});
        std::fill_n(stats,3,0ull);
        std::ofstream last;
        if(trace.is_open())last.open(tracePath/"prompt.ffn",std::ios::binary);
        auto& pf=layer->times;pf.mark(s,PrefillTimes::Wait);
        while(n){
            int interval=layer->tc?CHUNK:1024;
            int count=std::min({n,layer->capacity,interval-pos%interval});
            bool capture=trace.is_open()&&(!pos||n==count);
            written(pos+count);
            // Resolve layer 14's immutable rows while layers 0..13 run.
            // The future joins before the first consumer and on every unwind.
            bool overlap=t.turbo&&layer->tc&&count>=128;
            auto collect=[&](Byte* dst,int at,int first,int last,int i,int rows){
                lookups.trimIfNeeded();
                for(int a=first;a<last;a++)for(int j=0;j<rows;j++)
                    forRows(a,at+i+j,[&](int c,uint64_t off){lookups.issue(a,j,c,off);});
                for(int a=first;a<last;a++)for(int j=0;j<rows;j++)
                    std::memcpy(dst+(a*CHUNK+i+j)*sizeof(d->eg),lookups.collect(a,j,t.prof),sizeof(d->eg));
            };
            // Only one thread at a time may drive the Engram file and row
            // cache. Stage into the inactive pinned slab, never the DMA source.
            std::future<void> ahead;
            auto startNext=[&]{
                if(!following)return;
                ahead=std::async(std::launch::async,[&,at=pos+count]{
                    for(int a=0;a<2;a++)for(int i=0;i<following;i+=B)
                        collect(nextEngram->ptr,at,a,a+1,i,std::min(B,following-i));
                });
            };
            if(staged)startNext();
            for(int i=0;i<count;i+=B){
                int rows=std::min(B,count-i);
                for(int j=0;j<rows;j++){
                    auto src=embeddings.ptr+history[pos+i+j]*sizeof(d->embed);
                    check(cudaMemcpyAsync(d[j].embed,src,sizeof(d->embed),cudaMemcpyHostToDevice,s));
                    embed<<<20,256,0,s>>>(d+j);
                }
                moveRows<true><<<dim3(D/256,rows),256,0,s>>>(d,layer->r+i,nullptr,nullptr);
                if(!staged)collect(layer->eg.ptr,pos,0,overlap?1:2,i,rows);
            }
            std::future<void> late;
            if(!staged&&overlap)late=std::async(std::launch::async,[&]{
                for(int i=0;i<count;i+=B)collect(layer->eg.ptr,pos,1,2,i,std::min(B,count-i));
            });
            pf.mark(s,PrefillTimes::Embed);
            int seed=draft&&n==count?std::min(count,DraftTail):0;
            for(int l=0;l<(encoderOnly?21:L);l++){
                auto& b=blocks[l];
                if(l==14&&!staged){
                    if(late.valid())late.get();
                    startNext();
                }
                if(layer->tc)layer->tc->attention(l,b,pos,count,(PrefillRow*)layer->w,timeline,store.banks,
                    d->freq[l>=2],layer->w,(float*)t.norms.ptr+l*D,layer->r,layer->engram(l==1?0:1,0),capture,lookups.width==110,encoderOnly&&l==20);
                else for(int i=0;i<count;i+=B){
                    int rows=std::min(B,count-i);
                    dim3 grid(D/256,rows);
                    moveRows<false><<<grid,256,0,s>>>(d,layer->r+i,nullptr,nullptr);
                    if(b.eg)for(int j=0;j<rows;j++){
                        auto x=d+j;
                        check(cudaMemcpyAsync(x->eg,layer->engram(l==1?0:1,i+j),sizeof(x->eg),cudaMemcpyHostToDevice,s));
                        decodeEngram(x,1,lookups.width==110,s);
                        project(b.eg,x->egx,x->egkv,6144,5*D);
                        augment<<<4,256,0,s>>>(x,b.en);
                    }
                    if(b.eg)pf.mark(s,PrefillTimes::Embed);
                    attention(l,b,rows,i,&pf);
                    moveRows<true><<<grid,256,0,s>>>(d,layer->r+i,layer->w+i,tile,capture);
                }
                pf.mark(s,PrefillTimes::Dense);
                if(encoderOnly&&l==20)break;
                layer->run(t,l,count,reports,stats,capture);
                if(spark&&l>=37)
                    tap_mean<<<dim3(D/256,count),256,0,s>>>(layer->r,(float*)promptTaps->ptr+(l-37)*D,3*D);
                if(seed&&(l==37||l==38))
                    promptTap<<<dim3(D/256,seed),256,0,s>>>(layer->r+count-seed,(float*)promptTaps->ptr+(l-37)*D);
                if(capture){
                    check(cudaStreamSynchronize(s));
                    auto record=[&](std::ofstream& f,int i){
                        for(auto p:{layer->w[i].in,layer->w[i].sum}){
                            check(cudaMemcpy(staging.ptr,p,D*4,cudaMemcpyDeviceToHost));
                            f.write((char*)staging.ptr,D*4);
                        }
                        f.write((char*)(reports+i*L+l),sizeof(TwinResult));
                        require(bool(f),"layer trace failed");
                    };
                    if(!pos)record(trace,0);
                    if(n==count)record(last,count-1);
                }
            }
            if(spark){
                static_assert(T<=B);
                for(int i=0;i<count;){
                    int rows=count-i>=T?T:1;
                    check(cudaMemcpy2DAsync(d->taps,sizeof(State),promptTaps->ptr+i*sizeof(State::taps),
                        sizeof(State::taps),sizeof(State::taps),rows,cudaMemcpyDeviceToDevice,s));
                    seedSpark(d,pos+i,rows);
                    i+=rows;
                }
            }
            if(seed&&layer->tc)draft->stageWeights(layer->tc->space.ptr);
            for(int j=0;j<seed;j++){
                int at=count-seed+j;
                moveRows<false><<<dim3(D/256,1),256,0,s>>>(d,layer->r+at,nullptr,nullptr);
                check(cudaMemcpyAsync(d->taps,(float*)promptTaps->ptr+j*2*D,2*D*sizeof(float),cudaMemcpyDeviceToDevice,s));
                collapse<<<20,256,0,s>>>(d->h,&d->b,d->x);
                norm<<<1,256,0,s>>>(d->x,out_norm,D);
                draft->publish(d,pos+at,history[pos+at]);
            }
            if(ahead.valid()){
                ahead.get();
                std::swap(layer->eg.ptr,nextEngram->ptr);
            }
            pos+=count;n-=count;reports+=count*L;
            if(publish){
                if(!n)moveRows<false><<<dim3(D/256,1),256,0,s>>>(d,layer->r+count-1,nullptr,nullptr);
                if(!n||pos%interval==0)saveTurn();
            }
        }
        if(!publish){
            // Do not publish a checkpoint or logits until the full tail is valid.
            check(cudaStreamSynchronize(s));
            pf.flush(s,true);
            return 0;
        }
        collapse<<<20,256,0,s>>>(d->h,&d->b,d->x);
        norm<<<1,256,0,s>>>(d->x,out_norm,D);
        project(head,d->x,d->head,D,V);
        greedy<<<1,512,0,s>>>(d);
        check(cudaMemcpyAsync(winners.ptr,&d->winner,sizeof(int),cudaMemcpyDeviceToHost,s));
        check(cudaStreamSynchronize(s));
        if(logits)check(cudaMemcpy(logits,d->head,V*4,cudaMemcpyDeviceToHost));
        if(trace.is_open())trace.close();
        pf.mark(s,PrefillTimes::Head);pf.flush(s,true);
        savedPrompt=true;
        if(!logitsSaved&&qalt_os::env_has("TC_LOGITS")&&!tracePath.empty()){
            check(cudaMemcpy(staging.ptr,d->head,V*4,cudaMemcpyDeviceToHost));
            std::ofstream f(tracePath/"first_logits.f32",std::ios::binary);
            f.write((char*)staging.ptr,V*4);
            require(bool(f),"logit capture failed");logitsSaved=true;
        }
        int id=*(int*)winners.ptr;
        require(id>=0,"invalid layer logits");
        return id;
    }
    int step(int token,bool predict,TwinResult* out){
        auto s=t.compute.s;
        require(pos<maxCtx&&token>=0&&token<V,"invalid token or context exhausted");
        written(pos+1);
        history[pos]=token;
        prefetchEngram(1);
        auto input=embeddings.ptr+token*sizeof(d->embed);
        check(cudaMemcpyAsync(d->embed,input,sizeof(d->embed),cudaMemcpyHostToDevice,s));
        embed<<<20,256,0,s>>>(d);
        if(!tracePath.empty()&&predict&&!savedPrompt){
            savedPrompt=true;
            if(pos>0)trace.open(tracePath/"prompt.ffn",std::ios::binary);
        }
        for(int l=0;l<L;l++){
            auto& b=blocks[l];
            auto started=Profile::Clock::now();
            t.prof.begin(l,s);
            if(b.eg)engram(b,l==1?0:1,0);
            attention(l,b,1);
            t.prof.end(Profile::Attention,s);
            t.run(l,d->x,d->ff,out[l],true,!trace.is_open());
            t.prof.save(std::chrono::duration<double,std::milli>(Profile::Clock::now()-started).count());
            if(trace.is_open()){
                for(auto p:{d->x,d->ff}){
                    check(cudaMemcpy(staging.ptr,p,D*4,cudaMemcpyDeviceToHost));
                    trace.write((char*)staging.ptr,D*4);
                }
                trace.write((char*)(out+l),sizeof(TwinResult));
                if(l==L-1)trace.close();
            }
            expand<<<20,256,0,s>>>(d->h,&d->b,d->ff);
            if(l>=37&&(spark||(draft&&l<39)||(dump&&dump->multi&&predict)))
                tap_mean<<<D/256,256,0,s>>>(d,d->taps+(l-37)*D,sizeof(State)/sizeof(float));
        }
        if(spark)seedSpark(d,pos);
        ++pos;
        if(!predict&&!draft){check(cudaStreamSynchronize(s));t.prof.flush(pos-1,out);return -2;}
        collapse<<<20,256,0,s>>>(d->h,&d->b,d->x);
        norm<<<1,256,0,s>>>(d->x,out_norm,D);
        if(draft){
            if(layer)draft->publish(d,pos-1,token);
            else draft->commit(d,pos-1,token);
        }
        if(!predict){check(cudaStreamSynchronize(s));return -2;}
        project(head,d->x,d->head,D,V);
        greedy<<<1,512,0,s>>>(d);
        check(cudaMemcpyAsync(winners.ptr,&d->winner,sizeof(int),cudaMemcpyDeviceToHost,s));
        check(cudaStreamSynchronize(s));
        t.prof.flush(pos-1,out);
        if(!logitsSaved&&qalt_os::env_has("TC_LOGITS")&&!tracePath.empty()){
            check(cudaMemcpy(staging.ptr,d->head,V*4,cudaMemcpyDeviceToHost));
            std::ofstream f(tracePath/"first_logits.f32",std::ios::binary);
            f.write((char*)staging.ptr,V*4);
            require(bool(f),"logit capture failed");logitsSaved=true;
        }
        int id=*(int*)winners.ptr;
        require(id>=0,"invalid logits");
        if(dump)dump->append(d,token,id);
        return id;
    }
};
#include "kv_state.cuh"
extern "C" Decoder* decoder_open(const char* path,const char* pack,unsigned v,const char* capture){
    return decoder_open_ctx(path,pack,v,capture,CTX);
}
static Decoder* openDecoder(const char* path,const char* pack,unsigned v,const char* capture,int ctx,int ramMiB){
    try{
        why.clear();require(ctx>=1&&ctx<=CTX&&path&&pack&&v>=192,"invalid decoder arguments");
        spinSync();
        check(cudaSetDevice(0));
        size_t total;
        size_t free=availableDeviceBytes(total);
        std::unique_ptr<Spark::File> sparkFile;
        if(qalt_os::env_has("TC_MTP")){
            require(!qalt_os::env_has("TC_EAGLE"),"EAGLE and DSpark cannot share a session");
            sparkFile=std::make_unique<Spark::File>();
        }
        // qalt_open supplies a RAM budget and uses the layer-prefill ABI.
        // The legacy decoder_open_ctx (-1) can still prefill via step/window.
        bool layerPrefill=qalt_os::env_has("TC_LAYER_PREFILL")||(sparkFile&&ramMiB>=0);
        size_t sparkBytes=0;
        if(sparkFile){
            sparkBytes=sparkFile->deviceBytes();
            if(layerPrefill)sparkBytes+=(qalt_os::env_has("TC_TENSOR_PREFILL")?CHUNK:256)*sizeof(State::taps);
            bool unified=qalt_os::env_has("QALT_UNIFIED_MEM");
#ifdef __linux__
            int integrated=0;
            check(cudaDeviceGetAttribute(&integrated,cudaDevAttrIntegrated,0));
            unified=unified||integrated;
#endif
            if(unified)sparkBytes+=sparkFile->hostBytes();
            else require(qalt_os::host_mem_available_bytes()>=sparkFile->hostBytes()+4096*MiB,
                         "insufficient host memory for DSpark");
        }
        const size_t reserve=6124+(sparkBytes+MiB-1)/MiB
            +(layerPrefill?220:4)
            +(qalt_os::env_has("TC_TENSOR_PREFILL")?1060:0)
            +32+(Banks::bytes(ctx)+MiB-1)/MiB
            +(qalt_os::env_has("TC_EAGLE")?
                (qalt_os::env_has("TC_TENSOR_PREFILL")&&
                 qalt_os::env_has("TC_LAYER_PREFILL")?24:192):0)
            +(qalt_os::env_has("TC_BLAS")?2920:0)
            -(qalt_os::env_has("TC_ROOMY")?940:0);
        require(free/MiB>=reserve+4096,"insufficient free VRAM for attention and cache");
#ifdef _WIN32
        // WDDM can report a transient, reduced local budget on first use.
        // Probe only the already affordable working set, then size from
        // the refreshed CUDA budget. Never assume the adapter is exclusive.
        if(qalt_os::env_has("TC_TENSOR_PREFILL")&&
           free/MiB<reserve+16500&&total/MiB>=reserve+16500){
            { Arena probe(6144*MiB); }
            free=availableDeviceBytes(total);
            require(free/MiB>=reserve+4096,"insufficient refreshed VRAM budget");
        }
#endif
        v=unsigned(std::min<size_t>(v,free/MiB-reserve));
        return new Decoder(path,pack,v,capture,ctx,ramMiB,sparkFile.get(),layerPrefill);
    }catch(const std::exception& e){why=e.what();return nullptr;}
}
extern "C" Decoder* decoder_open_ctx(const char* path,const char* pack,unsigned v,const char* capture,int ctx){
    return openDecoder(path,pack,v,capture,ctx,-1);
}
extern "C" int decoder_eval(Decoder* d,const int* ids,int n,float* logits){
    try{
        why.clear();require(d&&ids&&logits&&n>=1&&n<=B,"bad evaluation arguments");
        std::lock_guard<std::mutex> lock(d->guard);
        require(!d->t.poisoned&&!d->dump,"invalid evaluation state");
        check(cudaSetDevice(0));
        TwinResult rows[B*L]{};int out[B];uint64_t stats[3];
        int at=d->pos;
        if(n==1)d->step(ids[0],true,rows);
        else d->window(ids,n,true,out,rows,stats,true);
        d->pos=at+1;
        check(cudaMemcpy(logits,d->d->head,V*sizeof(float),cudaMemcpyDeviceToHost));
        return 0;
    }catch(const std::exception& e){why=e.what();if(d)d->t.poisoned=true;return -1;}
}
extern "C" int decoder_reset(Decoder* d){
    try{
        why.clear();require(d,"null decoder");
        std::lock_guard<std::mutex> lock(d->guard);
        require(!d->t.poisoned&&!d->t.prof.events[0],"cannot reset failed or profiling decoder");
        check(cudaSetDevice(0));
        d->reset();
        return 0;
    }catch(const std::exception& e){why=e.what();return -1;}
}
extern "C" int decoder_prepare_prefix(Decoder* d,const int* ids,int n){
    try{
        why.clear();require(d&&ids&&n>0&&n<=d->maxCtx,"bad prefix length");
        std::lock_guard<std::mutex> lock(d->guard);
        require(!d->t.poisoned&&!d->t.prof.events[0]&&!d->dump,"invalid prefix session");
        for(int i=0;i<n;i++)require(ids[i]>=0&&ids[i]<V,"bad prefix token");
        check(cudaSetDevice(0));
        try{return d->prepare(ids,n);}catch(...){d->t.poisoned=true;throw;}
    }catch(const std::exception& e){why=e.what();return -1;}
}
extern "C" int decoder_finish_turn(Decoder* d){
    try{
        why.clear();require(d,"null decoder");
        std::lock_guard<std::mutex> lock(d->guard);
        require(!d->t.poisoned,"decoder failed earlier");
        check(cudaSetDevice(0));d->saveTurn();return d->pos;
    }catch(const std::exception& e){why=e.what();return -1;}
}
extern "C" int decoder_capacity(const Decoder* d){
    return d&&d->t.stripe?d->t.stripe->width:0;
}
extern "C" int decoder_prefill(Decoder* d,const int* ids,int n,float* logits,TwinResult* reports,uint64_t* stats){
    try{
        why.clear();require(d&&ids&&n>0&&n<=d->maxCtx,"invalid prompt");
        std::lock_guard<std::mutex> lock(d->guard);
        require(!d->t.poisoned,"reopen failed decoder");
        check(cudaSetDevice(0));
        std::vector<TwinResult> temporary;
        if(!reports){temporary.resize(n*L);reports=temporary.data();}
        uint64_t local[3];
        try{return d->prefill(ids,n,logits,reports,stats?stats:local);}
        catch(...){d->t.poisoned=true;throw;}
    }catch(const std::exception& e){why=e.what();return -1;}
}
extern "C" int decoder_step(Decoder* d,int token,int predict,TwinResult* out){
    try{
        why.clear();require(d&&out,"missing decoder argument");
        std::lock_guard<std::mutex> lock(d->guard);
        require(!d->t.poisoned,"reopen failed decoder");
        check(cudaSetDevice(0));
        try{return d->step(token,predict!=0,out);}
        catch(...){d->t.poisoned=true;throw;}
    }catch(const std::exception& e){why=e.what();return -1;}
}
extern "C" int decoder_window(Decoder* d,const int* tokens,int count,int predict,int* output,TwinResult* reports,uint64_t* stats){
    try{
        why.clear();require(d&&tokens&&output&&reports&&stats,"missing window argument");
        std::lock_guard<std::mutex> lock(d->guard);
        require(!d->t.poisoned,"decoder failed earlier");
        check(cudaSetDevice(0));
        try{return d->window(tokens,count,predict!=0,output,reports,stats);}
        catch(...){d->t.poisoned=true;throw;}
    }catch(const std::exception& e){why=e.what();return -1;}
}
extern "C" int decoder_self(Decoder* d,int last,int n,int layers,float cutoff,int* ids,float* probs,int* hits){
    try{
        why.clear();require(d&&ids&&probs&&hits&&last>=0&&last<V&&n>=1&&n<B&&
            layers>=1&&layers<=L&&cutoff>=0&&cutoff<=1,"bad self draft arguments");
        std::lock_guard<std::mutex> lock(d->guard);
        require(!d->spark&&!d->t.poisoned&&d->pos>0&&d->pos+n<d->maxCtx,"invalid draft position");
        check(cudaSetDevice(0));
        try{return d->speculate(last,n,layers,cutoff,ids,probs,hits);}
        catch(...){d->t.poisoned=true;throw;}
    }catch(const std::exception& e){why=e.what();return -1;}
}
extern "C" int decoder_draft(Decoder* d,int last,int n,int* ids,float* conf,uint64_t* bytes){
    try{
        why.clear();require(d&&d->spark&&ids&&conf&&bytes&&last>=0&&last<V&&n>0&&(n<=T||(n<=7&&qalt_os::env_has("TC_SPARK_TWO"))),"bad DSpark arguments");
        std::lock_guard<std::mutex> lock(d->guard);
        require(!d->t.poisoned&&d->pos>0&&d->pos+n<d->maxCtx&&d->sparkSeededPos==d->pos-1,"bad MTP position");
        check(cudaSetDevice(0));
        auto before=d->spark->transferred;
        d->written(d->pos+T+(n>T?4:0));
        int first=n>T?4:n;
        d->spark->propose(d->embeddings.ptr,d->head,d->pos,last,first,ids,conf);
        if(n>T){
            bool extend=true;
            for(int i=0;i<4;i++)extend&=conf[i]>.80f&&ids[i]!=1;
            // Positions pos..pos+3 still contain this block's approximate
            // draft KV. Verification overwrites them with real injected taps.
            if(extend)d->spark->propose(d->embeddings.ptr,d->head,d->pos+4,ids[3],n-4,ids+4,conf+4);
            else n=4;
        }
        *bytes=d->spark->transferred-before;
        return n;
    }catch(const std::exception& e){why=e.what();if(d)d->t.poisoned=true;return -1;}
}
extern "C" int decoder_eagle(Decoder* d,int last,int n,float cutoff,int* ids,float* probs){
    try{
        why.clear();require(d&&d->draft&&ids&&probs&&cutoff>=0&&cutoff<=1,"invalid EAGLE arguments");
        std::lock_guard<std::mutex> lock(d->guard);
        require(!d->t.poisoned,"decoder failed earlier");
        check(cudaSetDevice(0));
        require(n>=1&&n<=4&&d->pos+n<=d->maxCtx,"bad draft length");
        if(d->pos+n>eagle::DraftLimit)return 0;
        return d->draft->propose(d->pos,last,n,cutoff,ids,probs);
    }catch(const std::exception& e){why=e.what();if(d)d->t.poisoned=true;return -1;}
}
extern "C" void decoder_close(Decoder* d){if(d){cudaSetDevice(0);delete d;}}
