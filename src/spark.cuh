#pragma once
// DSpark-1017 (Q8_0) and DSpark-1214 (BF16) share the same MXFP4 router.
namespace tc {
constexpr int T=5, DK=3, E=128, SLOTS=16;
constexpr size_t mxsize=D*H/32*17;
struct Picks {int id[DK];float w[DK];};
struct MXRoute {
    const Byte* mat;
    int count,pos[T],slot[T];
};
struct MJob {
    MXRoute rows[T*DK]{};
    int size=0;
    void add(const Byte* p,int j,int k){
        int i=0;
        while(i<size&&rows[i].mat!=p)++i;
        if(i==size)rows[size++].mat=p;
        auto& r=rows[i];
        require(r.count<T,"duplicate DSpark route");
        r.pos[r.count]=j;r.slot[r.count++]=k;
    }
};
// GPU-built counterpart of MJob. Experts are named by id, since every one is
// resident. The FFN grid is fixed at T*DK rows, so a captured graph stays valid.
struct MJobDirect {
    struct Row {int id,count,pos[T],slot[T];};
    int size;
    Row rows[T*DK];
};
struct Scratch {float hidden[T][DK][H],parts[T][DK][D],score[T][E];Picks picks[T];MJobDirect direct;};
template<class Row>
__global__ void tap_mean(const Row* d,float* taps,int stride){
    int i=blockIdx.x*256+threadIdx.x;
    auto h=d[blockIdx.y].h;
    taps[blockIdx.y*stride+i]=.25f*(h[i]+h[i+D]+h[i+2*D]+h[i+3*D]);
}
__global__ void score128(State* d,const float* w,Scratch* scratch){
    int i=blockIdx.x*4+threadIdx.x/32,j=blockIdx.y;
    float z=0;
    for(int k=threadIdx.x%32;k<D;k+=32)z=fmaf(w[i*D+k],d[j].x[k],z);
    z=sum32(z);
    if(!(threadIdx.x%32))scratch->score[j][i]=sqrtf(fmaxf(z,0.f)+log1pf(expf(-fabsf(z))));
}
__global__ void gate128(Scratch* scratch,const float* bias,Picks* p){
    int i=threadIdx.x,j=blockIdx.x;
    __shared__ float a[E];
    a[i]=scratch->score[j][i];
    __syncthreads();
    if(!i){
        float sum=0;
        for(int k=0;k<DK;k++){
            int m=0;
            for(int u=1;u<E;u++)if(a[u]+bias[u]>a[m]+bias[m])m=u;
            p[j].id[k]=m;p[j].w[k]=a[m];sum+=a[m];a[m]=-CUDART_INF_F;
        }
        for(int k=0;k<DK;k++)p[j].w[k]*=1.5f/(sum+1e-20f);
    }
}
__device__ float mxDot(const Byte* w,const float* x,int row,int n){
    // GGUF MXFP4: E8M0 plus 16 E2M1 pairs, lanes i and i+16.
    w+=row*(n/32)*17;
    int lane=threadIdx.x%32;
    float sum=0;
    for(int j=lane;j<n/2;j+=32){
        const auto p=w+(j/16)*17;
        float2 a=unpack4(p[1+j%16]);
        float scale=p[0]?__uint_as_float(unsigned(p[0])<<23):0x1p-127f;
        int i=(j/16)*32+j%16;
        sum+=scale*(a.x*x[i]+a.y*x[i+16]);
    }
    return sum32(sum);
}
// Each MXFP4 block is decoded once for every position using this expert.
// w is the gate or down matrix, and up is used by the gated pass only.
template<bool gate,class Row>
__device__ __forceinline__ void mxFFN(State* d,Scratch* z,const Row& job,const Byte* w,[[maybe_unused]] const Byte* up){
    int r=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;
    constexpr int n=gate?D:H;
    const int count=job.count;
    w+=r*(n/32)*17;
    if constexpr(gate)up+=r*(n/32)*17;
    const float* x[T];
    #pragma unroll
    for(int j=0;j<T;j++)
        x[j]=gate?d[job.pos[j]].x:z->hidden[job.pos[j]][job.slot[j]];
    float sums[T]{};
    [[maybe_unused]] float ups[T]{};
    for(int i=lane;i<n/2;i+=32){
        auto p=w+(i/16)*17;
        int q=(i/16)*32+i%16;
        float2 a=unpack4(p[1+i%16]);
        [[maybe_unused]] float2 b{};
        float s=p[0]?__uint_as_float(unsigned(p[0])<<23):0x1p-127f;
        [[maybe_unused]] float t=0;
        if constexpr(gate){
            p=up+(i/16)*17;b=unpack4(p[1+i%16]);
            t=p[0]?__uint_as_float(unsigned(p[0])<<23):0x1p-127f;
        }
        #pragma unroll
        for(int j=0;j<T;j++)if(j<count){
            float l=x[j][q],h=x[j][q+16];
            sums[j]+=s*(a.x*l+a.y*h);
            if constexpr(gate)ups[j]+=t*(b.x*l+b.y*h);
        }
    }
    #pragma unroll
    for(int j=0;j<T;j++)if(j<count){
        float a=sum32(sums[j]);
        if constexpr(gate){
            a=fminf(10.f,a);
            float b=fmaxf(-10.f,fminf(10.f,sum32(ups[j])));
            if(!lane)z->hidden[job.pos[j]][job.slot[j]][r]=a*b/(1.f+expf(-a));
        }else if(!lane)z->parts[job.pos[j]][job.slot[j]][r]=a;
    }
}
// Cached slots interleave the gate, down and up matrices of one expert.
template<bool gate>
__global__ void sparkFFN(State* d,Scratch* z,const __grid_constant__ MJob jobs){
    const auto& job=jobs.rows[blockIdx.y];
    mxFFN<gate>(d,z,job,job.mat+(gate?0:mxsize),job.mat+2*mxsize);
}
// The resident slab keeps GGUF order: three separate [E][mxsize] arrays.
// base is gate or down. Rows past the deduplicated job exit at once.
template<bool gate>
__global__ void sparkFFNDirect(State* d,Scratch* z,const MJobDirect* jobs,const Byte* base,const Byte* upBase){
    if(int(blockIdx.y)>=jobs->size)return;
    const auto& job=jobs->rows[blockIdx.y];
    const size_t at=size_t(job.id)*mxsize;
    mxFFN<gate>(d,z,job,base+at,gate?upBase+at:nullptr);
}
// One warp replaces the host router pass: drop ranks past activeDk, rescale
// the rest to 1.5, and merge equal experts across positions. There is no host
// check here, so an unusable route becomes NaN and propose() rejects it.
__global__ void buildMJobDirect(Scratch* z,int activeDk,MJobDirect* out){
    if(threadIdx.x)return;
    int size=0;
    for(int j=0;j<T;j++){
        auto& p=z->picks[j];
        float sum=0;
        for(int k=0;k<activeDk;k++)sum+=p.w[k];
        if(!(sum>0))for(int k=0;k<activeDk;k++)p.w[k]=CUDART_NAN_F;
        else if(activeDk<DK)for(int k=0;k<activeDk;k++)p.w[k]*=1.5f/sum;
        for(int k=activeDk;k<DK;k++)p.w[k]=0;
        for(int k=0;k<activeDk;k++){
            int i=0;
            while(i<size&&out->rows[i].id!=p.id[k])++i;
            auto& r=out->rows[i];
            if(i==size){
                r.id=p.id[k];r.count=0;++size;
                for(int q=0;q<T;q++)r.pos[q]=r.slot[q]=0;
            }
            // NaN scores can repeat an id within one position. Stay in bounds.
            if(r.count<T){r.pos[r.count]=j;r.slot[r.count++]=k;}
        }
    }
    out->size=size;
}
__global__ void sparkAct(State* d){
    auto& v=d[blockIdx.y];
    int i=blockIdx.x*256+threadIdx.x;
    float a=fminf(10.f,v.q[i]),b=fminf(10.f,fmaxf(-10.f,v.o[i]));
    v.oa[i]=a*b/(1.f+expf(-a));
}
__global__ void sparkCombine(State* d,Scratch* z){
    int j=blockIdx.y,i=blockIdx.x*256+threadIdx.x;
    float y=d[j].ff[i];
    for(int k=0;k<DK;k++)if(z->picks[j].w[k])y+=z->picks[j].w[k]*z->parts[j][k][i];
    d[j].ff[i]=y;
}
__device__ float bf(unsigned short x){return __uint_as_float(unsigned(x)<<16);}
__global__ void markov(float* logits,const unsigned short* e,const unsigned short* head,int first,const int* previous){
    int token=previous?*previous:first;
    if(token<0||token>=V)return;
    e+=256*token;
    int v=blockIdx.x*4+threadIdx.x/32;
    float a=0;
    for(int i=threadIdx.x%32;i<256;i+=32)a+=bf(e[i])*bf(head[v*256+i]);
    a=sum32(a);
    if(!(threadIdx.x%32))logits[v]+=a;
}
// GGML Q8_0 head: eight 34-byte blocks per row, FP16 scale then 32 int8.
// Lane i owns element i of every block.
__global__ void markovQ8(float* logits,const unsigned short* e,const Byte* head,int first,const int* previous){
    int token=previous?*previous:first;
    if(token<0||token>=V)return;
    e+=256*token;
    int v=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;
    head+=size_t(v)*(256/32*34);
    float a=0;
    #pragma unroll
    for(int b=0;b<256/32;b++){
        auto p=head+b*34;
        a+=f16(u16(p))*float((signed char)p[2+lane])*bf(e[b*32+lane]);
    }
    a=sum32(a);
    if(!lane)logits[v]+=a;
}
__global__ void confidence(const float* x,const unsigned short* e,const float* w,float* out,int first,const int* previous){
    int token=previous?*previous:first;
    if(token<0||token>=V)return;
    e+=256*token;
    int i=threadIdx.x;
    float a=bf(e[i])*w[D+i];
    for(int j=i;j<D;j+=256)a+=w[j]*x[j];
    a=reduce(a);
    if(!i)*out=1.f/(1+expf(-a));
}
// One weight load serves all five positions. Keep dense()'s warp reduction
// and 32-stride FMA order, including the eight independent OA input slices.
template<int kind>
__device__ __forceinline__ void sparkDot(const Byte* w,const float* input,float* output,int n,bool sliced){
    int row=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;
    constexpr int stride=sizeof(State)/sizeof(float);
    if(sliced)input+=4096*(row/1024);
    float acc[T]{};
    #pragma unroll 4
    for(int i=lane;i<n;i+=32){
        float a;
        if constexpr(kind==30)a=bf(((const unsigned short*)w)[row*n+i]);
        else{
            auto p=w+(row*n+i)/32*34;
            a=f16(u16(p))*float((signed char)p[2+lane]);
        }
        #pragma unroll
        for(int j=0;j<T;j++)acc[j]=fmaf(a,input[j*stride+i],acc[j]);
    }
    #pragma unroll
    for(int j=0;j<T;j++){
        float v=sum32(acc[j]);
        if(!lane)output[j*stride+row]=v;
    }
}
__global__ void sparkQ8(const Byte* w,const float* input,float* output,int n,bool sliced){
    sparkDot<8>(w,input,output,n,sliced);
}
__global__ void sparkBF16(const Byte* w,const float* input,float* output,int n,bool sliced){
    sparkDot<30>(w,input,output,n,sliced);
}
inline int sparkDK(){
    auto opt=qalt_os::env_str("TC_SPARK_DK");
    auto size=opt.size();
    require(!size||(size==1&&opt[0]>='0'&&opt[0]<='3'),"bad DSpark DK");
    return size?opt[0]-'0':DK;
}
inline int sparkSlots(int dk){
    auto opt=qalt_os::env_str("TC_SPARK_SLOTS");
    auto size=opt.size();
    require(size<8&&opt.find_first_not_of("0123456789")==std::string::npos,"bad slot count");
    if(!dk){require(!size,"shared-only DSpark has no slots");return 0;}
    int n=size?std::stoi(opt):T*dk+1;
    require(n>=T*dk&&n<=SLOTS,"insufficient DSpark slots");
    return n;
}
// Unified memory has one physical pool. Keep every routed expert GPU-resident
// instead of copying it from pinned memory into a slot cache.
inline bool sparkZeroCopy(int dk){
    return dk>0&&qalt_os::env_has("QALT_UNIFIED_MEM")&&qalt_os::env_str("TC_SPARK_ZERO_COPY")!="0";
}
struct GraphSegment {
    cudaGraphExec_t exec{};
    ~GraphSegment(){if(exec)cudaGraphExecDestroy(exec);}
    template<class F> void run(cudaStream_t s,bool fast,F launch){
        if(!fast){launch();return;}
        if(!exec){
            cudaGraph_t graph{};
            check(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
            launch();
            check(cudaStreamEndCapture(s,&graph));
            auto rc=cudaGraphInstantiate(&exec,graph,0);
            cudaGraphDestroy(graph);check(rc);
        }
        check(cudaGraphLaunch(exec,s));
    }
};
// Shared-only and zero-copy drafts have no intermediate host barriers. Collect
// all dependent Markov decisions into one transfer after the last greedy step.
__global__ void collectDraft(const State* d,int2* outputs){
    int j=threadIdx.x;
    outputs[j]=make_int2(d[j].winner,__float_as_int(d[j].tmp[0]));
}
struct Spark {
    // Legacy tests/numeric.cu addresses the 1017 MXFP4 fixture directly.
    // The loader below derives every offset, including the expert slab.
    static constexpr size_t base=5265728;
    static constexpr size_t expertBytes=9ull*E*mxsize;
    struct Block {
        const Byte *qa,*qb,*kv,*oa,*ob,*gate,*down,*up,*expert[3];
        const float *sink,*kn,*qn,*an,*fn,*router,*bias,*af,*as,*ab,*ff,*fs,*fb;
    } blocks[3]{};
    const Byte* fc;
    const float *encNorm,*confProj,*outputNorm;
    const unsigned short* markovW1;
    const Byte* markovW2;

    // Parse once, before sizing the target cache. Keep the same file open
    // through upload so the budget and tensor bindings use one directory.
    struct File {
        std::ifstream f;
        std::unordered_map<std::string,Tensor> dir;
        int dk=sparkDK();
        bool zeroCopy=sparkZeroCopy(dk);
        int capacity=zeroCopy?0:sparkSlots(dk);
        size_t dataStart,denseBytes;
        size_t hostBytes()const{return dk&&!zeroCopy?expertBytes:0;}
        size_t deviceBytes()const{
            return denseBytes+(zeroCopy?expertBytes:0)+9*capacity*mxsize+sizeof(AttentionScratch)+sizeof(Scratch)
                +T*sizeof(State)+sizeof(Q81)*T*1024;
        }
        File(){
            auto path=envPath("TC_SPARK_PATH");
            require(!path.empty()&&path.native().size()<2048,"missing DSpark path");
            f.exceptions(std::ios::failbit|std::ios::badbit);
            f.open(path,std::ios::binary);
            auto u32=[&]{return Index::num<uint32_t>(f);};
            auto u64=[&]{return Index::num<uint64_t>(f);};
            require(u32()==0x46554747&&u32()==3&&u64()==78,"expected DSpark GGUF v3 with 78 tensors");
            auto metadata=u64();
            require(metadata<=65536,"bad DSpark metadata count");
            size_t align=32;
            // Tokenizer strings dominate the header. Skip their payloads
            // in the buffered stream instead of allocating a vocabulary.
            constexpr size_t widths[]={1,1,2,2,4,4,4,1,0,0,8,8,8};
            constexpr size_t limit=64*MiB;
            for(uint64_t i=0;i<metadata;i++){
                auto name=Index::str(f);
                auto type=u32();
                if(name=="general.alignment"){
                    require(type==4,"bad DSpark alignment type");
                    align=u32();
                    require(align>=4&&align<=4096&&!(align&(align-1)),"bad DSpark alignment");
                    continue;
                }
                uint64_t count=1;
                if(type==9){type=u32();count=u64();}
                require(type<13&&type!=9&&count<=limit,"bad DSpark metadata");
                if(type==8){
                    while(count--){
                        auto bytes=u64();
                        require(bytes<=limit,"oversized DSpark string");
                        f.ignore(bytes);
                    }
                }else f.ignore(count*widths[type]);
                require(size_t(f.tellg())<=limit,"oversized DSpark header");
            }
            auto aligned=[&](size_t n){return (n+align-1)&~(align-1);};
            std::vector<const Tensor*> order;
            for(int i=0;i<78;i++){
                auto name=Index::str(f);
                Tensor t{};
                auto rank=u32();
                require(rank>=1&&rank<=3,"bad DSpark rank "+name);
                size_t n=1;
                while(rank--){
                    auto dim=u64();
                    require(dim&&dim<=V,"bad DSpark dimension "+name);
                    t.shape.push_back(dim);n*=dim;
                }
                t.type=int(u32());t.off=u64();
                switch(t.type){
                    case 0:t.bytes=4*n;break;
                    case 8:t.bytes=n/32*34;break;
                    case 30:t.bytes=2*n;break;
                    case 39:t.bytes=n/32*17;break;
                    default:throw std::runtime_error("bad DSpark type "+name);
                }
                auto entry=dir.emplace(name,std::move(t));
                require(entry.second,"duplicate DSpark tensor "+name);
                order.push_back(&entry.first->second);
            }
            dataStart=aligned(size_t(f.tellg()));
            auto bytes=std::filesystem::file_size(path);
            require(bytes>dataStart+expertBytes&&bytes<=dataStart+expertBytes+2048*MiB,"bad DSpark file size");
            denseBytes=bytes-dataStart-expertBytes;
            std::sort(order.begin(),order.end(),[](auto a,auto b){return a->off<b->off;});
            size_t end=0;
            for(auto t:order){
                require(t->off==end&&t->bytes<=bytes-dataStart-end&&
                    (end<expertBytes)==(t->type==39),"bad DSpark tensor extent");
                end+=aligned(t->bytes);
                require(end<=bytes-dataStart,"truncated DSpark data");
            }
            require(end==bytes-dataStart,"bad DSpark payload length");
        }
        const Tensor& get(const std::string& name)const{
            auto it=dir.find(name);
            require(it!=dir.end(),"missing DSpark tensor "+name);
            return it->second;
        }
    };
    bool noiseReady=false;
    bool zeroCopy;
    int dk,capacity,denseKind,markovKind;
    bool fast=qalt_os::env_has("TC_SPARK_DK");
    bool bonus=qalt_os::env_has("TC_SPARK_HITS");
    // TC_SPARK_HITS adds resident top-DK routes past dk. Zero-copy holds every
    // expert, so there it selects all of them.
    int activeDk=zeroCopy&&bonus?DK:dk;
    GraphSegment prefix[3],suffix[3];
    Arena quant{sizeof(Q81)*T*(32768/32)};
    int freq[3][E]{};
    ~Spark(){cudaStreamSynchronize(s);cudaStreamSynchronize(copy);}
    Arena attnTmp{sizeof(AttentionScratch)},cpu,expertGpu,weights,slots,scratch{sizeof(Scratch)},states{T*sizeof(State)},host{4096,true};
    State* d=(State*)states.ptr;
    Scratch* z=(Scratch*)scratch.ptr;
    Timeline* kv;
    cudaStream_t s,copy;
    Event ready;
    int ids[3][SLOTS],used[3][SLOTS]{},epoch=0;
    uint64_t transferred=0;
    Spark(File& file,Timeline* tl,State* source,cudaStream_t st,cudaStream_t cp):
        zeroCopy(file.zeroCopy),dk(file.dk),capacity(file.capacity),denseKind(file.get("fc.weight").type),
        markovKind(file.get("markov_w2.weight").type),
        cpu(dk&&!zeroCopy?expertBytes:1,true),expertGpu(zeroCopy?expertBytes:1),weights(file.denseBytes),
        slots(capacity?9*capacity*mxsize:1),kv(tl),s(st),copy(cp){
        require(denseKind==8||denseKind==30,"expected Q8_0 or BF16 DSpark projections");
        require(markovKind==8||markovKind==30,"expected Q8_0 or BF16 DSpark Markov head");
        auto bind=[&](const std::string& name,int kind,std::vector<uint64_t> dims)->const Byte*{
            auto& t=file.get(name);
            require(t.type==kind&&t.shape==dims,"unsupported DSpark tensor "+name);
            if(kind==39)return dk?(zeroCopy?expertGpu.ptr:cpu.ptr)+t.off:nullptr;
            return weights.ptr+(t.off-expertBytes);
        };
        fc=bind("fc.weight",denseKind,{3*D,D});
        encNorm=(const float*)bind("enc.output_norm.weight",0,{D});
        outputNorm=(const float*)bind("output_norm.weight",0,{D});
        confProj=(const float*)bind("conf_proj.weight",0,{D+256,1});
        markovW1=(const unsigned short*)bind("markov_w1.weight",30,{256,V});
        markovW2=bind("markov_w2.weight",markovKind,{256,V});
        for(int i=0;i<3;i++){
            auto& b=blocks[i];
            auto pre="blk."+std::to_string(i)+".";
            auto fp=[&](const char* key,uint64_t n){
                return (const float*)bind(pre+key+".weight",0,{n});
            };
            auto mat=[&](const char* key,uint64_t n,uint64_t m){
                return bind(pre+key+".weight",denseKind,{n,m});
            };
            b.sink=fp("attn_sinks",64);b.kn=fp("attn_kv_a_norm",HD);b.qn=fp("attn_q_a_norm",1280);
            b.an=fp("attn_norm",D);b.fn=fp("ffn_norm",D);
            b.kv=mat("attn_kv",D,HD);b.qa=mat("attn_q_a",D,1280);b.qb=mat("attn_q_b",1280,32768);
            b.oa=mat("attn_output_a",4096,8192);b.ob=mat("attn_output_b",8192,D);
            b.gate=mat("ffn_gate_shexp",D,H);b.down=mat("ffn_down_shexp",H,D);b.up=mat("ffn_up_shexp",D,H);
            b.router=(const float*)bind(pre+"ffn_gate_inp.weight",0,{D,E});
            b.bias=(const float*)bind(pre+"exp_probs_b.bias",0,{E});
            b.af=(const float*)bind(pre+"hc_attn_fn.weight",0,{4*D,24});
            b.ff=(const float*)bind(pre+"hc_ffn_fn.weight",0,{4*D,24});
            b.as=fp("hc_attn_scale",3);b.ab=fp("hc_attn_base",24);
            b.fs=fp("hc_ffn_scale",3);b.fb=fp("hc_ffn_base",24);
            b.expert[0]=bind(pre+"ffn_gate_exps.weight",39,{D,H,E});
            b.expert[1]=bind(pre+"ffn_down_exps.weight",39,{H,D,E});
            b.expert[2]=bind(pre+"ffn_up_exps.weight",39,{D,H,E});
        }
        auto& f=file.f;
        f.seekg(file.dataStart+(dk?0:expertBytes));
        if(dk&&!zeroCopy)for(size_t i=0;i<expertBytes;i+=16*MiB)
            f.read((char*)cpu.ptr+i,std::min(16*MiB,expertBytes-i));
        Arena stage(16*MiB,true);
        auto upload=[&](Byte* dst,size_t bytes){
            for(size_t i=0;i<bytes;i+=16*MiB){
                auto n=std::min(16*MiB,bytes-i);
                f.read((char*)stage.ptr,n);
                check(cudaMemcpy(dst+i,stage.ptr,n,cudaMemcpyHostToDevice));
            }
        };
        // Routed experts come first in the file, then the dense tensors.
        if(zeroCopy)upload(expertGpu.ptr,expertBytes);
        upload(weights.ptr,file.denseBytes);
        std::fprintf(stderr,"spark_kind=%d spark_dk=%d spark_slots=%d spark_mib=%.2f spark_host_mib=%.2f spark_fast=%d spark_hits=%d spark_zero_copy=%d spark_markov_kind=%d spark_active_dk=%d\n",
            denseKind,dk,capacity*3,file.deviceBytes()/double(MiB),file.hostBytes()/double(MiB),int(fast),int(bonus),
            int(zeroCopy),markovKind,activeDk);
        memset(ids,255,sizeof ids);
        for(int j=0;j<T;j++)check(cudaMemcpy(d[j].freq,source->freq,sizeof(d->freq),cudaMemcpyDeviceToDevice));
    }
    // The scalar dense kernel supports both formats. Full prompt tiles can
    // share each weight across five rows without quantizing the tap inputs.
    void seed(State* main,int pos,int rows=1){
        constexpr int stride=sizeof(State)/sizeof(float);
        auto mv=[&](const Byte* w,const float* x,float* y,int n,int m){
            if(rows==1)dense<<<m/4,128,0,s>>>(w,x,y,n,denseKind);
            else if(denseKind==30)sparkBF16<<<m/4,128,0,s>>>(w,x,y,n,false);
            else sparkQ8<<<m/4,128,0,s>>>(w,x,y,n,false);
        };
        mv(fc,main->taps,main->tmp,3*D,D);
        norm<<<dim3(1,rows),256,0,s>>>(main->tmp,encNorm,D,stride);
        for(int b=0;b<3;b++){
            mv(blocks[b].kv,main->tmp,main->key,D,HD);
            norm<<<dim3(1,rows),256,0,s>>>(main->key,blocks[b].kn,HD,stride);
            rotate<<<dim3(1,rows),HD,0,s>>>(main->key,main->freq[0],pos,1,false,kv->ring[L+b],nullptr,stride,1,pos);
        }
    }
    void projectQ8(const Byte* a,const float* x,float* y,int n,int m,bool sliced){
        if(!fast){sparkQ8<<<m/4,128,0,s>>>(a,x,y,n,sliced);return;}
        int input=sliced?32768:n;
        auto q=(Q81*)quant.ptr;
        quantRows<<<dim3(input/256,T),256,0,s>>>(x,q,input,sizeof(State)/4);
        mmqDense<8,T><<<m/4,128,0,s>>>(a,q,y,n,T,sizeof(State)/4,sliced);
    }
    void projectDense(const Byte* w,const float* x,float* y,int n,int m,bool sliced=false){
        if(denseKind==30)sparkBF16<<<m/4,128,0,s>>>(w,x,y,n,sliced);
        else projectQ8(w,x,y,n,m,sliced);
    }
    void projectShared(const Block& w){
        projectDense(w.gate,d->x,d->q,D,H);
        projectDense(w.up,d->x,d->o,D,H);
        sparkAct<<<dim3(H/256,T),256,0,s>>>(d);
        projectDense(w.down,d->oa,d->ff,H,D);
    }
    void layer(int b,int pos){
        const auto& w=blocks[b];
        prefix[b].run(s,fast,[&]{
            for(int j=0;j<T;j++){
                auto& v=d[j];
                hcDot<<<24,256,0,s>>>(v.h,w.af,v.tmp);
                hcBalance<<<1,32,0,s>>>(v.tmp,w.as,w.ab,&v.a);
                collapse<<<20,256,0,s>>>(v.h,&v.b,v.x);
                norm<<<1,256,0,s>>>(v.x,w.an,D);
            }
            projectDense(w.qa,d->x,d->qr,D,1280);
            for(int j=0;j<T;j++)norm<<<1,256,0,s>>>(d[j].qr,w.qn,1280);
            projectDense(w.qb,d->qr,d->q,1280,32768);
            projectDense(w.kv,d->x,d->key,D,HD);
        });
        for(int j=0;j<T;j++){
            auto& v=d[j];
            rotate<<<64,512,0,s>>>(v.q,v.freq[0],pos+j,0,false);
            norm<<<1,256,0,s>>>(v.key,w.kn,HD);
            rotate<<<1,512,0,s>>>(v.key,v.freq[0],pos+j,1,false,&kv->ring[L+b][(pos+j)%RING_CAP]);
        }
        for(int j=0;j<T;j++){
            auto& v=d[j];
            decodeAttention(&v,kv,pos,L+b,0,std::min(W,pos)+T,0,w.sink,(AttentionScratch*)attnTmp.ptr,s);
            rotate<<<64,512,0,s>>>(v.o,v.freq[0],pos+j,1,true);
        }
        suffix[b].run(s,fast,[&]{
            projectDense(w.oa,d->o,d->oa,4096,8192,true);
            projectDense(w.ob,d->oa,d->tmp,8192,D);
            for(int j=0;j<T;j++){
                auto& v=d[j];
                expand<<<20,256,0,s>>>(v.h,&v.a,v.tmp);
                hcDot<<<24,256,0,s>>>(v.h,w.ff,v.tmp);
                hcBalance<<<1,32,0,s>>>(v.tmp,w.fs,w.fb,&v.b);
                collapse<<<20,256,0,s>>>(v.h,&v.a,v.x);
                norm<<<1,256,0,s>>>(v.x,w.fn,D);
            }
            if(dk){
                score128<<<dim3(E/4,T),128,0,s>>>(d,w.router,z);
                gate128<<<T,E,0,s>>>(z,w.bias,z->picks);
                if(zeroCopy){
                    // Routing stays on the GPU, so the whole tail is one graph.
                    auto jobs=&z->direct;
                    buildMJobDirect<<<1,32,0,s>>>(z,activeDk,jobs);
                    projectShared(w);
                    sparkFFNDirect<true><<<dim3(H/4,T*DK),128,0,s>>>(d,z,jobs,w.expert[0],w.expert[2]);
                    sparkFFNDirect<false><<<dim3(D/4,T*DK),128,0,s>>>(d,z,jobs,w.expert[1],nullptr);
                    sparkCombine<<<dim3(20,T),256,0,s>>>(d,z);
                    for(int j=0;j<T;j++)expand<<<20,256,0,s>>>(d[j].h,&d[j].b,d[j].ff);
                }
            }else{
                // No routed draft work. Capture the complete shared tail,
                // avoiding three host barriers and all draft MXFP4 traffic.
                projectShared(w);
                for(int j=0;j<T;j++)expand<<<20,256,0,s>>>(d[j].h,&d[j].b,d[j].ff);
            }
        });
        if(!dk||zeroCopy)return;
        auto picks=(Picks*)host.ptr;
        check(cudaMemcpyAsync(picks,z->picks,sizeof(z->picks),cudaMemcpyDeviceToHost,s));
        ready.mark(s);
        MJob job{};
        projectShared(w);
        ready.await();++epoch;
        if(epoch%96==0)for(auto& row:freq)for(auto& x:row)x/=2;
        auto findSlot=[&](int id){return int(std::find(ids[b],ids[b]+capacity,id)-ids[b]);};
        for(int j=0;j<T;j++)for(int k=0;k<DK;k++){
            int id=picks[j].id[k];
            require(id>=0&&id<E&&std::isfinite(picks[j].w[k]),"bad MTP route");
            if(k>=dk)continue;
            ++freq[b][id];
            int r=findSlot(id);
            if(r<capacity)used[b][r]=epoch;
        }
        for(int j=0;j<T;j++)for(int k=0;k<dk;k++){
            int id=picks[j].id[k];
            if(findSlot(id)<capacity)continue;
            int r=-1;
            for(int i=0;i<capacity;i++){
                if(used[b][i]==epoch)continue;
                if(ids[b][i]<0){r=i;break;}
                auto priority=[&](int a){return std::make_pair(fast?freq[b][ids[b][a]]:0,used[b][a]);};
                if(r<0||priority(i)<priority(r))r=i;
            }
            require(r>=0,"MTP cache full");
            used[b][r]=epoch;ids[b][r]=id;
            auto dst=slots.ptr+3*mxsize*(b*capacity+r);
            for(int q=0;q<3;q++){
                auto src=w.expert[q]+mxsize*id;
                check(cudaMemcpyAsync(dst+q*mxsize,src,mxsize,cudaMemcpyHostToDevice,copy));
                transferred+=mxsize;
            }
        }
        for(int j=0;j<T;j++){
            float sum=0;
            for(int k=0;k<DK;k++){
                int r=findSlot(picks[j].id[k]);
                if(k>=dk&&(!bonus||r==capacity)){picks[j].w[k]=0;continue;}
                job.add(slots.ptr+3*mxsize*(b*capacity+r),j,k);
                sum+=picks[j].w[k];
            }
            require(sum>0,"empty DSpark route");
            if(dk<DK)for(auto& w:picks[j].w)w*=1.5f/sum;
        }
        if(dk<DK)check(cudaMemcpyAsync(z->picks,picks,sizeof(z->picks),cudaMemcpyHostToDevice,s));
        ready.mark(copy);ready.block(s);
        sparkFFN<true><<<dim3(H/4,job.size),128,0,s>>>(d,z,job);
        sparkFFN<false><<<dim3(D/4,job.size),128,0,s>>>(d,z,job);
        sparkCombine<<<dim3(20,T),256,0,s>>>(d,z);
        for(int j=0;j<T;j++)expand<<<20,256,0,s>>>(d[j].h,&d[j].b,d[j].ff);
    }
    void propose(const Byte* emb,const Byte* head,int pos,int last,int n,int* out,float* conf){
        for(int j=0;j<T;j++){
            if(dk||!j||!noiseReady)
                check(cudaMemcpyAsync(d[j].embed,emb+(j?0:last)*sizeof(d->embed),sizeof(d->embed),cudaMemcpyHostToDevice,s));
            embed<<<20,256,0,s>>>(d+j);
        }
        noiseReady=true;
        for(int b=0;b<3;b++)layer(b,pos);
        for(int j=0;j<n;j++){
            auto& v=d[j];
            collapse<<<20,256,0,s>>>(v.h,&v.b,v.x);
            check(cudaMemcpyAsync(v.ff,v.x,D*4,cudaMemcpyDeviceToDevice,s));
            norm<<<1,256,0,s>>>(v.x,outputNorm,D);
        }
        if(fast)fastDense(head,d->x,d->head,D,V,13,n,sizeof(State)/4,(Q81*)quant.ptr,s);
        else if(n==1)dense<<<V/4,128,0,s>>>(head,d->x,d->head,D,13);
        else denseGroup<<<V/4,128,0,s>>>(head,d->x,d->head,D,n,false);
        for(int j=0;j<n;j++){
            auto& v=d[j];
            auto e=markovW1;
            auto prev=j?&d[j-1].winner:nullptr;
            confidence<<<1,256,0,s>>>(v.ff,e,confProj,v.tmp,last,prev);
            if(markovKind==8)markovQ8<<<V/4,128,0,s>>>(v.head,e,markovW2,last,prev);
            else markov<<<V/4,128,0,s>>>(v.head,e,(const unsigned short*)markovW2,last,prev);
            greedy<<<1,512,0,s>>>(&v);
            if(dk&&!zeroCopy){
                check(cudaMemcpyAsync(host.ptr+j*8,&v.winner,4,cudaMemcpyDeviceToHost,s));
                check(cudaMemcpyAsync(host.ptr+j*8+4,v.tmp,4,cudaMemcpyDeviceToHost,s));
            }
        }
        if(!dk||zeroCopy){
            // The Q8 workspace is dead after the LM head.
            collectDraft<<<1,n,0,s>>>(d,(int2*)quant.ptr);
            check(cudaMemcpyAsync(host.ptr,quant.ptr,n*sizeof(int2),cudaMemcpyDeviceToHost,s));
        }
        check(cudaStreamSynchronize(s));
        for(int j=0;j<n;j++){
            conf[j]=*(float*)(host.ptr+j*8+4);
            last=out[j]=*(int*)(host.ptr+j*8);
            require(std::isfinite(conf[j])&&last>=0,"invalid MTP result");
        }
    }
};
}
