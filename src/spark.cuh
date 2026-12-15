#pragma once
// DSpark-1017, pinned 6ba6ac1b... Q8_0/MXFP4 export. Byte offsets below
// are relative to that checkpoint's first dense tensor at 7224711488.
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
struct Scratch {float hidden[T][DK][H],parts[T][DK][D],score[T][E];Picks picks[T];};
__global__ void tap_mean(State* d,int l){
    int i=blockIdx.x*256+threadIdx.x;
    d->taps[l*D+i]=.25f*(d->h[i]+d->h[i+D]+d->h[i+2*D]+d->h[i+3*D]);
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
template<bool gate>
__global__ void sparkFFN(State* d,Scratch* z,const __grid_constant__ MJob jobs){
    int r=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;
    const auto& job=jobs.rows[blockIdx.y];
    constexpr int n=gate?D:H;
    auto w=job.mat+r*(n/32)*17+(gate?0:mxsize);
    const float* x[T];
    #pragma unroll
    for(int j=0;j<T;j++)
        x[j]=gate?d[job.pos[j]].x:z->hidden[job.pos[j]][job.slot[j]];
    float sums[T]{};
    [[maybe_unused]] float up[T]{};
    for(int i=lane;i<n/2;i+=32){
        auto p=w+(i/16)*17;
        int q=(i/16)*32+i%16;
        float2 a=unpack4(p[1+i%16]);
        [[maybe_unused]] float2 b{};
        float s=p[0]?__uint_as_float(unsigned(p[0])<<23):0x1p-127f;
        [[maybe_unused]] float t=0;
        if constexpr(gate){
            p+=2*mxsize;b=unpack4(p[1+i%16]);
            t=p[0]?__uint_as_float(unsigned(p[0])<<23):0x1p-127f;
        }
        #pragma unroll
        for(int j=0;j<T;j++)if(j<job.count){
            float l=x[j][q],h=x[j][q+16];
            sums[j]+=s*(a.x*l+a.y*h);
            if constexpr(gate)up[j]+=t*(b.x*l+b.y*h);
        }
    }
    #pragma unroll
    for(int j=0;j<T;j++)if(j<job.count){
        float a=sum32(sums[j]);
        if constexpr(gate){
            a=fminf(10.f,a);
            float b=fmaxf(-10.f,fminf(10.f,sum32(up[j])));
            if(!lane)z->hidden[job.pos[j]][job.slot[j]][r]=a*b/(1.f+expf(-a));
        }else if(!lane)z->parts[job.pos[j]][job.slot[j]][r]=a;
    }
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
// One Q8 weight decode serves all five parallel DSpark positions.
// Keep the exact per-lane 32-stride FMA sequence, including OA slices.
__global__ void sparkQ8(const Byte* w,const float* input,float* output,int n,bool sliced){
    int row=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;
    const float* x[T];
    #pragma unroll
    for(int j=0;j<T;j++)x[j]=(const float*)((const Byte*)input+j*sizeof(State))+(sliced?4096*(row/1024):0);
    float acc[T]{};
    auto p=w+row*(n/32)*34;
    #pragma unroll 4
    for(int i=lane;i<n;i+=32,p+=34){
        float a=f16(u16(p))*float((signed char)p[2+lane]);
        #pragma unroll
        for(int j=0;j<T;j++)acc[j]=fmaf(a,x[j][i],acc[j]);
    }
    #pragma unroll
    for(int j=0;j<T;j++){
        float v=sum32(acc[j]);
        if(!lane)((float*)((Byte*)output+j*sizeof(State)))[row]=v;
    }
}
inline int sparkDK(){
    char opt[8]{};
    auto size=GetEnvironmentVariableA("TC_SPARK_DK",opt,sizeof opt);
    require(!size||(size==1&&opt[0]>='0'&&opt[0]<='3'),"bad DSpark DK");
    return size?opt[0]-'0':DK;
}
inline int sparkSlots(){
    char opt[8]{};
    auto size=GetEnvironmentVariableA("TC_SPARK_SLOTS",opt,sizeof opt);
    require(size<sizeof opt,"bad slot count");
    if(!sparkDK()){require(!size,"shared-only DSpark has no slots");return 0;}
    int n=size?std::stoi(opt):T*sparkDK()+1;
    require(n>=T*sparkDK()&&n<=SLOTS,"insufficient DSpark slots");
    return n;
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
// The shared-only graph has no intermediate host barriers. Collect all
// dependent Markov decisions into one transfer after the last greedy step.
__global__ void collectDraft(const State* d,int2* outputs){
    int j=threadIdx.x;
    outputs[j]=make_int2(d[j].winner,__float_as_int(d[j].tmp[0]));
}
struct Spark {
    bool noiseReady=false;
    int dk=sparkDK(),capacity=sparkSlots();
    bool fast=GetEnvironmentVariableW(L"TC_SPARK_DK",nullptr,0)!=0;
    bool bonus=GetEnvironmentVariableW(L"TC_SPARK_HITS",nullptr,0)!=0;
    GraphSegment prefix[3],suffix[3];
    Arena quant{sizeof(Q81)*T*(32768/32)};
    int freq[3][E]{};
    ~Spark(){cudaStreamSynchronize(s);cudaStreamSynchronize(copy);}
    static constexpr size_t start=7224711488,base=5265728,bytes=7976914240;
    static_assert(start-base==9ull*E*mxsize);
    Arena attnTmp{sizeof(AttentionScratch)},cpu{dk?start-base:1,true},weights{bytes-start},slots{dk?9*capacity*mxsize:1},scratch{sizeof(Scratch)},states{T*sizeof(State)},host{4096,true};
    State* d=(State*)states.ptr;
    Scratch* z=(Scratch*)scratch.ptr;
    Timeline* kv;
    cudaStream_t s,copy;
    Event ready;
    int ids[3][SLOTS],used[3][SLOTS]{},epoch=0;
    uint64_t transferred=0;
    const Byte* p(int b){return weights.ptr+(b==0?0:b==1?262311936:441044992);}
    Spark(const char* root,Timeline* tl,State* source,cudaStream_t st,cudaStream_t cp):kv(tl),s(st),copy(cp){
        wchar_t path[2048]{};
        auto length=GetEnvironmentVariableW(L"TC_SPARK_PATH",path,2048);
        require(length&&length<2048,"missing DSpark path");
        require(std::filesystem::file_size(path)==bytes,"bad 1017 DSpark");
        std::ifstream f(std::filesystem::path(path),std::ios::binary);
        f.exceptions(std::ios::failbit|std::ios::badbit);
        f.seekg(dk?base:start);
        for(size_t i=0;dk&&i<start-base;i+=16*MiB)f.read((char*)cpu.ptr+i,std::min(16*MiB,start-base-i));
        Arena stage(16*MiB,true);
        for(size_t i=0;i<bytes-start;i+=16*MiB){
            auto n=std::min(16*MiB,bytes-start-i);
            f.read((char*)stage.ptr,n);
            check(cudaMemcpy(weights.ptr+i,stage.ptr,n,cudaMemcpyHostToDevice));
        }
        std::fprintf(stderr,"spark_dk=%d spark_slots=%d spark_mib=%.2f spark_fast=%d spark_hits=%d\n",
            dk,capacity*3,(9*capacity*mxsize+bytes-start+sizeof(AttentionScratch)+sizeof(Scratch)+T*sizeof(State)+sizeof(Q81)*T*1024)/double(MiB),int(fast),int(bonus));
        memset(ids,255,sizeof ids);
        for(int j=0;j<T;j++)check(cudaMemcpy(d[j].freq,source->freq,sizeof(d->freq),cudaMemcpyDeviceToDevice));
    }
    void mv(const Byte* a,const float* x,float* y,int n,int m){dense<<<m/4,128,0,s>>>(a,x,y,n,8);}
    void seed(State* main,int pos){
        mv(p(0)+178753536,main->taps,main->tmp,3*D,D);
        norm<<<1,256,0,s>>>(main->tmp,(float*)(p(0)+178733056),D);
        for(int b=0;b<3;b++){
            mv(p(b)+7424,main->tmp,main->key,D,HD);
            norm<<<1,256,0,s>>>(main->key,(float*)(p(b)+256),HD);
            rotate<<<1,HD,0,s>>>(main->key,main->freq[0],pos,1,false,&kv->ring[L+b][pos%RING_CAP]);
        }
    }
    void projectQ8(const Byte* a,const float* x,float* y,int n,int m,bool sliced){
        if(!fast){sparkQ8<<<m/4,128,0,s>>>(a,x,y,n,sliced);return;}
        int input=sliced?32768:n;
        auto q=(Q81*)quant.ptr;
        quantRows<<<dim3(input/256,T),256,0,s>>>(x,q,input,sizeof(State)/4);
        mmqDense<8,T><<<m/4,128,0,s>>>(a,q,y,n,T,sizeof(State)/4,sliced);
    }
    void projectShared(const Byte* shared){
        projectQ8(shared,d->x,d->q,D,H,false);
        projectQ8(shared+2*12533760,d->x,d->o,D,H,false);
        sparkAct<<<dim3(H/256,T),256,0,s>>>(d);
        projectQ8(shared+12533760,d->oa,d->ff,H,D,false);
    }
    void layer(int b,int pos){
        auto a=p(b);auto f=a+(b==2?21504:0);
        prefix[b].run(s,fast,[&]{
            for(int j=0;j<T;j++){
                auto& v=d[j];
                hcDot<<<24,256,0,s>>>(v.h,(float*)(f+174800736),v.tmp);
                hcBalance<<<1,32,0,s>>>(v.tmp,(float*)(f+176766816),(float*)(f+174800640),&v.a);
                collapse<<<20,256,0,s>>>(v.h,&v.b,v.x);
                norm<<<1,256,0,s>>>(v.x,(float*)(a+134536448),D);
            }
            projectQ8(a+83008768,d->x,d->qr,D,1280,false);
            for(int j=0;j<T;j++)norm<<<1,256,0,s>>>(d[j].qr,(float*)(a+2304),1280);
            projectQ8(a+89971968,d->qr,d->q,1280,32768,false);
            projectQ8(a+7424,d->x,d->key,D,HD,false);
        });
        for(int j=0;j<T;j++){
            auto& v=d[j];
            rotate<<<64,512,0,s>>>(v.q,v.freq[0],pos+j,0,false);
            norm<<<1,256,0,s>>>(v.key,(float*)(a+256),HD);
            rotate<<<1,512,0,s>>>(v.key,v.freq[0],pos+j,1,false,&kv->ring[L+b][(pos+j)%RING_CAP]);
        }
        for(int j=0;j<T;j++){
            auto& v=d[j];
            decodeAttention(&v,kv,pos,L+b,0,std::min(W,pos)+T,0,(float*)a,(AttentionScratch*)attnTmp.ptr,s);
            rotate<<<64,512,0,s>>>(v.o,v.freq[0],pos+j,1,true);
        }
        suffix[b].run(s,fast,[&]{
            projectQ8(a+2792704,d->o,d->oa,4096,8192,true);
            projectQ8(a+38444288,d->oa,d->tmp,8192,D,false);
            for(int j=0;j<T;j++){
                auto& v=d[j];
                expand<<<20,256,0,s>>>(v.h,&v.a,v.tmp);
                hcDot<<<24,256,0,s>>>(v.h,(float*)(f+176766944),v.tmp);
                hcBalance<<<1,32,0,s>>>(v.tmp,(float*)(f+178733024),(float*)(f+176766848),&v.b);
                collapse<<<20,256,0,s>>>(v.h,&v.a,v.x);
                norm<<<1,256,0,s>>>(v.x,(float*)(f+174780160),D);
            }
            if(dk){
                score128<<<dim3(E/4,T),128,0,s>>>(d,(float*)(f+134557440),z);
                gate128<<<T,E,0,s>>>(z,(float*)(f+134556928),z->picks);
            }else{
                // No routed draft work. Capture the complete shared tail,
                // avoiding three host barriers and all draft MXFP4 traffic.
                projectShared(f+137178880);
                for(int j=0;j<T;j++)expand<<<20,256,0,s>>>(d[j].h,&d[j].b,d[j].ff);
            }
        });
        if(!dk)return;
        auto picks=(Picks*)host.ptr;
        check(cudaMemcpyAsync(picks,z->picks,sizeof(z->picks),cudaMemcpyDeviceToHost,s));
        ready.mark(s);
        MJob job{};
        projectShared(f+137178880);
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
                auto src=cpu.ptr+mxsize*((3*b+q)*E+id);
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
            norm<<<1,256,0,s>>>(v.x,(float*)(weights.ptr+752182272),D);
        }
        if(fast)fastDense(head,d->x,d->head,D,V,13,n,sizeof(State)/4,(Q81*)quant.ptr,s);
        else if(n==1)dense<<<V/4,128,0,s>>>(head,d->x,d->head,D,13);
        else denseGroup<<<V/4,128,0,s>>>(head,d->x,d->head,D,n,false);
        for(int j=0;j<n;j++){
            auto& v=d[j];
            auto e=(const unsigned short*)(weights.ptr+619799552);
            auto prev=j?&d[j-1].winner:nullptr;
            confidence<<<1,256,0,s>>>(v.ff,e,(float*)(weights.ptr+575601920),v.tmp,last,prev);
            markov<<<V/4,128,0,s>>>(v.head,e,(const unsigned short*)(weights.ptr+685990912),last,prev);
            greedy<<<1,512,0,s>>>(&v);
            if(dk){
                check(cudaMemcpyAsync(host.ptr+j*8,&v.winner,4,cudaMemcpyDeviceToHost,s));
                check(cudaMemcpyAsync(host.ptr+j*8+4,v.tmp,4,cudaMemcpyDeviceToHost,s));
            }
        }
        if(!dk){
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
