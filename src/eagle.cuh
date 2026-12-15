#pragma once
// One causal draft block. The verifier owns the position. Its last committed
// state plus the current input token generate the *next* input candidate.
namespace tc::eagle {
using BF=__nv_bfloat16;
constexpr int DraftLimit=1024;
constexpr int Width=2048, Ffn=5504, Heads=16, Dim=128, Short=32768;
constexpr size_t WeightBytes=176693248;
struct Choice { int id; float prob; };
struct alignas(16) Scratch {
    float verified[D],early[D*2],hidden[D],logits[Short];
    BF input[2*D],taps[2*D],low[512],extra[Width],x[Width],z[Width];
    BF qkv[3*Width],att[Width],gate[2*Ffn],out[D];
    BF cache[2][DraftLimit][Width];
    int ids[Short],pos,token;
    Choice choice;
};
__global__ void setup(Scratch* a,int pos,int token){
    a->pos=pos;a->token=token;
}
__global__ void remember(Scratch* a,const State* state){
    int i=blockIdx.x*256+threadIdx.x;
    a->verified[i]=state->x[i];
    a->early[i]=state->taps[i];
    a->early[D+i]=state->taps[D+i];
}
// All weight rows are aligned and have a multiple of 256 inputs. The
// checkpoint is row-major. Each warp owns one output, with FP32 accumulation.
template<int NIn>
__global__ void linear(const BF* weights,const BF* input,BF* output){
    int row=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;
    float dot=0;
    #pragma unroll 2
    for(int j=8*lane;j<NIn;j+=256){
        uint4 m=__ldg(reinterpret_cast<const uint4*>(weights+row*NIn+j));
        uint4 v=__ldg(reinterpret_cast<const uint4*>(input+j));
        auto p=reinterpret_cast<const BF*>(&m);
        auto q=reinterpret_cast<const BF*>(&v);
        #pragma unroll
        for(int k=0;k<8;k++)dot=fmaf(float(p[k]),float(q[k]),dot);
    }
    dot=sum32(dot);
    if(!lane)output[row]=BF(dot);
}
__global__ void gather(Scratch* a,const Byte* embedding){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    float v[8];
    unpack8<13>(embedding+size_t(a->token)*3520+176*(j/32),j%32,v);
    #pragma unroll
    for(int k=0;k<8;k++)a->input[D+j*8+k]=BF(v[k]);
}
template<bool first>
__global__ void normalizeInput(Scratch* a){
    int b=blockIdx.x;
    const float* h=b<2?(first?a->verified:a->hidden):a->early+(b-2)*D;
    BF* dst=b<2?a->input+b*D:a->taps+(b-2)*D;
    float sum=0;
    for(int i=threadIdx.x;i<D;i+=256){
        float f=b==1?float(dst[i]):h[i];
        sum=fmaf(f,f,sum);
    }
    float scale=rsqrtf(reduce(sum)/D+1.e-6f);
    for(int i=threadIdx.x;i<D;i+=256)dst[i]=BF((b==1?float(dst[i]):h[i])*scale);
}
__global__ void silu(BF* x,int count,bool multiply){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    float y=x[i];
    BF f=BF(y/(1.f+expf(-y)));
    x[i]=multiply?BF(float(f)*float(x[i+count])):f;
}
__global__ void residualNorm(Scratch* a,const BF* add,const BF* weight){
    float sum=0;
    for(int i=threadIdx.x;i<Width;i+=256){
        if(add)a->x[i]=BF(float(a->x[i])+float(add[i]));
        float f=a->x[i];sum=fmaf(f,f,sum);
    }
    float scale=rsqrtf(reduce(sum)/Width+1.e-6f);
    for(int i=threadIdx.x;i<Width;i+=256)a->z[i]=BF(float(a->x[i])*scale*float(weight[i]));
}
__global__ void rotateKV(Scratch* a){
    int j=blockIdx.x*64+threadIdx.x;
    int u=blockIdx.x*Dim+threadIdx.x;
    int pos=a->pos;
    float sn,cs;
    sincosf(pos*powf(10000.f,-float(j%64)/64.f),&sn,&cs);
    cs=float(BF(cs));sn=float(BF(sn));
    for(int i=0;i<2;i++){
        auto p=a->qkv+i*Width;
        auto dst=i?a->cache[0][pos]:a->qkv;
        float x=p[u],y=p[u+64];
        dst[u]=BF(float(BF(x*cs))-float(BF(y*sn)));
        dst[u+64]=BF(float(BF(y*cs))+float(BF(x*sn)));
    }
    for(int k=u;k<=u+64;k+=64)a->cache[1][pos][k]=a->qkv[2*Width+k];
}
// A CTA covers a whole head. The suffix beyond pos is never observed.
__global__ void attend(Scratch* a){
    __shared__ float score[DraftLimit],peak[256];
    int lane=threadIdx.x%32,t=threadIdx.x,off=blockIdx.x*Dim;
    int last=a->pos;
    float mx=-CUDART_INF_F;
    for(int j=t/32;j<=last;j+=8){
        float f=0;
        for(int i=lane;i<Dim;i+=32)f=fmaf(float(a->qkv[off+i]),float(a->cache[0][j][off+i]),f);
        f=sum32(f)*.08838834764831845f;
        if(!lane){score[j]=f;mx=fmaxf(mx,f);}
    }
    if(!lane)peak[t/32]=mx;
    __syncthreads();
    mx=peak[0];
    for(int i=1;i<8;i++)mx=fmaxf(mx,peak[i]);
    float sum=0;
    for(int i=t;i<=last;i+=256){float v=expf(score[i]-mx);score[i]=v;sum+=v;}
    float inv=1.f/reduce(sum);
    if(t<Dim){
        float v=0;
        for(int i=0;i<=last;i++)v=fmaf(score[i],float(a->cache[1][i][off+t]),v);
        a->att[off+t]=BF(v*inv);
    }
}
__global__ void addResidual(Scratch* a){
    int i=blockIdx.x*256+threadIdx.x;
    a->x[i]=BF(float(a->x[i])+float(a->z[i]));
}
template<bool first>
__global__ void finish(Scratch* a,const float* final){
    float sum=0;
    for(int i=threadIdx.x;i<D;i+=256){
        float f=(first?a->verified[i]:a->hidden[i])/final[i]+float(a->out[i]);
        a->hidden[i]=f;sum=fmaf(f,f,sum);
    }
    float scale=rsqrtf(reduce(sum)/D+1.e-20f);
    for(int i=threadIdx.x;i<D;i+=256)a->hidden[i]*=scale*final[i];
}
__global__ void headLogits(Scratch* a,const Byte* head){
    int i=blockIdx.x*4+threadIdx.x/32;
    float f=rowdot<13>(head,a->hidden,D,a->ids[i]);
    if(!(threadIdx.x%32))a->logits[i]=f;
}
__global__ void choose(Scratch* a){
    __shared__ float vals[256];
    __shared__ int ids[256];
    int t=threadIdx.x,best=t;
    float mx=-CUDART_INF_F;
    for(int i=t;i<Short;i+=256){
        float x=a->logits[i];
        if(x>mx){mx=x;best=i;}
    }
    vals[t]=mx;ids[t]=best;
    for(int k=128;k;k>>=1){
        __syncthreads();
        if(t<k&&(vals[t+k]>vals[t]||(vals[t+k]==vals[t]&&ids[t+k]<ids[t]))){
            vals[t]=vals[t+k];ids[t]=ids[t+k];
        }
    }
    __syncthreads();
    float den=0;
    for(int i=t;i<Short;i+=256)den+=expf(a->logits[i]-vals[0]);
    den=reduce(den);
    if(!t){
        a->token=a->ids[ids[0]];
        a->choice={a->token,1.f/den};
        ++a->pos;
    }
}
struct Draft {
    Arena weights,buffer{sizeof(Scratch)},host{sizeof(Choice),true};
    Byte* deviceWeights;
    // Tensor prefill and drafting are mutually exclusive on the same stream.
    // Keep an immutable pinned copy and reuse the GEMM workspace for decode.
    void stageWeights(Byte* workspace){
        if(!weights.host)return;
        require(workspace&&(!deviceWeights||deviceWeights==workspace),"draft workspace changed");
        deviceWeights=workspace;
        check(cudaMemcpyAsync(workspace,weights.ptr,WeightBytes,cudaMemcpyHostToDevice,stream));
    }
    Scratch* a=reinterpret_cast<Scratch*>(buffer.ptr);
    const Byte *embedding,*head;
    const float* final;
    cudaStream_t stream;
    GraphSegment anchor,recurrent,seedGraph;
    int primed=-1,known=-1;
    const BF* w(size_t offset)const{return reinterpret_cast<const BF*>(deviceWeights+offset-4096);}
    static std::filesystem::path path(const wchar_t* key){
        wchar_t file[4096]{};
        auto n=GetEnvironmentVariableW(key,file,4096);
        require(n&&n<4096,"invalid EAGLE path");return file;
    }
    Draft(const Byte* embedding,const Byte* head,const float* final,cudaStream_t s,bool shared=false):
        weights(WeightBytes,shared),deviceWeights(shared?nullptr:weights.ptr),
        embedding(embedding),head(head),final(final),stream(s){
        auto file=path(L"TC_EAGLE");
        require(std::filesystem::file_size(file)==4096+WeightBytes,"wrong EAGLE checkpoint length");
        std::ifstream f(file,std::ios::binary);
        f.exceptions(std::ios::badbit|std::ios::failbit);
        unsigned char header[4096];f.read((char*)header,4096);
        // Pin the exact EAGLE10 tensor names, offsets, shapes and BF16 layout.
        uint64_t fingerprint=14695981039346656037ull;
        for(auto c:header)fingerprint=(fingerprint^c)*1099511628211ull;
        require(fingerprint==0x23d2fe0812e61c3ull,"unsupported EAGLE10 header");
        std::vector<char> buf(4*MiB);
        for(size_t at=0;at<WeightBytes;at+=buf.size()){
            auto n=std::min(buf.size(),WeightBytes-at);
            f.read(buf.data(),n);
            if(shared)std::memcpy(weights.ptr+at,buf.data(),n);
            else check(cudaMemcpy(weights.ptr+at,buf.data(),n,cudaMemcpyHostToDevice));
        }
        auto list=path(L"TC_EAGLE_LIST");
        require(std::filesystem::file_size(list)==Short*4,"bad shortlist size");
        std::ifstream lf(list,std::ios::binary);
        std::vector<int> ids(Short);
        require(bool(lf.read((char*)ids.data(),Short*4)),"shortlist read failure");
        std::vector<bool> seen(V);
        for(int i:ids){require(i>=0&&i<V&&!seen[i],"invalid draft ID");seen[i]=true;}
        check(cudaMemcpy(a->ids,ids.data(),Short*4,cudaMemcpyHostToDevice));
        std::fprintf(stderr,"eagle_bytes=%zu eagle_vocab=%d\n",WeightBytes+sizeof(Scratch),Short);
    }
    template<bool first> void prepare(){
        gather<<<5,128,0,stream>>>(a,embedding);
        normalizeInput<first><<<first?4:2,256,0,stream>>>(a);
        linear<2*D><<<Width/4,128,0,stream>>>(w(4096),a->input,a->x);
        if constexpr(first){
            linear<2*D><<<128,128,0,stream>>>(w(41947136),a->taps,a->low);
            silu<<<2,256,0,stream>>>(a->low,512,false);
            linear<512><<<Width/4,128,0,stream>>>(w(52432896),a->low,a->extra);
        }
        residualNorm<<<1,256,0,stream>>>(a,first?a->extra:nullptr,w(54530048));
        linear<Width><<<3*Width/4,128,0,stream>>>(w(54534144),a->z,a->qkv);
        rotateKV<<<Heads,64,0,stream>>>(a);
    }
    template<bool first> void run(){
        prepare<first>();
        attend<<<Heads,256,0,stream>>>(a);
        linear<Width><<<Width/4,128,0,stream>>>(w(79699968),a->att,a->z);
        residualNorm<<<1,256,0,stream>>>(a,a->z,w(88088576));
        linear<Width><<<2*Ffn/4,128,0,stream>>>(w(88092672),a->z,a->gate);
        silu<<<(Ffn+255)/256,256,0,stream>>>(a->gate,Ffn,true);
        linear<Ffn><<<Width/4,128,0,stream>>>(w(133181440),a->gate,a->z);
        addResidual<<<Width/256,256,0,stream>>>(a);
        linear<Width><<<D/4,128,0,stream>>>(w(155725824),a->x,a->out);
        finish<first><<<1,256,0,stream>>>(a,final);
        headLogits<<<Short/4,128,0,stream>>>(a,head);
        choose<<<1,256,0,stream>>>(a);
    }
    // Target snapshots never contain draft KV. A discontinuity starts a
    // new local draft context at the next verified hidden state.
    int start=0,end=0,depth=0;
    void reset(){primed=known=-1;start=end=depth=0;}
    void publish(State* row,int at,int token){
        if(at!=end||at-start>=DraftLimit){reset();start=at;}
        commit(row,at-start,token);
        end=at+1;depth=0;
    }
    int next(int pos,int token,int step,float* logits,float* confidence){
        require(pos==end&&end>start&&token>=0&&token<V&&step>=0&&step<3&&
                (!step||step==depth)&&confidence,"invalid EAGLE step");
        if(!step&&end-start+2>DraftLimit)start=end-1;
        setup<<<1,1,0,stream>>>(a,end-start-1+step,token);
        if(step)recurrent.run(stream,true,[&]{run<false>();});
        else{
            anchor.run(stream,true,[&]{run<true>();});
            primed=end-start;known=token;
        }
        auto reply=(Choice*)host.ptr;
        check(cudaMemcpyAsync(reply,&a->choice,sizeof(Choice),cudaMemcpyDeviceToHost,stream));
        if(logits)check(cudaMemcpyAsync(logits,a->logits,sizeof(a->logits),cudaMemcpyDeviceToHost,stream));
        check(cudaStreamSynchronize(stream));
        require(reply->id>=0&&reply->id<V&&reply->prob>=0&&reply->prob<=1,"invalid EAGLE prediction");
        depth=step+1;
        *confidence=reply->prob;
        return reply->id;
    }
    void commit(State* row,int pos,int token){
        if(pos>=DraftLimit)return;
        // The initial draft KV used a verified state and a known token.
        // Rebuild every later accepted position from its actual target taps.
        if(pos&&(primed!=pos||known!=token)){
            setup<<<1,1,0,stream>>>(a,pos-1,token);
            seedGraph.run(stream,true,[&]{prepare<true>();});
        }
        remember<<<D/256,256,0,stream>>>(a,row);
        primed=-1;
    }
    int propose(int pos,int last,int count,float cutoff,int* ids,float* probs){
        require(pos>0&&pos+count<=DraftLimit&&count>=1&&count<=4&&last>=0&&last<V,"invalid EAGLE request");
        setup<<<1,1,0,stream>>>(a,pos-1,last);
        auto reply=(Choice*)host.ptr;
        for(int j=0;j<count;++j){
            if(j)recurrent.run(stream,true,[&]{run<false>();});
            else anchor.run(stream,true,[&]{run<true>();});
            check(cudaMemcpyAsync(reply,&a->choice,sizeof(Choice),cudaMemcpyDeviceToHost,stream));
            check(cudaStreamSynchronize(stream));
            require(reply->id>=0&&reply->id<V&&reply->prob>=0&&reply->prob<=1,"invalid EAGLE prediction");
            ids[j]=reply->id;probs[j]=reply->prob;
            primed=pos;known=last;
            if(reply->prob<cutoff||reply->id==1)return j+1;
        }
        return count;
    }
};
}
