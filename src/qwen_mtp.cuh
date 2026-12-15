#pragma once
#include "qwen_batch.cuh"
namespace qw {
constexpr int draftSize=106299, recordBytes=1382400;
__global__ void draftCursor(Work* b,int token,int pos){
    b->ids[0]=token;b->position=pos;
}
__global__ void draftEmbedding(const Byte* p,int stride,Work* b){
    int i=blockIdx.x*256+threadIdx.x;
    b->x[i]=scalar(p+size_t(b->ids[0])*stride,21,i);
}
struct Winner {float peak,sum;int id;};
__global__ void pickWinner(const float* logits,int n,Winner* temp){
    int j=threadIdx.x,r=blockIdx.y,k=blockIdx.x*256+j;
    temp+=r*1024;
    Winner item={-CUDART_INF_F,0,-1};
    if(k<n){
        item={logits[r*n+k],1,k};
    }
    __shared__ Winner buf[256];
    buf[j]=item;
    __syncthreads();
    for(int d=128;d;d/=2){
        if(j<d){
            Winner a=buf[j],b=buf[j+d];
            if(b.peak>a.peak||(b.peak==a.peak&&b.id<a.id)){auto t=a;a=b;b=t;}
            if(b.id>=0)a.sum+=b.sum*__expf(b.peak-a.peak);
            buf[j]=a;
        }
        __syncthreads();
    }
    if(!j){
        temp[blockIdx.x]=buf[0];
    }
}
__global__ void mergeWinners(const Winner* temp,int n,Winner* out){
    int j=threadIdx.x;
    temp+=1024*blockIdx.y;
    Winner a={-CUDART_INF_F,0,-1};
    for(int k=j;k<n;k+=256){
        Winner b=temp[k];
        if(b.peak>a.peak||(b.peak==a.peak&&b.id<a.id)){auto t=a;a=b;b=t;}
        if(b.id>=0)a.sum+=b.sum*__expf(b.peak-a.peak);
    }
    __shared__ Winner buf[256];
    buf[j]=a;
    __syncthreads();
    for(int d=128;d;d/=2){
        if(j<d){
            a=buf[j];auto b=buf[j+d];
            if(b.peak>a.peak||(b.peak==a.peak&&b.id<a.id)){auto t=a;a=b;b=t;}
            if(b.id>=0)a.sum+=b.sum*__expf(b.peak-a.peak);
            buf[j]=a;
        }
        __syncthreads();
    }
    if(!j)out[blockIdx.y]=buf[0];
}
inline void winners(const float* logits,int n,int count,Winner* temp,Winner* out,cudaStream_t s){
    int groups=(n+255)/256;
    pickWinner<<<dim3(groups,count),256,0,s>>>(logits,n,temp);
    mergeWinners<<<dim3(1,count),256,0,s>>>(temp,groups,out);
}
__global__ void draftInputs(Work* target,const Byte* table,int stride,const int* tokens){
    int i=blockIdx.x*256+threadIdx.x;
    target[blockIdx.y].x[i]=scalar(table+size_t(tokens[blockIdx.y])*stride,21,i);
}
__global__ void fuseDraft(Work* b,const float* embedding){
    int i=blockIdx.x*256+threadIdx.x;
    b[blockIdx.y].residual[i]+=embedding[blockIdx.y*pitch+i%width];
}
__global__ void draftHead(const int* ids,const Byte* w,int stride,const float* x,float* scores){
    int i=blockIdx.x*4+threadIdx.x/32;
    if(i>=draftSize)return;
    float z=fixedDot<13>(w+ids[i]*stride,width,x);
    if(!(threadIdx.x%32))scores[i]=z;
}
// Each record contains alternating gate/up rows then down rows, followed by
// half scales in that same order. Low two bits are the first channel.
__device__ inline float draftDot(const Byte* record,int plane,int row,int cols,const float* input){
    int base=plane*width*ffn+row*cols;
    float sum=0;
    for(int i=8*(threadIdx.x%32);i<cols;i+=256){
        unsigned q=u16(record+(base+i)/4);
        float scale=f16(u16(record+3*width*ffn/4+(base+i)/64*2));
        float a[8];
        #pragma unroll
        for(int j=0;j<8;j++)a[j]=scale*(int((q>>(2*j))&3)-1);
        sum+=consume8(a,input+i);
    }
    return sum32(sum);
}
__global__ void draftRoute(Work* b,Routing* route){
    int ids[10];float values[10];
    bool ok=topTen(b,ids,values,nullptr);
    if(threadIdx.x)return;
    route->count=ok?10:-1;
    if(!ok)return;
    float sum=0;
    for(int i=0;i<10;i++){
        b->ids[i]=ids[i];
        sum+=(route->weights[i]=expf(values[i]-values[0]));
    }
    for(int i=0;i<10;i++)route->weights[i]/=sum;
}
// A lookup miss replaces a non-selected slot. Populate from mapped host
// memory before either projection begins. Slots stay valid across requests.
// The compact ring and the legacy 128-record ring use identical
// admission semantics. Full residency bypasses the map completely.
inline int draftCapacity(){
    wchar_t value[16];
    DWORD n=GetEnvironmentVariableW(L"TC_QWEN_MTP_CACHE",value,16);
    if(!n)return 96;
    require(n<16,"invalid draft cache size");
    if(!std::wcscmp(value,L"512"))return 512;
    if(!std::wcscmp(value,L"96"))return 96;
    if(!std::wcscmp(value,L"128")||!std::wcscmp(value,L"1"))return 128;
    throw std::runtime_error("invalid draft cache size");
}
struct DraftCache {
    int loc[512],tag[128],cursor;
    int slot[10],source[10];
};
template<int Slots> __global__ void planDraftCache(Work* b,const Routing* route,DraftCache* map){
    if(route->count<0)return;
    for(int j=0;j<10;j++){
        int id=b->ids[j],slot=map->loc[id];
        map->source[j]=-1;
        if(slot<0){
            for(;;){
                slot=map->cursor=(map->cursor+1)%Slots;
                int old=map->tag[slot];
                bool keep=false;
                for(int i=0;i<10;i++)keep|=old==b->ids[i];
                if(keep)continue;
                if(old>=0)map->loc[old]=-1;
                break;
            }
            map->tag[slot]=id;map->loc[id]=slot;
            map->source[j]=id;
        }
        map->slot[j]=slot;
    }
}
__global__ void fillDraftCache(Byte* dst,const Byte* src,const DraftCache* map,const Routing* route){
    int j=blockIdx.y;
    if(route->count<0||map->source[j]<0)return;
    auto a=(const int4*)(src+map->source[j]*recordBytes);
    auto b=(int4*)(dst+map->slot[j]*recordBytes);
    for(int i=blockIdx.x*256+threadIdx.x;i<recordBytes/16;i+=gridDim.x*256)b[i]=a[i];
}
template<bool down> __global__ void draftExperts(Work* b,const Byte* records,const Routing* route,const DraftCache* map){
    if(route->count<0)return;
    int slot=blockIdx.y,row=blockIdx.x*4+threadIdx.x/32;
    auto record=records+size_t(map?map->slot[slot]:b->ids[slot])*recordBytes;
    if constexpr(down){
        float z=draftDot(record,2,row,ffn,b->gate+slot*ffn);
        if(!(threadIdx.x%32))b->parts[slot*width+row]=z;
    }else{
        float g=draftDot(record,0,2*row,width,b->x),u=draftDot(record,0,2*row+1,width,b->x);
        if(!(threadIdx.x%32))b->gate[slot*ffn+row]=silu(g)*u;
    }
}
struct Mtp {
    int capacity=draftCapacity();
    std::unique_ptr<Arena> backing;
    Byte* mapped=nullptr;
    Arena cache{sizeof(DraftCache)};
    Arena dense{116099072},experts{size_t(capacity)*recordBytes},vocab{draftSize*4},work{sizeof(Work)},
          cur{sizeof(KV)},timeline,parts{24*maxSplits*sizeof(AttnPart)},routing{sizeof(Routing)},
          scores{draftSize*4};
    Work* b=(Work*)work.ptr;
    Weight embed,head;
    std::vector<int> ids;
    std::unordered_map<std::string,Weight> weights;
    explicit Mtp(const std::filesystem::path& dir,GGUF& gg,int ctx):timeline(ctx*sizeof(PackedKV)),
        embed(gg.get("token_embd.weight",width,248320,1,21)),head(gg.get("output.weight",width,248320,1,13)){
        auto read=[&](const char* name,Arena& dst,size_t size){
            std::ifstream file(dir/name,std::ios::binary|std::ios::ate);
            require(file&&file.tellg()==std::streamoff(size),"bad draft file size");
            file.seekg(0);
            std::vector<Byte> buf(4*MiB);
            for(size_t off=0;off<size;off+=buf.size()){
                size_t n=std::min(buf.size(),size-off);
                require(bool(file.read((char*)buf.data(),n)),"short draft read");
                check(cudaMemcpy(dst.ptr+off,buf.data(),n,cudaMemcpyHostToDevice));
            }
        };
        std::ifstream index(dir/"dense.txt");
        std::string name,kind;
        size_t offset,len,next=0;
        int rows,cols;
        while(index>>name>>kind>>rows>>cols>>offset>>len){
            int type=kind=="q8_0"?8:kind=="bf16"?30:kind=="f32"?0:-1;
            require(type>=0&&cols>0&&cols<=streams&&rows>0&&rows<=12288&&offset==next&&
                    len==size_t(rowBytes(type,cols))*rows&&len<=116099072-next,"bad draft tensor");
            weights[name]={offset,len,0,type,cols,rows,1,dense.ptr+offset};
            next+=len;
        }
        require(next==116099072&&weights.size()==29,"bad draft directory");
        read("draft_vocab.bin",vocab,4*draftSize);
        ids.resize(draftSize);
        check(cudaMemcpy(ids.data(),vocab.ptr,4*draftSize,cudaMemcpyDeviceToHost));
        std::vector<bool> seen(head.out);
        for(int id:ids){
            require(id>=0&&id<head.out&&!seen[id],"invalid draft vocabulary");
            seen[id]=true;
        }
        read("dense.bin",dense,116099072);
        if(capacity<512){
            backing.reset(new Arena(512ull*recordBytes,true));
            std::ifstream f(dir/"experts.bin",std::ios::binary|std::ios::ate);
            require(f&&f.tellg()==512ll*recordBytes,"bad draft experts size");
            f.seekg(0);
            require(bool(f.read((char*)backing->ptr,512ll*recordBytes)),"short draft experts read");
            check(cudaHostGetDevicePointer(&mapped,backing->ptr,0));
            check(cudaMemset(cache.ptr,255,sizeof(DraftCache)));
            check(cudaStreamSynchronize(nullptr));
        }else read("experts.bin",experts,512ull*recordBytes);
    }
    Weight w(const std::string& name,int n,int m=1,int t=0){
        auto v=weights.at(name+".weight");
        require(v.in==n&&v.out==m&&v.type==t,"wrong draft tensor shape");
        return v;
    }
    // KV for a verified pair depends only on its previous target residual
    // and its token. Rebuild just these projections after a rejected branch.
    Arena last{streams*4},reduce{1025*sizeof(Winner)};
    int length=0,depth=0;
    bool valid=false;
    void reset(){valid=false;length=depth=0;}
    void remember(Work* target,const int* input,int n,KV* scratch,Tensor* tc,cudaStream_t s){
        int skip=valid?0:1;
        int m=n-skip;
        if(m>0&&!(m==1&&depth>0)){
            auto project=[&](std::string name,const float* x,float* y,int k,int out,int stride=pitch,int type=8,bool reuse=false){
                auto weight=w(name,k,out,type);
                if(tc&&m>8)tc->dense(weight,x,y,m,stride,reuse);
                else if(m<=8&&weight.type==8&&k==width&&out%8==0)
                    projectQ8<width>(weight,x,y,m,pitch,stride,scores.ptr,s,reuse);
                else projectRows(weight,x,y,m,pitch,stride,s);
            };
            // Shift the inputs before overwriting any residuals.
            if(valid)norm<<<4,256,0,s>>>((float*)last.ptr,w("pre_fc_norm_hidden",streams).fp(),target->normed,width,width,width);
            if(n>1)norm<<<dim3(4,n-1),256,0,s>>>(target->residual,w("pre_fc_norm_hidden",streams).fp(),
                target[1-skip].normed,width,width,width,false,pitch);
            check(cudaMemcpyAsync(last.ptr,target[n-1].residual,streams*4,cudaMemcpyDeviceToDevice,s));
            draftInputs<<<dim3(10,m),256,0,s>>>(target,embed.ptr,int(embed.bytes/embed.out),input+skip);
            norm<<<dim3(1,m),256,0,s>>>(target->x,w("pre_fc_norm_embedding",width).fp(),target->x,width,width,0,false,pitch);
            project("fc_embedding",target->x,target->y,width,width);
            for(int h=0;h<4;h++)project("fc_hidden",target->normed+h*width,target->residual+h*width,width,width);
            fuseDraft<<<dim3(40,m),256,0,s>>>(target,target->y);
            std::string p="attn_hyper_connection.";
            norm<<<dim3(4,m),256,0,s>>>(target->residual,w(p+"hc_norm",streams).fp(),target->normed,width,width,width,false,pitch);
            project(p+"input_mix_weight_down",target->normed,target->hidden,streams,320,pitch,30);
            bottleneck<<<dim3(1,m),320,0,s>>>(target);
            project(p+"input_mix_weight_up",target->hidden,target->mix,320,streams,pitch,30);
            mix<<<dim3(10,m),256,0,s>>>(target);
            project("self_attn.k_proj",target->x,scratch->k,width,512,kvPitch);
            project("self_attn.v_proj",target->x,scratch->v,width,512,kvPitch,8,true);
            norm<<<dim3(2,m),256,0,s>>>(scratch->k,w("self_attn.k_norm",256).fp(),scratch->k,256,256,0,false,kvPitch);
            rotate<<<dim3(2,m),32,0,s>>>(scratch->k,256,length,kvPitch);
            project("self_attn.indexer.index_qk_proj",target->x,target->normed,width,640,pitch,8,true);
            check(cudaMemcpy2DAsync(scratch->idx,sizeof(KV),target->normed+512,sizeof(Work),512,m,cudaMemcpyDeviceToDevice,s));
            auto rows=(PackedKV*)timeline.ptr;
            packKV<<<dim3(32,m),32,0,s>>>(scratch,rows+length);
            int first=length/4,added=(length+m)/4-first;
            if(added){
                pooledIndex<<<added,128,0,s>>>(rows,scratch,first);
                norm<<<dim3(1,added),128,0,s>>>(scratch->idx,w("self_attn.indexer.k_layernorm",128).fp(),scratch->idx,128,128,0,false,kvPitch);
                rotate<<<dim3(1,added),32,0,s>>>(scratch->idx,128,first*4,kvPitch,4);
                commitIndex<<<added,128,0,s>>>(rows,scratch,first);
            }
        }else check(cudaMemcpyAsync(last.ptr,target[n-1].residual,streams*4,cudaMemcpyDeviceToDevice,s));
        length+=m;valid=true;depth=0;
    }
    GraphSegment draftGraph[2][2];
    int propose(int token,int offset,float* logits,float* confidence,cudaStream_t s){
        require(valid&&offset==depth&&offset<5&&token>=0&&token<head.out&&confidence,"invalid MTP cursor");
        auto tmp=(Winner*)reduce.ptr;
        int pos=length+offset;
        draftCursor<<<1,1,0,s>>>(b,token,pos);
        draftGraph[offset!=0][(pos+1)/4>512].run(s,true,[&]{
            forward(offset?b->residual:(float*)last.ptr,pos,s);
            winners((float*)scores.ptr,draftSize,1,tmp,tmp+1024,s);
        });
        Winner pick;
        check(cudaMemcpyAsync(&pick,tmp+1024,sizeof(pick),cudaMemcpyDeviceToHost,s));
        if(logits)check(cudaMemcpyAsync(logits,scores.ptr,draftSize*4,cudaMemcpyDeviceToHost,s));
        check(cudaStreamSynchronize(s));
        require(pick.id>=0&&pick.id<draftSize&&std::isfinite(pick.sum)&&pick.sum>=1,"invalid MTP scores");
        *confidence=1/pick.sum;
        ++depth;
        return ids[pick.id];
    }
    void forward(const float* hidden,int pos,cudaStream_t s){
        auto proj=[&](std::string name,const float* x,float* y,int n,int m,int t=8,bool reuse=false){
            auto weight=w(name,n,m,t);
            if(t==8&&n==width&&m%8==0)projectQ8<width>(weight,x,y,1,pitch,pitch,scores.ptr,s,reuse);
            else projectRows(weight,x,y,1,pitch,pitch,s);
        };
        auto mixer=[&](std::string prefix,bool last){
            norm<<<4,256,0,s>>>(b->residual,w(prefix+"hc_norm",streams).fp(),b->normed,width,width,width);
            auto d=w(prefix+"input_mix_weight_down",streams,320,30);
            auto u=w(prefix+"input_mix_weight_up",320,streams,30);
            auto i=last?Weight{}:w(prefix+"block_inject_weight",streams,4,30);
            longRows<<<last?320:324,256,0,s>>>(d.ptr,b->normed,b->hidden,streams,pitch,pitch,i.ptr,b->inject,true);
            mixUp<<<width/4,128,0,s>>>(b,u.ptr);
        };
        const int* at=&b->position;
        draftEmbedding<<<10,256,0,s>>>(embed.ptr,int(embed.bytes/embed.out),b);
        norm<<<1,256,0,s>>>(b->x,w("pre_fc_norm_embedding",width).fp(),b->x,width,width,0);
        proj("fc_embedding",b->x,b->y,width,width);
        norm<<<4,256,0,s>>>(hidden,w("pre_fc_norm_hidden",streams).fp(),b->normed,width,width,width);
        projectQ8<width>(w("fc_hidden",width,width,8),b->normed,b->residual,4,width,width,scores.ptr,s);
        fuseDraft<<<40,256,0,s>>>(b,b->y);
        mixer("attn_hyper_connection.",false);
        auto kv=(KV*)cur.ptr;
        auto rows=(PackedKV*)timeline.ptr;
        proj("self_attn.q_proj",b->x,b->q,width,12288);
        proj("self_attn.k_proj",b->x,kv->k,width,512,8,true);
        proj("self_attn.v_proj",b->x,kv->v,width,512,8,true);
        norm<<<24,256,0,s>>>(b->q,w("self_attn.q_norm",256).fp(),b->q,256,512,0);
        norm<<<2,256,0,s>>>(kv->k,w("self_attn.k_norm",256).fp(),kv->k,256,256,0);
        rotate<<<24,32,0,s>>>(b->q,512,0,0,1,at);
        rotate<<<2,32,0,s>>>(kv->k,256,0,0,1,at);
        proj("self_attn.indexer.index_qk_proj",b->x,b->normed,width,640,8,true);
        check(cudaMemcpyAsync(kv->idx,b->normed+512,512,cudaMemcpyDeviceToDevice,s));
        packKV<<<32,32,0,s>>>(kv,rows,at);
        {
            pooledIndex<<<1,128,0,s>>>(rows,kv,0,at);
            norm<<<1,128,0,s>>>(kv->idx,w("self_attn.indexer.k_layernorm",128).fp(),kv->idx,128,128,0);
            rotate<<<1,32,0,s>>>(kv->idx,128,0,0,4,at);
            commitIndex<<<1,128,0,s>>>(rows,kv,0,at);
        }
        if((pos+1)/4>512){
            norm<<<4,128,0,s>>>(b->ik,w("self_attn.indexer.q_layernorm",128).fp(),b->ik,128,128,0);
            rotate<<<4,32,0,s>>>(b->ik,128,0,0,1,at);
            scoreIndex<<<4096,128,0,s>>>(b,rows,0,at);
            chooseBlocks<<<1,256,0,s>>>(b,0,at);
        }
        decodeKV(b,rows,0,1,(AttnPart*)parts.ptr,s,at);
        proj("self_attn.o_proj",b->context,b->y,inner,width);
        inject<<<40,256,0,s>>>(b);
        mixer("mlp_hyper_connection.",false);
        proj("mlp.gate",b->x,b->router,width,512,30);
        auto route=(Routing*)routing.ptr;
        draftRoute<<<1,32,0,s>>>(b,route);
        proj("mlp.shared_expert_gate",b->x,&b->shared,width,1,30);
        proj("mlp.shared_expert.gate_proj",b->x,b->gate,width,ffn);
        proj("mlp.shared_expert.up_proj",b->x,b->up,width,ffn,8,true);
        sharedAct<<<5,128,0,s>>>(b);
        proj("mlp.shared_expert.down_proj",b->gate,b->y,ffn,width);
        auto slots=capacity<512?(DraftCache*)cache.ptr:nullptr;
        if(slots){
            if(capacity==96)planDraftCache<96><<<1,1,0,s>>>(b,route,slots);
            else planDraftCache<128><<<1,1,0,s>>>(b,route,slots);
            fillDraftCache<<<dim3(32,10),256,0,s>>>(experts.ptr,mapped,slots,route);
        }
        draftExperts<false><<<dim3(ffn/4,10),128,0,s>>>(b,experts.ptr,route,slots);
        draftExperts<true><<<dim3(width/4,10),128,0,s>>>(b,experts.ptr,route,slots);
        finishRows<<<10,256,0,s>>>(b,route);
        mixer("hyper_connection_mixer.",true);
        draftHead<<<(draftSize+3)/4,128,0,s>>>((int*)vocab.ptr,head.ptr,int(head.bytes/head.out),b->x,(float*)scores.ptr);
    }
};
}
