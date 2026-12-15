// Use the same device functions as the production binary.
#include "../src/core.cu"
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <iostream>
#include <random>
#include <limits>
#include "attention_reference.cuh"
namespace oracle {
#pragma push_macro("__device__")
#undef __device__
#define __device__
#include "../src/iq_tables.cuh"
#pragma pop_macro("__device__")
// Scalar GGML block layout, independent of the CUDA lane implementation.
float value(int type,const Byte* p,int j){
    auto word=[&](int i){return p[i]+256u*p[i+1];};
    int g=j/32,l=j/8,s=l%4,k=j%8;
    auto half=[](unsigned h){__half_raw r;r.x=(unsigned short)h;return float(__half(r));};
    float d=half(word(0));
    if(type==19||type==29){
        int code,m;bool neg;
        if(type==19){
            unsigned meta=word(34+2*g);
            code=p[2+l]+256*((meta>>(3*s))&7);m=(meta>>12)&7;neg=meta>=32768;
        }else{
            d=half((word(48)>>12)|((word(50)>>8)&240)|((word(52)>>4)&3840)|(word(54)&61440));
            int hi=p[32+j/16]>>(4*(l%2));
            code=p[l]+256*(hi&7);neg=hi&8;m=(word(48+2*(g/2))>>(3*(j/16%4)))&7;
        }
        return d*(2*m+1)*(int((signed char)(iq1s_grid[code]>>(8*k)))+(neg?-.125f:.125f));
    }
    int mask,m,q;
    if(type==17||type==22){
        int a=type==17?66:74;
        m=(p[a+g]>>(4*(s/2)))&15;
        if(type==17){
            unsigned packed=word(2+2*l);
            q=(iq2xs_grid[packed%512]>>(8*k))&255;mask=packed/512;
        }else{
            int idx=p[2+l]+256*((p[66+g]>>(2*s))&3);
            q=(iq2s_grid[idx]>>(8*k))&255;mask=p[34+l];
        }
    }else{
        unsigned meta;std::memcpy(&meta,p+(type==16?6+8*g:66+4*g),4);
        mask=(meta>>(7*s))&127;m=meta>>28;
        if(type==16)q=(iq2xxs_grid[p[2+8*g+s]]>>(8*k))&255;
        else q=(iq3xxs_grid[p[2+j/4]]>>(8*(j%4)))&255;
    }
    if(type!=22)for(int bit=0;bit<7;bit++)if(mask&(1<<bit))mask^=128;
    return d*(m+.5f)*(type==18?.5f:.25f)*q*((mask>>k)&1?-1:1);
}
}
template<int Q>
__global__ void checkRows(const Byte* p,const float* x,float* y,int width){
    int row=blockIdx.x*4+threadIdx.x/32;
    float v=rowdot<Q>(p,x,width,row);
    if(threadIdx.x%32==0)y[row]=v;
    auto z=together<Q,B>(p,&x,width,row,1);
    if(threadIdx.x%32==0)y[64+row]=z.v[0];
}
// Exercise complete up/gate/activation/down batches including the CUDA
// activation bridge. Rotate the same 64-row fixture through actual strides.
template<int Q>
void checkHostExpert(const std::vector<Byte>& fixture,const float* x){
    const size_t bytes=Index::stride(Q)*D*H/256;
    std::vector<Byte> bank(3*bytes);
    for(size_t off=0;off<bank.size();off+=fixture.size())
        std::copy_n(fixture.data(),std::min(fixture.size(),bank.size()-off),bank.data()+off);
    Arena weights(bank.size()),work(sizeof(Work)),staging(6*H*4,true);
    HostActivation activation;
    HostWorker pool(HostActivation::apply,&activation,(float*)staging.ptr);
    auto w=(Work*)work.ptr;
    check(cudaMemcpy(weights.ptr,bank.data(),bank.size(),cudaMemcpyHostToDevice));
    check(cudaMemcpy(w->x,x,D*4,cudaMemcpyHostToDevice));
    Jobs jobs{};
    for(int i=0;i<3;i++)jobs.p[0][i]=weights.ptr+i*bytes;
    gemv<Q,true><<<H/4,128>>>(jobs,0,w->x,w->hidden);
    gemv<Q,false><<<D/4,128>>>(jobs,0,w->hidden,w->parts);
    std::vector<float> gpu(D),cpu(3*D);
    check(cudaMemcpy(gpu.data(),w->parts,D*4,cudaMemcpyDeviceToHost));
    if constexpr(Q==17){
        // Non-contiguous rows, different input vectors and FFN slot offsets.
        Arena batch(CHUNK*sizeof(Work));
        auto rows=(Work*)batch.ptr;
        Group g{};
        std::copy_n(jobs.p[0],3,g.items[0].p);
        std::vector<float> ref(B*D),vec(D),got(D);
        for(int i=0;i<B;i++){
            int pos=CHUNK-1-251*i;
            g.items[0].add(pos,i%K);
            for(int j=0;j<D;j++)vec[j]=x[(j+17*i)%D];
            check(cudaMemcpy(rows[pos].x,vec.data(),D*4,cudaMemcpyHostToDevice));
            gemv<Q,true><<<H/4,128>>>(jobs,0,rows[pos].x,w->hidden);
            gemv<Q,false><<<D/4,128>>>(jobs,0,w->hidden,w->parts);
            check(cudaMemcpy(ref.data()+i*D,w->parts,D*4,cudaMemcpyDeviceToHost));
        }
        dispatch<true>(Q,g,1,rows,nullptr);
        dispatch<false>(Q,g,1,rows,nullptr);
        for(int i=0;i<B;i++){
            check(cudaMemcpy(got.data(),rows[CHUNK-1-251*i].parts+(i%K)*D,D*4,cudaMemcpyDeviceToHost));
            require(!memcmp(got.data(),ref.data()+i*D,D*4),"batched IQ2_XS mismatch");
        }
        puts("IQ2_XS 8-token gate/up/down bit-exact PASS");
        // Resolve cuBLAS from the toolkit selected by the developer.
        const char* cuda=std::getenv("CUDA_PATH");
        const char* tools=std::getenv("TOOLCHAIN");
        require((cuda && *cuda) || (tools && *tools),"set CUDA_PATH or TOOLCHAIN for CUDA 13 cuBLAS");
        auto root=cuda && *cuda ? std::filesystem::path(cuda) : std::filesystem::path(tools)/"cuda";
        auto lib=root/"bin/x64/cublas64_13.dll";
        if(!std::filesystem::is_regular_file(lib))lib=root/"bin/cublas64_13.dll";
        lib.make_preferred();
        require(LoadLibraryExW(lib.c_str(),nullptr,LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR|LOAD_LIBRARY_SEARCH_SYSTEM32)!=nullptr,
                "cannot load CUDA 13 cuBLAS");
        PrefillTimes pf;
        TensorPrefill tensor(nullptr,pf);
        auto compare=[&](const char* dtype){
            double sq=0,delta=0,prod=0,len=0;
            for(int i=0;i<B;i++){
                check(cudaMemcpy(got.data(),rows[CHUNK-1-251*i].parts+(i%K)*D,D*4,cudaMemcpyDeviceToHost));
                for(int j=0;j<D;j++){
                    double a=ref[i*D+j],b=got[j];
                    sq+=a*a;len+=b*b;prod+=a*b;delta+=(a-b)*(a-b);
                }
            }
            double rel=sqrt(delta/sq),cosine=prod/sqrt(len*sq);
            std::cout<<"IQ2_XS "<<dtype<<" rel_L2="<<rel<<" cosine="<<cosine<<std::endl;
            require(rel<.005&&cosine>.9999,"tensor FFN numerical mismatch");
        };
        auto map=tensor.append(g.items,B);tensor.publish();
        tensor.expert<__half>(jobs.p[0],Q,Q,map,B,rows);
        compare("FP16");
        tensor.expert<__nv_bfloat16>(jobs.p[0],Q,Q,map,B,rows);
        compare("BF16");
    }
    HostWorker::Job host[3];
    for(int i=0;i<3;i++)host[i]={bank.data(),bank.data()+bytes,bank.data()+2*bytes,x,cpu.data()+D*i};
    std::cout<<"AVX2 expert "<<Q<<" ms for 1/2/3";
    for(int count=1;count<=3;count++){
        pool.begin(host,count,Q,Q);pool.join();
        auto start=Profile::Clock::now();
        for(int j=0;j<5;j++){pool.begin(host,count,Q,Q);pool.join();}
        std::cout<<" "<<std::chrono::duration<double,std::milli>(Profile::Clock::now()-start).count()/5;
        for(int i=0;i<count*D;i++)require(cpu[i]==gpu[i%D],"host expert mismatch");
    }
    std::cout<<" exact\n";
    HostWorker fast(HostActivation::apply,&activation,(float*)staging.ptr,true);
    fast.begin(host,1,Q,Q);fast.join();
    double times[15];
    for(auto& value:times){
        auto start=Profile::Clock::now();
        fast.begin(host,1,Q,Q);fast.join();
        value=std::chrono::duration<double,std::milli>(Profile::Clock::now()-start).count();
    }
    std::sort(times,times+15);
    double delta=0,sq=0;
    for(int i=0;i<D;i++){delta+=pow(double(cpu[i])-gpu[i],2);sq+=double(gpu[i])*gpu[i];}
    std::cout<<(HostWorker::vnni()?"VNNI":"AVX2-int8")<<" expert "<<Q<<" median_ms="<<times[7]
        <<" ffn_rel_L2="<<sqrt(delta/sq)<<"\n";
    require(std::isfinite(delta)&&sq>0,"invalid integer FFN");
}
template<int Q>
void checkIQ(const std::vector<float>& input,Arena& x,Arena& y,const Byte* src=nullptr,int width=D){
    int bytes=int(Index::stride(Q));
    std::mt19937 rng(1017+Q);
    std::vector<Byte> packed(64*width/256*bytes);
    for(auto& b:packed)b=Byte(rng());
    for(int i=0;i<int(packed.size());i+=bytes){
        if(Q==29){
            for(int j=0;j<4;j++)packed[i+49+2*j]=(packed[i+49+2*j]&15)|(((0x3185>>(4*j))&15)<<4);
        }else{packed[i+1]=0x30+rng()%8;}
    }
    if(src)std::memcpy(packed.data(),src,packed.size());
    Arena w(packed.size());
    check(cudaMemcpy(w.ptr,packed.data(),packed.size(),cudaMemcpyHostToDevice));
    checkRows<Q><<<16,128>>>(w.ptr,(float*)x.ptr,(float*)y.ptr,width);
    float got[128];
    check(cudaMemcpy(got,y.ptr,sizeof got,cudaMemcpyDeviceToHost));
    float avx[64];
    HostWorker::rows(Q,packed.data(),input.data(),width,avx,64);
    double sq=0,err=0;
    for(int r=0;r<64;r++){
        require(avx[r]==got[r],"CPU/GPU IQ dot mismatch");
        double sum=0;
        for(int j=0;j<width;j++)sum+=double(oracle::value(Q,packed.data()+((r*width+j)/256)*bytes,j%256))*input[j];
        require(got[r]==got[r+64],"grouped IQ mismatch");
        err+=pow(sum-got[r],2);sq+=sum*sum;
    }
    std::cout<<"IQ type="<<Q<<" rel_L2="<<sqrt(err/sq)<<"\n";
    require(sqrt(err/sq)<1e-5,"IQ GEMV mismatch");
    Arena qbuf(sizeof(Q81)*(width/32));
    quantRows<<<width/256,256>>>((float*)x.ptr,(Q81*)qbuf.ptr,width,width);
    mmqDense<Q,1><<<16,128>>>(w.ptr,(Q81*)qbuf.ptr,(float*)y.ptr,width,1,width,false);
    float fast[64],cpu8[64];
    check(cudaMemcpy(fast,y.ptr,sizeof fast,cudaMemcpyDeviceToHost));
    HostWorker::rows(Q,packed.data(),input.data(),width,cpu8,64,true);
    for(auto p:{fast,cpu8}){
        double reference=0,test=0,delta=0,cross=0;
        for(int i=0;i<64;i++){
            double a=got[i],b=p[i];
            reference+=a*a;test+=b*b;cross+=a*b;delta+=(a-b)*(a-b);
        }
        auto rel=sqrt(delta/reference),cosine=cross/sqrt(reference*test);
        std::cout<<(p==fast?"dp4a":HostWorker::vnni()?"VNNI":"AVX2-int8")<<" type="<<Q
            <<" rel_L2="<<rel<<" cosine="<<cosine<<"\n";
        require(rel<.01&&cosine>.999,"Q8 matrix error");
    }
    if(!src)checkHostExpert<Q>(packed,input.data());
}
// Optional read-only fixture from tests/stripes.py. Verify both physical
// files, queue refill and matrix offsets against the original GGUF bytes.
void nativeRows(char** args,const std::vector<float>& input,Arena& x,Arena& y){
    std::ifstream source(args[0],std::ios::binary);
    source.exceptions(std::ios::failbit|std::ios::badbit);
    int type[]={std::stoi(args[3]),std::stoi(args[4]),std::stoi(args[5])};
    size_t off[3]{},len[3]{},bytes=0;
    for(int i=0;i<3;i++){
        off[i]=bytes;
        len[i]=Index::stride(type[i])*D*H/256;
        bytes+=((len[i]+255)&~size_t(255))+8192;
    }
    bytes=(bytes+8191)&~size_t(8191);
    size_t a=(bytes/4096*61+50)/100*4096;
    Arena aligned(K*bytes+4096,true);
    auto data=(Byte*)((uintptr_t(aligned.ptr)+4095)&~uintptr_t(4095));
    AsyncDisk disk[2];
    for(int i=0;i<2;i++){
        size_t part=i?bytes-a:a;
        disk[i].open(std::filesystem::u8path(args[i+1]).c_str(),K*part);
        for(int j=0;j<K;j++)disk[i].enqueue(j,j*part,DWORD(part),data+j*bytes+(i?a:0));
    }
    for(int j=0;j<K;j++){
        disk[0].wait(j,DWORD(a));disk[1].wait(j,DWORD(bytes-a));
        for(int i=0;i<3;i++){
            auto src=data+j*bytes+off[i];
            std::vector<Byte> original(len[i]);
            source.seekg(std::stoull(args[6+i])+j*len[i]);
            source.read((char*)original.data(),len[i]);
            require(!std::memcmp(src,original.data(),len[i]),"stripe mismatch");
            if(j!=K-1)continue;
            int n=i==2?H:D;
            switch(type[i]){
#define TEST(Q) case Q: checkIQ<Q>(input,x,y,src,n);break
                TEST(16);TEST(17);TEST(18);TEST(22);
#undef TEST
                default:throw std::runtime_error("unexpected IQ2_XS tensor type");
            }
        }
    }
    std::cout<<"native 61/39 x 6 experts PASS\n";
}
__global__ void seedAttention(State* t,Timeline* kv,float* sink){
    int j=threadIdx.x,r=blockIdx.x;
    float f=float((r*7+j*123)%97-48)/32.f;
    if(r<RING_CAP)kv->ring[20][r].x[j]=pack8(f);
    if(r<RING_CAP&&j<16)kv->ring[20][r].scale[j]=0.5f;
    if(j<256)kv->banks.longkv[3][r].x[j]=pack4(f,-f);
    if(j<32)kv->banks.longkv[3][r].scale[j]=pack8(0.25f);
    if(r<64){
        t->q[r*HD+j]=f*.25f;
        if(!j)sink[r]=f;
    }
}
// Exercise the real reader, including the old slot-based reduction order.
__global__ void readRing(Timeline* k,int pos,float* dest){
    int r=threadIdx.x;
    int at=pos-W+1+r;
    k->ring[2][at%RING_CAP].x[0]=pack8(1.f);
    k->ring[2][at%RING_CAP].scale[0]=float(at);
    __syncthreads();
    dest[r]=cached(k,pos,2,0,W,r,0);
}
__global__ void seedScores(Timeline* k,State* d){
    int j=threadIdx.x,r=blockIdx.x;
    if(r<32)d->indexQ[r][j]=float((r*11+j*27)%83-40)/64.f;
    if(!r&&j<32)d->indexWeights[j]=float(j-14)/32.f;
    k->banks.indexKeys[3][r].x[j]=float(((r*41+j*31)^(r+j))%97-48)/32.f;
}
void checkLong(Timeline* k,State* d){
    for(int pos:{1025,4096,8193,65535}){
        readRing<<<1,W>>>(k,pos,k->indexScores);
        float result[W];
        check(cudaMemcpy(result,k->indexScores,sizeof result,cudaMemcpyDeviceToHost));
        for(int r=0;r<W;r++)require(result[r]==pos-(pos-r)%W,"wrong ring slot");
    }
    puts("ring wrap through pos=65535 PASS");
    std::mt19937 gen(12);
    cudaEvent_t a,b;check(cudaEventCreate(&a));check(cudaEventCreate(&b));
    for(int n:{512,513,777,1024,4096,16384,16385,65536}){
        std::vector<float> scores(n);
        std::vector<int> order(n),got(512);
        for(int trial=0;trial<3;trial++){
            for(int i=0;i<n;i++){
                scores[i]=trial==0?(i%2?-0.f:0.f):trial==1?float(int(gen()%31)-15):float(int(gen()))/1234.f;
                order[i]=i;
            }
            std::stable_sort(order.begin(),order.end(),[&](int i,int j){return scores[i]>scores[j];});
            std::sort(order.begin(),order.begin()+TOP);
            check(cudaMemcpy(k->indexScores,scores.data(),4*n,cudaMemcpyHostToDevice));
            indexSelect<<<1,512>>>(k->indexScores,n,k->selected[0]);
            check(cudaMemcpy(got.data(),k->selected[0],TOP*4,cudaMemcpyDeviceToHost));
            require(std::equal(got.begin(),got.end(),order.begin()),"radix selection mismatch "+std::to_string(n));
        }
        check(cudaEventRecord(a));
        for(int j=0;j<100;j++)indexSelect<<<1,512>>>(k->indexScores,n,k->selected[0]);
        check(cudaEventRecord(b));check(cudaEventSynchronize(b));
        float ms;check(cudaEventElapsedTime(&ms,a,b));
        std::cout<<"top512 count="<<n<<" stable CPU PASS ms="<<ms/100<<"\n";
        if(n>16384){
            int blocks=(n+7)/8;
            blockMax<<<(blocks+255)/256,256>>>(k,n);
            indexSelect<<<1,512>>>(k->blockScores,blocks,nullptr,k->candidates[1]);
            std::vector<Byte> mask(blocks);
            check(cudaMemcpy(mask.data(),k->candidates[1],blocks,cudaMemcpyDeviceToHost));
            std::vector<float> maxima(blocks,-std::numeric_limits<float>::infinity());
            for(int i=0;i<n;i++)maxima[i/8]=std::max(maxima[i/8],scores[i]);
            maxima.back()=std::numeric_limits<float>::infinity();
            for(int i=0;i<blocks;i++)order[i]=i;
            std::stable_sort(order.begin(),order.begin()+blocks,[&](int i,int j){return maxima[i]>maxima[j];});
            for(int i=0;i<blocks;i++)require(mask[order[i]]==(i<2048),"candidate block mismatch");
            std::cout<<"candidate blocks n="<<n<<" PASS\n";
        }
    }
    check(cudaMemset(d->indexQ,0,sizeof(d->indexQ)));
    check(cudaMemset(d->indexWeights,0,sizeof(d->indexWeights)));
    Banks banks;check(cudaMemcpy(&banks,&k->banks,sizeof banks,cudaMemcpyDeviceToHost));
    check(cudaMemset(banks.indexKeys[3],0,sizeof(IndexKey)*CTX));
    check(cudaEventRecord(a));
    seedScores<<<CTX,128>>>(k,d);
    for(int i=0;i<50;i++)selectRows(d,k,20,3,CTX-1,CTX,nullptr);
    check(cudaEventRecord(b));check(cudaEventSynchronize(b));
    float ms;check(cudaEventElapsedTime(&ms,a,b));
    std::cout<<"64K layer20 score+blocks+selection ms="<<ms/50<<"\n";
    std::vector<float> full(CTX);
    check(cudaMemcpy(full.data(),k->indexScores,CTX*4,cudaMemcpyDeviceToHost));
    for(float v:full)require(std::isfinite(v),"nonfinite 64K score");
    check(cudaMemset(d->indexWeights,0,sizeof(d->indexWeights)));
    selectRows(d,k,20,3,CTX-1,CTX,nullptr);
    selectRows(d,k,24,3,CTX-1,CTX,nullptr);
    int out[TOP];check(cudaMemcpy(out,k->selected[CHUNK-1],sizeof out,cudaMemcpyDeviceToHost));
    for(int i=0;i<TOP;i++)require(out[i]==i,"masked scores");
    check(cudaEventDestroy(a));check(cudaEventDestroy(b));
}
void checkAttention(){
    KVStore store(CTX);
    Arena state(sizeof(State)),tmp(sizeof(AttentionScratch)),bias(64*4);
    auto d=(State*)state.ptr;auto k=store.kv;auto a=(AttentionScratch*)tmp.ptr;auto sink=(float*)bias.ptr;
    checkLong(k,d);
    seedAttention<<<CTX,HD>>>(d,k,sink);
    Arena expected(TOP*sizeof(int));
    std::vector<float> before(64*HD),after(64*HD);
    for(int pos:{0,63,128,255,511,512,1023,1025,4095,8193,16383,CTX-1}){
        int n=std::min(W,pos+1);
        if(pos>=512){
            std::vector<float> scores(pos+1);
            for(int i=0;i<=pos;i++)scores[i]=float((i*31)%79);
            check(cudaMemcpy(k->indexScores,scores.data(),scores.size()*4,cudaMemcpyHostToDevice));
            indexSelect<<<1,512>>>(k->indexScores,pos+1,k->selected[pos%CHUNK]);
            std::vector<int> selected(512),ref;
            check(cudaMemcpy(selected.data(),k->selected[pos%CHUNK],512*4,cudaMemcpyDeviceToHost));
            for(int i=0;i<=pos;i++)ref.push_back(i);
            std::stable_sort(ref.begin(),ref.end(),[&](int i,int j){return scores[i]>scores[j];});
            ref.resize(512);std::sort(ref.begin(),ref.end());
            require(ref==selected,"indexer selection");
            check(cudaMemcpy(expected.ptr,ref.data(),TOP*sizeof(int),cudaMemcpyHostToDevice));
        }
        auto run=[&](bool old){
            if(old)attendReference<<<64,256>>>(d,k,pos,20,3,n,std::min(pos+1,512),sink,(int*)expected.ptr);
            else decodeAttention(d,k,pos,20,3,n,pos+1,sink,a,nullptr);
        };
        run(true);check(cudaMemcpy(before.data(),d->o,sizeof(d->o),cudaMemcpyDeviceToHost));
        run(false);check(cudaMemcpy(after.data(),d->o,sizeof(d->o),cudaMemcpyDeviceToHost));
        require(!std::memcmp(before.data(),after.data(),sizeof(d->o)),"attention differs");
        cudaEvent_t start,end;check(cudaEventCreate(&start));check(cudaEventCreate(&end));
        std::cout<<"attention pos="<<pos<<" exact, old/new ms per 40 layers";
        for(bool old:{true,false}){
            check(cudaEventRecord(start));
            for(int i=0;i<40;i++)run(old);
            check(cudaEventRecord(end));check(cudaEventSynchronize(end));
            float ms;check(cudaEventElapsedTime(&ms,start,end));std::cout<<" "<<ms;
        }
        std::cout<<"\n";cudaEventDestroy(start);cudaEventDestroy(end);
    }
}
__global__ void unpack_test(const FP8Row* shortrow,const NVRow* longrow,float* out){
    int i=threadIdx.x;
    out[i]=shortrow->get(i);
    out[512+i]=longrow->get(i);
}
__global__ void mx_test(const Byte* ptr,const float* x,float* out){
    int row=blockIdx.x*4+threadIdx.x/32;
    float z=mxDot(ptr,x,row,D);
    if(!(threadIdx.x%32))out[row]=z;
}
// Independent scalar MXFP4 path with the same activation. Compare all
// five positions, including each slot of the three-way DSpark router.
template<bool gate>
__global__ void mxReference(State* d,Scratch* z,const Byte* w){
    int r=blockIdx.x*4+threadIdx.x/32,j=blockIdx.y,k=j%DK;
    if constexpr(gate){
        float a=fminf(10.f,mxDot(w,d[j].x,r,D));
        float b=fminf(10.f,fmaxf(-10.f,mxDot(w+2*mxsize,d[j].x,r,D)));
        if(threadIdx.x%32==0)z->hidden[j][k][r]=a*b/(1.f+expf(-a));
    }else{
        float a=mxDot(w+mxsize,z->hidden[j][k],r,H);
        if(threadIdx.x%32==0)z->parts[j][k][r]=a;
    }
}
void checkSparkGroup(std::ifstream& file){
    Arena states(T*sizeof(State)),bank(3*mxsize),one(sizeof(Scratch)),many(sizeof(Scratch));
    auto d=(State*)states.ptr;
    auto a=(Scratch*)one.ptr,b=(Scratch*)many.ptr;
    std::vector<Byte> raw(mxsize);
    for(int i=0;i<3;i++){
        file.seekg(Spark::base+(i*128+37)*mxsize);
        file.read((char*)raw.data(),raw.size());
        check(cudaMemcpy(bank.ptr+i*mxsize,raw.data(),raw.size(),cudaMemcpyHostToDevice));
    }
    MJob group{};
    for(int j=0;j<T;j++){
        float x[D];
        for(int i=0;i<D;i++)x[i]=sinf(.11f*(j*D+i));
        check(cudaMemcpy(d[j].x,x,sizeof x,cudaMemcpyHostToDevice));
        group.add(bank.ptr,j,j%DK);
    }
    check(cudaMemset(a,0,sizeof(Scratch)));check(cudaMemset(b,0,sizeof(Scratch)));
    mxReference<true><<<dim3(H/4,T),128>>>(d,a,bank.ptr);
    mxReference<false><<<dim3(D/4,T),128>>>(d,a,bank.ptr);
    sparkFFN<true><<<H/4,128>>>(d,b,group);
    sparkFFN<false><<<D/4,128>>>(d,b,group);
    std::vector<Byte> reference(sizeof(Scratch)),result(sizeof(Scratch));
    check(cudaMemcpy(reference.data(),a,reference.size(),cudaMemcpyDeviceToHost));
    check(cudaMemcpy(result.data(),b,result.size(),cudaMemcpyDeviceToHost));
    require(reference==result,"grouped MXFP4 differs from scalar");
    std::cout<<"MXFP4 grouped positions=5 exact\n";
}
// Non-monotone unbiased weights, cold cap, RAM tier and cross-position reuse.
void checkPolicy(){
    Striped::Layer layer{};
    layer.entries.loc[5]=0;layer.host.loc[3]=0;
    Striped::Policy policy;
    policy.floor=1;policy.tau=.5f;policy.ram=.8f;policy.cap=0;
    Route r[2]={{{0,1,2,3,4,5},{.20f,.55f,.30f,.20f,.15f,.10f}},
                {{2,6,7,8,9,10},{.60f,.30f,.20f,.15f,.15f,.10f}}};
    auto single=r[0];
    policy.select(layer,&single,1);
    require(single.w[0]&&single.w[1]&&!single.w[2]&&single.w[3]&&!single.w[4]&&single.w[5],"tier policy");
    policy.select(layer,r,2);
    require(r[0].w[2]>0&&r[1].w[0]==1.5f,"union or minimum");
    float sum=0;
    for(float w:r[0].w)sum+=w;
    require(fabsf(sum-1.5f)<1e-5f,"route scale");
    policy.cap=6;policy.tau=policy.ram=.6f;
    Route cold{{11,12,13,14,15,16},{.4f,.35f,.3f,.2f,.15f,.1f}};
    policy.select(layer,&cold,1);
    require(cold.w[2]&&!cold.w[3],"mass cutoff");
    puts("dynamic routing PASS");
}
void checkFloatRouter(){
    std::vector<float> weights(N*D);
    for(int j=0;j<N;j++)weights[j*D]=1.f+j/65536.f; // would tie if rounded to BF16
    Arena matrix(weights.size()*sizeof(float)), rows(2*sizeof(Work)), results(2*sizeof(Route));
    check(cudaMemcpy(matrix.ptr,weights.data(),weights.size()*sizeof(float),cudaMemcpyHostToDevice));
    auto w=(Work*)rows.ptr;
    auto out=(Route*)results.ptr;
    check(cudaMemset(w,0,2*sizeof(Work)));
    float one=1.f;
    for(int i=0;i<2;i++)check(cudaMemcpy(w[i].x,&one,4,cudaMemcpyHostToDevice));
    auto verify=[&](Route* p){
        Route host;
        check(cudaMemcpy(&host,p,sizeof host,cudaMemcpyDeviceToHost));
        for(int k=0;k<K;k++)require(host.id[k]==N-1-k,"F32 router ranking");
    };
    routeOne(matrix.ptr,0,w->x,w->score,w->bias,out,&w->tickets,nullptr);
    verify(out);
    routeWindow<<<dim3(N/4,2),128>>>((float*)matrix.ptr,w,w->bias,out);
    verify(out+1);
    routeBatch<4><<<N/4,128>>>((float*)matrix.ptr,w,2);
    rankBatch<<<2,32>>>(w,w->bias,out);
    verify(out);verify(out+1);
    puts("F32 router scalar, window and batch PASS");
}

void checkEngram(){
    auto rows=std::make_unique<EngramReads>();
    // Real row stride, one cache epoch, including colliding home slots.
    constexpr int n=1024*2*EngramReads::columns;
    for(int i=0;i<n;i++){
        uint64_t key=416ull+144ull*i;
        auto& e=rows->slot(key);
        require(!e.offset,"Engram displaced a live row");
        e.offset=key;
        std::memcpy(e.data,&i,sizeof i);
    }
    for(int i=n-1;i>=0;i--){
        uint64_t key=416ull+144ull*i;
        auto& e=rows->slot(key);
        require(e.offset==key&&!memcmp(e.data,&i,sizeof i),"Engram collision mismatch");
    }
    require(rows->probes>0,"no Engram collisions tested");
    rows->clear();
    require(rows->slot(416).offset==0,"Engram reset failure");
    puts("Engram collision recovery 49152 rows PASS");
}
__global__ void conversionOracle(unsigned* errors){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<256){
        __nv_fp4x2_e2m1 p;p.__x=i;
        float2 pair=float2(p);
        __nv_fp8_e4m3 v;v.__x=i;
        if(__float_as_uint(pair.x)!=__float_as_uint(swDecode4(i))||
           __float_as_uint(pair.y)!=__float_as_uint(swDecode4(i>>4))||
           swEncode4(pair.x)!=(i&15)||swEncode4(pair.y)!=(i>>4))atomicAdd(errors,1u);
        if(__float_as_uint(float(v))!=__float_as_uint(swDecode8(i))||
           __nv_fp8_e4m3(float(v)).__x!=swEncode8(swDecode8(i)))atomicAdd(errors+1,1u);
    }
    // Every binary16 input (including signed zero, infinities and NaNs),
    // plus the float32 predecessor and successor of every finite midpoint.
    float x=__half2float(__ushort_as_half(i));
    for(int d=-1;d<=1;d++){
        float a=__uint_as_float(__float_as_uint(x)+d);
        if(__nv_fp4_e2m1(a).__x!=swEncode4(a))atomicAdd(errors+2,1u);
        if(__nv_fp8_e4m3(a).__x!=swEncode8(a))atomicAdd(errors+3,1u);
    }
}
void checkConversions(){
    unsigned bad[4]{};
    Arena buf(sizeof bad);
    check(cudaMemset(buf.ptr,0,sizeof bad));
    conversionOracle<<<256,256>>>((unsigned*)buf.ptr);
    check(cudaMemcpy(bad,buf.ptr,sizeof bad,cudaMemcpyDeviceToHost));
    std::cout<<"SW/HW FP4(16) FP8(256) + 196608 encodes each: mismatches "
             <<bad[0]<<" "<<bad[1]<<" "<<bad[2]<<" "<<bad[3]<<std::endl;
    require(!(bad[0]|bad[1]|bad[2]|bad[3]),"conversion bit mismatch");
}
#include "qwen_reference.cuh"
void checkQwenBatch(){
    constexpr int m=11;
    using Row=qw::Work;
    std::vector<Row> host(m);
    std::vector<qw::KV> kv(m);
    std::mt19937 gen(7);
    auto random=[&](){return (int(gen()%2001)-1000)*.0001f;};
    for(int i=0;i<m;i++){
        for(float& x:host[i].q)x=random();
        for(float& x:host[i].x)x=random();
        for(float& x:kv[i].k)x=random();
        for(float& x:kv[i].v)x=random();
    }
    Arena work(sizeof(Row)*m),timeline(m*sizeof(qw::KV)),state(48*128*128*4),ab(96*4);
    auto b=(Row*)work.ptr;
    auto k=(qw::KV*)timeline.ptr;
    auto memory=(float*)state.ptr,params=(float*)ab.ptr;
    check(cudaMemcpy(b,host.data(),sizeof(Row)*m,cudaMemcpyHostToDevice));
    check(cudaMemcpy(k,kv.data(),sizeof(qw::KV)*m,cudaMemcpyHostToDevice));
    std::vector<float> coef(96,-.2f);
    check(cudaMemcpy(params,coef.data(),384,cudaMemcpyHostToDevice));
    auto compare=[&](const char* name,float* ptr,int width,auto serial,auto batch){
        std::vector<float> ref(m*width),got(m*width);
        check(cudaMemset(memory,0,48*128*128*4));
        serial();
        check(cudaMemcpy2D(ref.data(),width*4,ptr,sizeof(Row),width*4,m,cudaMemcpyDeviceToHost));
        check(cudaMemset(memory,0,48*128*128*4));
        check(cudaMemcpy(b,host.data(),sizeof(Row)*m,cudaMemcpyHostToDevice));
        batch();
        check(cudaMemcpy2D(got.data(),width*4,ptr,sizeof(Row),width*4,m,cudaMemcpyDeviceToHost));
        double sq=0,len=0,diff=0,prod=0;
        for(size_t i=0;i<ref.size();i++){
            double a=ref[i],v=got[i];
            sq+=a*a;len+=v*v;diff+=(a-v)*(a-v);prod+=a*v;
        }
        double rel=sqrt(diff/sq),cosine=prod/sqrt(sq*len);
        printf("Qwen %s rel_L2 %.8g cosine %.10f\n",name,rel,cosine);
        require(rel<.005&&cosine>.9999,"Qwen batch mismatch");
    };
    compare("delta",b->context,qw::inner,[&]{
        for(int i=0;i<m;i++)qw::delta<<<dim3(32,48),128>>>(b+i,memory,params,params+48);
    },[&]{qw::delta<<<dim3(32,48),128>>>(b,memory,params,params+48,m);});
    compare("GQA",b->context,qw::inner,[&]{
        for(int i=0;i<m;i++){
            qw::attentionScores<<<dim3(3,24),128>>>(b+i,k,i+1,false);
            qw::attend<<<24,256>>>(b+i,k,i+1,false);
        }
    },[&]{
        qw::attentionScores<<<dim3(3,24,m),128>>>(b,k,1,false);
        qw::attend<<<dim3(24,m),256>>>(b,k,1,false);
    });
    auto make=[&](int bytes,int block){
        std::vector<Byte> raw(bytes);
        for(auto& v:raw)v=Byte(gen());
        for(int i=0;i<bytes;i+=block){raw[i]=0;raw[i+1]=0x10;}
        auto dst=std::make_unique<Arena>(bytes);
        check(cudaMemcpy(dst->ptr,raw.data(),bytes,cudaMemcpyHostToDevice));
        return dst;
    };
    auto g=make(640*2560/256*98,98),u=make(640*2560/256*98,98),d=make(640*2560/32*18,18);
    qw::Pair pairs[m];for(int i=0;i<m;i++)pairs[i]={m-1-i,0};
    Arena ids(sizeof(pairs));check(cudaMemcpy(ids.ptr,pairs,sizeof(pairs),cudaMemcpyHostToDevice));
    qw::Wave jobs{};
    jobs.g[0]={g->ptr,u->ptr,d->ptr,(qw::Pair*)ids.ptr,m};
    qw::Tensor tc;
    compare("IQ3_XXS grouped tail",b->parts,qw::width,[&]{
        qw::routed<18,false><<<dim3(160,1,m),128>>>(b,jobs,qalt::rowBytes(18,2560),nullptr);
        qw::routed<20,true><<<dim3(640,1,m),128>>>(b,jobs,qalt::rowBytes(20,640),nullptr);
    },[&]{qw::scalarWave(b,jobs,1,m,18,20);});
    compare("IQ3_XXS TC",b->parts,qw::width,[&]{qw::scalarWave(b,jobs,1,m,18,20);},
        [&]{tc.experts(b,jobs,1,m,18,20);});
    // The full-cache router partitions by address, preserving original
    // reduction slots. Check top ten and staged data for disjoint tiers.
    constexpr int bytes=256;
    Arena selected(sizeof(qw::Selection)),table(512*sizeof(qw::Address)),stage(10*bytes);
    tc::RamSlab pinned(bytes*512,true);
    require(pinned.pinned,"no pinned test buffer");
    Byte* mapped=nullptr;
    check(cudaHostGetDevicePointer(&mapped,pinned.ptr,0));
    qw::Address addresses[512];
    for(int i=0;i<512;i++){
        int rank=(i*73)%512;
        host[0].router[i]=-rank*.01f;
        memset(pinned.ptr+i*bytes,i%256,bytes);
        addresses[i]={mapped+i*bytes,bool(rank%2)};
    }
    check(cudaMemcpy(b,host.data(),sizeof(Row),cudaMemcpyHostToDevice));
    check(cudaMemcpy(table.ptr,addresses,sizeof(addresses),cudaMemcpyHostToDevice));
    auto sel=(qw::Selection*)selected.ptr;
    for(int policy:{0,1,2}){
        qw::selectResident<<<1,32>>>(b,(qw::Address*)table.ptr,sel,stage.ptr,64,bytes,policy);
        qw::stageResident<<<dim3(12,10),256>>>(sel,stage.ptr,bytes);
        qw::Selection got{};
        check(cudaMemcpy(&got,sel,sizeof(got),cudaMemcpyDeviceToHost));
        // Wave 23B keeps at least 80% in fast mode. Host ranks 9
        // and 7 can be dropped (80.69% remains), but GPU rank 8 stays.
        // Balanced (98%) and exact must keep all ten in this fixture.
        const int fastRanks[]={0,1,2,3,4,5,6,8};
        int n=policy==2?8:10;
        require(got.route.count==n&&got.transfers==n-5,"resident router size mismatch");
        double sum=0;
        for(int slot=0;slot<n;slot++)sum+=std::exp(-.01*(policy==2?fastRanks[slot]:slot));
        for(int slot=0;slot<n;slot++){
            int j=policy==2?fastRanks[slot]:slot;
            require(std::abs(got.route.weights[slot]-std::exp(-.01*j)/sum)<1.e-6,"resident mass mismatch");
            int e=0;while((e*73)%512!=j)e++;
            if(j%2){
                Byte payload[bytes];
                check(cudaMemcpy(payload,stage.ptr+j/2*bytes,bytes,cudaMemcpyDeviceToHost));
                for(Byte v:payload)require(v==Byte(e),"mapped expert transfer mismatch");
            }else require(got.local.g[j/2].gate==addresses[e].ptr,"resident permutation mismatch");
        }
    }
    puts("Qwen resident Top-K and mapped staging PASS");
}

int main(int argc,char** argv){
    try {
        bool native=argc==11&&std::string(argv[1])=="--native";
        require(argc<=2||native,"numeric.exe [path to native DSpark]");
        const char* spark=argc==2?argv[1]:
            "models/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ1_M/dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf";
        cudaDeviceProp info{};
        check(cudaGetDeviceProperties(&info,0));
        if(!native){checkConversions();checkQwen();}
        std::ifstream f(spark,std::ios::binary);
        f.exceptions(std::ios::failbit|std::ios::badbit);
        Arena next(sizeof(FP8Row)),longer(sizeof(NVRow)),x(D*4),freq(32*4),y(1024*4),w(64*D/32*17);
        std::vector<float> input(D),out(1024);
        for(int i=0;i<D;i++)input[i]=float(((i*131)%101)-50)*0.06640625f;
        check(cudaMemset(freq.ptr,0,32*4));
        check(cudaMemcpy(x.ptr,input.data(),D*4,cudaMemcpyHostToDevice));
        if(native){nativeRows(argv+2,input,x,y);return 0;}
        rotate<<<1,512>>>((float*)x.ptr,(float*)freq.ptr,0,1,false,(FP8Row*)next.ptr);
        rotate<<<1,512>>>((float*)x.ptr,(float*)freq.ptr,0,2,false,nullptr,(NVRow*)longer.ptr);
        unpack_test<<<1,512>>>((FP8Row*)next.ptr,(NVRow*)longer.ptr,(float*)y.ptr);
        check(cudaMemcpy(out.data(),y.ptr,1024*4,cudaMemcpyDeviceToHost));
        checkIQ<19>(input,x,y);checkIQ<29>(input,x,y);
        checkIQ<16>(input,x,y);checkIQ<17>(input,x,y);checkIQ<22>(input,x,y);checkIQ<18>(input,x,y);
        checkQwenTiles();
        checkQwenBatch();
        checkPolicy();
        checkEngram();
        checkFloatRouter();
        checkAttention();
        checkSparkGroup(f);
        constexpr float lut[]={0,.5,1,1.5,2,3,4,6};
        for(int i=0;i<512;i++){
            float m=0,u=0;
            for(int j=0;j<32;j++)m=std::max(m,fabsf(input[i/32*32+j]));
            for(int j=0;j<16;j++)u=std::max(u,fabsf(input[i/16*16+j]));
            float s=exp2f(ceilf(log2f(m/448)));
            float t=float(__nv_fp8_e4m3(u/6));
            require(out[i]==s*float(__nv_fp8_e4m3(input[i]/s)),"FP8 mismatch");
            float a=fabsf(input[i]/t);
            int q=0;
            for(int j=1;j<8;j++){
                auto diff=fabsf(a-lut[j])-fabsf(a-lut[q]);
                if(diff<0||(diff==0&&j%2==0))q=j;
            }
            require(out[512+i]==copysignf(t*lut[q],input[i]),"NVFP4 mismatch");
        }
        std::vector<Byte> packed(64*D/32*17);
        double sq=0,err=0;
        for(int b=0;b<3;b++)for(int j=0;j<3;j++){
            f.seekg(Spark::base+((b*3+j)*128+37)*mxsize);
            f.read((char*)packed.data(),packed.size());
            check(cudaMemcpy(w.ptr,packed.data(),packed.size(),cudaMemcpyHostToDevice));
            mx_test<<<16,128>>>(w.ptr,(float*)x.ptr,(float*)y.ptr);
            check(cudaMemcpy(out.data(),y.ptr,64*4,cudaMemcpyDeviceToHost));
            for(int r=0;r<64;r++){
                double expected=0;
                for(int i=0;i<D;i++){
                    auto p=packed.data()+(r*D/32+i/32)*17;
                    int q=(p[1+i%16]>>((i/16%2)*4))&15;
                    expected+=std::ldexp(double(lut[q&7]),int(p[0])-127)*(q>=8?-1:1)*input[i];
                }
                sq+=expected*expected;
                err+=pow(expected-out[r],2);
            }
        }
        double rel=sqrt(err/sq);
        require(rel<1.e-5,"MXFP4 mismatch");
        std::cout<<info.name<<" sm_"<<info.major<<info.minor<<" FP8=512 NVFP4=512 MXFP4_segments=576 rel_L2="<<rel<<" PASS\n";
    }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
}
