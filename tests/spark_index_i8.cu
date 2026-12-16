//   nvcc -std=c++17 -O3 -arch=sm_121a -Isrc tests/spark_index_i8.cu -lcublas -o build/spark_index_i8
//   build/spark_index_i8 [--bench]
// Standalone tensor_prefill.cuh harness, as in prefill_index.cu.
#include <math_constants.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "compute.cuh"
#include "platform.hpp"

namespace tc {
inline void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
struct Arena {
    Byte* ptr = nullptr;
    bool host;
    Arena(size_t size, bool cpu = false) : host(cpu) {
        if (cpu) check(cudaMallocHost(&ptr, size));
        else check(cudaMalloc(&ptr, size));
    }
    ~Arena() {
        if (ptr) {
            if (host) cudaFreeHost(ptr);
            else cudaFree(ptr);
        }
    }
    Arena(const Arena&) = delete;
    Arena& operator=(const Arena&) = delete;
};
constexpr size_t MiB = 1ull << 20;
struct Item {
    const Byte* p[3]{};
    int size = 0;
    uint16_t pos[B]{};
    Byte slot[B]{};
    void add(int at, int e) { pos[size] = uint16_t(at); slot[size] = Byte(e); ++size; }
};
struct Group { Item items[U]; };
struct Q81 { int q[8]; __half2 ds; };
static_assert(sizeof(Q81) == 36);
struct alignas(16) Work {
    Q81 qx[D / 32], qh[(K + 1) * H / 32];
    float in[D], norm[D], x[D], bias[N], score[N], hidden[7 * H], parts[7 * D], sum[D];
    Route route;
    unsigned tickets;
};
#include "mmq.cuh"
} // namespace tc

#include "attention.cuh"

namespace tc {
struct Residual { float h[4 * D]; Mix mix; };
struct PrefillTimes {
    enum Stage { Embed, Dense, Attn, Shared, Expert, Wait, Head, Count };
    size_t next = 0;
    void startGemm(cudaStream_t) {}
    void stopGemm(cudaStream_t) {}
    void mark(cudaStream_t, Stage) {}
};
} // namespace tc

#include "tensor_prefill.cuh"
namespace tc {
}

namespace {
using namespace tc;
constexpr int threshold=KEEP_BLOCKS*BLOCK_KEYS;
constexpr int maxZ=512,maxCount=75776;
constexpr size_t capacity=TensorPrefill::spaceBytes;
constexpr size_t referenceBytes=size_t(maxCount+maxCount/8)*maxZ*sizeof(float);
constexpr size_t deviceBytes=maxZ*sizeof(PrefillRow)+sizeof(Timeline)+size_t(CTX)*sizeof(IndexKey)
                            +capacity+referenceBytes+33*sizeof(float);
static_assert(deviceBytes<3ull*1024*MiB);

size_t scratchOffset(int l,int count,int z){
    size_t end=size_t(z)*count;
    if(l==20&&count>threshold)end=((end+31)&~size_t(31))+size_t(z)*((count+7)/8);
    return (end+3)&~size_t(3);
}

void testPlan(){
    int cases=0;
    for(int l:{2,20,24})for(int end:{511,513,1025,1026,14339,16384,16385,32769,75776,261119,CTX-1,CTX})
    for(int len:{0,1,3,13,64,512,779,2048}){
        int ratio=l<20?2:1,n=std::min(len,end),pos=end-n,count=end/ratio;
        size_t single=(scratchOffset(l,count,1)+indexI8Scratch(count,1))*sizeof(float);
        for(size_t bytes:{capacity,single}){
            auto p=planIndexTileI8(pos,n,ratio,l,bytes);
            require(p.step>=1&&p.step<=CHUNK,"bad step");
            int start=0;
            while(start<n&&(pos+start+1)/ratio<=TOP)++start;
            require(p.start==start,"wrong first active query");
            for(int i=p.start;i<n;i+=p.step){
                int z=std::min(p.step,n-i),c=(pos+i+z)/ratio;
                require(scratchOffset(l,c,z)+indexI8Scratch(c,z)<=bytes/4,"scratch overflow");
            }
            ++cases;
        }
    }
    printf("planner %d cases through CTX=%d steps l20=%d l24=%d PASS\n",cases,CTX,
        planIndexTileI8(CTX-CHUNK,CHUNK,1,20,capacity).step,planIndexTileI8(CTX-CHUNK,CHUNK,1,24,capacity).step);
}

// Check packed numbers even when an extreme scale forces a replay of the dot.
__global__ void unpackCheck(const IndexKey* keys,const PrefillRow* t,const spark_i8::Keys* a,
                            const spark_i8::QueryTile* b,int count,int z,int* errors){
    int r=blockIdx.x,i=threadIdx.x,c=i/32,k=i%32;
    if(r<count){
        auto& tile=a[r/16];
        auto& frag=tile.a[c][(r%8)*4+(k%16)/4];
        int off=((r%16)/8+2*(k/16))*4+k%4;
        float v=reinterpret_cast<const signed char*>(&frag)[off]*tile.scale[c][r%16];
        if(v!=keys[r].x[i])atomicAdd(errors,1);
    }
    if(r<32*z){
        int q=r/32,h=r%32;
        auto& tile=b[q/4*16+h/2];
        auto& frag=tile.b[c/2][q%4][(h%2)*4+(k%16)/4];
        float s=reinterpret_cast<const float*>(&tile.scale[c/2][q%4])[2*(c%2)+h%2];
        float v=reinterpret_cast<const signed char*>(&frag)[(c%2)*8+(k/16)*4+k%4]*s;
        if(v!=t[q].indexQ[h][i])atomicAdd(errors,1);
    }
}

struct Case {
    int l,z,count;
    int ratio()const{return l<20?2:1;}
    int pos()const{return count*ratio()-z;}
    int src()const{return l<20?1:3;}
};

struct Fixture {
    cudaStream_t s;
    Arena rows{maxZ*sizeof(PrefillRow)},head{sizeof(Timeline)},bank{size_t(CTX)*sizeof(IndexKey)};
    Arena space{capacity},ref{referenceBytes},angles{32*4},error{4};
    PrefillRow* t=(PrefillRow*)rows.ptr;
    Timeline* kv=(Timeline*)head.ptr;
    IndexKey* keys=(IndexKey*)bank.ptr;
    float *x=(float*)ref.ptr,*y=(float*)space.ptr,*freq=(float*)angles.ptr;
    std::mt19937 rng{1214};
    std::normal_distribution<float> normal;
    static constexpr int width=32*128+32;
    std::vector<float> queries=std::vector<float>(maxZ*width);
    explicit Fixture(cudaStream_t stream):s(stream){
        Banks banks{};
        banks.indexKeys[1]=banks.indexKeys[3]=keys;
        check(cudaMemcpy(&kv->banks,&banks,sizeof(banks),cudaMemcpyHostToDevice));
        float f[32];
        for(int i=0;i<32;i++)f[i]=.01f/(i+1);
        check(cudaMemcpy(freq,f,sizeof(f),cudaMemcpyHostToDevice));
        for(auto& v:queries)v=normal(rng);
    }
    void makeKeys(int n,int ratio){
        constexpr int chunk=16384;
        std::vector<IndexKey> data(chunk);
        for(int i=0;i<n;i+=chunk){
            int len=std::min(n-i,chunk);
            // Reuse the last normal sample for the CTX tail, rotating at its actual position.
            if(i<maxCount)for(auto& k:data)for(auto& v:k.x)v=normal(rng);
            check(cudaMemcpyAsync(keys+i,data.data(),len*sizeof(IndexKey),cudaMemcpyHostToDevice,s));
            indexRound<<<dim3(1,len),128,0,s>>>(keys[i].x,freq,i*ratio,128,ratio);
            check(cudaStreamSynchronize(s));
        }
    }
    void candidates(Case c){
        if(c.l<=20||c.count<=threshold)return;
        int pitch=(c.count+7)/8;
        std::vector<Byte> mask(c.z*pitch);
        std::vector<int> ids(pitch);
        for(int j=0;j<c.z;j++){
            int n=(c.pos()+j+1)/c.ratio();
            if(n<=threshold)continue;
            int last=(n-1)/8;
            std::iota(ids.begin(),ids.begin()+last,0);
            std::shuffle(ids.begin(),ids.begin()+last,rng);
            auto p=mask.data()+j*pitch;
            p[last]=1;
            for(int i=0;i<KEEP_BLOCKS-1;i++)p[ids[i]]=1;
        }
        for(int i=0;i<c.z;){
            int slot=(c.pos()+i)%CHUNK,len=std::min(c.z-i,CHUNK-slot);
            check(cudaMemcpy2DAsync(kv->candidates[slot],CTX/8,mask.data()+i*pitch,pitch,pitch,len,
                                    cudaMemcpyHostToDevice,s));
            i+=len;
        }
        check(cudaStreamSynchronize(s));
    }

    void prepare(Case c){
        candidates(c);
        check(cudaMemcpy2DAsync(t->indexQ,sizeof(PrefillRow),queries.data(),width*4,width*4,c.z,
                                cudaMemcpyHostToDevice,s));
        indexRound<<<dim3(32,c.z),128,0,s>>>(t->indexQ[0],freq,c.pos(),stridePF);
        check(cudaStreamSynchronize(s));
    }
    float* scratch(Case c){return y+scratchOffset(c.l,c.count,c.z);}
    void reference(Case c){
        scoresTC<<<dim3((c.count+3)/4,c.z),128,0,s>>>(t,kv,c.src(),c.pos(),c.ratio(),c.l,x,c.count);
    }
    void ordered(Case c){
        launchScoresI8(t,kv,keys,c.src(),c.pos(),c.ratio(),c.l,c.z,c.count,y,c.count,scratch(c),s);
    }
    void unordered(Case c){
        spark_i8::launch<false>(t,kv,keys,c.pos(),c.ratio(),c.l,c.z,c.count,y,c.count,scratch(c),s);
    }
    void packed(Case c){
        auto a=(spark_i8::Keys*)scratch(c);
        auto b=(spark_i8::QueryTile*)(a+(c.count+15)/16);
        check(cudaMemsetAsync(error.ptr,0,4,s));
        unpackCheck<<<std::max(c.count,c.z*32),128,0,s>>>(keys,t,a,b,c.count,c.z,(int*)error.ptr);
        int errors;
        check(cudaMemcpyAsync(&errors,error.ptr,4,cudaMemcpyDeviceToHost,s));
        check(cudaStreamSynchronize(s));
        require(!errors,"pack round trip mismatch");
    }
    std::vector<int> select(Case c,const float* scores){
        check(cudaMemsetAsync(kv->selected,0xff,sizeof(kv->selected),s));
        indexSelect<<<c.z,512,0,s>>>(scores,0,nullptr,nullptr,c.count,c.pos(),c.ratio(),kv);
        std::vector<int> ids(c.z*TOP);
        for(int i=0;i<c.z;){
            int slot=(c.pos()+i)%CHUNK,len=std::min(c.z-i,CHUNK-slot);
            check(cudaMemcpyAsync(ids.data()+i*TOP,kv->selected[slot],len*TOP*sizeof(int),cudaMemcpyDeviceToHost,s));
            i+=len;
        }
        check(cudaStreamSynchronize(s));
        return ids;
    }
    std::vector<Byte> blocks(Case c,float* scores){
        int pitch=(c.count+7)/8;
        auto buf=scores+((size_t(c.z)*c.count+31)&~size_t(31));
        blocksTC<<<dim3((c.count+2047)/2048,c.z),256,0,s>>>(scores,buf,c.count,c.pos(),pitch);
        indexSelect<<<c.z,512,0,s>>>(buf,0,nullptr,kv->candidates[0],pitch,c.pos(),1,kv);
        std::vector<Byte> mask(c.z*pitch);
        for(int j=0;j<c.z;j++){
            int end=c.pos()+j+1;
            if(end<=threshold)continue;
            check(cudaMemcpyAsync(mask.data()+j*pitch,kv->candidates[(end-1)%CHUNK],(end+7)/8,cudaMemcpyDeviceToHost,s));
        }
        check(cudaStreamSynchronize(s));
        for(int j=0;j<c.z;j++){
            int end=c.pos()+j+1;
            if(end<=threshold)continue;
            auto p=mask.data()+j*pitch;
            require(p[(end-1)/8]&&std::count(p,p+pitch,Byte(1))==KEEP_BLOCKS,"wrong candidate set");
        }
        return mask;
    }
    void parity(Case c,const char* kind="normal"){
        prepare(c);
        size_t n=size_t(c.count)*c.z,used=scratchOffset(c.l,c.count,c.z)+indexI8Scratch(c.count,c.z);
        require(scratchOffset(c.l,c.count,c.z)*4<=referenceBytes&&(used+1)*4<=capacity,"case exceeds capacity");
        check(cudaMemsetAsync(x,0xff,n*4,s));
        check(cudaMemsetAsync(y,0xff,(used+1)*4,s));
        reference(c);
        ordered(c);
        check(cudaGetLastError());
        if(c.count>TOP&&c.z<=64)packed(c);
        unsigned guard;
        check(cudaMemcpyAsync(&guard,y+used,4,cudaMemcpyDeviceToHost,s));
        std::vector<float> a(n),b(n);
        check(cudaMemcpyAsync(a.data(),x,4*n,cudaMemcpyDeviceToHost,s));
        check(cudaMemcpyAsync(b.data(),y,4*n,cudaMemcpyDeviceToHost,s));
        check(cudaStreamSynchronize(s));
        require(guard==~0u,"scratch overrun");
        if(std::memcmp(a.data(),b.data(),4*n)){
            for(size_t i=0;i<n;i++)if(std::memcmp(&a[i],&b[i],4)){
                printf("l=%d count=%d z=%d q=%zu r=%zu reference=%a got=%a\n",c.l,c.count,c.z,
                       i/c.count,i%c.count,a[i],b[i]);
                throw std::runtime_error("score bits differ");
            }
        }
        if(c.l==20&&c.count>threshold){
            auto expected=blocks(c,x);
            require(expected==blocks(c,y),"layer 20 block selection mismatch");
        }
        auto id=select(c,x),got=select(c,y);
        size_t visible=0,hidden=0;
        int rowsChecked=0;
        for(int j=0;j<c.z;j++){
            int end=(c.pos()+j+1)/c.ratio();
            if(end<=TOP)continue;
            ++rowsChecked;
            visible+=end;
            for(int r=0;r<end;r++){
                float v=b[size_t(j)*c.count+r];
                if(v==-INFINITY)++hidden;
                else if(!std::isfinite(v))throw std::runtime_error("invalid score");
            }
            for(int k=0;k<TOP;k++){
                int i=j*TOP+k;
                if(id[i]!=got[i]||id[i]<0||id[i]>=end||(k&&id[i]<=id[i-1])){
                    printf("q=%d rank=%d reference=%d got=%d\n",j,k,id[i],got[i]);
                    throw std::runtime_error("indexSelect mismatch");
                }
            }
        }
        printf("%-8s l=%2d ratio=%d pos=%7d z=%3d count=%7d bits=%8zu hidden=%8zu selected=%3d x 512 PASS\n",
               kind,c.l,c.ratio(),c.pos(),c.z,c.count,visible,hidden,rowsChecked);
    }
    void edges(){
        constexpr int count=1031,z=13;
        std::vector<IndexKey> data(count);
        auto fill=[&](float* p,int pattern){
            for(int i=0;i<128;i++){
                int g=i/32,k=i%32;
                float v=normal(rng);
                switch(pattern%6){
                    case 0:v=0;break;
                    case 1:v=k==0?0x1p20f:v*0x1p-20f;break;
                    case 2:v=(k?std::tanh(v):4.f)*(g%2?0x1p10f:0x1p-10f);break;
                    case 3:v=0x1p-127f*(g%2?k%9-4:k%3-1);break;
                    case 4:if(g%2)v=0;break;
                }
                p[i]=v;
            }
        };
        for(int r=0;r<count;r++)fill(data[r].x,r);
        for(int j=0;j<z;j++)for(int h=0;h<32;h++)fill(queries.data()+j*width+128*h,j);
        check(cudaMemcpyAsync(keys,data.data(),count*sizeof(IndexKey),cudaMemcpyHostToDevice,s));
        indexRound<<<dim3(1,count),128,0,s>>>(keys->x,freq,0,128,1);
        check(cudaStreamSynchronize(s));
        parity({20,z,count},"edges");
        parity({24,z,32773},"edges");
        // A finite input can round up to infinity. Check its packed encoding
        // separately, without feeding infinite scores to the selector.
        data[0].x[0]=0x1.fffffep127f;
        check(cudaMemcpyAsync(keys,data.data(),sizeof(IndexKey),cudaMemcpyHostToDevice,s));
        indexRound<<<1,128,0,s>>>(keys->x,freq,0,128,1);
        ordered({20,z,count});
        packed({20,z,count});
        puts("overflow pack round trip PASS");
    }
    void bench(Case c){
        prepare(c);
        cudaEvent_t a,b;check(cudaEventCreate(&a));check(cudaEventCreate(&b));
        auto time=[&](auto f){
            f();check(cudaStreamSynchronize(s));
            float best=1e9f;
            for(int i=0;i<6;i++){
                check(cudaEventRecord(a,s));f();check(cudaEventRecord(b,s));
                check(cudaEventSynchronize(b));check(cudaGetLastError());
                float ms;check(cudaEventElapsedTime(&ms,a,b));best=std::min(ms,best);
            }
            return best;
        };
        bool mask=c.l>20&&c.count>threshold;
        float scalar=time([&]{reference(c);});
        float tiled=mask?0.f:time([&]{launchScoresTiled(t,kv,c.src(),c.pos(),c.ratio(),c.z,c.count,x,c.count,s);});
        float fast=time([&]{unordered(c);}),exact=time([&]{ordered(c);});
        printf("bench l=%d z=%3d count=%5d mask=%d scoresTC=%8.3f ",c.l,c.z,c.count,mask,scalar);
        if(mask)printf("tiled=     n/a ");else printf("tiled=%8.3f ",tiled);
        printf("unordered=%7.3f ordered=%7.3f ms order=%+5.1f%% speedup=%.2fx\n",
               fast,exact,100*(exact/fast-1),(mask?scalar:tiled)/exact);
        check(cudaEventDestroy(a));check(cudaEventDestroy(b));
    }
};
}

int main(int argc,char** argv)try{
    bool bench=argc==2&&!std::strcmp(argv[1],"--bench");
    cudaDeviceProp gpu{};check(cudaGetDeviceProperties(&gpu,0));
    printf("%s sm_%d%d SMs=%d fixture=%.1f MiB\n",gpu.name,gpu.major,gpu.minor,gpu.multiProcessorCount,
           double(deviceBytes)/MiB);
    testPlan();
    cudaStream_t s;check(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    Fixture f(s);
    f.makeKeys(maxCount,2);
    for(Case c:std::vector<Case>{{8,1,511},{8,3,513},{8,13,515},{8,64,14337},{8,512,32771},{8,37,75775}})
        f.parity(c);
    f.makeKeys(CTX,1);
    for(Case c:std::vector<Case>{{20,3,512},{20,1,513},{20,13,518},{20,512,14336},{24,13,16376},
        {24,3,16384},{24,64,16392},{24,1,16385},{20,13,32769},{20,37,16401},{24,13,32769},{24,37,32801},
        {24,512,32768},{20,512,75776},{24,512,75776},{24,1,CTX}})f.parity(c);
    if(bench){
        puts("Best of 6 after warmup, both INT8 times include key and query packing");
        for(int z:{13,512})for(int count:{14336,32768,75776})for(int l:{20,24})f.bench({l,z,count});
    }
    f.edges();
    check(cudaStreamDestroy(s));
    puts("PASS");
    return 0;
}catch(const std::exception& e){
    printf("FAIL %s\n",e.what());
    return 1;
}
