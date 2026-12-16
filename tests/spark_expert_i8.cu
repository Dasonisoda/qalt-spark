// Parity and timing of the batched INT8 tensor-core experts (TC_SPARK_INT8_EXPERTS=1)
// against the DP4A path that decode uses. Synthetic weights, no model needed.
//   nvcc -std=c++17 -O3 -arch=sm_121a -Isrc tests/spark_expert_i8.cu -lcublas -o build/spark_expert_i8
//   build/spark_expert_i8 [--bench]
#include <cstdlib>
#include <numeric>
#include <math_constants.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <memory>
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

namespace {
using namespace tc;
std::mt19937_64 rng(1214);

int blockBytes(int q){return q==19?50:q==29?56:q==16?66:q==17?74:q==18?98:82;}
// Random payload with a finite scale in the place each format keeps it.
Arena* matrix(int q,int count){
    size_t blocks=size_t(H)*D/256,bytes=blocks*blockBytes(q),pitch=(bytes+255)/256*256;
    std::vector<Byte> host(pitch*count);
    for(size_t i=0;i+8<=host.size();i+=8){auto v=rng();std::memcpy(&host[i],&v,8);}
    for(int c=0;c<count;c++)for(size_t b=0;b<blocks;b++){
        auto p=&host[pitch*c+b*blockBytes(q)];
        uint16_t d=uint16_t(0x1000+rng()%0x400); // about 2^-11
        if(q==29)for(int j=0;j<4;j++)p[49+2*j]=Byte((p[49+2*j]&15)|(((d>>(4*j))&15)<<4));
        else std::memcpy(p,&d,2);
    }
    auto out=new Arena(host.size());
    check(cudaMemcpy(out->ptr,host.data(),host.size(),cudaMemcpyHostToDevice));
    return out;
}
size_t pitch(int q){return (size_t(H)*D/256*blockBytes(q)+255)/256*256;}

struct Bench {
    cudaStream_t s;PrefillTimes times;std::unique_ptr<TensorPrefill> tp;
    Arena rows{size_t(CHUNK)*sizeof(Work)},maps{size_t(CHUNK)*K*sizeof(RowMap)};
    Work* w=(Work*)rows.ptr;
    Bench(){
        check(cudaStreamCreate(&s));tp=std::make_unique<TensorPrefill>(s,times);tp->int8Experts=true;
        std::normal_distribution<float> nd;
        std::vector<float> x(D);
        check(cudaMemset(rows.ptr,0,size_t(CHUNK)*sizeof(Work)));
        for(int i=0;i<CHUNK;i++){
            for(auto& v:x)v=nd(rng);
            // Outliers, an all-zero group and a near-zero row exercise the group scales.
            if(i%5==0)x[rng()%D]=40.f;
            if(i%7==0)std::fill_n(x.begin()+32*(rng()%(D/32)),32,0.f);
            if(i%101==0)for(auto& v:x)v*=1e-6f;
            check(cudaMemcpy(w[i].x,x.data(),D*4,cudaMemcpyHostToDevice));
        }
    }
    std::vector<float> parts(const std::vector<RowMap>& m,int first,int n){
        std::vector<float> out(size_t(n)*D);
        for(int j=0;j<n;j++)check(cudaMemcpy(&out[size_t(j)*D],w[m[first+j].pos].parts+m[first+j].slot*D,D*4,cudaMemcpyDeviceToHost));
        return out;
    }
};
int parity(Bench& b){
    int bad=0;
    const int types[][2]={{16,16},{17,17},{29,29},{29,16},{16,17},{18,18},{19,19},{22,22}};
    const std::vector<std::vector<int>> sets={{1,2,3,7,8,9},{15,16,17,31,32,33},{63,64,65,100,127,128},{129,255,256,257,600,1023},{2048,1,40,700,2048,5}};
    for(auto& q:types){
        std::unique_ptr<Arena> gate(matrix(q[0],2*3)),down(matrix(q[1],3));
        double worst=0,sum=0,err=0;size_t count=0;bool clean=true;
        for(auto& sizes:sets){
            std::vector<RowMap> map;std::vector<int> first;
            for(int e=0;e<int(sizes.size());e++){
                std::vector<uint16_t> pos(CHUNK);std::iota(pos.begin(),pos.end(),0);std::shuffle(pos.begin(),pos.end(),rng);
                std::sort(pos.begin(),pos.begin()+sizes[e]);first.push_back(int(map.size()));
                for(int j=0;j<sizes[e];j++)map.push_back({pos[j],uint16_t(e)});
            }
            check(cudaMemcpy(b.maps.ptr,map.data(),map.size()*sizeof(RowMap),cudaMemcpyHostToDevice));
            std::vector<std::vector<float>> ref,got;
            for(int mode=0;mode<2;mode++){
                constexpr float mark=12345.f;
                std::vector<float> fill(7*D,mark);
                for(int i=0;i<CHUNK;i++)check(cudaMemcpyAsync(b.w[i].parts,fill.data(),fill.size()*4,cudaMemcpyHostToDevice,b.s));
                if(mode)require(b.tp->beginExperts(q[0],q[1],CHUNK),"INT8 path refused");
                for(int e=0;e<int(sizes.size());e++){
                    const Byte* p[3]={gate->ptr+(e%3*2)*pitch(q[0]),gate->ptr+(e%3*2+1)*pitch(q[0]),down->ptr+e%3*pitch(q[1])};
                    auto m=(const RowMap*)b.maps.ptr+first[e];
                    if(mode)b.tp->queueExpert(p,m,sizes[e],b.w);
                    else b.tp->fusedExpert<16>(p,q[0],q[1],m,sizes[e],b.w);
                }
                if(mode)b.tp->flushExperts(b.w);
                check(cudaStreamSynchronize(b.s));check(cudaGetLastError());
                for(int e=0;e<int(sizes.size());e++)(mode?got:ref).push_back(b.parts(map,first[e],sizes[e]));
                if(mode){
                    // Cells that no expert owns must stay untouched.
                    std::vector<char> used(size_t(CHUNK)*7);for(auto& m:map)used[m.pos*7+m.slot]=1;
                    float v[2];
                    for(int i=0;i<CHUNK;i+=13)for(int k=0;k<7;k++)if(!used[i*7+k]){
                        check(cudaMemcpy(v,b.w[i].parts+k*D,4,cudaMemcpyDeviceToHost));
                        check(cudaMemcpy(v+1,b.w[i].parts+k*D+D-1,4,cudaMemcpyDeviceToHost));
                        clean&=v[0]==mark&&v[1]==mark;
                    }
                }
            }
            for(size_t e=0;e<ref.size();e++)for(size_t j=0;j<ref[e].size()/D;j++){
                double r2=0,d2=0;
                for(int i=0;i<D;i++){double x=ref[e][j*D+i],y=got[e][j*D+i];r2+=x*x;d2+=(x-y)*(x-y);clean&=std::isfinite(y);}
                worst=std::max(worst,std::sqrt(d2/std::max(r2,1e-30)));sum+=r2;err+=d2;++count;
            }
        }
        // Both paths share the activation rounding. They differ where FP32 noise moves a hidden value across .5.
        double rel=std::sqrt(err/sum);bool ok=clean&&rel<3e-4&&worst<5e-3;bad+=!ok;
        printf("gate %2d down %2d: %5zu rows  rel rms %.2e  worst row %.2e  %s\n",q[0],q[1],count,rel,worst,ok?"ok":clean?"MISMATCH":"MISMATCH (stray or non-finite)");fflush(stdout);
    }
    return bad;
}
void bench(Bench& b){
    cudaEvent_t e0,e1;check(cudaEventCreate(&e0));check(cudaEventCreate(&e1));
    auto time=[&](auto f){double best=1e9;for(int r=0;r<5;r++){check(cudaEventRecord(e0,b.s));f();check(cudaEventRecord(e1,b.s));check(cudaEventSynchronize(e1));check(cudaGetLastError());float ms;check(cudaEventElapsedTime(&ms,e0,e1));best=std::min(best,double(ms));}return best;};
    constexpr int E=24;
    std::vector<RowMap> map(size_t(CHUNK)*K);
    struct Format{int q;double share;};
    double total[4][3]{};
    const int cases[3][2]={{156,12288},{132,10240},{108,8192}};
    for(auto f:{Format{29,.5},Format{16,.363},Format{17,.137}}){
        std::unique_ptr<Arena> m(matrix(f.q,E*3));auto pt=pitch(f.q);
        auto weights=[&](int e,const Byte** p){for(int a=0;a<3;a++)p[a]=m->ptr+(e%E*3+a)*pt;};
        printf("type %d, us per expert\n    n      DP4A      FP16   INT8 x1   INT8 x4  INT8 x16\n",f.q);
        for(int n:{1,2,4,8,16,24,32,48,64,96,128,192,256,512,1024,2048}){
            for(int e=0;e<16;e++)for(int j=0;j<n;j++)if(size_t(e*n+j)<map.size())map[e*n+j]={uint16_t((e/K*n+j)%CHUNK),uint16_t(e%K)}; // no cell twice per batch
            check(cudaMemcpy(b.maps.ptr,map.data(),map.size()*sizeof(RowMap),cudaMemcpyHostToDevice));
            double us[5];const Byte* p[3];
            us[0]=n>256?0:time([&]{for(int e=0;e<4;e++){weights(e,p);if(n<=4)b.tp->fusedExpert<4>(p,f.q,f.q,(RowMap*)b.maps.ptr,n,b.w);else if(n<=8)b.tp->fusedExpert<8>(p,f.q,f.q,(RowMap*)b.maps.ptr,n,b.w);else b.tp->fusedExpert<16>(p,f.q,f.q,(RowMap*)b.maps.ptr,n,b.w);}})*250;
            us[1]=time([&]{for(int e=0;e<4;e++){weights(e,p);b.tp->expert<__half>(p,f.q,f.q,(RowMap*)b.maps.ptr,n,b.w);}})*250;
            int k=2;
            for(int group:{1,4,16}){
                if(n*group>int(map.size())){us[k++]=0;continue;}
                // The first repetition builds the token table. The best of the others excludes it.
                int built=0;
                us[k++]=time([&]{b.tp->beginExperts(f.q,f.q,CHUNK);if(built++)b.tp->tableRows=0;for(int e=0;e<16;e++){weights(e,p);b.tp->queueExpert(p,(RowMap*)b.maps.ptr+(e%group)*n,n,b.w);if(e%group==group-1)b.tp->flushExperts(b.w);}})*1000/16;
            }
            printf("%5d %9.1f %9.1f %9.1f %9.1f %9.1f\n",n,us[0],us[1],us[2],us[3],us[4]);fflush(stdout);
        }
        // One layer of a full chunk. Token counts follow the rank law fitted to the logged runs.
        for(int c=0;c<3;c++){
            int M=cases[c][0],left=cases[c][1];std::vector<double> z(M);std::vector<int> size(M);
            for(int i=0;i<M;i++)z[i]=std::pow(i+1,c==2?-1.:-.9);
            double norm=std::accumulate(z.begin(),z.end(),0.);
            for(int i=0;i<M;i++){size[i]=std::max(1,std::min({CHUNK,left,int(cases[c][1]*z[i]/norm+.5)}));left=std::max(0,left-size[i]);}
            std::shuffle(size.begin(),size.end(),rng);
            std::vector<int> first(M);int at=0;
            // Consecutive cells: no job and no batch writes one twice.
            for(int i=0;i<M;i++){first[i]=at;for(int j=0;j<size[i]&&at<int(map.size());j++,at++)map[at]={uint16_t(at%CHUNK),uint16_t(at/CHUNK)};}
            check(cudaMemcpy(b.maps.ptr,map.data(),map.size()*sizeof(RowMap),cudaMemcpyHostToDevice));
            const Byte* p[3];double ms[3];
            for(int mode=0;mode<2;mode++){
                b.tp->fusedLimit=mode?48:16;
                ms[mode]=time([&]{for(int i=0;i<M;i++){weights(i,p);b.tp->expert(p,f.q,f.q,(RowMap*)b.maps.ptr+first[i],size[i],b.w);}});
            }
            ms[2]=time([&]{b.tp->beginExperts(f.q,f.q,CHUNK);for(int i=0;i<M;i++){weights(i,p);b.tp->queueExpert(p,(RowMap*)b.maps.ptr+first[i],size[i],b.w);}b.tp->flushExperts(b.w);});
            printf("  layer with %d experts, %d token pairs: FP16/DP4A limit 16 %.1f ms, limit 48 %.1f ms, INT8 %.1f ms\n",M,at,ms[0],ms[1],ms[2]);fflush(stdout);
            for(int i=0;i<3;i++)total[c][i]+=f.share*ms[i];
        }
    }
    for(int c=0;c<3;c++)printf("format mix, %d experts: %.1f -> %.1f -> %.1f ms per layer\n",cases[c][0],total[c][0],total[c][1],total[c][2]);
}
}
int main(int argc,char** argv){
    try{
        Bench b;
        bool timing=argc>1&&!std::strcmp(argv[1],"--bench");
        int bad=timing?0:parity(b);
        if(timing)bench(b);
        else printf("%s\n",bad?"FAIL":"PASS");
        return bad!=0;
    }catch(const std::exception& e){fprintf(stderr,"ERROR %s\n",e.what());return 1;}
}
