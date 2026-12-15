// Parity and benchmark for TC_SPARK_Q5 using the production kernels and
// synthetic Q5_K weights. Baseline is fastDense with the flag unset.
//   nvcc -std=c++17 -O3 -arch=sm_121a -Isrc tests/decode_q5.cu -o /tmp/decode_q5
//   /tmp/decode_q5            parity, then benchmark (20 repeats)
//   /tmp/decode_q5 30         same with 30 repeats; 0 runs parity only
#include <math_constants.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include "compute.cuh"
#include "platform.hpp"
namespace tc {
// Minimal declarations from core.cu, as in tests/prefill_index.cu.
inline void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
struct Arena {
    Byte* ptr=nullptr;
    Arena(size_t size){check(cudaMalloc(&ptr,size));}
    ~Arena(){cudaFree(ptr);}
    Arena(const Arena&)=delete;
    Arena& operator=(const Arena&)=delete;
};
struct Item {
    const Byte* p[3]{};
    int size=0;
    uint16_t pos[B]{};Byte slot[B]{};
};
struct Group {Item items[U];};
struct Q81 { int q[8];__half2 ds; };
static_assert(sizeof(Q81)==36);
struct alignas(16) Work {
    Q81 qx[D/32],qh[(K+1)*H/32];
    float in[D],norm[D],x[D],bias[N],score[N],hidden[7*H],parts[7*D],sum[D];
    Route route;
    unsigned tickets;
};
#include "mmq.cuh"
}
using namespace tc;
namespace {
constexpr int pitch=131072; // floats between rows, covers the largest vector
constexpr int variants=3;
const char* names[variants]={"baseline","spark unroll 1","spark unroll 2"};
double tokenMs[variants]{};
float halfValue(unsigned h){__half_raw r;r.x=(unsigned short)h;return float(__half(r));}
unsigned word(const void* p){unsigned short h;std::memcpy(&h,p,2);return h;}
// Scalar GGML layout with the intended rounding order. Tells which side moved
// if the two kernels ever disagree.
float cpuRow(const Byte* w,const Q81* x,int n,int row,bool sliced){
    float lanes[32]{};
    if(sliced)x+=row/1024*128;
    for(int b=0;b<n/256;b++){
        auto t=w+(size_t(row)*(n/256)+b)*176;
        for(int l=0;l<32;l++){
            int g=l/4,v=0;
            int mult=g<4?t[4+g]&63:(t[8+g]&15)|((t[g]>>6)<<4);
            int shift=g<4?t[8+g]&63:(t[8+g]>>4)|((t[4+g]>>6)<<4);
            auto& rec=x[8*b+g];
            auto act=reinterpret_cast<const signed char*>(rec.q);
            auto ds=reinterpret_cast<const Byte*>(&rec.ds);
            for(int i=0;i<8;i++){
                int j=l*8+i;
                int q=((t[48+j/64*32+j%32]>>(4*(j/32%2)))&15)|(((t[16+j%32]>>(j/32))&1)<<4);
                v+=q*act[j%32];
            }
            float scale=halfValue(word(t))*float(mult),bias=-halfValue(word(t+2))*float(shift);
            float a=scale*halfValue(word(ds)),z=l%4?0.f:bias*halfValue(word(ds+2));
            float term=std::fmaf(a,float(v),z);
            lanes[l]=lanes[l]+term;
        }
    }
    for(int d=16;d;d/=2)for(int l=0;l<d;l++)lanes[l]=lanes[l]+lanes[l+d];
    return lanes[0];
}
template<int N,bool sliced>
void launch(int variant,const Byte* w,const float* x,float* y,int m,int count,Q81* tmp){
    if(variant==0)fastDense(w,x,y,N,m,sliced?113:13,count,pitch,tmp,nullptr);
    else if(variant==1)sparkRows<N,sliced,1>(w,x,y,m,count,pitch,tmp,nullptr);
    else sparkRows<N,sliced,2>(w,x,y,m,count,pitch,tmp,nullptr);
}
template<int N,bool sliced=false>
void run(int m,int repeats,int perToken){
    constexpr int input=sliced?32768:N;
    const size_t bytes=size_t(m)*(N/256)*176,step=(bytes+4095)&~size_t(4095);
    // Production never rereads a matrix before touching the other layers.
    const int copies=int(std::max<size_t>(1,(size_t(256)<<20)/step));
    std::mt19937_64 rng(1214+N);
    std::vector<uint64_t> raw(bytes/8);
    for(auto& v:raw)v=rng();
    auto host=reinterpret_cast<Byte*>(raw.data());
    for(size_t i=0;i<bytes;i+=176)for(int j=0;j<2;j++){
        // Finite signed scales near 2^-10. Some blocks are zero.
        unsigned short h=(unsigned short)(i%(176*97)?0x1400|(word(host+i+2*j)&0x83ff):0);
        std::memcpy(host+i+2*j,&h,2);
    }
    std::vector<float> in(size_t(B)*pitch);
    std::normal_distribution<float> normal;
    for(int k=0;k<B;k++)for(int j=0;j<input;j++){
        float v=normal(rng);
        if(j/32%61==7)v=0;       // zero-scale activation groups
        if(j%1777==5)v*=40;      // outliers
        in[size_t(k)*pitch+j]=v;
    }
    Arena weights(step*copies),x(in.size()*4),y(in.size()*4);
    Arena old(sizeof(Q81)*B*1024),fresh(sizeof(Q81)*B*1024);
    for(int i=0;i<copies;i++)check(cudaMemcpy(weights.ptr+i*step,host,bytes,cudaMemcpyHostToDevice));
    check(cudaMemcpy(x.ptr,in.data(),in.size()*4,cudaMemcpyHostToDevice));
    auto xp=(const float*)x.ptr;auto yp=(float*)y.ptr;
    printf("\n%d x %d%s  %.1f MB x %d copies\n",N,m,sliced?" sliced":"",bytes/1e6,copies);

    // Quantized activations must hold identical bytes in both layouts.
    const int groups=input/32;
    std::vector<Q81> q(size_t(B)*groups);
    std::vector<Byte> flat(q.size()*sizeof(Q81));
    auto fq=(signed char*)fresh.ptr;
    quantRows<<<dim3(input/256,B),256>>>(xp,(Q81*)old.ptr,input,pitch);
    sparkQuant<<<dim3(input/256,B),256>>>(xp,fq,(__half2*)(fq+size_t(B)*input),input,pitch);
    check(cudaGetLastError());
    check(cudaMemcpy(q.data(),old.ptr,flat.size(),cudaMemcpyDeviceToHost));
    check(cudaMemcpy(flat.data(),fresh.ptr,flat.size(),cudaMemcpyDeviceToHost));
    for(size_t i=0;i<q.size();i++)
        require(!std::memcmp(q[i].q,&flat[i*32],32)&&!std::memcmp(&q[i].ds,&flat[q.size()*32+i*4],4),
                "activation quantization mismatch");

    std::vector<float> ref(in.size()),got(in.size());
    auto collect=[&](std::vector<float>& dst,int count,auto call){
        check(cudaMemset(y.ptr,0xA5,in.size()*4)); // exposes missing and stray writes
        call(count);
        check(cudaGetLastError());
        check(cudaMemcpy(dst.data(),y.ptr,in.size()*4,cudaMemcpyDeviceToHost));
    };
    for(int count:{1,2,3,5,8}){
        collect(ref,count,[&](int c){launch<N,sliced>(0,weights.ptr,xp,yp,m,c,(Q81*)old.ptr);});
        int oracle=0,checked=0;
        for(int k=0;k<count;k++)for(int r=0;r<m;r+=std::max(1,m/61)){
            float v=cpuRow(host,&q[size_t(k)*groups],N,r,sliced);
            oracle+=std::memcmp(&v,&ref[size_t(k)*pitch+r],4)!=0;checked++;
        }
        if(oracle)printf("  NOTE rows=%d: baseline differs from the scalar FMA order in %d/%d samples\n",count,oracle,checked);
        for(int variant=1;variant<=variants;variant++){
            // The last pass goes through the production shape dispatch.
            collect(got,count,[&](int c){
                if(variant<variants)launch<N,sliced>(variant,weights.ptr,xp,yp,m,c,(Q81*)fresh.ptr);
                else require(sparkDense(weights.ptr,xp,yp,N,m,sliced?113:13,c,pitch,(Q81*)fresh.ptr,nullptr),"shape not dispatched");
            });
            size_t bad=0,first=0;
            for(size_t i=0;i<ref.size();i++)if(std::memcmp(&ref[i],&got[i],4)&&!bad++)first=i;
            if(bad){
                int k=int(first/pitch),r=int(first%pitch);
                printf("  FAIL %s rows=%d: %zu values, first k=%d row=%d baseline=%a got=%a",
                       variant<variants?names[variant]:"dispatch",count,bad,k,r,ref[first],got[first]);
                if(k<count&&r<m)printf(" scalar=%a",cpuRow(host,&q[size_t(k)*groups],N,r,sliced));
                puts("");
                throw std::runtime_error("decode parity mismatch");
            }
        }
    }
    puts("  parity rows=1,2,3,5,8 bit-exact PASS");
    if(!repeats)return;

    cudaEvent_t a,b;check(cudaEventCreate(&a));check(cudaEventCreate(&b));
    for(int count:{1,2}){
        std::vector<double> times[variants];
        const int inner=std::max(2,copies);
        for(int i=-5;i<repeats;i++)for(int j=0;j<variants;j++){
            int variant=(i+5+j)%variants; // rotate order against clock drift
            check(cudaEventRecord(a));
            for(int c=0;c<inner;c++)
                launch<N,sliced>(variant,weights.ptr+(c%copies)*step,xp,yp,m,count,(Q81*)old.ptr);
            check(cudaEventRecord(b));check(cudaEventSynchronize(b));
            float ms;check(cudaEventElapsedTime(&ms,a,b));
            if(i>=0)times[variant].push_back(ms/inner);
        }
        check(cudaGetLastError());
        double base=0;
        for(int v=0;v<variants;v++){
            auto& t=times[v];std::sort(t.begin(),t.end());
            double mid=t[t.size()/2];
            if(!v)base=mid;
            if(count==1)tokenMs[v]+=mid*perToken;
            printf("  rows=%d %-14s median %.4f ms  min %.4f  %6.1f GB/s weights  %.3fx\n",
                   count,names[v],mid,t[0],bytes/mid/1e6,base/mid);
        }
    }
    check(cudaEventDestroy(a));check(cudaEventDestroy(b));
}
}
int main(int argc,char** argv){
    try{
        unsetenv("TC_SPARK_Q5"); // fastDense latches this on first use
        int repeats=argc>1?std::max(0,std::atoi(argv[1])):20;
        cudaDeviceProp info{};check(cudaGetDeviceProperties(&info,0));
        printf("%s sm_%d%d, %d repeats after 5 warmups, quantization included\n",info.name,info.major,info.minor,repeats);
        run<1280>(32768,repeats,L);
        run<4096,true>(8192,repeats,L);
        run<8192>(5120,repeats,L);
        run<5120>(129280,repeats,1);
        run<6144>(25600,0,0); // Engram shape, parity only
        if(repeats){
            printf("\nQ5_K dense per token, 40 layers plus head:");
            for(int v=0;v<variants;v++)printf("  %s %.3f ms",names[v],tokenMs[v]);
            puts("");
        }
        puts("PASS");
    }catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
}
