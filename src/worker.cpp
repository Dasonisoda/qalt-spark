#include "worker.hpp"
#include <immintrin.h>
#include <windows.h>
#include <intrin.h>
#include <cstdint>
#include <condition_variable>
#include <thread>
#include <mutex>
#include <atomic>
#include <vector>
#include <exception>
#include <algorithm>
#include <stdexcept>
namespace {
#define __device__
#include "iq_tables.cuh"
#include "iq3s.cuh"
#undef __device__
constexpr int D=5120,H=2304;
using U8=unsigned char;
// Transpose 8 groups of 8 signed IQ values, so each AVX lane follows
// exactly one GPU lane's eight FMA operations in the same order.
inline __m128i pairOfCodes(const U8* b,int lane,int code){
    int a=b[lane]+((code&7)<<8), c=b[lane+1]+(((code>>3)&7)<<8);
    return _mm_set_epi64x(iq1s_grid[c],iq1s_grid[a]);
}
struct alignas(32) Inputs {__m256i q[D/32];float scale[D/32];__m256 val[D/256][4][8];};
inline unsigned u16(const U8* w){return w[0]+256u*w[1];}
inline float halfValue(unsigned h){return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h)));}
template<int Q> constexpr int blockBytes=Q==19?50:Q==29?56:Q==16?66:Q==17?74:Q==18?98:Q==21?110:82;
template<int Q> inline float row(const U8* w,const Inputs& x,int width){
    __m256 acc[4]={};
    for(int b=0;b<width/256;b++,w+=blockBytes<Q>){
        unsigned h=u16(w);
        if constexpr(Q==29)h=(w[49]>>4)|(w[51]&240)|((w[53]&240)<<4)|((w[55]&240)<<8);
        float d=halfValue(h);
        for(int g=0;g<4;g++){
            __m256 scale,delta,dot=_mm256_setzero_ps();
            __m128i ab,cd,ef,gh;
            if constexpr(Q==19){
                auto meta=w+34+4*g;
                int a=u16(meta),c=u16(meta+2);
                float f=d*(1+2*((a>>12)&7)),h=d*(1+2*((c>>12)&7));
                scale=_mm256_setr_ps(f,f,f,f,h,h,h,h);
                float u=(a&32768)?-0.125f:0.125f,v=(c&32768)?-0.125f:0.125f;
                delta=_mm256_setr_ps(u,u,u,u,v,v,v,v);
                auto codes=w+2+8*g;
                ab=pairOfCodes(codes,0,a);cd=pairOfCodes(codes,2,a>>6);
                ef=pairOfCodes(codes,4,c);gh=pairOfCodes(codes,6,c>>6);
            }else{
                alignas(32) float scales[8],deltas[8]{};
                alignas(16) uint64_t grid[8];
                for(int j=0;j<8;j++){
                    int i=8*g+j,k=i/4,s=i%4;
                    unsigned signs=0;
                    if constexpr(Q==29){
                        unsigned m=w[32+i/2]>>(4*(i%2));
                        grid[j]=iq1s_grid[w[i]+((m&7)<<8)];
                        scales[j]=d*(1+2*((u16(w+48+2*g)>>(3*(j/2)))&7));
                        deltas[j]=(m&8)?-.125f:.125f;
                    }else if constexpr(Q==22){
                        grid[j]=iq2s_grid[w[2+i]+(((w[66+k]>>(2*s))&3)<<8)];
                        signs=w[34+i];
                        scales[j]=d*(((w[74+k]>>(4*(s/2)))&15)+.5f)*.25f;
                    }else if constexpr(Q==21){
                        unsigned hi=w[66+k]>>(2*s);
                        grid[j]=iq3s_grid[w[2+2*i]+256*(hi&1)]|
                                (uint64_t(iq3s_grid[w[3+2*i]+256*((hi>>1)&1)])<<32);
                        signs=w[74+i];
                        scales[j]=d*(1+2*((w[106+k/2]>>(4*(k%2)))&15));
                    }else if constexpr(Q==17){
                        unsigned m=u16(w+2+2*i);
                        grid[j]=iq2xs_grid[m&511];signs=m>>9;
                        scales[j]=d*(((w[66+k]>>(4*(s/2)))&15)+.5f)*.25f;
                    }else{
                        auto p=Q==16?w+6+8*k:w+66+4*k;
                        unsigned m=u16(p)|(u16(p+2)<<16);
                        if constexpr(Q==16)grid[j]=iq2xxs_grid[w[2+8*k+s]];
                        else grid[j]=iq3xxs_grid[w[2+2*i]]|(uint64_t(iq3xxs_grid[w[3+2*i]])<<32);
                        signs=(m>>(7*s))&127;
                        scales[j]=d*((m>>28)+.5f)*(Q==16?.25f:.5f);
                    }
                    if constexpr(Q!=29){
                        if constexpr(Q!=22&&Q!=21)signs|=(__popcnt(signs)&1)<<7;
                        auto bits=_mm_and_si128(_mm_set1_epi8(char(signs)),_mm_cvtsi64_si128(0x8040201008040201ull));
                        // A zero bit gives +1, a set bit gives -1.
                        auto sign=_mm_blendv_epi8(_mm_set1_epi8(-1),_mm_set1_epi8(1),_mm_cmpeq_epi8(bits,_mm_setzero_si128()));
                        grid[j]=_mm_cvtsi128_si64(_mm_sign_epi8(_mm_cvtsi64_si128(grid[j]),sign));
                    }
                }
                scale=_mm256_load_ps(scales);delta=_mm256_load_ps(deltas);
                auto p=(const __m128i*)grid;
                ab=p[0];cd=p[1];ef=p[2];gh=p[3];
            }
            auto a0=_mm_unpacklo_epi8(ab,_mm_srli_si128(ab,8));
            auto a1=_mm_unpacklo_epi8(cd,_mm_srli_si128(cd,8));
            auto a2=_mm_unpacklo_epi8(ef,_mm_srli_si128(ef,8));
            auto a3=_mm_unpacklo_epi8(gh,_mm_srli_si128(gh,8));
            auto lo=_mm_unpacklo_epi16(a0,a1), hi=_mm_unpackhi_epi16(a0,a1);
            auto lo2=_mm_unpacklo_epi16(a2,a3),hi2=_mm_unpackhi_epi16(a2,a3);
            __m128i blocks[4]={_mm_unpacklo_epi32(lo,lo2),_mm_unpackhi_epi32(lo,lo2),
                _mm_unpacklo_epi32(hi,hi2),_mm_unpackhi_epi32(hi,hi2)};
            for(int j=0;j<4;j++){
                auto col=blocks[j];
                auto q0=_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(col));
                auto q1=_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(col,8)));
                dot=_mm256_fmadd_ps(_mm256_mul_ps(scale,_mm256_add_ps(q0,delta)),x.val[b][g][2*j],dot);
                dot=_mm256_fmadd_ps(_mm256_mul_ps(scale,_mm256_add_ps(q1,delta)),x.val[b][g][2*j+1],dot);
            }
            acc[g]=_mm256_add_ps(acc[g],dot);
        }
    }
    auto s=_mm256_add_ps(_mm256_add_ps(acc[0],acc[2]),_mm256_add_ps(acc[1],acc[3]));
    auto v=_mm_add_ps(_mm256_castps256_ps128(s),_mm256_extractf128_ps(s,1));
    v=_mm_add_ps(v,_mm_movehl_ps(v,v));
    return _mm_cvtss_f32(_mm_add_ss(v,_mm_shuffle_ps(v,v,0x55)));
}
void pack(Inputs& dst,const float* x,int n){
    for(int b=0;b<n/256;b++)for(int g=0;g<4;g++)for(int j=0;j<8;j++)
        dst.val[b][g][j]=_mm256_i32gather_ps(x+b*256+g*64+j,_mm256_setr_epi32(0,8,16,24,32,40,48,56),4);
}
#include "worker_int8.hpp"
struct Matrix {
    float (*dot)(const U8*,const Inputs&,int);
    int stride;
    void run(const U8* base,const Inputs& x,int n,float* y,int first,int end)const{
        for(int i=first;i<end;i++)y[i]=dot(base+i*(n/256)*stride,x,n);
    }
};
Matrix matrix(int type,bool integer=false){
    static const bool vnni=hasVnni();
    switch(type){
#define IQ(q) case q:return {integer?(vnni?packedRow<q,true>:packedRow<q,false>):row<q>,blockBytes<q>}
        IQ(16);IQ(17);IQ(18);IQ(19);IQ(22);IQ(29);
#undef IQ
        default:throw std::runtime_error("bad AVX2 quantization");
    }
}
}
bool HostWorker::vnni(){return hasVnni();}
void HostWorker::rows(int type,const U8* p,const float* x,int n,float* y,int count,bool integer){
    Inputs input;
    (integer?pack8:pack)(input,x,n);matrix(type,integer).run(p,input,n,y,0,count);
}
struct HostWorker::Pool {
    Job jobs[3];
    Inputs input[3];
    Activation activate;
    void* context;
    float* staging;
    std::exception_ptr failure;
    Matrix gate,down;
    int count=0;
    bool second=false;
    std::vector<std::thread> threads;
    std::condition_variable start,done;
    std::mutex mu;
    // Ticket high bits identify the phase. The low bits count unclaimed
    // rows. Completion waits only for threads that claimed a tile, so an
    // idle or descheduled worker cannot hold up the other cores.
    std::atomic<uint64_t> ticket{0};
    std::atomic<int> pending{0};
    unsigned generation=0;
    int left=0;
    bool integer;
    bool exiting=false;
    void publish(int rows){
        pending.store(rows,std::memory_order_relaxed);
        ticket.store((uint64_t(++generation)<<32)|unsigned(rows),std::memory_order_release);
        start.notify_all();
    }
    void stop(){
        {std::lock_guard<std::mutex> lock(mu);exiting=true;}
        start.notify_all();
        for(auto& t:threads)if(t.joinable())t.join();
    }
    void finish(){
        std::lock_guard<std::mutex> lock(mu);
        if(!second){
            try{
                if(integer){
                    for(int j=0;j<count;j++)for(int k=0;k<H;k++){
                        auto v=staging+2*j*H;
                        float a=std::min(10.f,v[k]),b=std::clamp(v[k+H],-10.f,10.f);
                        staging[j*H+k]=a*b/(1.f+expf(-a));
                    }
                }else activate(context,staging,count);
                for(int i=0;i<count;i++)(integer?pack8:pack)(input[i],staging+i*H,H);
                second=true;
                publish(count*D);
                return;
            }catch(...){failure=std::current_exception();}
        }
        left=0;
        done.notify_one();
    }
    void consume(){
        constexpr int tile=16;
        static_assert(D%tile==0&&H%tile==0);
        int spins=0;
        for(;;){
            auto work=ticket.load(std::memory_order_acquire);
            if(!unsigned(work)){
                if(spins>0){--spins;_mm_pause();continue;}
                std::unique_lock<std::mutex> lock(mu);
                start.wait(lock,[&]{return exiting||unsigned(ticket.load())!=0;});
                if(exiting)return;
                continue;
            }
            if(!ticket.compare_exchange_weak(work,work-tile,std::memory_order_acq_rel))continue;
            int k=int(unsigned(work))-tile;
            int width=second?D:H;
            int i=k/width,r=k%width;
            const auto& job=jobs[i];
            if(second)down.run(job.down,input[i],H,job.output,r,r+tile);
            else for(int j=r;j<r+tile;j++){
                int offset=j*(D/256)*gate.stride;
                staging[2*i*H+j]=gate.dot(job.gate+offset,input[i],D);
                staging[(2*i+1)*H+j]=gate.dot(job.up+offset,input[i],D);
            }
            spins=integer?3000:0;
            if(pending.fetch_sub(tile,std::memory_order_acq_rel)==tile)finish();
        }
    }
    Pool(Activation fn,void* ctx,float* data,bool mmq):activate(fn),context(ctx),staging(data),integer(mmq){
        try{for(int i=0;i<16;i++)threads.emplace_back([this,i]{
            if(integer){
                DWORD_PTR allowed,system;
                if(GetProcessAffinityMask(GetCurrentProcess(),&allowed,&system)&&(allowed&(DWORD_PTR(1)<<i)))
                    SetThreadAffinityMask(GetCurrentThread(),DWORD_PTR(1)<<i);
            }
            consume();
        });}catch(...){stop();throw;}
    }
    ~Pool(){stop();}
};
HostWorker::HostWorker(Activation fn,void* ctx,float* data,bool mmq):pool(std::make_unique<Pool>(fn,ctx,data,mmq)){}
HostWorker::~HostWorker()=default;
void HostWorker::begin(const Job* jobs,int n,int gateType,int downType){
    auto& p=*pool;
    {
        std::lock_guard<std::mutex> lock(p.mu);
        if(p.left||n<1||n>3)throw std::logic_error("invalid CPU batch");
        p.count=n;p.second=false;
        p.gate=matrix(gateType,p.integer);p.down=matrix(downType,p.integer);
        for(int i=0;i<n;i++){
            p.jobs[i]=jobs[i];(p.integer?pack8:pack)(p.input[i],jobs[i].x,D);
        }
        p.left=1;p.publish(n*H);
    }

}
void HostWorker::join(){
    auto& p=*pool;
    std::unique_lock<std::mutex> lock(p.mu);
    p.done.wait(lock,[&]{return !p.left;});
    if(p.failure)std::rethrow_exception(p.failure);
}
#include "qwen_cpu_moe.hpp"
