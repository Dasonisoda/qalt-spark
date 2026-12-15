#pragma once
// Included by worker.cpp (/O2 /arch:AVX2 on Windows x64; NEON on AArch64;
// portable scalar elsewhere). Reuse QALT's transposed IQ dot products.
// Only approximate policies may use the host SiLU and sum.
#include <cmath>
struct QwenCpuMoe::Pool {
    static constexpr int dim=2560,hidden=640,tile=32;
    Matrix gate{};
    const Job* jobs=nullptr;
    int downType=0;
    Inputs x[8];
    float acts[80][hidden],out[80][dim];
    std::vector<std::thread> threads;
    std::mutex lock;
    std::condition_variable ready,done;
    unsigned generation=0;
    int active=0;
    bool stop=false,down=false;
    std::atomic<int> next{0};

    // type 42: 18-byte block per 64 weights, 2-bit codes, w = code-1.
    // type 20: IQ4_NL, 18-byte block per 32 weights, 4-bit codebook index.
    // Lane t of the 8-wide accumulator follows the same FMA order everywhere.
    static constexpr signed char iq4nl[16]={-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
#if defined(QALT_X86)
    static float projectDown(const U8* p,const float* input,int type){
        const __m128i lut=_mm_setr_epi8(-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113);
        __m256 acc=_mm256_setzero_ps();
        for(int i=0;i<hidden;i+=8){
            int step=type==42?64:32;
            auto block=p+18*(i/step);
            __m256i v;
            if(type==42){
                auto q=_mm256_set1_epi32(u16(block+2+i%64/4));
                auto bits=_mm256_srlv_epi32(q,_mm256_setr_epi32(0,2,4,6,8,10,12,14));
                v=_mm256_sub_epi32(_mm256_and_si256(bits,_mm256_set1_epi32(3)),_mm256_set1_epi32(1));
            }else{
                auto q=_mm_loadl_epi64((const __m128i*)(block+2+i%16));
                if(i%32>=16)q=_mm_srli_epi16(q,4);
                v=_mm256_cvtepi8_epi32(_mm_shuffle_epi8(lut,_mm_and_si128(q,_mm_set1_epi8(15))));
            }
            auto y=_mm256_mul_ps(_mm256_cvtepi32_ps(v),_mm256_set1_ps(halfValue(u16(block))));
            acc=_mm256_fmadd_ps(y,_mm256_loadu_ps(input+i),acc);
        }
        auto a=_mm_add_ps(_mm256_castps256_ps128(acc),_mm256_extractf128_ps(acc,1));
        a=_mm_add_ps(a,_mm_movehl_ps(a,a));
        return _mm_cvtss_f32(_mm_add_ss(a,_mm_shuffle_ps(a,a,0x55)));
    }
#elif defined(QALT_NEON)
    static float projectDown(const U8* p,const float* input,int type){
        const int8x16_t lut=vld1q_s8(iq4nl);
        const int32x4_t shiftLo={0,-2,-4,-6},shiftHi={-8,-10,-12,-14};
        float32x4_t accl=vdupq_n_f32(0.f),acch=vdupq_n_f32(0.f);
        for(int i=0;i<hidden;i+=8){
            int step=type==42?64:32;
            auto block=p+18*(i/step);
            int32x4_t vl,vh;
            if(type==42){
                uint32x4_t q=vdupq_n_u32(u16(block+2+i%64/4)),three=vdupq_n_u32(3);
                vl=vsubq_s32(vreinterpretq_s32_u32(vandq_u32(vshlq_u32(q,shiftLo),three)),vdupq_n_s32(1));
                vh=vsubq_s32(vreinterpretq_s32_u32(vandq_u32(vshlq_u32(q,shiftHi),three)),vdupq_n_s32(1));
            }else{
                uint8x8_t q=vld1_u8(block+2+i%16);
                q=i%32>=16?vshr_n_u8(q,4):vand_u8(q,vdup_n_u8(15));
                int16x8_t w16=vmovl_s8(vqtbl1_s8(lut,q));
                vl=vmovl_s16(vget_low_s16(w16));vh=vmovl_high_s16(w16);
            }
            float32x4_t d=vdupq_n_f32(halfValue(u16(block)));
            accl=vfmaq_f32(accl,vmulq_f32(vcvtq_f32_s32(vl),d),vld1q_f32(input+i));
            acch=vfmaq_f32(acch,vmulq_f32(vcvtq_f32_s32(vh),d),vld1q_f32(input+i+4));
        }
        float32x4_t a=vaddq_f32(accl,acch);
        float32x2_t s=vadd_f32(vget_low_f32(a),vget_high_f32(a));
        return vget_lane_f32(s,0)+vget_lane_f32(s,1);
    }
#else
    static float projectDown(const U8* p,const float* input,int type){
        float acc[8]={};
        for(int i=0;i<hidden;i+=8){
            int step=type==42?64:32;
            auto block=p+18*(i/step);
            float d=halfValue(u16(block));
            unsigned bits=type==42?u16(block+2+i%64/4):0;
            for(int t=0;t<8;t++){
                int v;
                if(type==42)v=int((bits>>(2*t))&3)-1;
                else{
                    unsigned q=block[2+i%16+t];
                    v=iq4nl[(i%32>=16?q>>4:q)&15];
                }
                acc[t]=std::fma(float(v)*d,input[i+t],acc[t]);
            }
        }
        float a[4];
        for(int t=0;t<4;t++)a[t]=acc[t]+acc[t+4];
        return (a[0]+a[2])+(a[1]+a[3]);
    }
#endif
    void work(){
        unsigned observed=0;
        std::unique_lock<std::mutex> guard(lock);
        for(;;){
            ready.wait(guard,[&]{return stop||observed!=generation;});
            if(stop)return;
            observed=generation;
            guard.unlock();
            int width=down?dim:hidden;
            for(int end;(end=next.fetch_sub(tile))>0;){
                int start=end-tile,j=start/width;
                auto& job=jobs[j];
                for(int i=start%width;i<start%width+tile;i++){
                    if(down)out[j][i]=projectDown(job.down+i*(downType==42?180:360),acts[j],downType);
                    else{
                        int offset=i*(dim/256)*gate.stride;
                        float g=gate.dot(job.gate+offset,x[job.row],dim);
                        float u=gate.dot(job.up+offset,x[job.row],dim);
                        acts[j][i]=g/(1+expf(-g))*u;
                    }
                }
            }
            guard.lock();
            if(!--active)done.notify_one();
        }
    }
    void phase(int n,bool second){
        std::unique_lock<std::mutex> guard(lock);
        next=n*(second?dim:hidden);
        active=int(threads.size());
        down=second;
        ++generation;
        ready.notify_all();
        done.wait(guard,[&]{return active==0;});
    }
    void shutdown(){
        {std::lock_guard<std::mutex> guard(lock);stop=true;}
        ready.notify_all();
        for(auto& t:threads)t.join();
    }
    Pool(){
        try{
            for(unsigned i=0;i<std::clamp(std::thread::hardware_concurrency(),1u,16u);i++)
                threads.emplace_back([this]{work();});
        }catch(...){shutdown();throw;}
    }
    ~Pool(){shutdown();}
};
QwenCpuMoe::QwenCpuMoe():pool(std::make_unique<Pool>()){}
QwenCpuMoe::~QwenCpuMoe()=default;
void QwenCpuMoe::compute(const Job* jobs,int n,int gt,int dt,float* sum,int rows){
    auto& p=*pool;
    if(n<0||n>80||rows<1||rows>8||(dt!=42&&dt!=20))throw std::logic_error("bad CPU expert shape");
    std::fill_n(sum,rows*Pool::dim,0.f);
    if(!n)return;
    p.jobs=jobs;p.downType=dt;
    p.gate=gt==21?Matrix{row<21>,110}:matrix(gt);
    bool packed[8]{};
    for(int i=0;i<n;i++){
        int r=jobs[i].row;
        if(!packed[r])pack(p.x[r],jobs[i].x,Pool::dim);
        packed[r]=true;
    }
    p.phase(n,false);
    p.phase(n,true);
    for(int j=0;j<n;j++){
        auto y=sum+jobs[j].row*Pool::dim;
#if defined(QALT_X86)
        auto a=_mm256_set1_ps(jobs[j].weight);
        for(int i=0;i<Pool::dim;i+=8)
            _mm256_storeu_ps(y+i,_mm256_fmadd_ps(a,_mm256_loadu_ps(p.out[j]+i),_mm256_loadu_ps(y+i)));
#elif defined(QALT_NEON)
        auto a=vdupq_n_f32(jobs[j].weight);
        for(int i=0;i<Pool::dim;i+=4)
            vst1q_f32(y+i,vfmaq_f32(vld1q_f32(y+i),a,vld1q_f32(p.out[j]+i)));
#else
        float a=jobs[j].weight;
        for(int i=0;i<Pool::dim;i++)y[i]=std::fma(a,p.out[j][i],y[i]);
#endif
    }
}
