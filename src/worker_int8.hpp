#pragma once
// The integer path keeps the transposed FP32 reference available.
// x86: the unsigned operand for VPDPBUSD is abs(weight). Moving the sign to
// the activation is safe because the Q8 values are clamped to [-127,127].
// AArch64: SDOT / SMULL are signed x signed, so weights are used directly;
// the integer dot products are identical to the x86 ones.
// hasVnni() reports the int8 dot instruction actually compiled into
// packedRow<Q,true>: AVX-VNNI on x86, SDOT (__ARM_FEATURE_DOTPROD) on ARM.
struct SignedGrid {
    uint64_t mask[256]{};
    SignedGrid(){
        for(int i=0;i<256;i++)for(int j=0;j<8;j++)
            if((i>>j)&1)mask[i]|=uint64_t(255)<<(8*j);
    }
    uint64_t apply(uint64_t v,unsigned signs)const{
        auto m=mask[signs];
        // All IQ2 / IQ3 codebook entries are strictly positive.
        return (v^m)+(m&0x0101010101010101ull);
    }
};
const SignedGrid gridSign;
#if defined(QALT_X86)
#if defined(_MSC_VER) || defined(__AVXVNNI__)
#define QALT_AVXVNNI 1
#endif
bool hasVnni(){
#if !defined(QALT_AVXVNNI)
    return false;   // Not compiled with AVX-VNNI: packedRow<Q,true> uses maddubs.
#elif defined(_MSC_VER)
    int regs[4];__cpuidex(regs,7,1);return (regs[0]&16)!=0;
#else
    unsigned a,b,c,d;return __get_cpuid_count(7,1,&a,&b,&c,&d)&&(a&16);
#endif
}
template<int Q,bool VNNI>
float packedRow(const U8* w,const Inputs& x,int width){
    __m256 sums=_mm256_setzero_ps();
    for(int b=0;b<width/256;b++,w+=blockBytes<Q>){
        unsigned h=u16(w);
        if constexpr(Q==29)h=(w[49]>>4)|(w[51]&240)|((w[53]&240)<<4)|((w[55]&240)<<8);
        float d=halfValue(h);
        for(int g=0;g<8;g++){
            alignas(32) uint64_t table[4];
            alignas(16) float scales[4];
            for(int s=0;s<4;s++){
                int i=4*g+s;
                unsigned signs=0;
                uint64_t v;
                float scale;
                if constexpr(Q==29||Q==19){
                    auto bits=Q==19?u16(w+34+2*g):u16(w+48+2*(g/2));
                    unsigned m=Q==19?bits>>(s*3):w[32+i/2]>>(4*(s%2));
                    int delta=(Q==19?bits&32768:m&8)?-1:1;
                    v=iq1s_grid[w[(Q==19?2:0)+i]+((m&7)<<8)];
                    auto t=_mm_cvtsi64_si128(v);
                    t=_mm_add_epi8(_mm_and_si128(_mm_slli_epi16(t,3),_mm_set1_epi8(-8)),_mm_set1_epi8(char(delta)));
                    v=_mm_cvtsi128_si64(t);
                    int shift=Q==19?12:3*((i/2)%4);
                    scale=d*(1+2*((bits>>shift)&7))*.125f;
                }else if constexpr(Q==22){
                    v=iq2s_grid[w[2+i]+(((w[66+g]>>(2*s))&3)<<8)];
                    signs=w[34+i];
                    scale=d*(((w[74+g]>>(4*(s/2)))&15)+.5f)*.25f;
                }else if constexpr(Q==17){
                    unsigned m=u16(w+2+2*i);
                    v=iq2xs_grid[m&511];signs=m>>9;
                    scale=d*(((w[66+g]>>(4*(s/2)))&15)+.5f)*.25f;
                }else{
                    auto p=Q==16?w+6+8*g:w+66+4*g;
                    unsigned m=u16(p)|(u16(p+2)<<16);
                    if constexpr(Q==16)v=iq2xxs_grid[w[2+8*g+s]];
                    else v=iq3xxs_grid[w[2+2*i]]|(uint64_t(iq3xxs_grid[w[3+2*i]])<<32);
                    signs=(m>>(7*s))&127;
                    scale=d*((m>>28)+.5f)*(Q==16?.25f:.5f);
                }
                if constexpr(Q==16||Q==17||Q==18)signs|=parity(signs)<<7;
                if constexpr(Q!=19&&Q!=29)v=gridSign.apply(v,signs);
                table[s]=v;
                scales[s]=scale;
            }
            auto weights=_mm256_load_si256((const __m256i*)table);
            auto a=_mm256_abs_epi8(weights),z=_mm256_sign_epi8(x.q[8*b+g],weights);
            __m256i r;
#if defined(QALT_AVXVNNI)
            if constexpr(VNNI)r=_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(),a,z);
            else
#endif
            r=_mm256_madd_epi16(_mm256_maddubs_epi16(a,z),_mm256_set1_epi16(1));
            auto sc=_mm256_permutevar8x32_ps(_mm256_broadcast_ps((const __m128*)scales),
                _mm256_setr_epi32(0,0,1,1,2,2,3,3));
            sums=_mm256_fmadd_ps(_mm256_mul_ps(sc,_mm256_set1_ps(x.scale[8*b+g])),_mm256_cvtepi32_ps(r),sums);
        }
    }
    auto a=_mm_add_ps(_mm256_castps256_ps128(sums),_mm256_extractf128_ps(sums,1));
    a=_mm_add_ps(a,_mm_movehl_ps(a,a));
    return _mm_cvtss_f32(_mm_add_ss(a,_mm_shuffle_ps(a,a,0x55)));
}
void pack8(Inputs& dst,const float* x,int n){
    for(int b=0;b<n/32;b++,x+=32){
        auto peak=_mm256_setzero_ps();
        for(int i=0;i<4;i++)
            peak=_mm256_max_ps(peak,_mm256_andnot_ps(_mm256_set1_ps(-0.f),_mm256_loadu_ps(x+i*8)));
        auto a=_mm_max_ps(_mm256_castps256_ps128(peak),_mm256_extractf128_ps(peak,1));
        a=_mm_max_ps(a,_mm_movehl_ps(a,a));
        float f=_mm_cvtss_f32(_mm_max_ss(a,_mm_shuffle_ps(a,a,0x55)))/127.f;
        dst.scale[b]=halfValue(_mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(f),0)));
        __m256i q[4];
        for(int j=0;j<4;j++)q[j]=_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x+j*8),_mm256_set1_ps(f?1.f/f:0)));
        auto packed=_mm256_packs_epi16(_mm256_packs_epi32(q[0],q[1]),_mm256_packs_epi32(q[2],q[3]));
        dst.q[b]=_mm256_permutevar8x32_epi32(packed,_mm256_setr_epi32(0,4,1,5,2,6,3,7));
    }
}
#else
// ------------------------------------------------- AArch64 NEON / portable
bool hasVnni(){
#if defined(QALT_NEON) && defined(__ARM_FEATURE_DOTPROD)
    return true;
#else
    return false;
#endif
}
// IQ1 codebook bytes are -1/0/+1; the int8 weight is 8*q + delta (|w| <= 9),
// the same wrap-around byte arithmetic as the x86 shift/mask/add sequence.
inline uint64_t iq1Weights(uint64_t v,int delta){
    uint64_t r=0;
    for(int e=0;e<8;e++){
        int q=int8_t(uint8_t(v>>(8*e)));
        r|=uint64_t(uint8_t(int8_t(q*8+delta)))<<(8*e);
    }
    return r;
}
// Decode the four signed 8-weight chunks and scales of 32-block g.
template<int Q> inline void packedGroup(const U8* w,float d,int g,uint64_t table[4],float scales[4]){
    for(int s=0;s<4;s++){
        int i=4*g+s;
        unsigned signs=0;
        uint64_t v;
        float scale;
        if constexpr(Q==29||Q==19){
            auto bits=Q==19?u16(w+34+2*g):u16(w+48+2*(g/2));
            unsigned m=Q==19?bits>>(s*3):w[32+i/2]>>(4*(s%2));
            int delta=(Q==19?bits&32768:m&8)?-1:1;
            v=iq1Weights(iq1s_grid[w[(Q==19?2:0)+i]+((m&7)<<8)],delta);
            int shift=Q==19?12:3*((i/2)%4);
            scale=d*(1+2*((bits>>shift)&7))*.125f;
        }else if constexpr(Q==22){
            v=iq2s_grid[w[2+i]+(((w[66+g]>>(2*s))&3)<<8)];
            signs=w[34+i];
            scale=d*(((w[74+g]>>(4*(s/2)))&15)+.5f)*.25f;
        }else if constexpr(Q==17){
            unsigned m=u16(w+2+2*i);
            v=iq2xs_grid[m&511];signs=m>>9;
            scale=d*(((w[66+g]>>(4*(s/2)))&15)+.5f)*.25f;
        }else{
            auto p=Q==16?w+6+8*g:w+66+4*g;
            unsigned m=u16(p)|(u16(p+2)<<16);
            if constexpr(Q==16)v=iq2xxs_grid[w[2+8*g+s]];
            else v=iq3xxs_grid[w[2+2*i]]|(uint64_t(iq3xxs_grid[w[3+2*i]])<<32);
            signs=(m>>(7*s))&127;
            scale=d*((m>>28)+.5f)*(Q==16?.25f:.5f);
        }
        if constexpr(Q==16||Q==17||Q==18)signs|=parity(signs)<<7;
        if constexpr(Q!=19&&Q!=29)v=gridSign.apply(v,signs);
        table[s]=v;
        scales[s]=scale;
    }
}
#if defined(QALT_NEON)
// Four int32 lanes, lane k = sum of bytes 4k..4k+3 of w*x (exact integers).
template<bool DOT> inline int32x4_t dot4(int8x16_t w,int8x16_t x){
#if defined(__ARM_FEATURE_DOTPROD)
    if constexpr(DOT)return vdotq_s32(vdupq_n_s32(0),w,x);
#endif
    int16x8_t lo=vmull_s8(vget_low_s8(w),vget_low_s8(x)),hi=vmull_high_s8(w,x);
    return vpaddq_s32(vpaddlq_s16(lo),vpaddlq_s16(hi));
}
template<int Q,bool VNNI>
float packedRow(const U8* w,const Inputs& x,int width){
    float32x4_t sl=vdupq_n_f32(0.f),sh=vdupq_n_f32(0.f);
    for(int b=0;b<width/256;b++,w+=blockBytes<Q>){
        float d=blockScale<Q>(w);
        for(int g=0;g<8;g++){
            alignas(16) uint64_t table[4];
            alignas(16) float scales[4];
            packedGroup<Q>(w,d,g,table,scales);
            auto weights=reinterpret_cast<const int8_t*>(table);
            const int8_t* q=x.q[8*b+g];
            int32x4_t rl=dot4<VNNI>(vld1q_s8(weights),vld1q_s8(q));
            int32x4_t rh=dot4<VNNI>(vld1q_s8(weights+16),vld1q_s8(q+16));
            float32x4_t xs=vdupq_n_f32(x.scale[8*b+g]);
            float32x4_t scl={scales[0],scales[0],scales[1],scales[1]};
            float32x4_t sch={scales[2],scales[2],scales[3],scales[3]};
            sl=vfmaq_f32(sl,vmulq_f32(scl,xs),vcvtq_f32_s32(rl));
            sh=vfmaq_f32(sh,vmulq_f32(sch,xs),vcvtq_f32_s32(rh));
        }
    }
    float32x4_t a=vaddq_f32(sl,sh);
    float32x2_t p=vadd_f32(vget_low_f32(a),vget_high_f32(a));
    return vget_lane_f32(p,0)+vget_lane_f32(p,1);
}
void pack8(Inputs& dst,const float* x,int n){
    for(int b=0;b<n/32;b++,x+=32){
        float32x4_t v[8],peak=vdupq_n_f32(0.f);
        for(int i=0;i<8;i++){v[i]=vld1q_f32(x+4*i);peak=vmaxq_f32(peak,vabsq_f32(v[i]));}
        float f=vmaxvq_f32(peak)/127.f;
        dst.scale[b]=halfValue(halfBits(f));
        float32x4_t inv=vdupq_n_f32(f?1.f/f:0);
        int16x8_t h[4];
        for(int j=0;j<4;j++)   // round to nearest even, then saturate like packs
            h[j]=vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v[2*j],inv))),
                              vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v[2*j+1],inv))));
        vst1q_s8(dst.q[b],vcombine_s8(vqmovn_s16(h[0]),vqmovn_s16(h[1])));
        vst1q_s8(dst.q[b]+16,vcombine_s8(vqmovn_s16(h[2]),vqmovn_s16(h[3])));
    }
}
#else
template<int Q,bool VNNI>
float packedRow(const U8* w,const Inputs& x,int width){
    float sums[8]={};
    for(int b=0;b<width/256;b++,w+=blockBytes<Q>){
        float d=blockScale<Q>(w);
        for(int g=0;g<8;g++){
            uint64_t table[4];
            float scales[4];
            packedGroup<Q>(w,d,g,table,scales);
            const int8_t* q=x.q[8*b+g];
            float xs=x.scale[8*b+g];
            for(int k=0;k<8;k++){
                int32_t r=0;
                for(int t=0;t<4;t++){
                    int e=4*k+t;
                    r+=int(int8_t(uint8_t(table[e/8]>>(8*(e%8)))))*q[e];
                }
                sums[k]=std::fma(scales[k/2]*xs,float(r),sums[k]);
            }
        }
    }
    float a[4];
    for(int k=0;k<4;k++)a[k]=sums[k]+sums[k+4];
    return (a[0]+a[2])+(a[1]+a[3]);
}
void pack8(Inputs& dst,const float* x,int n){
    for(int b=0;b<n/32;b++,x+=32){
        float peak=0.f;
        for(int i=0;i<32;i++)peak=std::max(peak,std::fabs(x[i]));
        float f=peak/127.f;
        dst.scale[b]=halfValue(halfBits(f));
        float inv=f?1.f/f:0;
        for(int i=0;i<32;i++){
            float r=std::nearbyint(x[i]*inv);   // default FE_TONEAREST, like cvtps_epi32
            dst.q[b][i]=int8_t(r>=127.f?127:r<=-128.f?-128:int(r));
        }
    }
}
#endif
#endif
