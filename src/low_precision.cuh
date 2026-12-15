#pragma once
#include <cstdint>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && !defined(QALT_FORCE_SW_FP4_FP8)
#include <cuda_fp4.h>
#define QALT_HW_FP4
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890 && !defined(QALT_FORCE_SW_FP4_FP8)
#include <cuda_fp8.h>
#define QALT_HW_FP8
#endif

namespace tc {
// CUDA saturate-finite conversions. Keep the storage ABI independent of
// the device compilation pass (including the host pass of a fat binary).
__device__ __forceinline__ float swDecode4(uint8_t q){
    constexpr float lut[16]={0.f,.5f,1.f,1.5f,2.f,3.f,4.f,6.f,
                             -0.f,-.5f,-1.f,-1.5f,-2.f,-3.f,-4.f,-6.f};
    return lut[q&15];
}
__device__ __forceinline__ uint8_t swEncode4(float x){
    if(isnan(x))return 7;
    float a=fabsf(x);
    // Alternate open and closed midpoints so ties always choose even.
    return ((__float_as_uint(x)>>28)&8) | ((a>.25f)+(a>=.75f)+(a>1.25f)+
           (a>=1.75f)+(a>2.5f)+(a>=3.5f)+(a>5.f));
}
__device__ __forceinline__ float swDecode8(uint8_t q){
    unsigned a=q&127;
    if(a==127)return __uint_as_float(0x7fffffff);
    float x=a<8 ? a*0x1p-9f : __uint_as_float((a+(120u<<3))<<20);
    return q&128 ? -x : x;
}
__device__ __forceinline__ uint8_t swEncode8(float x){
    if(isnan(x))return 127;
    unsigned sign=(__float_as_uint(x)>>24)&128;
    float a=fabsf(x);
    if(a>=448.f)return sign|126;
    if(a<0x1p-6f)return sign|__float2uint_rn(a*512.f);
    unsigned bits=__float_as_uint(a)-(120u<<23);
    // Drop 20 mantissa bits, propagating carries into the exponent.
    return sign|((bits+0x7ffff+((bits>>20)&1))>>20);
}
__device__ __forceinline__ float2 unpack4(uint8_t q){
#ifdef QALT_HW_FP4
    __nv_fp4x2_e2m1 pair;pair.__x=q;return float2(pair);
#else
    return make_float2(swDecode4(q),swDecode4(q>>4));
#endif
}
__device__ __forceinline__ uint8_t pack4(float x,float y){
#ifdef QALT_HW_FP4
    return __nv_fp4x2_e2m1(make_float2(x,y)).__x;
#else
    return swEncode4(x)|(swEncode4(y)<<4);
#endif
}
__device__ __forceinline__ float round4(float x){
#ifdef QALT_HW_FP4
    return float(__nv_fp4_e2m1(x));
#else
    return swDecode4(swEncode4(x));
#endif
}
__device__ __forceinline__ float unpack8(uint8_t q){
#ifdef QALT_HW_FP8
    __nv_fp8_e4m3 v;v.__x=q;return float(v);
#else
    return swDecode8(q);
#endif
}
__device__ __forceinline__ uint8_t pack8(float x){
#ifdef QALT_HW_FP8
    return __nv_fp8_e4m3(x).__x;
#else
    return swEncode8(x);
#endif
}
}
