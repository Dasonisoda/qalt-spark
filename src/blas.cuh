#pragma once
#include <cublas_v2.h>
namespace tc {
// GGUF Q5_K/Q8_0 are not native cuBLAS input formats. Stream a single
// projection into a reusable FP32 matrix, including the full vocabulary.
// A different sum order is legal for drafts but must not reach verification.
__global__ void expandDense(const Byte* w,float* a,int kind,int num){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=num/8)return;
    float v[8];
    if(kind==13||kind==113)unpack8<13>(w+i/32*176,i%32,v);
    else if(kind==8){
        auto p=w+i/4*34;
        for(int j=0;j<8;j++)v[j]=f16(u16(p))*(signed char)p[2+i%4*8+j];
    }else{
        auto p=(const unsigned short*)w+8*i;
        for(int j=0;j<8;j++)v[j]=__uint_as_float(unsigned(p[j])<<16);
    }
    for(int j=0;j<8;j++)a[8*i+j]=v[j];
}
__global__ void guardDense(const float* ref,float* candidate,int m,unsigned long long* counts){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=m)return;
    auto q=(float*)((Byte*)candidate+blockIdx.y*sizeof(State))+i;
    float z=ref[blockIdx.y*m+i];
    bool diff=__float_as_uint(z)!=__float_as_uint(*q);
    if(diff)*q=z;
    int n=__syncthreads_count(diff);
    if(!threadIdx.x&&n)atomicAdd(counts,(unsigned long long)n);
}
struct Blas {
    Arena weights{size_t(V)*D*4},reference{B*V*4},errors{8};
    cublasHandle_t handle{};
    static void ok(cublasStatus_t code){
        if(code!=CUBLAS_STATUS_SUCCESS)throw std::runtime_error("cuBLAS status "+std::to_string(int(code)));
    }
    Blas(){
        check(cudaMemset(errors.ptr,0,8));ok(cublasCreate(&handle));
    }
    ~Blas(){if(handle)cublasDestroy(handle);}
    void expand(const Byte* w,int n,int m,int kind,cudaStream_t s){
        expandDense<<<(m*n+1023)/1024,128,0,s>>>(w,(float*)weights.ptr,kind,m*n);
    }
    void multiply(const float* x,float* y,int n,int m,int count,int kind,cudaStream_t s){
        ok(cublasSetStream(handle,s));
        constexpr int stride=sizeof(State)/4;
        float one=1.f,zero=0.f;
        if(kind==113){
            ok(cublasGemmStridedBatchedEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,1024,count,n,&one,
                weights.ptr,CUDA_R_32F,n,n*1024,x,CUDA_R_32F,stride,n,&zero,
                y,CUDA_R_32F,stride,1024,8,CUBLAS_COMPUTE_32F_PEDANTIC,CUBLAS_GEMM_DEFAULT));
        }else ok(cublasGemmEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,m,count,n,&one,
            weights.ptr,CUDA_R_32F,n,x,CUDA_R_32F,stride,&zero,y,CUDA_R_32F,stride,
            CUBLAS_COMPUTE_32F_PEDANTIC,CUBLAS_GEMM_DEFAULT));
    }
    void project(const Byte* w,const float* x,float* y,int n,int m,int count,int kind,cudaStream_t s){
        expand(w,n,m,kind,s);
        multiply(x,y,n,m,count,kind,s);
        auto ref=(float*)reference.ptr;
        for(int i=0;i<count;i++)dense<<<m/4,128,0,s>>>(w,(const float*)((const Byte*)x+i*sizeof(State)),ref+i*m,n,kind);
        guardDense<<<dim3(m/256,count),256,0,s>>>(ref,y,m,(unsigned long long*)errors.ptr);
        check(cudaGetLastError());
    }
};
}