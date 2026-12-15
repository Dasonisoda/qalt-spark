#pragma once
namespace qw {
// Tile-major, then value head. Each head is a 128 x 128 state. No inverse
// decay is formed, even when the cumulative product underflows.
namespace wy {
constexpr int C=64,D=128,H=48,M=C*D,S=D*D,F=C*C;
__global__ void pack(const Work* b,__half* kq){
    int h=blockIdx.y,t=blockIdx.x,i=threadIdx.x;
    auto q=b[t].q+h%16*D;
    auto k=kq+(t/C*H+h)*S+(t%C)*D;
    k[i]=__float2half(q[2048+i]);k[M+i]=__float2half(q[i]);
}
// T=(I + tril(beta * decay * KK', -1))^-1 diag(beta).
// Each lane solves one column. All heads and tiles are independent.
__global__ void factors(const Work* b,const float* coef,const float* bias,const float* gram,
                        __half* kq,__half* endK,__half* ta,float* decay){
    int h=blockIdx.x%H,t=blockIdx.x/H,i=threadIdx.x;
    b+=t*C;
    __shared__ float logg[C],beta[C],lower[C][C+1],inverse[C][C];
    if(i<C){
        float x=b[i].alpha[h]+bias[h];
        logg[i]=coef[h]*(fmaxf(x,0.f)+log1pf(expf(-fabsf(x))));
        beta[i]=sigmoid(b[i].beta[h]);
    }
    __syncthreads();
    if(!i){
        for(int r=1;r<C;r++)logg[r]+=logg[r-1];
        decay[blockIdx.x]=expf(logg[C-1]);
    }
    __syncthreads();
    gram+=blockIdx.x*2*F;
    ta+=blockIdx.x*2*F;
    for(int j=i;j<F;j+=blockDim.x){
        int r=j/C,c=j%C;
        float d=c<=r?expf(logg[r]-logg[c]):0;
        lower[r][c]=beta[r]*d*gram[j];
        ta[F+j]=__float2half(d*gram[F+j]);
    }
    kq+=blockIdx.x*S;endK+=blockIdx.x*M;
    for(int j=i;j<M;j+=blockDim.x){
        float k=__half2float(kq[j]),q=__half2float(kq[M+j]),g=expf(logg[j/D]);
        endK[j]=__float2half(k*expf(logg[C-1]-logg[j/D]));
        kq[j]=__float2half(k*g);kq[M+j]=__float2half(q*g);
    }
    __syncthreads();
    if(i<C)for(int r=0;r<C;r++){
        float v=i==r?beta[i]:0.f;
        for(int j=i/32*32;j<r;j++)v=fmaf(-lower[r][j],inverse[j][i],v);
        inverse[r][i]=v;ta[r*C+i]=__float2half(v);
    }
}
__global__ void stateHalf(float* state,__half* x,const float* decay){
    int j=blockIdx.x*256+threadIdx.x;
    x[j]=__float2half(state[j]);
    state[j]*=decay[j/S];
}
__global__ void residual(const Work* b,const float* prior,__half* err){
    int r=blockIdx.x,h=blockIdx.y,i=threadIdx.x;
    err[h*M+r*D+i]=__float2half(b[r].q[4096+h*D+i]-prior[h*S+r*D+i]);
}
__global__ void halfR(const float* r,__half* out){
    int j=blockIdx.x*256+threadIdx.x;
    out[j]=__float2half(r[j]);
}
__global__ void outputRows(Work* b,const float* result){
    int r=blockIdx.x,h=blockIdx.y,i=threadIdx.x;
    b[r].context[h*D+i]=result[h*S+M+r*D+i]*rsqrtf(128.f);
}
// Process full tiles, leaving at least the last token for the original
// checkpoint writer. Scratch aliases the dense GEMM buffers between calls.
inline void run(cublasHandle_t handle,Work* b,float* state,const float* coef,const float* bias,
                int n,float* save,__half* weights,__half* inputs,float* outputs){
    int tiles=(n-int(save!=nullptr))/C,batches=tiles*H;
    require(tiles>0&&tiles<=16,"invalid WY tile count");
    auto kq=weights,endK=kq+batches*S;
    auto ta=inputs,x=ta+2*batches*F,err=x+H*S;
    auto decay=outputs+2*16*H*F;
    auto prior=outputs,r=prior+H*S;
    float one=1,zero=0;
    auto gemm=[&](cublasOperation_t opA,cublasOperation_t opB,int m,int n,int k,
                  const __half* a,int sa,const __half* b,int sb,float* y,int sy,int groups,bool add=false){
        auto rc=cublasGemmStridedBatchedEx(handle,opA,opB,m,n,k,&one,
            a,CUDA_R_16F,opA==CUBLAS_OP_N?m:k,sa,b,CUDA_R_16F,opB==CUBLAS_OP_N?k:n,sb,
            add?&one:&zero,y,CUDA_R_32F,m,sy,groups,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT);
        require(rc==CUBLAS_STATUS_SUCCESS,"Qwen WY GEMM failed");
    };
    constexpr auto N=CUBLAS_OP_N,T=CUBLAS_OP_T;
    pack<<<dim3(tiles*C,H),D>>>(b,kq);
    gemm(T,N,C,2*C,D,kq,S,kq,S,outputs,2*F,batches);
    factors<<<batches,128>>>(b,coef,bias,outputs,kq,endK,ta,decay);
    for(int t=0;t<tiles;t++){
        stateHalf<<<H*S/256,256>>>(state,x,decay+t*H);
        gemm(T,N,D,2*C,D,x,S,kq+t*H*S,S,prior,S,H);
        residual<<<dim3(C,H),D>>>(b+t*C,prior,err);
        // Row-major T and A already present as their transposes to cuBLAS.
        gemm(N,N,D,C,C,err,M,ta+t*H*2*F,2*F,r,M,H);
        halfR<<<H*M/256,256>>>(r,err);
        gemm(N,N,D,C,C,err,M,ta+t*H*2*F+F,2*F,prior+M,S,H,true);
        outputRows<<<dim3(C,H),D>>>(b+t*C,prior);
        gemm(N,T,D,D,C,endK+t*H*M,M,err,M,state,S,H,true);
    }
    if(n>tiles*C)delta<<<dim3(32,48),128>>>(b+tiles*C,state,coef,bias,n-tiles*C,save);
}
}
}
