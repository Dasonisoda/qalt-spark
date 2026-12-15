// Same Q5_K block arithmetic and warp reduction as the target engine.
#include <math_constants.h>
#include "../src/compute.cuh"
#include <cuda_bf16.h>
using namespace tc;
constexpr int V=129280;
__global__ void convert(const Byte* src,__nv_bfloat16* dst,int count,const int* token){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=count*D/8)return;
    int at=token?*token*(D/8)+j:j;
    float f[8];
    unpack8<13>(src+176*(at/32),at%32,f);
    #pragma unroll
    for(int i=0;i<8;i++)dst[j*8+i]=__float2bfloat16(f[i]);
}
__global__ void projectHead(const Byte* src,const float* x,float* logits,const int* shortlist,int n){
    int i=blockIdx.x*4+threadIdx.x/32;
    int r=shortlist?shortlist[i]:i;
    float v=rowdot<13>(src,x+blockIdx.y*D,D,r);
    if(!(threadIdx.x%32))logits[blockIdx.y*n+i]=v;
}
#define API extern "C" __declspec(dllexport) int
API expandQ5(const Byte* src,__nv_bfloat16* dst,int count,const int* token,cudaStream_t stream){
    if(count<=0||count>V||(token&&count!=1))return 1;
    convert<<<(count*(D/8)+127)/128,128,0,stream>>>(src,dst,count,token);
    return int(cudaGetLastError());
}
API outputQ5(const Byte* src,const float* x,float* logits,const int* list,int n,int batch,cudaStream_t stream){
    if(n<=0||n>V||n%4||batch<1||batch>2048)return 1;
    projectHead<<<dim3(n/4,batch),128,0,stream>>>(src,x,logits,list,n);
    return int(cudaGetLastError());
}
