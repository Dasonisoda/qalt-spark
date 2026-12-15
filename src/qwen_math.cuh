#pragma once
#include "qalt_math.cuh"
namespace qw {
using namespace qalt;
constexpr int width=2560,streams=10240,heads=48,rank=128,inner=6144;
constexpr int history=streams*3,state=heads*rank*rank+history;
struct alignas(16) Work {
    // Mutually exclusive phases. The recurrence, attention and expert
    // groups finish before the next stream mixer starts.
    float residual[streams],hidden[320],inject[4],x[width],y[width];
    union {float q[12288];float mix[streams];};
    union {float normed[streams];float z[inner];float gate[6400];float ik[512];};
    union {float context[inner];float up[6400];};
    union {float probs[24*2052];float parts[25600];float score[16384];};
    float alpha[heads],beta[heads],router[512],shared;
    int ids[2052],position;
};
struct KV {float k[512],v[512],idx[128];};
__global__ void pleLookup(Work* b,const Byte* rows){
    b+=blockIdx.y;
    int j=blockIdx.x*256+threadIdx.x;
    b->x[j]=scalar(rows+blockIdx.y*16*90,20,j);
}
__global__ void pleGate(Work* b){
    b+=blockIdx.y;
    int base=blockIdx.x*width;
    float dot=0;
    for(int j=threadIdx.x;j<width;j+=256)dot+=b->normed[base+j]*b->mix[base+j];
    float a=blockSum(dot)*rsqrtf(float(width));
    float g=sigmoid(copysignf(sqrtf(fmaxf(fabsf(a),1.e-6f)),a));
    for(int j=threadIdx.x;j<width;j+=256)b->mix[base+j]=g*b->y[j];
}
__global__ void pleConv(Work* b,const __half* w,float* prev,int n,float* save,int undo=0){
    int j=blockIdx.x*256+threadIdx.x;
    for(int r=0;r<n;r++,b++){
        if(save&&(undo?r>0:r==n-1))for(int i=0;i<9;i++)save[(r-1)*undo+i*streams+j]=prev[i*streams+j];
        float t=b->normed[j]*__half2float(w[4*j+3]);
        for(int i=0;i<3;i++)t+=prev[3*i*streams+j]*__half2float(w[4*j+i]);
        for(int i=0;i<8;i++)prev[i*streams+j]=prev[(i+1)*streams+j];
        prev[8*streams+j]=b->normed[j];
        b->residual[j]+=b->mix[j]+silu(t);
    }
}
__global__ void bottleneck(Work* b){
    b+=blockIdx.y;
    int j=threadIdx.x;b->hidden[j]=silu(.25f*b->hidden[j]);
}
__global__ void mix(Work* b){
    b+=blockIdx.y;
    int j=blockIdx.x*256+threadIdx.x;
    float a=0;
    for(int i=j;i<streams;i+=width)a+=sigmoid(b->mix[i])*b->normed[i];
    b->x[j]=a*.25f;
}
// One warp produces a mixed channel directly from four BF16 rows.
__global__ void mixUp(Work* b,const Byte* up){
    int j=blockIdx.x*4+threadIdx.x/32;
    float a=0;
    #pragma unroll
    for(int i=0;i<4;i++){
        int r=j+i*width;
        float z=fixedDot<30>(up+640*r,320,b->hidden);
        if(!(threadIdx.x%32))a+=sigmoid(z)*b->normed[r];
    }
    if(!(threadIdx.x%32))b->x[j]=.25f*a;
}
__global__ void inject(Work* b){
    b+=blockIdx.y;
    int j=blockIdx.x*256+threadIdx.x;
    b->residual[j]+=2.f*sigmoid(.25f*b->inject[j/width])*b->y[j%width];
}
__global__ void conv(Work* b,const float* w,float* prev,int n,float* save,int undo=0){
    int j=blockIdx.x*256+threadIdx.x;
    for(int r=0;r<n;r++){
        auto x=b[r].q;
        if(save&&(undo?r>0:r==n-1))for(int i=0;i<3;i++)save[(r-1)*undo+i*streams+j]=prev[i*streams+j];
        float a=x[j]*w[4*j+3];
        for(int i=0;i<3;i++)a+=prev[i*streams+j]*w[4*j+i];
        prev[j]=prev[streams+j];prev[streams+j]=prev[2*streams+j];prev[2*streams+j]=x[j];
        x[j]=silu(a);
    }
}
// Read all four causal taps before touching the input rows. The
// checkpoint is the three raw taps immediately preceding the final row.
__global__ void parallelConv(Work* b,const float* w,const float* prev){
    int j=blockIdx.x*256+threadIdx.x,r=blockIdx.y;
    float a=b[r].q[j]*w[4*j+3];
    #pragma unroll
    for(int i=0;i<3;i++){
        int t=r+i-3;
        a+=(t<0?prev[(3+t)*streams+j]:b[t].q[j])*w[4*j+i];
    }
    b[r].parts[j]=silu(a);
}
__global__ void updateHistory(Work* b,float* prev,int n,float* save,int undo=0){
    int j=blockIdx.x*256+threadIdx.x;
    for(int i=0;i<3;i++){
        if(save)save[i*streams+j]=b[n-4+i].q[j];
        prev[i*streams+j]=b[n-3+i].q[j];
    }
}
__global__ void copyConv(Work* b){
    int j=blockIdx.x*256+threadIdx.x;
    b[blockIdx.y].q[j]=b[blockIdx.y].parts[j];
}
// GGUF stores value heads in groups of 16. One warp updates a column
// of S in register tiles. S' = decay*S + k beta (v - decay*k^T S).
__global__ void delta(Work* b,float* memory,const float* coef,const float* bias,int n=1,float* save=nullptr,int undo=0){
    int h=blockIdx.y,j=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;
    int offset=(h*128+j)*128;
    auto col=memory+offset;
    float accum[4];
    #pragma unroll
    for(int i=0;i<4;i++)accum[i]=col[lane+i*32];
    for(int row=0;row<n;row++,b++){
        auto q=b->q+(h%16)*128,k=q+2048;
        float a=b->alpha[h]+bias[h];
        float g=expf(coef[h]*(fmaxf(a,0.f)+log1pf(expf(-fabsf(a)))));

        float old[4],d=0;
        #pragma unroll
        for(int t=0;t<4;t++){
            int i=lane+t*32;
            if(save&&(undo?row>0:row==n-1))save[(row-1)*undo+offset+i]=accum[t];
            old[t]=g*accum[t];d+=k[i]*old[t];
        }
        d=__shfl_sync(~0u,sum32(d),0);
        float r=sigmoid(b->beta[h])*(b->q[4096+h*128+j]-d),y=0;
        #pragma unroll
        for(int t=0;t<4;t++){
            int i=lane+t*32;
            float z=old[t]+k[i]*r;
            accum[t]=z;y+=q[i]*z;
        }
        y=sum32(y);
        if(!lane)b->context[h*128+j]=y*rsqrtf(128.f);
    }
    #pragma unroll
    for(int i=0;i<4;i++)col[lane+i*32]=accum[i];
}
__global__ void gate(Work* b){
    b+=blockIdx.y;
    int j=blockIdx.x*256+threadIdx.x;b->context[j]*=sigmoid(b->z[j]);
}
__global__ void rotate(float* x,int stride,int pos,int pitch=0,int step=1,const int* current=nullptr){
    if(current)pos=(*current/step)*step;
    pos+=blockIdx.y*step;x+=blockIdx.y*pitch;
    x+=blockIdx.x*stride;
    int j=threadIdx.x;
    double a=pos*pow(1.e7,-double(j)/32);
    float c=float(cos(a)),s=float(sin(a)),u=x[j],v=x[j+32];
    x[j]=u*c-v*s;x[j+32]=v*c+u*s;
}
__global__ void pool(KV* p){
    p+=4*blockIdx.x;
    int j=threadIdx.x;
    p[3].idx[j]=.25f*(p->idx[j]+p[1].idx[j]+p[2].idx[j]+p[3].idx[j]);
}
__global__ void indexScores(Work* b,const KV* kv){
    b+=blockIdx.y;
    int j=threadIdx.x;
    float score=0;
    for(int h=0;h<4;h++)score+=fmaxf(0.f,blockSum(kv[4*blockIdx.x+3].idx[j]*b->ik[128*h+j]));
    if(!j)b->score[blockIdx.x]=score;
}
__global__ void attentionScores(Work* b,const KV* kv,int n,bool sparse){
    b+=blockIdx.z;
    if(gridDim.z>1){n+=blockIdx.z;sparse=n/4>512;if(sparse)n=2048+n%4;}
    int t=blockIdx.x*4+threadIdx.x/32,h=blockIdx.y;
    if(t>=n)return;
    auto k=kv[sparse?b->ids[t]:t].k+256*(h/12);
    float a=0;
    for(int j=threadIdx.x%32;j<256;j+=32)a+=k[j]*b->q[h*512+j];
    a=sum32(a);
    if(threadIdx.x%32==0)b->probs[h*2052+t]=a/16;
}
__global__ void attend(Work* b,const KV* kv,int n,bool sparse){
    b+=blockIdx.y;
    if(gridDim.y>1){n+=blockIdx.y;sparse=n/4>512;if(sparse)n=2048+n%4;}
    int h=blockIdx.x,j=threadIdx.x;
    auto p=b->probs+h*2052;
    __shared__ float shared[256];
    float a=-CUDART_INF_F;
    for(int t=j;t<n;t+=256)a=fmaxf(a,p[t]);
    shared[j]=a;__syncthreads();
    for(int s=128;s;s/=2){if(j<s)shared[j]=fmaxf(shared[j],shared[j+s]);__syncthreads();}
    float sum=0;
    for(int t=j;t<n;t+=256){p[t]=expf(p[t]-shared[0]);sum+=p[t];}
    sum=blockSum(sum);
    float y=0;
    for(int t=0;t<n;t++)y+=p[t]*kv[sparse?b->ids[t]:t].v[(h/12)*256+j];
    b->context[h*256+j]=y/sum*sigmoid(b->q[h*512+256+j]);
}
}
