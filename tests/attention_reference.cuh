// Original scalar-order oracle retained for bitwise comparisons.
namespace tc {
__global__ void attendReference(State* t,Timeline* kv,int pos,int l,int src,int n,int nc,const float* sink,const int* selected){
    __shared__ float z[W+TOP];
    int h=blockIdx.x,i=threadIdx.x;
    auto q=t->q+h*HD;
    for(int r=i/32;r<n+nc;r+=8){
        float dot=0;
        for(int j=i%32;j<HD;j+=32)dot+=q[j]*cached(kv,pos,l,src,n,(pos>=512&&r>=n)?n+selected[r-n]:r,j);
        dot=sum32(dot);
        if(!(i%32))z[r]=dot*rsqrtf(float(HD));
    }
    __syncthreads();
    __shared__ float maxes[256];
    float best=sink[h];
    for(int r=i;r<n+nc;r+=256)best=fmaxf(best,z[r]);
    maxes[i]=best;__syncthreads();
    for(int k=128;k;k/=2){
        if(i<k)maxes[i]=fmaxf(maxes[i],maxes[i+k]);
        __syncthreads();
    }
    best=maxes[0];float sum=0;
    for(int r=i;r<n+nc;r+=256){float a=expf(z[r]-best);z[r]=a;sum+=a;}
    sum=1.f/(reduce(sum)+expf(sink[h]-best));
    float a=0,b=0;
    for(int r=0;r<n+nc;r++){
        int row=pos>=512&&r>=n?n+selected[r-n]:r;
        a+=z[r]*cached(kv,pos,l,src,n,row,i);b+=z[r]*cached(kv,pos,l,src,n,row,i+256);
    }
    t->o[h*HD+i]=sum*a;t->o[h*HD+i+256]=sum*b;
}
}
