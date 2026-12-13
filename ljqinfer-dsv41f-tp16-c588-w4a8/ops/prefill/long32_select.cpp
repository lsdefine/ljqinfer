#include <mc_runtime.h>
// Finite FP32 scores (including signed zero); low packed key is the better pair.
using Pair = unsigned long long;
constexpr Pair missing = ~0ull;
__device__ unsigned rank32(float x) {
    unsigned u = __float_as_uint(x == 0.f ? 0.f : x);
    return ~(u >> 31 ? ~u : (u ^ 0x80000000u));
}
template<int N> __device__ void sort_pairs(Pair* a) {
    for (int size=2;size<=N;size*=2) for(int stride=size/2;stride;stride/=2) {
        for(int i=threadIdx.x;i<N/2;i+=blockDim.x) {
            int x=2*i-(i&(stride-1)), y=x+stride; Pair v=a[x], w=a[y];
            if ((x&size) ? v<w : v>w) {a[x]=w; a[y]=v;}
        }
        __syncthreads();
    }
}
// Sort independent 1024-key runs, retain only the exact first 512 of each.
// Later merges never need a discarded key: 512 keys in its own run beat it.
__global__ void runs(const float* score,const long* limit,Pair* buf,long* out,int n) {
    int r=blockIdx.y, base=blockIdx.x*1024, t=threadIdx.x;
    long lim=limit[r]; __shared__ Pair a[1024];
    for(int j=t;j<1024;j+=blockDim.x) {
        int k=base+j; a[j]=(k<n && k<lim) ? (Pair(rank32(score[(long long)r*n+k]))<<32)|k : missing;
    }
    __syncthreads(); if(base<lim)sort_pairs<1024>(a);
    for(int j=t;j<512;j+=blockDim.x) {
        if(gridDim.x==1)out[(long long)r*512+j]=a[j]==missing?-1L:long(unsigned(a[j]));
        else buf[((long long)r*gridDim.x+blockIdx.x)*512+j]=a[j];
    }
}
// Bitonic merge: compare two sorted lists in opposite directions. Only the
// lower half of the bitonic sequence can survive, so only that half is sorted.
__global__ void merge(const Pair* in,Pair* dst,long* out,int nr) {
    int row=blockIdx.y,b=blockIdx.x,t=threadIdx.x;
    const Pair* x=in+((long long)row*nr+2*b)*512; __shared__ Pair a[512];
    for(int j=t;j<512;j+=blockDim.x){ Pair v=x[j],w=2*b+1<nr?x[1023-j]:missing; a[j]=v<w?v:w; }
    __syncthreads();
    for(int s=256;s;s/=2){int i=2*t-(t&(s-1));Pair v=a[i],w=a[i+s];if(v>w){a[i]=w;a[i+s]=v;} __syncthreads();}
    for(int j=t;j<512;j+=blockDim.x){if(gridDim.x==1)out[(long long)row*512+j]=a[j]==missing?-1L:long(unsigned(a[j]));else dst[((long long)row*gridDim.x+b)*512+j]=a[j];}
}
extern "C" int stable512_tiles(const float*z,long*out,const long*limit,Pair* tmp,int m,int n,mcStream_t st){
    if(m<1||m>65535||n<1||n>2097152)return -1;
    int nr=(n+1023)/1024; if(nr>1&&!tmp)return -2;
    runs<<<dim3(nr,m),256,0,st>>>(z,limit,tmp,out,n); int rc=mcGetLastError();
    Pair* src=tmp;Pair* dst=nr>2?tmp+(long long)m*nr*512:nullptr;
    while(!rc && nr>1){int next=(nr+1)/2;merge<<<dim3(next,m),256,0,st>>>(src,dst,out,nr);rc=mcGetLastError();Pair* swap=src;src=dst;dst=swap;nr=next;}
    return rc;
}
