#include <mcblas/mcblas.h>
#include "ops.h"
__global__ void quant_rows(const unsigned short* x,signed char* q,float* scale,int k){
    int t=threadIdx.x,row=blockIdx.x; x+=row*k; q+=row*k;
    __shared__ float sm[256]; float v=0;
    for(int i=t;i<k;i+=256) v=fmaxf(v,fabsf(__uint_as_float((unsigned)x[i]<<16)));
    sm[t]=v; __syncthreads();
    for(int step=128;step;step/=2){ if(t<step) sm[t]=fmaxf(sm[t],sm[t+step]); __syncthreads(); }
    float s=sm[0]==0 ? 1.f : sm[0]/127.f;
    if(t==0) scale[row]=s;
    for(int i=t;i<k;i+=256) q[i]=(signed char)__float2int_rn(__uint_as_float((unsigned)x[i]<<16)/s);
}
template<typename Out> __global__ void scale_output(const int* dot,const float* row,const float* ch,Out* out,int n,int size){
    int i=blockIdx.x*256+threadIdx.x;if(i>=size)return;
    // Reference grouped_linear emits FP16 before its BF16 cast.
    float f=__half2float(__float2half_rn((dot[i]*ch[i%n])*row[i/n]));
    unsigned u=__float_as_uint(f);unsigned short bits=(u+32767+((u>>16)&1))>>16;
    if constexpr(sizeof(Out)==2) out[i]=bits; else out[i]=__uint_as_float((unsigned)bits<<16);
}
extern "C" int ljq_quant(const unsigned short* x,signed char* q,float* scales,int m,int k,mcStream_t s){
    if(m<1||m>12288||k<1)return -1;
    quant_rows<<<m,256,0,s>>>(x,q,scales,k);return mcGetLastError();
}
extern "C" int ljq_scale(const int* dot,const float* row,const float* ch,unsigned short* out,int m,int n,mcStream_t s){
    if(m<1||m>12288||n<1||(long long)m*n>2147483392)return -1;
    scale_output<<<(m*n+255)/256,256,0,s>>>(dot,row,ch,out,n,m*n);return mcGetLastError();
}
