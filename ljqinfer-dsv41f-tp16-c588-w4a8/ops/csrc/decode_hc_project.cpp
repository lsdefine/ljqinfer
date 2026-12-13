#include <mcr/mc_runtime.h>
#include <stdint.h>
__device__ float widen(uint16_t v){return __uint_as_float((unsigned)v<<16);}
__global__ void fixed_dot(const uint16_t*x,const float*w,float*z,float*stats,float eps){
 int t=threadIdx.x,row=blockIdx.y,col=blockIdx.x;float acc=0;__shared__ float tmp[256];
 for(int d=t;d<20480;d+=256){float a=widen(x[row*20480+d]);acc=fmaf(a,col==24?a:w[col*20480+d],acc);}tmp[t]=acc;__syncthreads();
 for(int k=128;k;k/=2){if(t<k)tmp[t]+=tmp[t+k];__syncthreads();}
 if(!t){if(col==24)stats[row]=rsqrtf(tmp[0]/20480+eps);else z[row*24+col]=tmp[0];}}
extern "C" int ljq_hc_project(mcStream_t s,const uint16_t*x,const float*w,float*z,float*stats,int rows,float eps){if(!x||!w||!z||!stats||rows<1||eps<=0)return -1;fixed_dot<<<dim3(25,rows),256,0,s>>>(x,w,z,stats,eps);return mcGetLastError();}
