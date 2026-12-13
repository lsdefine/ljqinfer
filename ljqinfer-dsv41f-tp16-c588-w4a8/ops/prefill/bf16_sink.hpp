#pragma once
#include <mcr/mc_runtime.h>
// Native no-value sink: scale the normalized Flash output by Z/(Z+exp(sink)).
// One 512-wide row/head per block. LSE is [heads,rows], out is [rows,heads,512].
namespace ljq {
__global__ void sink512(unsigned short* out,const float* lse,const float* sink,int rows,int heads){
 int r=blockIdx.x,h=blockIdx.y,c=threadIdx.x; __shared__ float scale;
 if(c==0)scale=1.f/(1.f+expf(sink[h]-lse[h*rows+r]));__syncthreads();
 auto idx=(size_t(r)*heads+h)*512+c;float x=__uint_as_float(unsigned(out[idx])<<16)*scale;
 unsigned bits=__float_as_uint(x);out[idx]=(bits+0x7fffu+((bits>>16)&1u))>>16;
}
}
