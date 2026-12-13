#include "ops.h"
__global__ void join(const uint32_t*l,const uint32_t*r,uint32_t*y){int j=blockIdx.x*256+threadIdx.x;int row=j>>11,col=j&2047;y[j]=(col<1024?l:r)[row*1024+(col&1023)];}
extern "C" int r3join(mcStream_t s,const void*l,const void*r,void*y,int rows){if(rows<1)return -1;join<<<8*rows,256,0,s>>>((const uint32_t*)l,(const uint32_t*)r,(uint32_t*)y);return mcGetLastError();}
