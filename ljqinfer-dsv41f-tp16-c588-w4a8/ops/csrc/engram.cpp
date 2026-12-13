#include "ops.h"
// Owner-local IDs, negative = not owned. Launch on caller's prefetch stream;
// stream/event handoff and completeness of ID remap are scheduler obligations.
namespace {
__global__ void lookup(const signed char*q,const unsigned char*scale,const int*ids,unsigned short*y){int r=blockIdx.x,t=threadIdx.x,id=ids[r];float v=id<0?0.f:ldexpf(float(q[(long long)id*256+t]),int(scale[(long long)id*8+t/32])-127);unsigned u=__float_as_uint(v);y[r*256+t]=(u+32767+((u>>16)&1))>>16;}
}
extern "C" int ljq_engram_prefetch(const signed char*q,const unsigned char*scale,const int*ids,unsigned short*y,int rows,mcStream_t stream){if(rows<1)return -1;lookup<<<rows,256,0,stream>>>(q,scale,ids,y);return mcGetLastError();}
