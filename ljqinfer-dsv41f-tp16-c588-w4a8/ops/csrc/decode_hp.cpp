#include "ops.h"
using h16 = _Float16;
// One thread per output; decode small-M reference path, no full-bank expansion.
__global__ void hp_dot(const signed char *x,const unsigned char *w,const long long *sc,const long long *ends,const float *ts,h16 *y,int e,int kp,int n){
 int row=blockIdx.y,col=blockIdx.x*blockDim.x+threadIdx.x;if(col>=n)return;
 int lo=0,hi=e;while(lo<hi){int mid=(lo+hi)/2;if(ends[mid]<=row)lo=mid+1;else hi=mid;}
 int acc=0;if(lo<e){const unsigned char *b=w+(long long)lo*kp*n/2+col*32;
 for(int k=0;k<kp;k+=2){int v=b[(k/64)*n*32+k%64/2];acc+=(((v&15)^8)-8)*x[row*kp+k]+(((v>>4)^8)-8)*x[row*kp+k+1];}
 y[row*n+col]=(h16)((acc*__builtin_bit_cast(float,(unsigned)sc[lo*n+col]))*ts[row]);}else y[row*n+col]=(h16)(0.f);
}
extern "C" int ljq_decode_hp(const signed char *x,const unsigned char*w,const long long*sc,const long long*ends,const float*ts,h16*y,int m,int e,int kp,int n,mcStream_t st){hp_dot<<<dim3((n+127)/128,m),128,0,st>>>(x,w,sc,ends,ts,y,e,kp,n);return mcGetLastError();}
