#include "ops.h"
#include <cmath>
namespace {
using L=long long;using U=unsigned short;
__device__ float val(U x){return __uint_as_float(unsigned(x)<<16);}
using B8=U __attribute__((ext_vector_type(8)));
template<int H> __global__ void scores(const U*q,const U*w,const U*bank,const U*pending,const L*tab,const L*slots,const L*start,float*out,int ns,int pages,int mp,int rpp,int ratio,int width){int row=blockIdx.y,b=row/6,lane=threadIdx.x%8,j=blockIdx.x*(blockDim.x/8)+threadIdx.x/8;if(j>=width)return;L slot=slots[b],base=start[b];const U*k=nullptr;
if(slot>=0&&slot<ns&&base>=0&&base<=L(mp)*rpp*ratio&&j<(base+row%6+1)/ratio){L n=base/ratio;if(j>=n && j-n<6)k=pending+(L(b)*6+j-n)*128;else if(j<n&&j/rpp<mp){L p=tab[slot*mp+j/rpp];if(p>=0&&p<pages)k=bank+(p*rpp+j%rpp)*128;}}
float z=-INFINITY;
if(k){B8 a=((const B8*)k)[lane],b=((const B8*)k)[8+lane];z=0;
 for(int h=0;h<H;h++){auto qp=(const B8*)(q+(row*H+h)*128);B8 u=qp[lane],v=qp[8+lane];float dot=0;
 #pragma unroll
 for(int i=0;i<8;i++)dot+=val(u[i])*val(a[i])+val(v[i])*val(b[i]);
 for(int d=4;d;d>>=1)dot+=__shfl_xor_sync(~0ULL,dot,d,8);z+=fmaxf(0,dot)*val(w[row*H+h]);}}
if(!lane)out[L(row)*width+j]=(H==2 && k && (base+row%6+1)/ratio<=512)?-float(j):z;}
}
extern "C" int dec_index_scores(mcStream_t s,const U*q,const U*w,const U*k,const U*p,const L*t,const L*sl,const L*st,float*y,int b,int ns,int pages,int mp,int rpp,int ratio,int width){if(!q||!w||!k||!p||!t||!sl||!st||!y||b<1||ns<b||mp<1||rpp<1||pages<1||(ratio!=1&&ratio!=2)||width<mp*rpp)return -1;scores<4><<<dim3((width+15)/16,b*6),128,0,s>>>(q,w,k,p,t,sl,st,y,ns,pages,mp,rpp,ratio,width);return mcGetLastError();}
extern "C" int dec_index_scores_tp16(mcStream_t s,const U*q,const U*w,const U*k,const U*p,const L*t,const L*sl,const L*st,float*y,int b,int ns,int pages,int mp,int rpp,int ratio,int width){if(!q||!w||!k||!p||!t||!sl||!st||!y||b<1||ns<b||mp<1||rpp<1||pages<1||(ratio!=1&&ratio!=2)||width<mp*rpp)return -1;scores<2><<<dim3((width+15)/16,b*6),128,0,s>>>(q,w,k,p,t,sl,st,y,ns,pages,mp,rpp,ratio,width);return mcGetLastError();}

// For <=512 visible entries the TP16 reference score is -index, not a dot product.
// Compact valid IDs in stable ascending order (holes in the page table are legal).
namespace { __global__ void short_ids(const L*tab,const L*slots,const L*start,L*out,int ns,int pages,int mp,int rpp,int ratio){
 int row=blockIdx.x,b=row/6,j=threadIdx.x;L slot=slots[b],base=start[b],limit=(base+row%6+1)/ratio,n=base/ratio;
 bool ok=slot>=0&&slot<ns&&base>=0&&base<=L(mp)*rpp*ratio&&j<limit;
 if(ok&&j<n){L page=j/rpp<mp?tab[slot*mp+j/rpp]:-1;ok=page>=0&&page<pages;}else if(ok)ok=j-n<6;
 __shared__ int cnt[8];auto mask=__ballot_sync(~0ULL,ok);int wave=j/64,l=j%64;if(!l)cnt[wave]=__popcll(mask);out[row*512+j]=-1;__syncthreads();
 if(ok){int o=__popcll(mask&((1ULL<<l)-1));for(int i=0;i<wave;i++)o+=cnt[i];out[row*512+o]=j;}}
}
extern "C" int dec_short_ids(mcStream_t s,const L*tab,const L*slots,const L*start,L*out,int b,int ns,int pages,int mp,int rpp,int ratio){short_ids<<<b*6,512,0,s>>>(tab,slots,start,out,ns,pages,mp,rpp,ratio);return mcGetLastError();}
