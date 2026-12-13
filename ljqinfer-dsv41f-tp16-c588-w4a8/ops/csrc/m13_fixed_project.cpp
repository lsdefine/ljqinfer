#include <mcr/mc_runtime.h>
#include <stdint.h>
namespace {
__device__ float get(const void*p,int d,int i){if(d==0)return __uint_as_float((unsigned)((const uint16_t*)p)[i]<<16);if(d==1)return ((const float*)p)[i];return ((const int8_t*)p)[i];}
__device__ uint16_t bf(float v){unsigned u=__float_as_uint(v);return (u+32767+((u>>16)&1))>>16;}
// Keep M12's per-lane FMA sequence and 64,32,...,1 reduction order.
// Four output channels per CTA. After the cross-wave addition each wave
// reduces in registers, eliminating six block-wide barriers.
__global__ void dot(const void*x,const void*w,const void*sc,void*y,uint16_t*proj,int n,int k,int dx,int dw,int ds,int dy){
 int lane=threadIdx.x&127, group=threadIdx.x/128, c=4*blockIdx.x+group, r=blockIdx.y;
 __shared__ float upper[4][64];float v=0;
 if(c<n)for(int i=lane;i<k;i+=128){float weight=get(w,dw,c*k+i); if(sc)weight=__uint_as_float(unsigned(bf(weight*get(sc,ds,c)))<<16); v=fmaf(get(x,dx,r*k+i),weight,v); }
 if(lane>=64)upper[group][lane-64]=v;__syncthreads();
 if(lane<64){v+=upper[group][lane];for(int d=32;d;d>>=1)v+=__shfl_down_sync(~0ULL,v,d,64);
 if(!lane && c<n){int j=r*n+c;if(sc){uint16_t b=bf(v);proj[j]=b;v=__uint_as_float((unsigned)b<<16);}if(dy==0)((uint16_t*)y)[j]=bf(v);else ((float*)y)[j]=(dx==0 && dw==0)?__uint_as_float(unsigned(bf(v))<<16):v;}}
}
// One 64-lane wave per output column. Share W across six tokens while
// retaining the old two 64-lane partials and their exact reduction order.
template<int DX,int DW,bool S> __global__ void six(const void*x,const void*w,const void*sc,void*y,uint16_t*proj,int n,int k,int ds,int dy){
 int l=threadIdx.x%64,c=blockIdx.x*4+threadIdx.x/64;if(c>=n)return;
 float a[6]={},b[6]={},scale=S?get(sc,ds,c):1.f;
 for(int i=l;i<k;i+=128){float u=get(w,DW,c*k+i),v=get(w,DW,c*k+i+64);
 if(S){u=__uint_as_float(unsigned(bf(u*scale))<<16);v=__uint_as_float(unsigned(bf(v*scale))<<16);}
 #pragma unroll
 for(int r=0;r<6;r++){a[r]=fmaf(get(x,DX,r*k+i),u,a[r]);b[r]=fmaf(get(x,DX,r*k+i+64),v,b[r]);}}
 #pragma unroll
 for(int r=0;r<6;r++){float v=a[r]+b[r];for(int d=32;d;d>>=1)v+=__shfl_down_sync(~0ULL,v,d,64);
 if(!l){int j=r*n+c;if(S){uint16_t z=bf(v);proj[j]=z;v=__uint_as_float(unsigned(z)<<16);}if(dy==0)((uint16_t*)y)[j]=bf(v);else ((float*)y)[j]=(DX==0&&DW==0)?__uint_as_float(unsigned(bf(v))<<16):v;}}}

}
using E8=uint16_t __attribute__((ext_vector_type(8)));using I8=int8_t __attribute__((ext_vector_type(8)));
template<bool scaled> __global__ void six8(const uint16_t*x,const void*w,const void*sc,void*y,uint16_t*proj,int n,int k,int ds,int dy){int l=threadIdx.x%64,c=blockIdx.x*4+threadIdx.x/64;if(c>=n)return;float z[6]={},scale=scaled?get(sc,ds,c):1.f;for(int i=l*8;i<k;i+=512){E8 a;I8 b;if(scaled)b=*reinterpret_cast<const I8*>((const int8_t*)w+c*k+i);else a=*reinterpret_cast<const E8*>((const uint16_t*)w+c*k+i);float v[8];for(int j=0;j<8;j++)v[j]=__uint_as_float(unsigned(scaled?bf(b[j]*scale):a[j])<<16);for(int r=0;r<6;r++){E8 q=*reinterpret_cast<const E8*>(x+r*k+i);for(int j=0;j<8;j++)z[r]=fmaf(__uint_as_float(unsigned(q[j])<<16),v[j],z[r]);}}for(int r=0;r<6;r++){float a=z[r];for(int d=32;d;d/=2)a+=__shfl_down_sync(~0ULL,a,d,64);if(!l){int j=r*n+c;uint16_t u=bf(a);if(scaled)proj[j]=u;if(dy==0)((uint16_t*)y)[j]=u;else ((float*)y)[j]=__uint_as_float(unsigned(u)<<16);}}}
extern "C" int fixed_project(mcStream_t st,const void*x,const void*w,const void*sc,void*y,uint16_t*p,int m,int n,int k,int dx,int dw,int ds,int dy){if(!x||!w||!y||!m||!n||!k||(sc&&!p))return -1;if(m==6 && k%512==0 && dx==0 && (dw==0&&!sc || dw==2&&sc)){if(sc)six8<true><<<(n+3)/4,256,0,st>>>((const uint16_t*)x,w,sc,y,p,n,k,ds,dy);else six8<false><<<(n+3)/4,256,0,st>>>((const uint16_t*)x,w,sc,y,p,n,k,ds,dy);}else if(m==6 && k%128==0 && dx==0 && dw==0 && !sc)six<0,0,false><<<(n+3)/4,256,0,st>>>(x,w,sc,y,p,n,k,ds,dy);else if(m==6 && k%128==0 && dx==0 && dw==2 && sc)six<0,2,true><<<(n+3)/4,256,0,st>>>(x,w,sc,y,p,n,k,ds,dy);else dot<<<dim3((n+3)/4,m),512,0,st>>>(x,w,sc,y,p,n,k,dx,dw,ds,dy);return mcGetLastError();}
