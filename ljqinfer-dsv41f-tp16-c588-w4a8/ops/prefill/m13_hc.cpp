#include <mcr/mc_runtime.h>
#include <stdint.h>
namespace {
using U=uint16_t;
__device__ float cv(U v){return __uint_as_float((unsigned)v<<16);}
__device__ U rn(float f){unsigned u=__float_as_uint(f);return (u+32767+((u>>16)&1))>>16;}
// All four destinations reuse the four residual loads and the sublayer value.
__global__ void finish(const U*y,const U*h,const float*p,const float*c,U*out){
 int r=blockIdx.y,j=blockIdx.x*256+threadIdx.x; h+=r*20480+j;out+=r*20480+j;
 float a=cv(h[0]),b=cv(h[5120]),d=cv(h[10240]),e=cv(h[15360]),v=cv(y[r*5120+j]);c+=r*16;p+=r*4;
 #pragma unroll
 for(int k=0;k<4;k++)out[k*5120]=rn(((a*c[k]+b*c[4+k])+d*c[8+k])+e*c[12+k]+v*p[k]);
}
// One thread owns one row: no warp/barrier dependencies in the 20 sweeps.
__global__ void gates(const float*z,const float*st,const float*s,const float*b,float*p,float*q,float*c,int n,float eps){
 int r=blockIdx.x*64+threadIdx.x;if(r>=n)return;z+=r*24;float sf=st?st[r]:1.f;float a[4][4];
 #pragma unroll
 for(int i=0;i<4;i++){p[4*r+i]=1.f/(1.f+expf(-((z[i]*sf)*s[0]+b[i])))+eps;q[4*r+i]=2.f/(1.f+expf(-((z[4+i]*sf)*s[1]+b[4+i])));float hi=-__builtin_inff(),sum=0;
 #pragma unroll
 for(int j=0;j<4;j++){int k=8+4*i+j;a[i][j]=(z[k]*sf)*s[2]+b[k];hi=fmaxf(hi,a[i][j]);}
 #pragma unroll
 for(int j=0;j<4;j++){a[i][j]=expf(a[i][j]-hi);sum+=a[i][j];}
 #pragma unroll
 for(int j=0;j<4;j++)a[i][j]=a[i][j]/sum+eps;}
 for(int sweep=0;sweep<20;sweep++){
 if(sweep){
 #pragma unroll
 for(int i=0;i<4;i++){float v=a[i][0]+a[i][1]+a[i][2]+a[i][3]+eps;
 #pragma unroll
 for(int j=0;j<4;j++)a[i][j]/=v;}}
 #pragma unroll
 for(int j=0;j<4;j++){float v=a[0][j]+a[1][j]+a[2][j]+a[3][j]+eps;
 #pragma unroll
 for(int i=0;i<4;i++)a[i][j]/=v;}}
 #pragma unroll
 for(int i=0;i<4;i++)for(int j=0;j<4;j++)c[16*r+4*i+j]=a[i][j];
}
}
extern "C" int hc4_finish(const U*y,const U*h,const float*p,const float*c,U*out,int n,mcStream_t st){finish<<<dim3(20,n),256,0,st>>>(y,h,p,c,out);return mcGetLastError();}
extern "C" int hc4_gates(const float*z,const float*s,const float*b,float*p,float*q,float*c,int n,float eps,mcStream_t st){gates<<<(n+63)/64,64,0,st>>>(z,nullptr,s,b,p,q,c,n,eps);return mcGetLastError();}

extern "C" int scaled_gates(const float*z,const float*st,const float*s,const float*b,float*p,float*q,float*c,int n,float eps,mcStream_t stream){gates<<<(n+63)/64,64,0,stream>>>(z,st,s,b,p,q,c,n,eps);return mcGetLastError();}

// Preserve BF16 collapse and the 256-lane RMS reduction tree.
__global__ void collapse4(const U*x,const float*p,const void*wt,U*y,int k,int wf,float eps){
 int t=threadIdx.x,r=blockIdx.x; x+=r*20480;p+=r*4;float vals[20],ss=0;__shared__ float z[256];
 using Q=U __attribute__((ext_vector_type(4)));__shared__ U packed[5120];
 #pragma unroll
 for(int i=0;i<5;i++){int j=4*t+1024*i;Q a=*(const Q*)(x+j),b=*(const Q*)(x+j+5120),c=*(const Q*)(x+j+10240),d=*(const Q*)(x+j+15360),y4;
 #pragma unroll
 for(int u=0;u<4;u++)y4[u]=rn(__fadd_rn(__fadd_rn(__fadd_rn(__fmul_rn(cv(a[u]),p[0]),__fmul_rn(cv(b[u]),p[1])),__fmul_rn(cv(c[u]),p[2])),__fmul_rn(cv(d[u]),p[3])));*(Q*)(packed+j)=y4;}__syncthreads();
 #pragma unroll
 for(int i=0;i<20;i++){float v=cv(packed[t+256*i]);vals[i]=v;ss+=v*v;}z[t]=ss;__syncthreads();for(int h=128;h;h/=2){if(t<h)z[t]+=z[t+h];__syncthreads();}float sc=rsqrtf(z[0]/k+eps);
 #pragma unroll
 for(int i=0;i<20;++i){int j=t+256*i;float w=wf?((const float*)wt)[j]:cv(((const U*)wt)[j]);y[r*5120+j]=rn((vals[i]*sc)*w);}}
extern "C" int hc4_collapse(const U*x,const float*p,const void*w,U*y,int m,int wf,float eps,mcStream_t st){collapse4<<<m,256,0,st>>>(x,p,w,y,5120,wf,eps);return mcGetLastError();}

// Reuse four input rows and four weight columns; retain the fixed 256-lane reduction tree.
__global__ void project4x4(const U*x,const float*w,float*z,float*stats,int rows,float eps){
 int t=threadIdx.x,r=4*blockIdx.y,c=4*blockIdx.x;
 float acc[4][4]={}; __shared__ float tmp[4][4][256];
 #pragma unroll 2
 for(int d=t;d<20480;d+=256){float a[4],b[4];
 #pragma unroll
 for(int j=0;j<4;j++){a[j]=cv(x[(r+j)*20480+d]);if(c<24)b[j]=w[(c+j)*20480+d];}
 #pragma unroll
 for(int i=0;i<4;i++){
 #pragma unroll
 for(int j=0;j<4;j++){if(c<24)acc[i][j]=fmaf(a[i],b[j],acc[i][j]);else if(!j)acc[i][0]=fmaf(a[i],a[i],acc[i][0]);}}
 }
 #pragma unroll
 for(int i=0;i<4;i++)for(int j=0;j<4;j++)tmp[i][j][t]=acc[i][j];__syncthreads();
 for(int k=128;k;k/=2){if(t<k){
 #pragma unroll
 for(int i=0;i<4;i++)for(int j=0;j<4;j++)tmp[i][j][t]+=tmp[i][j][t+k];}__syncthreads();}
 if(t<16){int i=t/4,j=t%4;if(c<24)z[(r+i)*24+c+j]=tmp[i][j][0];else if(!j)stats[r+i]=rsqrtf(tmp[i][0][0]/20480+eps);}}
extern "C" int hc4_project(mcStream_t s,const U*x,const float*w,float*z,float*stats,int rows,float eps){if(rows<4||rows%4)return -1;project4x4<<<dim3(7,rows/4),256,0,s>>>(x,w,z,stats,rows,eps);return mcGetLastError();}
