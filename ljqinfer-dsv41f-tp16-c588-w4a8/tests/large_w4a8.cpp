#include <mc_runtime.h>
#include <mcblas/mcblas.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cmath>
#include "../ops/decode/routed_dot.hpp"
#include "../ops/prefill/routed_gemm.hpp"
#define CK(e) do{int rc=(int)(e);if(rc){fprintf(stderr,"%d: %s=%d\n",__LINE__,#e,rc);exit(2);}}while(0)
using namespace std;
template<class T>T* mem(size_t n){T*p;CK(mcMalloc(&p,n*sizeof(T)));return p;}
template<class F> double timed(F fn,int reps){mcEvent_t a,b;CK(mcEventCreate(&a));CK(mcEventCreate(&b));fn();CK(mcEventRecord(a,0));for(int i=0;i<reps;i++)fn();CK(mcEventRecord(b,0));CK(mcEventSynchronize(b));float ms;CK(mcEventElapsedTime(&ms,a,b));CK(mcEventDestroy(a));CK(mcEventDestroy(b));return 1000.*ms/reps;}
unsigned rng=913;unsigned rnd(){rng^=rng<<13;rng^=rng>>17;return rng^=rng<<5;}
__global__ void silu(const float*a,float*v,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)v[i]=a[i]/(1+expf(-a[i]));}
__global__ void mult(const float*v,const float*b,float*y,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)y[i]=v[i]*b[i];}
__global__ void swig(const float*a,const float*b,float*y,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)y[i]=(a[i]/(1+expf(-a[i])))*b[i];}
int main(){CK(mcSetDevice(0));size_t B=size_t(256)<<20;auto*a=mem<unsigned char>(B),*b=mem<unsigned char>(B);CK(mcMemset(a,0x7e,B));double t=timed([&]{CK(mcMemcpyAsync(b,a,B,mcMemcpyDeviceToDevice,0));},32),roof=2*B/t/1e3;vector<unsigned char>check(B);CK(mcMemcpy(check.data(),b,B,mcMemcpyDeviceToHost));if(count(check.begin(),check.end(),0x7e)!=B)return 4;printf("D2D bytes=%zu us=%.3f payload_GBs=%.2f traffic_GBs=%.2f\n",B,t,roof/2,roof);CK(mcFree(a));CK(mcFree(b));
 for(int n:{18432,18432*128}){vector<float>u(n),v(n),y(n);for(int i=0;i<n;i++){u[i]=(int(rnd()%2001)-1000)/100.f;v[i]=(int(rnd()%2001)-1000)/100.f;}auto*x=mem<float>(n),*g=mem<float>(n),*tmp=mem<float>(n),*z=mem<float>(n);CK(mcMemcpy(x,u.data(),4*n,mcMemcpyHostToDevice));CK(mcMemcpy(g,v.data(),4*n,mcMemcpyHostToDevice));for(int mode:{0,1}){double us=timed([&]{if(mode)swig<<<(n+255)/256,256>>>(x,g,z,n);else{silu<<<(n+255)/256,256>>>(x,tmp,n);mult<<<(n+255)/256,256>>>(tmp,g,z,n);}},40);CK(mcMemcpy(y.data(),z,4*n,mcMemcpyDeviceToHost));double e=0;for(int i=0;i<n;i++)e=max(e,fabs(y[i]-double(u[i])*v[i]/(1+exp(-double(u[i])))));if(!(e<2e-5))return 3;printf("swiglu n=%d mode=%d us=%.3f max_abs=%.8g\n",n,mode,us,e);}for(auto*q:{x,g,tmp,z})CK(mcFree(q));}
 const int K=5120;mcblasHandle_t h;CK(mcblasCreate(&h));for(int N:{5120,7168,18432,2048,8080}){vector<unsigned char>w(size_t(N)*K/2);for(auto &v:w)v=rnd();auto*dw=mem<unsigned char>(w.size());auto*ew=mem<signed char>(2*w.size());CK(mcMemcpy(dw,w.data(),w.size(),mcMemcpyHostToDevice));expand<<<(w.size()+255)/256,256>>>(dw,ew,N,K);for(int M:{1,4,8,128,512}){vector<signed char>x(M*K);for(auto&v:x)v=rnd();vector<int> y(M*N),ref;auto*dx=mem<signed char>(M*K);auto*dy=mem<int>(M*N);CK(mcMemcpy(dx,x.data(),x.size(),mcMemcpyHostToDevice));for(int mode:{0,1,2}){if(M>=128&&mode==1)continue;int reps=M>=128?2:12;double us=timed([&]{if(mode==2){CK(routed_gemm(h,ew,dx,dy,M,N,K));}else for(int m=0;m<M;m++){if(mode==0)routed_dot<<<N/8,256>>>(dw,dx+m*K,dy+m*N,K);else routed_dot4<<<N/2,256>>>((unsigned*)dw,(unsigned*)(dx+m*K),dy+m*N,K);}},reps);CK(mcMemcpy(y.data(),dy,4*y.size(),mcMemcpyDeviceToHost));if(mode==0)ref=y;else if(ref!=y)return 5;int samples=min(257,M*N);for(int i=0;i<samples;i++){int j=(uint64_t(i)*517093+23)%(M*N),row=j%N,m=j/N,acc=0;for(int k=0;k<K;k++){int nib=(w[(row/2)*K+k]>>(4*(row%2)))&15;acc+=((nib^8)-8)*x[m*K+k];}if(y[j]!=acc)return 6;}double bw=(double(w.size())+x.size()+4.*y.size())/us/1000;printf("M=%d N=%d K=%d mode=%d us=%.3f packed_logical_GBs=%.2f roof_pct=%.2f cpu_samples=%d cross_diff=0\n",M,N,K,mode,us,bw,100*bw/roof,samples);fflush(stdout);}CK(mcFree(dx));CK(mcFree(dy));}CK(mcFree(dw));CK(mcFree(ew));}CK(mcblasDestroy(h));}
