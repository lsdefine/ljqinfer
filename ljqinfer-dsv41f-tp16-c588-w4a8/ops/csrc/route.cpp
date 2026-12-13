#include "ops.h"
// Logits = router projection / temperature. Selection bias must NOT enter probability.
__global__ void top6(const unsigned short* logit,const float* bias,int* ids,float* prob){
 int r=blockIdx.x,t=threadIdx.x;__shared__ float score[512],cand[512],v[256];__shared__ int id[256];
 for(int e=t;e<512;e+=256){float x=e<384?__uint_as_float(unsigned(logit[r*384+e])<<16):0.f;float a=sqrtf(fmaxf(x,0.f)+log1pf(expf(-fabsf(x))));score[e]=a;cand[e]=e<384?a+bias[e]:__uint_as_float(0xff800000u);}
 __syncthreads();for(int j=0;j<6;j++){
 int a=cand[t]>=cand[t+256]?t:t+256;v[t]=cand[a];id[t]=a;__syncthreads();
 for(int s=128;s;s/=2){if(t<s && (v[t+s]>v[t] || (v[t+s]==v[t] && id[t+s]<id[t]))){v[t]=v[t+s];id[t]=id[t+s];}__syncthreads();}
 if(t==0){ids[r*6+j]=id[0];prob[r*6+j]=score[id[0]];cand[id[0]]=__uint_as_float(0xff800000u);}__syncthreads();}
 if(t==0){float sum=0;for(int j=0;j<6;j++)sum+=prob[r*6+j];for(int j=0;j<6;j++)prob[r*6+j]=1.5f*(prob[r*6+j]/(sum+1.e-20f));}}
__global__ void histogram(const int* ids,int* tiles,int n){int b=blockIdx.x,t=threadIdx.x;__shared__ int h[384];for(int i=t;i<384;i+=256)h[i]=0;__syncthreads();int j=b*256+t;if(j<n)atomicAdd(h+ids[j],1);__syncthreads();for(int i=t;i<384;i+=256)tiles[b*384+i]=h[i];}
__global__ void starts(int* tiles,int* counts,int blocks){int e=threadIdx.x;__shared__ int total[384];if(e<384){int s=0;for(int b=0;b<blocks;b++){int n=tiles[b*384+e];tiles[b*384+e]=s;s+=n;}total[e]=counts[e]=s;}__syncthreads();if(e<384){int base=0;for(int i=0;i<e;i++)base+=total[i];for(int b=0;b<blocks;b++)tiles[b*384+e]+=base;}}
__global__ void stable(const int* ids,const int* tiles,int* order,int n){int j=blockIdx.x*256+threadIdx.x;__shared__ int h[256];h[threadIdx.x]=j<n?ids[j]:-1;__syncthreads();if(j<n){int e=h[threadIdx.x],at=tiles[blockIdx.x*384+e];for(int i=0;i<threadIdx.x;i++)at+=(h[i]==e);order[at]=j;}}
extern "C" int ljq_route384(const unsigned short* logits,const float* bias,int* ids,float* p,int* counts,int* tiles,int* order,int m,mcStream_t st){if(m<1||m>12288)return -1;int n=6*m,b=(n+255)/256;top6<<<m,256,0,st>>>(logits,bias,ids,p);histogram<<<b,256,0,st>>>(ids,tiles,n);starts<<<1,384,0,st>>>(tiles,counts,b);stable<<<b,256,0,st>>>(ids,tiles,order,n);return mcGetLastError();}

