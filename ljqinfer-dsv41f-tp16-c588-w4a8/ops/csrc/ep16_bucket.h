#pragma once
namespace {
__global__ void count(const long long* id,int* cnt,int rows,int e){
  int i=blockIdx.x*256+threadIdx.x;
  if(i<rows && (unsigned long long)id[i]<(unsigned)e)atomicAdd(cnt+id[i],1);
}
__global__ void prefix(const int* cnt,int* base,int e){
  __shared__ int s[512];
  int t=threadIdx.x;
  s[t]=t<e?cnt[t]:0;
  __syncthreads();
  for(int d=1;d<512;d<<=1){
    int v=t>=d?s[t-d]:0;
    __syncthreads();
    if(t>=d)s[t]+=v;
    __syncthreads();
  }
  if(t<e)base[t]=t?s[t-1]:0;
}
__global__ void scatter(const long long* id,const int* base,int* cur,int* order,int rows,int e){
  int i=blockIdx.x*256+threadIdx.x;
  if(i<rows){
    unsigned long long x=(unsigned long long)id[i];
    if(x<(unsigned)e)order[base[x]+atomicAdd(cur+x,1)]=i;
  }
}

__global__ void clear_counts(int* hist,int n){int i=blockIdx.x*256+threadIdx.x;if(i<n)hist[i]=0;}
}
