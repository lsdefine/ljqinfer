#include "../runtime/device.hpp"
#include <mccl.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
unsigned short bits(float v){unsigned u;memcpy(&u,&v,4);return u>>16;}
#define CL(x) do{auto s=(x);if(s!=mcclSuccess){fprintf(stderr,"%s: %s\n",#x,mcclGetErrorString(s));return 3;}}while(0)
int main(int argc,char**argv){if(argc!=3)return 1;int m=atoi(argv[1]),n=atoi(argv[2]);if((m!=8192&&m!=12288)||(n!=8&&n!=16))return 1;
 size_t k=size_t(m)*5120;std::vector<unsigned short>host(k);std::vector<int>dev(n);std::vector<mcStream_t>streams(n);std::vector<mcclComm_t>comm(n);std::vector<void*>a(n),b(n);using ljq::check;
 for(int i=0;i<n;i++){dev[i]=i*(16/n);check(mcSetDevice(dev[i]));check(mcStreamCreate(&streams[i]));check(mcMalloc(&a[i],2*k));check(mcMalloc(&b[i],2*k));std::fill(host.begin(),host.end(),bits(i+1));check(mcMemcpy(a[i],host.data(),2*k,mcMemcpyHostToDevice));}
 CL(mcclCommInitAll(comm.data(),n,dev.data()));std::vector<double>ms;
 for(int j=0;j<6;j++){auto t=std::chrono::steady_clock::now();CL(mcclGroupStart());for(int i=0;i<n;i++){check(mcSetDevice(dev[i]));CL(mcclAllReduce(a[i],b[i],k,mcclBfloat16,mcclSum,comm[i],streams[i]));}CL(mcclGroupEnd());for(int i=0;i<n;i++){check(mcSetDevice(dev[i]));check(mcStreamSynchronize(streams[i]));}if(j)ms.push_back(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count());}
 for(int i=0;i<n;i++){check(mcSetDevice(dev[i]));check(mcMemcpy(host.data(),b[i],k*2,mcMemcpyDeviceToHost));if(std::count(host.begin(),host.end(),bits(n*(n+1)/2))!=k)return 4;CL(mcclCommDestroy(comm[i]));check(mcFree(a[i]));check(mcFree(b[i]));check(mcStreamDestroy(streams[i]));}
 std::sort(ms.begin(),ms.end());printf("BF16 SUM M=%d width=5120 ranks=%d min/median/max(ms)=%.4f/%.4f/%.4f full_exact=1\n",m,n,ms.front(),ms[2],ms.back());}
