#include <mc_runtime.h>
#include <mcblas/mcblas.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <fstream>
#include <cmath>
#include "../ops/decode/routed_dot.hpp"
#include "../ops/prefill/routed_gemm.hpp"
#define CHECK(op) do{int rc=(int)(op);if(rc){fprintf(stderr,"%s: %d\n",#op,rc);return 2;}}while(0)
template<class T> bool read(const char* file,std::vector<T>& v,size_t off){std::ifstream f(file,std::ios::binary);f.seekg(off);return bool(f.read((char*)v.data(),v.size()*sizeof(T)));}
int main(int argc,char**argv){if(argc!=3)return 1;const int r=atoi(argv[1]),device=atoi(argv[2]),N=288,K=5120,M=16;if(r<0||r>=8)return 1;
 std::vector<unsigned char> w(N*K/2);std::vector<signed char> x(M*K);std::vector<int> ref(M*N),out(M*N);
 if(!read("weight.bin",w,(size_t)r*N*K/2)||!read("x.bin",x,0))return 1;
 // Independent scalar oracle, radix-16 division/remainder. All ranks and rows.
 for(int m=0;m<M;m++)for(int n=0;n<N;n++){long sum=0;for(int k=0;k<K;k++){int z=w[(n/2)*K+k];int q=n%2?z/16:z%16;sum+=(q>=8?q-16:q)*x[m*K+k];}ref[m*N+n]=sum;}
 CHECK(mcSetDevice(device)); char pci[64];CHECK(mcDeviceGetPCIBusId(pci,sizeof pci,device));
 unsigned char* dw; signed char *dx,*we;int *dy;CHECK(mcMalloc(&dw,w.size()));CHECK(mcMalloc(&dx,x.size()));CHECK(mcMalloc(&we,N*K));CHECK(mcMalloc(&dy,M*N*sizeof(int)));CHECK(mcMemcpy(dw,w.data(),w.size(),mcMemcpyHostToDevice));CHECK(mcMemcpy(dx,x.data(),x.size(),mcMemcpyHostToDevice));
 expand<<<(N*K/2+255)/256,256>>>(dw,we,N,K);CHECK(mcGetLastError());mcblasHandle_t h;CHECK(mcblasCreate(&h));mcEvent_t begin,end;CHECK(mcEventCreate(&begin));CHECK(mcEventCreate(&end));
 for(int mode=0;mode<3;mode++){
  for(int j=-8;j<100;j++){if(j==0)CHECK(mcEventRecord(begin,0));if(mode==2){routed_dot4<<<N/2,256>>>((unsigned*)dw,(unsigned*)dx,dy,K);CHECK(mcGetLastError());}else if(mode==1){CHECK(routed_gemm(h,we,dx,dy,M,N,K));}else{routed_dot<<<N/8,256>>>(dw,dx,dy,K);CHECK(mcGetLastError());}}
  CHECK(mcEventRecord(end,0));CHECK(mcEventSynchronize(end));float ms;CHECK(mcEventElapsedTime(&ms,begin,end));int count=mode==1?M*N:N;CHECK(mcMemcpy(out.data(),dy,count*sizeof(int),mcMemcpyDeviceToHost));
  if(getenv("INJECT_BAD_OUTPUT"))out[0]^=1;
  for(int i=0;i<count;i++)if(out[i]!=ref[i]){fprintf(stderr,"mismatch rank=%d mode=%d i=%d gpu=%d cpu=%d\n",r,mode,i,out[i],ref[i]);return 3;}
  printf("rank=%d pci=%s mode=%s verified=%d us=%.3f\n",r,pci,mode==2?"decode_vec4":mode==1?"prefill":"decode",count,ms*10);
 }
 CHECK(mcblasDestroy(h));return 0;
}
