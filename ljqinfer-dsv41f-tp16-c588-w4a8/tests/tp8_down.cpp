#include <mc_runtime.h>
#include <mccl.h>
#include <mpi.h>
#include <vector>
#include <string>
#include <set>
#include <cstdio>
#include <fstream>
#include "../ops/decode/routed_dot.hpp"
#include <cstring>
#define OK(x) do{int e=(int)(x);if(e){fprintf(stderr,"rank %d %s=%d\n",r,#x,e);MPI_Abort(MPI_COMM_WORLD,1);}}while(0)
static unsigned short bits(int v){float f=v;unsigned u;memcpy(&u,&f,4);return u>>16;}
int main(int argc,char**argv){MPI_Init(&argc,&argv);int r,n;MPI_Comm_rank(MPI_COMM_WORLD,&r);MPI_Comm_size(MPI_COMM_WORLD,&n);if(n!=8)MPI_Abort(MPI_COMM_WORLD,2);
 int count;OK(mcGetDeviceCount(&count));int d=count==16?2*r:r; OK(mcSetDevice(d));size_t free,total;OK(mcMemGetInfo(&free,&total));char pci[32]={},all[8][32];OK(mcDeviceGetPCIBusId(pci,sizeof pci,d));MPI_Allgather(pci,32,MPI_CHAR,all,32,MPI_CHAR,MPI_COMM_WORLD);std::set<std::string> buses;for(auto &p:all)buses.insert(p);if(buses.size()!=8)MPI_Abort(MPI_COMM_WORLD,3);
 printf("rank=%d device=%d/%d PCI=%s visible_GiB=%.1f\n",r,d,count,pci,total/1073741824.0);mcclUniqueId id;if(!r)OK(mcclGetUniqueId(&id));MPI_Bcast(&id,sizeof id,MPI_BYTE,0,MPI_COMM_WORLD);mcclComm_t comm;OK(mcclCommInitRank(&comm,8,id,r));mcStream_t s;OK(mcStreamCreate(&s));

 constexpr int N=5120,K=2304,L=K/8;
 std::vector<unsigned char>w(N/2*K),ws(N/2*L);std::vector<signed char>x(K);
 if(!std::ifstream("down.bin",std::ios::binary).read((char*)w.data(),w.size())||!std::ifstream("x.bin",std::ios::binary).read((char*)x.data(),x.size()))MPI_Abort(MPI_COMM_WORLD,5);
 for(int n=0;n<N/2;n++)memcpy(ws.data()+n*L,w.data()+n*K+r*L,L);
 unsigned char *dw; signed char *dx; int *dy,*sum;
 OK(mcMalloc(&dw,ws.size()));OK(mcMalloc(&dx,L));OK(mcMalloc(&dy,N*4));OK(mcMalloc(&sum,N*4));OK(mcMemcpy(dw,ws.data(),ws.size(),mcMemcpyHostToDevice));OK(mcMemcpy(dx,x.data()+r*L,L,mcMemcpyHostToDevice));
 double t;for(int i=-10;i<80;i++){if(!i){OK(mcStreamSynchronize(s));MPI_Barrier(MPI_COMM_WORLD);t=MPI_Wtime();}routed_dot4<<<N/2,256,0,s>>>((unsigned*)dw,(unsigned*)dx,dy,L);OK(mcGetLastError());OK(mcclAllReduce(dy,sum,N,mcclInt32,mcclSum,comm,s));}
 OK(mcStreamSynchronize(s));t=(MPI_Wtime()-t)*1e6/80;std::vector<int>result(N);OK(mcMemcpy(result.data(),sum,N*4,mcMemcpyDeviceToHost));
 for(int n=0;n<N;n++){int ref=0;for(int k=0;k<K;k++){unsigned z=w[(n/2)*K+k];int q=n%2?z/16:z%16;ref+=(q<8?q:q-16)*x[k];}if(ref!=result[n])MPI_Abort(MPI_COMM_WORLD,6);}
 printf("rank=%d w2 full_k=%d local_k=%d exact=%d compute_reduce_us=%.3f\n",r,K,L,N,t);MPI_Barrier(MPI_COMM_WORLD);OK(mcclCommDestroy(comm));OK(mcStreamDestroy(s));MPI_Finalize();}
