#include <mc_runtime.h>
#include <mccl.h>
#include <mpi.h>
#include <vector>
#include <string>
#include <set>
#include <cstdio>
#include <cstring>
#define OK(x) do{int e=(int)(x);if(e){fprintf(stderr,"rank %d %s=%d\n",r,#x,e);MPI_Abort(MPI_COMM_WORLD,1);}}while(0)
static unsigned short bits(int v){float f=v;unsigned u;memcpy(&u,&f,4);return u>>16;}
int main(int argc,char**argv){MPI_Init(&argc,&argv);int r,n;MPI_Comm_rank(MPI_COMM_WORLD,&r);MPI_Comm_size(MPI_COMM_WORLD,&n);if(n!=8)MPI_Abort(MPI_COMM_WORLD,2);
 int count;OK(mcGetDeviceCount(&count));int d=count==16?2*r:r; OK(mcSetDevice(d));size_t free,total;OK(mcMemGetInfo(&free,&total));char pci[32]={},all[8][32];OK(mcDeviceGetPCIBusId(pci,sizeof pci,d));MPI_Allgather(pci,32,MPI_CHAR,all,32,MPI_CHAR,MPI_COMM_WORLD);std::set<std::string> buses;for(auto &p:all)buses.insert(p);if(buses.size()!=8)MPI_Abort(MPI_COMM_WORLD,3);
 printf("rank=%d device=%d/%d PCI=%s visible_GiB=%.1f\n",r,d,count,pci,total/1073741824.0);mcclUniqueId id;if(!r)OK(mcclGetUniqueId(&id));MPI_Bcast(&id,sizeof id,MPI_BYTE,0,MPI_COMM_WORLD);mcclComm_t comm;OK(mcclCommInitRank(&comm,8,id,r));mcStream_t s;OK(mcStreamCreate(&s));
 for(int rows:{1,16,256,1024}){int N=rows*5120;std::vector<unsigned short>a(N);for(int i=0;i<N;i++)a[i]=bits(r+i%13);unsigned short *x,*y;OK(mcMalloc(&x,N*2));OK(mcMalloc(&y,N*2));OK(mcMemcpy(x,a.data(),N*2,mcMemcpyHostToDevice));
 for(int i=0;i<10;i++)OK(mcclAllReduce(x,y,N,mcclBfloat16,mcclSum,comm,s));OK(mcStreamSynchronize(s));MPI_Barrier(MPI_COMM_WORLD);double t=MPI_Wtime();for(int i=0;i<80;i++)OK(mcclAllReduce(x,y,N,mcclBfloat16,mcclSum,comm,s));OK(mcStreamSynchronize(s));t=(MPI_Wtime()-t)*1e6/80;double mx;MPI_Reduce(&t,&mx,1,MPI_DOUBLE,MPI_MAX,0,MPI_COMM_WORLD);
 OK(mcMemcpy(a.data(),y,N*2,mcMemcpyDeviceToHost));for(int i=0;i<N;i++)if(a[i]!=bits(28+8*(i%13)))MPI_Abort(MPI_COMM_WORLD,4);MPI_Barrier(MPI_COMM_WORLD);if(!r)printf("rows=%d bytes=%d verified_ranks=8 worst_rank_mean_us=%.3f\n",rows,N*2,mx);OK(mcFree(x));OK(mcFree(y));}
 OK(mcclCommDestroy(comm));OK(mcStreamDestroy(s));MPI_Finalize();}
