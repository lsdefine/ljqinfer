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
int main(int argc,char**argv){MPI_Init(&argc,&argv);int r,n;MPI_Comm_rank(MPI_COMM_WORLD,&r);MPI_Comm_size(MPI_COMM_WORLD,&n);if(n!=16)MPI_Abort(MPI_COMM_WORLD,2);
 int count;OK(mcGetDeviceCount(&count));if(count!=16)MPI_Abort(MPI_COMM_WORLD,5);int d=r; OK(mcSetDevice(d));size_t free,total;OK(mcMemGetInfo(&free,&total));char pci[32]={},all[16][32];OK(mcDeviceGetPCIBusId(pci,sizeof pci,d));MPI_Allgather(pci,32,MPI_CHAR,all,32,MPI_CHAR,MPI_COMM_WORLD);std::set<std::string> buses;for(auto &p:all)buses.insert(p);for(int b=0;b<8;b++)if(strcmp(all[2*b],all[2*b+1]))MPI_Abort(MPI_COMM_WORLD,6);if(buses.size()!=8)MPI_Abort(MPI_COMM_WORLD,3);
 printf("rank=%d device=%d/%d PCI=%s visible_GiB=%.1f\n",r,d,count,pci,total/1073741824.0);mcclUniqueId id;if(!r)OK(mcclGetUniqueId(&id));MPI_Bcast(&id,sizeof id,MPI_BYTE,0,MPI_COMM_WORLD);mcclComm_t comm;OK(mcclCommInitRank(&comm,16,id,r));mcStream_t s;OK(mcStreamCreate(&s));
 for(int mode:{0,1})for(int N:{5120,81920}){int K=N/16;std::vector<int>a(N),out(N);for(int i=0;i<N;i++)a[i]=r*100000+i;int*x,*y;OK(mcMalloc(&x,N*4));OK(mcMalloc(&y,N*4));OK(mcMemcpy(x,a.data(),N*4,mcMemcpyHostToDevice));
 for(int kind:{0,1}){auto call=[&](){if(!mode){int parts=kind?1:4;for(int j=0;j<parts;j++){int o=j*(N/parts);OK(mcclAllReduce(x+o,y+o,N/parts,mcclInt32,mcclSum,comm,s));}}else{int groups=kind?1:16;for(int g=0;g<groups;g++){OK(mcclGroupStart());for(int k=g*(16/groups);k<(g+1)*(16/groups);k++){int dst=(r+k)%16,src=(r-k+16)%16;OK(mcclSend(x+dst*K,K,mcclInt32,dst,comm,s));OK(mcclRecv(y+src*K,K,mcclInt32,src,comm,s));}OK(mcclGroupEnd());}}};for(int it=0;it<4;it++)call();OK(mcStreamSynchronize(s));MPI_Barrier(MPI_COMM_WORLD);double t=MPI_Wtime();for(int it=0;it<32;it++)call();OK(mcStreamSynchronize(s));t=(MPI_Wtime()-t)*1e6/32;double mx;MPI_Reduce(&t,&mx,1,MPI_DOUBLE,MPI_MAX,0,MPI_COMM_WORLD);OK(mcMemcpy(out.data(),y,N*4,mcMemcpyDeviceToHost));for(int i=0;i<N;i++)if(out[i]!=(mode?i/K*100000+r*K+i%K:12000000+16*i))MPI_Abort(MPI_COMM_WORLD,9);MPI_Barrier(MPI_COMM_WORLD);if(!r)printf("%s bytes=%d variant=%d max_rank_mean_us=%.3f verified_ranks=16\n",mode?"alltoall":"allreduce",N*4,kind,mx);}OK(mcFree(x));OK(mcFree(y));}OK(mcclCommDestroy(comm));OK(mcStreamDestroy(s));MPI_Finalize();}
