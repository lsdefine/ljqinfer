#include <cstdint>
#include <time.h>
#include <sched.h>
static uint64_t ns(){timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec*1000000000ull+t.tv_nsec;}
extern "C" int step(uint64_t*p,uint64_t seq,int rank,int cancel){if(!seq||seq>=(1ull<<62)||rank<0||rank>=16)return -1;auto q=p+8*(seq%64);if(!rank){__atomic_store_n(q,seq*2+(cancel!=0),__ATOMIC_RELEASE);return !!cancel;}auto start=ns();for(unsigned i=0;;i++){auto v=__atomic_load_n(q,__ATOMIC_ACQUIRE);if(v/2==seq)return v&1;if(v/2>seq)return -2;if((i&255)==255){if(ns()-start>5000000000ull)return -3;sched_yield();}}}
#include <cstdint>
#include <cstring>
#include <cmath>
extern "C" int gather(const uint64_t* ids,int n,const char*w,const char*s,size_t rows,int width,char*out,size_t cap){if(n<1||n>576||cap<size_t(n)*288||(width!=1&&width!=4))return -1;for(int i=0;i<n;i++)if(ids[i]>=rows)return -2;for(int i=0;i<n;i++){auto k=ids[i];memcpy(out+256*i,w+256*k,256);auto d=out+256*n+32*i;if(width==4)memcpy(d,s+32*k,32);else for(int j=0;j<8;j++){unsigned v=(unsigned char)s[8*k+j];uint32_t u=v==255?0x7fc00000:v?v<<23:0x00400000;memcpy(d+4*j,&u,4);}}return n;}
