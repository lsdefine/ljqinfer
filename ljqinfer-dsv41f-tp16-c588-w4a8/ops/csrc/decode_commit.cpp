#include "ops.h"
#include <cstdint>
namespace {
using L=int64_t;using U=uint32_t;
__global__ void validate_head(const L*r,const int*pos,const L*t,L*c,U B,U S,U pages,U mp,U pt,U limit,U sources){
  int err=0;
  U err_b=B;
  for(U b=0;b<B&&!err;++b){
    const L*v=r+b*8;
    L s=v[0],start=v[1],n=v[2];
    if(v[5])err=105;
    else if(v[4]!=1&&v[4]!=0)err=101;
    else if(v[4]){
      if(s<0||s>=S||start<0||start>limit||n<0||n>6||n>limit-start||(n&&(v[3]<0||v[3]>=129280)))err=101;
      for(U j=0;j<b&&!err;++j)if(r[8*j+4]&&r[8*j]==s)err=103;
      if(!err&&pos[s]!=start)err=102;
      if(!err&&sources&&n)for(L p=start/pt;p<=(start+n-1)/pt&&!err;++p){
        L id=t[s*mp+p];
        if(id<0||id>=pages)err=104;
      }
    }
    if(err)err_b=b;
  }
  for(U b=0;b<B;++b){
    for(U k=0;k<8;++k){
      L val=r[b*8+k];
      if(k==5) val=(err && b>=err_b)?err:0;
      c[b*8+k]=val;
    }
  }
}
__global__ void validate_dup(const L*t,L*c,U B,U S,U mp,U pt){
  U lim_b=B;
  for(U b=0;b<B;++b){if(c[b*8+5]){lim_b=b;break;}}
  if(!lim_b)return;
  L ks[64],ids[64];
  int cnt=0;
  for(U b=0;b<lim_b;++b){
    const L*v=c+b*8;
    if(v[4]&&v[2]){
      L s=v[0],start=v[1],n=v[2];
      for(L p=start/pt;p<=(start+n-1)/pt&&cnt<64;++p){
        L k=s*mp+p;
        ks[cnt]=k;
        ids[cnt]=t[k];
        ++cnt;
      }
    }
  }
  if(!cnt)return;
  L total=L(S)*mp;
  bool dup=false;
  for(L j=L(blockIdx.x)*blockDim.x+threadIdx.x;j<total;j+=L(gridDim.x)*blockDim.x){
    L tj=t[j];
    for(int q=0;q<cnt;++q){
      if(tj==ids[q]&&j!=ks[q]){dup=true;break;}
    }
    if(dup)break;
  }
  if(dup)c[5]=106;
}
__global__ void validate_fin(L*c,U B){
  L err=0;
  for(U b=0;b<B;++b){if(c[b*8+5]){err=c[b*8+5];break;}}
  if(err)for(U b=0;b<B;++b)c[b*8+5]=err;
}
template<class T>__device__ void copy(L src,L sr,L dst,L dr,int width){for(int d=threadIdx.x;d<width;d+=blockDim.x)((T*)dst)[dr*width+d]=((const T*)src)[sr*width+d];}
__global__ void apply(const L*c,const L*desc,const L*t,U B,U mp,U pt,U ring,U pad){int b=blockIdx.x%B;const L*v=c+8*b,*d=desc+12*(blockIdx.x/B);if(v[5]||!v[4]||!v[2])return;L s=v[0],start=v[1],n=v[2],ratio=d[0];if(!ratio){for(int j=0;j<n;++j)copy<uint16_t>(d[1],6*b+j,d[2],s*(ring+pad)+pad+(start+j)%ring,512);return;}L rpp=pt/ratio,first=start/ratio;for(L r=first;r<(start+n)/ratio;++r){L dst=t[s*mp+r/rpp]*rpp+r%rpp;copy<uint16_t>(d[1],6*b+r-first,d[2],dst,512);copy<uint16_t>(d[3],6*b+r-first,d[4],dst,128);}if(ratio==2)for(L j=n>4?n-4:0;j<n;++j){L dst=s*4+(start+j)%4;copy<U>(d[5],6*b+j,d[7],dst,512);copy<U>(d[6],6*b+j,d[8],dst,512);}}
__global__ void publish(const L*c,int*p){const L*v=c+8*blockIdx.x;if(!v[5]&&v[4]&&v[2])p[v[0]]=v[1]+v[2];}
}
extern "C" int dec_commit_prefix(mcStream_t stream,const L*r,int*p,const L*t,const L*d,L*c,U b,U slots,U pages,U mp,U pt,U ring,U pad,U lim,U wins,U sources){
  if(!r||!p||!t||!d||!c||!b||b>32||slots<b||!pages||pt<6||pt%2||ring<144||pad<16||!lim||lim>INT32_MAX||mp!=(uint64_t(lim)+pt-1)/pt||!wins||wins>43||sources>4)return -1;
  const void*ptr[]={r,p,t,d,c};uint64_t sz[]={64ull*b,4ull*slots,8ull*slots*mp,96ull*(wins+sources),64ull*b};
  for(int i=0;i<5;++i)for(int j=0;j<i;++j){uintptr_t a=(uintptr_t)ptr[i],z=(uintptr_t)ptr[j];if(a<z?z-a<sz[i]:a-z<sz[j])return -1;}
  validate_head<<<1,1,0,stream>>>(r,p,t,c,b,slots,pages,mp,pt,lim,sources);
  if(auto e=mcGetLastError())return e;
  if(sources){
    validate_dup<<<64,256,0,stream>>>(t,c,b,slots,mp,pt);
    if(auto e=mcGetLastError())return e;
    validate_fin<<<1,1,0,stream>>>(c,b);
    if(auto e=mcGetLastError())return e;
  }else{
    validate_fin<<<1,1,0,stream>>>(c,b);
    if(auto e=mcGetLastError())return e;
  }
  apply<<<(wins+sources)*b,256,0,stream>>>(c,d,t,b,mp,pt,ring,pad);
  if(auto e=mcGetLastError())return e;
  publish<<<b,1,0,stream>>>(c,p);
  return mcGetLastError();
}
