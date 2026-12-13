#include "ops.h"
namespace {
using F=float; using U=unsigned short; using S=mcStream_t;
using V=int __attribute__((ext_vector_type(2)));using A=float __attribute__((ext_vector_type(4)));
__device__ U rn(F v){unsigned x=__float_as_uint(v);return (x+32767+((x>>16)&1))>>16;}
__device__ F cv(U v){return __uint_as_float((unsigned)v<<16);}
__device__ V load4(const U*p){return *(const V*)p;}
// One CTA per query token. All heads share one 32-key gather. FP32 online
// normalizer includes sink; represent P as BF16 high + low before PV MMA.
template<bool Sparse,bool Low=true,bool Parallel=false> __global__ void flash(const U*q,const U*kv,const U*ring,const F*sink,const U*bank,const int*tab,const int*ids,U*y,int start,int ratio,int n,int page){
 int r=blockIdx.x,t=threadIdx.x,l=t%64,w=t/64,c=l%16,g=l/16,pos=start+r,lo=max(0,pos-127),local=pos-lo+1,count=local+(Sparse?min(512,min(n,(pos+1)/ratio)):0);
 __shared__ U qs[8][512],ks[32][512],ph[8][32],pl[8][32];__shared__ F score[8][32],high[8],den[8],scale[8];
 for(int i=t;i<4096;i+=256)qs[i/512][i%512]=q[r*4096+i];if(t<8){high[t]=sink[t];den[t]=1;}
 F acc[8][4]={};for(int j0=0;j0<count;j0+=32){int valid=min(count-j0,32);
 for(int i=t;i<32*64;i+=256){int j=j0+i/64,k=i%64*8;using wide=int __attribute__((ext_vector_type(4)));wide packed={};if(j<count){if(j<local){int z=lo+j;const U* a=(z<start?ring+(16+z%144)*512:kv+(z-start)*512)+k;packed=*(const wide*)a;}else{int z=ids[r*512+j-local];packed=*(const wide*)(bank+(tab[z/page]*page+z%page)*512+k);}}*(wide*)(ks[i/64]+(k^((i/64%8)*8)))=packed;}__syncthreads();
 if(w<2){A z={0,0,0,0};for(int k=4*g;k<512;k+=16){V x=load4(ks[w*16+c]+(k^((c%8)*8))),b=load4(qs[c%8]+k);z=__builtin_mxc_mma_16x16x16bf16(x,b,z);}if(c<8)for(int j=0;j<4;j++)score[c][w*16+4*g+j]=z[j]*.044194173824f;}__syncthreads();
 if constexpr(Sparse){int h=t/32,j=t%32;F v=j<valid?score[h][j]:__uint_as_float(0xff800000u),hi=fmaxf(high[h],v);for(int off=16;off;off/=2)hi=fmaxf(hi,__shfl_xor_sync(~0ULL,hi,off,32));F a=expf(high[h]-hi),p=j<valid?expf(v-hi):0,d=p;U pv=rn(p);ph[h][j]=pv;pl[h][j]=rn(p-cv(pv));for(int off=16;off;off/=2)d+=__shfl_xor_sync(~0ULL,d,off,32);if(!j){scale[h]=a;den[h]=den[h]*a+d;high[h]=hi;}}
 else if constexpr(Parallel){int h=t/32,j=t%32;F hi=fmaxf(high[h],j<valid?score[h][j]:__uint_as_float(0xff800000u));for(int d=16;d;d/=2)hi=fmaxf(hi,__shfl_xor_sync(~0ull,hi,d,32));F p=j<valid?expf(score[h][j]-hi):0;score[h][j]=p;ph[h][j]=rn(p);pl[h][j]=rn(p-cv(ph[h][j]));__syncthreads();if(!j){F a=expf(high[h]-hi),d=den[h]*a;for(int k=0;k<32;k++)d+=score[h][k];high[h]=hi;den[h]=d;scale[h]=a;}}else if(t<8){F hi=high[t];for(int j=0;j<valid;j++)hi=fmaxf(hi,score[t][j]);F a=expf(high[t]-hi),d=den[t]*a;for(int j=0;j<32;j++){F p=j<valid?expf(score[t][j]-hi):0;d+=p;U v=rn(p);ph[t][j]=v;pl[t][j]=rn(p-cv(v));}scale[t]=a;den[t]=d;high[t]=hi;}__syncthreads();
 for(int o=0;o<8;o++){int dim=64*o+16*w+c;A a={0,0,0,0},b={0,0,0,0};for(int k=4*g;k<32;k+=16){V v={(int)(ks[k][dim^(((k)%8)*8)]|((unsigned)ks[k+1][dim^(((k+1)%8)*8)]<<16)),(int)(ks[k+2][dim^(((k+2)%8)*8)]|((unsigned)ks[k+3][dim^(((k+3)%8)*8)]<<16))};a=__builtin_mxc_mma_16x16x16bf16(v,load4(ph[c%8]+k),a);if constexpr(Low)b=__builtin_mxc_mma_16x16x16bf16(v,load4(pl[c%8]+k),b);}if(c<8)for(int j=0;j<4;j++)acc[o][j]=acc[o][j]*scale[c]+(a[j]+b[j]);}__syncthreads();}
 if(c<8)for(int o=0;o<8;o++)for(int j=0;j<4;j++)y[r*4096+c*512+64*o+w*16+4*g+j]=rn(acc[o][j]/den[c]);}
__device__ unsigned score_rank(F x){unsigned u=__float_as_uint(x==0?0.f:x);return ~(u>>31?~u:u^0x80000000u);}
template<int N> __global__ void top_positions(const U*q,const U*w,const U*bank,const int*tab,int page,int*out,int start,int ratio,int n){
 int r=blockIdx.x,t=threadIdx.x,lim=min(n,(start+r+1)/ratio);out+=r*512;
 if(lim<=512){for(int i=t;i<512;i+=256)out[i]=i<lim?i:-1;return;}
 constexpr int W=N/256;unsigned rank[W];for(int j=0;j<W;j++){int i=t*W+j;rank[j]=~0u;if(i<lim){const U*key=bank+(tab[i/page]*page+i%page)*128;float v=0;for(int h=0;h<4;h++){float d=0;for(int k=0;k<128;k++)d+=cv(q[r*512+h*128+k])*cv(key[k]);v+=fmaxf(0.f,d)*cv(w[r*4+h]);}rank[j]=score_rank(v);}}
 __shared__ int hist[256],cut,need,better[256],equal[256];unsigned prefix=0,mask=0;if(t==0)need=512;
 for(int shift=24;shift>=0;shift-=8){hist[t]=0;__syncthreads();for(int j=0;j<W;j++)if(t*W+j<lim&&(rank[j]&mask)==prefix)atomicAdd(hist+((rank[j]>>shift)&255),1);__syncthreads();
 if(t==0){int k=need,b=0;while(k>hist[b])k-=hist[b++];cut=b;need=k;}__syncthreads();prefix|=(unsigned)cut<<shift;mask|=255u<<shift;__syncthreads();}
 int a=0,b=0;for(int j=0;j<W;j++)if(t*W+j<lim){a+=rank[j]<prefix;b+=rank[j]==prefix;}better[t]=a;equal[t]=b;__syncthreads();
 if(!t){int p=0,q=0;for(int i=0;i<256;i++){int x=better[i],y=equal[i];better[i]=p;equal[i]=q;p+=x;q+=y;}}__syncthreads();
 int e=equal[t],off=better[t]+min(need,e);for(int j=0;j<W;j++)if(t*W+j<lim&&(rank[j]<prefix||(rank[j]==prefix&&e++<need)))out[off++]=t*W+j;
}
template<int N> __global__ void from_scores(const float*z,int*out,int start,int ratio,int n){
 int r=blockIdx.x,t=threadIdx.x,lim=min(n,(start+r+1)/ratio);out+=r*512;
 if(lim<=512){for(int i=t;i<512;i+=256)out[i]=i<lim?i:-1;return;}
 constexpr int W=N/256;unsigned rank[W];for(int j=0;j<W;j++){int i=t*W+j;rank[j]=~0u;if(i<lim)rank[j]=score_rank(z[r*n+i]);}
 __shared__ int hist[256],cut,need,better[256],equal[256];unsigned prefix=0,mask=0;if(t==0)need=512;
 for(int shift=24;shift>=0;shift-=8){hist[t]=0;__syncthreads();for(int j=0;j<W;j++)if(t*W+j<lim&&(rank[j]&mask)==prefix)atomicAdd(hist+((rank[j]>>shift)&255),1);__syncthreads();
 if(t==0){int k=need,b=0;while(k>hist[b])k-=hist[b++];cut=b;need=k;}__syncthreads();prefix|=(unsigned)cut<<shift;mask|=255u<<shift;__syncthreads();}
 int a=0,b=0;for(int j=0;j<W;j++)if(t*W+j<lim){a+=rank[j]<prefix;b+=rank[j]==prefix;}better[t]=a;equal[t]=b;__syncthreads();
 if(!t){int p=0,q=0;for(int i=0;i<256;i++){int x=better[i],y=equal[i];better[i]=p;equal[i]=q;p+=x;q+=y;}}__syncthreads();
 int e=equal[t],off=better[t]+min(need,e);for(int j=0;j<W;j++)if(t*W+j<lim&&(rank[j]<prefix||(rank[j]==prefix&&e++<need)))out[off++]=t*W+j;
}
}
extern "C" int ljq_sparse(const U*q,const U*kv,const U*ring,const F*sink,const U*bank,const int*tab,const int*ids,U*y,int start,int ratio,int m,int n,int page,S st){if(m<1||start<0||ratio<1||page<1||n<1)return -1;flash<true><<<m,256,0,st>>>(q,kv,ring,sink,bank,tab,ids,y,start,ratio,n,page);return mcGetLastError();}
extern "C" int ljq_index(const U*q,const U*w,const U*bank,const int*tab,int*ids,int start,int ratio,int m,int n,int page,S st){if(start<0||m<1||n<1||n>8192||page<1||ratio<1)return -1;
#define SELECT(N) top_positions<N><<<m,256,0,st>>>(q,w,bank,tab,page,ids,start,ratio,n)
if(n<=1024)SELECT(1024);else if(n<=2048)SELECT(2048);else if(n<=4096)SELECT(4096);else SELECT(8192);return mcGetLastError();}

namespace {__global__ void local_score(const float*dot,const U*w,float*z,int n){int row=blockIdx.y,j=blockIdx.x*256+threadIdx.x;if(j<n){float x=0;for(int h=0;h<4;h++)x+=fmaxf(0,dot[(row*4+h)*n+j])*cv(w[row*4+h]);z[row*n+j]=x;}}}
extern "C" int ljq_index32(GemmPlan* plan,const U*q,const U*w,const U*dense_keys,float*dot,float*z,int*out,int start,int ratio,int m,int n,void*ws,mcclComm_t comm,S st){if(!plan||!comm||m<1||n<1||n>8192||start<0||ratio<1)return -1;int rc=ljq_gemm(plan,dense_keys,q,dot,ws,st);if(rc)return rc;local_score<<<dim3((n+255)/256,m),256,0,st>>>(dot,w,z,n);rc=mcclAllReduce(z,z,m*n,mcclFloat,mcclSum,comm,st);if(rc)return rc;
#define RAD(N) from_scores<N><<<m,256,0,st>>>(z,out,start,ratio,n)
if(n<=1024)RAD(1024);else if(n<=2048)RAD(2048);else if(n<=4096)RAD(4096);else RAD(8192);return mcGetLastError();}
extern "C" int ljq_decode_swa(const U*q,const U*kv,const U*ring,const F*sink,U*y,int start,int m,S st){if(m<1||start<0)return -1;flash<false><<<m,256,0,st>>>(q,kv,ring,sink,nullptr,nullptr,nullptr,y,start,1,0,1);return mcGetLastError();}
extern "C" int ljq_index32_events(GemmPlan* plan,const U*q,const U*w,const U*dense_keys,float*dot,float*z,int*out,int start,int ratio,int m,int n,void*ws,mcclComm_t comm,S st,mcEvent_t*ev){if(!plan||!comm||m<1||n<1||n>8192||start<0||ratio<1)return -1;if(ev)mcEventRecord(ev[0],st);int rc=ljq_gemm(plan,dense_keys,q,dot,ws,st);if(rc)return rc;local_score<<<dim3((n+255)/256,m),256,0,st>>>(dot,w,z,n);if(ev)mcEventRecord(ev[1],st);rc=mcclAllReduce(z,z,m*n,mcclFloat,mcclSum,comm,st);if(rc)return rc;
if(ev)mcEventRecord(ev[2],st);
#define RAD(N) from_scores<N><<<m,256,0,st>>>(z,out,start,ratio,n)
if(n<=1024)RAD(1024);else if(n<=2048)RAD(2048);else if(n<=4096)RAD(4096);else RAD(8192);if(ev)mcEventRecord(ev[3],st);return mcGetLastError();}

extern "C" int ljq_sparse_one(const U*q,const U*kv,const U*ring,const F*sink,const U*bank,const int*tab,const int*ids,U*y,int start,int ratio,int m,int n,int page,S st){if(m<1||start<0||ratio<1||page<1||n<1)return -1;flash<true,false><<<m,256,0,st>>>(q,kv,ring,sink,bank,tab,ids,y,start,ratio,n,page);return mcGetLastError();}
extern "C" int ljq_sparse_wave(const U*q,const U*kv,const U*ring,const F*sink,const U*bank,const int*tab,const int*ids,U*y,int start,int ratio,int m,int n,int page,S st){if(m<1||start<0||ratio<1||page<1||n<1)return -1;flash<true,true,true><<<m,256,0,st>>>(q,kv,ring,sink,bank,tab,ids,y,start,ratio,n,page);return mcGetLastError();}
namespace {
template<bool Sparse,bool Low=true,bool Parallel=false> __global__ void split_flash(const U*q,const U*kv,const U*ring,const F*sink,const U*bank,const int*tab,const int*ids,F*y,int start,int ratio,int n,int page){
 int r=blockIdx.x,t=threadIdx.x,l=t%64,w=t/64,c=l%16,g=l/16,pos=start+r,lo=max(0,pos-127),local=pos-lo+1,count=local+(Sparse?min(512,min(n,(pos+1)/ratio)):0);
 __shared__ U qs[8][512],ks[32][512],ph[8][32],pl[8][32];__shared__ F score[8][32],high[8],den[8],scale[8];
 for(int i=t;i<4096;i+=256)qs[i/512][i%512]=q[r*4096+i];if(t<8){high[t]=blockIdx.y?-1.e30f:sink[t];den[t]=blockIdx.y?0:1;}
 F acc[8][4]={};for(int j0=32*blockIdx.y;j0<count;j0+=32*gridDim.y){int valid=min(count-j0,32);
 for(int i=t;i<32*64;i+=256){int j=j0+i/64,k=i%64*8;using wide=int __attribute__((ext_vector_type(4)));wide packed={};if(j<count){if(j<local){int z=lo+j;const U* a=(z<start?ring+(16+z%144)*512:kv+(z-start)*512)+k;packed=*(const wide*)a;}else{int z=ids[r*512+j-local];packed=*(const wide*)(bank+(tab[z/page]*page+z%page)*512+k);}}*(wide*)(ks[i/64]+(k^((i/64%8)*8)))=packed;}__syncthreads();
 if(w<2){A z={0,0,0,0};for(int k=4*g;k<512;k+=16){V x=load4(ks[w*16+c]+(k^((c%8)*8))),b=load4(qs[c%8]+k);z=__builtin_mxc_mma_16x16x16bf16(x,b,z);}if(c<8)for(int j=0;j<4;j++)score[c][w*16+4*g+j]=z[j]*.044194173824f;}__syncthreads();
 if constexpr(Sparse){int h=t/32,j=t%32;F v=j<valid?score[h][j]:__uint_as_float(0xff800000u),hi=fmaxf(high[h],v);for(int off=16;off;off/=2)hi=fmaxf(hi,__shfl_xor_sync(~0ULL,hi,off,32));F a=expf(high[h]-hi),p=j<valid?expf(v-hi):0,d=p;U pv=rn(p);ph[h][j]=pv;pl[h][j]=rn(p-cv(pv));for(int off=16;off;off/=2)d+=__shfl_xor_sync(~0ULL,d,off,32);if(!j){scale[h]=a;den[h]=den[h]*a+d;high[h]=hi;}}
 else if constexpr(Parallel){int h=t/32,j=t%32;F hi=fmaxf(high[h],j<valid?score[h][j]:__uint_as_float(0xff800000u));for(int d=16;d;d/=2)hi=fmaxf(hi,__shfl_xor_sync(~0ull,hi,d,32));F p=j<valid?expf(score[h][j]-hi):0;score[h][j]=p;ph[h][j]=rn(p);pl[h][j]=rn(p-cv(ph[h][j]));__syncthreads();if(!j){F a=expf(high[h]-hi),d=den[h]*a;for(int k=0;k<32;k++)d+=score[h][k];high[h]=hi;den[h]=d;scale[h]=a;}}else if(t<8){F hi=high[t];for(int j=0;j<valid;j++)hi=fmaxf(hi,score[t][j]);F a=expf(high[t]-hi),d=den[t]*a;for(int j=0;j<32;j++){F p=j<valid?expf(score[t][j]-hi):0;d+=p;U v=rn(p);ph[t][j]=v;pl[t][j]=rn(p-cv(v));}scale[t]=a;den[t]=d;high[t]=hi;}__syncthreads();
 for(int o=0;o<8;o++){int dim=64*o+16*w+c;A a={0,0,0,0},b={0,0,0,0};for(int k=4*g;k<32;k+=16){V v={(int)(ks[k][dim^(((k)%8)*8)]|((unsigned)ks[k+1][dim^(((k+1)%8)*8)]<<16)),(int)(ks[k+2][dim^(((k+2)%8)*8)]|((unsigned)ks[k+3][dim^(((k+3)%8)*8)]<<16))};a=__builtin_mxc_mma_16x16x16bf16(v,load4(ph[c%8]+k),a);if constexpr(Low)b=__builtin_mxc_mma_16x16x16bf16(v,load4(pl[c%8]+k),b);}if(c<8)for(int j=0;j<4;j++)acc[o][j]=acc[o][j]*scale[c]+(a[j]+b[j]);}__syncthreads();}
 F*dst=y+((r*gridDim.y+blockIdx.y)*8+c)*514;if(c<8){for(int o=0;o<8;o++)for(int j=0;j<4;j++)dst[64*o+w*16+4*g+j]=acc[o][j];if(!w&&!g){dst[512]=high[c];dst[513]=den[c];}}}
__global__ void merge(const F*scratch,U*y,int parts){int r=blockIdx.x,h=blockIdx.y,k=threadIdx.x;const F*src=scratch+(r*parts*8+h)*514;F hi=-1e30f,d=0,a=0;for(int j=0;j<parts;j++)hi=fmaxf(hi,src[j*4112+512]);for(int j=0;j<parts;j++){F s=expf(src[j*4112+512]-hi);d+=s*src[j*4112+513];a+=s*src[j*4112+k];}y[(r*8+h)*512+k]=rn(a/d);}}
extern "C" int ljq_sparse_split(const U*q,const U*kv,const U*ring,const F*sink,const U*bank,const int*tab,const int*ids,U*y,int start,int ratio,int m,int n,int page,F*tmp,S s){split_flash<true><<<dim3(m,4),256,0,s>>>(q,kv,ring,sink,bank,tab,ids,tmp,start,ratio,n,page);merge<<<dim3(m,8),512,0,s>>>(tmp,y,4);return mcGetLastError();}
