#include <mc_runtime.h>
using F=float; using U=unsigned short; using S=mcStream_t;
using V=int __attribute__((ext_vector_type(2)));using A=float __attribute__((ext_vector_type(4)));
__device__ U rn(F v){unsigned x=__float_as_uint(v);return (x+32767+((x>>16)&1))>>16;}
__device__ F cv(U v){return __uint_as_float((unsigned)v<<16);}
__device__ V load4(const U*p){return *(const V*)p;}
// One CTA per query token. All heads share one 32-key gather. FP32 online
// normalizer includes sink; represent P as BF16 high + low before PV MMA.
template<bool Split> __global__ void flash(const U*q,const U*kv,const F*sink,const U*bank,const long*ids,const long*positions,const long*meta,U*y,int ratio,int n,int nk,int top,F*tmp){
 int r=blockIdx.x,t=threadIdx.x,l=t%64,w=t/64,c=l%16,g=l/16,pos=positions[r],lo=max(0,max((int)meta[0],pos-127)),end=min(pos+1,(int)meta[0]+nk),local=max(0,end-lo),limit=min(n,min((int)meta[1],ratio?(pos+1)/ratio:0)),count=local+(ratio?top:0);
 __shared__ int row[32];
 __shared__ U ks[32][512],ph[4][32],pl[4][32];__shared__ F score[4][32],high[4],den[4],scale[4];
 if(t<4){high[t]=blockIdx.y?-1e30f:sink[t%4];den[t]=blockIdx.y?0:1;}
 V qq[32];if(w<2){
#pragma unroll 32
for(int u=0;u<32;u++)qq[u]=load4(q+r*2048+(c%4)*512+16*u+4*g);}
 F acc[4][4]={};for(int j0=blockIdx.y*32;j0<count;j0+=gridDim.y*32){int valid=min(count-j0,32);
 if(t<32){int j=j0+t,z=-1;if(j<local)z=lo+j-meta[0];else if(j<count){long id=ids[(long)r*top+j-local];if(id>=0 && id<limit)z=nk+id;}row[t]=z;}__syncthreads();
using Wide=int __attribute__((ext_vector_type(4)));Wide lines[4];
 #pragma unroll
 for(int a=0;a<4;a++){int i=t+512*a;int z=row[i/64],k=(i%64)*8;Wide packed={};if(z>=0)packed=*(const Wide*)((z<nk?kv+z*512:bank+(z-nk)*512)+k);lines[a]=packed;}
 #pragma unroll
 for(int a=0;a<4;a++){int i=t+512*a,k=(i%64)*8;*(Wide*)(ks[i/64]+(k^((i/64%8)*8)))=lines[a];}__syncthreads();
 if(w<2){A z={0,0,0,0};
#pragma unroll 32
for(int k=4*g;k<512;k+=16){V x=load4(ks[w*16+c]+(k^((c%8)*8))),b=qq[k/16];z=__builtin_mxc_mma_16x16x16bf16(x,b,z);}if(c<4)for(int j=0;j<4;j++)score[c][w*16+4*g+j]=z[j]*.044194173824f;}__syncthreads();
 if(t<128){int h=t/32,j=t%32;F v=row[j]>=0?score[h][j]:__uint_as_float(0xff800000u),hi=fmaxf(high[h],v);for(int off=16;off;off/=2)hi=fmaxf(hi,__shfl_xor_sync(~0ULL,hi,off,32));F a=expf(high[h]-hi),p=row[j]>=0?expf(v-hi):0,d=p;U pv=rn(p);ph[h][j]=pv;pl[h][j]=rn(p-cv(pv));for(int off=16;off;off/=2)d+=__shfl_xor_sync(~0ULL,d,off,32);if(!j){scale[h]=a;den[h]=den[h]*a+d;high[h]=hi;}}
 __syncthreads();
 
 #pragma unroll
 for(int o=0;o<4;o++){int dim=128*o+16*w+c;A a={0,0,0,0},b={0,0,0,0};V p0=load4(ph[c%4]+4*g),p1=load4(ph[c%4]+4*g+16),e0=load4(pl[c%4]+4*g),e1=load4(pl[c%4]+4*g+16);
 #pragma unroll
 for(int k=4*g;k<32;k+=16){V v={(int)(ks[k][dim^(((k)%8)*8)]|((unsigned)ks[k+1][dim^(((k+1)%8)*8)]<<16)),(int)(ks[k+2][dim^(((k+2)%8)*8)]|((unsigned)ks[k+3][dim^(((k+3)%8)*8)]<<16))};a=__builtin_mxc_mma_16x16x16bf16(v,k<16?p0:p1,a);b=__builtin_mxc_mma_16x16x16bf16(v,k<16?e0:e1,b);}if(c<4)for(int j=0;j<4;j++)acc[o][j]=acc[o][j]*scale[c]+(a[j]+b[j]);}__syncthreads();}
 if(c<4){if constexpr(Split){F*dst=tmp+((r*4+blockIdx.y)*8+c)*514;for(int o=0;o<4;o++)for(int j=0;j<4;j++)dst[128*o+w*16+4*g+j]=acc[o][j];if(!w&&!g){dst[512]=high[c];dst[513]=den[c];}}else{for(int o=0;o<4;o++)for(int j=0;j<4;j++)y[r*2048+c*512+128*o+w*16+4*g+j]=rn(acc[o][j]/den[c]);}}}
template<bool Split> __global__ void flash_ahead(const U*q,const U*kv,const F*sink,const U*bank,const long*ids,const long*positions,const long*meta,U*y,int ratio,int n,int nk,int top,F*tmp){
 int r=blockIdx.x,t=threadIdx.x,l=t%64,w=t/64,c=l%16,g=l/16,pos=positions[r],lo=max(0,max((int)meta[0],pos-127)),end=min(pos+1,(int)meta[0]+nk),local=max(0,end-lo),limit=min(n,min((int)meta[1],ratio?(pos+1)/ratio:0)),count=local+(ratio?top:0);
 // Resolve all 128 window + up to 512 selected rows once per query.
 __shared__ int slots[640];
 for(int j=t;j<640;j+=512){int k=-1;if(j<local)k=lo+j-meta[0];else if(j<count){long id=ids[(long)r*top+j-local];if(id>=0&&id<limit)k=nk+id;}slots[j]=k;}
 __shared__ U ks[32][512],ph[4][32],pl[4][32];__shared__ F score[4][32],high[4],den[4],scale[4];
 if(t<4){high[t]=blockIdx.y?-1e30f:sink[t%4];den[t]=blockIdx.y?0:1;}
 V qq[32];if(w<2){
#pragma unroll 32
for(int u=0;u<32;u++)qq[u]=load4(q+r*2048+(c%4)*512+16*u+4*g);}
 F acc[4][4]={};__syncthreads();
using Wide=int __attribute__((ext_vector_type(4)));Wide lines[4];
 #pragma unroll
 for(int a=0;a<4;a++){int i=t+512*a;int z=slots[i/64],k=(i%64)*8;Wide packed={};if(z>=0)packed=*(const Wide*)((z<nk?kv+z*512:bank+(z-nk)*512)+k);lines[a]=packed;}
for(int j0=blockIdx.y*32;j0<count;j0+=gridDim.y*32){int valid=min(count-j0,32);
 #pragma unroll
 for(int a=0;a<4;a++){int i=t+512*a,k=(i%64)*8;*(Wide*)(ks[i/64]+(k^((i/64%8)*8)))=lines[a];}
__syncthreads();

 #pragma unroll
 for(int a=0;a<4;a++){int i=t+512*a;int z=j0+32<count?slots[j0+32+i/64]:-1,k=(i%64)*8;Wide packed={};if(z>=0)packed=*(const Wide*)((z<nk?kv+z*512:bank+(z-nk)*512)+k);lines[a]=packed;}
 if(w<2){A z={0,0,0,0};
#pragma unroll 32
for(int k=4*g;k<512;k+=16){V x=load4(ks[w*16+c]+(k^((c%8)*8))),b=qq[k/16];z=__builtin_mxc_mma_16x16x16bf16(x,b,z);}if(c<4)for(int j=0;j<4;j++)score[c][w*16+4*g+j]=z[j]*.044194173824f;}__syncthreads();
 if(t<128){int h=t/32,j=t%32;F v=slots[j0+j]>=0?score[h][j]:__uint_as_float(0xff800000u),hi=fmaxf(high[h],v);for(int off=16;off;off/=2)hi=fmaxf(hi,__shfl_xor_sync(~0ULL,hi,off,32));F a=expf(high[h]-hi),p=slots[j0+j]>=0?expf(v-hi):0,d=p;U pv=rn(p);ph[h][j]=pv;pl[h][j]=rn(p-cv(pv));for(int off=16;off;off/=2)d+=__shfl_xor_sync(~0ULL,d,off,32);if(!j){scale[h]=a;den[h]=den[h]*a+d;high[h]=hi;}}
 __syncthreads();

 #pragma unroll
 for(int o=0;o<4;o++){int dim=128*o+16*w+c;A a={0,0,0,0},b={0,0,0,0};V p0=load4(ph[c%4]+4*g),p1=load4(ph[c%4]+4*g+16),e0=load4(pl[c%4]+4*g),e1=load4(pl[c%4]+4*g+16);
 #pragma unroll
 for(int k=4*g;k<32;k+=16){V v={(int)(ks[k][dim^(((k)%8)*8)]|((unsigned)ks[k+1][dim^(((k+1)%8)*8)]<<16)),(int)(ks[k+2][dim^(((k+2)%8)*8)]|((unsigned)ks[k+3][dim^(((k+3)%8)*8)]<<16))};a=__builtin_mxc_mma_16x16x16bf16(v,k<16?p0:p1,a);b=__builtin_mxc_mma_16x16x16bf16(v,k<16?e0:e1,b);}if(c<4)for(int j=0;j<4;j++)acc[o][j]=acc[o][j]*scale[c]+(a[j]+b[j]);}__syncthreads();}
 if(c<4){if constexpr(Split){F*dst=tmp+((r*4+blockIdx.y)*8+c)*514;for(int o=0;o<4;o++)for(int j=0;j<4;j++)dst[128*o+w*16+4*g+j]=acc[o][j];if(!w&&!g){dst[512]=high[c];dst[513]=den[c];}}else{for(int o=0;o<4;o++)for(int j=0;j<4;j++)y[r*2048+c*512+128*o+w*16+4*g+j]=rn(acc[o][j]/den[c]);}}}
__global__ void merge(const F*tmp,U*y){int r=blockIdx.x,h=blockIdx.y,k=threadIdx.x;const F*p=tmp+(r*32+h)*514;float hi=p[512];for(int j=1;j<4;j++)hi=fmaxf(hi,p[j*4112+512]);float a=0,d=0;for(int j=0;j<4;j++){float s=expf(p[j*4112+512]-hi);a+=s*p[j*4112+k];d+=s*p[j*4112+513];}y[(r*4+h)*512+k]=rn(a/d);}
extern "C" int direct_flash(U*q,U*kv,F*sink,U*bank,long*ids,long*pos,long*meta,U*y,int ratio,int n,int nk,int top,int m,F*tmp,S st){if(tmp){flash<true><<<dim3(m,4),512,0,st>>>(q,kv,sink,bank,ids,pos,meta,y,ratio,n,nk,top,tmp);merge<<<dim3(m,4),512,0,st>>>(tmp,y);}else if(m>=256 && top<=512)flash_ahead<false><<<m,512,0,st>>>(q,kv,sink,bank,ids,pos,meta,y,ratio,n,nk,top,nullptr);else flash<false><<<m,512,0,st>>>(q,kv,sink,bank,ids,pos,meta,y,ratio,n,nk,top,nullptr);return mcGetLastError();}
