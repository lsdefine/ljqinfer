#include <mcr/mc_runtime.h>
using I4=int __attribute__((ext_vector_type(4)));
namespace {
__global__ void count(const long long* id,int* cnt,int rows,int e){int i=blockIdx.x*256+threadIdx.x;if(i<rows && (unsigned long long)id[i]<(unsigned)e)atomicAdd(cnt+id[i],1);}
// Device exclusive scan, bounded by the released 384-expert geometry.
__global__ void prefix(const int* cnt,int* base,int e){
 __shared__ int a[512]; int i=threadIdx.x; a[i]=i<e?cnt[i]:0; __syncthreads();
 for(int d=1;d<512;d*=2){int x=i>=d?a[i-d]:0; __syncthreads(); a[i]+=x; __syncthreads();}
 if(i<e)base[i]=a[i]-cnt[i];
}
__global__ void scatter(const long long* id,const int* base,int* cursor,int* order,int rows,int e){int i=blockIdx.x*256+threadIdx.x;if(i<rows && (unsigned long long)id[i]<(unsigned)e)order[base[id[i]]+atomicAdd(cursor+id[i],1)]=i;}
__device__ unsigned pack(int v){int a=(v&15)-((v&8)<<1),b=((v>>4)&15)-((v&128)>>3),c=((v>>8)&15)-((v&2048)>>7),d=((v>>12)&15)-((v&32768)>>11);return (a&255)|((b&255)<<8)|((c&255)<<16)|((unsigned)(d&255)<<24);}
// Each wave reuses one vector-loaded W4 fragment across four 16-row MMA tiles.
template<int Rows> __global__ void dot(const int*base,const int*cnt,const int*order,const unsigned*q,const unsigned short*weight,const float*sc,const float*ts,int*y,int experts,int lanes,int k,int n){
 int tile=blockIdx.y,lo=0,hi=experts;while(lo+1<hi){int mid=(lo+hi)/2;if(base[mid]/Rows+mid<=tile)lo=mid;else hi=mid;}
 int first=(tile-lo-base[lo]/Rows)*Rows,remain=cnt[lo]-first;if(remain<=0)return;
 int l=threadIdx.x%64,r=l%16,g=l/16,col0=blockIdx.x*64+threadIdx.x/64*16,col=col0+r;if(col0>=n)return;
 constexpr int T=Rows/16;int slot[T];I4 acc[T]={};for(int t=0;t<T;t++)slot[t]=r+16*t<remain?order[base[lo]+first+r+16*t]:0;
 auto w=weight+(long long)lo*k*n/4+col*16;using V=unsigned short __attribute__((ext_vector_type(8)));
 for(int j=blockIdx.z;j<k/64;j+=gridDim.z){auto a=((const V*)(w+j*n*16))[0],b=((const V*)(w+j*n*16))[1];unsigned w4[4]={pack(a[g]),pack(a[g+4]),pack(b[g]),pack(b[g+4])};
 #pragma unroll
 for(int z=0;z<4;z++){
 #pragma unroll
 for(int t=0;t<T;t++)acc[t]=__builtin_mxc_mma_16x16x16i8((int)w4[z],(int)q[(slot[t]/lanes)*(k/4)+j*16+g+z*4],acc[t]);}}
 for(int t=0;t<T;t++)if(r+16*t<remain)for(int i=0;i<4;i++){int ch=col0+4*g+i;y[(slot[t]*gridDim.z+blockIdx.z)*n+ch]=acc[t][i];}}

}
namespace {
__device__ float fb(unsigned short b){return __uint_as_float((unsigned)b<<16);}
__global__ void quantize(const unsigned short*x,signed char*q,float*ts,int k,int kp,const long long* id,int e){int row=blockIdx.x,t=threadIdx.x;if(id && (unsigned long long)id[row]>=(unsigned)e)return;float mx=0;for(int j=t;j<k;j+=256)mx=fmaxf(mx,fabsf(fb(x[(long long)row*k+j])));for(int d=32;d;d/=2)mx=fmaxf(mx,__shfl_xor_sync(~0ULL,mx,d,64));__shared__ float v[4];if(!(t%64))v[t/64]=mx;__syncthreads();mx=fmaxf(fmaxf(v[0],v[1]),fmaxf(v[2],v[3]))*(1.f/127.f);if(!t)ts[row]=mx;for(int j=t;j<kp;j+=256){float z=j<k?fb(x[(long long)row*k+j])/(mx?mx:1.f):0;q[(long long)row*kp+j]=(signed char)rintf(fminf(127.f,fmaxf(-127.f,z)));}}
__global__ void combine(const unsigned short*x,float*y,int m,int lanes,int k,const long long* id,int e){int i=blockIdx.x*256+threadIdx.x;if(i>=m*k)return;int j=(i/k)*lanes*k+i%k;float sum=0;for(int l=0;l<lanes;l++)if((unsigned long long)id[(i/k)*lanes+l]<(unsigned)e)sum+=fb(x[j+l*k]);y[i]=sum;}
}

namespace {
// Scale route probability after clipped FP32 SiLU, round intermediate once to BF16.
__global__ void swiglu(const unsigned short* h,const float* p,unsigned short* act,int rows,float limit,const float* silu,const long long* id,int e){
 int i=blockIdx.x*256+threadIdx.x; if(i>=rows*2304)return; int row=i/2304,j=i%2304;if((unsigned long long)id[row]>=(unsigned)e)return;
 float u=fminf(fmaxf(fb(h[row*4608+2304+j]),-limit),limit);
 unsigned v=__float_as_uint((silu[h[row*4608+j]]*u)*p[row]); act[i]=(v+32767+((v>>16)&1))>>16;
}
}
// HP bank [E,Kpad/64,N,32 bytes]. Exact-rank scratch supplied by the lane.
__global__ void clear_counts(int* hist,int n){int i=blockIdx.x*256+threadIdx.x;if(i<n)hist[i]=0;}
__global__ void fold(const int*part,const long long*id,const float*sc,const float*ts,unsigned short*y,int e,int rows,int n,int lanes){int i=blockIdx.x*256+threadIdx.x;if(i>=rows*n)return;int row=i/n,c=i%n;long long ex=id[row];if((unsigned long long)ex>=(unsigned)e)return;int v=0;for(int j=0;j<8;j++)v+=part[(row*8+j)*n+c];float f=(float)(_Float16)((v*sc[ex*n+c])*ts[row/lanes]);unsigned z=__float_as_uint(f);y[i]=(z+32767+((z>>16)&1))>>16;}

__global__ void dispatch36(const long long*id,int*base,int*cnt,int*order){int e=threadIdx.x;if(e>=24)return;int a=0,b=0;for(int j=0;j<36;j++){unsigned long long z=id[j];a+=z<(unsigned)e;b+=z==(unsigned)e;}base[e]=a;cnt[e]=b;for(int j=0;j<36;j++)if(id[j]==e)order[a++]=j;}
__device__ unsigned short folded(const int*part,int row,int n,int c,float sc,float ts){int v=0;for(int j=0;j<8;j++)v+=part[(row*8+j)*n+c];unsigned z=__float_as_uint((float)(_Float16)((v*sc)*ts));return (z+32767+((z>>16)&1))>>16;}
__global__ void actq(const int*part,const long long*id,const float*s,const float*ts,const float*p,float*ats,signed char*q,const float*lut,float limit){int r=blockIdx.x,t=threadIdx.x;auto e=id[r];if((unsigned long long)e>=24)return;__shared__ unsigned short a[2304];__shared__ float peaks[4];float mx=0;for(int c=t;c<2304;c+=256){auto g=folded(part,r,4608,c,s[e*4608+c],ts[r/6]);auto u=folded(part,r,4608,c+2304,s[e*4608+c+2304],ts[r/6]);float v=(lut[g]*fminf(fmaxf(fb(u),-limit),limit))*p[r];unsigned z=__float_as_uint(v);a[c]=(z+32767+((z>>16)&1))>>16;mx=fmaxf(mx,fabsf(fb(a[c])));}for(int d=32;d;d/=2)mx=fmaxf(mx,__shfl_xor_sync(~0ULL,mx,d,64));if(!(t%64))peaks[t/64]=mx;__syncthreads();mx=fmaxf(fmaxf(peaks[0],peaks[1]),fmaxf(peaks[2],peaks[3]))*(1.f/127.f);if(!t)ats[r]=mx;for(int c=t;c<2304;c+=256)q[r*2304+c]=(signed char)rintf(fminf(127.f,fmaxf(-127.f,fb(a[c])/(mx?mx:1.f))));}
__global__ void folded_combine(const int*part,const long long*id,const float*s,const float*ts,float*out){int j=blockIdx.x*256+threadIdx.x;if(j>=6*5120)return;int c=j%5120,start=(j/5120)*6;float sum=0;for(int l=0;l<6;l++){int r=start+l;auto e=id[r];if((unsigned long long)e<24)sum+=fb(folded(part,r,5120,c,s[e*5120+c],ts[r]));}out[j]=sum;}
extern "C" int ep16_routed(const unsigned short*x,const long long*id,const float*p,const unsigned short*w13,const float*s13,const unsigned short*w2,const float*s2,int*hist,int*order,signed char*q,float*scale,unsigned short*h,unsigned short*act,unsigned short*down,float*out,int*part,int m,int e,float limit,const float* silu,mcStream_t st){
 if(m!=6||e!=24||!(limit>0))return -1;
 const int rows=6*m;int *base=hist+e,*cur=base+e;
 dispatch36<<<1,32,0,st>>>(id,base,hist,order);
 quantize<<<m,256,0,st>>>(x,q,scale,5120,5120,nullptr,e);
dot<16><<<dim3(72,(rows+15)/16+e,8),256,0,st>>>(base,hist,order,(unsigned*)q,w13,s13,scale,part,e,6,5120,4608);float*ats=(float*)h;actq<<<rows,256,0,st>>>(part,id,s13,scale,p,ats,q,silu,limit);
dot<16><<<dim3(80,(rows+15)/16+e,8),256,0,st>>>(base,hist,order,(unsigned*)q,w2,s2,scale,part,e,1,2304,5120);folded_combine<<<(m*5120+255)/256,256,0,st>>>(part,id,s2,ats,out);
 return mcGetLastError();
}
