#include "ops.h"
#include <cmath>
namespace {
using U=unsigned short;using L=long long;using S=mcStream_t;
__device__ float val(U x){return __uint_as_float(unsigned(x)<<16);}
__device__ U bf(float x){unsigned a=__float_as_uint(x);return (a+32767+((a>>16)&1))>>16;}
// Four independent wave64 KV partitions; only one CTA-wide handoff per query/head.
using B8=U __attribute__((ext_vector_type(8)));
__global__ void exact_att(const U*q,const U*ring,const U*pending,const L*slots,const L*start,const L*active,const float*sink,U*out,const U*bank,const L*table,const U*comp,const L*ids,int heads,int ns,int mod,int pad,int pages,int mp,int rpp,int ratio){
 int job=blockIdx.x,h=heads,head=job%h,r=job/h,b=r/6,t=threadIdx.x,d=512;L slot=slots[b],base=start[b],pos=base+r%6; if(!active[b]||slot<0||slot>=ns||base<0){for(int i=t;i<512;i+=128)out[job*512+i]=0;return;}
 __shared__ float prob[640],z[128],den;__shared__ const U*ptr[640];int lo=max(0,(int)pos-127),nloc=(int)pos-lo+1,n=nloc+(ratio?512:0);for(int j=t;j<n;j+=128){ptr[j]=nullptr;const U*k;
 if(j<nloc){L p=lo+j;if(p<0)continue;k=p>=base?pending+(6LL*b+p-base)*512:ring+(slot*(pad+mod)+pad+p%mod)*512;}
 else{L id=ids[(L)r*512+j-nloc];if(id<0||id>=(pos+1)/ratio)continue;L off=id-base/ratio;if(off>=0){if(off>=6)continue;k=comp+(6LL*b+off)*512;}else{if(id/rpp>=mp)continue;L page=table[slot*mp+id/rpp];if(page<0||page>=pages)continue;k=bank+(page*rpp+id%rpp)*512;}}
ptr[j]=k;}__syncthreads();for(int j=0;j<n;j++){const U*k=ptr[j];if(!k){if(t==0)prob[j]=__uint_as_float(0xff800000u);continue;}const U*v=k;float a=0;for(int i=t;i<d;i+=128)a=fmaf(val(q[(r*h+head)*d+i]),val(v[i]),a);z[t]=a;__syncthreads();for(int u=64;u;u/=2){if(t<u)z[t]+=z[t+u];__syncthreads();}if(!t)prob[j]=z[0]*rsqrtf((float)d);__syncthreads();}__syncthreads();if(!t){float m=sink[head];for(int j=0;j<n;j++)m=fmaxf(m,prob[j]);float a=expf(sink[head]-m);for(int j=0;j<n;j++){prob[j]=expf(prob[j]-m);a+=prob[j];}den=a;}__syncthreads();for(int i=t;i<d;i+=128){float a=0;for(int j=0;j<n;j++){const U*k=ptr[j];if(k!=nullptr){const U*v=k;a=fmaf(prob[j]/den,val(v[i]),a);}}out[(r*h+head)*d+i]=bf(a);}}
__global__ void att(const U*q,const U*ring,const U*pending,const L*slots,const L*start,const L*active,const float*sink,U*out,const U*bank,const L*table,const U*comp,const L*ids,int heads,int ns,int mod,int pad,int pages,int mp,int rpp,int ratio){
 int job=blockIdx.x,h=job%heads,row=job/heads,b=row/6,t=row%6,l=threadIdx.x%64,w=threadIdx.x/64;
 L slot=slots[b],base=start[b],pos=base+t;auto dst=(B8*)(out+(L)job*512);
 if(!active[b]||slot<0||slot>=ns||base<0){if(!w)dst[l]=B8{};return;}
 B8 query=((const B8*)(q+(L)job*512))[l]; float v[8]={},mx=-INFINITY,den=0;
 for(int j=w;j<128+(ratio?512:0);j+=4){const U*k;
 if(j<128){L p=pos-127+j;if(p<0)continue;k=p>=base?pending+(6LL*b+p-base)*512:ring+(slot*(pad+mod)+pad+p%mod)*512;}
 else{L id=ids[(L)row*512+j-128];if(id<0||id>=(pos+1)/ratio)continue;L off=id-base/ratio;if(off>=0){if(off>=6)continue;k=comp+(6LL*b+off)*512;}else{if(id/rpp>=mp)continue;L page=table[slot*mp+id/rpp];if(page<0||page>=pages)continue;k=bank+(page*rpp+id%rpp)*512;}}
 B8 key=((const B8*)k)[l];float dot=0;
 #pragma unroll
 for(int i=0;i<8;i++)dot+=val(query[i])*val(key[i]);
 for(int d=32;d;d>>=1)dot+=__shfl_xor_sync(~0ULL,dot,d,64);
 float score=dot*.04419417382415922f,hi=fmaxf(mx,score),a=expf(mx-hi),z=expf(score-hi);
 den=den*a+z;mx=hi;
 #pragma unroll
 for(int i=0;i<8;i++)v[i]=v[i]*a+val(key[i])*z;
 }
 __shared__ float hi[4],mass[4],part[4][512];if(!l){hi[w]=mx;mass[w]=den;}
 for(int i=0;i<8;i++)part[w][l*8+i]=v[i];__syncthreads();
 if(!w){float maximum=sink[h],z[4];for(int j=0;j<4;j++)maximum=fmaxf(maximum,hi[j]);float total=expf(sink[h]-maximum);
 for(int j=0;j<4;j++){z[j]=expf(hi[j]-maximum);total+=z[j]*mass[j];}B8 result;
 for(int i=0;i<8;i++){float x=0;for(int j=0;j<4;j++)x+=z[j]*part[j][l*8+i];result[i]=bf(x/total);}dst[l]=result;}
}
__global__ void prepare(const U*x,const float*f,const L*slots,const L*st,const L*ac,float*tf,float*gf,float*wide,int ratio,int ns,int n,int widen){int row=blockIdx.x,b=row/6,t=row%6,d=threadIdx.x;bool ok=ac[b]&&slots[b]>=0&&slots[b]<ns&&st[b]>=0&&st[b]<=n-6;if(d<64){tf[row*64+d]=f[(ok?st[b]+t:0)*64+d];gf[row*64+d]=f[(ok&&t<6/ratio?(st[b]/ratio+t)*ratio:0)*64+d];}if(widen)for(int i=d;i<5120;i+=blockDim.x)wide[row*5120+i]=val(x[row*5120+i]);}
__global__ void pool(const void*v,const float*g,const float*cv,const float*cg,const L*slots,const L*st,const L*ac,U*out,int ratio,int ns){int row=blockIdx.x,b=row/6,t=row%6,d=threadIdx.x;L slot=slots[b],base=st[b];U y=0;if(ac[b]&&slot>=0&&slot<ns&&base>=0&&t<6/ratio){if(ratio==1)y=((const U*)v)[row*512+d];else{int rel=2*t-base%2,idx=(b*6+rel+1)*512+d;L tail=(slot*4+(base-1)%4)*512+d;float a=rel<0?cv[tail]:((const float*)v)[idx-512],sa=rel<0?cg[tail]:g[idx-512],sb=g[idx],mx=fmaxf(sa,sb),wa=expf(sa-mx),wb=expf(sb-mx);y=bf((a*wa+((const float*)v)[idx]*wb)/(wa+wb));}}out[row*512+d]=y;}
__global__ void fp4(const U*x,U*y,int width,int e4){int i=blockIdx.x*width+threadIdx.x;float a=val(x[i]);__shared__ float m[32];m[threadIdx.x]=fabsf(a);__syncthreads();for(int n=width/2;n;n>>=1){if(threadIdx.x<n)m[threadIdx.x]=fmaxf(m[threadIdx.x],m[threadIdx.x+n]);__syncthreads();}float s;if(e4){float raw=fmaxf(m[0],0.01171875f)/6,step=ldexpf(1,ilogbf(fmaxf(raw,0.015625f))-3);s=fminf(448,rintf(raw/step)*step);}else{float raw=fmaxf(m[0],7.0529661e-38f)/6;s=ldexpf(1,ilogbf(raw));if(s<raw)s*=2;}float z=fabsf(a)/s,u=z<=.25?0:z<.75?.5:z<=1.25?1:z<1.75?1.5:z<=2.5?2:z<3.5?3:z<=5?4:6;y[i]=bf(copysignf(u*s,a));}
}
extern "C" int dec_swa_q6(S s,const U*q,const U*r,const U*n,const L*sl,const L*st,const L*ac,const float*si,U*y,int b,int h,int ns,int mod,int pad){if(b<1||h<1||ns<b||mod<128||pad<0)return -1;if(h==4)exact_att<<<b*6*h,128,0,s>>>(q,r,n,sl,st,ac,si,y,nullptr,nullptr,nullptr,nullptr,h,ns,mod,pad,0,0,0,0);else att<<<b*6*h,256,0,s>>>(q,r,n,sl,st,ac,si,y,nullptr,nullptr,nullptr,nullptr,h,ns,mod,pad,0,0,0,0);return mcGetLastError();}
extern "C" int dec_csa_q6(S s,const U*q,const U*r,const U*n,const L*sl,const L*st,const L*ac,const float*si,U*y,const U*bank,const L*table,const U*comp,const L*ids,int b,int h,int ns,int mod,int pad,int pages,int mp,int rpp,int ratio){if(b<1||h<1||ns<b||mod<128||pad<0||pages<1||mp<1||rpp<1||(ratio!=1&&ratio!=2))return -1;if(h==4)exact_att<<<b*6*h,128,0,s>>>(q,r,n,sl,st,ac,si,y,bank,table,comp,ids,h,ns,mod,pad,pages,mp,rpp,ratio);else att<<<b*6*h,256,0,s>>>(q,r,n,sl,st,ac,si,y,bank,table,comp,ids,h,ns,mod,pad,pages,mp,rpp,ratio);return mcGetLastError();}
extern "C" int dec_source_prepare(S s,const U*x,const float*f,const L*sl,const L*st,const L*ac,float*t,float*g,float*w,int b,int ratio,int ns,int n,int widen){if(b<1||ns<b||n<6||(ratio!=1&&ratio!=2)||(widen&&!w))return -1;prepare<<<b*6,256,0,s>>>(x,f,sl,st,ac,t,g,w,ratio,ns,n,widen);return mcGetLastError();}
extern "C" int dec_source_pool(S s,const void*v,const float*g,const float*cv,const float*cg,const L*sl,const L*st,const L*ac,U*y,int b,int ratio,int ns){if(b<1||ns<b||(ratio!=1&&ratio!=2)||(ratio==2&&(!g||!cv||!cg)))return -1;pool<<<b*6,512,0,s>>>(v,g,cv,cg,sl,st,ac,y,ratio,ns);return mcGetLastError();}
extern "C" int dec_source_fp4(S s,const U*x,U*y,int rows,int dim,int block,int e4){if(rows<1||(block!=32&&block!=16)||dim%block)return -1;fp4<<<rows*dim/block,block,0,s>>>(x,y,block,e4);return mcGetLastError();}

// === D14b fused rope+fp4 kernels ===
namespace d14b {
using U = unsigned short;
using S = mcStream_t;
__device__ __forceinline__ float val(U x) { return __uint_as_float(unsigned(x) << 16); }
__device__ __forceinline__ U bf(float x) { unsigned a = __float_as_uint(x); return (a + 32767 + ((a >> 16) & 1)) >> 16; }

__device__ __forceinline__ U fp4_quant_warp(float a, int block, int e4) {
    float mx = fabsf(a);
    for (int off = block >> 1; off > 0; off >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(~0ULL, mx, off, 64));
    }
    float s;
    if (e4) {
        float raw = fmaxf(mx, 0.01171875f) / 6.f;
        float step = ldexpf(1.f, ilogbf(fmaxf(raw, 0.015625f)) - 3);
        s = fminf(448.f, rintf(raw / step) * step);
    } else {
        float raw = fmaxf(mx, 7.0529661e-38f) / 6.f;
        s = ldexpf(1.f, ilogbf(raw));
        if (s < raw) s *= 2.f;
    }
    float z = fabsf(a) / s;
    float u = z <= .25f ? 0.f : z < .75f ? .5f : z <= 1.25f ? 1.f : z < 1.75f ? 1.5f
            : z <= 2.5f ? 2.f : z < 3.5f ? 3.f : z <= 5.f ? 4.f : 6.f;
    return bf(copysignf(u * s, a));
}

__global__ void rope_fp4_k(const U* __restrict__ x, const float* __restrict__ f,
                           U* __restrict__ y, int h, int dim, int block, int e4) {
    int r = blockIdx.x;
    int d = threadIdx.x;
    float a = val(x[r * dim + d]);
    if (d >= dim - 64) {
        float other = __shfl_xor_sync(~0ULL, a, 1, 64);
        int k = (r / h) * 64 + ((d - (dim - 64)) & ~1);
        float c = f[k], sn = f[k + 1];
        float rot = (d & 1) ? (a * c + other * sn) : (a * c - other * sn);
        a = val(bf(rot));
    }
    y[r * dim + d] = fp4_quant_warp(a, block, e4);
}

__global__ void rms_rope_fp4_128_k(const U* __restrict__ x, const float* __restrict__ w,
                                   const float* __restrict__ f, U* __restrict__ y, float eps) {
    int r = blockIdx.x;
    int d = threadIdx.x; // 0..127
    float v = val(x[r * 128 + d]);
    float ss = v * v;
    for (int off = 32; off > 0; off >>= 1) ss += __shfl_xor_sync(~0ULL, ss, off, 64);
    __shared__ float sm[2];
    if ((d & 63) == 0) sm[d >> 6] = ss;
    __syncthreads();
    float scale = rsqrtf((sm[0] + sm[1]) * (1.0f / 128.0f) + eps);
    float a = val(bf(v * scale * w[d]));
    if (d >= 64) {
        float other = __shfl_xor_sync(~0ULL, a, 1, 64);
        int k = r * 64 + ((d - 64) & ~1);
        float c = f[k], sn = f[k + 1];
        float rot = (d & 1) ? (a * c + other * sn) : (a * c - other * sn);
        a = val(bf(rot));
    }
    y[r * 128 + d] = fp4_quant_warp(a, 32, 0);
}
} // namespace d14b

extern "C" int dec_rope_fp4(mcStream_t s, const unsigned short* x, const float* f,
                            unsigned short* y, int b, int h, int dim, int block, int e4) {
    if (!x || !f || !y || b < 1 || h < 1 || (dim != 128 && dim != 512) || (block != 16 && block != 32)) return -1;
    d14b::rope_fp4_k<<<b * 6 * h, dim, 0, s>>>(x, f, y, h, dim, block, e4);
    return mcGetLastError();
}

extern "C" int dec_rms_rope_fp4_128(mcStream_t s, const unsigned short* x, const float* w,
                                    const float* f, unsigned short* y, int b, float eps) {
    if (!x || !w || !f || !y || b < 1 || !(eps > 0.f)) return -1;
    d14b::rms_rope_fp4_128_k<<<b * 6, 128, 0, s>>>(x, w, f, y, eps);
    return mcGetLastError();
}
