#include "ops.h"
#include <cmath>
namespace {
using U=unsigned short;using L=long long;using F=float;using H=_Float16;using S=mcStream_t;
__device__ F cv(U x){return __uint_as_float(unsigned(x)<<16);}
__device__ U bf(F x){unsigned a=__float_as_uint(x);return (a+32767+((a>>16)&1))>>16;}
__device__ F sig(F x){return 1/(1+expf(-x));}
__device__ F act(F g,F u,F lim){g=fminf(g,lim);return g*sig(g)*fmaxf(-lim,fminf(lim,u));}
__global__ void accept(const L*i,const L*g,const L*m,L*r,int slots){int b=blockIdx.x;L slot=m[8*b],st=m[8*b+1],ac=m[8*b+2],err=ac&&(slot<0||slot>=slots||st<0||st>0x7ffffffffffffff9LL),a=0,next=-1;if(ac&&!err){for(int j=0;j<6;++j)if(i[b*6+j]<0||i[b*6+j]>=129280||g[b*6+j]<0||g[b*6+j]>=129280)err=2;if(!err){a=1;while(a<6&&i[b*6+a]==g[b*6+a-1])++a;next=g[b*6+a-1];}}L v[]={slot,st,a,next,ac,err,0,0};for(int j=0;j<8;++j)r[b*8+j]=v[j];}
__global__ void embed(const L*i,const L*m,const U*w,U*y,int n,int off){int row=blockIdx.x;L id=i[row]-off;for(int d=threadIdx.x;d<5120;d+=256){U v=m[row/6*8+2]&&id>=0&&id<n?w[id*5120+d]:0;for(int h=0;h<4;++h)y[(row*4+h)*5120+d]=v;}}
__global__ void window(const L*m,const F*inv,F*f,F*p){int r=blockIdx.x,d=threadIdx.x;bool ac=m[r/6*8+2];F a=ac?(m[r/6*8+1]+r%6)*inv[d]:0;f[r*64+2*d]=cosf(a);f[r*64+2*d+1]=sinf(a);if(d<8)p[r*8+d]=ac&&!d;}
__global__ void widen(const U*x,F*y,int n){int i=blockIdx.x*256+threadIdx.x;if(i<n)y[i]=cv(x[i]);}
__global__ void narrow(const F*x,U*y,int n){int i=blockIdx.x*256+threadIdx.x;if(i<n)y[i]=bf(x[i]);}
__global__ void w8(const signed char*x,const F*s,U*y,int k){int r=blockIdx.x;for(int d=threadIdx.x;d<k;d+=256)y[r*k+d]=bf(x[r*k+d]*s[r]);}
__global__ void erows(const signed char*x,const F*s,U*y){int i=blockIdx.x*256+threadIdx.x;y[i]=bf(x[i]*s[i/32]);}
__device__ F reduce(F a,F*buf){int t=threadIdx.x;buf[t]=a;__syncthreads();for(int n=128;n;n>>=1){if(t<n)buf[t]+=buf[t+n];__syncthreads();}F out=buf[0];__syncthreads();return out;}
__global__ void egate(const U*x,const F*rot,const F*kv,const F*w,U*y,F eps){int r=blockIdx.x,h=r%4,base=(r/4*5+h)*5120;F aa=0,bb=0,ab=0;__shared__ F buf[256];for(int d=threadIdx.x;d<5120;d+=256){F a=rot[r*5120+d],b=cv(bf(kv[base+d]));aa+=a*a;bb+=b*b;ab+=a*w[h*5120+d]*b;}aa=reduce(aa,buf);bb=reduce(bb,buf);ab=reduce(ab,buf);F z=ab*rsqrtf(aa/5120+eps)*rsqrtf(bb/5120+eps)*.01397542485937f,gate=sig(copysignf(sqrtf(fmaxf(fabsf(z),1e-6f)),z));for(int d=threadIdx.x;d<5120;d+=256)y[r*5120+d]=bf(cv(x[r*5120+d])+gate*cv(bf(kv[(r/4*5+4)*5120+d])));}
__device__ F collapse(const U*x,const F*p,int r,int d){F a=0;for(int h=0;h<4;++h)a+=cv(x[(r*4+h)*5120+d])*p[r*4+h];return cv(bf(a));}
__global__ void norm(const U*x,const F*p,const F*w,U*y,int n,F eps){int r=blockIdx.x;F a=0;__shared__ F buf[256];for(int d=threadIdx.x;d<n;d+=256){F v=p?collapse(x,p,r,d):cv(x[r*n+d]);a+=v*v;}F scale=rsqrtf(reduce(a,buf)/n+eps);for(int d=threadIdx.x;d<n;d+=256)y[r*n+d]=bf((p?collapse(x,p,r,d):cv(x[r*n+d]))*scale*(w?w[d]:1));}
__global__ void rope(const U*x,const F*f,U*y,int h,int n,int inv){int r=blockIdx.x;for(int d=threadIdx.x*2;d<n;d+=512){int off=r*n+d;if(d<n-64){y[off]=x[off];y[off+1]=x[off+1];}else{int k=r/h*64+d-n+64;F a=cv(x[off]),b=cv(x[off+1]),c=f[k],s=inv?-f[k+1]:f[k+1];y[off]=bf(a*c-b*s);y[off+1]=bf(b*c+a*s);}}}
__global__ void sw(const U*g,const U*u,U*y,int n,F lim){int r=blockIdx.x;for(int d=threadIdx.x;d<n;d+=256){int i=r*n+d;y[i]=bf(act(cv(g[i]),cv(u[i]),lim));}}
__global__ void routed(const H*x,const F*p,U*y,int n){int r=blockIdx.x;for(int d=threadIdx.x;d<n;d+=256)y[r*n+d]=d<288?bf(act(cv(bf((F)x[r*576+d])),cv(bf((F)x[r*576+288+d])),10)*p[r]):0;}
__global__ void route(const F*x,const F*b,L*id,F*p,F temp,F scale){int r=blockIdx.x;__shared__ F orig[384],v[384];for(int d=threadIdx.x;d<384;d+=256){F z=x[r*384+d]/temp;orig[d]=sqrtf(fmaxf(z,0)+log1pf(expf(-fabsf(z))));v[d]=orig[d]+b[d];}__syncthreads();__shared__ int winners[4];int lane=threadIdx.x%64,wave=threadIdx.x/64;F total=0;for(int j=0;j<6;j++){int ix=threadIdx.x;if(ix+256<384 && v[ix+256]>v[ix])ix+=256;F best=v[ix];for(int d=32;d;d>>=1){F f=__shfl_xor_sync(~0ULL,best,d,64);int k=__shfl_xor_sync(~0ULL,ix,d,64);if(f>best||(f==best&&k<ix)){best=f;ix=k;}}if(!lane)winners[wave]=ix;__syncthreads();if(!threadIdx.x){int win=winners[0];for(int d=1;d<4;d++){int k=winners[d];if(v[k]>v[win]||(v[k]==v[win]&&k<win))win=k;}id[r*6+j]=win;p[r*6+j]=orig[win];total+=orig[win];v[win]=-INFINITY;}__syncthreads();}if(!threadIdx.x)for(int j=0;j<6;j++)p[r*6+j]=p[r*6+j]/(total+1e-20f)*scale;}

__global__ void disperse(const U*x,const L*ids,const F*p,U*y,F*sp,L*inv,L*ends,int pairs){int j=blockIdx.x,d=threadIdx.x;L e=ids[j];int dst=0;for(int k=0;k<pairs;++k)dst+=ids[k]<e||(ids[k]==e&&k<j);if(!d){sp[dst]=p[j];inv[j]=dst;}for(int c=d;c<5120;c+=256)y[dst*5120+c]=x[j/6*5120+c];if(!j)for(int c=d;c<384;c+=256){int end=0;for(int k=0;k<pairs;++k)end+=ids[k]<=c;ends[c]=end;}}
__global__ void combine(const H*x,const L*inv,F*y){int r=blockIdx.x;L idx[6];for(int j=0;j<6;++j){L v=inv[r*6+j];int k=j;while(k&&idx[k-1]>v){idx[k]=idx[k-1];--k;}idx[k]=v;}for(int d=threadIdx.x;d<5120;d+=256){F a=0;for(int j=0;j<6;++j)a+=cv(bf((F)x[idx[j]*5120+d]));y[r*5120+d]=a;}}
__global__ void gates(F*z,const F*st,const F*s,const F*b,F*pre,F*post,F*comb,int iters,F eps){int r=blockIdx.x;for(int j=0;j<24;++j)z[r*24+j]*=st[r];F a[16];for(int i=0;i<4;++i){pre[r*4+i]=sig(z[r*24+i]*s[0]+b[i])+eps;post[r*4+i]=2*sig(z[r*24+4+i]*s[1]+b[4+i]);F mx=-INFINITY,sum=0;for(int j=0;j<4;++j){int k=i*4+j;a[k]=z[r*24+8+k]*s[2]+b[8+k];mx=fmaxf(mx,a[k]);}for(int j=0;j<4;++j){F&v=a[i*4+j];v=expf(v-mx);sum+=v;}for(int j=0;j<4;++j)a[i*4+j]=a[i*4+j]/sum+eps;}for(int k=0;k<iters;++k){if(k)for(int i=0;i<4;++i){F sum=0;for(int j=0;j<4;++j)sum+=a[i*4+j];sum+=eps;for(int j=0;j<4;++j)a[i*4+j]/=sum;}for(int j=0;j<4;++j){F sum=0;for(int i=0;i<4;++i)sum+=a[i*4+j];sum+=eps;for(int i=0;i<4;++i)a[i*4+j]/=sum;}}for(int j=0;j<16;++j)comb[r*16+j]=a[j];}

template<int MT>
__global__ void norm_hc_xp_k(const U* __restrict__ x, const F* __restrict__ p, const F* __restrict__ w,
                             U* __restrict__ y, signed char* __restrict__ xp, F* __restrict__ xs, F eps) {
    int r = blockIdx.x;
    int t = threadIdx.x; // 0..255; 5120 = 1280 groups of 4 = 5 * 256
    F vals[20];
    F a = 0.f;
    #pragma unroll
    for (int i = 0; i < 5; ++i) {
        int c0 = (i * 256 + t) << 2;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            F v = collapse(x, p, r, c0 + b);
            vals[i * 4 + b] = v;
            a += v * v;
        }
    }
    __shared__ F buf[256];
    F scale = rsqrtf(reduce(a, buf) / 5120.f + eps);
    F mx = 0.f;
    #pragma unroll
    for (int i = 0; i < 5; ++i) {
        int c0 = (i * 256 + t) << 2;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            F yv = vals[i * 4 + b] * scale * w[c0 + b];
            vals[i * 4 + b] = yv;
            y[(size_t)r * 5120 + c0 + b] = bf(yv);
            F av = fabsf(yv);
            if (av > mx) mx = av;
        }
    }
    buf[t] = mx;
    __syncthreads();
    for (int d = 128; d > 0; d >>= 1) {
        if (t < d && buf[t + d] > buf[t]) buf[t] = buf[t + d];
        __syncthreads();
    }
    F row_max = buf[0];
    F sc = row_max > 1e-30f ? (row_max / 127.f) : 1.f;
    F inv_s = row_max > 1e-30f ? (127.f / row_max) : 0.f;
    if (t == 0) xs[r] = sc;

    int mt = r >> 4;
    int mr = r & 15;
    #pragma unroll
    for (int i = 0; i < 5; ++i) {
        int col0 = (i * 256 + t) << 2;
        int k64 = col0 >> 6;
        int t4 = (col0 >> 4) & 3;
        int kg = (col0 >> 2) & 3;
        int lane = (kg << 4) | mr;
        auto qi = [inv_s](F v) -> unsigned {
            F q = rintf(v * inv_s);
            if (q > 127.f) q = 127.f;
            if (q < -127.f) q = -127.f;
            return (unsigned)(unsigned char)(signed char)(int)q;
        };
        unsigned pk = qi(vals[i * 4 + 0]) | (qi(vals[i * 4 + 1]) << 8) |
                      (qi(vals[i * 4 + 2]) << 16) | (qi(vals[i * 4 + 3]) << 24);
        size_t off = (((size_t)k64 * MT + mt) * 64 + lane) * 4 + t4;
        reinterpret_cast<unsigned*>(xp)[off] = pk;
    }
}

}
extern "C" int dec_accept(S s,const L*i,const L*g,const L*m,L*r,int b,int slots){if(!i||!g||!m||!r||b<1)return -1;accept<<<b,1,0,s>>>(i,g,m,r,slots);return mcGetLastError();}
extern "C" int dec_embed_shard(S s,const L*i,const L*m,const U*w,U*y,int b,int n,int offset){if(!i||!m||!w||!y||b<1)return -1;embed<<<b*6,256,0,s>>>(i,m,w,y,n,offset);return mcGetLastError();}
__global__ void phase_table(const L*m,const F*tab,F*out,int n){int r=blockIdx.x,i=threadIdx.x;L pos=m[r/6*8+1]+r%6;out[r*64+i]=tab[(m[r/6*8+2]&&pos>=0&&pos<n?pos:0)*64+i];}
extern "C" int dec_window_phase_table(S st,const L*m,const F*t,F*y,int b,int n){if(!m||!t||!y||b<1||n<1)return -1;phase_table<<<b*6,64,0,st>>>(m,t,y,n);return mcGetLastError();}
extern "C" int dec_window_prepare(S s,const L*m,const F*inv,F*f,F*p,int b){if(!m||!inv||!f||!p||b<1)return -1;window<<<b*6,32,0,s>>>(m,inv,f,p);return mcGetLastError();}
extern "C" int dec_engram_widen(S s,const U*x,F*y,int b,int n){if(!x||!y||b<1)return -1;widen<<<(b*6*n+255)/256,256,0,s>>>(x,y,b*6*n);return mcGetLastError();}
extern "C" int dec_gate_cast(S s,const U*x,F*y,int b){if(!x||!y||b<1)return -1;widen<<<b*120,256,0,s>>>(x,y,b*30720);return mcGetLastError();}
extern "C" int dec_tp_cast(S s,const F*x,U*y,int b){if(!x||!y||b<1)return -1;narrow<<<b*120,256,0,s>>>(x,y,b*30720);return mcGetLastError();}
extern "C" int dec_w8_expand(S s,const signed char*x,const F*sc,U*y,int n,int k){if(!x||!sc||!y||n<1||k<1)return -1;w8<<<n,256,0,s>>>(x,sc,y,k);return mcGetLastError();}
__global__ void erows_half(const signed char*x,const F*sc,U*y,int side){int row=blockIdx.x,d=threadIdx.x,i=row*256+side*128+d;y[row*128+d]=bf(x[i]*sc[i/32]);}
__global__ void erows_fp8(const unsigned char*x,const F*sc,U*y,int side){
    int row=blockIdx.x,d=threadIdx.x,i=row*256+side*128+d;
    unsigned a=x[i], exp=(a>>3)&15, frac=a&7;
    float v=exp?__uint_as_float(((exp+120)<<23)|(frac<<20)):frac*(1.f/512);
    if((a&127)==127)v=__uint_as_float(0x7fc00000u);
    y[row*128+d]=bf((a&128?-v:v)*sc[i/32]);
}
extern "C" int dec_engram_rows_tp16(S s,const signed char*x,const F*sc,U*y,int b,int side){if(!x||!sc||!y||b<1||b>32||side<0||side>1)return -1;erows_half<<<b*18,128,0,s>>>(x,sc,y,side);return mcGetLastError();}
extern "C" int dec_engram_fp8_tp16(S s,const unsigned char*x,const F*sc,U*y,int b,int side){if(!x||!sc||!y||b<1||b>32||side<0||side>1)return -1;erows_fp8<<<b*18,128,0,s>>>(x,sc,y,side);return mcGetLastError();}
extern "C" int dec_engram_rows_i8(S s,const signed char*x,const F*sc,U*y,int b){if(!x||!sc||!y||b<1)return -1;erows<<<b*18,256,0,s>>>(x,sc,y);return mcGetLastError();}
extern "C" int dec_engram_gate(S s,const U*x,const F*rot,const F*kv,const F*w,U*y,int b,F eps){if(!x||!rot||!kv||!w||!y||b<1)return -1;egate<<<b*24,256,0,s>>>(x,rot,kv,w,y,eps);return mcGetLastError();}
extern "C" int dec_hc_norm(S s,const U*x,const F*p,const F*w,U*y,int b,F eps){if(!x||!p||!w||!y||b<1)return -1;norm<<<b*6,256,0,s>>>(x,p,w,y,5120,eps);return mcGetLastError();}
extern "C" int dec_rms_norm_f32(S s,const U*x,const F*w,U*y,int b,int n,F eps){if(!x||!y||b<1)return -1;norm<<<b*6,256,0,s>>>(x,nullptr,w,y,n,eps);return mcGetLastError();}
extern "C" int dec_rope(S s,const U*x,const F*f,U*y,int b,int h,int n,int inv){if(!x||!f||!y||b<1)return -1;rope<<<b*6*h,256,0,s>>>(x,f,y,h,n,inv);return mcGetLastError();}
extern "C" int dec_swiglu(S s,const U*g,const U*u,U*y,int b,int n,F limit){if(!g||!u||!y||b<1)return -1;sw<<<b*6,256,0,s>>>(g,u,y,n,limit);return mcGetLastError();}
extern "C" int dec_route(S s,const F*x,const F*bias,L*id,F*p,int b,F temp,F scale){if(!x||!bias||!id||!p||b<1)return -1;route<<<b*6,256,0,s>>>(x,bias,id,p,temp,scale);return mcGetLastError();}
extern "C" int dec_dispatch(S s,const U*x,const L*id,const F*p,U*y,F*sp,L*inv,L*ends,int b){if(!x||!id||!p||!y||!sp||!inv||!ends||b<1)return -1;disperse<<<b*36,256,0,s>>>(x,id,p,y,sp,inv,ends,b*36);return mcGetLastError();}
extern "C" int dec_routed_act(S s,const H*x,const F*p,U*y,int b){if(!x||!p||!y||b<1)return -1;routed<<<b*36,256,0,s>>>(x,p,y,288);return mcGetLastError();}
extern "C" int dec_routed_act_padded(S s,const H*x,const F*p,U*y,int b){if(!x||!p||!y||b<1)return -1;routed<<<b*36,256,0,s>>>(x,p,y,320);return mcGetLastError();}
extern "C" int dec_routed_combine(S s,const H*x,const L*inv,F*y,int b){if(!x||!inv||!y||b<1)return -1;combine<<<b*6,256,0,s>>>(x,inv,y);return mcGetLastError();}
extern "C" int dec_hc_scale_gates(S s,F*z,const F*st,const F*sc,const F*base,F*pre,F*post,F*comb,int b,int iters,F eps){if(!z||!st||!sc||!base||!pre||!post||!comb||b<1)return -1;gates<<<b*6,1,0,s>>>(z,st,sc,base,pre,post,comb,iters,eps);return mcGetLastError();}

namespace {
__global__ void features(const U*x,U*y,int idx){int r=blockIdx.x;for(int d=threadIdx.x;d<5120;d+=blockDim.x){F v=0;for(int c=0;c<4;++c)v+=cv(x[(L(r)*4+c)*5120+d]);y[(L(r)*3+idx)*5120+d]=bf(v*.25f);}}
}
extern "C" int dec_ds_features(S s,const U*x,U*y,unsigned b,unsigned idx){if(!x||!y||x==y||!b||idx>2)return -1;features<<<b*6,256,0,s>>>(x,y,idx);return mcGetLastError();}
extern "C" int dec_ds_rms(S s,const U*x,const F*w,U*y,unsigned b,unsigned h,unsigned n,F eps){if(!x||!y||!b||(h!=1&&h!=8)||(n!=512&&n!=1280&&n!=5120)||!(eps>0))return -1;norm<<<b*6*h,256,0,s>>>(x,nullptr,w,y,n,eps);return mcGetLastError();}
extern "C" int dec_ds_w8_expand(S s,const signed char*w,const F*scale,U*y,int n,int k){return dec_w8_expand(s,w,scale,y,n,k);}
__global__ void residual_ep(const F*y,const U*x,const F*p,const F*c,U*out){int r=blockIdx.y,j=blockIdx.x*256+threadIdx.x; x+=r*20480+j;out+=r*20480+j;F v=cv(bf(y[r*5120+j]));for(int k=0;k<4;k++){F a=0;for(int i=0;i<4;i++)a=fmaf(cv(x[i*5120]),c[r*16+i*4+k],a);F yp=v*p[r*4+k];out[k*5120]=bf(a+yp);}}
extern "C" int dec_residual_ep(S s,const F*y,const U*x,const F*p,const F*c,U*out,int b){if(b<1)return -1;residual_ep<<<dim3(20,b*6),256,0,s>>>(y,x,p,c,out);return mcGetLastError();}

extern "C" int dec_hc_norm_xp(S s, const U* x, const F* p, const F* w, U* y, signed char* xp, F* xs, int b, F eps) {
    if (!x || !p || !w || !y || !xp || !xs || b < 1 || b > 32) return -1;
    int rows = b * 6;
    int mt = (rows + 15) >> 4;
    switch (mt) {
        case 1: norm_hc_xp_k<1><<<rows, 256, 0, s>>>(x, p, w, y, xp, xs, eps); break;
        case 2: norm_hc_xp_k<2><<<rows, 256, 0, s>>>(x, p, w, y, xp, xs, eps); break;
        case 3: norm_hc_xp_k<3><<<rows, 256, 0, s>>>(x, p, w, y, xp, xs, eps); break;
        case 4: norm_hc_xp_k<4><<<rows, 256, 0, s>>>(x, p, w, y, xp, xs, eps); break;
        case 5: norm_hc_xp_k<5><<<rows, 256, 0, s>>>(x, p, w, y, xp, xs, eps); break;
        case 6: norm_hc_xp_k<6><<<rows, 256, 0, s>>>(x, p, w, y, xp, xs, eps); break;
        case 7: norm_hc_xp_k<7><<<rows, 256, 0, s>>>(x, p, w, y, xp, xs, eps); break;
        case 8: norm_hc_xp_k<8><<<rows, 256, 0, s>>>(x, p, w, y, xp, xs, eps); break;
        case 9: norm_hc_xp_k<9><<<rows, 256, 0, s>>>(x, p, w, y, xp, xs, eps); break;
        case 10: norm_hc_xp_k<10><<<rows, 256, 0, s>>>(x, p, w, y, xp, xs, eps); break;
        case 11: norm_hc_xp_k<11><<<rows, 256, 0, s>>>(x, p, w, y, xp, xs, eps); break;
        case 12: norm_hc_xp_k<12><<<rows, 256, 0, s>>>(x, p, w, y, xp, xs, eps); break;
        default: return -1;
    }
    return mcGetLastError();
}
