#include "ops.h"
#include "decode_reduce.h"
#include <maca_fp16.h>
namespace {
using U=unsigned short;using F=float;
__device__ F f(U u){return __uint_as_float(unsigned(u)<<16);}
__device__ U bits(F x){unsigned u=__float_as_uint(x);return (u+32767+((u>>16)&1))>>16;}
__device__ __forceinline__ U f2h(F x){__half h=__float2half_rn(x);return *reinterpret_cast<const U*>(&h);}
__device__ F sum256(F v,F*sh){int t=threadIdx.x;sh[t]=v;__syncthreads();for(int d=128;d;d/=2){if(t<d)sh[t]+=sh[t+d];__syncthreads();}v=sh[0];__syncthreads();return v;}
__global__ void rms(U*x,const U*w,int k){int t=threadIdx.x;x+=blockIdx.x*k;F a=0;__shared__ F sh[256];for(int j=t;j<k;j+=256)a+=f(x[j])*f(x[j]);a=rsqrtf(sum256(a,sh)/k+1e-20f);for(int j=t;j<k;j+=256)x[j]=bits(f(x[j])*a*f(w[j]));}
__global__ void rot(U*x,int heads,int start,int inv){int i=blockIdx.x,t=threadIdx.x;F a=(start+i/heads)*(inv?-1.f:1.f)*powf(10000.f,-t/32.f);U*p=x+i*512+448+t*2;F u=f(p[0]),v=f(p[1]),s=sinf(a),c=cosf(a);p[0]=bits(u*c-v*s);p[1]=bits(u*s+v*c);}
__global__ void hc(const U*h,const F*pre,const F*sc,const F*base,F*z,U*x){int r=blockIdx.x,t=threadIdx.x;h+=r*20480;pre+=r*4;z+=r*24;x+=r*5120;F a=0;__shared__ F sh[256];for(int j=t;j<20480;j+=256)a+=f(h[j])*f(h[j]);a=rsqrtf(sum256(a,sh)/20480+1e-20f);if(t<64){int i=t%16,row=i/4,col=i%4;
 if(t<8){F v=z[t]*a*sc[t<4?0:1]+base[t];z[t]=1/(1+expf(-v))*(t<4?1:2)+(t<4?1e-6f:0);}
 F v=z[8+i]*a*sc[2]+base[8+i];__syncwarp();F hi=fmaxf(fmaxf(__shfl_sync(~0ULL,v,row*4,16),__shfl_sync(~0ULL,v,row*4+1,16)),fmaxf(__shfl_sync(~0ULL,v,row*4+2,16),__shfl_sync(~0ULL,v,row*4+3,16)));
 v=expf(v-hi);F d=0;for(int j=0;j<4;j++)d+=__shfl_sync(~0ULL,v,row*4+j,16);v=v/d+1e-6f;
 for(int j=0;j<20;j++){if(j){d=1e-6f;for(int k=0;k<4;k++)d+=__shfl_sync(~0ULL,v,row*4+k,16);v/=d;}d=1e-6f;for(int k=0;k<4;k++)d+=__shfl_sync(~0ULL,v,k*4+col,16);v/=d;}
 if(t<16)z[8+i]=v;}
for(int j=t;j<5120;j+=256){F v=0;for(int i=0;i<4;i++)v+=f(h[i*5120+j])*pre[i];x[j]=bits(v);}}
__global__ void finish(const U*h,const U*y,const F*z,U*out,F*pre){int r=blockIdx.x,t=threadIdx.x;h+=r*20480;y+=r*5120;z+=r*24;out+=r*20480;if(t<4)pre[r*4+t]=z[t];for(int k=t;k<5120;k+=256){F in[4],yy=f(y[k]);for(int i=0;i<4;i++)in[i]=f(h[i*5120+k]);for(int a=0;a<4;a++){F v=z[4+a]*yy;for(int i=0;i<4;i++)v+=in[i]*z[8+i*4+a];out[a*5120+k]=bits(v);}}}

__global__ void qdq(U*x){int t=threadIdx.x;x+=32*blockIdx.x;F v=f(x[t]);__shared__ F sm[32];sm[t]=fabsf(v);__syncthreads();for(int d=16;d;d/=2){if(t<d)sm[t]=fmaxf(sm[t],sm[t+d]);__syncthreads();}F sc=exp2f(ceilf(log2f(fmaxf(sm[0],1e-4f)/448.f))),u=fminf(448,fabsf(v/sc)),step=exp2f(fmaxf(-9,floorf(log2f(fmaxf(u,1e-30f)))-3));x[t]=bits(copysignf(nearbyintf(u/step)*step*sc,v));}
}
extern "C" int ljq_rms(U*x,const U*w,int m,int k,mcStream_t s){rms<<<m,256,0,s>>>(x,w,k);return mcGetLastError();}
extern "C" int ljq_rope(U*x,int m,int heads,int start,int inv,mcStream_t s){rot<<<m*heads,32,0,s>>>(x,heads,start,inv);return mcGetLastError();}
extern "C" int ljq_qdq(U*x,int m,mcStream_t s){qdq<<<m*16,32,0,s>>>(x);return mcGetLastError();}
extern "C" int ljq_hc(const U*h,const F*pre,const F*sc,const F*base,F*z,U*x,int m,mcStream_t s){hc<<<m,256,0,s>>>(h,pre,sc,base,z,x);return mcGetLastError();}
extern "C" int ljq_finish(const U*h,const U*y,const F*z,U*out,F*pre,int m,mcStream_t s){finish<<<m,256,0,s>>>(h,y,z,out,pre);return mcGetLastError();}

namespace {
__global__ void swiglu(U*g,const U*u,int n){int i=blockIdx.x*256+threadIdx.x;if(i<n){float v=fminf(10,f(g[i]));g[i]=bits(v/(1+expf(-v))*fminf(10,fmaxf(-10,f(u[i]))));}}
__global__ void add(U*x,const U*y,int n){int i=blockIdx.x*256+threadIdx.x;if(i<n)x[i]=bits(f(x[i])+f(y[i]));}
}
extern "C" int ljq_swiglu(U*g,const U*u,int n,mcStream_t s){swiglu<<<(n+255)/256,256,0,s>>>(g,u,n);return mcGetLastError();}
extern "C" int ljq_add(U*x,const U*y,int n,mcStream_t s){add<<<(n+255)/256,256,0,s>>>(x,y,n);return mcGetLastError();}
extern "C" int ljq_append(const U* rows,U* cache,int m,int pos,int cap,mcStream_t s){if(pos<0||m<1||m>cap-pos)return -1;return mcMemcpyAsync(cache+size_t(pos)*512,rows,size_t(m)*1024,mcMemcpyDeviceToDevice,s);}

namespace {
__global__ void table_rot(U*x,const F*freq,int h,int d,int r,int inv){int row=blockIdx.x,t=threadIdx.x;U*p=x+row*d+d-r+2*t;const F*z=freq+(row/h)*r+2*t;F c=z[0],s=inv?-z[1]:z[1],a=f(p[0]),b=f(p[1]);p[0]=bits(a*c-b*s);p[1]=bits(a*s+b*c);}
__global__ void norm512(const U*x,const F*w,U*y,F eps){__shared__ F sh[256];int t=threadIdx.x,i=blockIdx.x*512+t;float a=f(x[i]),b=f(x[i+256]),s=rsqrtf(sum256(a*a+b*b,sh)/512+eps);y[i]=bits((a*s)*w[t]);y[i+256]=bits((b*s)*w[t+256]);}
}
extern "C" int ljq_table_rot(U*x,const F*freq,int m,int h,int d,int r,int inv,mcStream_t st){if(!x||!freq||m<1||h<1||r<2||r%2||r>d||d>512)return -1;table_rot<<<m*h,r/2,0,st>>>(x,freq,h,d,r,inv);return mcGetLastError();}
namespace {
__device__ __forceinline__ U kv_quantize(F v) {
    F mx = fabsf(v);
    for (int d = 16; d; d >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0ULL, mx, d, 64));
    F sc = exp2f(ceilf(log2f(fmaxf(mx, 1e-4f) / 448.f)));
    F u = fminf(448.f, fabsf(v / sc));
    F step = exp2f(fmaxf(-9.f, floorf(log2f(fmaxf(u, 1e-30f))) - 3.f));
    return bits(copysignf(nearbyintf(u / step) * step * sc, v));
}

__device__ __forceinline__ void prepare_kv(const U* x, const F* w, const F* freq, U* y, F eps, F* sh) {
    int t = threadIdx.x;
    F a = f(x[t]), b = f(x[t+256]);
    F s = rsqrtf(decode_reduce256(a*a + b*b, sh) / 512.f + eps);
    a = f(bits((a*s) * w[t]));
    b = f(bits((b*s) * w[t+256]));
    // The 64 rotary channels are exactly the last wave. Keep both BF16 boundaries.
    if (t >= 192) {
        int i = (t - 192) & ~1;
        F c = freq[i], sn = freq[i+1];
        F u = __shfl_sync(~0ULL, b, i, 64), v = __shfl_sync(~0ULL, b, i+1, 64);
        b = f(bits((t & 1) ? u * sn + v * c : u * c - v * sn));
    }
    y[t] = kv_quantize(a);
    y[t+256] = kv_quantize(b);
}

__global__ void kv_prep_fused_k(const U* x, const F* w, const F* freq, U* y, F eps) {
    __shared__ F sh[256];
    int row = blockIdx.x;
    prepare_kv(x + row*512, w, freq + row*64, y + row*512, eps, sh);
}

__global__ void qakv_prep_fused_k(const U* qkr, const F* qw, const F* kvw, const F* freq, U* qn, U* kv, F eps) {
    __shared__ F sh[256];
    int kind = blockIdx.x, row = blockIdx.y, t = threadIdx.x;
    const U* xr = qkr + row * 1792;
    if (kind == 0) {
        F acc = 0.f;
        for (int j = t; j < 1280; j += 256) {
            F v = f(xr[j]);
            acc += v * v;
        }
        F s = rsqrtf(decode_reduce256(acc, sh) / 1280.f + eps);
        U* dst = qn + row * 1280;
        for (int j = t; j < 1280; j += 256) {
            dst[j] = bits(f(xr[j]) * s * qw[j]);
        }
    } else {
        prepare_kv(xr + 1280, kvw, freq + row*64, kv + row*512, eps, sh);
    }
}

template<int MT>
__global__ void qakv_prep_fused_xp_k(const U* qkr, const F* qw, const F* kvw, const F* freq,
                                     U* qn, U* kv, signed char* qn_xp, F* qn_xs, F eps) {
    __shared__ F sh[256];
    int kind = blockIdx.x, row = blockIdx.y, t = threadIdx.x;
    const U* xr = qkr + row * 1792;
    if (kind == 0) {
        // 1280 = 320 groups of 4 cols -> 256 threads, max 2 groups per thread (8 floats in registers!)
        F vals[8];
        F acc = 0.f;
        int cnt = 0;
        for (int g = t; g < 320; g += 256) {
            int j0 = g << 2;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                F v = f(xr[j0 + b]);
                vals[cnt * 4 + b] = v;
                acc += v * v;
            }
            ++cnt;
        }
        F s = rsqrtf(decode_reduce256(acc, sh) / 1280.f + eps);
        U* dst = qn + row * 1280;
        F mx = 0.f;
        cnt = 0;
        for (int g = t; g < 320; g += 256) {
            int j0 = g << 2;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                F yv = vals[cnt * 4 + b] * s * qw[j0 + b];
                vals[cnt * 4 + b] = yv;
                dst[j0 + b] = bits(yv);
                F av = fabsf(yv);
                if (av > mx) mx = av;
            }
            ++cnt;
        }
        __syncthreads();  // all waves have consumed the RMS sum before reusing sh
        F row_max = decode_reduce256<true>(mx, sh);
        F sc = row_max > 1e-30f ? (row_max / 127.f) : 1.f;
        F inv_s = row_max > 1e-30f ? (127.f / row_max) : 0.f;
        if (t == 0) qn_xs[row] = sc;

        int mt = row >> 4;
        int r = row & 15;
        cnt = 0;
        for (int g = t; g < 320; g += 256) {
            int col0 = g << 2;
            int k64 = col0 >> 6;
            int t4 = (col0 >> 4) & 3;
            int kg = (col0 >> 2) & 3;
            int lane = (kg << 4) | r;
            auto qi = [inv_s](F v) -> unsigned {
                F q = rintf(v * inv_s);
                if (q > 127.f) q = 127.f;
                if (q < -127.f) q = -127.f;
                return (unsigned)(unsigned char)(signed char)(int)q;
            };
            unsigned pk = qi(vals[cnt * 4 + 0]) | (qi(vals[cnt * 4 + 1]) << 8) |
                          (qi(vals[cnt * 4 + 2]) << 16) | (qi(vals[cnt * 4 + 3]) << 24);
            size_t off = (((size_t)k64 * MT + mt) * 64 + lane) * 4 + t4;
            reinterpret_cast<unsigned*>(qn_xp)[off] = pk;
            ++cnt;
        }
    } else {
        prepare_kv(xr + 1280, kvw, freq + row*64, kv + row*512, eps, sh);
    }
}

}
extern "C" int ljq_kv_prepare(const U*x,const F*w,const F*freq,U*y,int batch,F eps,mcStream_t st){if(batch<1||batch>128||!(eps>0))return -1;kv_prep_fused_k<<<6*batch,256,0,st>>>(x,w,freq,y,eps);return mcGetLastError();}
extern "C" int ljq_qakv_prepare(const U*qkr,const F*qw,const F*kvw,const F*freq,U*qn,U*kv,int batch,F eps,mcStream_t st){if(!qkr||!qw||!kvw||!freq||!qn||!kv||batch<1||batch>128||!(eps>0))return -1;qakv_prep_fused_k<<<dim3(2,6*batch),256,0,st>>>(qkr,qw,kvw,freq,qn,kv,eps);return mcGetLastError();}

extern "C" int ljq_qakv_prepare_xp(const U* qkr, const F* qw, const F* kvw, const F* freq,
                                   U* qn, U* kv, signed char* qn_xp, F* qn_xs, int batch, F eps, mcStream_t st) {
    if (!qkr || !qw || !kvw || !freq || !qn || !kv || !qn_xp || !qn_xs || batch < 1 || batch > 32 || !(eps > 0)) return -1;
    int rows = 6 * batch;
    int mt = (rows + 15) >> 4;
    switch (mt) {
        case 1: qakv_prep_fused_xp_k<1><<<dim3(2, rows), 256, 0, st>>>(qkr, qw, kvw, freq, qn, kv, qn_xp, qn_xs, eps); break;
        case 2: qakv_prep_fused_xp_k<2><<<dim3(2, rows), 256, 0, st>>>(qkr, qw, kvw, freq, qn, kv, qn_xp, qn_xs, eps); break;
        case 3: qakv_prep_fused_xp_k<3><<<dim3(2, rows), 256, 0, st>>>(qkr, qw, kvw, freq, qn, kv, qn_xp, qn_xs, eps); break;
        case 4: qakv_prep_fused_xp_k<4><<<dim3(2, rows), 256, 0, st>>>(qkr, qw, kvw, freq, qn, kv, qn_xp, qn_xs, eps); break;
        case 5: qakv_prep_fused_xp_k<5><<<dim3(2, rows), 256, 0, st>>>(qkr, qw, kvw, freq, qn, kv, qn_xp, qn_xs, eps); break;
        case 6: qakv_prep_fused_xp_k<6><<<dim3(2, rows), 256, 0, st>>>(qkr, qw, kvw, freq, qn, kv, qn_xp, qn_xs, eps); break;
        case 7: qakv_prep_fused_xp_k<7><<<dim3(2, rows), 256, 0, st>>>(qkr, qw, kvw, freq, qn, kv, qn_xp, qn_xs, eps); break;
        case 8: qakv_prep_fused_xp_k<8><<<dim3(2, rows), 256, 0, st>>>(qkr, qw, kvw, freq, qn, kv, qn_xp, qn_xs, eps); break;
        case 9: qakv_prep_fused_xp_k<9><<<dim3(2, rows), 256, 0, st>>>(qkr, qw, kvw, freq, qn, kv, qn_xp, qn_xs, eps); break;
        case 10: qakv_prep_fused_xp_k<10><<<dim3(2, rows), 256, 0, st>>>(qkr, qw, kvw, freq, qn, kv, qn_xp, qn_xs, eps); break;
        case 11: qakv_prep_fused_xp_k<11><<<dim3(2, rows), 256, 0, st>>>(qkr, qw, kvw, freq, qn, kv, qn_xp, qn_xs, eps); break;
        case 12: qakv_prep_fused_xp_k<12><<<dim3(2, rows), 256, 0, st>>>(qkr, qw, kvw, freq, qn, kv, qn_xp, qn_xs, eps); break;
        default: return -1;
    }
    return mcGetLastError();
}

namespace {
__global__ void qakv_prep_fused_fp8_xp_k(const U*__restrict__ x, const F*__restrict__ qw,
                                         const F*__restrict__ kvw, const F*__restrict__ freq,
                                         U*__restrict__ qn, U*__restrict__ kv,
                                         uint4*__restrict__ qxp, F*__restrict__ qxs,
                                         int M, F eps) {
    __shared__ F sh[256];
    int row = blockIdx.x, t = threadIdx.x;
    if (blockIdx.y == 1) {
        if (row < M) {
            prepare_kv(x + (size_t)row * 1792 + 1280, kvw, freq + (size_t)row * 64, kv + (size_t)row * 512, eps, sh);
        }
        return;
    }
    int mt = (M + 15) >> 4;
    int m_tile = row >> 4, r_loc = row & 15;
    if (row >= M) {
        uint4 zero = make_uint4(0, 0, 0, 0);
        if (t < 160) {
            int k32 = t >> 2, k_grp = t & 3;
            qxp[((size_t)k32 * mt + m_tile) * 64 + ((k_grp << 4) | r_loc)] = zero;
        }
        return;
    }
    const U* xr = x + (size_t)row * 1792;
    U* qo = qn + (size_t)row * 1280;
    F va[4], vb[4];
    F qsq = 0.f;
    if (t < 160) {
        int k32 = t >> 2, k_grp = t & 3;
        int c0 = k32 * 32 + k_grp * 4;
        int c1 = c0 + 16;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            F a = f(xr[c0 + j]), b2 = f(xr[c1 + j]);
            va[j] = a; vb[j] = b2;
            qsq += a * a + b2 * b2;
        }
    }
    F qrms = rsqrtf(decode_reduce256(qsq, sh) / 1280.f + eps);
    U ba[4], bb[4];
    F amax = 0.f;
    if (t < 160) {
        int k32 = t >> 2, k_grp = t & 3;
        int c0 = k32 * 32 + k_grp * 4;
        int c1 = c0 + 16;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            U ua = bits(va[j] * qrms * qw[c0 + j]);
            U ub = bits(vb[j] * qrms * qw[c1 + j]);
            qo[c0 + j] = ua; qo[c1 + j] = ub;
            ba[j] = ua; bb[j] = ub;
            amax = fmaxf(amax, fabsf(f(ua)));
            amax = fmaxf(amax, fabsf(f(ub)));
        }
    }
    __syncthreads();
    F mx = decode_reduce256<true>(amax, sh);
    F sc = (mx > 32768.0f) ? (mx / 32768.0f) : 1.0f;
    if (t == 0) qxs[row] = sc;
    F inv = (sc == 1.0f) ? 1.0f : (1.0f / sc);
    if (t < 160) {
        int k32 = t >> 2, k_grp = t & 3;
        U h0 = f2h(f(ba[0]) * inv);
        U h1 = f2h(f(ba[1]) * inv);
        U h2 = f2h(f(ba[2]) * inv);
        U h3 = f2h(f(ba[3]) * inv);
        U h4 = f2h(f(bb[0]) * inv);
        U h5 = f2h(f(bb[1]) * inv);
        U h6 = f2h(f(bb[2]) * inv);
        U h7 = f2h(f(bb[3]) * inv);
        int dst_lane = (k_grp << 4) | r_loc;
        qxp[((size_t)k32 * mt + m_tile) * 64 + dst_lane] = make_uint4(
            (unsigned int)h0 | ((unsigned int)h1 << 16),
            (unsigned int)h2 | ((unsigned int)h3 << 16),
            (unsigned int)h4 | ((unsigned int)h5 << 16),
            (unsigned int)h6 | ((unsigned int)h7 << 16));
    }
}
}
extern "C" int ljq_qakv_prepare_fp8_xp(const U* x,const F* qw,const F* kvw,const F* freq,U* qn,U* kv,unsigned char* qn_xp,F* qn_xs,int batch,F eps,mcStream_t s){
    int M = 6*batch;
    int mt = (M + 15) >> 4;
    qakv_prep_fused_fp8_xp_k<<<dim3(mt*16,2),256,0,s>>>(x,qw,kvw,freq,qn,kv,(uint4*)qn_xp,qn_xs,M,eps);
    return mcGetLastError();
}
