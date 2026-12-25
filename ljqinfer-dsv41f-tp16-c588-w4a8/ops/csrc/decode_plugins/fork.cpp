#include "ops.h"
#include "decode_reduce.h"
#include <cmath>
#include <maca_fp16.h>
namespace {
using U = unsigned short; using L = long long; using F = float; using S = mcStream_t;
using U4 = U __attribute__((ext_vector_type(4)));
using F4 = F __attribute__((ext_vector_type(4)));

__device__ __forceinline__ F cv(U x) { return __uint_as_float(unsigned(x) << 16); }
__device__ __forceinline__ U bf(F x) { unsigned a = __float_as_uint(x); return (a + 32767u + ((a >> 16) & 1u)) >> 16; }
__device__ __forceinline__ U f2h(F x) { __half h = __float2half_rn(x); return *reinterpret_cast<const U*>(&h); }

__device__ __forceinline__ void hc_sinkhorn_wave(float* z, const float* st, const float* s, const float* b,
                                                 float* pre, float* post, float* comb,
                                                 int r, int t, int iters, float eps) {
    float v = 0.f;
    if (t < 24) { v = z[r * 24 + t] * st[r]; z[r * 24 + t] = v; }
    if (t < 4) pre[r * 4 + t] = __fdividef(1.f, 1.f + __expf(-(v * s[0] + b[t]))) + eps;
    if (t >= 4 && t < 8) post[r * 4 + t - 4] = __fdividef(2.f, 1.f + __expf(-(v * s[1] + b[t])));
    float a = __shfl_sync(~0ULL, v, 8 + (t & 15), 64) * s[2] + b[8 + (t & 15)];
    float m = a;
    m = fmaxf(m, __shfl_xor_sync(~0ULL, m, 1, 64));
    m = fmaxf(m, __shfl_xor_sync(~0ULL, m, 2, 64));
    a = __expf(a - m);
    float sum = a;
    sum += __shfl_xor_sync(~0ULL, sum, 1, 64);
    sum += __shfl_xor_sync(~0ULL, sum, 2, 64);
    a = __fdividef(a, sum) + eps;
    #pragma unroll 4
    for (int k = 0; k < iters; ++k) {
        if (k) {
            sum = a;
            sum += __shfl_xor_sync(~0ULL, sum, 1, 64);
            sum += __shfl_xor_sync(~0ULL, sum, 2, 64);
            a = __fdividef(a, sum + eps);
        }
        sum = a;
        sum += __shfl_xor_sync(~0ULL, sum, 4, 64);
        sum += __shfl_xor_sync(~0ULL, sum, 8, 64);
        a = __fdividef(a, sum + eps);
    }
    if (t < 16) comb[r * 16 + t] = a;
}

__global__ void fusedhc(float* z, const float* st, const float* s, const float* b,
                        float* pre, float* post, float* comb,
                        const U* x, const F* w, U* y, int iters, float eps, float neps) {
    __shared__ F pr[4];
    __shared__ F buf[256];
    int r = blockIdx.x, t = threadIdx.x;
    if (t < 64) {
        hc_sinkhorn_wave(z, st, s, b, pre, post, comb, r, t, iters, eps);
        if (t < 4) pr[t] = pre[r * 4 + t];
    }
    __syncthreads();
    F p0 = pr[0], p1 = pr[1], p2 = pr[2], p3 = pr[3];
    const U4* x0 = (const U4*)(x + (size_t)(r * 4 + 0) * 5120);
    const U4* x1 = (const U4*)(x + (size_t)(r * 4 + 1) * 5120);
    const U4* x2 = (const U4*)(x + (size_t)(r * 4 + 2) * 5120);
    const U4* x3 = (const U4*)(x + (size_t)(r * 4 + 3) * 5120);
    F4 keep[5];
    F a = 0.f;
    #pragma unroll
    for (int it = 0; it < 5; ++it) {
        int vec = t + it * 256;
        U4 v0 = x0[vec], v1 = x1[vec], v2 = x2[vec], v3 = x3[vec];
        F4 zv;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            F s4 = cv(v0[q]) * p0 + cv(v1[q]) * p1 + cv(v2[q]) * p2 + cv(v3[q]) * p3;
            s4 = cv(bf(s4));
            zv[q] = s4;
            a += s4 * s4;
        }
        keep[it] = zv;
    }
    F scale = rsqrtf(decode_reduce256(a, buf) / 5120.f + neps);
    U4* y_out = (U4*)(y + (size_t)r * 5120);
    #pragma unroll
    for (int it = 0; it < 5; ++it) {
        int vec = t + it * 256;
        F4 zv = keep[it];
        U4 out;
        #pragma unroll
        for (int q = 0; q < 4; ++q) out[q] = bf(zv[q] * scale * (w ? w[vec * 4 + q] : 1.f));
        y_out[vec] = out;
    }
}

__global__ void fork15(float* z, const float* st, const float* s, const float* b,
                       float* pre, float* post, float* comb,
                       const U* x, const F* prev, const F* w, U* y, int iters, float eps, float neps) {
    int r = blockIdx.x, t = threadIdx.x;
    if (blockIdx.y == 1) {
        if (t < 64) hc_sinkhorn_wave(z, st, s, b, pre, post, comb, r, t, iters, eps);
        return;
    }
    __shared__ F buf[256];
    F p0 = prev[r * 4 + 0], p1 = prev[r * 4 + 1], p2 = prev[r * 4 + 2], p3 = prev[r * 4 + 3];
    const U4* x0 = (const U4*)(x + (size_t)(r * 4 + 0) * 5120);
    const U4* x1 = (const U4*)(x + (size_t)(r * 4 + 1) * 5120);
    const U4* x2 = (const U4*)(x + (size_t)(r * 4 + 2) * 5120);
    const U4* x3 = (const U4*)(x + (size_t)(r * 4 + 3) * 5120);
    F4 keep[5];
    F a = 0.f;
    #pragma unroll
    for (int it = 0; it < 5; ++it) {
        int vec = t + it * 256;
        U4 v0 = x0[vec], v1 = x1[vec], v2 = x2[vec], v3 = x3[vec];
        F4 zv;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            F s4 = cv(v0[q]) * p0 + cv(v1[q]) * p1 + cv(v2[q]) * p2 + cv(v3[q]) * p3;
            s4 = cv(bf(s4));
            zv[q] = s4;
            a += s4 * s4;
        }
        keep[it] = zv;
    }
    F scale = rsqrtf(decode_reduce256(a, buf) / 5120.f + neps);
    U4* y_out = (U4*)(y + (size_t)r * 5120);
    #pragma unroll
    for (int it = 0; it < 5; ++it) {
        int vec = t + it * 256;
        F4 zv = keep[it];
        U4 out;
        #pragma unroll
        for (int q = 0; q < 4; ++q) out[q] = bf(zv[q] * scale * (w ? w[vec * 4 + q] : 1.f));
        y_out[vec] = out;
    }
}

__device__ __forceinline__ void collapse_rms_xp(const U* x, F p0, F p1, F p2, F p3,
                                                const F* w, U* y, signed char* xp, F* xs,
                                                int r, int MT, float neps, F* buf) {
    int t = threadIdx.x;
    const U4* x0 = (const U4*)(x + (size_t)(r * 4 + 0) * 5120);
    const U4* x1 = (const U4*)(x + (size_t)(r * 4 + 1) * 5120);
    const U4* x2 = (const U4*)(x + (size_t)(r * 4 + 2) * 5120);
    const U4* x3 = (const U4*)(x + (size_t)(r * 4 + 3) * 5120);
    F4 weights[5];
    #pragma unroll
    for (int i = 0; i < 5; ++i) weights[i] = w ? ((const F4*)w)[t+256*i] : F4{1,1,1,1};
    F4 keep[5];
    F a = 0.f;
    #pragma unroll
    for (int it = 0; it < 5; ++it) {
        int vec = t + it * 256;
        U4 v0 = x0[vec], v1 = x1[vec], v2 = x2[vec], v3 = x3[vec];
        F4 zv;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            F s4 = cv(v0[q]) * p0 + cv(v1[q]) * p1 + cv(v2[q]) * p2 + cv(v3[q]) * p3;
            s4 = cv(bf(s4));
            zv[q] = s4;
            a += s4 * s4;
        }
        keep[it] = zv;
    }
    F scale = rsqrtf(decode_reduce256(a, buf) / 5120.f + neps);
    F mx = 0.f;
    U4* y_out = (U4*)(y + (size_t)r * 5120);
    #pragma unroll
    for (int it = 0; it < 5; ++it) {
        int vec = t + it * 256;
        F4 zv = keep[it];
        U4 out;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            F yv = zv[q] * scale * weights[it][q];
            out[q] = bf(yv);
            zv[q] = cv(out[q]);
            mx = fmaxf(mx, fabsf(zv[q]));
        }
        y_out[vec] = out;
        keep[it] = zv;
    }
    // The second scratch tile avoids a barrier after reading the RMS sum.
    F sc = fmaxf(decode_reduce256<true>(mx, buf + 256) / 127.f, 1e-7f);
    if (!t) xs[r] = sc;
    F inv = 1.f / sc;
    int mt = r >> 4, c = r & 15;
    #pragma unroll
    for (int it = 0; it < 5; ++it) {
        int vec = t + it * 256;
        int col0 = vec * 4, kb = col0 >> 6, tk = (col0 >> 4) & 3, rg = (col0 >> 2) & 3;
        F4 zv = keep[it];
        unsigned int pack = 0;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            int iv = (int)rintf(zv[q] * inv);
            iv = iv < -127 ? -127 : (iv > 127 ? 127 : iv);
            pack |= ((unsigned int)(unsigned char)(signed char)iv) << (q * 8);
        }
        size_t off = (((size_t)kb * MT + mt) * 64 + ((rg << 4) | c)) * 16 + (size_t)tk * 4;
        *reinterpret_cast<unsigned int*>(xp + off) = pack;
    }
}

__global__ void fusedhc_xp(float* z, const float* st, const float* s, const float* b,
                           float* pre, float* post, float* comb,
                           const U* x, const F* w, U* y, signed char* xp, F* xs,
                           int MT, int iters, float eps, float neps) {
    __shared__ F pr[4];
    __shared__ F buf[512];
    int r = blockIdx.x, t = threadIdx.x;
    if (t < 64) {
        hc_sinkhorn_wave(z, st, s, b, pre, post, comb, r, t, iters, eps);
        if (t < 4) pr[t] = pre[r * 4 + t];
    }
    __syncthreads();
    collapse_rms_xp(x, pr[0], pr[1], pr[2], pr[3], w, y, xp, xs, r, MT, neps, buf);
}

__global__ void fork15_xp(float* z, const float* st, const float* s, const float* b,
                          float* pre, float* post, float* comb,
                          const U* x, const F* prev, const F* w, U* y, signed char* xp, F* xs,
                          int MT, int iters, float eps, float neps) {
    int r = blockIdx.x, t = threadIdx.x;
    if (blockIdx.y == 1) {
        if (t < 64) hc_sinkhorn_wave(z, st, s, b, pre, post, comb, r, t, iters, eps);
        return;
    }
    __shared__ F buf[512];
    collapse_rms_xp(x, prev[r * 4 + 0], prev[r * 4 + 1], prev[r * 4 + 2], prev[r * 4 + 3],
                    w, y, xp, xs, r, MT, neps, buf);
}

__device__ __forceinline__ void collapse_rms_fp8_xp(const U* x, F p0, F p1, F p2, F p3,
                                                    const F* w, U* y, uint4* xp, F* xs,
                                                    int r, int M, F neps, F* buf) {
    int t = threadIdx.x;
    int mt = (M + 15) >> 4;
    int m_tile = r >> 4, r_loc = r & 15;
    if (r >= M) {
        uint4 zero = make_uint4(0, 0, 0, 0);
        for (int idx = t; idx < 640; idx += 256) {
            int k32 = idx >> 2, k_grp = idx & 3;
            xp[((size_t)k32 * mt + m_tile) * 64 + ((k_grp << 4) | r_loc)] = zero;
        }
        return;
    }
    const U* xr = x + (L)r * 20480;
    U* yr = y + (L)r * 5120;
    F va[3][4], vb[3][4];
    F sq = 0.f;
    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        int idx = t + it * 256;
        if (idx < 640) {
            int k32 = idx >> 2, k_grp = idx & 3;
            int c0 = k32 * 32 + k_grp * 4;
            int c1 = c0 + 16;
            U4 x0a = *reinterpret_cast<const U4*>(xr + c0);
            U4 x1a = *reinterpret_cast<const U4*>(xr + 5120 + c0);
            U4 x2a = *reinterpret_cast<const U4*>(xr + 10240 + c0);
            U4 x3a = *reinterpret_cast<const U4*>(xr + 15360 + c0);
            U4 x0b = *reinterpret_cast<const U4*>(xr + c1);
            U4 x1b = *reinterpret_cast<const U4*>(xr + 5120 + c1);
            U4 x2b = *reinterpret_cast<const U4*>(xr + 10240 + c1);
            U4 x3b = *reinterpret_cast<const U4*>(xr + 15360 + c1);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                F a = cv(x0a[j])*p0 + cv(x1a[j])*p1 + cv(x2a[j])*p2 + cv(x3a[j])*p3;
                F b2 = cv(x0b[j])*p0 + cv(x1b[j])*p1 + cv(x2b[j])*p2 + cv(x3b[j])*p3;
                va[it][j] = a;
                vb[it][j] = b2;
                sq += a * a + b2 * b2;
            }
        }
    }
    buf[t] = sq;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (t < s) buf[t] += buf[t + s];
        __syncthreads();
    }
    F rms = rsqrtf(buf[0] / 5120.f + neps);
    U ba[3][4], bb[3][4];
    F amax = 0.f;
    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        int idx = t + it * 256;
        if (idx < 640) {
            int k32 = idx >> 2, k_grp = idx & 3;
            int c0 = k32 * 32 + k_grp * 4;
            int c1 = c0 + 16;
            F4 wa = *reinterpret_cast<const F4*>(w + c0);
            F4 wb = *reinterpret_cast<const F4*>(w + c1);
            U4 oa, ob;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                U ua = bf(va[it][j] * rms * wa[j]);
                U ub = bf(vb[it][j] * rms * wb[j]);
                oa[j] = ua; ob[j] = ub;
                ba[it][j] = ua; bb[it][j] = ub;
                amax = fmaxf(amax, fabsf(cv(ua)));
                amax = fmaxf(amax, fabsf(cv(ub)));
            }
            *reinterpret_cast<U4*>(yr + c0) = oa;
            *reinterpret_cast<U4*>(yr + c1) = ob;
        }
    }
    buf[t] = amax;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (t < s) buf[t] = fmaxf(buf[t], buf[t + s]);
        __syncthreads();
    }
    if (t == 0) {
        F mx = buf[0];
        F sc = (mx > 32768.0f) ? (mx / 32768.0f) : 1.0f;
        xs[r] = sc;
        buf[0] = (sc == 1.0f) ? 1.0f : (1.0f / sc);
    }
    __syncthreads();
    F inv = buf[0];
    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        int idx = t + it * 256;
        if (idx < 640) {
            int k32 = idx >> 2, k_grp = idx & 3;
            U h0 = f2h(cv(ba[it][0]) * inv);
            U h1 = f2h(cv(ba[it][1]) * inv);
            U h2 = f2h(cv(ba[it][2]) * inv);
            U h3 = f2h(cv(ba[it][3]) * inv);
            U h4 = f2h(cv(bb[it][0]) * inv);
            U h5 = f2h(cv(bb[it][1]) * inv);
            U h6 = f2h(cv(bb[it][2]) * inv);
            U h7 = f2h(cv(bb[it][3]) * inv);
            int dst_lane = (k_grp << 4) | r_loc;
            xp[((size_t)k32 * mt + m_tile) * 64 + dst_lane] = make_uint4(
                (unsigned int)h0 | ((unsigned int)h1 << 16),
                (unsigned int)h2 | ((unsigned int)h3 << 16),
                (unsigned int)h4 | ((unsigned int)h5 << 16),
                (unsigned int)h6 | ((unsigned int)h7 << 16));
        }
    }
}

__global__ void fusedhc_fp8_xp(float* z, const float* st, const float* s, const float* b,
                               float* pre, float* post, float* comb,
                               const U* x, const F* w, U* y, uint4* xp, F* xs,
                               int M, int iters, float eps, float neps) {
    __shared__ F pr[4];
    __shared__ F buf[256];
    int r = blockIdx.x, t = threadIdx.x;
    if (r < M) {
        if (t < 64) {
            hc_sinkhorn_wave(z, st, s, b, pre, post, comb, r, t, iters, eps);
            if (t < 4) pr[t] = pre[r * 4 + t];
        }
        __syncthreads();
    }
    collapse_rms_fp8_xp(x, r < M ? pr[0] : 0.f, r < M ? pr[1] : 0.f,
                        r < M ? pr[2] : 0.f, r < M ? pr[3] : 0.f,
                        w, y, xp, xs, r, M, neps, buf);
}

__global__ void fork15_fp8_xp(float* z, const float* st, const float* s, const float* b,
                              float* pre, float* post, float* comb,
                              const U* x, const F* prev, const F* w, U* y, uint4* xp, F* xs,
                              int M, int iters, float eps, float neps) {
    int r = blockIdx.x, t = threadIdx.x;
    if (blockIdx.y == 1) {
        if (r < M && t < 64) hc_sinkhorn_wave(z, st, s, b, pre, post, comb, r, t, iters, eps);
        return;
    }
    __shared__ F buf[256];
    collapse_rms_fp8_xp(x, r < M ? prev[r * 4 + 0] : 0.f, r < M ? prev[r * 4 + 1] : 0.f,
                        r < M ? prev[r * 4 + 2] : 0.f, r < M ? prev[r * 4 + 3] : 0.f,
                        w, y, xp, xs, r, M, neps, buf);
}
}
extern "C" {
int r8hc(S st, float* z, const float* s, const float* sc, const float* b, float* pre, float* post, float* c,
         const U* x, const float* prev, const float* w, U* y, int batch, int iters, float hce, float ne) {
    if (prev == pre) fusedhc<<<6*batch, 256, 0, st>>>(z, s, sc, b, pre, post, c, x, w, y, iters, hce, ne);
    else fork15<<<dim3(6*batch, 2), 256, 0, st>>>(z, s, sc, b, pre, post, c, x, prev, w, y, iters, hce, ne);
    return (int)mcGetLastError();
}
int r8hc_xp(S s, F* z, const F* f, const F* sc, const F* b, F* pre, F* post, F* comb,
                       const U* x, const F* prev, const F* w, U* y, signed char* xp, F* xs,
                       int batch, int iters, F eps, F neps) {
    int M = batch * 6;
    if (M < 1) return -1;
    int MT = (M + 15) >> 4;
    if (prev == pre) fusedhc_xp<<<M, 256, 0, s>>>(z, f, sc, b, pre, post, comb, x, w, y, xp, xs, MT, iters, eps, neps);
    else fork15_xp<<<dim3(M, 2), 256, 0, s>>>(z, f, sc, b, pre, post, comb, x, prev, w, y, xp, xs, MT, iters, eps, neps);
    return mcGetLastError();
}
int r8hc_fp8_xp(S st, float* z, const float* s, const float* sc, const float* b, float* pre, float* post, float* c,
                const U* x, const float* prev, const float* w, U* y, unsigned char* xp, float* xs, int batch, int iters, float hce, float ne) {
    int M = 6 * batch;
    int mt = (M + 15) >> 4;
    if (prev == pre) fusedhc_fp8_xp<<<mt*16, 256, 0, st>>>(z, s, sc, b, pre, post, c, x, w, y, (uint4*)xp, xs, M, iters, hce, ne);
    else fork15_fp8_xp<<<dim3(mt*16, 2), 256, 0, st>>>(z, s, sc, b, pre, post, c, x, prev, w, y, (uint4*)xp, xs, M, iters, hce, ne);
    return (int)mcGetLastError();
}
}
