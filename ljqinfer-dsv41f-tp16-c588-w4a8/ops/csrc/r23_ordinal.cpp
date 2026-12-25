#include <mcr/mc_runtime.h>
#ifdef SPL
#undef SPL
#endif

#include <stdint.h>

#include "routed_types.h"
__device__ __forceinline__ Q pack(unsigned u){
    u = (u | (u << 8)) & 0x00ff00ffu;
    u = (u | (u << 4)) & 0x0f0f0f0fu;
    return u | ((u & 0x08080808u) * 30u);
}

template <int K>
__device__ __forceinline__ void quant(const U* x, signed char* q, float* sc) {
    int t = threadIdx.x;
    __shared__ float v[4];
    float m = 0.f;
    U8 a[(K + 2047) / 2048];
    #pragma unroll
    for (int g = 0; g < (K + 2047) / 2048; ++g) {
        int j = t + g * 256;
        if (j < K / 8) {
            a[g] = ((const U8*)x)[j];
            #pragma unroll
            for (int d = 0; d < 8; ++d) m = fmaxf(m, fabsf(fb(a[g][d])));
        }
    }
    for (int d = 32; d; d >>= 1) m = fmaxf(m, __shfl_xor_sync(~0ULL, m, d, 64));
    if (!(t & 63)) v[t >> 6] = m;
    __syncthreads();
    m = fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3])) * (1.f / 127.f);
    if (!t) *sc = m;
    float denom = m ? m : 1.f;
    #pragma unroll
    for (int g = 0; g < (K + 2047) / 2048; ++g) {
        int j = t + g * 256;
        if (j < K / 8) {
            C8 z;
            #pragma unroll
            for (int d = 0; d < 8; ++d) z[d] = (signed char)rintf(fminf(127.f, fmaxf(-127.f, fb(a[g][d]) / denom)));
            // Within K64 transpose 4x4 int32 words at the producer. One MMA
            // lane then reads all four K16 slices with one aligned I4 load.
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                int k = j * 2 + i;
                ((Q*)q)[k / 16 * 16 + k % 4 * 4 + k % 16 / 4] = __builtin_bit_cast(Q2, z)[i];
            }
        }
    }
    __syncthreads();
}

// MetaV4: single-block fused prep + dynamic worklist for EP8xTP2 (E_LOCAL=48, HALF=1152, M<=192/B32).
// Worst-case ntasks <= 48 + floor(1152/16) = 120 <= 128; max slots = 192 * 6 = 1152.
struct MetaV4 {
    int ntasks;
    int total_hits;
    int task_exp[128];
    int task_nt[128];
    int task_slots[128][16];
    int hit_slots[1152];
};

static constexpr int EP16_E_LOCAL = 48;
static constexpr int EP16_HALF = 1152;
static constexpr int EP16_N13 = 2304;
static constexpr int EP16_N2 = 5120;

#include "routed_fp4.h"

template<int S>
__global__ __launch_bounds__(64 * S) void fp4_up_fused(
    const U* __restrict__ x, const U* __restrict__ w, const U* __restrict__ sc,
    U* __restrict__ qa, const MetaV4* __restrict__ meta,
    const float* __restrict__ p, const float* __restrict__ silu, float lim)
{
    constexpr int K = 5120, N = EP16_N13;
    int wave = threadIdx.x >> 6, lane = threadIdx.x & 63, r = lane & 15, g = lane >> 4;
    int col = blockIdx.x * 64;
    __shared__ F4 red[(S - 1) * 4 * 64];

    for (int task = blockIdx.y; task < meta->ntasks; task += gridDim.y) {
        int e = meta->task_exp[task], nt = meta->task_nt[task];
        int row = meta->task_slots[task][r < nt ? r : 0];
        F4 a[4] = {};
        fp4_dot<K, N, S, 4>(x + (size_t)(row / 6) * K, w + (size_t)e * (K * N / 4), sc + (size_t)e * (K * N / 128), col, wave, lane, a);
        if (wave) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) red[((wave - 1) * 4 + i) * 64 + lane] = a[i];
        }
        __syncthreads();
        if (!wave) {
            #pragma unroll
            for (int s = 1; s < S; ++s)
                #pragma unroll
                for (int i = 0; i < 4; ++i) a[i] += red[((s - 1) * 4 + i) * 64 + lane];
            if (r < nt) {
                float pr = p[row];
                U b0[4], b1[4];
                int m = 0x38d2;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    U g0 = bf(a[0][j] * 0.5f);
                    float u0 = fb(bf(a[1][j] * 0.5f));
                    U v0 = bf((silu[g0] * fmaxf(-lim, fminf(lim, u0))) * pr);
                    b0[j] = v0; m = max(m, int(v0 & 32767));
                    U g1 = bf(a[2][j] * 0.5f);
                    float u1 = fb(bf(a[3][j] * 0.5f));
                    U v1 = bf((silu[g1] * fmaxf(-lim, fminf(lim, u1))) * pr);
                    b1[j] = v1; m = max(m, int(v1 & 32767));
                }
                m = max(m, __shfl_xor_sync(~0ULL, m, 16, 64));
                m = max(m, __shfl_xor_sync(~0ULL, m, 32, 64));
                int floor_exp = (m >> 7) - 8 + int((m & 127) > 96) - 6;
                U8 q8;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int e0 = max(floor_exp, int(b0[j] >> 7) & 255) - 3;
                    float z0 = rintf(fb(b0[j]) * __uint_as_float((254 - e0) << 23)) * __uint_as_float(e0 << 23);
                    q8[j] = __builtin_bit_cast(U, (_Float16)z0);
                    int e1 = max(floor_exp, int(b1[j] >> 7) & 255) - 3;
                    float z1 = rintf(fb(b1[j]) * __uint_as_float((254 - e1) << 23)) * __uint_as_float(e1 << 23);
                    q8[4 + j] = __builtin_bit_cast(U, (_Float16)z1);
                }
                int c32 = blockIdx.x * 32;
                ((I4*)(qa + (size_t)row * EP16_HALF))[((c32 >> 6) * 4 + g) * 2 + ((c32 >> 5) & 1)] = __builtin_bit_cast(I4, q8);
            }
        }
        __syncthreads();
    }
}

template<int S, int T>
__global__ __launch_bounds__(64 * S) void fp4_down(
    const U* __restrict__ qa, const U* __restrict__ w, const U* __restrict__ sc,
    U* __restrict__ part, const MetaV4* __restrict__ meta)
{
    constexpr int K = EP16_HALF, N = EP16_N2;
    int wave = threadIdx.x >> 6, lane = threadIdx.x & 63, r = lane & 15, g = lane >> 4;
    int col = blockIdx.x * 16 * T;
    __shared__ F4 red[S > 1 ? (S - 1) * T * 64 : 1];

    for (int task = blockIdx.y; task < meta->ntasks; task += gridDim.y) {
        int e = meta->task_exp[task], nt = meta->task_nt[task];
        int row = meta->task_slots[task][r < nt ? r : 0];
        F4 a[T] = {};
        fp4_dot<K, N, S, T>(qa + (size_t)row * K, w + (size_t)e * (K * N / 4), sc + (size_t)e * (K * N / 128), col, wave, lane, a);
        if constexpr (S > 1) {
            if (wave) {
                #pragma unroll
                for (int i = 0; i < T; ++i) red[((wave - 1) * T + i) * 64 + lane] = a[i];
            }
            __syncthreads();
        }
        if (!wave) {
            if constexpr (S > 1) {
                #pragma unroll
                for (int s = 1; s < S; ++s)
                    #pragma unroll
                    for (int i = 0; i < T; ++i) a[i] += red[((s - 1) * T + i) * 64 + lane];
            }
            if (r < nt) {
                #pragma unroll
                for (int i = 0; i < T; ++i) {
                    int c = col + 16 * i + 4 * g;
                    U4 v;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) v[j] = bf(a[i][j] * 0.5f);
                    *(U4*)(part + (size_t)row * EP16_N2 + c) = v;
                }
            }
        }
        if constexpr (S > 1) __syncthreads();
    }
}

template<bool FP4>
__global__ __launch_bounds__(256) void prep_v5(
    const U* __restrict__ x, const long long* __restrict__ id,
    signed char* __restrict__ qx, float* __restrict__ sx,
    MetaV4* __restrict__ meta, int m, long long base) {
    if (blockIdx.x < (unsigned)m) {
        int r = blockIdx.x;
        if constexpr (FP4) fp8_row<5120>(x + r*5120, (U*)qx + r*5120);
        else quant<5120>(x + (size_t)r * 5120, qx + (size_t)r * 5120, sx + r);
        return;
    }
    int t = threadIdx.x;
    int tot = m * 6;
    __shared__ int cnt[EP16_E_LOCAL];
    __shared__ int off[EP16_E_LOCAL + 1];
    __shared__ int cur[EP16_E_LOCAL];
    __shared__ int task_off[EP16_E_LOCAL + 1];
    __shared__ int slots_by_exp[1152];

    if (t < EP16_E_LOCAL) cnt[t] = 0;
    __syncthreads();

    for (int s = t; s < tot; s += 256) {
        long long e = id[s] - base;
        unsigned char hit = (e >= 0 && e < EP16_E_LOCAL) ? 1 : 0;
        if (hit) atomicAdd(&cnt[(int)e], 1);
    }
    __syncthreads();

    if (t == 0) {
        int acc = 0, tacc = 0;
        for (int e = 0; e < EP16_E_LOCAL; ++e) {
            off[e] = acc;
            cur[e] = acc;
            task_off[e] = tacc;
            int c = cnt[e];
            acc += c;
            tacc += (c + 15) >> 4;
        }
        off[EP16_E_LOCAL] = acc;
        task_off[EP16_E_LOCAL] = tacc;
        meta->total_hits = acc;
        meta->ntasks = tacc;
    }
    __syncthreads();

    for (int s = t; s < tot; s += 256) {
        long long e = id[s] - base;
        if (e >= 0 && e < EP16_E_LOCAL) {
            int pos = atomicAdd(&cur[(int)e], 1);
            slots_by_exp[pos] = s;
            meta->hit_slots[pos] = s;
        }
    }
    __syncthreads();

    if (t < EP16_E_LOCAL) {
        int c = cnt[t];
        int st = off[t];
        int ti = task_off[t];
        for (int p = 0; p < c; p += 16, ++ti) {
            int nt = (c - p < 16) ? (c - p) : 16;
            meta->task_exp[ti] = t;
            meta->task_nt[ti] = nt;
            for (int k = 0; k < nt; ++k) meta->task_slots[ti][k] = slots_by_exp[st + p + k];
        }
    }
}

// Pipeline one K64 ahead. Gate/up share one activation vector, down is single-output.
template<int K, int S, int T, bool Pair>
__device__ __forceinline__ void project(const Q* q, const U* w, int col, int wave, int lane, I4* a, I4* b = nullptr) {
    constexpr int N = Pair ? EP16_N13 : EP16_N2;
    using Word = unsigned long long;
    struct Tile { Word weight[Pair ? 2 : 1][T]; I4 x; };
    auto load = [&](int j) {
        Tile tile;
        const Word* src = (const Word*)w + (j * N + col) * 4 + lane;
        #pragma unroll
        for (int n = 0; n < T; ++n) {
            tile.weight[0][n] = src[n * 64];
            if constexpr (Pair) tile.weight[1][n] = src[n * 64 + EP16_HALF * 4];
        }
        tile.x = ((const I4*)q)[j * 4 + (lane >> 4)];
        return tile;
    };
    auto consume = [&](const Tile& tile) {
        #pragma unroll
        for (int z = 0; z < 4; ++z) {
            #pragma unroll
            for (int n = 0; n < T; ++n) {
                a[n] = __builtin_mxc_mma_16x16x16i8(pack(U(tile.weight[0][n] >> (16*z))), tile.x[z], a[n]);
                if constexpr (Pair)
                    b[n] = __builtin_mxc_mma_16x16x16i8(pack(U(tile.weight[1][n] >> (16*z))), tile.x[z], b[n]);
            }
        }
    };
    static_assert(S <= K / 64);
    Tile tile = load(wave);
    for (int j = wave + S; j < K / 64; j += S) {
        Tile next = load(j);
        consume(tile);
        tile = next;
    }
    consume(tile);
}

template <int SPL, int NTILE>
__global__ __launch_bounds__(64 * SPL) void up_v5(
    const Q* __restrict__ qx, const float* __restrict__ sx,
    const float* __restrict__ p, const U* __restrict__ w, const float* __restrict__ sc,
    U* __restrict__ act, const float* __restrict__ silu, float lim,
    const MetaV4* __restrict__ meta) {
    int t = threadIdx.x, wid = t >> 6, l = t & 63, g = l >> 4, r = l & 15;
    int col0 = blockIdx.x * (16 * NTILE);
    int ntasks = meta->ntasks;
    __shared__ I4 sa[NTILE][(SPL > 1 ? SPL : 1) * 64], sb[NTILE][(SPL > 1 ? SPL : 1) * 64];

    for (int ti = blockIdx.y; ti < ntasks; ti += gridDim.y) {
        int ex = meta->task_exp[ti];
        int nt = meta->task_nt[ti];
        int row = meta->task_slots[ti][r < nt ? r : 0];
        const Q* q = qx + (size_t)(row / 6) * 1280;
        const U* ew = w + (size_t)ex * (5120LL * EP16_N13 / 4);
        I4 a[NTILE], b[NTILE];
        #pragma unroll
        for (int n = 0; n < NTILE; ++n) { a[n] = {}; b[n] = {}; }
        project<5120, SPL, NTILE, true>(q, ew, col0, wid, l, a, b);
        if constexpr (SPL > 1) {
            #pragma unroll
            for (int n = 0; n < NTILE; ++n) { sa[n][t] = a[n]; sb[n][t] = b[n]; }
            __syncthreads();
        }
        if (wid == 0 && r < nt) {
            if constexpr (SPL > 1) {
                #pragma unroll
                for (int n = 0; n < NTILE; ++n) {
                    #pragma unroll
                    for (int v = 1; v < SPL; ++v) { a[n] += sa[n][l + v * 64]; b[n] += sb[n][l + v * 64]; }
                }
            }
            float ts = sx[row / 6], pr = p[row];
            int c0 = col0 + 4 * g;
            #pragma unroll
            for (int n = 0; n < NTILE; ++n) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int c = c0 + n * 16 + i;
                    U gv = bf(float((_Float16)((a[n][i] * sc[(size_t)ex * EP16_N13 + c]) * ts)));
                    float uv = fb(bf(float((_Float16)((b[n][i] * sc[(size_t)ex * EP16_N13 + EP16_HALF + c]) * ts))));
                    act[(size_t)row * EP16_HALF + c] = bf((silu[gv] * fmaxf(-lim, fminf(lim, uv))) * pr);
                }
            }
        }
        if constexpr (SPL > 1) __syncthreads();
    }
}

template<bool FP4>
__global__ __launch_bounds__(256) void qact_v4(
    const U* __restrict__ act, signed char* __restrict__ qa, float* __restrict__ ss,
    const MetaV4* __restrict__ meta) {
    int nh = meta->total_hits;
    for (int hi = blockIdx.x; hi < nh; hi += gridDim.x) {
        int s = meta->hit_slots[hi];
        if constexpr (FP4) fp8_row<EP16_HALF>(act + s*EP16_HALF, (U*)qa + s*EP16_HALF);
        else quant<EP16_HALF>(act + (size_t)s * EP16_HALF, qa + (size_t)s * EP16_HALF, ss + s);
    }
}

template <int SPL, int NTILE>
__global__ __launch_bounds__(64 * SPL) void down_v5(
    const Q* __restrict__ qa, const float* __restrict__ ss,
    const U* __restrict__ w, const float* __restrict__ sc,
    U* __restrict__ part, const MetaV4* __restrict__ meta) {
    int t = threadIdx.x, wid = t >> 6, l = t & 63, g = l >> 4, r = l & 15;
    int col0 = blockIdx.x * (16 * NTILE);
    int ntasks = meta->ntasks;
    __shared__ I4 sm[NTILE][(SPL > 1 ? SPL : 1) * 64];

    for (int ti = blockIdx.y; ti < ntasks; ti += gridDim.y) {
        int ex = meta->task_exp[ti];
        int nt = meta->task_nt[ti];
        int row = meta->task_slots[ti][r < nt ? r : 0];
        const Q* q = qa + (size_t)row * (EP16_HALF / 4);
        const U* ew = w + (size_t)ex * ((long long)EP16_HALF * EP16_N2 / 4);
        I4 a[NTILE];
        #pragma unroll
        for (int n = 0; n < NTILE; ++n) a[n] = {};
        project<EP16_HALF, SPL, NTILE, false>(q, ew, col0, wid, l, a);
        if constexpr (SPL > 1) {
            #pragma unroll
            for (int n = 0; n < NTILE; ++n) sm[n][t] = a[n];
            __syncthreads();
        }
        if (wid == 0 && r < nt) {
            if constexpr (SPL > 1) {
                #pragma unroll
                for (int n = 0; n < NTILE; ++n) {
                    #pragma unroll
                    for (int v = 1; v < SPL; ++v) a[n] += sm[n][l + v * 64];
                }
            }
            float ts = ss[row];
            int c0 = col0 + 4 * g;
            #pragma unroll
            for (int n = 0; n < NTILE; ++n) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int c = c0 + n * 16 + i;
                    part[(size_t)row * EP16_N2 + c] = bf(float((_Float16)((a[n][i] * sc[(size_t)ex * EP16_N2 + c]) * ts)));
                }
            }
        }
        if constexpr (SPL > 1) __syncthreads();
    }
}

__global__ __launch_bounds__(256) void sum6_v5_vec4(
    const U* __restrict__ part, const long long* __restrict__ id,
    float* __restrict__ y, float* __restrict__ sh, int m, long long base) {
    int c4 = blockIdx.x * 256 + threadIdx.x, r = blockIdx.y;
    if (c4 >= EP16_N2 / 4 || r >= m) return;
    F4 s = ((const F4*)sh)[(size_t)r * (EP16_N2 / 4) + c4];
    ((F4*)sh)[(size_t)r * (EP16_N2 / 4) + c4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        long long e = id[r * 6 + k] - base;
        if (e >= 0 && e < EP16_E_LOCAL) {
            U4 v = ((const U4*)part)[(size_t)(r * 6 + k) * (EP16_N2 / 4) + c4];
            s[0] += fb(v[0]); s[1] += fb(v[1]); s[2] += fb(v[2]); s[3] += fb(v[3]);
        }
    }
    ((F4*)y)[(size_t)r * (EP16_N2 / 4) + c4] = s;
}

extern "C" int ep16_routed_v4(
    const U* x, const long long* id, const float* p,
    const U* w13, const float* s13, const U* w2, const float* s2,
    float* sh, float* sx, signed char* qa, float* ss, signed char* qx,
    U* act, U* part, float* y, int* meta_raw,
    int m, int e_local, long long base, float lim, const float* silu, mcStream_t st) {
    if (e_local != EP16_E_LOCAL || m > 192) return -1;
    MetaV4* meta = reinterpret_cast<MetaV4*>(meta_raw);
    prep_v5<false><<<m + 1, 256, 0, st>>>(x, id, qx, sx, meta, m, base);
    int rows = m <= 12 ? 16 : m <= 24 ? 24 : m <= 48 ? 32 : 48;
    if (m <= 12)
        up_v5<4, 1><<<dim3(72, rows), 256, 0, st>>>((const Q*)qx, sx, p, w13, s13, act, silu, lim, meta);
    else if (m <= 48)
        up_v5<4, 2><<<dim3(36, rows), 256, 0, st>>>((const Q*)qx, sx, p, w13, s13, act, silu, lim, meta);
    else
        up_v5<4, 4><<<dim3(18, rows), 256, 0, st>>>((const Q*)qx, sx, p, w13, s13, act, silu, lim, meta);
    int blocks = m <= 24 ? 24 : m <= 48 ? 36 : m <= 96 ? 48 : m <= 144 ? 72 : 96;
    qact_v4<false><<<blocks, 256, 0, st>>>(act, qa, ss, meta);
    if (m <= 6)
        down_v5<2, 2><<<dim3(160, 16), 128, 0, st>>>((const Q*)qa, ss, w2, s2, part, meta);
    else if (m > 12 && m <= 24)
        down_v5<1, 4><<<dim3(80, 32), 64, 0, st>>>((const Q*)qa, ss, w2, s2, part, meta);
    else if (m <= 48)
        down_v5<2, 4><<<dim3(80, rows), 128, 0, st>>>((const Q*)qa, ss, w2, s2, part, meta);
    else if (m <= 96)
        down_v5<2, 8><<<dim3(40, 48), 128, 0, st>>>((const Q*)qa, ss, w2, s2, part, meta);
    else
        down_v5<1, 8><<<dim3(40, 48), 64, 0, st>>>((const Q*)qa, ss, w2, s2, part, meta);
    sum6_v5_vec4<<<dim3(5, m), 256, 0, st>>>(part, id, y, sh, m, base);
    return mcGetLastError();
}

__global__ void rearr(U*w,bool inv){int i=threadIdx.x,r=i/16,z=(i%16)/4,g=i%4,k=(g*16+r)*4+z;__shared__ U tmp[256];w+=blockIdx.x*256;tmp[i]=w[i];__syncthreads();if(inv)w[i]=tmp[k];else w[k]=tmp[i];}
extern "C" int reorder(U*w,int blocks,int inverse,mcStream_t st){rearr<<<blocks,256,0,st>>>(w,inverse);return mcGetLastError();}
extern "C" int ep16_fp4(
    const U* x, const long long* id, const float* p,
    const U* w13, const U* s13, const U* w2, const U* s2,
    float* sh, float*, U* qa, float*, U* qx,
    U*, U* part, float* y, MetaV4* meta,
    int m, int e_local, long long base, float lim, const float* silu, mcStream_t st) {
    if (e_local != EP16_E_LOCAL || m < 1 || m > 192) return -1;
    prep_v5<true><<<m+1,256,0,st>>>(x,id,(signed char*)qx,nullptr,meta,m,base);
    int rows = m<=12 ? 16 : m<=48 ? 32 : 48;
    if (m<=12)
        fp4_up_fused<8><<<dim3(36,rows),512,0,st>>>(qx,w13,s13,qa,meta,p,silu,lim);
    else
        fp4_up_fused<4><<<dim3(36,rows),256,0,st>>>(qx,w13,s13,qa,meta,p,silu,lim);
    if (m<=12)
        fp4_down<6,4><<<dim3(80,rows),384,0,st>>>(qa,w2,s2,part,meta);
    else
        fp4_down<2,4><<<dim3(80,rows),128,0,st>>>(qa,w2,s2,part,meta);
    sum6_v5_vec4<<<dim3(5,m),256,0,st>>>(part,id,y,sh,m,base);
    return mcGetLastError();
}
