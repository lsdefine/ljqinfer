#include "ops.h"
#include <cmath>
#include <cstdint>

#include <type_traits>

// Each CTA handles four heads for one query and a disjoint key interval.
// Include the sink once: in the final reduction, or directly when SP == 1.
namespace d8_mma {
using F = float;
using U = unsigned short;
using L = long long;
using S = mcStream_t;
using V2 = int __attribute__((ext_vector_type(2)));
using A4 = float __attribute__((ext_vector_type(4)));
using W4 = int __attribute__((ext_vector_type(4)));

__device__ __forceinline__ U bf(F v) {
    unsigned x = __float_as_uint(v);
    return (x + 32767 + ((x >> 16) & 1)) >> 16;
}
__device__ __forceinline__ F val(U v) {
    return __uint_as_float((unsigned)v << 16);
}
__device__ __forceinline__ V2 load4(const U* p) {
    return *(const V2*)p;
}
__device__ __forceinline__ int swz(int row) {
    return (((row >> 2) & 3) << 4) ^ ((row & 3) << 3);
}
__device__ __forceinline__ L fast_div_ratio(L x, int ratio) {
    return (ratio == 2) ? (x >> 1) : ((ratio == 1) ? x : (x / ratio));
}
__device__ __forceinline__ const U* resolve_comp(
    L id, L limit_id, L base_div_ratio, L slot, int b,
    const U* __restrict__ bank, const L* __restrict__ table, const U* __restrict__ comp,
    int pages, int mp, int rpp, int rpp_sh, int rpp_msk
) {
    if (id < 0 || id >= limit_id) return nullptr;
    L off = id - base_div_ratio;
    if (off >= 0) {
        return (off < 6) ? (comp + (6LL * b + off) * 512) : nullptr;
    }
    L pg = (rpp_sh >= 0) ? (id >> rpp_sh) : (id / rpp);
    L rem = (rpp_sh >= 0) ? (id & rpp_msk) : (id % rpp);
    if (pg >= mp) return nullptr;
    L page = table[slot * mp + pg];
    if (page < 0 || page >= pages) return nullptr;
    return bank + (page * rpp + rem) * 512;
}

// -------------------------------------------------------------------------
// 1-token Split-K Flash MLA v2 (zero-conflict swizzle + double-buf PV + prefetch)
// -------------------------------------------------------------------------
template<int SP>
__global__ void __launch_bounds__(256) mma_split_flash(
    const U* __restrict__ q, const F* __restrict__ rf,
    const U* __restrict__ ring, const U* __restrict__ pend,
    const L* __restrict__ sl, const L* __restrict__ st, const L* __restrict__ ac,
    const F* __restrict__ sink, U* __restrict__ y,
    const U* __restrict__ bank, const L* __restrict__ table,
    const U* __restrict__ comp, const L* __restrict__ ids,
    int ns, int mod, int pad, int pages, int mp, int rpp, int ratio,
    int rpp_sh, int rpp_msk,
    F* __restrict__ tmp
) {
    int r = blockIdx.x, sp = blockIdx.y;
    int t = threadIdx.x, l = t & 63, w = t >> 6, c = l & 15, g = l >> 4;
    int b = r / 6, qpos = r % 6;
    L slot = sl[b], base = st[b], act = ac[b];
    if (slot < 0 || slot >= ns || base < 0 || act < 0) act = 0;

    L pos = base + qpos, lo = pos > 127 ? pos - 127 : 0;
    int loc = (int)(pos - lo + 1);
    int tot = ratio ? (loc + 512) : loc;
    int chunk = (tot + SP - 1) / SP;
    int start = sp * chunk;
    int end = start + chunk;
    if (end > tot) end = tot;

    if (!act || start >= end) {
        if constexpr (SP == 1) {
            if (!act) {
                for (int i = t; i < 2048; i += 256) y[(L)r * 2048 + i] = 0;
            }
        } else {
            if (t < 4) {
                L mh = ((L)(r * 4 + t) * SP + sp) * 2;
                tmp[mh] = -INFINITY;
                tmp[mh + 1] = 0.0f;
            }
        }
        return;
    }

    __shared__ U qs[4][512];
    __shared__ U ks[16][512];
    __shared__ U ph[4][16], pl[4][16];
    __shared__ F score_w[4][4][16];
    __shared__ F high[4], den[4], scale[4];
    __shared__ const U* kptr_buf[2][16];

    const U* qr = q + (L)r * 2048;
    const F* rfr = rf + (L)r * 64;
    for (int i = t; i < 1024; i += 256) {
        int h = i >> 8, p = i & 255, d0 = p * 2;
        if (d0 < 448) {
            qs[h][d0] = qr[h * 512 + d0];
            qs[h][d0 + 1] = qr[h * 512 + d0 + 1];
        } else {
            int j = (d0 - 448) >> 1;
            F a = val(qr[h * 512 + d0]), bv = val(qr[h * 512 + d0 + 1]);
            F cs = rfr[2 * j], sn = rfr[2 * j + 1];
            qs[h][d0] = bf(a * cs - bv * sn);
            qs[h][d0 + 1] = bf(a * sn + bv * cs);
        }
    }
    if (t < 4) {
        high[t] = (SP == 1) ? sink[t] : -INFINITY;
        den[t] = (SP == 1) ? 1.0f : 0.0f;
    }

    L limit_id = ratio ? fast_div_ratio(pos + 1, ratio) : 0;
    L base_div = ratio ? fast_div_ratio(base, ratio) : 0;
    const U* ring_base = ring + (slot * (pad + mod) + pad) * 512;
    const U* pend_base = pend + (6LL * b) * 512;
    const L* ids_r = ratio ? ids + (L)r * 512 : nullptr;
    L lo_mod = lo % mod;

    auto resolve_tile = [&](int j0, int buf_idx) {
        if (t < 16) {
            const U* ptr = nullptr;
            int j = j0 + t;
            if (j < end) {
                if (j < loc) {
                    L p = lo + j;
                    if (p >= base) {
                        ptr = pend_base + (p - base) * 512;
                    } else {
                        L pm = lo_mod + j;
                        if (pm >= mod) pm -= mod;
                        if (pm >= mod) pm %= mod;
                        ptr = ring_base + pm * 512;
                    }
                } else {
                    L id = ids_r[j - loc];
                    ptr = resolve_comp(id, limit_id, base_div, slot, b, bank, table, comp, pages, mp, rpp, rpp_sh, rpp_msk);
                }
            }
            kptr_buf[buf_idx][t] = ptr;
        }
    };

    resolve_tile(start, 0);
    __syncthreads();

    A4 acc[8] = {};
    int k0 = w * 128 + 4 * g;
    int k_pv = 4 * g;
    int sw0 = swz(k_pv + 0), sw1 = swz(k_pv + 1), sw2 = swz(k_pv + 2), sw3 = swz(k_pv + 3);
    int sw_c = swz(c);

    int r_it[4], c8_it[4], sc8_it[4];
    #pragma unroll
    for (int it = 0; it < 4; it++) {
        int idx = it * 256 + t;
        r_it[it] = idx >> 6;
        c8_it[it] = (idx & 63) << 3;
        sc8_it[it] = c8_it[it] ^ swz(r_it[it]);
    }

    W4 reg_k[4];
    int cur = 0;
    #pragma unroll
    for (int it = 0; it < 4; it++) {
        const U* src = kptr_buf[0][r_it[it]];
        reg_k[it] = src ? *(const W4*)(src + c8_it[it]) : W4{0, 0, 0, 0};
    }

    for (int j0 = start; j0 < end; j0 += 16) {
        int nxt = cur ^ 1;
        bool has_nxt = (j0 + 16 < end);
        #pragma unroll
        for (int it = 0; it < 4; it++) {
            *(W4*)(ks[r_it[it]] + sc8_it[it]) = reg_k[it];
        }
        if (has_nxt) resolve_tile(j0 + 16, nxt);
        __syncthreads();

        if (has_nxt) {
            #pragma unroll
            for (int it = 0; it < 4; it++) {
                const U* src = kptr_buf[nxt][r_it[it]];
                reg_k[it] = src ? *(const W4*)(src + c8_it[it]) : W4{0, 0, 0, 0};
            }
        }

        // QK MMA
        A4 z = {0, 0, 0, 0};
        #pragma unroll
        for (int d = 0; d < 8; d++) {
            int k = k0 + 16 * d;
            V2 x = load4(ks[c] + (k ^ sw_c));
            V2 bv = load4(qs[c & 3] + k);
            z = __builtin_mxc_mma_16x16x16bf16(x, bv, z);
        }
        if (c < 4) {
            score_w[w][c][4 * g + 0] = z[0];
            score_w[w][c][4 * g + 1] = z[1];
            score_w[w][c][4 * g + 2] = z[2];
            score_w[w][c][4 * g + 3] = z[3];
        }
        __syncthreads();

        // Softmax (1 warp = 64 threads = 4 heads x 16 keys)
        if (t < 64) {
            int h = t >> 4, j = t & 15;
            bool ok = (kptr_buf[cur][j] != nullptr);
            F sc = ok ? (score_w[0][h][j] + score_w[1][h][j] + score_w[2][h][j] + score_w[3][h][j]) * 0.044194173824159216f : -INFINITY;
            F prev = high[h];
            F hi = fmaxf(prev, sc);
            for (int off = 8; off; off >>= 1) hi = fmaxf(hi, __shfl_xor_sync(~0ULL, hi, off, 16));
            F a = prev == -INFINITY ? 0.f : expf(prev - hi);
            F p = ok ? expf(sc - hi) : 0.f;
            U pv = bf(p);
            ph[h][j] = pv;
            pl[h][j] = bf(p - val(pv));
            F d = p;
            for (int off = 8; off; off >>= 1) d += __shfl_xor_sync(~0ULL, d, off, 16);
            if (j == 0) {
                scale[h] = a;
                den[h] = den[h] * a + d;
                high[h] = hi;
            }
        }
        __syncthreads();

        // PV MMA: double-buffered zero-conflict ds_read_u16
        V2 b_hi = load4(ph[c & 3] + k_pv);
        V2 b_lo = load4(pl[c & 3] + k_pv);
        F sc_c = (c < 4) ? scale[c] : 0.0f;

        auto load_v = [&](int o) -> V2 {
            int dim = 64 * o + 16 * w + c;
            return {
                (int)(ks[k_pv    ][dim ^ sw0] | ((unsigned)ks[k_pv + 1][dim ^ sw1] << 16)),
                (int)(ks[k_pv + 2][dim ^ sw2] | ((unsigned)ks[k_pv + 3][dim ^ sw3] << 16))
            };
        };

        V2 v_cur = load_v(0);
        #pragma unroll
        for (int o = 0; o < 8; o++) {
            V2 v_nxt = (o < 7) ? load_v(o + 1) : V2{0, 0};
            // Two BF16 terms keep the FP32 softmax residual in the PV product.
            A4 hi = __builtin_mxc_mma_16x16x16bf16(v_cur, b_hi, A4{});
            A4 lo = __builtin_mxc_mma_16x16x16bf16(v_cur, b_lo, A4{});
            acc[o] = acc[o] * sc_c + (hi + lo);
            v_cur = v_nxt;
        }
        __syncthreads();
        cur = nxt;
    }

    if constexpr (SP == 1) {
        U* yr = y + (L)r * 2048;
        if (c < 4) {
            F inv_d = 1.0f / den[c];
            #pragma unroll
            for (int o = 0; o < 8; o++) {
                int base_d = 64 * o + 16 * w + 4 * g;
                if (base_d < 448) {
                    yr[c * 512 + base_d + 0] = bf(acc[o][0] * inv_d);
                    yr[c * 512 + base_d + 1] = bf(acc[o][1] * inv_d);
                    yr[c * 512 + base_d + 2] = bf(acc[o][2] * inv_d);
                    yr[c * 512 + base_d + 3] = bf(acc[o][3] * inv_d);
                } else {
                    #pragma unroll
                    for (int p = 0; p < 2; p++) {
                        int d0 = base_d + 2 * p;
                        int jj = (d0 - 448) >> 1;
                        F a = acc[o][2 * p] * inv_d, bv = acc[o][2 * p + 1] * inv_d;
                        F cs = rfr[2 * jj], sn = -rfr[2 * jj + 1];
                        yr[c * 512 + d0] = bf(a * cs - bv * sn);
                        yr[c * 512 + d0 + 1] = bf(a * sn + bv * cs);
                    }
                }
            }
        }
    } else {
        L vbase = (L)(gridDim.x) * 4 * SP * 2;
        if (t < 4) {
            L mh = ((L)(r * 4 + t) * SP + sp) * 2;
            tmp[mh] = high[t];
            tmp[mh + 1] = den[t];
        }
        if (c < 4) {
            F* dst = tmp + vbase + ((L)(r * 4 + c) * SP + sp) * 512;
            #pragma unroll
            for (int o = 0; o < 8; o++) {
                int base_d = 64 * o + 16 * w + 4 * g;
                *(float4*)(dst + base_d) = make_float4(acc[o][0], acc[o][1], acc[o][2], acc[o][3]);
            }
        }
    }
}

// -------------------------------------------------------------------------
// Template-specialized split-K reduce kernel (SP > 1)
// -------------------------------------------------------------------------
template<int SP>
__global__ void mma_reduce_split(
    const float* __restrict__ tmp, const float* __restrict__ rf,
    const float* __restrict__ si, const L* __restrict__ ac,
    U* __restrict__ y, int rows
) {
    int r = blockIdx.x, c = blockIdx.y;
    int t = threadIdx.x; // 256 threads -> pairs (2*t, 2*t+1)
    L job = (L)r * 4 + c;
    U* out = y + job * 512;
    int d0 = 2 * t, d1 = 2 * t + 1;
    if (!ac[r / 6]) {
        out[d0] = 0;
        out[d1] = 0;
        return;
    }
    L vbase = (L)rows * 4 * SP * 2;
    const float* ml = tmp + job * SP * 2;
    const float* vv = tmp + vbase + job * SP * 512;

    __shared__ float sm_w[SP];
    __shared__ float sm_inv;

    if (t < 64) {
        float m = t < SP ? ml[2*t] : -INFINITY;
        float d = t < SP ? ml[2*t+1] : 0.f;
        float sk = si[c], hi = fmaxf(m, sk);
        for (int i = SP/2; i; i >>= 1) hi = fmaxf(hi, __shfl_xor_sync(~0ULL, hi, i, 64));
        float w = expf(m-hi);
        if (t < SP) sm_w[t] = w;
        float mass = d*w;
        for (int i = SP/2; i; i >>= 1) mass += __shfl_xor_sync(~0ULL, mass, i, 64);
        if (!t) sm_inv = 1.f/(mass+expf(sk-hi));
    }
    __syncthreads();

    float a0 = 0, a1 = 0;
    #pragma unroll
    for (int i = 0; i < SP; i++) {
        float2 x = ((const float2*)vv)[i*256+t];
        float w = sm_w[i];
        a0 = fmaf(w, w ? x.x : 0.f, a0);
        a1 = fmaf(w, w ? x.y : 0.f, a1);
    }
    float inv = sm_inv;
    a0 *= inv;
    a1 *= inv;
    if (d0 >= 448) {
        int jj = (d0 - 448) >> 1;
        const float* rfr = rf + (L)r * 64;
        float cs = rfr[2 * jj], sn = -rfr[2 * jj + 1];
        float n0 = a0 * cs - a1 * sn;
        float n1 = a0 * sn + a1 * cs;
        a0 = n0; a1 = n1;
    }
    out[d0] = bf(a0);
    out[d1] = bf(a1);
}

template<int SP>
static inline void launch_1tok(
    S s, const U* q, const float* rf, const U* r, const U* n,
    const L* sl, const L* st, const L* ac, const float* si, U* y,
    const U* bank, const L* table, const U* comp, const L* ids, float* tmp,
    int rows, int ns, int mod, int pad, int pages, int mp, int rpp, int ratio,
    int rpp_sh, int rpp_msk)
{
    mma_split_flash<SP><<<dim3(rows, SP), 256, 0, s>>>(
        q, rf, r, n, sl, st, ac, si, y, bank, table, comp, ids, ns, mod, pad, pages, mp, rpp, ratio, rpp_sh, rpp_msk, tmp);
    if constexpr (SP > 1) {
        mma_reduce_split<SP><<<dim3(rows, 4), 256, 0, s>>>(tmp, rf, si, ac, y, rows);
    }
}

} // namespace d8_mma

extern "C" int split_csa_mma(
    mcStream_t s, const unsigned short* q, const float* rf, const unsigned short* r, const unsigned short* n,
    const long long* sl, const long long* st, const long long* ac, const float* si, unsigned short* y,
    const unsigned short* bank, const long long* table, const unsigned short* comp, const long long* ids, float* tmp,
    int b, int h, int ns, int mod, int pad, int pages, int mp, int rpp, int ratio)
{
    if (b < 1 || h != 4 || mod < 128 || ns < 1) return -1;
    int rows = b * 6;
    int rpp_sh = (rpp > 0 && (rpp & (rpp - 1)) == 0) ? __builtin_ctz(rpp) : -1;
    int rpp_msk = (rpp_sh >= 0) ? (rpp - 1) : 0;
    auto launch = [&](auto splits) {
        d8_mma::launch_1tok<decltype(splits)::value>(s, q, rf, r, n, sl, st, ac, si, y, bank, table, comp, ids,
            tmp, rows, ns, mod, pad, pages, mp, rpp, ratio, rpp_sh, rpp_msk);
    };
    // 8 local or 40 local+compressed tiles per row. Trade parallelism
    // at small batches for fewer partial writes at large batches.
    const int sp = ratio && b <= 2 ? 16 :
                   b <= 4 ? 8 : b <= 8 ? 4 :
                   (ratio || b <= 16) ? 2 : 1;
    switch (sp) {
        case 16: launch(std::integral_constant<int, 16>{}); break;
        case  8: launch(std::integral_constant<int,  8>{}); break;
        case  4: launch(std::integral_constant<int,  4>{}); break;
        case  2: launch(std::integral_constant<int,  2>{}); break;
        case  1: launch(std::integral_constant<int,  1>{}); break;
    }
    return mcGetLastError();
}
