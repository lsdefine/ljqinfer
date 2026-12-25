#include <mcr/mc_runtime.h>
#include <maca_bfloat16.h>
#include <maca_fp16.h>
#include <stdint.h>
#include <math.h>
#include <type_traits>

using U = uint16_t;
using v2u32 = uint32_t __attribute__((ext_vector_type(2)));
using v4f32 = float __attribute__((ext_vector_type(4)));
using v4s16 = short __attribute__((ext_vector_type(4)));

static __device__ __forceinline__ float bf2f(U b) {
    uint32_t u = (uint32_t)b << 16;
    return __uint_as_float(u);
}
static __device__ __forceinline__ U f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    return (U)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
static __device__ __forceinline__ U f2h(float f) {
    __half h = __float2half_rn(f);
    return *reinterpret_cast<const U*>(&h);
}

static __device__ __forceinline__ void mma_f16(v4f32& c, v2u32 a, v2u32 b) {
    c = __builtin_mxc_mma_16x16x16f16(
        *reinterpret_cast<const v4s16*>(&a),
        *reinterpret_cast<const v4s16*>(&b),
        c);
}

// Exact 9-inst FP8 E4M3 -> scaled FP16x2 (exact for normal + subnormal + 0)
// Input w4 has bytes packed as (p[0], p[2], p[1], p[3]).
static __device__ __forceinline__ v2u32 dec4_fp8_scaled(uint32_t w4, __half2 hs) {
    uint32_t o0 = ((w4 & 0x00800080u) << 8) | ((w4 & 0x007F007Fu) << 7);
    uint32_t o1 = (w4 & 0x80008000u) | ((w4 & 0x7F007F00u) >> 1);
    __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&o0), hs);
    __half2 h1 = __hmul2(*reinterpret_cast<const __half2*>(&o1), hs);
    return v2u32{*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1)};
}

// -----------------------------------------------------------------------------
// Weight & Scale Packing
// -----------------------------------------------------------------------------
__global__ void fp8_pack_scales_k(
    const uint8_t* __restrict__ Ws_u8,
    uint32_t* __restrict__ Ws_rel_h2,
    float* __restrict__ Ws_row,
    int N, int K
) {
    int n32 = blockIdx.x;
    int kb_cnt = K >> 5;
    int tid = threadIdx.x;
    const uint8_t* row = Ws_u8 + (size_t)n32 * kb_cnt;
    uint32_t mx = 0;
    for (int k = tid; k < kb_cnt; k += 64) {
        uint32_t e = row[k];
        if (e > mx) mx = e;
    }
    for (int off = 32; off > 0; off >>= 1) {
        uint32_t o = __shfl_xor(mx, off);
        if (o > mx) mx = o;
    }
    int u_max = (int)mx;
    if (tid == 0) Ws_row[n32] = ldexpf(1.0f, u_max - 127 - 6);
    for (int k = tid; k < kb_cnt; k += 64) {
        int exp_shift = (int)row[k] - u_max + 14;
        float sc = (exp_shift < -26) ? 0.0f : ldexpf(1.0f, exp_shift);
        U h = f2h(sc);
        Ws_rel_h2[(size_t)n32 * kb_cnt + k] = (uint32_t)h | ((uint32_t)h << 16);
    }
}

__global__ void fp8_pack_w1_k(const uint8_t* __restrict__ W, uint4* __restrict__ Wp1, int N, int K) {
    int k64 = blockIdx.x, n16 = blockIdx.y, lane = threadIdx.x;
    int row = n16 * 16 + (lane & 15);
    int k_base = k64 * 64 + (lane >> 4) * 4;
    uint32_t w[4];
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const uint8_t* p = W + (size_t)row * K + k_base + s * 16;
        w[s] = (uint32_t)p[0] | ((uint32_t)p[2] << 8) | ((uint32_t)p[1] << 16) | ((uint32_t)p[3] << 24);
    }
    Wp1[((size_t)n16 * (K >> 6) + k64) * 64 + lane] = make_uint4(w[0], w[1], w[2], w[3]);
}

__global__ void fp8_pack_w2_k(const uint8_t* __restrict__ W, uint4* __restrict__ Wp2, int N, int K) {
    int k32 = blockIdx.x, n32 = blockIdx.y, lane = threadIdx.x;
    int n_loc = lane & 15;
    int k_base = k32 * 32 + (lane >> 4) * 4;
    auto ld = [&](int row, int koff) -> uint32_t {
        const uint8_t* p = W + (size_t)row * K + k_base + koff;
        return (uint32_t)p[0] | ((uint32_t)p[2] << 8) | ((uint32_t)p[1] << 16) | ((uint32_t)p[3] << 24);
    };
    int r0 = n32 * 32 + n_loc, r1 = r0 + 16;
    Wp2[((size_t)n32 * (K >> 5) + k32) * 64 + lane] = make_uint4(ld(r0, 0), ld(r0, 16), ld(r1, 0), ld(r1, 16));
}

// -----------------------------------------------------------------------------
// Fast Single-Kernel Activation Packing (K <= 8192) + 2-Kernel Fallback
// -----------------------------------------------------------------------------
// Xp layout: [k32, m_tile, 64] of uint4 (16 bytes = 8 FP16)
// One block per row r in [0, mt*16). For r >= M, writes zeros to padding rows!
template <int MAX_ITERS, bool SINGLE_WAVE = false, int Width = 0>
__global__ void fp8_pack_x_single_k(
    const U* __restrict__ X,
    uint4* __restrict__ Xp,
    float* __restrict__ xs,
    int M, int dyn_k, int mt
) {
    const int K = Width ? Width : dyn_k;
    int r = blockIdx.x;
    int tid = threadIdx.x;
    int k_pad = (K + 63) & ~63;
    int k32_cnt = k_pad >> 5;
    int n_items = k32_cnt << 2; // 4 k_grps per k32
    int m_tile = r >> 4;
    int r_loc = r & 15;

    if (r >= M) {
        uint4 z = make_uint4(0, 0, 0, 0);
        for (int idx = tid; idx < n_items; idx += 256) {
            int k32 = idx >> 2;
            int k_grp = idx & 3;
            int lane = (k_grp << 4) | r_loc;
            Xp[((size_t)k32 * mt + m_tile) * 64 + lane] = z;
        }
        return;
    }

    const U* row = X + (size_t)r * K;
    uint2 buf_a[MAX_ITERS], buf_b[MAX_ITERS];
    float amax = 0.0f;

    #pragma unroll
    for (int it = 0; it < MAX_ITERS; ++it) {
        int idx = tid + it * 256;
        if (idx < n_items) {
            int k32 = idx >> 2;
            int k_grp = idx & 3;
            int col = k32 * 32 + k_grp * 4;
            uint2 a = (col < K) ? *reinterpret_cast<const uint2*>(row + col) : make_uint2(0, 0);
            uint2 b = (col + 16 < K) ? *reinterpret_cast<const uint2*>(row + col + 16) : make_uint2(0, 0);
            buf_a[it] = a;
            buf_b[it] = b;
            amax = fmaxf(amax, fabsf(bf2f((U)(a.x & 0xFFFFu))));
            amax = fmaxf(amax, fabsf(bf2f((U)(a.x >> 16))));
            amax = fmaxf(amax, fabsf(bf2f((U)(a.y & 0xFFFFu))));
            amax = fmaxf(amax, fabsf(bf2f((U)(a.y >> 16))));
            amax = fmaxf(amax, fabsf(bf2f((U)(b.x & 0xFFFFu))));
            amax = fmaxf(amax, fabsf(bf2f((U)(b.x >> 16))));
            amax = fmaxf(amax, fabsf(bf2f((U)(b.y & 0xFFFFu))));
            amax = fmaxf(amax, fabsf(bf2f((U)(b.y >> 16))));
        }
    }

    int lane = tid & 63;
    int wid = tid >> 6;
    for (int off = 32; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor(amax, off));
    }
    float inv;
    if constexpr (SINGLE_WAVE) {
        // One 64-lane wave covers K <= 512; xor reduction already broadcasts amax.
        float sc = (amax > 32768.0f) ? (amax / 32768.0f) : 1.0f;
        if (lane == 0) xs[r] = sc;
        inv = (sc == 1.0f) ? 1.0f : (1.0f / sc);
    } else {
        __shared__ float smem[4];
        if (lane == 0) smem[wid] = amax;
        __syncthreads();
        float mx = fmaxf(fmaxf(smem[0], smem[1]), fmaxf(smem[2], smem[3]));
        float sc = (mx > 32768.0f) ? (mx / 32768.0f) : 1.0f;
        if (tid == 0) xs[r] = sc;
        inv = (sc == 1.0f) ? 1.0f : (1.0f / sc);
    }

    #pragma unroll
    for (int it = 0; it < MAX_ITERS; ++it) {
        int idx = tid + it * 256;
        if (idx < n_items) {
            int k32 = idx >> 2;
            int k_grp = idx & 3;
            uint2 a = buf_a[it];
            uint2 b = buf_b[it];
            U h0 = f2h(bf2f((U)(a.x & 0xFFFFu)) * inv);
            U h1 = f2h(bf2f((U)(a.x >> 16)) * inv);
            U h2 = f2h(bf2f((U)(a.y & 0xFFFFu)) * inv);
            U h3 = f2h(bf2f((U)(a.y >> 16)) * inv);
            U h4 = f2h(bf2f((U)(b.x & 0xFFFFu)) * inv);
            U h5 = f2h(bf2f((U)(b.x >> 16)) * inv);
            U h6 = f2h(bf2f((U)(b.y & 0xFFFFu)) * inv);
            U h7 = f2h(bf2f((U)(b.y >> 16)) * inv);
            int dst_lane = (k_grp << 4) | r_loc;
            Xp[((size_t)k32 * mt + m_tile) * 64 + dst_lane] = make_uint4(
                (uint32_t)h0 | ((uint32_t)h1 << 16),
                (uint32_t)h2 | ((uint32_t)h3 << 16),
                (uint32_t)h4 | ((uint32_t)h5 << 16),
                (uint32_t)h6 | ((uint32_t)h7 << 16));
        }
    }
}

__global__ void fp8_pack_x_amax_k(const U* __restrict__ X, float* __restrict__ xs, int M, int K) {
    int r = blockIdx.x;
    if (r >= M) return;
    int tid = threadIdx.x, lane = tid & 63, wid = tid >> 6;
    const uint4* row4 = reinterpret_cast<const uint4*>(X + (size_t)r * K);
    float amax = 0.0f;
    int k8 = K >> 3;
    for (int i = tid; i < k8; i += 256) {
        uint4 v = row4[i];
        amax = fmaxf(amax, fabsf(bf2f((U)(v.x & 0xFFFFu))));
        amax = fmaxf(amax, fabsf(bf2f((U)(v.x >> 16))));
        amax = fmaxf(amax, fabsf(bf2f((U)(v.y & 0xFFFFu))));
        amax = fmaxf(amax, fabsf(bf2f((U)(v.y >> 16))));
        amax = fmaxf(amax, fabsf(bf2f((U)(v.z & 0xFFFFu))));
        amax = fmaxf(amax, fabsf(bf2f((U)(v.z >> 16))));
        amax = fmaxf(amax, fabsf(bf2f((U)(v.w & 0xFFFFu))));
        amax = fmaxf(amax, fabsf(bf2f((U)(v.w >> 16))));
    }
    for (int off = 32; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off));
    __shared__ float smem[4];
    if (lane == 0) smem[wid] = amax;
    __syncthreads();
    if (tid == 0) {
        float mx = fmaxf(fmaxf(smem[0], smem[1]), fmaxf(smem[2], smem[3]));
        xs[r] = (mx > 32768.0f) ? (mx / 32768.0f) : 1.0f;
    }
}

__global__ void fp8_pack_x_body_k(
    const U* __restrict__ X, const float* __restrict__ xs, uint4* __restrict__ Xp, int M, int K, int mt
) {
    int k32 = blockIdx.x, m_tile = blockIdx.y, lane = threadIdx.x;
    int r_loc = lane & 15, k_grp = lane >> 4;
    int r = m_tile * 16 + r_loc;
    uint4 xv = make_uint4(0, 0, 0, 0);
    if (r < M) {
        float sc = xs[r];
        float inv = (sc == 1.0f) ? 1.0f : (1.0f / sc);
        int col = k32 * 32 + k_grp * 4;
        const U* row = X + (size_t)r * K;
        uint2 a = (col < K) ? *reinterpret_cast<const uint2*>(row + col) : make_uint2(0, 0);
        uint2 b = (col + 16 < K) ? *reinterpret_cast<const uint2*>(row + col + 16) : make_uint2(0, 0);
        U h0 = f2h(bf2f((U)(a.x & 0xFFFFu)) * inv);
        U h1 = f2h(bf2f((U)(a.x >> 16)) * inv);
        U h2 = f2h(bf2f((U)(a.y & 0xFFFFu)) * inv);
        U h3 = f2h(bf2f((U)(a.y >> 16)) * inv);
        U h4 = f2h(bf2f((U)(b.x & 0xFFFFu)) * inv);
        U h5 = f2h(bf2f((U)(b.x >> 16)) * inv);
        U h6 = f2h(bf2f((U)(b.y & 0xFFFFu)) * inv);
        U h7 = f2h(bf2f((U)(b.y >> 16)) * inv);
        xv = make_uint4(
            (uint32_t)h0 | ((uint32_t)h1 << 16),
            (uint32_t)h2 | ((uint32_t)h3 << 16),
            (uint32_t)h4 | ((uint32_t)h5 << 16),
            (uint32_t)h6 | ((uint32_t)h7 << 16));
    }
    Xp[((size_t)k32 * mt + m_tile) * 64 + lane] = xv;
}

// -----------------------------------------------------------------------------
// WN=1 Kernel (uses Wp1 layout [n16, k64, 64])
// -----------------------------------------------------------------------------
// Small decode. Keep the four wave sums and their reduction order.
// Wp1 supplies one 16-column tile per CTA; split QAKV and WQB use Wp2 and
// eight contiguous K slices, exactly as in variant 20.
template <int K, bool Split>
__global__ void fp8_small(
    const uint4* __restrict__ Xp, const float* __restrict__ xs,
    const uint4* __restrict__ Wp, const uint32_t* __restrict__ scales,
    const float* __restrict__ Ws_row, void* dst, int M, int N, int mt
) {
    constexpr int Tiles = Split ? 2 : 1;
    const int lane = threadIdx.x & 63, wave = threadIdx.x >> 6;
    const int n = blockIdx.x, n32 = Split ? n : n / 2;
    const int tile = Split ? 0 : blockIdx.y;
    const int sk = Split ? blockIdx.y : 0;
    v4f32 acc[Tiles] = {};
    constexpr int Stride = K / (Split ? 32 : 64);
    static_assert(K % 256 == 0);
    constexpr int Steps = Split ? Stride / 8 : Stride;
    constexpr int Unroll = K == 5120 ? 5 : 4;
    #pragma unroll Unroll
    for (int j = 0; j < (Steps + 3) / 4; ++j) {
        // WQB has five K blocks per slice. Only wave 0 takes the fifth.
        if constexpr (Steps % 4) {
            if (j * 4 + wave >= Steps) break;
        }
        int k = sk * Steps + j * 4 + wave;
        uint4 w = Wp[(Stride * n + k) * 64 + lane];
        if constexpr (Split) {
            uint32_t sc = scales[Stride * n32 + k];
            __half2 h = *reinterpret_cast<__half2*>(&sc);
            uint4 x = Xp[k * 64 + lane];
            mma_f16(acc[0], v2u32{x.x, x.y}, dec4_fp8_scaled(w.x, h));
            mma_f16(acc[1], v2u32{x.x, x.y}, dec4_fp8_scaled(w.z, h));
            mma_f16(acc[0], v2u32{x.z, x.w}, dec4_fp8_scaled(w.y, h));
            mma_f16(acc[1], v2u32{x.z, x.w}, dec4_fp8_scaled(w.w, h));
        } else {
            uint2 sc = reinterpret_cast<const uint2*>(scales)[Stride * n32 + k];
            __half2 sa = *reinterpret_cast<__half2*>(&sc.x);
            __half2 sb = *reinterpret_cast<__half2*>(&sc.y);
            uint4 x = Xp[(2 * k * mt + tile) * 64 + lane];
            uint4 y = Xp[((2 * k + 1) * mt + tile) * 64 + lane];
            mma_f16(acc[0], v2u32{x.x, x.y}, dec4_fp8_scaled(w.x, sa));
            mma_f16(acc[0], v2u32{x.z, x.w}, dec4_fp8_scaled(w.y, sa));
            mma_f16(acc[0], v2u32{y.x, y.y}, dec4_fp8_scaled(w.z, sb));
            mma_f16(acc[0], v2u32{y.z, y.w}, dec4_fp8_scaled(w.w, sb));
        }
    }
    // Each wave commits one of the four rows in every MMA fragment.
    __shared__ v4f32 buf[4][Tiles][64];
    #pragma unroll
    for (int i = 0; i < Tiles; ++i) buf[wave][i][lane] = acc[i];
    __syncthreads();
    int r = tile * 16 + (lane >> 4) * 4 + wave;
    if (r >= M) return;
    #pragma unroll
    for (int i = 0; i < Tiles; ++i) {
        int c = (n * Tiles + i) * 16 + (lane & 15);
        float sum = 0;
        #pragma unroll
        for (int w = 0; w < 4; ++w)
            sum += reinterpret_cast<float*>(&buf[w][i][lane])[wave];
        float v = sum * Ws_row[n32];
        if constexpr (Split) static_cast<float*>(dst)[(sk * M + r) * N + c] = v;
        else static_cast<U*>(dst)[r * N + c] = f2bf(v * xs[r]);
    }
}

template <int MT, int WK, int SK, int OUT_F32>
__global__ void fp8_wn1_k(
    const uint4* __restrict__ Xp,
    const float* __restrict__ xs,
    const uint4* __restrict__ Wp1,
    const uint32_t* __restrict__ Ws_rel_h2,
    const float* __restrict__ Ws_row,
    void* __restrict__ Y_or_part,
    int M, int N, int K, int mt
) {
    const int n16 = blockIdx.x;
    const int sk = (SK == 1) ? 0 : (blockIdx.y % SK);
    const int m0 = ((SK == 1) ? blockIdx.y : (blockIdx.y / SK)) * MT;
    const int rem = mt - m0;
    const int tid = threadIdx.x;
    const int lane = tid & 63;
    const int kw = tid >> 6;
    const int k64_cnt = K >> 6;
    const int n32 = n16 >> 1;

    int k_start = 0, k_end = k64_cnt;
    if constexpr (SK > 1) {
        int chunk = (k64_cnt + SK - 1) / SK;
        k_start = sk * chunk;
        k_end = k_start + chunk;
        if (k_end > k64_cnt) k_end = k64_cnt;
    }

    const int mt_blk = (rem < MT) ? rem : MT;
    const int kb_cnt = K >> 5;
    const uint32_t* ws_row_rel = Ws_rel_h2 + (size_t)n32 * kb_cnt;

    v4f32 acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = {0.0f, 0.0f, 0.0f, 0.0f};

    int k0 = k_start + kw;
    if (k0 < k_end) {
        const uint4* wp = Wp1 + ((size_t)n16 * k64_cnt + k0) * 64 + lane;
        const size_t wp_step = (size_t)WK * 64;
        uint4 cur_w = *wp;
        uint32_t cur_sc0 = ws_row_rel[2 * k0];
        uint32_t cur_sc1 = ws_row_rel[2 * k0 + 1];

        uint4 cur_xa[MT];
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            int mt_idx = (m < mt_blk) ? (m0 + m) : (mt - 1);
            cur_xa[m] = Xp[((size_t)(2 * k0) * mt + mt_idx) * 64 + lane];
        }

        for (int k64 = k0; k64 < k_end; k64 += WK) {
            uint4 next_w = cur_w;
            uint32_t next_sc0 = cur_sc0, next_sc1 = cur_sc1;
            int kn = k64 + WK;
            if (kn < k_end) {
                wp += wp_step;
                next_w = *wp;
                next_sc0 = ws_row_rel[2 * kn];
                next_sc1 = ws_row_rel[2 * kn + 1];
            }

            uint4 cur_xb[MT];
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                int mt_idx = (m < mt_blk) ? (m0 + m) : (mt - 1);
                cur_xb[m] = Xp[((size_t)(2 * k64 + 1) * mt + mt_idx) * 64 + lane];
            }

            __half2 hs0 = *reinterpret_cast<const __half2*>(&cur_sc0);
            v2u32 w0 = dec4_fp8_scaled(cur_w.x, hs0);
            v2u32 w1 = dec4_fp8_scaled(cur_w.y, hs0);
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                mma_f16(acc[m], v2u32{cur_xa[m].x, cur_xa[m].y}, w0);
                mma_f16(acc[m], v2u32{cur_xa[m].z, cur_xa[m].w}, w1);
            }

            if (kn < k_end) {
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    int mt_idx = (m < mt_blk) ? (m0 + m) : (mt - 1);
                    cur_xa[m] = Xp[((size_t)(2 * kn) * mt + mt_idx) * 64 + lane];
                }
            }

            __half2 hs1 = *reinterpret_cast<const __half2*>(&cur_sc1);
            v2u32 w2 = dec4_fp8_scaled(cur_w.z, hs1);
            v2u32 w3 = dec4_fp8_scaled(cur_w.w, hs1);
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                mma_f16(acc[m], v2u32{cur_xb[m].x, cur_xb[m].y}, w2);
                mma_f16(acc[m], v2u32{cur_xb[m].z, cur_xb[m].w}, w3);
            }

            cur_w = next_w;
            cur_sc0 = next_sc0;
            cur_sc1 = next_sc1;
        }
    }

    const float row_sc = Ws_row[n32];
    const int c = (n16 << 4) + (lane & 15);
    const int r_grp = (lane >> 4) << 2;

    if constexpr (WK == 1) {
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < mt_blk) {
                int r0 = ((m0 + m) << 4) + r_grp;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int r = r0 + i;
                    if (r < M && c < N) {
                        if constexpr (SK > 1) {
                            reinterpret_cast<float*>(Y_or_part)[((size_t)sk * M + r) * N + c] = acc[m][i] * row_sc;
                        } else {
                            float v = acc[m][i] * row_sc * xs[r];
                            if (OUT_F32) reinterpret_cast<float*>(Y_or_part)[(size_t)r * N + c] = v;
                            else reinterpret_cast<U*>(Y_or_part)[(size_t)r * N + c] = f2bf(v);
                        }
                    }
                }
            }
        }
    } else {
        __shared__ float sh[WK][256];
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < mt_blk) {
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    sh[kw][(r_grp + i) * 16 + (lane & 15)] = acc[m][i];
                __syncthreads();
                for (int rc = tid; rc < 256; rc += WK * 64) {
                    int r = ((m0 + m) << 4) + (rc >> 4);
                    int cc = (n16 << 4) + (rc & 15);
                    if (r < M && cc < N) {
                        float s = 0.0f;
                        #pragma unroll
                        for (int w = 0; w < WK; ++w) s += sh[w][rc];
                        if constexpr (SK > 1) {
                            reinterpret_cast<float*>(Y_or_part)[((size_t)sk * M + r) * N + cc] = s * row_sc;
                        } else {
                            float v = s * row_sc * xs[r];
                            if (OUT_F32) reinterpret_cast<float*>(Y_or_part)[(size_t)r * N + cc] = v;
                            else reinterpret_cast<U*>(Y_or_part)[(size_t)r * N + cc] = f2bf(v);
                        }
                    }
                }
                if (m + 1 < mt_blk) __syncthreads();
            }
        }
    }
}

// -----------------------------------------------------------------------------
// WN=2 Kernel (uses Wp2 layout [n32, k32, 64])
// -----------------------------------------------------------------------------
template <int MT, int WK, int SK, int OUT_F32, int Cols = 0, int Depth = 0>
__global__ void fp8_wn2_k(
    const uint4* __restrict__ Xp,
    const float* __restrict__ xs,
    const uint4* __restrict__ Wp2,
    const uint32_t* __restrict__ Ws_rel_h2,
    const float* __restrict__ Ws_row,
    void* __restrict__ Y_or_part,
    int rows, int cols, int depth, int tiles
) {
    constexpr bool full = Cols != 0;
    const int M = full ? 192 : rows, mt = full ? 12 : tiles;
    const int N = full ? Cols : cols, K = full ? Depth : depth;
    const int n32 = blockIdx.x;
    const int sk = (SK == 1) ? 0 : (blockIdx.y % SK);
    const int m0 = ((SK == 1) ? blockIdx.y : (blockIdx.y / SK)) * MT;
    const int rem = mt - m0;
    const int tid = threadIdx.x;
    const int lane = tid & 63;
    const int kw = tid >> 6;
    const int k32_cnt = K >> 5;

    int k_start = 0, k_end = k32_cnt;
    if constexpr (SK > 1) {
        int chunk = (k32_cnt + SK - 1) / SK;
        k_start = sk * chunk;
        k_end = k_start + chunk;
        if (k_end > k32_cnt) k_end = k32_cnt;
    }

    const int mt_blk = full ? MT : ((rem < MT) ? rem : MT);
    const uint32_t* ws_row_rel = Ws_rel_h2 + (size_t)n32 * k32_cnt;

    v4f32 acc0[MT], acc1[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        acc0[m] = {0.0f, 0.0f, 0.0f, 0.0f};
        acc1[m] = {0.0f, 0.0f, 0.0f, 0.0f};
    }

    int k0 = k_start + kw;
    if (k0 < k_end) {
        const uint4* wp = Wp2 + ((size_t)n32 * k32_cnt + k0) * 64 + lane;
        const size_t wp_step = (size_t)WK * 64;
        uint4 cur_w = *wp;
        uint32_t cur_sc = ws_row_rel[k0];
        uint4 cur_x[MT];
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            int mt_idx = (m < mt_blk) ? (m0 + m) : (mt - 1);
            cur_x[m] = Xp[((size_t)k0 * mt + mt_idx) * 64 + lane];
        }

        for (int k32 = k0; k32 < k_end; k32 += WK) {
            uint4 next_w = cur_w;
            uint32_t next_sc = cur_sc;
            uint4 next_x[MT];
            int kn = k32 + WK;
            if (kn < k_end) {
                wp += wp_step;
                next_w = *wp;
                next_sc = ws_row_rel[kn];
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    int mt_idx = (m < mt_blk) ? (m0 + m) : (mt - 1);
                    next_x[m] = Xp[((size_t)kn * mt + mt_idx) * 64 + lane];
                }
            }

            __half2 hs = *reinterpret_cast<const __half2*>(&cur_sc);
            v2u32 wa0 = dec4_fp8_scaled(cur_w.x, hs);
            v2u32 wa1 = dec4_fp8_scaled(cur_w.y, hs);
            v2u32 wb0 = dec4_fp8_scaled(cur_w.z, hs);
            v2u32 wb1 = dec4_fp8_scaled(cur_w.w, hs);
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                v2u32 x0 = {cur_x[m].x, cur_x[m].y};
                v2u32 x1 = {cur_x[m].z, cur_x[m].w};
                mma_f16(acc0[m], x0, wa0);
                mma_f16(acc1[m], x0, wb0);
                mma_f16(acc0[m], x1, wa1);
                mma_f16(acc1[m], x1, wb1);
            }

            cur_w = next_w;
            cur_sc = next_sc;
            #pragma unroll
            for (int m = 0; m < MT; ++m) cur_x[m] = next_x[m];
        }
    }

    const float row_sc = Ws_row[n32];
    const int c_sub = lane & 15;
    const int r_grp = (lane >> 4) << 2;

    if constexpr (WK == 1) {
        int c0 = (n32 << 5) + c_sub;
        int c1 = c0 + 16;
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < mt_blk) {
                int r0 = ((m0 + m) << 4) + r_grp;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int r = r0 + i;
                    if (r < M) {
                        if constexpr (SK > 1) {
                            if (c0 < N) reinterpret_cast<float*>(Y_or_part)[((size_t)sk * M + r) * N + c0] = acc0[m][i] * row_sc;
                            if (c1 < N) reinterpret_cast<float*>(Y_or_part)[((size_t)sk * M + r) * N + c1] = acc1[m][i] * row_sc;
                        } else {
                            float sc = row_sc * xs[r];
                            if (OUT_F32) {
                                if (c0 < N) reinterpret_cast<float*>(Y_or_part)[(size_t)r * N + c0] = acc0[m][i] * sc;
                                if (c1 < N) reinterpret_cast<float*>(Y_or_part)[(size_t)r * N + c1] = acc1[m][i] * sc;
                            } else {
                                if (c0 < N) reinterpret_cast<U*>(Y_or_part)[(size_t)r * N + c0] = f2bf(acc0[m][i] * sc);
                                if (c1 < N) reinterpret_cast<U*>(Y_or_part)[(size_t)r * N + c1] = f2bf(acc1[m][i] * sc);
                            }
                        }
                    }
                }
            }
        }
    } else if constexpr (full) {
        // B32: all M tiles are live. Stage them together for one barrier,
        // then sum waves in the original order, preserving BF16 rounding.
        static_assert(12 % MT == 0 && Cols % 32 == 0 && Depth % 128 == 0);
        static_assert(WK == 4 && SK == 1 && !OUT_F32);
        __shared__ float sh[MT][WK][512];
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int offset = (r_grp + i) * 32 + c_sub;
                sh[m][kw][offset] = acc0[m][i];
                sh[m][kw][offset + 16] = acc1[m][i];
            }
        }
        __syncthreads();
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            #pragma unroll
            for (int rc = tid; rc < 512; rc += WK * 64) {
                int r = ((m0 + m) << 4) + (rc >> 5);
                int c = (n32 << 5) + (rc & 31);
                float v = 0.0f;
                #pragma unroll
                for (int w = 0; w < WK; ++w) v += sh[m][w][rc];
                reinterpret_cast<U*>(Y_or_part)[r * N + c] = f2bf(v * row_sc * xs[r]);
            }
        }
    } else {
        __shared__ float sh[WK][512];
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < mt_blk) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int r = r_grp + i;
                    sh[kw][r * 32 + c_sub]      = acc0[m][i];
                    sh[kw][r * 32 + 16 + c_sub] = acc1[m][i];
                }
                __syncthreads();
                for (int rc = tid; rc < 512; rc += WK * 64) {
                    int r = ((m0 + m) << 4) + (rc >> 5);
                    int c = (n32 << 5) + (rc & 31);
                    if (r < M && c < N) {
                        float s = 0.0f;
                        #pragma unroll
                        for (int w = 0; w < WK; ++w) s += sh[w][rc];
                        if constexpr (SK > 1) {
                            reinterpret_cast<float*>(Y_or_part)[((size_t)sk * M + r) * N + c] = s * row_sc;
                        } else {
                            float v = s * row_sc * xs[r];
                            if (OUT_F32) reinterpret_cast<float*>(Y_or_part)[(size_t)r * N + c] = v;
                            else reinterpret_cast<U*>(Y_or_part)[(size_t)r * N + c] = f2bf(v);
                        }
                    }
                }
                if (m + 1 < mt_blk) __syncthreads();
            }
        }
    }
}

template <int SK, int OUT_F32>
__global__ void fp8_reduce_k(
    const float* __restrict__ part,
    const float* __restrict__ xs,
    void* __restrict__ Y,
    int M, int N
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)M * N;
    if (idx >= tot) return;
    int r = (int)(idx / N);
    float s = 0.0f;
    #pragma unroll
    for (int sk = 0; sk < SK; ++sk) s += part[(size_t)sk * tot + idx];
    float v = s * xs[r];
    if (OUT_F32) reinterpret_cast<float*>(Y)[idx] = v;
    else reinterpret_cast<U*>(Y)[idx] = f2bf(v);
}

extern "C" {

int fp8_pack_scales(void* stream, const void* Ws_u8, void* Ws_rel_h2, void* Ws_row, int N, int K) {
    mcStream_t st = (mcStream_t)stream;
    fp8_pack_scales_k<<<N >> 5, 64, 0, st>>>((const uint8_t*)Ws_u8, (uint32_t*)Ws_rel_h2, (float*)Ws_row, N, K);
    return (int)mcGetLastError();
}

int fp8_pack_w1(void* stream, const void* W, void* Wp1, int N, int K) {
    mcStream_t st = (mcStream_t)stream;
    fp8_pack_w1_k<<<dim3(K >> 6, N >> 4), 64, 0, st>>>((const uint8_t*)W, (uint4*)Wp1, N, K);
    return (int)mcGetLastError();
}

int fp8_pack_w2(void* stream, const void* W, void* Wp2, int N, int K) {
    mcStream_t st = (mcStream_t)stream;
    fp8_pack_w2_k<<<dim3(K >> 5, N >> 5), 64, 0, st>>>((const uint8_t*)W, (uint4*)Wp2, N, K);
    return (int)mcGetLastError();
}

int fp8_pack_w(void* stream, const void* W, const void* Ws_u8, void* Wp1, void* Wp2, void* Ws_rel_h2, void* Ws_row, int N, int K) {
    mcStream_t st = (mcStream_t)stream;
    fp8_pack_scales_k<<<N >> 5, 64, 0, st>>>((const uint8_t*)Ws_u8, (uint32_t*)Ws_rel_h2, (float*)Ws_row, N, K);
    if (Wp1) fp8_pack_w1_k<<<dim3(K >> 6, N >> 4), 64, 0, st>>>((const uint8_t*)W, (uint4*)Wp1, N, K);
    if (Wp2) fp8_pack_w2_k<<<dim3(K >> 5, N >> 5), 64, 0, st>>>((const uint8_t*)W, (uint4*)Wp2, N, K);
    return (int)mcGetLastError();
}

int fp8_pack_x(void* stream, const void* X, void* Xp, void* xs, int M, int K) {
    if (K <= 0 || (K & 15)) return -1;
    mcStream_t st = (mcStream_t)stream;
    int mt = (M + 15) >> 4;
    int Kp = (K + 63) & ~63;
    int n_items = (Kp >> 5) << 2;
    if (K == 4096) {
        fp8_pack_x_single_k<2, false, 4096><<<mt * 16, 256, 0, st>>>((const U*)X, (uint4*)Xp, (float*)xs, M, K, mt);
    } else if (n_items <= 64) {
        fp8_pack_x_single_k<1, true><<<mt * 16, 64, 0, st>>>((const U*)X, (uint4*)Xp, (float*)xs, M, K, mt);
    } else if (n_items <= 256) {
        fp8_pack_x_single_k<1><<<mt * 16, 256, 0, st>>>((const U*)X, (uint4*)Xp, (float*)xs, M, K, mt);
    } else if (n_items <= 512) {
        fp8_pack_x_single_k<2><<<mt * 16, 256, 0, st>>>((const U*)X, (uint4*)Xp, (float*)xs, M, K, mt);
    } else if (n_items <= 768) {
        fp8_pack_x_single_k<3><<<mt * 16, 256, 0, st>>>((const U*)X, (uint4*)Xp, (float*)xs, M, K, mt);
    } else {
        fp8_pack_x_amax_k<<<M, 256, 0, st>>>((const U*)X, (float*)xs, M, K);
        fp8_pack_x_body_k<<<dim3(Kp >> 5, mt), 64, 0, st>>>((const U*)X, (const float*)xs, (uint4*)Xp, M, K, mt);
    }
    return (int)mcGetLastError();
}

int fp8_gemm(
    void* stream,
    const void* Xp, const void* xs,
    const void* Wp, const void* Ws_rel_h2, const void* Ws_row,
    void* part, void* Y,
    int M, int N, int K,
    int variant, int out_f32
) {
    if (K <= 0 || N <= 0 || (K & 15)) return -1;
    mcStream_t st = (mcStream_t)stream;
    int mt = (M + 15) >> 4;
    int Kp = (K + 63) & ~63;
    auto wn1 = [&](auto mt_c, auto wk_c, auto sk_c) {
        constexpr int MT = decltype(mt_c)::value;
        constexpr int WK = decltype(wk_c)::value;
        constexpr int SK = decltype(sk_c)::value;
        int mg = (mt + MT - 1) / MT;
        dim3 g((N + 15) >> 4, mg * SK);
        void* dst = (SK > 1) ? part : Y;
        if (out_f32) fp8_wn1_k<MT, WK, SK, 1><<<g, WK * 64, 0, st>>>((const uint4*)Xp, (const float*)xs, (const uint4*)Wp, (const uint32_t*)Ws_rel_h2, (const float*)Ws_row, dst, M, N, Kp, mt);
        else         fp8_wn1_k<MT, WK, SK, 0><<<g, WK * 64, 0, st>>>((const uint4*)Xp, (const float*)xs, (const uint4*)Wp, (const uint32_t*)Ws_rel_h2, (const float*)Ws_row, dst, M, N, Kp, mt);
        if constexpr (SK > 1) {
            int blk = (int)(((size_t)M * N + 255) / 256);
            if (out_f32) fp8_reduce_k<SK, 1><<<blk, 256, 0, st>>>((const float*)part, (const float*)xs, Y, M, N);
            else         fp8_reduce_k<SK, 0><<<blk, 256, 0, st>>>((const float*)part, (const float*)xs, Y, M, N);
        }
    };
    auto wn2 = [&](auto mt_c, auto wk_c, auto sk_c) {
        constexpr int MT = decltype(mt_c)::value;
        constexpr int WK = decltype(wk_c)::value;
        constexpr int SK = decltype(sk_c)::value;
        int mg = (mt + MT - 1) / MT;
        dim3 g((N + 31) >> 5, mg * SK);
        void* dst = (SK > 1) ? part : Y;
        if (out_f32) fp8_wn2_k<MT, WK, SK, 1><<<g, WK * 64, 0, st>>>((const uint4*)Xp, (const float*)xs, (const uint4*)Wp, (const uint32_t*)Ws_rel_h2, (const float*)Ws_row, dst, M, N, Kp, mt);
        else         fp8_wn2_k<MT, WK, SK, 0><<<g, WK * 64, 0, st>>>((const uint4*)Xp, (const float*)xs, (const uint4*)Wp, (const uint32_t*)Ws_rel_h2, (const float*)Ws_row, dst, M, N, Kp, mt);
        if constexpr (SK > 1) {
            int blk = (int)(((size_t)M * N + 255) / 256);
            if (out_f32) fp8_reduce_k<SK, 1><<<blk, 256, 0, st>>>((const float*)part, (const float*)xs, Y, M, N);
            else         fp8_reduce_k<SK, 0><<<blk, 256, 0, st>>>((const float*)part, (const float*)xs, Y, M, N);
        }
    };
    using c1 = std::integral_constant<int, 1>;
    using c2 = std::integral_constant<int, 2>;
    using c3 = std::integral_constant<int, 3>;
    using c4 = std::integral_constant<int, 4>;
    using c6 = std::integral_constant<int, 6>;
    using c8 = std::integral_constant<int, 8>;
    switch (variant) {
        case 0:  wn1(c1{}, c4{}, c1{}); break;
        case 1:  wn1(c1{}, c4{}, c2{}); break;
        case 2:  wn1(c1{}, c4{}, c4{}); break;
        case 3:  wn1(c2{}, c4{}, c1{}); break;
        case 4:  wn1(c2{}, c4{}, c2{}); break;
        case 5:  wn1(c3{}, c4{}, c1{}); break;
        case 6:  wn1(c3{}, c4{}, c2{}); break;
        case 7:  wn1(c4{}, c4{}, c1{}); break;
        case 8:  wn1(c4{}, c2{}, c1{}); break;
        case 9:  wn1(c6{}, c2{}, c1{}); break;
        case 10: wn2(c1{}, c4{}, c1{}); break;
        case 11: wn2(c1{}, c4{}, c2{}); break;
        case 12: wn2(c2{}, c4{}, c1{}); break;
        case 13: wn2(c3{}, c4{}, c1{}); break;
        case 14: wn2(c4{}, c4{}, c1{}); break;
        case 15: wn2(c4{}, c2{}, c1{}); break;
        case 16: wn2(c4{}, c1{}, c1{}); break;
        case 17: wn2(c3{}, c4{}, c2{}); break;
        case 18: wn1(c1{}, c4{}, c8{}); break;
        case 19: wn2(c1{}, c4{}, c4{}); break;
        case 20: wn2(c1{}, c4{}, c8{}); break;
        case 21: wn2(c2{}, c4{}, c2{}); break;
        case 22: wn2(c1{}, c2{}, c1{}); break;
        case 23: wn2(c2{}, c1{}, c1{}); break;
        case 24: wn2(c3{}, c1{}, c1{}); break;
    }
    return (int)mcGetLastError();
}

}

static __device__ __forceinline__ uint8_t f32_to_e4m3fn(float x) {
    uint32_t u = __float_as_uint(x);
    uint8_t sign = (u >> 24) & 0x80u;
    float ax = fabsf(x);
    if (ax >= 448.0f) return sign | 0x7Eu;
    if (ax < 0.0009765625f) return sign;
    uint32_t au = __float_as_uint(ax);
    int exp = (int)((au >> 23) & 0xFFu) - 127;
    uint32_t mant = au & 0x7FFFFFu;
    int e4 = exp + 7;
    if (e4 <= 0) {
        int m = __float2int_rn(ax * 512.0f);
        if (m >= 8) return sign | 0x08u;
        return sign | (uint8_t)m;
    }
    uint32_t r = (mant >> 20) & 7u;
    uint32_t rem = mant & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (r & 1u))) {
        r++;
        if (r == 8u) { r = 0u; e4++; }
    }
    if (e4 >= 15) {
        if (e4 > 15 || r >= 7u) return sign | 0x7Eu;
    }
    return sign | (uint8_t)((e4 << 3) | r);
}

__global__ void quant_bf16_to_fp8_block32_k(
    const uint16_t* __restrict__ W_bf16,
    uint8_t* __restrict__ W_fp8,
    uint8_t* __restrict__ W_sc_e8m0,
    int N, int K
) {
    int bk = blockIdx.x, bn = blockIdx.y;
    int tid = threadIdx.x;
    float v[4];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int idx = tid * 4 + i;
        int r = bn * 32 + (idx >> 5);
        int c = bk * 32 + (idx & 31);
        float f = __uint_as_float((uint32_t)W_bf16[(size_t)r * K + c] << 16);
        v[i] = f;
        amax = fmaxf(amax, fabsf(f));
    }
    for (int d = 32; d > 0; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(~0ull, amax, d));
    __shared__ float sm[4];
    if ((tid & 63) == 0) sm[tid >> 6] = amax;
    __syncthreads();
    if (tid == 0) {
        float m = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
        int u = 0;
        float sc = 1.0f;
        if (m > 0.0f) {
            int e = (int)ceilf(log2f(m / 448.0f));
            if (e < -127) e = -127;
            if (e > 127) e = 127;
            u = e + 127;
            sc = ldexpf(1.0f, e);
        }
        sm[0] = (m > 0.0f) ? (1.0f / sc) : 0.0f;
        W_sc_e8m0[(size_t)bn * (K >> 5) + bk] = (uint8_t)u;
    }
    __syncthreads();
    float inv = sm[0];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int idx = tid * 4 + i;
        int r = bn * 32 + (idx >> 5);
        int c = bk * 32 + (idx & 31);
        W_fp8[(size_t)r * K + c] = f32_to_e4m3fn(v[i] * inv);
    }
}

static inline int fp8_select_variant(int M, int N, int K) {
    // Decode has six rows per slot. Tune M tiling without changing K reduction.
    if (N == 5120 && (K == 144 || K == 512)) {
        if (M <= 16) return 10;
        if (M == 24) return 22;
        if (M == 72 || M == 96 || M == 144 || M == 192)
            return (K == 512 && (M == 96 || M == 192)) ? 24 : 23;
    }
    if (M == 24 && N == 2048 && K == 1280) return 0;
    if ((N == 1792 && K == 5120) || (N == 2048 && K == 1280)) {
        if (M == 72 || M == 96) return 12;
        if (M == 144) return 13;
    }
    if (N == 672 && K == 5120) {
        if (M == 48) return 3;
        if (M == 72 || M == 96) return 12;
    }
    if (N >= 4096) {
        if (M <= 16) return 12;
        if (M <= 32) return 15;
        if (M <= 64) return 10;
        return 16;
    }
    if (N >= 1536) {
        if (M <= 16) return 20;
        if (M <= 32) return 3;
        if (M <= 64) return 10;
        return 14;
    }
    if (K >= 2048) {
        if (M <= 16) return 3;
        if (M <= 64) return 0;
        return (N > 512) ? 13 : 12;
    }
    if (M <= 16) return 3;
    if (M <= 32) return 8;
    if (M <= 64) return 0;
    return 5;
}

static inline bool fp8_variant_uses_wn2(int v) {
    return (v >= 10 && v <= 17) || v >= 19;
}

template<int N, int K, int MT>
static int fp8_full_batch(mcStream_t st, const void* xp, const void* xs, const void* wp,
                          const void* rel, const void* row, void* y) {
    fp8_wn2_k<MT, 4, 1, 0, N, K><<<dim3(N / 32, 12 / MT), 256, 0, st>>>(
        (const uint4*)xp, (const float*)xs, (const uint4*)wp, (const uint32_t*)rel,
        (const float*)row, y, 192, N, K, 12);
    return mcGetLastError();
}

extern "C" {

int fp8_quant_pack_w_bf16(
    mcStream_t st,
    const void* W_bf16,
    void* Wp1, void* Wp2, void* Ws_rel_h2, void* Ws_row,
    int N, int K
) {
    if ((N & 31) || (K & 31)) return -1;
    uint8_t* tmp_w = nullptr;
    uint8_t* tmp_s = nullptr;
    mcError_t e1 = mcMalloc(&tmp_w, (size_t)N * K);
    mcError_t e2 = mcMalloc(&tmp_s, (size_t)(N >> 5) * (K >> 5));
    if (e1 != mcSuccess || e2 != mcSuccess) {
        if (tmp_w) mcFree(tmp_w);
        if (tmp_s) mcFree(tmp_s);
        return -2;
    }
    quant_bf16_to_fp8_block32_k<<<dim3(K >> 5, N >> 5), 256, 0, st>>>(
        (const uint16_t*)W_bf16, tmp_w, tmp_s, N, K);
    int rc = fp8_pack_w(st, tmp_w, tmp_s, Wp1, Wp2, Ws_rel_h2, Ws_row, N, K);
    mcStreamSynchronize(st);
    mcFree(tmp_w);
    mcFree(tmp_s);
    return rc;
}

int fp8_gemm_auto(
    mcStream_t st,
    const void* Xp, const void* xs,
    const void* Wp1, const void* Wp2, const void* Ws_rel_h2, const void* Ws_row,
    void* part, void* Y,
    int M, int N, int K, int out_f32
) {
    if (!out_f32 && M > 0) {
        int mt = (M + 15) / 16;
        auto small = [&](auto width, auto split) {
            constexpr bool sk = decltype(split)::value;
            dim3 grid(sk ? N / 32 : N / 16, sk ? 8 : mt);
            fp8_small<decltype(width)::value, sk><<<grid, 256, 0, st>>>(
                (const uint4*)Xp, (const float*)xs, (const uint4*)(sk ? Wp2 : Wp1),
                (const uint32_t*)Ws_rel_h2, (const float*)Ws_row, sk ? part : Y, M, N, mt);
            if constexpr (sk) {
                fp8_reduce_k<8, 0><<<(M * N + 255) / 256, 256, 0, st>>>(
                    (const float*)part, (const float*)xs, Y, M, N);
            }
            return mcGetLastError();
        };
        if (K == 5120 && N == 1792 && M <= 16)
            return small(std::integral_constant<int, 5120>{}, std::true_type{});
        if (K == 1280 && N == 2048 && M <= 16)
            return small(std::integral_constant<int, 1280>{}, std::true_type{});
        if (K == 5120 && ((N == 1792 && M == 24) || (N == 672 && M <= 32)))
            return small(std::integral_constant<int, 5120>{}, std::false_type{});
        if (K == 4096 && N == 512 && M <= 64)
            return small(std::integral_constant<int, 4096>{}, std::false_type{});
    }
    if (M == 192 && !out_f32) {
        if (N == 1792 && K == 5120)
            return fp8_full_batch<1792, 5120, 4>(st, Xp, xs, Wp2, Ws_rel_h2, Ws_row, Y);
        if (N == 2048 && K == 1280)
            return fp8_full_batch<2048, 1280, 4>(st, Xp, xs, Wp2, Ws_rel_h2, Ws_row, Y);
        if (N == 512 && K == 4096)
            return fp8_full_batch<512, 4096, 2>(st, Xp, xs, Wp2, Ws_rel_h2, Ws_row, Y);
        if (N == 672 && K == 5120)
            return fp8_full_batch<672, 5120, 3>(st, Xp, xs, Wp2, Ws_rel_h2, Ws_row, Y);
    }
    int v = fp8_select_variant(M, N, K);
    const void* Wp = fp8_variant_uses_wn2(v) ? Wp2 : Wp1;
    return fp8_gemm(st, Xp, xs, Wp, Ws_rel_h2, Ws_row, part, Y, M, N, K, v, out_f32);
}

}
