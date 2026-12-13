#include <mcr/mc_runtime.h>
#include <mcblas/mcblas.h>
#include <stdint.h>
#include <math.h>

extern "C" int r2_handle(void**h){return mcblasCreate((mcblasHandle_t*)h);}
extern "C" int r2_mm(void*h,mcStream_t stream,const void*x,const void*w,void*y,int m,int n,int k,int fp){
    auto bh=(mcblasHandle_t)h;
    auto st=mcblasSetStream(bh,stream);
    if(st)return st;
    float one=1,zero=0;
    return mcblasGemmEx(bh,MCBLAS_OP_T,MCBLAS_OP_N,n,m,k,&one,w,MACA_R_16BF,k,x,MACA_R_16BF,k,&zero,y,
                        fp?MACA_R_32F:MACA_R_16BF,n,MCBLAS_COMPUTE_32F,MCBLAS_GEMM_DEFAULT_TENSOR_OP);
}

namespace w8a8 {

using U = unsigned short;
using I4 = int __attribute__((ext_vector_type(4)));

__device__ __forceinline__ float bf2f(U u) { return __uint_as_float((unsigned)u << 16); }
__device__ __forceinline__ U f2bf(float x) { unsigned u = __float_as_uint(x); return (U)((u + 32767u + ((u >> 16) & 1u)) >> 16); }
__device__ __forceinline__ int8_t q_i8(float v, float inv_s) {
    float q = rintf(v * inv_s);
    if (q > 127.f) q = 127.f;
    if (q < -127.f) q = -127.f;
    return (int8_t)(int)q;
}
__device__ __forceinline__ uint32_t pack4_i8(int8_t a, int8_t b, int8_t c, int8_t d) {
    return ((uint32_t)(uint8_t)a) | ((uint32_t)(uint8_t)b << 8) |
           ((uint32_t)(uint8_t)c << 16) | ((uint32_t)(uint8_t)d << 24);
}

// Pack native int8 W[N, K] -> Wp[N/16, K/64, 64(lane), 16(bytes)]
__global__ void pack_w_i8_k(const int8_t* __restrict__ W, int8_t* __restrict__ Wp, int N, int K) {
    int n_tile = blockIdx.x;
    int k64 = blockIdx.y;
    int lane = threadIdx.x; // 0..63
    int r = lane & 15;
    int kg = lane >> 4;
    int row = n_tile * 16 + r;
    int k_base = k64 * 64 + kg * 4;
    uint32_t v[4];
    #pragma unroll
    for (int t4 = 0; t4 < 4; ++t4) {
        int col = k_base + t4 * 16;
        v[t4] = *reinterpret_cast<const uint32_t*>(W + (size_t)row * K + col);
    }
    uint4 out = make_uint4(v[0], v[1], v[2], v[3]);
    size_t idx = ((size_t)n_tile * (K >> 6) + k64) * 64 + lane;
    reinterpret_cast<uint4*>(Wp)[idx] = out;
}

// Quantize BF16 W[N, K] per-row -> w_scale[N] + packed Wp[N/16, K/64, 64, 16]
__global__ void quant_pack_w_bf16_k(const U* __restrict__ W, int8_t* __restrict__ Wp, float* __restrict__ ws, int N, int K) {
    int row = blockIdx.x;
    int t = threadIdx.x;
    const U* wr = W + (size_t)row * K;
    float mx = 0.f;
    for (int c = t; c < K; c += 256) {
        float v = fabsf(bf2f(wr[c]));
        if (v > mx) mx = v;
    }
    __shared__ float sh[256];
    sh[t] = mx;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (t < s && sh[t + s] > sh[t]) sh[t] = sh[t + s];
        __syncthreads();
    }
    float row_max = sh[0];
    float sc = row_max > 1e-30f ? (row_max / 127.f) : 1.f;
    float inv_s = row_max > 1e-30f ? (127.f / row_max) : 0.f;
    if (t == 0) ws[row] = sc;

    int n_tile = row >> 4;
    int r = row & 15;
    int k64_cnt = K >> 6;
    int num_g4 = K >> 2;
    for (int g = t; g < num_g4; g += 256) {
        int col = g << 2;
        int k64 = col >> 6;
        int t4 = (col >> 4) & 3;
        int kg = (col >> 2) & 3;
        int lane = (kg << 4) | r;
        uint32_t pk = pack4_i8(
            q_i8(bf2f(wr[col + 0]), inv_s),
            q_i8(bf2f(wr[col + 1]), inv_s),
            q_i8(bf2f(wr[col + 2]), inv_s),
            q_i8(bf2f(wr[col + 3]), inv_s));
        size_t off = (((size_t)n_tile * k64_cnt + k64) * 64 + lane) * 4 + t4;
        reinterpret_cast<uint32_t*>(Wp)[off] = pk;
    }
}

// Standalone coalesced BF16 X[M, K] -> Xp[K/64, MT, 64, 16] + xs[M] (zeros padding rows M..MT*16-1)
using U4 = U __attribute__((ext_vector_type(4)));
using F4 = float __attribute__((ext_vector_type(4)));

// One word per four adjacent channels, in the order used by Xp64 MMA.
__device__ __forceinline__ void store_xp(int8_t* dst, int row, int mt, int g, F4 v, float inv) {
    int lane = (g & 3) * 16 + (row & 15);
    size_t i = (((size_t)(g >> 4) * mt + (row >> 4)) * 64 + lane) * 4 + ((g >> 2) & 3);
    reinterpret_cast<uint32_t*>(dst)[i] = pack4_i8(q_i8(v[0], inv), q_i8(v[1], inv),
                                                  q_i8(v[2], inv), q_i8(v[3], inv));
}

template<int Threads>
__device__ __forceinline__ float row_max(float x) {
    __shared__ float wave[Threads / 64];
    for (int d = 32; d; d >>= 1) x = fmaxf(x, __shfl_xor_sync(~0ULL, x, d, 64));
    if (!(threadIdx.x & 63)) wave[threadIdx.x / 64] = x;
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < Threads / 64; ++i) x = fmaxf(x, wave[i]);
    return x;
}

__device__ __forceinline__ float scale_row(float mx, float* scale) {
    if (!threadIdx.x) *scale = mx > 1e-30f ? mx / 127.f : 1.f;
    return mx > 1e-30f ? 127.f / mx : 0.f;
}

template<int Groups>
__global__ void quant_xp64_k(const U* __restrict__ X, int8_t* __restrict__ Xp, float* __restrict__ xs, int M, int K) {
    int row = blockIdx.x, t = threadIdx.x, mt = gridDim.x / 16;
    const U4* src = reinterpret_cast<const U4*>(X) + (size_t)(row < M ? row : 0) * (K / 4);
    // A wave handles adjacent four-channel groups. Standard rows (K <= 5120)
    // fit in five vectors per thread; reread only the tail of wider inputs.
    constexpr int capacity = 5;
    U4 cache[capacity];
    float mx = 0.f;
    int groups = Groups ? Groups : (K + 1023) / 1024;
    auto read = [&](int g) -> U4 {
        if (row < M && g < K / 4) return src[g];
        return U4{};
    };
    #pragma unroll 5
    for (int i = 0; i < groups; ++i) {
        U4 v = read(t + 256 * i);
        if (i < capacity) cache[i] = v;
        #pragma unroll
        for (int j = 0; j < 4; ++j) mx = fmaxf(mx, fabsf(bf2f(v[j])));
    }
    float inv = row < M ? scale_row(row_max<256>(mx), xs + row) : 0.f;
    #pragma unroll 5
    for (int i = 0; i < groups; ++i) {
        int g = t + 256 * i;
        if (g >= K / 4) continue;
        U4 v = i < capacity ? cache[i] : read(g);
        store_xp(Xp, row, mt, g, F4{bf2f(v[0]), bf2f(v[1]), bf2f(v[2]), bf2f(v[3])}, inv);
    }
}

// One tile per block. Split-K emits exact int32 partials; otherwise scale here.
template<int MT, int WK, int SK, int FP = 0>
__global__ void project(const uint4* __restrict__ xp, const uint4* __restrict__ wp,
                        void* dst, int M, int N, int K, const float* xs, const float* ws) {
    static_assert(WK >= MT, "one wave must own each output tile");
    int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6;
    int tiles = K / 64, span = (tiles + SK - 1) / SK;
    int start = blockIdx.y * span, end = min(start + span, tiles);
    wp += (size_t)blockIdx.x * tiles * 64 + lane;
    xp += lane;
    I4 acc[MT] = {};
    // Stage the next K64 block while consuming the current one.
    I4 a[MT], w;
    auto load = [&](int k) {
        w = reinterpret_cast<const I4*>(wp)[k * 64];
        #pragma unroll
        for (int m = 0; m < MT; ++m) a[m] = reinterpret_cast<const I4*>(xp)[(k * MT + m) * 64];
    };
    if (start + wave < end) load(start + wave);
    for (int k = start + wave; k < end; k += WK) {
        I4 cur[MT], b = w;
        #pragma unroll
        for (int m = 0; m < MT; ++m) cur[m] = a[m];
        if (k + WK < end) load(k + WK);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) acc[m] = __builtin_mxc_mma_16x16x16i8(b[j], cur[m][j], acc[m]);
        }
    }
    __shared__ I4 sums[WK][MT][64];
    #pragma unroll
    for (int m = 0; m < MT; ++m) sums[wave][m][lane] = acc[m];
    __syncthreads();
    if (wave < MT) {
        I4 sum = {};
        #pragma unroll
        for (int w = 0; w < WK; ++w) sum += sums[w][wave][lane];
        int row = wave * 16 + (lane & 15), col = blockIdx.x * 16 + (lane >> 4) * 4;
        size_t i = ((size_t)row * N + col) / 4;
        if constexpr (SK > 1) {
            reinterpret_cast<I4*>(dst)[(size_t)blockIdx.y * MT * 4 * N + i] = sum;
        } else if (row < M) {
            F4 v = __builtin_convertvector(sum, F4) * xs[row] * reinterpret_cast<const F4*>(ws)[col / 4];
            if constexpr (FP) reinterpret_cast<F4*>(dst)[i] = v;
            else reinterpret_cast<U4*>(dst)[i] = U4{f2bf(v[0]), f2bf(v[1]), f2bf(v[2]), f2bf(v[3])};
        }
    }
}

template<int MT, int SPLIT_K, int OUT_F32>
__global__ void reduce_sk_k(
    const int* __restrict__ partial, const float* __restrict__ xs, const float* __restrict__ ws,
    void* __restrict__ Y, int M, int N)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = M * N;
    if (idx >= total) return;
    int row = idx / N;
    int col = idx % N;
    size_t slice_stride = (size_t)(MT * 16) * N;
    int sum = 0;
    #pragma unroll
    for (int sk = 0; sk < SPLIT_K; ++sk)
        sum += partial[(size_t)sk * slice_stride + (size_t)row * N + col];
    float val = (float)sum * xs[row] * ws[col];
    if (OUT_F32) {
        reinterpret_cast<float*>(Y)[idx] = val;
    } else {
        reinterpret_cast<U*>(Y)[idx] = f2bf(val);
    }
}

// Small batches have padded Split-K slices; larger batches use compact rows.
template<int SK>
__global__ void reduce_sk_to_xp_k(const int* __restrict__ part, const float* xs, const float* ws,
                                  U* y, int8_t* xp, float* scales, int M, int N) {
    int row = blockIdx.x, t = threadIdx.x, mt = (M + 15) / 16;
    int stride = (SK == 8 ? mt * 16 : M) * (N / 4);
    F4 vals[4]; // N <= 2048; 128 threads each hold up to four groups of four.
    float mx = 0.f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int g = t + 128 * j;
        if (g < N / 4) {
            int p = row * (N / 4) + g;
            I4 sum = {};
            #pragma unroll
            for (int k = 0; k < SK; ++k) sum += reinterpret_cast<const I4*>(part)[p + k * stride];
            F4 v = __builtin_convertvector(sum, F4) * xs[row] * reinterpret_cast<const F4*>(ws)[g];
            vals[j] = v;
            U4 out;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                mx = fmaxf(mx, fabsf(v[i]));
                out[i] = f2bf(v[i]);
            }
            if (y) reinterpret_cast<U4*>(y)[p] = out;
        }
    }
    mx = row_max<128>(mx);
    float inv;
    if constexpr (SK == 8) inv = scale_row(mx, scales + row);
    else {
        float sc = fmaxf(mx / 127.f, 1e-8f);
        if (!t) scales[row] = sc;
        inv = 1.f / sc;
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int g = t + 128 * j;
        if (g < N / 4) store_xp(xp, row, mt, g, vals[j], inv);
    }
}

template<int MT, int OUT_F32>
static int dispatch_mm(mcStream_t stream, const void* xp, const float* xs, const void* wp, const float* ws,
                       void* y, void* partial, int M, int N, int K) {
    const uint4* x4 = reinterpret_cast<const uint4*>(xp);
    const uint4* w4 = reinterpret_cast<const uint4*>(wp);
    int n_tiles = N >> 4;
    // Split long dot products where output tiling alone underfills the die.
    if (partial && ((N <= 768 && K >= 2048) || (N <= 2048 && K >= 4096))) {
        int* part = reinterpret_cast<int*>(partial);
        project<MT, 2, 8><<<dim3(n_tiles, 8), 128, 0, stream>>>(x4, w4, part, M, N, K, nullptr, nullptr);
        int total = M * N;
        reduce_sk_k<MT, 8, OUT_F32><<<(total + 255) / 256, 256, 0, stream>>>(part, xs, ws, y, M, N);
        return (int)mcGetLastError();
    }

    if (K >= 1024) {
        project<MT, 8, 1, OUT_F32><<<n_tiles, 512, 0, stream>>>(x4, w4, y, M, N, K, xs, ws);
    } else if (K >= 512) {
        project<MT, 4, 1, OUT_F32><<<n_tiles, 256, 0, stream>>>(x4, w4, y, M, N, K, xs, ws);
    } else {
        project<MT, 2, 1, OUT_F32><<<n_tiles, 128, 0, stream>>>(x4, w4, y, M, N, K, xs, ws);
    }
    return (int)mcGetLastError();
}


__device__ __forceinline__ void mma4(I4& c, uint4 a, uint4 b) {
    c = __builtin_mxc_mma_16x16x16i8(a.x, b.x, c);
    c = __builtin_mxc_mma_16x16x16i8(a.y, b.y, c);
    c = __builtin_mxc_mma_16x16x16i8(a.z, b.z, c);
    c = __builtin_mxc_mma_16x16x16i8(a.w, b.w, c);
}

template <int WM_GROUPS, int WK>
__device__ __forceinline__ void mma3_k_loop(
    const uint4* __restrict__ w_base, const uint4* __restrict__ x_base,
    int k_init, int k_end, int mt, int m0, int rem,
    I4& acc0, I4& acc1, I4& acc2) {
    int k = k_init;
    uint4 w_cur, x0_cur, x1_cur, x2_cur;
    if (k < k_end) {
        w_cur = w_base[(size_t)k * 64];
        size_t xoff = (WM_GROUPS == 1) ? ((size_t)k * 3 * 64) : (((size_t)k * mt + m0) * 64);
        x0_cur = x_base[xoff];
        if (WM_GROUPS == 1 || rem > 1) x1_cur = x_base[xoff + 64];
        if (WM_GROUPS == 1 || rem > 2) x2_cur = x_base[xoff + 128];
    }
    for (; k < k_end; k += WK) {
        uint4 w_nxt, x0_nxt, x1_nxt, x2_nxt;
        int kn = k + WK;
        if (kn < k_end) {
            w_nxt = w_base[(size_t)kn * 64];
            size_t xoff = (WM_GROUPS == 1) ? ((size_t)kn * 3 * 64) : (((size_t)kn * mt + m0) * 64);
            x0_nxt = x_base[xoff];
            if (WM_GROUPS == 1 || rem > 1) x1_nxt = x_base[xoff + 64];
            if (WM_GROUPS == 1 || rem > 2) x2_nxt = x_base[xoff + 128];
        }
        mma4(acc0, x0_cur, w_cur);
        if (WM_GROUPS == 1 || rem > 1) mma4(acc1, x1_cur, w_cur);
        if (WM_GROUPS == 1 || rem > 2) mma4(acc2, x2_cur, w_cur);
        w_cur = w_nxt; x0_cur = x0_nxt; x1_cur = x1_nxt; x2_cur = x2_nxt;
    }
}

template <int WM_GROUPS, int WK, int OUT_F32>
__global__ void w8a8_nosk_mt3_plus_k(
    const uint4* __restrict__ Xp, const float* __restrict__ xs,
    const uint4* __restrict__ Wp, const float* __restrict__ ws,
    void* __restrict__ Y, int M, int N, int K, int mt) {
    const int n_tile = blockIdx.x;
    const int m_base = (WM_GROUPS == 1) ? 0 : (blockIdx.y * 6);
    const int mt_blk = (WM_GROUPS == 1) ? 3 : ((mt - m_base < 6) ? (mt - m_base) : 6);
    const int tid = threadIdx.x;
    const int lane = tid & 63;
    const int wid = tid >> 6;
    const int wm = (WM_GROUPS == 1) ? 0 : (wid & 1);
    const int kw = (WM_GROUPS == 1) ? wid : (wid >> 1);
    const int m_loc = (WM_GROUPS == 1) ? 0 : (wm * 3);
    const int m0 = m_base + m_loc;
    const int rem = (WM_GROUPS == 1) ? 3 : (mt_blk - m_loc);
    const int k64_cnt = K >> 6;

    const uint4* w_base = Wp + ((size_t)n_tile * k64_cnt) * 64 + lane;
    const uint4* x_base = Xp + lane;

    I4 acc0 = {0, 0, 0, 0}, acc1 = {0, 0, 0, 0}, acc2 = {0, 0, 0, 0};
    if (WM_GROUPS == 1 || rem > 0) {
        mma3_k_loop<WM_GROUPS, WK>(w_base, x_base, kw, k64_cnt, mt, m0, rem, acc0, acc1, acc2);
    }

    __shared__ int sh[WK][WM_GROUPS * 3][256];
    const int c_sub = lane & 15;
    const int r_grp = (lane >> 4) * 4;
    if (WM_GROUPS == 1 || rem > 0) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int r = r_grp + i;
            sh[kw][m_loc + 0][r * 16 + c_sub] = acc0[i];
            if (WM_GROUPS == 1 || rem > 1) sh[kw][m_loc + 1][r * 16 + c_sub] = acc1[i];
            if (WM_GROUPS == 1 || rem > 2) sh[kw][m_loc + 2][r * 16 + c_sub] = acc2[i];
        }
    }
    __syncthreads();

    const int total = (WM_GROUPS == 1) ? (3 * 256) : (mt_blk * 256);
    for (int idx = tid; idx < total; idx += WM_GROUPS * WK * 64) {
        int m = idx >> 8;
        int rc = idx & 255;
        int r = ((m_base + m) << 4) + (rc >> 4);
        int c = (n_tile << 4) + (rc & 15);
        if (r < M) {
            int s = 0;
            #pragma unroll
            for (int w = 0; w < WK; ++w) s += sh[w][m][rc];
            float v = (float)s * xs[r] * ws[c];
            if (OUT_F32) reinterpret_cast<float*>(Y)[(size_t)r * N + c] = v;
            else reinterpret_cast<U*>(Y)[(size_t)r * N + c] = f2bf(v);
        }
    }
}

template <int WM_GROUPS, int SK, int WK>
__global__ void w8a8_sk_mt3_plus_k(
    const uint4* __restrict__ Xp, const uint4* __restrict__ Wp,
    int* __restrict__ partial, int M, int N, int K, int mt) {
    const int n_tile = blockIdx.x;
    const int sk = blockIdx.y;
    const int m_base = (WM_GROUPS == 1) ? 0 : (blockIdx.z * 6);
    const int mt_blk = (WM_GROUPS == 1) ? 3 : ((mt - m_base < 6) ? (mt - m_base) : 6);
    const int tid = threadIdx.x;
    const int lane = tid & 63;
    const int wid = tid >> 6;
    const int wm = (WM_GROUPS == 1) ? 0 : (wid & 1);
    const int kw = (WM_GROUPS == 1) ? wid : (wid >> 1);
    const int m_loc = (WM_GROUPS == 1) ? 0 : (wm * 3);
    const int m0 = m_base + m_loc;
    const int rem = (WM_GROUPS == 1) ? 3 : (mt_blk - m_loc);
    const int k64_cnt = K >> 6;
    const int chunk = (k64_cnt + SK - 1) / SK;
    const int k_start = sk * chunk;
    const int k_end = (k_start + chunk < k64_cnt) ? (k_start + chunk) : k64_cnt;

    const uint4* w_base = Wp + ((size_t)n_tile * k64_cnt) * 64 + lane;
    const uint4* x_base = Xp + lane;

    I4 acc0 = {0, 0, 0, 0}, acc1 = {0, 0, 0, 0}, acc2 = {0, 0, 0, 0};
    if (WM_GROUPS == 1 || rem > 0) {
        mma3_k_loop<WM_GROUPS, WK>(w_base, x_base, k_start + kw, k_end, mt, m0, rem, acc0, acc1, acc2);
    }

    int* dst_sk = partial + (size_t)sk * M * N;
    const int r_grp = (lane >> 4) * 4;
    if constexpr (WK == 1) {
        const int c = (n_tile << 4) + (lane & 15);
        if (WM_GROUPS == 1 || rem > 0) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int r0 = ((m0 + 0) << 4) + r_grp + i;
                if (r0 < M) dst_sk[(size_t)r0 * N + c] = acc0[i];
                if (WM_GROUPS == 1 || rem > 1) {
                    int r1 = ((m0 + 1) << 4) + r_grp + i;
                    if (r1 < M) dst_sk[(size_t)r1 * N + c] = acc1[i];
                }
                if (WM_GROUPS == 1 || rem > 2) {
                    int r2 = ((m0 + 2) << 4) + r_grp + i;
                    if (r2 < M) dst_sk[(size_t)r2 * N + c] = acc2[i];
                }
            }
        }
    } else {
        __shared__ int sh[WK][WM_GROUPS * 3][256];
        const int c_sub = lane & 15;
        if (WM_GROUPS == 1 || rem > 0) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int r = r_grp + i;
                sh[kw][m_loc + 0][r * 16 + c_sub] = acc0[i];
                if (WM_GROUPS == 1 || rem > 1) sh[kw][m_loc + 1][r * 16 + c_sub] = acc1[i];
                if (WM_GROUPS == 1 || rem > 2) sh[kw][m_loc + 2][r * 16 + c_sub] = acc2[i];
            }
        }
        __syncthreads();
        const int total = (WM_GROUPS == 1) ? (3 * 256) : (mt_blk * 256);
        for (int idx = tid; idx < total; idx += WM_GROUPS * WK * 64) {
            int m = idx >> 8;
            int rc = idx & 255;
            int r = ((m_base + m) << 4) + (rc >> 4);
            int c = (n_tile << 4) + (rc & 15);
            if (r < M) {
                int s = 0;
                #pragma unroll
                for (int w = 0; w < WK; ++w) s += sh[w][m][rc];
                dst_sk[(size_t)r * N + c] = s;
            }
        }
    }
}

template <int OUT_F32>
static inline void dispatch_mt3_plus(
    mcStream_t stream, const uint4* xp, const float* xs,
    const uint4* wp, const float* ws, void* y, int M, int N, int K, int mt) {
    int n_tiles = N >> 4;
    if (mt == 3) {
        if (K >= 2048 && (K >> 6) >= 8) {
            w8a8_nosk_mt3_plus_k<1, 8, OUT_F32><<<n_tiles, 512, 0, stream>>>(xp, xs, wp, ws, y, M, N, K, 3);
        } else {
            w8a8_nosk_mt3_plus_k<1, 4, OUT_F32><<<n_tiles, 256, 0, stream>>>(xp, xs, wp, ws, y, M, N, K, 3);
        }
    } else {
        if (K >= 2048 && (K >> 6) >= 4) {
            w8a8_nosk_mt3_plus_k<2, 4, OUT_F32><<<dim3(n_tiles, (mt + 5) / 6), 512, 0, stream>>>(xp, xs, wp, ws, y, M, N, K, mt);
        } else {
            w8a8_nosk_mt3_plus_k<2, 2, OUT_F32><<<dim3(n_tiles, (mt + 5) / 6), 256, 0, stream>>>(xp, xs, wp, ws, y, M, N, K, mt);
        }
    }
}
} // namespace w8a8

extern "C" {

int d12_pack_w_i8(mcStream_t stream, const void* w_i8, void* wp, int N, int K) {
    if (!w_i8 || !wp || (N & 15) || (K & 63) || N <= 0 || K <= 0) return -1;
    w8a8::pack_w_i8_k<<<dim3(N >> 4, K >> 6), 64, 0, stream>>>(
        reinterpret_cast<const int8_t*>(w_i8), reinterpret_cast<int8_t*>(wp), N, K);
    return (int)mcGetLastError();
}

int d12_quant_pack_w_bf16(mcStream_t stream, const void* w_bf16, void* wp, void* ws, int N, int K) {
    if (!w_bf16 || !wp || !ws || (N & 15) || (K & 63) || N <= 0 || K <= 0) return -1;
    w8a8::quant_pack_w_bf16_k<<<N, 256, 0, stream>>>(
        reinterpret_cast<const unsigned short*>(w_bf16),
        reinterpret_cast<int8_t*>(wp), reinterpret_cast<float*>(ws), N, K);
    return (int)mcGetLastError();
}

int d12_quant_xp64(mcStream_t stream, const void* x_bf16, void* xp, void* xs, int M, int K) {
    if (!x_bf16 || !xp || !xs || M <= 0 || M > 192 || (K & 63) || K <= 0) return -1;
    int mt = (M + 15) >> 4;
    const unsigned short* xb = reinterpret_cast<const unsigned short*>(x_bf16);
    int8_t* xpi = reinterpret_cast<int8_t*>(xp);
    float* xsf = reinterpret_cast<float*>(xs);
    if (K <= 5120) w8a8::quant_xp64_k<5><<<mt * 16, 256, 0, stream>>>(xb, xpi, xsf, M, K);
    else           w8a8::quant_xp64_k<0><<<mt * 16, 256, 0, stream>>>(xb, xpi, xsf, M, K);
    return (int)mcGetLastError();
}

int d12_w8a8_mm(mcStream_t stream, const void* xp, const void* xs, const void* wp, const void* ws,
                void* y, void* partial, int M, int N, int K, int out_f32) {
    if (!xp || !xs || !wp || !ws || !y || M <= 0 || M > 192 || (N & 15) || (K & 63) || N <= 0 || K < 128) return -1;
    const float* xsf = reinterpret_cast<const float*>(xs);
    const float* wsf = reinterpret_cast<const float*>(ws);
    int mt = (M + 15) >> 4;
    if (mt == 1) {
        return out_f32 ? w8a8::dispatch_mm<1, 1>(stream, xp, xsf, wp, wsf, y, partial, M, N, K)
                       : w8a8::dispatch_mm<1, 0>(stream, xp, xsf, wp, wsf, y, partial, M, N, K);
    } else if (mt == 2) {
        return out_f32 ? w8a8::dispatch_mm<2, 1>(stream, xp, xsf, wp, wsf, y, partial, M, N, K)
                       : w8a8::dispatch_mm<2, 0>(stream, xp, xsf, wp, wsf, y, partial, M, N, K);
    } else {
        const uint4* x4 = reinterpret_cast<const uint4*>(xp);
        const uint4* w4 = reinterpret_cast<const uint4*>(wp);
        if (out_f32) w8a8::dispatch_mt3_plus<1>(stream, x4, xsf, w4, wsf, y, M, N, K, mt);
        else         w8a8::dispatch_mt3_plus<0>(stream, x4, xsf, w4, wsf, y, M, N, K, mt);
        return (int)mcGetLastError();
    }
}

int d12_w8a8_mm_to_xp(mcStream_t stream, const void* xp, const void* xs, const void* wp, const void* ws,
                      void* y_bf16, void* y_xp, void* y_xs, void* partial, int M, int N, int K) {
    if (!xp || !xs || !wp || !ws || !y_xp || !y_xs || !partial ||
        M <= 0 || M > 192 || (N & 63) || N <= 0 || N > 2048 || (K & 63) || (K >> 6) < 16) return -1;
    const uint4* x4 = reinterpret_cast<const uint4*>(xp);
    const uint4* w4 = reinterpret_cast<const uint4*>(wp);
    const float* xsf = reinterpret_cast<const float*>(xs);
    const float* wsf = reinterpret_cast<const float*>(ws);
    int* part = reinterpret_cast<int*>(partial);
    int mt = (M + 15) >> 4;
    int n_tiles = N >> 4;
    if (mt == 1) {
        w8a8::project<1, 2, 8><<<dim3(n_tiles, 8), 128, 0, stream>>>(x4, w4, part, M, N, K, nullptr, nullptr);
    } else if (mt == 2) {
        w8a8::project<2, 2, 8><<<dim3(n_tiles, 8), 128, 0, stream>>>(x4, w4, part, M, N, K, nullptr, nullptr);
    } else if (mt == 3) {
        w8a8::w8a8_sk_mt3_plus_k<1, 4, 2><<<dim3(n_tiles, 4), 128, 0, stream>>>(x4, w4, part, M, N, K, 3);
    } else {
        w8a8::w8a8_sk_mt3_plus_k<2, 4, 1><<<dim3(n_tiles, 4, (mt + 5) / 6), 128, 0, stream>>>(x4, w4, part, M, N, K, mt);
    }
    auto* y = reinterpret_cast<unsigned short*>(y_bf16);
    auto* yp = reinterpret_cast<int8_t*>(y_xp);
    auto* ys = reinterpret_cast<float*>(y_xs);
    if (mt <= 2) w8a8::reduce_sk_to_xp_k<8><<<M, 128, 0, stream>>>(part, xsf, wsf, y, yp, ys, M, N);
    else         w8a8::reduce_sk_to_xp_k<4><<<M, 128, 0, stream>>>(part, xsf, wsf, y, yp, ys, M, N);
    return (int)mcGetLastError();
}

} // extern "C"
