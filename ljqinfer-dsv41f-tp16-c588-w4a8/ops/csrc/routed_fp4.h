#pragma once
using Half4 = int __attribute__((ext_vector_type(2)));
__device__ inline Half4 scaled_half(Q h, Q exp) {
    Q base = (exp-112u)*0x04040404u;
    Q hi = __builtin_mxc_byte_perm(base+0x0e0c0a08u,(base+0x06040000u)&0xffffff00u,h&0x07070707u);
    hi |= (h<<4) & 0x80808080u;
    return Half4{int(__byte_perm(0,hi,0x5040u)),int(__byte_perm(0,hi,0x7060u))};
}

// FP4 E2M1 routed MLP primitives. Weights use the native [0, .5, 1, 1.5, 2, 3,
// 4, 6] table with per-K32 power-of-two scales, multiplied by activations that
// are quantized to per-K32 FP8 (E4M3) inside the same 64-element tile.

__device__ __forceinline__ void scaled_half_pair(Q bits, Q s4, Half4& h0, Half4& h1) {
    Q lut_hi = s4 * 0x04040404u + 0x0e0c0a08u;
    Q lut_lo = s4 * 0x04040400u + 0x06040000u;

    Q hi0 = __builtin_mxc_byte_perm(lut_hi, lut_lo, bits & 0x07070707u) | ((bits << 4) & 0x80808080u);
    h0 = Half4{int(__byte_perm(0, hi0, 0x5040u)), int(__byte_perm(0, hi0, 0x7060u))};

    Q hi1 = __builtin_mxc_byte_perm(lut_hi, lut_lo, (bits >> 4) & 0x07070707u) | (bits & 0x80808080u);
    h1 = Half4{int(__byte_perm(0, hi1, 0x5040u)), int(__byte_perm(0, hi1, 0x7060u))};
}

// Quantize one row of K bf16 values into per-K32 FP8 encoded as fp16 in the
// 16x16x16 mma B-fragment layout. Threads in a 4-lane group hold one K32 block.
template<int K>
__device__ inline void fp8_row(const U* x, U* q) {
    for (int j = threadIdx.x; j < K / 8; j += blockDim.x) {
        U8 a = ((const U8*)x)[j];
        int m = 0x38d2;  // 0.0001: keep all-zero blocks above fp16 underflow
        #pragma unroll
        for (int i = 0; i < 8; i++) m = max(m, int(a[i] & 32767));
        m = max(m, __shfl_xor_sync(~0ULL, m, 1, 4));
        m = max(m, __shfl_xor_sync(~0ULL, m, 2, 4));
        int floor_exp = (m >> 7) - 8 + int((m & 127) > 96) - 6;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            float f = fb(a[i]);
            int e = max(floor_exp, int(a[i] >> 7) & 255) - 3;
            float z = rintf(f * __uint_as_float((254 - e) << 23)) * __uint_as_float(e << 23);
            a[i] = __builtin_bit_cast(U, (_Float16)z);
        }
        #pragma unroll
        for (int i = 0; i < 2; i++) {
            int k = 2 * j + i;
            ((unsigned long long*)q)[k / 16 * 16 + k % 4 * 4 + k % 16 / 4] =
                __builtin_bit_cast(unsigned long long __attribute__((ext_vector_type(2))), a)[i];
        }
    }
}

// Coalesced single U16 scale load + warp shfl (T=4) or direct load (T=2).
template<int K, int N, int S, int T>
__device__ __forceinline__ void fp4_dot(
    const U* __restrict__ x, const U* __restrict__ w, const U* __restrict__ sc,
    int col, int wave, int lane, F4 (&acc)[T])
{
    static_assert(T == 2 || T == 4);
    using Pair = unsigned long long __attribute__((ext_vector_type(2)));
    struct Tile {
        Pair v[T / 2];
        Q scale;
        I4 x[2];
    };
    int r = lane & 15;
    int l31 = lane & 31;
    int g = lane >> 4;
    auto load = [&](int j) {
        Tile t;
        int pair0 = (j * N + col) >> 1;
        #pragma unroll
        for (int p = 0; p < T / 2; ++p)
            t.v[p] = ((const Pair*)w)[(pair0 + p * 16) * 4 + lane];
        if constexpr (T == 2) {
            t.scale = sc[pair0 + r];
        } else {
            t.scale = sc[pair0 + l31];
        }
        t.x[0] = ((const I4*)x)[(j * 4 + g) * 2 + 0];
        t.x[1] = ((const I4*)x)[(j * 4 + g) * 2 + 1];
        return t;
    };
    auto consume = [&](const Tile& t) {
        Q scs[T / 2];
        if constexpr (T == 2) {
            scs[0] = t.scale;
        } else {
            scs[0] = __shfl_sync(~0ULL, t.scale, r, 32);
            scs[1] = __shfl_sync(~0ULL, t.scale, r + 16, 32);
        }
        #pragma unroll
        for (int rr = 0; rr < 2; rr++) {
            #pragma unroll
            for (int n = 0; n < T; n++) {
                Q bits = Q(t.v[n >> 1][n & 1] >> (32 * rr));
                Q s4 = (scs[n >> 1] >> (8 * (n & 1) + 4 * rr)) & 15;
                Half4 h0, h1;
                scaled_half_pair(bits, s4, h0, h1);
                F4 dot = __builtin_mxc_mma_16x16x16f16(h0, t.x[rr].xy, acc[n]);
                acc[n] = __builtin_mxc_mma_16x16x16f16(h1, t.x[rr].zw, dot);
            }
        }
    };
    Tile t = load(wave);
    for (int j = wave + S; j < K / 64; j += S) {
        Tile next = load(j);
        consume(t);
        t = next;
    }
    consume(t);
}

template<bool Up,int T>
__device__ inline void fp4_store(F4 (&a)[T],U* out,int row,int col,int lane,
                                 float prob,const float* silu,float lim) {
    #pragma unroll
    for(int i=0;i<T;i+=Up?2:1){
        int c=(col+16*i)/(Up?2:1)+4*(lane/16);
        U4 v;
        #pragma unroll
        for(int j=0;j<4;j++){
            U g=bf(a[i][j]*.5f);
            if constexpr(Up){
                float u=fb(bf(a[i+1][j]*.5f));
                g=bf((silu[g]*fmaxf(-lim,fminf(lim,u)))*prob);
            }
            v[j]=g;
        }
        *(U4*)(out+row*(Up?EP16_HALF:EP16_N2)+c)=v;
    }
}
