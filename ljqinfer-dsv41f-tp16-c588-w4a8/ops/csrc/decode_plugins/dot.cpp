#include "ops.h"
namespace {
// A 16-byte transaction contains eight BF16 values. Each CTA reuses
// one weight column across R input rows; column 24 computes inverse RMS.
using V = uint4;
constexpr int T = 8 * 64;  // Eight wave sums feed the balanced tree below.

__device__ __forceinline__ float pair_dot(unsigned x, unsigned w) {
    return __uint_as_float(x << 16) * __uint_as_float(w << 16)
         + __uint_as_float(x & 0xffff0000) * __uint_as_float(w & 0xffff0000);
}
__device__ __forceinline__ float dot(V x, V w) {
    return (pair_dot(x.x, w.x) + pair_dot(x.y, w.y))
         + (pair_dot(x.z, w.z) + pair_dot(x.w, w.w));
}
template<int R, bool Stats = false>
__global__ void project(const V* x, const V* w, float* z, float* stats, float eps) {
    constexpr int K = 20480 / 8;
    int t = threadIdx.x, col = Stats ? 24 : blockIdx.x, row = blockIdx.y * R;
    float acc[R] = {};
    #pragma unroll
    for (int i = t; i < K; i += T) {
        V wt = col < 24 ? w[col*K+i] : V{};
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            V a = x[(row+r)*K+i];
            acc[r] += dot(a, col < 24 ? wt : a);
        }
    }
    __shared__ float sums[R][T/64];
    for (int d = 32; d; d >>= 1) {
        #pragma unroll
        for (int r = 0; r < R; ++r) acc[r] += __shfl_down_sync(~0ULL, acc[r], d, 64);
    }
    if (!(t & 63)) {
        for (int r = 0; r < R; ++r) sums[r][t/64] = acc[r];
    }
    __syncthreads();
    if (t < R) {
        const float* p = sums[t];
        float s = ((p[0]+p[1]) + (p[2]+p[3])) + ((p[4]+p[5]) + (p[6]+p[7]));
        if (col < 24) z[(row+t)*24+col] = s;
        else stats[row+t] = rsqrtf(s / 20480.f + eps);
    }
}
}

extern "C" int ljq_hc_project_bf16(mcStream_t s, const V* x, const V* w, float* z, float* stats, int rows, float eps) {
    if (rows < 1) return -1;
    // Use one row per CTA at six rows for parallelism; reuse weights at 12 and 24.
    if (rows >= 12 && rows % 3 == 0)
        project<3><<<dim3(25, rows/3), T, 0, s>>>(x, w, z, stats, eps);
    else
        project<1><<<dim3(25, rows), T, 0, s>>>(x, w, z, stats, eps);
    return mcGetLastError();
}

extern "C" int hc_stats(mcStream_t s, const V* x, float* stats, int rows, float eps) {
    if (rows < 1) return -1;
    project<1, true><<<dim3(1, rows), T, 0, s>>>(x, nullptr, nullptr, stats, eps);
    return mcGetLastError();
}
