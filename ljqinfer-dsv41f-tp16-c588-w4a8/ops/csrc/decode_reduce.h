#pragma once
#include <mcr/mc_runtime.h>

// Match the original 128,64,...,1 tree. Only wave zero reads other
// waves' partials; slot zero is never a source after the first barrier.
template<bool Max = false>
__device__ __forceinline__ float decode_reduce256(float x, float* sh) {
    int t = threadIdx.x;
    sh[t] = x;
    __syncthreads();
    if (t < 64) {
        auto combine = [](float a, float b) { return Max ? fmaxf(a,b) : a+b; };
        x = combine(combine(x, sh[t+128]), combine(sh[t+64], sh[t+192]));
        for (int d = 32; d; d >>= 1) x = combine(x, __shfl_down_sync(~0ULL, x, d, 64));
        if (!t) sh[0] = x;
    }
    __syncthreads();
    return sh[0];
}
