// Fused FP4 grouped GEMM for the TP8 MoE workspace (V4 kernel shape, V4.1 banks).
// B operand is consumed straight from the packed FP4 bank: no BF16 materialisation,
// so the per layer 3.4 GB expand-and-reload round trip disappears.
// Dequantisation uses the same [256][16] LUT the unpack kernel uses, so the
// numerics are bit identical to the unpacked path by construction.
// Tiles are built on device from the routing counts: fixed grid, capture safe.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <mma.h>

#define TILE_THREADS 512

__global__ void fp4_build_tiles_kernel(const int64_t* __restrict__ counts,
                                       const int64_t* __restrict__ offsets,
                                       int* __restrict__ te, int* __restrict__ tr0,
                                       int* __restrict__ trn, int E, int maxT) {
  __shared__ int sh[TILE_THREADS];
  const int t = threadIdx.x;
  for (int i = t; i < maxT; i += TILE_THREADS) te[i] = -1;
  const int n = (t < E) ? (int)((counts[t] + 15) / 16) : 0;
  sh[t] = n;
  __syncthreads();
  for (int off = 1; off < TILE_THREADS; off <<= 1) {
    int v = (t >= off) ? sh[t - off] : 0;
    __syncthreads();
    sh[t] += v;
    __syncthreads();
  }
  const int start = sh[t] - n;
  if (t < E && n > 0) {
    const int r0 = (int)offsets[t], c = (int)counts[t];
    for (int i = 0; i < n; ++i) {
      const int idx = start + i;
      if (idx >= maxT) break;
      te[idx] = t;
      tr0[idx] = r0 + i * 16;
      trn[idx] = min(16, c - i * 16);
    }
  }
}

// One warp owns 16 rows x 8 columns. Keep the reduction in K order,
// decoding packed weights directly into MMA registers (no shared B tile).
using BF = __nv_bfloat16;
__device__ __forceinline__ unsigned pair_bits(const BF* row, unsigned byte) {
  return unsigned(__bfloat16_as_ushort(row[byte & 15])) |
        (unsigned(__bfloat16_as_ushort(row[byte >> 4])) << 16);
}

__global__ void fp4_warp_gemm(
    const BF* __restrict__ x, const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ s, const BF* __restrict__ lut,
    const int* __restrict__ tile_e, const int* __restrict__ tile_r0,
    const int* __restrict__ tile_rn, BF* __restrict__ out, int N, int K) {
  const int t = blockIdx.y, e = tile_e[t];
  if (e < 0) return;
  const int tid = threadIdx.x, group = (tid & 31) / 4, lane = tid & 3;
  const int col = blockIdx.x * 64 + (tid / 32) * 8;
  const size_t offset = (size_t(e) * N + col + group) * K;
  w += offset / 2;
  s += offset / 32;
  __shared__ __align__(16) BF table[4096];
  for (int i = tid; i < 512; i += 256)
    reinterpret_cast<uint4*>(table)[i] = reinterpret_cast<const uint4*>(lut)[i];
  __syncthreads();
  {
    const int r = tile_r0[t], live = tile_rn[t];
    const unsigned* a = reinterpret_cast<const unsigned*>(x + size_t(r) * K);
    float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    #pragma unroll 2
    for (int k = 0; k < K; k += 32) {
      const BF* row = table + 16 * s[k / 32];
      #pragma unroll
      for (int j = 0; j < 32; j += 16) {
        const int i = (k + j) / 2 + lane;
        const int p = group * (K / 2) + i, q = p + 4 * K;
        unsigned a0 = group < live ? a[p] : 0;
        unsigned a1 = group + 8 < live ? a[q] : 0;
        unsigned a2 = group < live ? a[p + 4] : 0;
        unsigned a3 = group + 8 < live ? a[q + 4] : 0;
        unsigned b0 = pair_bits(row, w[i]), b1 = pair_bits(row, w[i + 4]);
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
      }
    }
    if (group < live)
      *reinterpret_cast<__nv_bfloat162*>(out + size_t(r + group) * N + col + 2 * lane) = __floats2bfloat162_rn(c0, c1);
    if (group + 8 < live)
      *reinterpret_cast<__nv_bfloat162*>(out + size_t(r + group + 8) * N + col + 2 * lane) = __floats2bfloat162_rn(c2, c3);
  }
}

// x [rows, K] BF16 gathered in routed order; w [E, N, K/2]; s [E, N, K/32];
// lut [256, 16] BF16; counts/offsets [E] int64 on device; tile_* [maxT] int32
// scratch; out [rows, N] BF16. Shapes are static: the grid never depends on data.
void fp4_grouped_gemm_device(torch::Tensor x, torch::Tensor w, torch::Tensor s,
                             torch::Tensor lut, torch::Tensor counts,
                             torch::Tensor offsets, torch::Tensor tile_e,
                             torch::Tensor tile_r0, torch::Tensor tile_rn,
                             torch::Tensor out) {
  at::cuda::CUDAGuard guard(x.device());
  const int64_t K = x.size(1), E = w.size(0), N = w.numel() / (E * (K / 2));
  TORCH_CHECK(x.dtype() == torch::kBFloat16 && out.dtype() == torch::kBFloat16,
              "fp4 grouped gemm: BF16 activations");
  TORCH_CHECK(lut.dtype() == torch::kBFloat16 && lut.numel() == 256 * 16, "fp4 lut");
  TORCH_CHECK(N % 64 == 0 && K % 8 == 0 && K % 32 == 0, "fp4 grouped gemm: N%64, K%32");
  TORCH_CHECK(out.size(0) == x.size(0) && out.size(1) == N, "fp4 grouped gemm: out shape");
  TORCH_CHECK(counts.numel() >= E && offsets.numel() >= E, "fp4 grouped gemm: routing");
  TORCH_CHECK(counts.dtype() == torch::kInt64 && offsets.dtype() == torch::kInt64,
              "fp4 grouped gemm: int64 routing");
  TORCH_CHECK(tile_e.dtype() == torch::kInt32 && tile_e.numel() == tile_r0.numel() &&
                  tile_e.numel() == tile_rn.numel(), "fp4 grouped gemm: tiles");
  TORCH_CHECK(E <= TILE_THREADS, "fp4 grouped gemm: expert count above scan width");
  const int maxT = E + x.size(0) / 16;
  TORCH_CHECK(tile_e.numel() >= maxT, "fp4 tile capacity");
  auto stream = at::cuda::getCurrentCUDAStream();
  fp4_build_tiles_kernel<<<1, TILE_THREADS, 0, stream>>>(
      counts.data_ptr<int64_t>(), offsets.data_ptr<int64_t>(), tile_e.data_ptr<int>(),
      tile_r0.data_ptr<int>(), tile_rn.data_ptr<int>(), (int)E, maxT);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  dim3 grid((unsigned)(N / 64), (unsigned)maxT);
  fp4_warp_gemm<<<grid, 256, 0, stream>>>(
      (const __nv_bfloat16*)x.data_ptr(),
      reinterpret_cast<const uint8_t*>(w.data_ptr()),
      reinterpret_cast<const uint8_t*>(s.data_ptr()),
      (const __nv_bfloat16*)lut.data_ptr(),
      tile_e.data_ptr<int>(), tile_r0.data_ptr<int>(), tile_rn.data_ptr<int>(),
      (__nv_bfloat16*)out.data_ptr(), (int)N, (int)K);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fp4_grouped_gemm_device", &fp4_grouped_gemm_device,
        "FP4 grouped GEMM consuming packed banks directly (SM80)");
}
