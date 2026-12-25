// v4.1 fused sparse latent attention (prefill).  Ported from the v4 paged
// tensor-core kernel: 1 block = 1 token, 8 warps, TILE=32 keys staged in
// shared, V == K (latent MLA), online softmax with a sink denominator.
// v4.1 differences: flat or split paged bank, explicit `bad` mask instead of
// id<0, prefill only (T >> SM count, so no split-K), fp32 softmax.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>

#define DIM 512
#define NWARP 8
#define TILE 32
#define LDK (DIM + 8)
#define LDP (TILE + 8)

typedef __nv_bfloat16 bf16;

__device__ __forceinline__ void mma16816(float* d, const unsigned* a,
                                         const unsigned* b, const float* c) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
        "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

__device__ __forceinline__ unsigned pk(const bf16* p) {
  return *(const unsigned*)p;  // two contiguous bf16
}

__global__ __launch_bounds__(NWARP * 32) void sparse_attn_flat_kernel(
    const bf16* __restrict__ q, const bf16* __restrict__ bank,
    const int64_t* __restrict__ idxs, const bool* __restrict__ bad,
    const float* __restrict__ sink, bf16* __restrict__ out, int K, float scale,
    int nhead, const bf16* pages, const int64_t* table, int rpp, int window) {
  extern __shared__ __align__(16) char smem[];
  bf16* buffers = (bf16*)smem;                  // [2][TILE][LDK]
  bf16* ps = buffers + 2 * TILE * LDK;              // [8][LDP]
  float* spart = (float*)(ps + 8 * LDP);    // [2][8][TILE]
  float* sh_corr = spart + 2 * 8 * TILE;    // [8]
  float* sh_m = sh_corr + 8;                // [8]
  float* sh_l = sh_m + 8;                   // [8]

  const int token = blockIdx.x;
  const int tid = threadIdx.x;
  const int w = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;   // 0..7  -> head
  const int tig = lane & 3;    // 0..3

  const int kg = w >> 2;             // contraction half (0/1)
  const int keybase = (w & 3) * 8;   // this warp's 8 keys for QK^T
  const int dimbase = w * 64;        // this warp's 64 dims for PV

  unsigned qa[16][2];
  {
    const bf16* qp = q + ((size_t)token * nhead + gid) * DIM + kg * 256;
    const bool live = (gid < nhead);
#pragma unroll
    for (int ks = 0; ks < 16; ++ks) {
      qa[ks][0] = live ? pk(qp + ks * 16 + tig * 2) : 0u;
      qa[ks][1] = live ? pk(qp + ks * 16 + tig * 2 + 8) : 0u;
    }
  }

  float acc[8][4];
#pragma unroll
  for (int t = 0; t < 8; ++t)
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[t][j] = 0.f;
  if (tid < 8) { sh_m[tid] = -INFINITY; sh_l[tid] = 0.f; }

  const int64_t* myidx = idxs + (size_t)token * K;
  const bool* mybad = bad + (size_t)token * K;

  // Stage the next 32 winners while computing this tile. All warps
  // resolve the same 32 ids, each warp copies four full rows.
  auto stage = [&](int kb, int page) {
    const int k = kb + lane;
    const bool live = !mybad[k];  // K is a multiple of TILE
    int row = live ? (int)myidx[k] : 0;
    const bool paged = pages && k >= window && live;
    if (paged) row = (int)table[row / rpp] * rpp + row % rpp;
    unsigned mask = __ballot_sync(0xffffffff, live);
    unsigned remote = __ballot_sync(0xffffffff, paged);
#pragma unroll
    for (int slot = w; slot < TILE; slot += NWARP) {
      int ix = __shfl_sync(0xffffffff, row, slot);
      const bf16* src = ((remote >> slot) & 1 ? pages : bank) + (size_t)ix * DIM;
      bf16* dst = buffers + (page * TILE + slot) * LDK;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        int off = j * 256 + lane * 8;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::
          "r"((unsigned)__cvta_generic_to_shared(dst + off)), "l"(src + off),
          "r"(int((mask >> slot) & 1) * 16) : "memory");
      }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    return mask;
  };
  unsigned next = K ? stage(0, 0) : 0;
  for (int kb = 0; kb < K; kb += TILE) {
    int page = (kb / TILE) & 1;
    bf16* kvs = buffers + page * TILE * LDK;
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();  // also retire all readers of the previous page
    unsigned mask = next;
    if (kb + TILE < K) next = stage(kb + TILE, page ^ 1);
    if (!mask) continue;

    // ---- QK^T : 16(head) x 8(key) x 256(dim half) ----
    {
      float c[4] = {0.f, 0.f, 0.f, 0.f};
      const bf16* kp = kvs + (keybase + gid) * LDK + kg * 256;
#pragma unroll
      for (int ks = 0; ks < 16; ++ks) {
        unsigned a[4] = {qa[ks][0], 0u, qa[ks][1], 0u};
        unsigned b[2];
        b[0] = pk(kp + ks * 16 + tig * 2);
        b[1] = pk(kp + ks * 16 + tig * 2 + 8);
        mma16816(c, a, b, c);
      }
      spart[(kg * 8 + gid) * TILE + keybase + tig * 2] = c[0];
      spart[(kg * 8 + gid) * TILE + keybase + tig * 2 + 1] = c[1];
    }
    __syncthreads();

    // ---- online softmax: warp w owns head w, lane = key slot ----
    if (w < 8) {
      float s = -INFINITY;
      if ((mask >> lane) & 1)
        s = (spart[w * TILE + lane] + spart[(8 + w) * TILE + lane]) * scale;
      float mx = s;
#pragma unroll
      for (int o = 16; o; o >>= 1)
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
      const float mold = sh_m[w];
      const float mnew = fmaxf(mold, mx);
      const float corr = (mold == -INFINITY) ? 0.f : __expf(mold - mnew);
      float p = (s == -INFINITY) ? 0.f : __expf(s - mnew);
      float sum = p;
#pragma unroll
      for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, o);
      ps[w * LDP + lane] = __float2bfloat16(p);
      if (lane == 0) {
        sh_corr[w] = corr;
        sh_m[w] = mnew;
        sh_l[w] = sh_l[w] * corr + sum;
      }
    }
    __syncthreads();

    {
      const float corr = sh_corr[gid];
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        acc[t][0] *= corr;
        acc[t][1] *= corr;
      }
    }

    // ldmatrix transposes four 8x8 blocks into two adjacent B fragments.
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      unsigned a[4] = {pk(ps + gid * LDP + ks * 16 + tig * 2), 0u,
                       pk(ps + gid * LDP + ks * 16 + 8 + tig * 2), 0u};
#pragma unroll
      for (int t = 0; t < 8; t += 2) {
        unsigned b[4];
        auto vp = kvs + (ks * 16 + (lane & 15)) * LDK + dimbase + t * 8 + (lane >> 4) * 8;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
          : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3])
          : "r"((unsigned)__cvta_generic_to_shared(vp)));
        mma16816(acc[t], a, b, acc[t]);
        mma16816(acc[t+1], a, b+2, acc[t+1]);
      }
    }
  }

  __syncthreads();
  if (gid < nhead) {
    const float l = sh_l[gid] + __expf(sink[gid] - sh_m[gid]);
    const float inv = 1.f / l;
    bf16* op = out + ((size_t)token * nhead + gid) * DIM;
#pragma unroll
    for (int t = 0; t < 8; ++t) {
      const int d = dimbase + t * 8 + tig * 2;
      op[d] = __float2bfloat16(acc[t][0] * inv);
      op[d + 1] = __float2bfloat16(acc[t][1] * inv);
    }
  }
}

void sparse_attn_impl(at::Tensor q, at::Tensor bank, at::Tensor idxs,
                      at::Tensor bad, at::Tensor sink, at::Tensor out,
                      double scale, at::Tensor pages, at::Tensor table, int window) {
  if (pages.defined()) {
    TORCH_CHECK(pages.dim() == 3 && pages.size(2) == DIM && pages.size(1) > 0 &&
                pages.is_contiguous() && pages.scalar_type() == at::kBFloat16 &&
                table.dim() == 1 && table.scalar_type() == at::kLong && table.is_contiguous() &&
                pages.device() == q.device() && table.device() == q.device() &&
                window > 0 && window <= idxs.size(-1), "invalid KV pages");
  }
  const int h = q.size(1), K = idxs.size(-1), T = q.size(0);
  TORCH_CHECK(q.size(2) == DIM && bank.size(1) == DIM, "latent dim must be 512");
  TORCH_CHECK(h <= 8, "at most 8 heads per rank");
  TORCH_CHECK(q.scalar_type() == at::kBFloat16 &&
                  bank.scalar_type() == at::kBFloat16 &&
                  out.scalar_type() == at::kBFloat16,
              "q/bank/out must be bf16");
  TORCH_CHECK(idxs.scalar_type() == at::kLong && bad.scalar_type() == at::kBool,
              "idxs int64 / bad bool");
  TORCH_CHECK(K % TILE == 0, "K must be a multiple of 32");
  TORCH_CHECK(out.size(0) == T && idxs.size(0) == T && bad.size(0) == T,
              "token count mismatch");
  size_t sm = 2 * TILE * LDK * sizeof(bf16) + (size_t)8 * LDP * 2 +
              (2 * 8 * TILE + 24) * 4;
  auto st = at::cuda::getCurrentCUDAStream();
  C10_CUDA_CHECK(cudaFuncSetAttribute(sparse_attn_flat_kernel,
                       cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm));
  sparse_attn_flat_kernel<<<T, NWARP * 32, sm, st>>>(
      (const bf16*)q.data_ptr(), (const bf16*)bank.data_ptr(),
      (const int64_t*)idxs.data_ptr(), (const bool*)bad.data_ptr(),
      (const float*)sink.data_ptr(), (bf16*)out.data_ptr(), K, (float)scale, h,
      pages.defined() ? (const bf16*)pages.data_ptr() : nullptr,
      table.defined() ? table.data_ptr<int64_t>() : nullptr,
      pages.defined() ? pages.size(1) : 0, window);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void sparse_attn_flat(at::Tensor q, at::Tensor bank, at::Tensor idxs,
                      at::Tensor bad, at::Tensor sink, at::Tensor out, double scale) {
  sparse_attn_impl(q, bank, idxs, bad, sink, out, scale, {}, {}, 0);
}

#ifndef DSV41_NO_PYBIND
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("sparse_attn_paged", &sparse_attn_impl,
        pybind11::call_guard<pybind11::gil_scoped_release>());
  m.def("sparse_attn_flat", &sparse_attn_flat, "fused sparse latent attention",
        pybind11::call_guard<pybind11::gil_scoped_release>());
}
#endif
