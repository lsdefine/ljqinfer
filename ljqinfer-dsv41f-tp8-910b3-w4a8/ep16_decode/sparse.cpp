#include "kernel_operator.h"
using namespace AscendC;
KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

// Original layout (kept for compatibility with any standalone test) +
// TP-first shared-fused layout: writes directly to (8, 2, shard, 5120) FP32 where
// shard = pad / 8, and for lane == here initializes FP32 acc from Shared[tok, 5120].
extern "C" __global__ __aicore__ void ep_sparse_tp_kernel(
    GM_ADDR Z, GM_ADDR I, GM_ADDR S, GM_ADDR O,
    uint32_t t, uint32_t pad, uint32_t here, uint32_t has_shared) {
  constexpr int D = 5120;
  const uint32_t shard = pad >> 3;
  const uint32_t total = pad << 1;
  TPipe pipe;
  TBuf<TPosition::VECCALC> bi, bx, bf, bb, ba;
  pipe.InitBuffer(bi, 64);
  pipe.InitBuffer(bx, D * 2);
  pipe.InitBuffer(bf, D * 4);
  pipe.InitBuffer(bb, D * 2);
  pipe.InitBuffer(ba, D * 4);
  auto idx = bi.Get<int32_t>();
  auto v = bx.Get<half>();
  auto f = bf.Get<float>();
  auto b = bb.Get<bfloat16_t>();
  auto acc = ba.Get<float>();
  GlobalTensor<half> z;
  GlobalTensor<int32_t> inv;
  GlobalTensor<float> sh, o;
  z.SetGlobalBuffer((__gm__ half*)Z);
  inv.SetGlobalBuffer((__gm__ int32_t*)I);
  if (has_shared) sh.SetGlobalBuffer((__gm__ float*)S);
  o.SetGlobalBuffer((__gm__ float*)O);
  __ubuf__ int32_t* ip = (__ubuf__ int32_t*)idx.GetPhyAddr();

  for (uint32_t r = GetBlockIdx(); r < total; r += GetBlockNum()) {
    uint32_t lane = (r < pad) ? 0u : 1u;
    uint32_t tok = lane ? (r - pad) : r;
    uint32_t s_idx = tok / shard;
    uint32_t off = tok - s_idx * shard;
    uint32_t dst_row = ((s_idx << 1) + lane) * shard + off;
    if (tok < t) {
      uint32_t src_row = lane * t + tok;
      DataCopyPad(idx, inv[uint64_t(src_row) * 6], DataCopyExtParams{1, 24, 0, 0, 0},
                  DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
      if (has_shared && lane == here) {
        DataCopy(acc, sh[uint64_t(tok) * D], D);
      } else {
        Duplicate(acc, 0.0f, D);
      }
      PipeBarrier<PIPE_ALL>();
      for (int j = 0; j < 6; ++j) {
        int k = ip[j];
        if (k < 0) continue;
        DataCopy(v, z[uint64_t(k) * D], D);
        PipeBarrier<PIPE_ALL>();
        Cast(f, v, RoundMode::CAST_NONE, D);
        PipeBarrier<PIPE_V>();
        Cast(b, f, RoundMode::CAST_RINT, D);
        PipeBarrier<PIPE_V>();
        Cast(f, b, RoundMode::CAST_NONE, D);
        PipeBarrier<PIPE_V>();
        Add(acc, acc, f, D);
        PipeBarrier<PIPE_ALL>();
      }
    } else {
      Duplicate(acc, 0.0f, D);
      PipeBarrier<PIPE_ALL>();
    }
    DataCopy(o[uint64_t(dst_row) * D], acc, D);
    PipeBarrier<PIPE_ALL>();
  }
}

extern "C" int ep_sparse_tp(
    void* s, void* z, void* i, void* sh, void* o,
    uint32_t t, uint32_t pad, uint32_t here) {
  if (!s || !z || !i || !o || !t || !pad || (pad & 7) || t > pad || here > 1) return -1;
  uint32_t total = pad << 1;
  uint32_t blk = total < 40 ? total : 40;
  ep_sparse_tp_kernel<<<blk, nullptr, s>>>(
      (uint8_t*)z, (uint8_t*)i, (uint8_t*)sh, (uint8_t*)o,
      t, pad, here, sh ? 1u : 0u);
  return 0;
}
