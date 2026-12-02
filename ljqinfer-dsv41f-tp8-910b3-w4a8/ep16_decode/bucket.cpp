#include "kernel_operator.h"
using namespace AscendC;
KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

extern "C" __global__ __aicore__ void ep_pack_kernel(
    GM_ADDR Q, GM_ADDR Ids, GM_ADDR Prob, GM_ADDR Scale, GM_ADDR Out, uint32_t T) {
  constexpr int D = 5120, S = 5184;
  TPipe pipe;
  TBuf<TPosition::VECCALC> bq, bh, bi, bp, bs;
  pipe.InitBuffer(bq, D);
  pipe.InitBuffer(bh, 64);
  pipe.InitBuffer(bi, 64);
  pipe.InitBuffer(bp, 32);
  pipe.InitBuffer(bs, 32);
  auto qv = bq.Get<int8_t>();
  auto hv = bh.Get<int32_t>();
  auto hb = bh.Get<int8_t>();
  auto iv = bi.Get<int64_t>();
  auto pv = bp.Get<int32_t>();
  auto sv = bs.Get<int32_t>();
  GlobalTensor<int8_t> gq, go;
  GlobalTensor<int64_t> gi;
  GlobalTensor<int32_t> gp, gs;
  gq.SetGlobalBuffer((__gm__ int8_t*)Q);
  go.SetGlobalBuffer((__gm__ int8_t*)Out);
  gi.SetGlobalBuffer((__gm__ int64_t*)Ids);
  gp.SetGlobalBuffer((__gm__ int32_t*)Prob);
  gs.SetGlobalBuffer((__gm__ int32_t*)Scale);
  __ubuf__ int32_t* hp = (__ubuf__ int32_t*)hv.GetPhyAddr();
  __ubuf__ int64_t* ip = (__ubuf__ int64_t*)iv.GetPhyAddr();
  __ubuf__ int32_t* pp = (__ubuf__ int32_t*)pv.GetPhyAddr();
  __ubuf__ int32_t* sp = (__ubuf__ int32_t*)sv.GetPhyAddr();
  for (uint32_t r = GetBlockIdx(); r < T; r += GetBlockNum()) {
    DataCopy(qv, gq[uint64_t(r) * D], D);
    DataCopyPad(iv, gi[uint64_t(r) * 6], DataCopyExtParams{1, 48, 0, 0, 0},
                DataCopyPadExtParams<int64_t>{false, 0, 0, 0});
    DataCopyPad(pv, gp[uint64_t(r) * 6], DataCopyExtParams{1, 24, 0, 0, 0},
                DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
    DataCopyPad(sv, gs[r], DataCopyExtParams{1, 4, 0, 0, 0},
                DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
    PipeBarrier<PIPE_ALL>();
    for (int j = 0; j < 6; ++j) hp[j] = (int32_t)ip[j];
    for (int j = 0; j < 6; ++j) hp[6 + j] = pp[j];
    hp[12] = sp[0];
    hp[13] = 0; hp[14] = 0; hp[15] = 0;
    PipeBarrier<PIPE_ALL>();
    DataCopy(go[uint64_t(r) * S], qv, D);
    DataCopy(go[uint64_t(r) * S + D], hb, 64);
    PipeBarrier<PIPE_ALL>();
  }
}

extern "C" int ep_pack(void* s, void* q, void* ids, void* prob, void* scale, void* out, uint32_t T) {
  if (!s || !q || !ids || !prob || !scale || !out || !T) return -1;
  uint32_t blk = T < 40 ? T : 40;
  ep_pack_kernel<<<blk, nullptr, s>>>((uint8_t*)q, (uint8_t*)ids, (uint8_t*)prob,
                                      (uint8_t*)scale, (uint8_t*)out, T);
  return 0;
}

// Vector-bitmask accelerated fused bucket + aligned gather!
// Vector unit filters all T2*16 int32 header slots in ~0.3us -> 48 uint64 bitmask words;
// scalar loop only visits the ~72 matching hits (ctzll) instead of 2304 iterations!
extern "C" __global__ __aicore__ void ep_bucket_gather_kernel(
    GM_ADDR Packed, GM_ADDR C, GM_ADDR I, GM_ADDR W, GM_ADDR S, GM_ADDR Y,
    int32_t base, uint32_t T2) {
  constexpr int D = 5120, STRIDE = 5184, E = 24;
  // T2_pad: multiple of 16 rows so T2_pad*16 is a multiple of 256 bytes (CompareScalar requirement)
  const uint32_t T2_pad = ((T2 + 15) / 16) * 16;
  const uint32_t H_elems = T2_pad * 16;  // <= 3072
  const uint32_t N = T2 * 6;
  const uint32_t N_align = ((N + 7) / 8) * 8;
  TPipe pipe;
  TBuf<TPosition::VECCALC> bh, bhf, bm1, bm2, bmeta, bv;
  pipe.InitBuffer(bh, 192 * 64);     // 12288B
  pipe.InitBuffer(bhf, 192 * 64);    // 12288B (float view for vector CompareScalar)
  pipe.InitBuffer(bm1, 512);         // 3072 bits = 384B -> pad 512B
  pipe.InitBuffer(bm2, 512);         // 512B
  // bmeta: hit_packed[1152]*4 + row_of[1152]*4 + inv[1152]*4 + w[1152]*4 + sc[1152]*4 + cnt[24]*8 = 23232B
  pipe.InitBuffer(bmeta, 24576);
  pipe.InitBuffer(bv, D);

  auto h = bh.Get<int32_t>();
  auto hf = bhf.Get<float>();
  auto m1 = bm1.Get<uint8_t>();
  auto m2 = bm2.Get<uint8_t>();
  auto m1_u16 = bm1.Get<uint16_t>();
  auto m2_u16 = bm2.Get<uint16_t>();
  auto meta = bmeta.Get<int32_t>();
  auto hit_p = meta;                 // [0..1151]: packed (row<<16)|(q<<8)|k
  auto row_of = meta[1152];
  auto inv = meta[2304];
  auto w = meta[3456];
  auto sc = meta[4608];
  auto cnt = meta[5760].ReinterpretCast<int64_t>();
  auto v = bv.Get<int8_t>();

  GlobalTensor<int8_t> gpack, gy;
  GlobalTensor<int32_t> gpack_i32, gi, gw, gs;
  GlobalTensor<int64_t> gc;
  gpack.SetGlobalBuffer((__gm__ int8_t*)Packed);
  gpack_i32.SetGlobalBuffer((__gm__ int32_t*)Packed);
  gy.SetGlobalBuffer((__gm__ int8_t*)Y);
  gc.SetGlobalBuffer((__gm__ int64_t*)C);
  gi.SetGlobalBuffer((__gm__ int32_t*)I);
  gw.SetGlobalBuffer((__gm__ int32_t*)W);
  gs.SetGlobalBuffer((__gm__ int32_t*)S);

  DataCopyParams cp;
  cp.blockCount = (uint16_t)T2;
  cp.blockLen = 2;
  cp.srcStride = 160;
  cp.dstStride = 0;
  DataCopy(h, gpack_i32[D / 4], cp);
  if (GetBlockIdx() == 0) {
    Duplicate(inv, -1, N_align);
  }
  PipeBarrier<PIPE_ALL>();

  // Vector filter: cast h (int32) -> hf (float32), compare base <= hf < base + 24
  Cast(hf, h, RoundMode::CAST_NONE, H_elems);
  PipeBarrier<PIPE_V>();
  CompareScalar(m1, hf, float(base), CMPMODE::GE, H_elems);
  CompareScalar(m2, hf, float(base + E), CMPMODE::LT, H_elems);
  PipeBarrier<PIPE_V>();
  And(m1_u16, m1_u16, m2_u16, (H_elems + 15) / 16);
  PipeBarrier<PIPE_ALL>();

  __ubuf__ int32_t* hp = (__ubuf__ int32_t*)h.GetPhyAddr();
  __ubuf__ uint64_t* mp = (__ubuf__ uint64_t*)m1.GetPhyAddr();
  __ubuf__ int32_t* hitp = (__ubuf__ int32_t*)hit_p.GetPhyAddr();
  __ubuf__ int32_t* rp = (__ubuf__ int32_t*)row_of.GetPhyAddr();
  __ubuf__ int32_t* ip = (__ubuf__ int32_t*)inv.GetPhyAddr();
  __ubuf__ int32_t* wp = (__ubuf__ int32_t*)w.GetPhyAddr();
  __ubuf__ int32_t* sp = (__ubuf__ int32_t*)sc.GetPhyAddr();
  __ubuf__ int64_t* cp_ub = (__ubuf__ int64_t*)cnt.GetPhyAddr();

  int32_t pos[E];
  for (int k = 0; k < E; ++k) pos[k] = 0;
  int32_t nhit = 0;
  const uint32_t nwords = (T2 + 3) >> 2;
  for (uint32_t wi = 0; wi < nwords; ++wi) {
    uint64_t mask = mp[wi] & 0x003F003F003F003FULL;
    uint32_t row_base = wi << 2;
    while (mask) {
      int bit = __builtin_ctzll(mask);
      mask &= mask - 1;
      uint32_t row = row_base + (uint32_t(bit) >> 4);
      if (row >= T2) break;
      uint32_t q = uint32_t(bit) & 15u;
      int32_t k = hp[(row << 4) + q] - base;
      hitp[nhit++] = int32_t((row << 16) | (q << 8) | uint32_t(k));
      pos[k]++;
    }
  }

  int32_t total = 0;
  const bool is_root = (GetBlockIdx() == 0);
  for (int k = 0; k < E; ++k) {
    int32_t sz = pos[k];
    if (is_root) cp_ub[k] = (int64_t)sz;
    pos[k] = total;
    total += sz;
  }

  if (is_root) {
    for (int32_t t = 0; t < nhit; ++t) {
      int32_t packed_h = hitp[t];
      uint32_t row = uint32_t(packed_h) >> 16;
      uint32_t q = (uint32_t(packed_h) >> 8) & 0xFFu;
      int32_t k = packed_h & 0xFF;
      int32_t j = pos[k]++;
      rp[j] = (int32_t)row;
      ip[row * 6 + q] = j;
      __ubuf__ int32_t* hr = hp + (row << 4);
      wp[j] = hr[6 + q];
      sp[j] = hr[12];
    }
    PipeBarrier<PIPE_ALL>();
    DataCopy(gc, cnt, E);
    DataCopy(gi, inv, N_align);
    if (total > 0) {
      uint32_t t_align = ((uint32_t(total) + 7) / 8) * 8;
      DataCopy(gw, w, t_align);
      DataCopy(gs, sc, t_align);
    }
  } else {
    for (int32_t t = 0; t < nhit; ++t) {
      int32_t packed_h = hitp[t];
      uint32_t row = uint32_t(packed_h) >> 16;
      int32_t k = packed_h & 0xFF;
      int32_t j = pos[k]++;
      rp[j] = (int32_t)row;
    }
  }
  PipeBarrier<PIPE_ALL>();

  for (uint32_t j = GetBlockIdx(); j < (uint32_t)total; j += GetBlockNum()) {
    uint32_t row = (uint32_t)rp[j];
    DataCopy(v, gpack[uint64_t(row) * STRIDE], D);
    PipeBarrier<PIPE_ALL>();
    DataCopy(gy[uint64_t(j) * D], v, D);
    PipeBarrier<PIPE_ALL>();
  }
}

extern "C" int ep_bucket_gather(
    void* stream, void* packed, void* c, void* i, void* w, void* s, void* y,
    int32_t rank, uint32_t T2) {
  if (!stream || !packed || !c || !i || !w || !s || !y || rank < 0 || rank >= 16 || !T2 || T2 > 192)
    return -1;
  ep_bucket_gather_kernel<<<40, nullptr, stream>>>(
      (uint8_t*)packed, (uint8_t*)c, (uint8_t*)i, (uint8_t*)w, (uint8_t*)s, (uint8_t*)y,
      rank * 24, T2);
  return 0;
}
