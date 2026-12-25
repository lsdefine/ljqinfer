"""C588 FP8-E4M3 block32 dense projection wrapper for original-format Decode."""
import ctypes as C
from weakref import WeakValueDictionary
from pathlib import Path
import torch

_LIB = None
_PACKED_CACHE = WeakValueDictionary()


class _PackedWeight:
    # Hold immutable source storage while its address is the cache key.
    def __init__(self, source, wp1, wp2, ws_rel, ws_row):
        self.source = source
        self.wp1, self.wp2 = wp1, wp2
        self.ws_rel, self.ws_row = ws_rel, ws_row


def _lib():
    global _LIB
    if _LIB is None:
        so = Path(__file__).resolve().parents[2] / 'build' / 'libfp8_dense.so'
        lib = C.CDLL(str(so))
        vp, ci = C.c_void_p, C.c_int
        lib.fp8_pack_x.argtypes = [vp, vp, vp, vp, ci, ci]
        lib.fp8_pack_x.restype = ci
        lib.fp8_quant_pack_w_bf16.argtypes = [vp, vp, vp, vp, vp, vp, ci, ci]
        lib.fp8_quant_pack_w_bf16.restype = ci
        lib.fp8_gemm_auto.argtypes = [vp, vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci]
        lib.fp8_gemm_auto.restype = ci
        _LIB = lib
    return _LIB


def pack_weight(w):
    """Quantize & pack a (N, K) BF16 weight to C588 FP8-E4M3 block32 (cached)."""
    if w.dtype != torch.bfloat16 or w.ndim != 2 or not w.is_contiguous():
        raise ValueError(f'FP8Dense expects contiguous 2D bfloat16 weight, got {w.dtype} {tuple(w.shape)}')
    n, k = int(w.shape[0]), int(w.shape[1])
    if n <= 0 or k <= 0 or (k % 16):
        raise ValueError(f'FP8Dense requires N>0 and K%16==0, got ({n}, {k})')
    key = (w.device.index, int(w.data_ptr()), n, k)
    hit = _PACKED_CACHE.get(key)
    if hit is not None:
        return hit
    dev = w.device
    n_pad = (n + 31) & ~31
    k_pad = (k + 63) & ~63
    if n_pad != n or k_pad != k:
        w_src = torch.zeros((n_pad, k_pad), dtype=torch.bfloat16, device=dev)
        w_src[:n, :k].copy_(w)
    else:
        w_src = w
    wp1 = torch.empty((n_pad * k_pad,), dtype=torch.uint8, device=dev)
    wp2 = torch.empty((n_pad * k_pad,), dtype=torch.uint8, device=dev)
    ws_rel = torch.empty(((n_pad // 16) * (k_pad // 32) * 16,), dtype=torch.uint32, device=dev)
    ws_row = torch.empty((n_pad,), dtype=torch.float32, device=dev)
    st = int(torch.cuda.current_stream(dev).cuda_stream)
    rc = _lib().fp8_quant_pack_w_bf16(
        st, w_src.data_ptr(), wp1.data_ptr(), wp2.data_ptr(),
        ws_rel.data_ptr(), ws_row.data_ptr(), n_pad, k_pad,
    )
    if rc != 0:
        raise RuntimeError(f'fp8_quant_pack_w_bf16 failed: {rc}')
    packed = _PackedWeight(w, wp1, wp2, ws_rel, ws_row)
    _PACKED_CACHE[key] = packed
    return packed


def can_use(w):
    return (
        w is not None
        and w.dtype == torch.bfloat16
        and w.ndim == 2
        and w.is_contiguous()
        and w.shape[0] > 0
        and w.shape[1] > 0
        and (w.shape[1] % 16 == 0)
    )


class FP8Dense:
    """Drop-in decode linear projection backed by libfp8_dense.so."""

    def __init__(self, xp, xs, weight, out, part, src_bf16=None):
        n, k = int(weight.shape[0]), int(weight.shape[1])
        m = int(out.shape[0])
        if src_bf16 is not None and (src_bf16.shape != (m, k) or src_bf16.dtype != torch.bfloat16):
            raise ValueError(f'FP8Dense src_bf16 mismatch: {tuple(src_bf16.shape)} vs ({m}, {k}) bf16')
        if out.dtype not in (torch.bfloat16, torch.float32) or out.shape != (m, n):
            raise ValueError(f'FP8Dense out mismatch: {out.dtype} {tuple(out.shape)} vs ({m}, {n})')
        mt = (m + 15) // 16
        k_pad = (k + 63) & ~63
        need_xp = (k_pad // 32) * mt * 64 * 16
        if xp.numel() * xp.element_size() < need_xp:
            raise ValueError(f'FP8Dense xp too small: {xp.numel() * xp.element_size()} < {need_xp}')
        self._lib = _lib()
        self.xp = xp
        self.xs = xs
        self.out = out
        self.part = part
        self.src_bf16 = src_bf16
        self.m = m
        self.n = n
        self.k = k
        self.out_f32 = 1 if out.dtype == torch.float32 else 0
        self.dev = out.device
        self._packed = pack_weight(weight)
        self._xp_p = int(xp.data_ptr())
        self._xs_p = int(xs.data_ptr())
        self._src_p = int(src_bf16.data_ptr()) if src_bf16 is not None else 0
        self._wp1_p = int(self._packed.wp1.data_ptr())
        self._wp2_p = int(self._packed.wp2.data_ptr())
        self._ws_rel_p = int(self._packed.ws_rel.data_ptr())
        self._ws_row_p = int(self._packed.ws_row.data_ptr())
        self._part_p = int(part.data_ptr())
        self._out_p = int(out.data_ptr())

    def close(self):
        # Other plans may still own the same packed weight.
        self.__dict__.clear()

    def __call__(self):
        st = int(torch.cuda.current_stream(self.dev).cuda_stream)
        if self._src_p:
            rc = self._lib.fp8_pack_x(st, self._src_p, self._xp_p, self._xs_p, self.m, self.k)
            if rc != 0:
                raise RuntimeError(f'fp8_pack_x failed: {rc}')
        rc = self._lib.fp8_gemm_auto(
            st, self._xp_p, self._xs_p,
            self._wp1_p, self._wp2_p, self._ws_rel_p, self._ws_row_p,
            self._part_p, self._out_p,
            self.m, self.n, self.k, self.out_f32,
        )
        if rc != 0:
            raise RuntimeError(f'fp8_gemm_auto failed: {rc}')
        return self.out
