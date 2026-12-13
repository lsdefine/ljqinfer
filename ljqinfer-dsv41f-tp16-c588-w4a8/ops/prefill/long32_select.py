"""Finite FP32 ordering: score desc, ID asc. Current-stream, no shared scratch."""
import ctypes as C
import torch
from ops.native_lib import library

MAX_KEYS = 2097152  # supports up to 2M+ keys (1M ratio=1 or 2M ratio=2)
ELEMENTS = 8 * 1024 * 1024  # 32 MiB fallback FP32 score tiles
ORD_SCORE_BYTES = 160 * 1024 * 1024  # 160 MiB uint32 score tile buffer (e.g. 64 rows x 505K = 129 MiB)


def ptr(t): return C.c_void_p(t.data_ptr())
def stream(t): return C.c_void_p(torch.cuda.current_stream(t.device).cuda_stream)


def exact512(z, limit, out):
    m, n = z.shape
    if (z.ndim != 2 or z.dtype != torch.float32 or not z.is_contiguous()
            or limit.shape != (m,) or limit.dtype != torch.int64 or not limit.is_contiguous()
            or out.shape != (m, 512) or out.dtype != torch.int64 or not out.is_contiguous()
            or z.device != limit.device or z.device != out.device or m < 1 or n < 1):
        raise ValueError('exact512 geometry/dtype/layout')
    if not torch.isfinite(z).all():
        raise ValueError('exact512 requires finite scores')
    nr = (n + 1023) // 1024
    need = m * (nr + (nr + 1) // 2) * 512 * 8 if nr > 1 else 0
    scratch = torch.empty(need, device=z.device, dtype=torch.uint8) if need else None
    launch = library('liblong32select.so').stable512_tiles
    launch.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p, C.c_int, C.c_int, C.c_void_p]
    launch.restype = C.c_int
    rc = launch(ptr(z), ptr(out), ptr(limit), ptr(scratch) if scratch is not None else C.c_void_p(0),
                m, n, stream(z))
    if rc:
        raise RuntimeError(f'stable512_tiles failed: {rc}')
    return out


def index_score(q, weight, keys, z):
    m, h, d = q.shape
    if (q.dtype != torch.bfloat16 or keys.dtype != torch.bfloat16 or weight.dtype != torch.float32
            or z.dtype != torch.float32 or q.ndim != 3 or h != 2 or d != 128 or keys.ndim != 2
            or keys.shape[1] != d or weight.shape != (m, 2) or z.shape != (m, len(keys))
            or not (q.is_contiguous() and keys.is_contiguous() and weight.is_contiguous() and z.is_contiguous())):
        raise ValueError('index_score geometry/dtype/layout')
    fn = library('libidx7.so').index2
    fn.argtypes = [C.c_void_p] * 4 + [C.c_int] * 3 + [C.c_void_p]
    fn.restype = C.c_int
    rc = fn(ptr(q), ptr(keys), ptr(weight), ptr(z), 2 * m, len(keys), d, stream(q))
    if rc:
        raise RuntimeError(f'index2 failed: {rc}')
    return z


def index32_ord(q32, weight32, keys, out_ord):
    m, h, d = q32.shape
    n = keys.shape[0]
    stride = out_ord.shape[1]
    if (q32.dtype != torch.bfloat16 or keys.dtype != torch.bfloat16 or weight32.dtype != torch.float32
            or out_ord.dtype != torch.int32 or q32.ndim != 3 or h != 32 or d != 128 or keys.ndim != 2
            or keys.shape[1] != d or weight32.shape != (m, 32) or out_ord.shape[0] != m
            or stride < n or (stride & 3)
            or not (q32.is_contiguous() and keys.is_contiguous() and weight32.is_contiguous() and out_ord.is_contiguous())):
        raise ValueError('index32_ord geometry/dtype/layout')
    fn = library('libidx7.so').index32_ord
    fn.argtypes = [C.c_void_p] * 4 + [C.c_int] * 4 + [C.c_void_p]
    fn.restype = C.c_int
    rc = fn(ptr(q32), ptr(keys), ptr(weight32), ptr(out_ord), m, n, stride, d, stream(q32))
    if rc:
        raise RuntimeError(f'index32_ord failed: {rc}')
    return out_ord


def radix512_ord(scores_ord, limit, out, n):
    m, stride = scores_ord.shape
    if (scores_ord.ndim != 2 or scores_ord.dtype != torch.int32 or not scores_ord.is_contiguous()
            or limit.shape != (m,) or limit.dtype != torch.int64 or not limit.is_contiguous()
            or out.shape != (m, 512) or out.dtype != torch.int64 or not out.is_contiguous()
            or stride < n or (stride & 3) or m < 1 or n < 1):
        raise ValueError('radix512_ord geometry/dtype/layout')
    # Ordered contiguous stripes retain logical ID order on ties during merge.
    parts = 8 if n >= 131072 else 1
    scratch = scores_ord.new_empty(m, parts, 1024) if parts > 1 else None
    fn = library('libmma.so').split_top512
    fn.argtypes = [C.c_void_p] * 8 + [C.c_int] * 8
    limit = limit.clamp(0, n)
    rc = fn(stream(scores_ord), ptr(scores_ord), ptr(out), None, None,
            ptr(scratch) if scratch is not None else None, None, ptr(limit),
            m, 0, 0, 0, 1, stride, 0, parts)
    if rc:
        raise RuntimeError(f'radix512_ord failed: {rc}')
    return out


def _select_local_32h(q32, w32, keys, lim, out, *, ratio, base_start):
    per = q32.shape[0]
    n = keys.shape[0]
    max_w = n if base_start is None else min(n, max(1, (base_start + per) // ratio))
    max_stride = (max_w + 3) & ~3
    tile = max(8, min(per, ORD_SCORE_BYTES // max(4, max_stride * 4)))
    tile = min(per, max(1, (tile // 8) * 8) if tile >= 8 else tile)
    score_buf = torch.empty((tile, max_stride), device=q32.device, dtype=torch.int32)
    for i in range(0, per, tile):
        cnt = min(tile, per - i)
        w = n if base_start is None else min(n, max(1, (base_start + i + cnt) // ratio))
        stride = (w + 3) & ~3
        view = score_buf[:cnt, :stride]
        if not view.is_contiguous():
            view = score_buf.view(-1)[:cnt * stride].view(cnt, stride)
        index32_ord(q32[i:i + cnt], w32[i:i + cnt], keys[:w], view)
        radix512_ord(view, lim[i:i + cnt], out[i:i + cnt], w)
    return out


def _select_legacy(q, weight, keys, lim, out, *, parallel, ratio, start):
    m = len(q)
    n = len(keys)
    w_fp32 = weight.float().contiguous()
    world = parallel.world if parallel is not None else 1
    for i in range(0, m, max(1, min(m, ELEMENTS // max(1, n)))):
        end = min(m, i + max(1, min(m, ELEMENTS // max(1, n))))
        width = n if start is None else min(n, max(1, (start + end) // ratio))
        score = index_score(q[i:end], w_fp32[i:end], keys[:width],
                            torch.empty((end - i, width), device=q.device, dtype=torch.float32))
        if world > 1:
            parallel.sum(score)
        exact512(score, lim[i:end], out[i:end])
    return out


def select_index(q, weight, keys, limit, out, *, parallel, ratio, start):
    m, h, d = q.shape
    n = len(keys)
    if n > MAX_KEYS:
        raise RuntimeError(f'index keys {n} exceed limit {MAX_KEYS}')
    lim = (limit if isinstance(limit, torch.Tensor)
           else torch.full((m,), int(limit), device=q.device, dtype=torch.int64))
    lim = lim.to(device=q.device, dtype=torch.int64).contiguous()
    if out is None:
        out = torch.empty((m, 512), device=q.device, dtype=torch.int64)
    if m == 0:
        return out
    if n == 0:
        out.fill_(-1)
        return out

    world = parallel.world if parallel is not None else 1

    # Fast path 1: 32-head local (single rank or already 32 heads)
    if world == 1 and h == 32 and d == 128:
        return _select_local_32h(q.contiguous(), weight.float().contiguous(), keys.contiguous(),
                                 lim, out, ratio=ratio, base_start=start)

    # Fast path 2: TP16 (or TP8/TP4/TP2) Exchange Q+W -> local 32-head MMA + Radix512 -> AllGather IDs
    # Communicate queries and selected IDs instead of the dense score matrix.
    if world > 1 and h * world == 32 and d == 128 and hasattr(parallel, 'all_to_all'):
        m_even = ((m + world - 1) // world) * world
        if m_even != m:
            # Dummy rows have empty prefixes; avoid a dense all-reduce for the tail.
            pad = torch.nn.functional.pad
            q = pad(q, (0, 0, 0, 0, 0, m_even - m))
            weight = pad(weight, (0, 0, 0, m_even - m))
            lim = pad(lim, (0, m_even - m))
        per = m_even // world
        q_send = q[:m_even].view(world, per, h, d).contiguous()
        lo = parallel.rank * per
        # MCCL's tiny peer exchanges can fail during cached suffix prefill.
        # Gather the small buffers in source-rank order and take this rank's rows.
        if m_even <= 256:
            all_q = q.new_empty(world, m_even, h, d)
            parallel.logits(q_send, out=all_q)
            q_recv = all_q[:, lo:lo + per]
        else:
            q_recv = torch.empty_like(q_send)
            parallel.all_to_all(q_send, out=q_recv)
        q32 = q_recv.permute(1, 0, 2, 3).reshape(per, 32, d).contiguous()

        w_send = weight.float().contiguous()
        all_w = w_send.new_empty(world, m_even, h)
        parallel.logits(w_send, out=all_w)
        w32 = all_w[:, lo:lo + per].transpose(0, 1).reshape(per, 32).contiguous()

        base_start = None if start is None else (start + lo)
        local_out = torch.empty((per, 512), device=q.device, dtype=torch.int64)
        _select_local_32h(q32, w32, keys.contiguous(), lim[lo:lo + per], local_out,
                          ratio=ratio, base_start=base_start)
        gathered = out if m_even == m else out.new_empty(m_even, 512)
        parallel.logits(local_out, out=gathered)
        if m_even != m:
            out.copy_(gathered[:m])
        return out

    return _select_legacy(q, weight, keys, lim, out, parallel=parallel, ratio=ratio, start=start)
