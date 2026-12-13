"""ljqinfer 通用 CPU 冷缓存 Torch 适配与主机侧分片打包（跨仓库统一文件，不改目录结构，各引擎保持逐字节一致）。

范围与边界（严格模型无关、硬件无关，纯 CPU + Torch 视图）：
- TorchBackend / ColdCache : 将 PyTorch 张量接入 strategy.cold_kv_core.ColdCache
- packed_bytes / pack_slices : 将离散冷缓存片段按 [left, right) 合并打包到连续 uint8 主机缓冲
  （POSIX 大块自动多线程 GIL-free memmove，其他环境或非连续张量自动回退 PyTorch 拷贝）

配套共享文件（同属本通用组件，跨引擎保持逐字节一致）：
- strategy/cold_kv_core.py : 纯 Python 标准库前缀树 / 租约 / LRU / 事务核心
- strategy/host_arena.py   : 页锁主机内存池（HostArena）
- tests/test_cold_core_contract.py : 跨仓一致性、纯标准库与硬件无关回归测试
"""
from concurrent.futures import ThreadPoolExecutor
import ctypes
import threading
import torch
from strategy.cold_kv_core import (
    ArenaCapacityError,
    CacheCapacityError,
    ColdCache as _CoreColdCache,
    Entry,
    Field,
    Lease,
    Node,
    Store,
)

__all__ = (
    'ArenaCapacityError',
    'CacheCapacityError',
    'ColdCache',
    'Entry',
    'Field',
    'Lease',
    'Node',
    'Store',
    'TorchBackend',
    'packed_bytes',
    'pack_slices',
)

_PACK_THREADS = 4
_PARALLEL_PACK_MIN_BYTES = 2 * 1024 * 1024
_PACK_POOL = None
_PACK_POOL_LOCK = threading.Lock()
try:
    _MEMMOVE = ctypes.CDLL(None).memmove
    _MEMMOVE.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t)
    _MEMMOVE.restype = ctypes.c_void_p
except Exception:
    _MEMMOVE = None


def _get_pack_pool(workers):
    global _PACK_POOL
    if _PACK_POOL is None:
        with _PACK_POOL_LOCK:
            if _PACK_POOL is None:
                _PACK_POOL = ThreadPoolExecutor(
                    max_workers=max(1, int(workers)),
                    thread_name_prefix='cold-pack',
                )
    return _PACK_POOL


def _run_memmove_batch(ops):
    mm = _MEMMOVE
    for dst, src, nb in ops:
        mm(dst, src, nb)


def _resolve_ratios(keys, ratios):
    if ratios is None:
        return (1,) * len(keys)
    if isinstance(ratios, dict):
        out = tuple(int(ratios.get(k, 1)) for k in keys)
    else:
        out = tuple(int(r) for r in ratios)
        if len(out) != len(keys):
            raise ValueError('ratios length must match keys length')
    if any(r < 1 for r in out):
        raise ValueError('all ratios must be >= 1')
    return out


def _active_spans(spans, left, right, span_idx=0):
    n_spans = len(spans)
    while span_idx < n_spans and spans[span_idx][2] <= left:
        span_idx += 1
    active = []
    k = span_idx
    while k < n_spans and spans[k][1] < right:
        active.append(spans[k])
        k += 1
    return active, span_idx


def _row_bytes(tensor):
    elems = 1
    for dim in tensor.shape[1:]:
        elems *= dim
    return elems * tensor.element_size()


def packed_bytes(cache, keys, spans, left=0, right=None, *, ratios=None, span_idx=0):
    """Exact byte count produced by ``pack_slices`` for ``[left, right)``."""
    keys = tuple(keys)
    ratio_list = _resolve_ratios(keys, ratios)
    left = int(left)
    right = (spans[-1][2] if spans else 0) if right is None else int(right)
    if right <= left or not keys or not spans:
        return 0
    active, _ = _active_spans(spans, left, right, span_idx)
    total = 0
    for key, ratio in zip(keys, ratio_list):
        field_storage = cache.storage[key]
        for entry_id, s0, s1 in active:
            a = left if left > s0 else s0
            b = right if right < s1 else s1
            first = a // ratio - s0 // ratio
            last = b // ratio - s0 // ratio
            if last <= first:
                continue
            src = field_storage[entry_id]
            if last > src.shape[0]:
                raise ValueError('cache/past segment geometry mismatch')
            total += (last - first) * _row_bytes(src)
    return total


def pack_slices(dst_u8, cache, keys, spans, left=0, right=None, *,
                ratios=None, span_idx=0,
                workers=_PACK_THREADS, parallel_min_bytes=_PARALLEL_PACK_MIN_BYTES):
    """Coalesce scattered CPU cold-cache field slices into flat uint8 ``dst_u8``.

    Strictly CPU-only, model- and hardware-agnostic: packs ``keys`` (in caller
    order) across all overlapping ``spans`` inside ``[left, right)``.  Callers
    retain full control over device H2D staging and collective broadcast.
    Returns ``(bytes_written, next_span_idx)``.
    """
    if dst_u8.device.type != 'cpu' or dst_u8.dtype != torch.uint8 or not dst_u8.is_contiguous():
        raise ValueError('dst_u8 must be a contiguous CPU uint8 tensor')
    keys = tuple(keys)
    ratio_list = _resolve_ratios(keys, ratios)
    left = int(left)
    right = (spans[-1][2] if spans else 0) if right is None else int(right)
    active, span_idx = _active_spans(spans, left, right, span_idx)
    if right <= left or not keys or not active:
        return 0, span_idx

    dst_base = dst_u8.data_ptr()
    dst_limit = dst_u8.numel()
    off = 0
    ops = []
    refs = []
    mm = _MEMMOVE

    for key, ratio in zip(keys, ratio_list):
        field_storage = cache.storage[key]
        for entry_id, s0, s1 in active:
            a = left if left > s0 else s0
            b = right if right < s1 else s1
            first = a // ratio - s0 // ratio
            last = b // ratio - s0 // ratio
            if last <= first:
                continue
            src = field_storage[entry_id]
            if last > src.shape[0]:
                raise ValueError('cache/past segment geometry mismatch')
            rb = _row_bytes(src)
            nb = (last - first) * rb
            if off + nb > dst_limit:
                raise ValueError('destination buffer too small for packed slices')
            if mm is not None and src.is_contiguous():
                ops.append((dst_base + off, src.data_ptr() + first * rb, nb))
                refs.append(src)
            else:
                dst_u8[off:off + nb].copy_(
                    src[first:last].contiguous().view(torch.uint8).reshape(-1)
                )
            off += nb

    if ops:
        n_workers = max(1, int(workers))
        if n_workers > 1 and off >= parallel_min_bytes and len(ops) >= n_workers:
            target = (off + n_workers - 1) // n_workers
            batches, cur, cur_bytes = [], [], 0
            for op in ops:
                if cur and cur_bytes + op[2] > target and len(batches) < n_workers - 1:
                    batches.append(cur)
                    cur, cur_bytes = [op], op[2]
                else:
                    cur.append(op)
                    cur_bytes += op[2]
            if cur:
                batches.append(cur)
            pool = _get_pack_pool(n_workers)
            futs = [pool.submit(_run_memmove_batch, b) for b in batches]
            for f in futs:
                f.result()
        else:
            _run_memmove_batch(ops)
    return off, span_idx


class TorchBackend:
    @staticmethod
    def nbytes(value):
        return value.numel() * value.element_size()

    @staticmethod
    def empty(value, pin_memory):
        return torch.empty(value.shape, dtype=value.dtype, device='cpu',
                           pin_memory=pin_memory)

    @staticmethod
    def copy(dst, src, waiters):
        if src.device.type != 'cpu':
            device_api = getattr(torch, src.device.type)
            # Register BEFORE enqueue: rollback must also await a failed copy.
            waiters.add(device_api.current_stream(src.device))
        dst.copy_(src, non_blocking=True)


class ColdCache(_CoreColdCache):
    def __init__(self, fields, budget_bytes, *, namespace, pin_memory=False,
                 shm=None):
        super().__init__(fields, budget_bytes, namespace=namespace,
                         pin_memory=pin_memory, shm=shm, backend=TorchBackend())
