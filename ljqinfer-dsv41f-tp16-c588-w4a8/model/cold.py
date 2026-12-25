"""Global-only prefix cache; any matched token prefix is replay-restorable."""
from concurrent.futures import ThreadPoolExecutor
import ctypes
import threading
import torch
import torch.distributed as dist
from strategy.cold_kv import Field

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


def _pack_pool():
    global _PACK_POOL
    if _PACK_POOL is None:
        with _PACK_POOL_LOCK:
            if _PACK_POOL is None:
                _PACK_POOL = ThreadPoolExecutor(
                    max_workers=_PACK_THREADS, thread_name_prefix='cold-pack')
    return _PACK_POOL


def _run_memmove_batch(batch):
    mm = _MEMMOVE
    for dst, src, nb in batch:
        mm(dst, src, nb)


def fields_for(pool):
    if not pool.sources or not pool.windows:
        raise ValueError('adapter requires configured past')
    fields = []
    for layer, source in pool.sources.items():
        for name, paged in [('main_ckv', source.ckv_pool), ('index_k', source.index_pool)]:
            fields.append(Field(('sources', layer, name), (None, paged.data.shape[-1]),
                                paged.data.dtype))
    return tuple(fields)


def _check(cache, pool, slot):
    if not 0 <= slot < pool.n_slots or slot in pool.free_slots:
        raise ValueError('slot must be allocated')
    if cache.fields != {f.key: f for f in fields_for(pool)}:
        raise ValueError('cache/past layout mismatch')


def store_prefix(cache, pool, slot, tokens, *, namespace):
    _check(cache, pool, slot)
    end = pool.pos[slot]
    tokens = tuple(tokens)
    if len(tokens) != end or end == 0:
        raise ValueError('save requires tokens matching current nonempty committed past')
    with cache.lookup(tokens, namespace=namespace) as parent:
        if parent.token_count == end:
            return False
        _store_suffix(cache, pool, slot, parent, tokens[parent.token_count:])
    return True


def _store_suffix(cache, pool, slot, parent, tokens):
    start = parent.token_count
    end = start + len(tokens)
    if end > pool.pos[slot]:
        raise ValueError('suffix exceeds the committed past')
    blob = pool.export_cold(slot, start, end)
    with cache.prepare(parent, tokens) as store:
        for key in cache.fields:
            _, layer, name = key
            value = blob['sources'][layer][name]
            store.write(key, value)
        return store.commit()


def store_chunk(cache, pool, slot, parent, tokens, *, namespace):
    """Append <=12Ki committed tokens and return a pinned endpoint.

    Parent is the caller's lease for this slot's previously stored prefix;
    the caller must preserve that semantic association (same as restore).
    Only suffix tokens are supplied. Old lease remains valid on failure.
    Caller closes the old lease AFTER receiving the new one.
    """
    if namespace != cache.namespace:
        raise ValueError('cache model/layout namespace mismatch')
    _check(cache, pool, slot)
    tokens = tuple(tokens)
    with cache.lock:
        cache._validate(parent)
        if not 0 < len(tokens) <= 12288:
            raise ValueError('chunk must contain 1..12288 tokens')
        if parent.token_count + len(tokens) > pool.pos[slot]:
            raise ValueError('chunk must immediately follow parent endpoint')
        existing = cache.lookup_suffix(parent, tokens, namespace=namespace)
        if existing is not None:
            return existing
        i = _store_suffix(cache, pool, slot, parent, tokens)
        return cache.pin_endpoint(i, namespace=namespace)


def restore_prefix(cache, pool, slot, lease):
    _check(cache, pool, slot)
    cache._validate(lease)
    if pool.pos[slot] != 0:
        raise ValueError('restore requires empty destination position')
    if not lease.ids:
        return 0
    spans = cache.spans(lease)
    # Validate all backing geometry before allocation/copies; clip only complete
    # compression groups. A row crossing the hit boundary is never loaded.
    for i, start, end in spans:
        entry = cache.entries[i]
        for (_, layer, name), values in cache.storage.items():
            r = pool.sources[layer].ratio
            if values[i].shape[0] != entry.end // r - entry.start // r:
                raise ValueError('cache/past segment geometry mismatch')
    pool.ensure(slot, lease.token_count)
    for i, start, end in spans:
        for layer, source in pool.sources.items():
            n = end // source.ratio - start // source.ratio
            source.import_cold(slot, start, end, {
                name: cache.storage[('sources', layer, name)][i][:n]
                for name in ('main_ckv', 'index_k')})
    pool.mark_cold(slot, lease.token_count)
    return lease.token_count


def _geometry(pool):
    """The (layer, name, dim, dtype, ratio) tuple order shared by every rank.

    Layer ratios differ, so rows-per-layer differ; the packed layout therefore
    follows this sequence rather than any fixed row stride.
    """
    return tuple((layer, name, paged.data.shape[-1], paged.data.dtype,
                  source.ratio)
                 for layer, source in pool.sources.items()
                 for name, paged in (('main_ckv', source.ckv_pool),
                                     ('index_k', source.index_pool)))


def _span_bytes(pool, start, end):
    return sum((end // r - start // r) * dim * dt.itemsize
               for _, _, dim, dt, r in _geometry(pool))


def pack_spans(cache, pool, spans):
    """Flatten every (span, layer, field) payload into one host byte buffer.

    The order is span-major, then `_geometry`.  A follower reproduces it from
    the broadcast header alone, so no offset ever crosses the wire.
    """
    parts = []
    for i, start, end in spans:
        for layer, source in pool.sources.items():
            n = end // source.ratio - start // source.ratio
            for name in ('main_ckv', 'index_k'):
                row = cache.storage[('sources', layer, name)][i][:n]
                parts.append(row.contiguous().view(torch.uint8).reshape(-1))
    if not parts:
        return torch.empty(0, dtype=torch.uint8)
    return torch.cat(parts)


def unpack_into(pool, slot, bounds, packet):
    """Slice a packed payload back into the paged pools of this rank."""
    off = 0
    for start, end in bounds:
        for layer, source in pool.sources.items():
            n = end // source.ratio - start // source.ratio
            blob = {}
            for name, paged in (('main_ckv', source.ckv_pool),
                                ('index_k', source.index_pool)):
                dim, dt = paged.data.shape[-1], paged.data.dtype
                size = n * dim * dt.itemsize
                blob[name] = packet.narrow(0, off, size).view(dt).view(n, dim)
                off += size
            source.import_cold(slot, start, end, blob)
    return off


def _pack_chunk(cache, geom, spans, left, right, host_buf, span_idx):
    """Pack coalesced token range ``[left, right)`` across overlapping cache spans."""
    n_spans = len(spans)
    while span_idx < n_spans and spans[span_idx][2] <= left:
        span_idx += 1
    active = []
    k = span_idx
    while k < n_spans and spans[k][1] < right:
        active.append(spans[k])
        k += 1
    host_base = host_buf.data_ptr()
    off = 0
    ops = []
    refs = []
    mm = _MEMMOVE
    for layer, name, dim, dt, ratio in geom:
        field_storage = cache.storage[('sources', layer, name)]
        row_bytes = dim * dt.itemsize
        for entry, s0, s1 in active:
            a = left if left > s0 else s0
            b = right if right < s1 else s1
            first = a // ratio - s0 // ratio
            last = b // ratio - s0 // ratio
            if last <= first:
                continue
            src = field_storage[entry]
            if last > src.shape[0]:
                raise ValueError('cache/past segment geometry mismatch')
            nb = (last - first) * row_bytes
            if mm is not None and src.is_contiguous():
                ops.append((host_base + off, src.data_ptr() + first * row_bytes, nb))
                refs.append(src)
            else:
                host_buf[off:off + nb].view(dt).view(last - first, dim).copy_(src[first:last])
            off += nb
    if ops:
        if off >= _PARALLEL_PACK_MIN_BYTES and len(ops) >= _PACK_THREADS:
            target = (off + _PACK_THREADS - 1) // _PACK_THREADS
            batches = []
            cur = []
            cur_bytes = 0
            for op in ops:
                if cur and cur_bytes + op[2] > target and len(batches) < _PACK_THREADS - 1:
                    batches.append(cur)
                    cur = [op]
                    cur_bytes = op[2]
                else:
                    cur.append(op)
                    cur_bytes += op[2]
            if cur:
                batches.append(cur)
            futs = [_pack_pool().submit(_run_memmove_batch, b) for b in batches]
            for f in futs:
                f.result()
        else:
            _run_memmove_batch(ops)
    return off, span_idx


class RestoreWorkspace:
    def __init__(self, pool, device, tokens=16384):
        from math import lcm
        geom = _geometry(pool)
        alignment = lcm(*(g[-1] for g in geom))
        if tokens <= 0 or tokens % alignment:
            raise ValueError('restore chunk must align to compression ratios')
        self.tokens = tokens
        self._geom = geom
        self._size = _span_bytes(pool, 0, tokens)
        self.device = torch.empty(self._size, dtype=torch.uint8, device=device)
        self._is_npu = self.device.device.type == 'cuda'
        self._hosts = None
        self._h2d_done = [torch.cuda.Event(), torch.cuda.Event()] if self._is_npu else [None, None]

    def _ensure_hosts(self):
        if self._hosts is None:
            self._hosts = [
                torch.empty(self._size, dtype=torch.uint8, pin_memory=self._is_npu)
                for _ in range(2)
            ]
        return self._hosts

    @property
    def host(self):
        return self._ensure_hosts()[0]


def _restore_tags(cache, spans, page_tokens, limit):
    # An entry fixes its entire ancestry. Identify each full page by its
    # final row's backing entry and absolute end, never by prompt length.
    from weakref import ref
    owner = ref(cache)
    end = page_tokens
    for entry, _, stop in spans:
        while end <= min(stop, limit):
            yield owner, entry, end
            end += page_tokens


def restore_prefix_tp(cache, pool, slot, lease, *, rank, world, device,
                      group=None, fabric=None, workspace):
    """Restore through a startup-owned bounded staging area on every rank."""
    if pool.pos[slot] != 0:
        raise ValueError('restore requires an empty destination position')
    head = torch.zeros(5, dtype=torch.int64)
    root = 0 if group is None else dist.get_global_rank(group, 0)
    # `group` carries host counts over Gloo, `fabric` moves payload on device.
    fabric_root = 0 if hasattr(fabric,"broadcast_bytes") or fabric is None else dist.get_global_rank(fabric, 0)
    spans = ()
    if rank == 0:
        _check(cache, pool, slot)
        cache._validate(lease)
        spans = tuple(cache.spans(lease)) if lease.ids else ()
        cursor = 0
        for _, start, end in spans:
            if start != cursor or end < start:
                raise ValueError('non-contiguous cache spans')
            cursor = end
        if cursor != lease.token_count:
            raise ValueError('cache spans do not match lease token_count')
        # TP ranks allocate/release in lockstep. Only tag bytes previously
        # restored identically on every rank, outside the replay window.
        tags = tuple(_restore_tags(cache, spans, pool.page_tokens,
                                   lease.token_count - pool.window))
        head[0] = lease.token_count
        head[1], head[2], head[3], head[4] = pool.pt.restore_plan(slot, tags)
    if world > 1:
        dist.broadcast(head, root, group=group)  # gloo: host hit count
    hit, resident, src, dst, pages = head.tolist()
    if hit == 0:
        return 0
    pool.ensure(slot, hit)
    if pages:
        # Scheduler owns the slots through OPEN. Every rank copies its own
        # immutable prefix into private pages before the regular tail load.
        for source in pool.sources.values():
            for bank in (source.ckv_pool, source.index_pool):
                bank.data[dst:dst+pages].copy_(bank.data[src:src+pages], non_blocking=True)
        resident += pages * pool.page_tokens
    geom = workspace._geom
    is_npu = workspace._is_npu
    hosts = workspace._ensure_hosts() if rank == 0 else None
    h2d_done = workspace._h2d_done
    pending = [False, False]
    span_idx = 0
    for chunk_idx, left in enumerate(range(resident, hit, workspace.tokens)):
        right = min(left + workspace.tokens, hit)
        size = _span_bytes(pool, left, right)
        packet = workspace.device[:size]
        if rank == 0:
            buf = chunk_idx & 1
            if pending[buf]:
                h2d_done[buf].synchronize()
                pending[buf] = False
            packed, span_idx = _pack_chunk(
                cache, geom, spans, left, right, hosts[buf], span_idx)
            if packed != size:
                raise ValueError('packed payload contradicts pool geometry')
            packet.copy_(hosts[buf][:size], non_blocking=is_npu)
            if is_npu:
                h2d_done[buf].record()
                pending[buf] = True
        if world > 1:
            if hasattr(fabric,"broadcast_bytes"): fabric.broadcast_bytes(packet, root=fabric_root)
            else: dist.broadcast(packet, fabric_root, group=fabric)
        if unpack_into(pool, slot, [(left, right)], packet) != size:
            raise ValueError('unpacked payload contradicts pool geometry')
    if rank == 0 and is_npu:
        for buf in (0, 1):
            if pending[buf]:
                h2d_done[buf].synchronize()
    pool.mark_cold(slot, hit)
    if rank == 0:
        pool.pt.tag_prefix(slot, tags)
    return hit
