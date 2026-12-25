"""Global-only prefix cache; any matched token prefix is replay-restorable."""
from time import perf_counter

import torch
import torch.distributed as dist

from strategy.cold_kv import Field

# Header slots for a broadcast hit.  A hit is stored in <=12Ki-token chunks, so
# even a row_cap-long prefix needs far fewer spans than this.
_SPAN_CAP = 1024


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
    start, end = parent.token_count, pool.pos[slot]
    blob = pool.export_cold(slot, start, end)
    with cache.prepare(parent, tokens) as store:
        for key in cache.fields:
            _, layer, name = key
            value = blob['sources'][layer][name]
            store.write(key, value)
        return store.commit()


def store_chunk(cache, pool, slot, parent, tokens, *, namespace, on_drain=None):
    """Append <=12Ki committed tokens and return a pinned endpoint.

    Parent is the caller's lease for this slot's previously stored prefix;
    the caller must preserve that semantic association (same as restore).
    Only suffix tokens are supplied. Old lease remains valid on failure.
    Caller closes the old lease AFTER receiving the new one.

    A prefill only queues its kernels, so the first read of the slot below
    blocks until they retire and would bill that wait to this store.  Given
    on_drain, call it with a perf_counter() reading taken once the queue is
    empty, so the caller can charge the wait to whoever filled the queue.
    Callers that do not measure pass nothing and pay no synchronize.
    """
    if namespace != cache.namespace:
        raise ValueError('cache model/layout namespace mismatch')
    _check(cache, pool, slot)
    if on_drain is not None:
        torch.cuda.synchronize()
        on_drain(perf_counter())
    tokens = tuple(tokens)
    with cache.lock:
        cache._validate(parent)
        if not 0 < len(tokens) <= 12288:
            raise ValueError('chunk must contain 1..12288 tokens')
        if parent.token_count + len(tokens) != pool.pos[slot]:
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


def pack_spans(cache, pool, spans, *, skip=0, out=None):
    """Flatten every (span, layer, field) payload into one byte buffer.

    The order is span-major, then `_geometry`.  A follower reproduces it from
    the broadcast header alone, so no offset ever crosses the wire.
    """
    parts = []
    for i, start, end in spans:
        for layer, source in pool.sources.items():
            base = start // source.ratio
            lo = max(start, skip) // source.ratio - base
            hi = end // source.ratio - base
            for name in ('main_ckv', 'index_k'):
                row = cache.storage[('sources', layer, name)][i][lo:hi]
                parts.append(row.contiguous().view(torch.uint8).reshape(-1))
    if out is not None:
        if out.dtype != torch.uint8 or out.ndim != 1 or sum(x.numel() for x in parts) != out.numel():
            raise ValueError('packed payload contradicts pool geometry')
        # HostArena slices are already pinned. DMA directly to the broadcast
        # packet instead of concatenating 100 MiB at a time in pageable RAM.
        offset = 0
        for part in parts:
            out.narrow(0, offset, part.numel()).copy_(part, non_blocking=True)
            offset += part.numel()
        return out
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


def _resident_prefix(cache, pt, slot, spans, hit):
    # Under the strategy lock, preview the ordinary LIFO allocation. A page
    # can cross several clipped backing entries. Match every slice, including
    # absolute positions; cache-local entry ids are monotonic across clear().
    # Never tag an incomplete page: append/decode may still write its tail.
    size = pt.page_tokens
    if pt.n_alloc(slot):
        return 0, {}
    tags, skip, j = {}, 0, 0
    for k, page in enumerate(reversed(pt._free)):
        end = (k + 1) * size
        if end > hit:
            break
        parts = []
        while True:
            entry, a, b = spans[j]
            parts.append((entry, max(k * size, a), min(end, b)))
            if b <= end:
                j += 1
            if b >= end:
                break
        tags[page] = cache, tuple(parts)
        if skip == k * size and pt.restored.get(page) == tags[page]:
            skip = end
    return skip, tags


def restore_prefix_tp(cache, pool, slot, lease, *, rank, world, device,
                      group=None):
    """Restore a cache hit on every rank from a single host->GPU0 transfer.

    Rank 0 alone owns the cold cache, which is plain host memory and knows
    nothing of ranks.  It stages each group into GPU 0 once and broadcasts
    it over NVLink, so a restore costs one PCIe crossing rather than `world`
    of them.  Followers recover the geometry from a small integer header and
    rebuild byte-identical slices.  The import itself stays per-rank: `ensure`
    and `mark_cold` touch local page state and must run everywhere.
    """
    if pool.pos[slot] != 0:
        raise ValueError('restore requires an empty destination position')
    head = torch.zeros(2 + 2 * _SPAN_CAP, dtype=torch.int64)
    spans = ()
    if rank == 0:
        _check(cache, pool, slot)
        cache._validate(lease)
        spans = tuple(cache.spans(lease)) if lease.ids else ()
        if len(spans) > _SPAN_CAP:
            raise ValueError('hit spans exceed header capacity')
        skip, tags = _resident_prefix(cache, pool.pt, slot, spans, lease.token_count)
        spans = tuple(s for s in spans if s[2] > skip)
        head[0], head[1] = lease.token_count, len(spans)
        for j, (_, start, end) in enumerate(spans):
            head[2 + 2 * j], head[3 + 2 * j] = max(start, skip), end
    if world > 1:
        dist.broadcast(head, 0, group=group)     # gloo: host header
    hit, n_spans = int(head[0]), int(head[1])
    if hit == 0:
        return 0
    bounds = [(int(head[2 + 2 * j]), int(head[3 + 2 * j]))
              for j in range(n_spans)]
    # A 1M hit cannot be packed as one GPU allocation. Stream bounded groups
    # of chunks, in the same order on all ranks, before publishing the hit.
    pool.ensure(slot, hit)
    if bounds:
        sizes = [_span_bytes(pool, a, b) for a, b in bounds]
        batches = [(i, sum(sizes[i:i+4])) for i in range(0, n_spans, 4)]
        # Reuse one stream-ordered staging area across broadcast groups.
        scratch = torch.empty(max(n for _, n in batches), dtype=torch.uint8, device=device)
        try:
            for first, nbytes in batches:
                packet = scratch[:nbytes]
                if rank == 0:
                    pack_spans(cache, pool, spans[first:first+4], skip=skip, out=packet)
                if world > 1:
                    dist.broadcast(packet, 0)        # nccl: payload rides NVLink
                if unpack_into(pool, slot, bounds[first:first+4], packet) != nbytes:
                    raise ValueError('unpacked payload contradicts pool geometry')
        finally:
            # The owner can close the lease immediately, even on failure.
            # Never recycle HostArena suballocations with DMA in flight.
            if rank == 0 and scratch.is_cuda:
                torch.cuda.current_stream(scratch.device).synchronize()
    pool.mark_cold(slot, hit)
    # All ranks have now imported identical bytes. Future writes are strictly
    # append-only; ordinary reallocation consumes these hints even on failure.
    if rank == 0:
        pool.pt.restored.update(tags)
    return hit
