"""Live-shape Tensor compositions over registered optimized NPU operators."""
import torch
from .native import ops as native
from model.prefill_trace import span


def rope(x, freqs, *, inverse=False, library=None):
    return native.rope(x, freqs, inverse)


def qdq(x, kind, *, library=None):
    return native.qdq(x, {'local': 0, 'compressed': 1, 'index': 2}[kind])


def compress(values, scores, cv, cs, start, *, library=None):
    return native.compress(values, scores, cv, cs, start)


def frequencies(table, positions, *, library=None):
    return native.frequencies(table, positions)


@span("index")
def select(q, weight, keys, positions, valid, *, ratio, total_heads,
           parallel, workspace, start, lengths, topk=512, candidates=None, make_candidates=False, library=None):
    """CANN fused scoring/TopK for a complete ratio-two eager prefix.

    Split query parity so right-aligned causality adds one compressed key per
    row. CED/decode use their own paged adapters; no legacy score fallback.
    """
    if ratio != 2 or total_heads != 32 or topk != 512 or candidates is not None or make_candidates:
        raise ValueError('eager index expects ratio2, 32 heads, Top512, no CED candidates')
    rows, heads, dim = q.shape
    limits = torch.minimum((positions + 1) // ratio, valid)
    if len(keys) <= topk:
        ids = torch.arange(topk, device=q.device).expand(rows, -1)
        return torch.where(ids < limits[:, None], ids, -1)
    # Host start is known. Avoid a device readback and repeated synchronous
    # length uploads at each index layer. Never cache across encoder calls.
    def extent(n):
        if n not in lengths:
            lengths[n] = torch.full((1,), n, dtype=torch.int32, device=q.device)
        return lengths[n]

    gq = q.new_empty((total_heads // heads, *q.shape))
    gw = weight.new_empty((total_heads // heads, *weight.shape))
    parallel.logits(q.contiguous(), out=gq)
    parallel.logits(weight.contiguous(), out=gw)
    query = gq.permute(1, 0, 2, 3).reshape(rows, total_heads, dim)
    weights = gw.permute(1, 0, 2).reshape(rows, total_heads)
    pages = (len(keys) + 1023) // 1024
    bank = torch.nn.functional.pad(keys, (0, 0, 0, pages * 1024 - len(keys)))
    bank = bank.view(pages, 1024, 1, dim)
    table = torch.arange(pages, device=q.device, dtype=torch.int32)[None]
    world = getattr(parallel, 'world', 1)
    if (world == 8 and rows >= 1024 and (start + rows) // ratio <= len(keys)
            and q.device.type == 'npu'):
        # Mirror the two parities to balance prefix lengths. Only the TP
        # packet is padded: never extend paged_index's causal query range.
        blk = (rows + 2 * world - 1) // (2 * world)
        capacity = 2 * world * blk
        cache = getattr(parallel, '_index_perm_cache', None)
        if cache is None:
            cache = {}
            parallel._index_perm_cache = cache
        key = (rows, ratio, world, q.device)
        cached = cache.get(key)
        if cached is None:
            r_id = parallel.rank
            my_idx = torch.cat([
                torch.arange(r_id * blk, (r_id + 1) * blk, device=q.device, dtype=torch.long) * ratio,
                torch.arange((world - 1 - r_id) * blk, (world - r_id) * blk,
                             device=q.device, dtype=torch.long) * ratio + 1,
            ])
            all_idx = []
            for r_i in range(world):
                all_idx.append(torch.arange(r_i * blk, (r_i + 1) * blk, device=q.device, dtype=torch.long) * ratio)
                all_idx.append(torch.arange((world - 1 - r_i) * blk, (world - r_i) * blk,
                                            device=q.device, dtype=torch.long) * ratio + 1)
            perm = torch.cat(all_idx)
            if capacity != rows:
                my_idx.clamp_max_(rows - 1)
            # Bound persistent device memory across arbitrary append lengths.
            if len(cache) >= 32:
                cache.pop(next(iter(cache)))
            cached = (my_idx, perm)
            cache[key] = cached
        my_idx, perm = cached
        q_loc = query.index_select(0, my_idx).contiguous()
        w_loc = weights.index_select(0, my_idx).contiguous()
        lim_loc = limits.index_select(0, my_idx).to(torch.int32)
        local_ids = torch.full((2 * blk, topk), -1, device=q.device, dtype=torch.int32)
        r_id = parallel.rank
        for bi, (off, p) in enumerate(((0, r_id), (1, world - 1 - r_id))):
            live = min(blk, (rows + 1 - off) // 2 - p * blk)
            if live <= 0:
                continue
            sq_t = extent(live)
            be = p * blk + live
            length = (start + off + ratio * (be - 1) + 1) // ratio
            if length <= 0:
                continue
            sk = extent(length)
            q_blk = q_loc[bi * blk:bi * blk + live]
            w_blk = w_loc[bi * blk:bi * blk + live]
            ids = native.paged_index(q_blk[None], bank, w_blk[None], sq_t, sk, table, topk).view(live, topk)
            lim_blk = lim_loc[bi * blk:bi * blk + live, None]
            local_ids[bi * blk:bi * blk + live] = torch.where((ids >= 0) & (ids < lim_blk), ids, -1)
        gathered_f32 = torch.empty((world, 2 * blk, topk), device=q.device, dtype=torch.float32)
        parallel.logits(local_ids.view(torch.float32), out=gathered_f32)
        gathered = gathered_f32.view(torch.int32).reshape(capacity, topk).long()
        out = torch.empty_like(gathered)
        out.index_copy_(0, perm, gathered)
        return out[:rows]
    out = torch.full((rows, topk), -1, device=q.device, dtype=torch.int64)
    for offset in range(ratio):
        part = query[offset::ratio].contiguous()
        n = len(part)
        if not n:
            continue
        length = min(len(keys), (start + offset + ratio * (n - 1) + 1) // ratio)
        if not length:
            continue
        sq = extent(n)
        sk = extent(length)
        ids = native.paged_index(part[None], bank, weights[offset::ratio].contiguous()[None],
                                 sq, sk, table, topk).view(n, topk).long()
        out[offset::ratio] = torch.where((ids >= 0) & (ids < limits[offset::ratio, None]), ids, -1)
    return out


def attend(q, local, bank, selected, positions, meta, sink, *, ratio, library=None):
    """Released fused attention with explicit sink/invalid-key correction."""
    if not ratio:
        out, maximum, total = native.flash_swa(q, local, sink)
        return native.swa_correct(out, maximum, total, positions, meta)
    packed, indices, missing = native.joint_pack(local, bank, selected, positions, meta, ratio)
    out, maximum, total = native.flash_sparse(q, packed, indices)
    return native.joint_correct(out, maximum, total, missing, sink, indices.shape[-1])


def build_paged_read(data, table, out, *, library=None):
    """Compatibility for Past.gather_into; dispatch is unbound and one-shot."""
    def run(slot, count):
        return native.paged_read(data, table, slot, count, out)
    return run


def compress_groups(values, scores, ratio):
    """Past.fold compatibility for complete, non-overlapping groups."""
    if ratio < 1 or len(values) % ratio or values.shape != scores.shape:
        raise ValueError('complete equal-shaped compression groups required')
    v = values.float().reshape(-1, ratio, values.shape[-1])
    s = scores.float().reshape_as(v)
    return (v * s.softmax(dim=1)).sum(dim=1)
