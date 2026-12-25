"""Direct index selection with bounded reusable score/merge buffers."""
import os
from functools import lru_cache
from pathlib import Path
import torch

@lru_cache(maxsize=1)
def extension():
    from torch.utils.cpp_extension import load
    os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '8.0')
    os.environ.setdefault('MAX_JOBS', '2')
    return load(name='v41_index_merge_native34',
                sources=[str(Path(__file__).parent/'cuda'/'index_merge.cu')],
                extra_cuda_cflags=['-O3', '--fmad=false'], verbose=False)


def select_direct(q, head_weight, keys, positions, ratio, topk, *,
                  total_heads, reduce_scores, query_tile, key_tile, result):
    """Top-k index selection; rows are sharded across ranks when possible.

    A rank-sharded reduction halves the score traffic of an all-reduce and
    leaves every rank merging only its own rows; the ids are gathered back at
    the end, which is three orders of magnitude smaller than the scores.
    """
    merge_module = extension()
    fused = (q.dtype == keys.dtype == torch.bfloat16 and q.shape[1:] == (4, 128)
             and keys.shape[1:] == (128,) and head_weight.shape == q.shape[:2]
             and q.device == keys.device == head_weight.device == result.device)
    if fused:
        from .index_four import score
        q, keys = q.contiguous(), keys.contiguous()
    else:
        q, keys = q.float().contiguous(), keys.float().contiguous()
    weights = head_weight.float().contiguous()
    rows = min(len(q), query_tile)
    width = len(keys)
    scale = float(q.size(-1) ** -0.5) * float(total_heads ** -0.5)
    world = getattr(reduce_scores, 'world', 1) if reduce_scores is not None else 1
    rank = getattr(reduce_scores, 'rank', 0) if reduce_scores is not None else 0
    if (fused and world == 8 and total_heads == 32 and topk == 512 and ratio == 2
            and 32768 <= width <= 524288 and query_tile == 3072 and len(q) >= 32
            and hasattr(reduce_scores, 'exchange_rows')):
        from .index_rows import select
        return select(q, weights, keys, positions, ratio, reduce_scores, result)
    # Shard *every* tile. Round up only the collective buffers, never the
    # query/key matrices or the committed positions. At most world-1 dummy
    # rows are discarded after gather; their scores cannot affect real rows.
    sharded = world > 1 and hasattr(reduce_scores, 'scatter_sum')
    held = (rows + world - 1) // world if sharded else rows
    capacity = held * world if sharded else rows
    tile = min(width, key_tile)
    score_storage = torch.empty(capacity * tile, device=q.device, dtype=torch.float32)
    part_storage = None if fused else torch.empty_like(score_storage)
    local_storage = (torch.empty(held * tile, device=q.device, dtype=torch.float32)
                     if sharded else None)
    score_pairs = [torch.empty((held, topk), device=q.device, dtype=torch.float32) for _ in range(2)]
    id_pairs = [torch.empty((held, topk), device=q.device, dtype=torch.long) for _ in range(2)]
    for lo in range(0, len(q), query_tile):
        hi = min(len(q), lo + query_tile)
        n = hi - lo
        held_n = (n + world - 1) // world if sharded else n
        padded = held_n * world if sharded else n
        first = rank * held_n if sharded else 0
        pos = positions[lo:hi]
        if padded != n:
            pos = torch.nn.functional.pad(pos, (0, padded - n))
        local_pos = pos[first:first+held_n]
        current = 0
        best, ids = score_pairs[0][:held_n], id_pairs[0][:held_n]
        best.fill_(-torch.inf)
        ids.fill_(-1)
        for begin in range(0, width, key_tile):
            end = min(width, begin + key_tile)
            buf = score_storage[:padded * (end-begin)].view(padded, end-begin)
            scores = buf[:n] if padded != n else buf
            if fused:
                score(q[lo:hi], keys[begin:end], weights[lo:hi], scores, scale)
            else:
                part = part_storage[:n * (end-begin)].view(n, end-begin)
                keys_t, tile_q, tile_w = keys[begin:end].t(), q[lo:hi], weights[lo:hi]
                scores.zero_()
                for head in range(tile_q.size(1)):
                    torch.mm(tile_q[:, head], keys_t, out=part)
                    scores.addcmul_(part.relu_(), tile_w[:, head:head+1])
                scores.mul_(scale)
            if sharded:
                held_scores = local_storage[:held_n * (end-begin)].view(held_n, end-begin)
                if padded != n:
                    buf[n:].zero_()
                reduce_scores.scatter_sum(buf, held_scores)
                scores = held_scores
            elif reduce_scores is not None:
                reduce_scores(scores)
            other = 1-current
            out_scores, out_ids = score_pairs[other][:held_n], id_pairs[other][:held_n]
            merge_module.merge(best, ids, scores, positions,
                               local_pos,
                               begin, width, ratio, True, end == width, out_scores, out_ids,
                               key_tile >= topk)
            best, ids, current = out_scores, out_ids, other
        if sharded:
            dst = result[lo:hi] if padded == n else result.new_empty((padded, topk))
            reduce_scores.gather_rows(ids.contiguous(), dst)
            if padded != n:
                result[lo:hi].copy_(dst[:n])
        else:
            result[lo:hi].copy_(ids)
    return result
