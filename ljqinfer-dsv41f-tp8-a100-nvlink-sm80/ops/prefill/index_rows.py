"""Long TP8 index: exchange compact queries instead of reducing dense scores.

Index keys are replicated. Each rank evaluates all 32 heads for its own
query rows, preserving FP32 four-head partials but using a fixed rank order
instead of NCCL-dependent reduction order. Ties always prefer earlier IDs.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _score(Q, K, W, Pos, S, m, n, ratio, M: tl.constexpr, N: tl.constexpr):
    r = tl.program_id(0) * M + tl.arange(0, M)
    c = tl.program_id(1) * N + tl.arange(0, N)
    d = tl.arange(0, 128)
    k = tl.load(K + c[None, :] * 128 + d[:, None], c[None, :] < n, 0.)
    s = tl.full((M, N), 0., tl.float32)
    for rank in range(8):
        part = tl.full((M, N), 0., tl.float32)
        for h in tl.static_range(4):
            i = r * 32 + rank * 4 + h
            q = tl.load(Q + i[:, None]*128 + d[None, :], r[:, None] < m, 0.)
            w = tl.load(W + i, r < m, 0.)
            part += tl.maximum(tl.dot(q, k), 0.) * w[:, None]
        s += part
    limit = (tl.load(Pos + r, r < m, -1) + 1) // ratio
    out = tl.where(c[None, :] < limit[:, None], s * (1./64), -float('inf'))
    tl.store(S + r[:, None]*n + c[None, :], out, (r[:, None] < m) & (c[None, :] < n))


@triton.jit
def _ties(S, V, I, n, B: tl.constexpr):
    # topk does not specify which members of a tie survive. Only scan rows
    # where the tie actually straddles the cutoff; keep the earliest IDs.
    row = tl.program_id(0)
    v = V + row * 513
    cutoff = tl.load(v + 511)
    if (cutoff == tl.load(v + 512)) & (tl.abs(cutoff) < float('inf')):
        j = tl.arange(0, 512)
        offset = tl.sum((tl.load(v + j) != cutoff).to(tl.int32), 0)
        start = 0
        while (offset < 512) & (start < n):
            ix = start + tl.arange(0, B)
            hit = tl.load(S + row*n + ix, ix < n, -float('inf')) == cutoff
            dest = offset + tl.cumsum(hit.to(tl.int32), 0) - 1
            tl.store(I + row*513 + dest, ix, hit & (dest < 512))
            offset += tl.sum(hit.to(tl.int32), 0)
            start += B


def top512(scores):
    values, ids = torch.topk(scores, 513, sorted=True)
    _ties[(len(scores),)](scores, values, ids, scores.size(1), 2048)
    # Stable score sort after ID sort only needs to touch the 512 winners.
    ids, perm = ids[:, :512].sort(dim=1)
    values = values.gather(1, perm)
    values, perm = values.sort(dim=1, descending=True, stable=True)
    return ids.gather(1, perm).masked_fill_(~values.isfinite(), -1)


def select(q, weights, keys, positions, ratio, group, result):
    # Bound FP32 scores to 768 MiB/rank (384 x 524288). Only the three
    # ratio-2 encoder sources use this path; never extend the logical KV.
    for lo in range(0, len(q), 3072):
        count = min(len(q) - lo, 3072)
        m = (count + 7) // 8
        padded = 8 * m
        first = m * group.rank
        def shard(t):
            x = t[lo:lo+count]
            if count != padded:
                x = torch.cat((x, x.new_zeros((padded-count, *x.shape[1:]))))
            return x
        def exchange(t):
            x = shard(t).contiguous()
            y = torch.empty_like(x)
            group.exchange_rows(x, y)
            return y.view(8, m, *x.shape[1:]).transpose(0, 1).contiguous()
        queries = exchange(q)
        w = exchange(weights)
        pos = shard(positions)[first:first+m]
        n = len(keys)
        scores = torch.empty((m, n), device=q.device, dtype=torch.float32)
        _score[(triton.cdiv(m, 32), triton.cdiv(n, 128))](
            queries, keys, w, pos, scores, m, n, ratio, 32, 128,
            num_warps=4, num_stages=2, enable_fp_fusion=False)
        ids = top512(scores)
        del scores
        dst = result[lo:lo+count] if padded == count else result.new_empty((padded, 512))
        group.gather_rows(ids, dst)
        if padded != count:
            result[lo:lo+count].copy_(dst[:count])
    return result
