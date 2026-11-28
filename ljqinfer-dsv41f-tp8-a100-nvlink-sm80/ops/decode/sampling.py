"""Full-vocabulary p=.95: one sort, inverse CDF, no inverse permutation.

The A100 counterpart of the Ascend sampling op.  A thinking loop and a
malformed tool call are the same failure seen twice: the tail of a 129k
vocabulary is wide enough that an untruncated draw eventually lands on a
token no format can absorb, and once a template is entered its top-1 sits
near certainty.  Truncating the tail is what removes both, so nothing here
damps what was already said -- the nucleus is the whole mechanism.

Ascend sorts because its scatter over the full width costs more than the
sort; here the sort is kept for the same reason the Ascend op keeps it --
one ascending sort gives the CDF, and sampling the CDF from below needs no
inverse permutation to get back to vocabulary ids.

Bias precedes temperature and truncation on Ascend.  This port has no
end-of-think bias to apply, so temperature is the only pre-sort transform.
Temperature zero keeps the lowest-id argmax tie, matching argmax_rows.
The RNG is addressed by row and the seed advances once per call, so every
TP rank draws the same number without exchanging it -- the logits are
already gathered to the full vocabulary, so each rank reaches the identical
sorted order on its own.
"""

import torch
import triton
import triton.language as tl

from ops.decode.argmax import _seed_for, argmax_rows, temp_rows

# The nucleus Ascend has been serving.  Not a knob: a request asks for a
# temperature, never for a different tail.
TOP_P = 0.95
_TEMP_FLOOR = 1e-5


@triton.jit
def _draw(U, SEED, T, BLK: tl.constexpr):
    """One uniform per row, then advance the shared seed.

    A single program draws the whole batch: a grid would have every block
    load the seed, and whichever block bumped it first would leave the rest
    drawing from the next counter.  One program also means the bump is
    ordered after the draws it belongs to.
    """
    i = tl.arange(0, BLK)
    seed = tl.load(SEED)
    # u is in [0, 1); the inverse CDF maps 0 onto the first kept token, so
    # the closed end is harmless here (no logarithm is taken of it).
    u = tl.rand(seed, i)
    tl.store(U + i, u, mask=i < T)
    tl.store(SEED, seed + 1)


def _inverse_cdf(cdf, u, p):
    """Sample an ascending CDF above its lowest 1 - p of mass.

    `cdf` is [T, N] non-decreasing, `u` is [T] in [0, 1).  Returns the
    column each row picked, as [T, 1].

    Keeping the top p of the mass is the same set as dropping the bottom
    1 - p, and on an ascending CDF the dropped part is a prefix: one upper
    bound finds where the nucleus starts, and the draw is then rescaled
    into the surviving mass.  cdf[:, -1] is used as the total rather than
    1.0 because a 129k-term fp32 cumsum does not land exactly on one.
    """
    n = cdf.shape[1]
    total = cdf[:, -1:]
    cut = torch.searchsorted(cdf, (1.0 - p) * total, right=True)
    # cut == 0 means no token was dropped, so no mass was dropped either.
    tail = torch.where(cut > 0, cdf.gather(1, (cut - 1).clamp(min=0)),
                       torch.zeros_like(total))
    target = tail + (total - tail) * u.unsqueeze(1)
    # right=True: at u == 0 the target equals the last dropped cumulative
    # value, and the first strictly greater column is the first kept one.
    return torch.searchsorted(cdf, target, right=True).clamp(max=n - 1)


def top_p_rows(x, temperature, p=TOP_P):
    """x [T, V] full-vocabulary fp32 logits -> int64 [T] sampled ids.

    `temperature` is a python float or a [T] float32 device tensor; the
    tensor form is what a captured graph needs, since a float is frozen
    into the launch at capture time.  Rows at temperature <= 0 return their
    argmax, so a greedy request keeps its exact previous behaviour.

    The logits must already span the whole vocabulary: a nucleus is a
    property of the full distribution, so a per-rank slice cannot produce
    it.  The trunk's head gathers before returning, which is why no shard
    argument exists here.
    """
    x = x.contiguous()
    rows, n = x.shape
    tensor_temp = torch.is_tensor(temperature)
    if not tensor_temp:
        if temperature <= 0:
            return argmax_rows(x)
        temp = temp_rows(rows, temperature, x.device)
    else:
        assert temperature.dtype == torch.float32 and temperature.numel() >= rows, \
            'temperature must be a float32 tensor with one entry per row'
        temp = temperature[:rows].contiguous()
    # Positive scaling cannot move an argmax, so the greedy fallback is read
    # off the untouched logits and costs one scan.
    greedy = argmax_rows(x)
    scaled = x.float() / temp.clamp(min=_TEMP_FLOOR).unsqueeze(1)
    vals, ids = torch.sort(scaled, dim=-1)
    cdf = torch.softmax(vals, dim=-1).cumsum(-1)
    u = torch.empty((rows,), device=x.device, dtype=torch.float32)
    _draw[(1,)](u, _seed_for(x.device), rows,
                max(16, triton.next_power_of_2(rows)), num_warps=1)
    out = ids.gather(1, _inverse_cdf(cdf, u, p)).squeeze(1)
    return torch.where(temp[:rows] > 0, out, greedy)
