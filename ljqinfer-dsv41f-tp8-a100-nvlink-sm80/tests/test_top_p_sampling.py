"""The p=.95 nucleus, checked on the host against a transcription of the op.

The draw itself needs a device, but the part that decides *which* tokens can
be drawn at all is pure arithmetic on a CDF, so it is checked here without
one.  The reference below is written straight from the Ascend sampler --
ascending sort, cumulative softmax, an upper bound at 1-p to find the cut,
then an upper bound at the rescaled draw -- so a port that drifts from it
fails rather than quietly reshaping the tail.
"""
import bisect

import torch

from ops.decode.sampling import TOP_P, _inverse_cdf


def _cdf_of(rows):
    """Ascending sort plus cumulative softmax, the form the op works in."""
    vals, ids = torch.sort(rows, dim=-1)
    return torch.softmax(vals, -1).cumsum(-1), ids


def _reference(row, u, p=TOP_P):
    """One row through the Ascend chain, in plain Python."""
    vals, ids = torch.sort(row)
    cdf = torch.softmax(vals, 0).cumsum(0).tolist()
    total = cdf[-1]
    cut = bisect.bisect_right(cdf, (1.0 - p) * total)
    tail = cdf[cut - 1] if cut > 0 else 0.0
    target = tail + (total - tail) * u
    return int(ids[min(bisect.bisect_right(cdf, target), len(cdf) - 1)])


def test_matches_the_reference_chain():
    """Every row and draw must land on the id the transcription picks."""
    torch.manual_seed(0)
    rows = torch.randn(16, 997, dtype=torch.float32) * 3.0
    cdf, ids = _cdf_of(rows)
    for u in (0.0, 0.017, 0.25, 0.5, 0.783, 0.999):
        draw = torch.full((rows.shape[0],), u, dtype=torch.float32)
        pick = _inverse_cdf(cdf, draw, TOP_P)
        got = ids.gather(1, pick).squeeze(1)
        for r in range(rows.shape[0]):
            assert int(got[r]) == _reference(rows[r], u), (r, u)


def test_the_kept_set_is_the_top_p_of_the_mass():
    """What survives the cut is the smallest head holding p of the mass."""
    torch.manual_seed(1)
    rows = torch.randn(8, 997, dtype=torch.float32) * 2.0
    cdf, _ = _cdf_of(rows)
    total = cdf[:, -1:]
    cut = torch.searchsorted(cdf, (1.0 - TOP_P) * total, right=True)
    for r in range(rows.shape[0]):
        k = int(cut[r])
        kept = float(total[r]) - (float(cdf[r, k - 1]) if k > 0 else 0.0)
        assert kept >= TOP_P
        # Dropping one more would fall short, so nothing extra is kept.
        assert float(total[r]) - float(cdf[r, k]) < TOP_P


def test_the_tail_is_unreachable():
    """No draw may reach a token the cut discarded."""
    torch.manual_seed(2)
    rows = torch.randn(4, 997, dtype=torch.float32) * 2.0
    cdf, _ = _cdf_of(rows)
    total = cdf[:, -1:]
    cut = torch.searchsorted(cdf, (1.0 - TOP_P) * total, right=True)
    draws = torch.rand(4, 512, dtype=torch.float32)
    for c in range(draws.shape[1]):
        pick = _inverse_cdf(cdf, draws[:, c], TOP_P)
        assert bool((pick >= cut).all()), c
