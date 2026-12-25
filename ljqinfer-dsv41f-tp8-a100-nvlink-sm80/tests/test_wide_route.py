"""Verify tiled target + draft routing against independent <=32-row calls."""
import torch
from ops.decode.route_gate import route


def test_wide_route():
    torch.manual_seed(41)
    for n, k in ((384, 6), (128, 3)):
        w = torch.randn(n, 5120, device='cuda', dtype=torch.bfloat16) / 64
        bias = torch.randn(n, device='cuda') / 10

        def run(x):
            return route(x, w, bias, topk=k, temperature=1., scale=2.5)

        for t in (33, 36, 48, 60, 66, 78, 90, 96, 128):
            x = torch.randn(t, 5120, device='cuda', dtype=w.dtype)
            p, ids = run(x)
            ref = [run(tile) for tile in x.split(32)]
            assert torch.equal(ids, torch.cat([v[1] for v in ref])), (n, t)
            assert torch.equal(p, torch.cat([v[0] for v in ref])), (n, t)
