"""TP8 trunk grouping vs the original one-route GEMV, including graph replay."""
import pytest
import torch
from ops.decode.fp4_moe_decode import extension


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_moe_tiles():
    torch.manual_seed(41)
    op = extension().moe_rank_decode_fp4
    dev = 'cuda'

    def bank(rows, cols, scale=False):
        lo, hi = (116, 126) if scale else (0, 256)
        return torch.randint(lo, hi, (384, rows, cols), dtype=torch.uint8, device=dev)

    weights = bank(576, 2560), bank(576, 160, True), bank(5120, 144), bank(5120, 9, True)
    for t in (6, 7, 18, 24, 48, 54, 95, 96):
        x = torch.randn(t, 5120, device=dev, dtype=torch.bfloat16)
        ids = torch.randint(384, (t, 6), device=dev)
        wts = torch.rand(t, 6, device=dev)
        op(x, ids, wts, *weights)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = op(x, ids, wts, *weights)
        for experts in (384, 1, 7, 384):
            ids.random_(0, experts)
            ids[-1, -1] = 383
            x.normal_()
            wts.uniform_()
            graph.replay()
            # Below six rows, the original single-route kernels are used.
            ref = torch.cat([op(*args, *weights) for args in
                             zip(x.split(5), ids.split(5), wts.split(5))])
            # Compare storage bits too, including the sign of zero.
            a, b = actual.view(torch.int16), ref.view(torch.int16)
            assert torch.equal(a, b), (t, experts, (a != b).sum().item())
