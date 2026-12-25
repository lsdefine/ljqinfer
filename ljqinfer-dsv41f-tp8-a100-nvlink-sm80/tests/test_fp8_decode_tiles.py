"""One packed m16 versus the two-m16 BF16 shared tile."""
import pytest
import torch

from ops.prefill.projection_workspace import extension


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('k', (128, 1280, 5120))
def test_decode_fp8_tile_boundary(k):
    torch.manual_seed(55)
    op = extension().fp8_dense
    x = torch.randn(32, k, device='cuda', dtype=torch.bfloat16)
    w = torch.randn(96, k, device='cuda').to(torch.float8_e4m3fn)
    sc = torch.randint(114, 131, (3, k // 32), device='cuda', dtype=torch.uint8)
    for m in (1, 6, 15, 16):
        op(x[:m], w, sc)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = op(x[:m], w, sc)
        for _ in range(2):
            x.normal_()
            sc.random_(114, 131)
            graph.replay()
            ref = op(x, w, sc)[:m]
            assert torch.equal(out.view(torch.int16), ref.view(torch.int16))
