"""Reference checks for the CUDA graph's verify-to-draft handoff."""
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason='gpu only')
@pytest.mark.parametrize('r', [1, 2])
def test_commit_replay(r):
    from ops.decode.graph_commit import publish
    from model.paging import PageTable, PagedPool

    dev = 'cuda'
    pt = PageTable(5, 1024, 20, 256, device=dev)
    for end in (256, 512):
        for slot in range(5):
            pt.ensure(slot, end)
    a, b = [PagedPool(pt, r, d, dev, torch.bfloat16) for d in (512, 128)]
    a.data.zero_()
    b.data.zero_()
    residual = torch.zeros(5, 2*r, 512, device=dev)
    src = SimpleNamespace(pt=pt, ratio=r, ckv_pool=a, index_pool=b,
                          kv_state=residual, score_state=residual.clone())
    pos = torch.tensor([253, 255, 256, 254, 251], dtype=torch.int32, device=dev)
    slots = torch.tensor([3, 1, 4], device=dev)
    keep = torch.zeros_like(slots)
    per = 6 // r
    ck, ik = [torch.randn(3*per, d, dtype=torch.bfloat16, device=dev)
              for d in (512, 128)]
    v, s = [torch.randn(18, 512, device=dev) for _ in range(2)]
    args = src, slots, pos, keep, 6, v, s if r > 1 else None, ck, ik
    publish(*args)
    ref = [torch.zeros_like(t) for t in (a.data, b.data, residual, residual)]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        publish(*args)
    for order, counts in (([3, 1, 4], [6, 1, 2]), ([0, 4, 2], [5, 3, 4])):
        slots.copy_(torch.tensor(order))
        keep.copy_(torch.tensor(counts))
        pos.add_(1)
        graph.replay()
        for i, (slot, n) in enumerate(zip(order, counts)):
            p = pos[slot].item()
            if r > 1:
                for j in range(n):
                    for dest, packed in zip(ref[2:], (v, s)):
                        dest[slot, (p+j) % (2*r)] = packed[i*6+j]
            for j, row in enumerate(range(p//r, (p+n)//r)):
                page, offset = divmod(row, 256//r)
                for dest, packed in zip(ref[:2], (ck, ik)):
                    dest[pt.table[slot, page], offset] = packed[i*per+j]
        for expect, actual in zip(ref, (a.data, b.data, residual, src.score_state)):
            assert torch.equal(expect, actual)
