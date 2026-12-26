"""CPU regression: contiguous prefill spans vs the indexed window contract."""
import torch
from model.past import WindowPast


def test_window_spans():
    rng = torch.Generator().manual_seed(41)
    window = WindowPast(2, kv_dim=8, device='cpu', dtype=torch.bfloat16)
    ring = window.ring
    lengths = (0, 1, 3, 127, 128, ring-1, ring, ring+1, 2*ring+7)
    for pos in (0, 1, 2, 3, 126, 127, 128, 129, 1000000, *range(ring, 2*ring)):
        for n in lengths:
            window.main_kv.normal_(generator=rng)
            ref = window.main_kv.clone()
            value = torch.randn(n, 16, generator=rng)[:, ::2]
            drop = max(0, n-ring)
            rows = window.rows(pos+drop, pos+n)
            ref[1].index_copy_(0, rows, value[drop:].to(ref))
            old = torch.arange(pos-127, pos)
            prior = window.gather(1, old)
            prior[old < 0] = 0
            context = window.append_context(1, pos, 127, value.to(ref))
            window.write(1, pos, value)
            # The borrowed history must have materialized before the write.
            assert torch.equal(context, torch.cat((prior, value.to(ref)))), (pos, n)
            assert torch.equal(window.main_kv, ref), (pos, n)


if __name__ == '__main__':
    test_window_spans()
    print('window spans passed')
