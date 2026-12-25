"""CPU checks for original-format boundaries, independent of GPU packing."""
import torch

from model.c588_original import dense, draft
from ops.prefill.host_engram import gather


def check():
    e4, e8 = torch.float8_e4m3fn, torch.float8_e8m0fnu
    x = ((torch.arange(544 * 64) % 17) - 8).float().view(544, 64).to(e4)
    s = (torch.arange(34) % 8 + 119).byte().view(17, 2).view(e8)
    d = {'a.weight': x, 'a.scale': s}
    ref = x.float() * s.float().repeat_interleave(32, 0).repeat_interleave(32, 1)
    got = dense(d.__getitem__, d)
    assert list(got) == ['a.weight'] and torch.equal(got['a.weight'], ref.bfloat16())

    # Every other TP slice starts halfway through a group of 32 columns.
    w = torch.full((2, 1152), -14, dtype=torch.int8)  # 0xf2 -> +1, -6
    s = (torch.arange(144) % 9 + 118).byte().view(2, 72).view(e8)
    d = {'f.w2.weight': w, 'f.w2.scale': s}
    parts = [draft(d.__getitem__, 'f.w2', r) for r in range(16)]
    ref = s.float().repeat_interleave(32, 1) * torch.tensor([1., -6.]).repeat(1152)
    assert torch.equal(torch.cat(parts, 1), ref.bfloat16())

    codes = torch.arange(256).byte().repeat(3, 1)
    codes[:, [127, 255]] = 0
    sc = (torch.arange(24) % 11 + 121).byte().view(3, 8)
    ids = torch.tensor([[2, 0, 2], [1, 0, 1]])
    for dtype in (e4, torch.int8):
        table = codes.view(dtype)
        ref = table.float() * sc.view(e8).float().repeat_interleave(32, 1)
        halves = [gather(table, sc, ids, half) for half in range(2)]
        assert torch.equal(torch.cat(halves, -1), ref[ids].bfloat16())


if __name__ == '__main__':
    check()
    print('original dense, draft TP16 and both Engram formats OK')
