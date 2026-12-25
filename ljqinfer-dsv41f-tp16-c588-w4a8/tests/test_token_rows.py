"""CPU invariant: all expert rows are real, and per-rank tiles reconstruct the residual."""
import torch
from ops.prefill.token_rows import gather, local_rows, scatter, stripes, width


def test_collective_contract():
    class Comm:
        world = 16

        def scatter(self, x, *, out):
            assert x.is_contiguous() and x.dtype == out.dtype == torch.float32
            assert x.shape == (self.world * len(out), out.size(1))
            return out.copy_(x.chunk(self.world)[self.rank])

        def logits(self, x, *, out):
            assert x.is_contiguous() and x.data_ptr() == self.shards[self.rank].data_ptr()
            return torch.cat(self.shards, out=out)

    comm = Comm()
    for start in (256, 4096, 6688, 16368):
        for m in range(start, start + 16):
            x = torch.arange(m * 3).view(m, 3).float()
            comm.shards = []
            for comm.rank in range(comm.world):
                local = local_rows(x, comm)
                assert torch.equal(scatter(x, comm), local)
                comm.shards.append(local)
            transport = torch.cat(comm.shards)
            assert len(transport) == 16 * width(m, 16)
            assert not transport[m:].any()
            comm.shards[-1][len(comm.shards[-1]) - (len(transport) - m):].fill_(float('nan'))
            assert torch.equal(gather(comm.shards[-1], comm, m), x)


def test_owner_order():
    x = torch.arange(1, 16385).view(-1, 1)
    for m in range(4097, 16385):
        tiles = list(stripes(x[:m], 4096, 16))
        assert len(tiles) == width(m, 4096)
        assert sum(map(len, tiles)) == m
        assert all(256 <= len(t) <= 4096 and t.is_contiguous() for t in tiles)
        assert all(len(t) % 16 == 0 for t in tiles[:-1])
        last = tiles.pop()
        tiles.append(torch.nn.functional.pad(last, (0, 0, 0, -len(last) % 16)))
        restored = torch.cat([t.view(16, -1) for t in tiles], dim=1).flatten()
        assert torch.equal(restored[:m], x[:m, 0]) and not restored[m:].any(), m


if __name__ == '__main__':
    test_collective_contract()
    test_owner_order()
    print('PASS 64 collective shapes and 12288 tiled lengths')
