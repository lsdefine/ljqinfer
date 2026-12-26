"""CPU oracle for Q6 hash history and the packed Engram upload buffer."""
from functools import reduce
from operator import xor
from types import SimpleNamespace as NS
from unittest import TestCase, main

import torch

from model.decode_engram import DecodeHash, RawRows


class HostGather(TestCase):
    def test_host_rows(self):
        rng = torch.Generator().manual_seed(423)
        sizes = [17, 19, 23] * 8
        total = sum(sizes)
        table = NS(weight=torch.randint(-128, 128, (total, 256), dtype=torch.int8, generator=rng),
                   scale=torch.randn(total, 8, generator=rng))
        layout = NS(max_ngram_size=4, n_heads=8, head_dim=256, layer_ids=[12],
                    primes=[[sizes[i:i+8] for i in (0, 8, 16)]], num_embeddings=[total])
        mult = [137, 641, 113, 1394770221143]
        mapping = torch.randperm(128, generator=rng)
        h = DecodeHash(NS(layout=layout, token_map=mapping, pad_id=129,
                          multipliers=torch.tensor([mult])))
        for batch in (1, 4, 5, 6, 7, 8, 16):
            raw = RawRows(table, total)
            length = batch * 18 * 288
            dst = torch.full((length+64,), 253, dtype=torch.uint8)
            raw.bind(dst.data_ptr()+32, length, batch*18)
            for rank in range(8):
                rows = []
                for slot in range(batch):
                    start = (0, 1, 2, 3, 65536)[(slot+rank) % 5]
                    seq = torch.randint(128, (6+min(3, start),), generator=rng).tolist()
                    actual = h.rows(12, seq[-6:], start=start, history_tokens=seq[:-6], rank=rank)
                    mapped = [129]*(9-len(seq)) + mapping[seq].tolist()
                    for q in range(6):
                        for j, value in enumerate(actual[q]):
                            col = rank*3+j
                            calc = reduce(xor, (mapped[q+3-k]*mult[k] for k in range(2+col//8)))
                            self.assertEqual(value, sum(sizes[:col]) + calc % sizes[col])
                    rows.append(actual)
                raw.copy(rows)
                ids = torch.tensor(rows).flatten()
                expected = torch.cat([a.index_select(0, ids).view(torch.uint8).flatten()
                                      for a in (table.weight, table.scale)])
                self.assertTrue(torch.equal(dst[32:-32], expected))
                self.assertTrue((dst[:32] == 253).all() and (dst[-32:] == 253).all())
            before = dst.clone()
            for bad in (-1, total, True):
                with self.assertRaises(ValueError):
                    raw.copy([[(0, 1, bad)]*6]*batch)
            with self.assertRaises(ValueError):
                raw.copy(rows + rows)
            with self.assertRaises(ValueError):
                raw.bind(table.weight.data_ptr(), length, batch*18)
            with self.assertRaises(ValueError):
                raw.bind(dst.data_ptr(), length-1, batch*18)
            self.assertTrue(torch.equal(before, dst))


if __name__ == '__main__':
    main()
