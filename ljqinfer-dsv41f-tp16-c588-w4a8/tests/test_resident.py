"""Check resident restores against an independent full copy, including the tail."""
import unittest
from unittest.mock import patch
import torch
from model import cold
from model.past import SlotPool
from strategy.cold_kv import ColdCache


class ResidentTest(unittest.TestCase):
    def test_restore(self):
        pool = SlotPool(n_slots=2, max_seq=1024, page_tokens=256).configure_default(
            kv_dim=8, index_dim=8)
        ws = cold.RestoreWorkspace(pool, 'cpu', tokens=384)
        tokens = tuple(range(834))
        branch = tokens[:420] + (0,) * 414

        def build(seed):
            cache = ColdCache(cold.fields_for(pool), 64 << 20, namespace='a')
            gen = torch.Generator().manual_seed(seed)
            for path in (tokens, branch):
                with cache.lookup(path, namespace='a') as parent:
                    with cache.prepare(parent, path[parent.token_count:]) as tx:
                        for key in cache.fields:
                            ratio = pool.sources[key[1]].ratio
                            n = len(path)//ratio - parent.token_count//ratio
                            tx.write(key, torch.randn(n, 8, generator=gen).to(cache.fields[key].dtype))
                        tx.commit()
            return cache

        def restore(cache, path, skip, keep=False):
            slot = pool.alloc()
            with cache.lookup(path, namespace='a') as lease:
                self.assertEqual(lease.token_count, len(path))
                with patch.object(cold, '_pack_chunk', wraps=cold._pack_chunk) as pack:
                    cold.restore_prefix_tp(cache, pool, slot, lease, rank=0, world=1,
                                           device='cpu', workspace=ws)
                    self.assertEqual(pack.call_args_list[0].args[3], skip)
                self.assertIn(slot, pool.replay_pending)
                for entry, left, right in cache.spans(lease):
                    blob = pool.export_cold(slot, left, right)
                    for key in cache.fields:
                        actual = blob['sources'][key[1]][key[2]]
                        expected = cache.storage[key][entry][:len(actual)]
                        self.assertTrue(torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)))
            if keep:
                return slot
            pool.release(slot)

        a = build(1)
        restore(a, tokens, 0)
        restore(a, tokens, 512)
        restore(a, branch, 256)
        restore(a, branch[:614], 256)
        hold = pool.alloc()
        restore(a, branch, 256)
        pool.ensure(hold, 1)
        restore(a, branch, 0)
        pool.release(hold)
        restore(a, branch, 0)
        restore(build(2), branch, 0)

        donor = restore(a, tokens, 0, keep=True)
        restore(a, tokens, 512)
        restore(a, branch, 256)
        restore(build(3), tokens, 0)
        # Poison the released destination. Reusing the donor must have
        # copied into independent storage, not aliased it.
        restore(a, tokens, 512)
        pool.release(donor)
        restore(a, tokens, 512)
