"""Same frozen-core regression in both repositories; no torch required."""
import ast
import hashlib
import importlib.util
import pathlib
import unittest
from strategy.cold_kv_core import ColdCache, Field, CacheCapacityError


class Payload:
    dtype = 'byte'
    ndim = 1
    def __init__(self, data):
        self.data = list(data)
        self.shape = (len(self.data),)


class Backend:
    def __init__(self):
        self.pending = 0
        self.waits = 0
        self.fail = False
    def nbytes(self, value):
        return len(value.data)
    def empty(self, value, pin):
        return Payload([0] * len(value.data))
    def copy(self, dst, src, waiters):
        waiters.add(self)
        self.pending += 1
        dst.data[:] = src.data
        if self.fail:
            raise RuntimeError('injected IO error')
    def synchronize(self):
        self.pending = 0
        self.waits += 1


class CoreContract(unittest.TestCase):
    def make(self, budget=160):
        b = Backend()
        return ColdCache([Field('kv', (None,), 'byte')], budget,
                         namespace='test', backend=b), b
    def put(self, c, tokens):
        with c.lookup(tokens, namespace='test') as parent:
            if parent.token_count == len(tokens):
                return
            with c.prepare(parent, tokens[parent.token_count:]) as tx:
                tx.write('kv', Payload(tokens[parent.token_count:]))
                tx.commit()
    def check(self, c, tokens):
        with c.lookup(tokens, namespace='test') as lease:
            self.assertEqual(lease.token_count, len(tokens))
            values = []
            for index, start, end in c.spans(lease):
                values.extend(c.storage['kv'][index].data[:end-start])
            self.assertEqual(values, tokens)
    def test_forks_then_entire_ancestor_eviction(self):
        c, b = self.make()
        for i in range(501):
            tokens = list(range(16)) + [100+i]*64
            self.put(c, tokens)
            self.check(c, tokens)
            self.assertLessEqual(len(c.entries), 2)
            self.assertTrue(all(e.pins == 0 for e in c.entries.values()))
        self.put(c, [9999]*160)
        self.assertEqual(len(c.entries), 1)
        self.check(c, [9999]*160)
        c.clear()
        self.assertEqual(c.used_bytes, 0)
    def test_overwrite_settles_and_abort_waits(self):
        c, b = self.make()
        with c.lookup([1], namespace='test') as parent:
            with c.prepare(parent, [1]) as tx:
                tx.write('kv', Payload([1]))
                self.assertEqual(b.pending, 1)
                tx.write('kv', Payload([2]))
                self.assertEqual(b.waits, 1)
            self.assertEqual(b.pending, 0)
        self.assertFalse(c.entries)
        self.assertIsNone(c.active)
    def test_copy_exception_rolls_back(self):
        c, b = self.make()
        b.fail = True
        with self.assertRaisesRegex(RuntimeError, 'injected IO'):
            self.put(c, [1])
        self.assertEqual(b.pending, 0)
        self.assertEqual(b.waits, 1)
        self.assertFalse(c.entries)
        self.assertIsNone(c.active)
    def test_readers_block_eviction_only_until_release(self):
        c, b = self.make(1)
        self.put(c, [1])
        with c.lookup([1], namespace='test'):
            with self.assertRaises(CacheCapacityError):
                self.put(c, [2])
        self.put(c, [2])
        self.check(c, [2])
    def test_core_is_frozen_and_standard_library_only(self):
        root = pathlib.Path(__file__).resolve().parents[1]
        source = root/'strategy/cold_kv_core.py'
        expected = {
            'strategy/cold_kv_core.py': 'c04da8114eebad2ed0ce70a3fb475e53290860b8e0b7c0e27f44fe4dda60066d',
            'strategy/cold_kv.py': '24893a55242519104e43c3f642899a66a0afa6aa5c74e368bc17a9ed8e67484b',
            'strategy/host_arena.py': 'fa4d67e4cffbdbf5b35cb20ffb9a314a367f95295f4dc3fbb202b3b791d87f2b',
        }
        root = pathlib.Path(__file__).resolve().parent.parent
        for rel, digest in expected.items():
            path = root / rel
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest, rel)
        tree = ast.parse(source.read_text(encoding='utf-8'))
        imports = [n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
        self.assertEqual(set(imports), {'dataclasses', 'threading'})
        self.assertFalse(any(isinstance(n, ast.Import) for n in ast.walk(tree)))
        forbidden = ('torch_npu', 'torch.cuda', 'torch.distributed', 'triton', 'model')
        for rel in ('strategy/cold_kv.py', 'strategy/host_arena.py'):
            mod_tree = ast.parse((root / rel).read_text(encoding='utf-8'))
            mod_imports = set()
            for n in ast.walk(mod_tree):
                if isinstance(n, ast.Import):
                    mod_imports.update(a.name for a in n.names)
                elif isinstance(n, ast.ImportFrom) and n.module:
                    mod_imports.add(n.module)
            for mod in mod_imports:
                self.assertFalse(
                    any(mod == bad or mod.startswith(bad + '.') for bad in forbidden),
                    f'{rel} imported hardware/model dependency {mod}',
                )


    def test_radix_mid_edge_fork_and_split(self):
        c, _ = self.make(100)
        base = list(range(1, 21))
        self.put(c, base)
        self.assertEqual(len(c.nodes), 2)
        b1 = base[:7] + [101, 102, 103]
        b2 = base[:13] + [201, 202]
        self.put(c, b1)
        self.put(c, b2)
        self.check(c, base)
        self.check(c, b1)
        self.check(c, b2)
        with c.lookup(base[:5] + [999], namespace='test') as hit:
            self.assertEqual(hit.matched_tokens, 5)
            self.assertEqual(hit.token_count, 5)
        with c.lookup(base[:10] + [999], namespace='test') as hit:
            self.assertEqual(hit.matched_tokens, 10)
            self.assertEqual(hit.token_count, 10)
        with c.lookup(base[:7], namespace='test') as pref:
            self.assertEqual(pref.matched_tokens, 7)
            self.assertEqual(pref.token_count, 7)
            with c.lookup_suffix(pref, [101, 102, 103], namespace='test') as suf:
                self.assertEqual(suf.token_count, 10)
                self.assertEqual(suf.matched_tokens, 10)

    def test_radix_evict_coalesces_edges(self):
        c, _ = self.make(20)
        base = list(range(1, 11))
        fork = base[:5] + [91, 92, 93, 94, 95]
        self.put(c, base)
        self.assertEqual(len(c.nodes), 2)
        self.put(c, fork)
        self.assertEqual(len(c.nodes), 4)
        # Touch base so fork becomes LRU, then insert 10 tokens to evict fork only.
        with c.lookup(base, namespace='test'):
            pass
        other = list(range(200, 210))
        self.put(c, other)
        self.check(c, base)
        self.check(c, other)
        # Split node on base path must coalesce back into a single edge.
        self.assertEqual(len(c.nodes), 3)

    def test_radix_1m_scale_and_node_count(self):
        class _ZArr:
            def __init__(self, n):
                self.shape = (n,)
                self.ndim = 1
                self.dtype = 'i4'
            def clone(self):
                return self
        class _ZBack:
            def empty(self, v, pm):
                return _ZArr(v.shape[0])
            def copy(self, d, s, w):
                pass
            def nbytes(self, t):
                return t.shape[0]
        n = 1_048_576
        c = ColdCache([Field(('k', 0), (None,), 'i4')], 10_000_000, backend=_ZBack(), namespace='m')
        seq = list(range(n))
        with c.lookup([], namespace='m') as root_l:
            with c.prepare(root_l, seq) as s:
                s.write(('k', 0), _ZArr(n))
                s.commit()
        self.assertEqual(len(c.nodes), 2)
        with c.lookup(seq, namespace='m') as hit:
            self.assertEqual(hit.token_count, n)
            self.assertEqual(hit.matched_tokens, n)
        with c.lookup(seq + [n, n + 1], namespace='m') as hit:
            self.assertEqual(hit.token_count, n)
            self.assertEqual(hit.matched_tokens, n)
        mid = seq[:500_000] + [999_999_999]
        with c.lookup(mid, namespace='m') as hit:
            self.assertEqual(hit.token_count, 500_000)
            self.assertEqual(hit.matched_tokens, 500_000)
        with c.lookup([999_999_999], namespace='m') as hit:
            self.assertEqual(hit.token_count, 0)
            self.assertEqual(hit.matched_tokens, 0)

    def test_clip_slices_and_stats(self):
        c, _ = self.make(64)
        base = list(range(1, 13))           # 12 tokens [0..12)
        branch = base[:5] + list(range(100, 111))  # 16 tokens: [0..5) + [5..16)
        self.put(c, base)
        self.put(c, branch)
        with c.lookup(branch, namespace='test') as lease:
            self.assertEqual(lease.matched_tokens, 16)
            # Chunked ratio=1 slices across two backing entries.
            self.assertEqual(c.slices(lease, 0, 16), [(1, 0, 5, 0, 5), (2, 5, 16, 0, 11)])
            self.assertEqual(c.slices(lease, 3, 9), [(1, 3, 5, 3, 5), (2, 5, 9, 0, 4)])
            # Non-aligned entry.start (s0=5) with compression ratio=4.
            self.assertEqual(c.slices(lease, 0, 16, ratio=4), [(1, 0, 5, 0, 1), (2, 5, 16, 0, 3)])
            self.assertEqual(c.slices(lease, 4, 12, ratio=4), [(2, 5, 12, 0, 2)])
            # Clipping shrinks active read extent cleanly and validates bounds.
            lease.clip(10)
            self.assertEqual(lease.token_count, 10)
            self.assertEqual(c.slices(lease), [(1, 0, 5, 0, 5), (2, 5, 10, 0, 5)])
            with self.assertRaises(ValueError):
                lease.clip(17)
            with self.assertRaises(ValueError):
                c.slices(lease, 0, 11)
            lease.clip(0)
            self.assertEqual(c.spans(lease), [])
            self.assertEqual(c.slices(lease), [])
        st = c.stats()
        self.assertEqual(st['entries'], 2)
        self.assertEqual(st['stores'], 2)
        self.assertEqual(st['evictions'], 0)
        self.assertGreaterEqual(st['hits'], 2)
        self.assertGreaterEqual(st['hit_tokens'], 21)

    @unittest.skipUnless(importlib.util.find_spec('torch') is not None, 'torch optional')
    def test_pack_slices_multi_ratio_and_ndim(self):
        import torch
        from strategy.cold_kv import ColdCache as TorchColdCache, pack_slices, packed_bytes

        fields = [
            Field(('kv', 0), (None, 2, 4), torch.bfloat16),
            Field(('cmp', 0), (None, 3), torch.int16),
        ]
        c = TorchColdCache(fields, budget_bytes=1 << 20, namespace='pack', pin_memory=False)
        kv1 = torch.arange(10 * 2 * 4, dtype=torch.int16).view(10, 2, 4).to(torch.bfloat16)
        cmp1 = torch.arange(2 * 3, dtype=torch.int16).view(2, 3)  # 10 // 4 = 2
        with c.lookup([], namespace='pack') as root:
            with c.prepare(root, list(range(10))) as tx:
                tx.write(('kv', 0), kv1)
                tx.write(('cmp', 0), cmp1)
                tx.commit()
        kv2 = (torch.arange(7 * 2 * 4, dtype=torch.int16).view(7, 2, 4) + 1000).to(torch.bfloat16)
        cmp2 = torch.arange(2 * 3, dtype=torch.int16).view(2, 3) + 500  # 12//4 - 5//4 = 2
        with c.lookup(list(range(5)), namespace='pack') as pref:
            with c.prepare(pref, list(range(100, 107))) as tx:
                tx.write(('kv', 0), kv2)
                tx.write(('cmp', 0), cmp2)
                tx.commit()

        seq = list(range(5)) + list(range(100, 107))
        keys = [('kv', 0), ('cmp', 0)]
        ratios = {('kv', 0): 1, ('cmp', 0): 4}
        with c.lookup(seq, namespace='pack') as lease:
            spans = c.spans(lease)
            total = packed_bytes(c, keys, spans, 0, 12, ratios=ratios)
            buf = torch.empty(total, dtype=torch.uint8)
            written, idx = pack_slices(buf, c, keys, spans, 0, 12, ratios=ratios)
            self.assertEqual(written, total)
            self.assertEqual(idx, 0)
            exp_kv = torch.cat([kv1[:5], kv2], dim=0).contiguous().view(torch.uint8).reshape(-1)
            exp_cmp = torch.cat([cmp1[:1], cmp2], dim=0).contiguous().view(torch.uint8).reshape(-1)
            self.assertTrue(torch.equal(buf, torch.cat([exp_kv, exp_cmp])))
            # Chunked packing [0, 6) + [6, 12) matches exact sub-slices.
            b0 = packed_bytes(c, keys, spans, 0, 6, ratios=ratios)
            b1 = packed_bytes(c, keys, spans, 6, 12, ratios=ratios)
            self.assertEqual(b0 + b1, total)
            dst0 = torch.empty(b0, dtype=torch.uint8)
            dst1 = torch.empty(b1, dtype=torch.uint8)
            w0, i0 = pack_slices(dst0, c, keys, spans, 0, 6, ratios=ratios, span_idx=0)
            w1, i1 = pack_slices(dst1, c, keys, spans, 6, 12, ratios=ratios, span_idx=i0)
            self.assertEqual((w0, w1), (b0, b1))
            self.assertGreaterEqual(i1, 1)
            with self.assertRaises(ValueError):
                pack_slices(torch.empty(total - 1, dtype=torch.uint8), c, keys, spans, 0, 12, ratios=ratios)

if __name__ == '__main__':
    unittest.main()
