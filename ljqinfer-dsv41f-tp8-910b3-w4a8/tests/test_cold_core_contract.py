"""Same frozen-core regression in both repositories; no torch required."""
import ast
import hashlib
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
        expected = 'b4dbd5850b94b4c1d067947c20d45b281bfbcb826ab3e805f0e5182eafe5cf87'
        self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), expected)
        tree = ast.parse(source.read_text())
        imports = [n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
        self.assertEqual(set(imports), {'dataclasses', 'threading'})
        self.assertFalse(any(isinstance(n, ast.Import) for n in ast.walk(tree)))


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

if __name__ == '__main__':
    unittest.main()
