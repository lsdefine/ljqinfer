"""通用冷缓存内存管理：新模型、新硬件无需修改本文件，两仓保持一致。
模型布局与设备搬运在外部适配；公共修复须同步并通过同一套回归。
Backend.copy 须在异步复制前登记可 synchronize() 的 waiter（含异常路径）。
"""
from dataclasses import dataclass, field
from threading import RLock


class ArenaCapacityError(MemoryError):
    """Bounded arena pressure, NOT OS/device allocation failure."""


class CacheCapacityError(MemoryError):
    """Cache admission failed; live leases and staged copies stay protected."""


@dataclass(frozen=True)
class Field:
    key: tuple
    shape: tuple  # None permits a variable leading row count
    dtype: object

    def validate(self, value):
        if value.dtype != self.dtype or value.ndim != len(self.shape):
            raise ValueError('cold field shape/dtype mismatch')
        if any(n is not None and n != got for n, got in zip(self.shape, value.shape)):
            raise ValueError('cold field shape/dtype mismatch')


@dataclass
class Entry:
    id: int
    parent: int
    start: int
    end: int
    node: int
    touched: int
    nbytes: int
    pins: int = 0
    children: set = field(default_factory=set)


def _as_tokens(tokens):
    t = type(tokens)
    if t is range:
        return tuple(tokens)
    if t is tuple or t is list:
        n = len(tokens)
        if not n:
            return ()
        if n > 256 and (type(tokens[0]) is int and type(tokens[n >> 1]) is int
                        and type(tokens[-1]) is int):
            return tokens if t is tuple else tuple(tokens)
    return tuple(int(x) for x in tokens)


def _lcp(a, pos, b, b_off=0):
    rem_a = len(a) - pos
    rem_b = len(b) - b_off
    n = rem_a if rem_a < rem_b else rem_b
    if n <= 0:
        return 0
    if pos == 0 and b_off == 0 and len(a) == n and len(b) == n:
        if a == b:
            return n
    elif a[pos + n - 1] == b[b_off + n - 1]:
        if b_off == 0 and len(b) == n:
            if a[pos : pos + n] == b:
                return n
        elif a[pos : pos + n] == b[b_off : b_off + n]:
            return n
    off = 0
    step = 8192
    while off < n:
        end = off + step
        if end > n:
            end = n
        if a[pos + off : pos + end] != b[b_off + off : b_off + end]:
            lo, hi = off, end
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if a[pos + lo : pos + mid] == b[b_off + lo : b_off + mid]:
                    lo = mid
                else:
                    hi = mid - 1
            return lo
        off = end
    return n


@dataclass
class Node:
    parent: int
    tokens: tuple = ()
    children: dict = field(default_factory=dict)
    entry: int = 0


class Lease:
    def __init__(self, cache, ids, tokens, matched_tokens, end=None):
        self.cache, self.ids = cache, tuple(ids)
        self.tokens, self.matched_tokens = tuple(tokens), matched_tokens
        self.end = matched_tokens if end is None else end
        self.closed = False

    @property
    def token_count(self):
        return self.end

    def close(self):
        with self.cache.lock:
            if self.closed:
                return
            if self.cache.active is not None and self.cache.active.parent is self:
                raise RuntimeError('close store before its parent lease')
            for i in self.ids:
                self.cache.entries[i].pins -= 1
            self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class Store:
    def __init__(self, cache, parent, tokens):
        self.cache, self.parent, self.tokens = cache, parent, tokens
        self.written, self.closed = {}, False
        self.staged = {}
        self.waiters = set()

    def _check(self):
        if self.closed or self.cache.active is not self:
            raise RuntimeError('store is closed')

    def _alloc(self, key, value):
        c = self.cache
        if c.shm is None:
            return c.backend.empty(value, c.pin_memory)
        old = self.staged.pop(key, None)
        if old is not None:
            c.shm.free(*old)
        nbytes = c.backend.nbytes(value)
        if not nbytes:
            return c.backend.empty(value, False)
        # Payload accounting cannot predict alignment waste or fragmentation.
        # Retry only bounded-arena pressure, not OS/device allocation failures.
        while True:
            try:
                offset = c.shm.alloc(nbytes)
                break
            except ArenaCapacityError:
                c._evict_one()
        self.staged[key] = (offset, nbytes)
        return c.shm.view(offset, tuple(value.shape), value.dtype)

    def _release_staged(self):
        if self.cache.shm is not None:
            for offset, nbytes in self.staged.values():
                self.cache.shm.free(offset, nbytes)
        self.staged = {}

    def write(self, key, value):
        with self.cache.lock:
            self._check()
            c = self.cache
            c.fields[key].validate(value)
            if key in self.written:
                self._settle()  # Never recycle a destination with IO in flight.
                del self.written[key]
            size = c.backend.nbytes(value)
            staged = sum(c.backend.nbytes(t) for k, t in self.written.items() if k != key)
            c._make_room(staged + size)
            out = self._alloc(key, value)
            # Hold the destination even if enqueue fails, until abort settles IO.
            self.written[key] = out
            c.backend.copy(out, value, self.waiters)

    def commit(self):
        with self.cache.lock:
            self._check()
            self._settle()
            c = self.cache
            if set(self.written) != set(c.fields):
                raise RuntimeError('cannot publish incomplete fields')
            parent = self.parent.ids[-1] if self.parent.ids else 0
            end = self.parent.token_count + len(self.tokens)
            node = c._insert_path(self.parent, self.tokens)
            if c.nodes[node].entry:
                raise ValueError('prefix already stored; obtain a new lookup')
            i = c.next_id
            c.next_id += 1
            parent = self.parent.ids[-1] if self.parent.ids else 0
            size = sum(c.backend.nbytes(t) for t in self.written.values())
            c.clock += 1
            c.entries[i] = Entry(i, parent, self.parent.token_count, end, node, c.clock, size)
            if parent:
                c.entries[parent].children.add(i)
            c.nodes[node].entry = i
            for key, value in self.written.items():
                c.storage[key][i] = value
            if c.shm is not None:
                c.blocks[i] = tuple(self.staged.values())
            c.used_bytes += size
            c.active, self.closed = None, True
            self.written, self.staged = {}, {}
            return i

    def _settle(self):
        """Await the staged device copies before their bytes are used.

        Publishing or freeing staging while a DMA is still in flight would
        hand out half-written rows, so every exit from the transaction goes
        through here first.
        """
        for waiter in self.waiters:
            waiter.synchronize()
        self.waiters.clear()

    def abort(self):
        with self.cache.lock:
            if not self.closed:
                self._check()
                self._settle()
                self._release_staged()
                self.written.clear()
                self.cache.active, self.closed = None, True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.abort()


class ColdCache:
    def __init__(self, fields, budget_bytes, *, namespace, pin_memory=False,
                 shm=None, backend):
        fields = tuple(fields)
        self.fields = {f.key: f for f in fields}
        if len(self.fields) != len(fields) or not fields or budget_bytes <= 0:
            raise ValueError('unique fields and positive budget required')
        self.namespace, self.budget_bytes = namespace, int(budget_bytes)
        self.backend = backend
        self.pin_memory, self.used_bytes = pin_memory, 0
        self.storage = {key: {} for key in self.fields}
        self.nodes, self.next_node = {0: Node(-1)}, 1
        self.entries, self.next_id, self.clock = {}, 1, 0
        self.active, self.lock = None, RLock()
        # Arena/rank ownership is a caller policy, not a cache assumption.
        self.shm, self.blocks = shm, {}

    def _validate(self, lease):
        if lease.cache is not self or lease.closed:
            raise RuntimeError('foreign or closed cache lease')

    def _new_node(self, parent, tokens):
        nid = self.next_node
        self.next_node += 1
        self.nodes[nid] = Node(parent, tokens)
        return nid

    def _split_node(self, nid, offset):
        child = self.nodes[nid]
        edge = child.tokens
        mid = self._new_node(child.parent, edge[:offset])
        self.nodes[child.parent].children[edge[0]] = mid
        self.nodes[mid].children[edge[offset]] = nid
        child.parent = mid
        child.tokens = edge[offset:]
        return mid

    def _lease_pos(self, lease):
        if not lease.ids:
            return 0, 0
        e = self.entries[lease.ids[-1]]
        node, back = e.node, e.end - lease.token_count
        while back > 0:
            elen = len(self.nodes[node].tokens)
            if back < elen:
                return node, elen - back
            back -= elen
            node = self.nodes[node].parent
        return node, len(self.nodes[node].tokens)

    def _insert_path(self, parent_lease, tokens):
        node, offset = self._lease_pos(parent_lease)
        pos, n = 0, len(tokens)
        if node and offset < len(self.nodes[node].tokens):
            edge = self.nodes[node].tokens
            rem = len(edge) - offset
            k = _lcp(tokens, 0, edge, offset)
            if k == rem:
                pos = rem
            else:
                mid = self._split_node(node, offset + k)
                pos = k
                if pos == n:
                    return mid
                leaf = self._new_node(mid, tokens[pos:])
                self.nodes[mid].children[tokens[pos]] = leaf
                return leaf
        while pos < n:
            first = tokens[pos]
            child_id = self.nodes[node].children.get(first)
            if child_id is None:
                leaf = self._new_node(node, tokens[pos:])
                self.nodes[node].children[first] = leaf
                return leaf
            edge = self.nodes[child_id].tokens
            k = _lcp(tokens, pos, edge)
            if k == len(edge):
                node = child_id
                pos += k
                continue
            mid = self._split_node(child_id, k)
            pos += k
            if pos == n:
                return mid
            leaf = self._new_node(mid, tokens[pos:])
            self.nodes[mid].children[tokens[pos]] = leaf
            return leaf
        return node

    def lookup(self, tokens, *, namespace):
        if namespace != self.namespace:
            raise ValueError('cache model/layout namespace mismatch')
        tokens = _as_tokens(tokens)
        with self.lock:
            node, matched, pos, n = 0, 0, 0, len(tokens)
            while pos < n:
                child_id = self.nodes[node].children.get(tokens[pos])
                if child_id is None:
                    break
                edge = self.nodes[child_id].tokens
                k = _lcp(tokens, pos, edge)
                matched += k
                pos += k
                node = child_id
                if k < len(edge):
                    break
            # A token trie match inside a stored segment is now restorable.
            best = 0
            if matched:
                pending = [node]
                while pending:
                    candidate = pending.pop()
                    best = self.nodes[candidate].entry
                    if best:
                        break
                    pending.extend(self.nodes[candidate].children.values())
                if not best:
                    raise RuntimeError('trie path has no live backing entry')
            lease = self.pin_endpoint(best, namespace=namespace, end=matched)
            lease.tokens = tokens
            return lease

    def spans(self, lease):
        """Disjoint backing slices, clipping covering ancestors at branch starts."""
        self._validate(lease)
        end, spans = lease.token_count, []
        for i in reversed(lease.ids):
            e = self.entries[i]
            if end > e.start:
                spans.append((i, e.start, end))
                end = e.start
        if end:
            raise ValueError('incomplete cold backing chain')
        return list(reversed(spans))

    def lookup_suffix(self, parent, tokens, *, namespace):
        """Return a lease for an exact appended endpoint, or None."""
        if namespace != self.namespace:
            raise ValueError('cache model/layout namespace mismatch')
        tokens = _as_tokens(tokens)
        with self.lock:
            self._validate(parent)
            node, offset = self._lease_pos(parent)
            pos, n = 0, len(tokens)
            if node and offset < len(self.nodes[node].tokens):
                edge = self.nodes[node].tokens
                rem = len(edge) - offset
                if n < rem or tokens[0:rem] != edge[offset:]:
                    return None
                pos = rem
            while pos < n:
                child_id = self.nodes[node].children.get(tokens[pos])
                if child_id is None:
                    return None
                edge = self.nodes[child_id].tokens
                elen = len(edge)
                if pos + elen > n or tokens[pos : pos + elen] != edge:
                    return None
                node = child_id
                pos += elen
            entry = self.nodes[node].entry
            return self.pin_endpoint(entry, namespace=namespace) if entry else None

    def pin_endpoint(self, entry_id, *, namespace, end=None):
        """Pin only the backing slices needed through ``end`` (default: full).

        A trie descendant can cover a shorter matched prefix without supplying
        any of its bytes. Pinning that descendant would also make a new fork
        depend on an unrelated old suffix, building an unevictable branch chain.
        Use the same clipping rule as spans(), before acquiring pins: the final
        lease ID is the actual provider of the prefix, hence the correct parent
        of a subsequent store. Exact endpoint handoffs keep their full extent.
        """
        if namespace != self.namespace:
            raise ValueError('cache model/layout namespace mismatch')
        with self.lock:
            if entry_id and entry_id not in self.entries:
                raise KeyError('cold endpoint has been evicted')
            full_end = self.entries[entry_id].end if entry_id else 0
            end = full_end if end is None else end
            if not 0 <= end <= full_end:
                raise ValueError('prefix outside cold endpoint')
            ids, needed = [], end
            while entry_id and needed:
                e = self.entries[entry_id]
                if needed > e.start:
                    if needed > e.end:
                        raise ValueError('incomplete cold backing chain')
                    ids.append(entry_id)
                    needed = e.start
                entry_id = e.parent
            if needed:
                raise ValueError('incomplete cold backing chain')
            for i in ids:
                e = self.entries[i]
                self.clock += 1
                e.touched, e.pins = self.clock, e.pins + 1
            return Lease(self, reversed(ids), (), end)

    def prepare(self, parent, tokens):
        tokens = _as_tokens(tokens)
        with self.lock:
            self._validate(parent)
            if self.active is not None:
                raise RuntimeError('store transaction already active')
            if not tokens:
                raise ValueError('nonempty token suffix required')
            self.active = Store(self, parent, tokens)
            return self.active

    def _make_room(self, staged_bytes):
        if staged_bytes > self.budget_bytes:
            raise CacheCapacityError('payload exceeds cold byte budget')
        while self.used_bytes + staged_bytes > self.budget_bytes:
            self._evict_one()

    def _evict_one(self):
        """Reclaim one LRU leaf; caller holds lock, pins protect restore chains."""
        candidates = [e for e in self.entries.values() if not e.pins and not e.children]
        if not candidates:
            raise CacheCapacityError('no unleased cache leaf can satisfy allocation')
        e = min(candidates, key=lambda x: x.touched)
        if e.parent:
            self.entries[e.parent].children.remove(e.id)
        del self.entries[e.id]
        for values in self.storage.values():
            del values[e.id]
        for block in self.blocks.pop(e.id, ()):
            self.shm.free(*block)
        self.used_bytes -= e.nbytes
        node = e.node
        self.nodes[node].entry = 0
        while node and not self.nodes[node].entry and not self.nodes[node].children:
            old = self.nodes.pop(node)
            del self.nodes[old.parent].children[old.tokens[0]]
            node = old.parent
        if node and not self.nodes[node].entry and len(self.nodes[node].children) == 1:
            old = self.nodes.pop(node)
            (child_id,) = old.children.values()
            child = self.nodes[child_id]
            child.tokens = old.tokens + child.tokens
            child.parent = old.parent
            self.nodes[old.parent].children[old.tokens[0]] = child_id


    def read(self, lease, segment):
        with self.lock:
            self._validate(lease)
            if not 0 <= segment < len(lease.ids):
                raise IndexError('segment outside lease')
            i = lease.ids[segment]
            return {k: values[i].clone() for k, values in self.storage.items()}

    def clear(self):
        with self.lock:
            if self.active is not None or any(e.pins for e in self.entries.values()):
                raise RuntimeError('cannot clear live leases or store')
            self.entries.clear()
            for values in self.storage.values():
                values.clear()
            if self.shm is not None:
                for blocks in self.blocks.values():
                    for block in blocks:
                        self.shm.free(*block)
            self.blocks.clear()
            self.nodes = {0: Node(-1)}
            self.used_bytes = 0
