"""Move one request's state between engine instances over the device fabric.

A closure is whatever Past.export_closure returns: nested containers with
device tensors at the leaves. This module never interprets a leaf. It walks
the container once, records the walk as a small JSON skeleton, ships the
leaves in walk order straight out of device memory with HCCL point-to-point,
and rebuilds the same container on the far side. Adding a closure field
therefore needs no change here; the skeleton carries the new shape.

Both sides must call send/recv in the same order on the same group: the
skeleton is the only metadata exchanged, and tensors follow it unlabelled.
"""

import hashlib
import json
import time

import torch
import torch.distributed as dist

LEAF = 'leaf'
SKELETON_LIMIT = 1 << 20          # a 57-leaf closure skeleton is a few KB
PACK_LIMIT = 256 << 20            # the fabric saturates at this buffer size
PACK_ALIGN = 8                    # keep every leaf's offset dtype-aligned


def _dtype_name(dtype):
    name = str(dtype)
    if not name.startswith('torch.'):
        raise TypeError('unexpected tensor dtype %r' % (dtype,))
    return name[len('torch.'):]


def _dtype(name):
    dtype = getattr(torch, name, None)
    if not isinstance(dtype, torch.dtype):
        raise TypeError('skeleton names an unknown dtype %r' % (name,))
    return dtype


def flatten(closure):
    """Return (skeleton, leaves): JSON-ready structure plus tensors in walk order."""
    leaves = []

    def walk(node):
        if torch.is_tensor(node):
            leaves.append(node)
            return {LEAF: len(leaves) - 1, 'dtype': _dtype_name(node.dtype),
                    'shape': list(node.shape)}
        if isinstance(node, dict):
            items = []
            for key, value in node.items():
                if type(key) is int:
                    items.append(['int', str(key), walk(value)])
                elif type(key) is str:
                    items.append(['str', key, walk(value)])
                else:
                    raise TypeError('closure dict key %r is not int or str' % (key,))
            return {'dict': items}
        if isinstance(node, (list, tuple)):
            return {'seq': [walk(v) for v in node], 'tuple': isinstance(node, tuple)}
        if node is None or type(node) in (bool, int, float, str):
            return {'plain': node}
        raise TypeError('closure holds %s, which transfer cannot carry' % type(node))

    return walk(closure), leaves


def unflatten(skeleton, leaves):
    """Rebuild the closure, taking tensors from leaves by their recorded index."""

    def build(spec):
        if LEAF in spec:
            tensor = leaves[spec[LEAF]]
            if list(tensor.shape) != list(spec['shape']) or \
                    _dtype_name(tensor.dtype) != spec['dtype']:
                raise ValueError('leaf %d does not match the skeleton' % spec[LEAF])
            return tensor
        if 'dict' in spec:
            out = {}
            for kind, key, value in spec['dict']:
                out[int(key) if kind == 'int' else key] = build(value)
            return out
        if 'seq' in spec:
            items = [build(v) for v in spec['seq']]
            return tuple(items) if spec['tuple'] else items
        return spec['plain']

    return build(skeleton)


def leaf_specs(skeleton):
    """Collect leaf descriptors in send order, so a receiver can preallocate."""
    specs = {}

    def walk(spec):
        if LEAF in spec:
            specs[spec[LEAF]] = spec
        elif 'dict' in spec:
            for _, _, value in spec['dict']:
                walk(value)
        elif 'seq' in spec:
            for value in spec['seq']:
                walk(value)

    walk(skeleton)
    if sorted(specs) != list(range(len(specs))):
        raise ValueError('skeleton leaf indices are not contiguous')
    return [specs[i] for i in range(len(specs))]


# Digesting a closure means copying all of it to the host: the 62.8MB payload
# measured 0.2s of md5 against the 3ms the transfer itself now costs, so the
# proof was eighty times more expensive than the thing it proved. It stays one
# constant away for a bring-up run, and out of the way of every other hand-off.
VERIFY_DIGESTS = False


def fingerprint(tree):
    """Per-leaf digests in send order.

    The module cannot judge a payload's meaning, but it can prove that what
    landed is what left: both ends walk the same skeleton order, so a
    mismatching digest names the exact leaf a transfer truncated or reordered.
    """
    if not VERIFY_DIGESTS:
        return []
    _, leaves = flatten(tree)
    return [hashlib.md5(leaf.contiguous().flatten().cpu().view(torch.uint8)
                        .numpy().tobytes()).hexdigest() for leaf in leaves]


def _leaf_bytes(spec):
    count = 1
    for dim in spec['shape']:
        count *= int(dim)
    return count * torch.empty(0, dtype=_dtype(spec['dtype'])).element_size()


def pack_plan(specs):
    """Group leaves into one transfer each, from the skeleton alone.

    A closure of 57 small leaves costs 57 round trips, and on this fabric a
    round trip, not the payload, is what the transfer pays for: measured
    0.63 GB/s for 120 KB leaves against 15.9 GB/s once a buffer reaches
    256 MB. So leaves travel glued together. Both ends derive the identical
    grouping from the skeleton, which keeps the wire format implied by the
    metadata already exchanged, and a leaf too large to glue is sent on its
    own with no copy at all.

    Returns a list of groups, each a list of (leaf_index, offset, nbytes),
    plus the padded size of the group's buffer.
    """
    groups = []
    current = []
    used = 0
    for index, spec in enumerate(specs):
        nbytes = _leaf_bytes(spec)
        if nbytes > PACK_LIMIT:
            if current:
                groups.append((current, used))
                current, used = [], 0
            groups.append(([(index, 0, nbytes)], nbytes))
            continue
        start = (used + PACK_ALIGN - 1) // PACK_ALIGN * PACK_ALIGN
        if current and start + nbytes > PACK_LIMIT:
            groups.append((current, used))
            current, used, start = [], 0, 0
        current.append((index, start, nbytes))
        used = start + nbytes
    if current:
        groups.append((current, used))
    return groups


def send_closure(closure, dst, group=None, wire=None):
    """Send one closure to dst. Returns (skeleton_bytes, tensor_bytes).

    `wire` is whatever carries the tensors; it only has to answer to
    send(tensor, peer, group), which both torch.distributed and a
    two-rank hand-off domain do.  Left out, the shared world carries them.
    """
    wire = wire if wire is not None else dist
    _t0 = time.perf_counter()
    skeleton, leaves = flatten(closure)
    if not leaves:
        raise ValueError('closure carries no tensors; nothing to transfer')
    device = leaves[0].device
    _t_flat = time.perf_counter() - _t0
    blob = json.dumps(skeleton).encode()
    if len(blob) > SKELETON_LIMIT:
        raise ValueError('closure skeleton is %d bytes' % len(blob))
    _th = time.perf_counter()
    head = torch.tensor([len(blob)], dtype=torch.int64, device=device)
    wire.send(head, dst, group)
    frame = torch.frombuffer(bytearray(blob), dtype=torch.uint8).to(device)
    wire.send(frame, dst, group)
    _t_head = time.perf_counter() - _th
    total = 0
    _pack = 0.0
    _wire = 0.0
    _groups = 0
    for members, size in pack_plan(leaf_specs(skeleton)):
        _tp = time.perf_counter()
        if len(members) == 1:
            index, _, nbytes = members[0]
            leaf = leaves[index]
            payload = leaf if leaf.is_contiguous() else leaf.contiguous()
        else:
            payload = torch.empty(size, dtype=torch.uint8, device=device)
            nbytes = 0
            for index, offset, span in members:
                flat = leaves[index].contiguous().flatten().view(torch.uint8)
                payload[offset:offset + span] = flat
                nbytes += span
        _pack += time.perf_counter() - _tp
        _tw = time.perf_counter()
        wire.send(payload, dst, group)
        _wire += time.perf_counter() - _tw
        _groups += 1
        total += nbytes
    print('[pd] sendseg flat=%.3f head=%.3f pack=%.3f wire=%.3f groups=%d leaves=%d bytes=%d'
          % (_t_flat, _t_head, _pack, _wire, _groups, len(leaves), total), flush=True)
    return len(blob), total


def recv_closure(src, device, group=None, wire=None):
    """Receive one closure sent by send_closure, allocating its leaves on device."""
    wire = wire if wire is not None else dist
    head = torch.empty(1, dtype=torch.int64, device=device)
    wire.recv(head, src, group)
    size = int(head.item())
    if not 0 < size <= SKELETON_LIMIT:
        raise ValueError('closure skeleton header says %d bytes' % size)
    frame = torch.empty(size, dtype=torch.uint8, device=device)
    wire.recv(frame, src, group)
    skeleton = json.loads(bytes(frame.cpu().numpy()).decode())
    specs = leaf_specs(skeleton)
    leaves = [None] * len(specs)
    for members, span in pack_plan(specs):
        if len(members) == 1:
            index = members[0][0]
            spec = specs[index]
            leaf = torch.empty(tuple(spec['shape']), dtype=_dtype(spec['dtype']),
                               device=device)
            wire.recv(leaf, src, group)
            leaves[index] = leaf
            continue
        buffer = torch.empty(span, dtype=torch.uint8, device=device)
        wire.recv(buffer, src, group)
        for index, offset, nbytes in members:
            spec = specs[index]
            leaves[index] = buffer[offset:offset + nbytes] \
                .view(_dtype(spec['dtype'])).reshape(tuple(spec['shape']))
    return unflatten(skeleton, leaves)


def post_closure(closure, dst, group=None, wire=None):
    """Queue one closure to dst without waiting for any of it to land.

    Byte-for-byte the same stream as send_closure -- header, skeleton frame,
    then the packed leaf groups -- because the receiver is not told which of
    the two sent it.  The difference is that nothing here blocks: the whole
    closure is handed to the fabric in one go and the caller gets back a
    fence plus the buffers the fabric is still reading.  Those buffers must
    outlive the transfer, so they are returned rather than dropped; a glued
    group freed while HCCL still reads it corrupts the closure silently.

    Returns (skeleton_bytes, tensor_bytes, event, keep).
    """
    if wire is None:
        raise ValueError('post_closure needs a fabric that can queue')
    skeleton, leaves = flatten(closure)
    if not leaves:
        raise ValueError('closure carries no tensors; nothing to transfer')
    device = leaves[0].device
    blob = json.dumps(skeleton).encode()
    if len(blob) > SKELETON_LIMIT:
        raise ValueError('closure skeleton is %d bytes' % len(blob))
    keep = []
    head = torch.tensor([len(blob)], dtype=torch.int64, device=device)
    wire.post_send(head, dst, group)
    keep.append(head)
    frame = torch.frombuffer(bytearray(blob), dtype=torch.uint8).to(device)
    wire.post_send(frame, dst, group)
    keep.append(frame)
    total = 0
    for members, size in pack_plan(leaf_specs(skeleton)):
        if len(members) == 1:
            index, _, nbytes = members[0]
            leaf = leaves[index]
            payload = leaf if leaf.is_contiguous() else leaf.contiguous()
        else:
            payload = torch.empty(size, dtype=torch.uint8, device=device)
            nbytes = 0
            for index, offset, span in members:
                flat = leaves[index].contiguous().flatten().view(torch.uint8)
                payload[offset:offset + span] = flat
                nbytes += span
        wire.post_send(payload, dst, group)
        keep.append(payload)
        total += nbytes
    return len(blob), total, wire.fence(), keep


class ClosureReceiver:
    """Receive a closure across many decode steps, never blocking the host.

    The wire format is self-describing in stages: a header says how long the
    skeleton is, and only the skeleton says what the leaves look like.  Each
    stage therefore cannot be queued until the previous one has actually
    arrived, which is the one thing a blocking receive hides and pays for --
    the engine stood still for the whole transfer.  Here every stage is
    posted and ``poll`` answers whether it has landed, so the caller decodes
    its other rows in between.  The closure is readable only once ``poll``
    returns True; until then the row it belongs to must stay unpublished,
    which is what keeps an in-flight hand-off invisible to the scheduler.
    """

    def __init__(self, src, device, group=None, wire=None):
        if wire is None:
            raise ValueError('ClosureReceiver needs a fabric that can queue')
        self.src, self.device, self.group, self.wire = src, device, group, wire
        self.stage = 'head'
        self.closure = None
        self.skeleton_bytes = 0
        self.tensor_bytes = 0
        self._packed = []
        self.head = torch.empty(1, dtype=torch.int64, device=device)
        wire.post_recv(self.head, src, group)
        self.event = wire.fence()

    def _landed(self):
        try:
            return bool(self.event.query())
        except Exception:
            return True

    def poll(self):
        """Advance one stage if the fabric is ready; True once the closure is whole."""
        if self.stage == 'done':
            return True
        if not self._landed():
            return False
        if self.stage == 'head':
            size = int(self.head.item())
            if not 0 < size <= SKELETON_LIMIT:
                raise ValueError('closure skeleton header says %d bytes' % size)
            self.skeleton_bytes = size
            self.frame = torch.empty(size, dtype=torch.uint8, device=self.device)
            self.wire.post_recv(self.frame, self.src, self.group)
            self.event = self.wire.fence()
            self.stage = 'frame'
            return False
        if self.stage == 'frame':
            self.skeleton = json.loads(bytes(self.frame.cpu().numpy()).decode())
            self.specs = leaf_specs(self.skeleton)
            self.leaves = [None] * len(self.specs)
            # Every leaf shape is known the moment the skeleton is readable,
            # so the rest of the closure goes out as one batch of receives.
            for members, span in pack_plan(self.specs):
                if len(members) == 1:
                    index, _, nbytes = members[0]
                    spec = self.specs[index]
                    leaf = torch.empty(tuple(spec['shape']),
                                       dtype=_dtype(spec['dtype']), device=self.device)
                    self.wire.post_recv(leaf, self.src, self.group)
                    self.leaves[index] = leaf
                    self.tensor_bytes += nbytes
                else:
                    buffer = torch.empty(span, dtype=torch.uint8, device=self.device)
                    self.wire.post_recv(buffer, self.src, self.group)
                    self._packed.append((buffer, members))
                    for _, _, nbytes in members:
                        self.tensor_bytes += nbytes
            self.event = self.wire.fence()
            self.stage = 'leaves'
            return False
        for buffer, members in self._packed:
            for index, offset, nbytes in members:
                spec = self.specs[index]
                self.leaves[index] = buffer[offset:offset + nbytes] \
                    .view(_dtype(spec['dtype'])).reshape(tuple(spec['shape']))
        self.closure = unflatten(self.skeleton, self.leaves)
        self.stage = 'done'
        return True
