import os
"""Fixed-resource Q6 target and NativeDSpark decode; no arena, prefill operators or second engine.

Build owns storage/descriptors only; canonical weights, Past and TP communicator
remain borrowed. Each round pads inactive rows to the smallest fitting captured graph.
"""
from ops.limits import KERNEL_MAX_BATCH
import ctypes as C
from pathlib import Path
from model.decode_ops import native
from ops.decode.hc_finish import hc_finish
from ops.decode.kv_prepare import kv_prepare, qakv_prepare
from ops.queued import queued

P, U, F = C.c_void_p, C.c_uint32, C.c_float


def _function(lib, name, args, result=C.c_int):
    fn = getattr(lib, name)
    fn.argtypes, fn.restype = args, result
    return queued(fn, args, name, check_status=True)


def _check(rc, op):
    if rc:
        raise RuntimeError(f'{op} failed: {rc}')


class NativeDecode:
    """One serialized target/draft runtime, borrowing weights/Past/TP ownership.

    Startup builds every descriptor and tensor. capture() records verify/seed/draft;
    commit is an explicit native transaction after verify, never a capture side
    effect. Admission seeds CED features; NativeDSpark produces every Q6 window.
    budget_bytes covers owned device storage, not borrowed weights/Past, CANN
    descriptors, graph-pool overhead or ACL pinned host staging (10368*sum(B)).
    """
    def __init__(self, weights, past, *, parallel, metadata, host_tables,
                 capacity, budget_bytes, batches, libraries=None,
                 routed_bank13=None, prepared_weights=None, expert_layers=None, verify_only=False):
        self.verify_only = verify_only
        self.expert_layers = expert_layers
        import json
        import numpy as np
        import torch
        from model.decode_engram import DecodeHash
        batches = tuple(batches)
        if (1 not in batches or len(set(batches)) != len(batches)
                or any(type(b) is not int or not 1 <= b <= KERNEL_MAX_BATCH for b in batches)
                or max(batches) > past.n_slots or not 6 <= capacity <= past.max_seq
                or parallel.world not in (8,16) or (parallel.world==16 and len(expert_layers or ())!=40) or parallel.rank != weights.rank
                or parallel.device != weights.device or not budget_bytes > 0):
            raise ValueError('fixed B1..8, TP8 owners, capacity and explicit budget required')
        self.weights, self.past, self.parallel = weights, past, parallel
        self.capacity, self.limit = capacity, budget_bytes
        self.state, self.current, self.plans = 'building', None, {}
        self.draft_state = {}  # slot -> last accepted receipt, independent of batch row
        self.storage, self.prepared, self.shared = [], {}, {}
        self.w8_prepared = {}
        self.w4_scales = {}  # One encoded scale per projection, shared by all batches.
        # Borrow immutable conversions from the owning prefill engine.
        for (name, dtype), value in (prepared_weights or {}).items():
            original = weights[name]
            if (value.shape != original.shape or value.dtype != dtype
                    or value.device != weights.device or not value.is_contiguous()):
                raise ValueError('invalid borrowed prepared weight: ' + name)
            self.prepared[name, dtype] = value
        self.draft_windows = tuple(past.windows[l] for l in (40,41,42))
        self.draft_slots = tuple(tuple(w.main_kv[slot] for w in self.draft_windows)
                                for slot in range(past.n_slots))
        self.used_bytes = 0
        self.config = json.loads(Path(__file__).with_name('v41_config.json').read_text())
        if self.config['n_layers'] != 40 or set(host_tables) != set(self.config['engram_layer_ids']):
            raise ValueError('all 40 target layers and both canonical Engram tables required')
        self.hasher = DecodeHash(metadata)
        self.host_tables = dict(host_tables)
        root = Path(__file__).resolve().parents[1] / 'ops/decode'
        from ops.decode.backend import decode_paths
        paths = decode_paths(root)
        if libraries is not None:
            paths.update(libraries)
        self.paths = paths
        self.libs = {n:C.CDLL(str(p)) for n,p in paths.items()}
        self.acl = C.CDLL('libmcruntime.so')
        self.stream = torch.cuda.current_stream(weights.device)
        try:
            # Shared transient score bank; prefill/decode are owner-serialized.
            shape = (384,576,5120)
            if routed_bank13 is not None:
                if (tuple(routed_bank13.shape) != shape
                        or routed_bank13.dtype != torch.bfloat16
                        or routed_bank13.device != weights.device
                        or not routed_bank13.is_contiguous()):
                    raise ValueError('invalid borrowed decode expert bank')
                self.shared['routed_bank13'] = routed_bank13
            else:
                self.shared['routed_bank13'] = self.alloc(shape, torch.bfloat16)
            # CPU-only released YaRN formula; no prefill helper or device temporary.
            c = self.config
            def inverse(compressed):
                base = c['compress_rope_theta'] if compressed else c['rope_theta']
                f = 1 / (base ** (np.arange(32,dtype=np.float64)/32))
                if compressed:
                    import math
                    correction = lambda r: 64*math.log(c['original_seq_len']/(r*2*math.pi))/(2*math.log(base))
                    low, high = (max(math.floor(correction(c['beta_fast'])),0),
                                 min(math.ceil(correction(c['beta_slow'])),63))
                    ramp = np.clip((np.arange(32)-low)/max(high-low,1e-3),0,1)
                    f = f/c['rope_factor']*ramp + f*(1-ramp)
                return f.astype(np.float32)
            self.inv_freq = self.alloc((32,),torch.float32)
            self.inv_freq.copy_(torch.from_numpy(inverse(False)))
            self.rope = self.alloc((capacity,32,2),torch.float32)
            # Bounded host staging; all slicing/uploads happen before capture.
            f = inverse(True)
            for start in range(0,capacity,4096):
                angles = np.arange(start,min(start+4096,capacity),dtype=np.float32)[:,None]*f
                rows = np.stack((np.cos(angles),np.sin(angles)),axis=-1)
                self.rope[start:start+len(rows)].copy_(torch.from_numpy(rows))
            if parallel.world==16:
                from model.prefill_config import rotary_frequencies
                for compressed in (False,True):
                    target=self.rope if compressed else self.alloc((capacity,32,2),torch.float32)
                    idx=next(i for i,ratio in enumerate(c['compress_ratios']) if bool(ratio)==compressed)
                    target.copy_(torch.view_as_real(rotary_frequencies(c,idx,capacity,device=weights.device)))
                    if not compressed:self.plain_rope=target
            # MACA projections have no serialized Ascend Cube tiling descriptor.
            for prefix in ('wo_b','draft_vocab','markov','draft_down'):
                for b in batches:
                    self.shared[prefix + '_tiling_%d' % b] = None
            self._prepare_w8()
            for b in batches:
                plan = DecodeBatch(self, b)
                self.plans[b] = plan
            size = max(p.workspace_bytes for p in self.plans.values())
            self.workspace = self.alloc((max(32,size),),torch.uint8)
            self.stream.synchronize()
            self.state = 'idle'
        except BaseException:
            self.close()
            raise

    def alloc(self, shape, dtype):
        import math
        import torch
        n = math.prod(shape)*torch.empty((),dtype=dtype,device='cpu').element_size()
        if self.used_bytes+n > self.limit:
            raise MemoryError(f'decode budget exceeded: {self.used_bytes+n} > {self.limit}')
        value = torch.empty(shape,dtype=dtype,device=self.weights.device)
        self.storage.append(value)
        self.used_bytes += n
        return value

    def _prepare_w8(self):
        """Fixed 710 MiB/rank whitelist, shared by all batch widths and source/attention.

        Startup only; charge the existing explicit budget, never shrink Past or
        consume its reserve. Keep wq_b, shared/routed experts and draft dynamic.
        The SAME native INT8->FP16->FP32*scale->BF16(RINT) kernel fills the cache.
        Weights/scales and these buffers are immutable until graphs are reset.
        """
        import torch
        if self.state != 'building' or self.w8_prepared:
            raise RuntimeError('prepare W8 exactly once before capture')
        specs = [(f'layers.{l}.attn.{name}', shape)
                 for l in range(40)
                 for name, shape in (('wq_a', (1280,5120)), ('wkv', (512,5120)))]
        specs += [(f'layers.{l}.attn.indexer.wq_b', (4096//self.parallel.world,1280))
                  for l in self.config['index_source_layers']]
        required = sum(n*k*2 for _, (n,k) in specs)
        if required != 40*(1280+512)*5120*2+len(self.config["index_source_layers"])*(4096//self.parallel.world)*1280*2:
            raise ValueError('unexpected fixed W8 whitelist geometry')
        if self.used_bytes + required > self.limit:
            raise MemoryError('fixed W8 cache exceeds decode startup budget')
        # Validate ALL canonical inputs before allocating the first cache entry.
        for name, shape in specs:
            w = self.weights[name+'.weight']
            if w.dtype == torch.bfloat16:
                if tuple(w.shape)!=shape or w.device!=self.weights.device or not w.is_contiguous() or w.data_ptr()%32: raise ValueError('invalid BF16 projection: '+name)
                self.w8_prepared[name]=w
                continue
            sc=self.weights[name+'.scale']
            if (tuple(w.shape) != shape or w.dtype != torch.int8
                    or tuple(sc.shape) != (shape[0],1) or sc.dtype != torch.float32
                    or any(t.device != self.weights.device or not t.is_contiguous()
                           or t.data_ptr() % 32 for t in (w,sc))):
                raise ValueError('invalid cached W8 weight/scale: '+name)
        expand = _function(self.libs['gemm'], 'dec_w8_expand', [P]*4+[U]*2)
        with torch.cuda.stream(self.stream):
            for name, shape in specs:
                w = self.weights[name+'.weight']
                if w.dtype == torch.bfloat16:
                    if tuple(w.shape)!=shape or w.device!=self.weights.device or not w.is_contiguous() or w.data_ptr()%32: raise ValueError('invalid BF16 projection: '+name)
                    self.w8_prepared[name]=w
                    continue
                sc=self.weights[name+'.scale']
                dense = self.alloc(shape, torch.bfloat16)
                _check(expand(P(self.stream.cuda_stream), P(w.data_ptr()),
                    P(sc.data_ptr()), P(dense.data_ptr()), *shape), 'startup W8 expand')
                self.w8_prepared[name] = dense

    def routed_scale(self, name):
        """Encode a persisted FP32 expert scale once, outside graph capture.

        The allocation belongs to this decode owner, not individual layer/batch
        plans. Original FP32 scales remain available to the independent prefill
        reader. CANN's temporary conversion result is startup-only.
        """
        import torch
        from ops.maca_quant import encode_scale
        if name in self.w4_scales:
            return self.w4_scales[name]
        if self.state != 'building':
            raise RuntimeError('routed scales must be prepared before capture')
        if not name.endswith('.scale'):
            raise ValueError('expected a routed projection scale name')
        stem = name[:-len('.scale')]
        scale = self.weights[name]
        weight = self.weights[stem+'.weight']
        bias = self.weights[stem+'.hp_bias']
        e = 128 if stem.startswith('mtp.') else 384
        if stem.endswith('.ffn.w13'):
            kp,n = 5120,576
        elif stem.endswith('.ffn.w2'):
            kp,n = 320,5120
        else:
            raise ValueError('not a routed expert projection')
        nz = weight.dtype == torch.int8
        wspec = ((e,kp,n//2),torch.int8) if nz else ((e,kp,n//8),torch.int32)
        for value,shape,dtype in ((scale,(e,n),torch.float32),
                                  (weight,*wspec),
                                  (bias,(e,n),torch.float32)):
            if (tuple(value.shape)!=shape or value.dtype!=dtype
                    or value.device!=self.weights.device or not value.is_contiguous()
                    or value.data_ptr()%32):
                raise ValueError('incompatible persisted routed NZ projection: '+stem)
        out = self.alloc((e,1,n),torch.int64)
        with torch.cuda.stream(self.stream):
            encoded = encode_scale(scale.reshape(-1))
            out.copy_(encoded.reshape(e,1,n))
        self.w4_scales[name] = out
        return out

    def weight(self, name, dtype):
        value = self.weights[name]
        if value.dtype == dtype:
            return value
        key = (name,dtype)
        if key not in self.prepared:
            out = self.alloc(tuple(value.shape),dtype)
            out.copy_(value)
            self.prepared[key] = out
        return self.prepared[key]

    @property
    def budget(self):
        return dict(device_bytes=self.used_bytes, limit_bytes=self.limit,
                    pinned_engram_bytes=10368*sum(self.plans),
                    workspace_bytes=self.workspace.numel(),
                    w8_cache_bytes=sum(t.numel()*t.element_size() for t in self.w8_prepared.values()),
                    w4_scale_bytes=sum(t.numel()*t.element_size() for t in self.w4_scales.values()),
                    excludes='borrowed weights/Past/transport, graph pools, CANN descriptors')

    def _idle(self):
        if self.state != 'idle':
            raise RuntimeError('decode requires idle state; finish/discard the pending window')

    def capture(self):
        """Startup only, all TP ranks in identical B order, on the owning stream.

        Warm/capture dummy inactive rows. No canonical Past writes occur. Graph
        replay is the only production verify path; there is no eager fallback.
        """
        import torch
        self._idle()
        if any(p.graph is not None for p in self.plans.values()):
            raise RuntimeError('capture exactly once before serving')
        self.state = 'capturing'
        try:
            torch.cuda.synchronize()
            # Build may run on the default stream; capture must own a side stream.
            build_stream = self.stream
            self.stream = torch.cuda.Stream(device=self.weights.device)
            self.stream.wait_stream(build_stream)
            with torch.cuda.stream(self.stream):
                for p in self.plans.values():
                    p.stage(((0,)*6,)*p.batch,(-1,)*p.batch,(0,)*p.batch,(0,)*p.batch,((),)*p.batch)
                    p.prefetch.upload(self.stream)
                    p.checked.zero_()
                    for name,run in (('graph',p.verify),('seed_graph',p.seed),
                                     ('draft_graph',p.propose),('sample_graph',p.sample)):
                        run()
                        self.stream.synchronize()
                        graph = torch.cuda.CUDAGraph()
                        setattr(p,name,graph)
                        with torch.cuda.graph(graph,stream=self.stream):
                            run()
                    self.stream.synchronize()
                    p.drain(completed_stream=self.stream.cuda_stream)
                    print(f"DECODE_CAPTURE rank={self.parallel.rank} batch={p.batch} free={torch.cuda.mem_get_info()[0]} alloc={torch.cuda.memory_allocated()} reserved={torch.cuda.memory_reserved()}", flush=True)
            self.state = 'idle'
        except BaseException:
            self.state = 'failed'
            raise
        finally:
            torch.cuda.synchronize()
        return self

    def sample_prefill(self, logits, temperature, *, producer_stream):
        """Same nucleus policy for the first token, using startup B1 resources."""
        import torch
        self._idle()
        p = self.plans[1]
        self.stream.wait_stream(producer_stream)
        with torch.cuda.stream(self.stream):
            shard = 129280 // self.parallel.world
            lo = self.parallel.rank * shard
            p.head.logits.copy_(logits.reshape(-1, 129280)[-1:, lo:lo + shard].expand(6, -1))
            p.temp.fill_(temperature)
            p.end_bias.zero_()
            p.sample_graph.replay()
            p.host_sample.copy_(p.greedy, non_blocking=True)
        self.stream.synchronize()
        token = int(p.host_sample[0, 0])
        if not 0 <= token < 129280:
            raise RuntimeError('invalid prefill sample')
        return token

    def seed_prefill(self, *, slot, anchor, main_hidden, producer_stream):
        """Admit the canonical CED tail, right-shifted into draft rings.

        main_hidden is borrowed BF16 [T,15360], right-aligned for short prompts.
        The producer stream is explicit: the prefill lane need not be current.
        Reuse the B1 Q6 seed graph in chunks; never run a prefill operator here.
        Synthetic seed metadata describes already committed prompt rows, not a
        target commit. No Past cursor is advanced by this operation.
        """
        import torch
        self._idle()
        p = self.plans[1]
        if p.seed_graph is None or p.draft_graph is None:
            raise RuntimeError('capture all decode graphs before admission')
        if (type(slot) is not int or not 0 <= slot < self.past.n_slots
                or slot in self.past.free_slots or slot in self.past.replay_pending
                or slot in self.draft_state or type(anchor) is not int
                or not 0 <= anchor < 129280):
            raise ValueError('one newly admitted hot slot and valid anchor required')
        end = self.past.pos[slot]
        count = min(end,128)
        if (end < 1 or main_hidden.ndim != 2 or main_hidden.shape[1] != 15360
                or main_hidden.shape[0] < count or main_hidden.dtype != torch.bfloat16
                or main_hidden.device != self.weights.device):
            raise ValueError('complete canonical CED feature tail required')
        self.state = 'failed'
        self.stream.wait_stream(producer_stream)
        with torch.cuda.stream(self.stream):
            # A recycled slot must not retain an earlier request's draft history.
            for ring in self.draft_slots[slot]:
                ring.zero_()
            base = end-count
            for offset in range(0,count,6):
                n = min(6,count-offset)
                p.features.zero_()
                lo = main_hidden.shape[0]-count+offset
                p.feature_rows[n].copy_(main_hidden[lo:lo+n])
                receipt = [slot,base+offset,n,anchor,1,0,0,0]
                p.checked_view[0] = receipt
                p.checked.copy_(p.host_checked,non_blocking=True)
                p.seed_graph.replay()
                # The same pinned staging buffer is reused by the next chunk.
                self.stream.synchronize()
        self.draft_state[slot] = receipt
        self.state = 'idle'

    def export_draft(self, slot):
        """The row's draft receipt with its slot stripped; rings live in Past.

        The three DSpark draft rings are Past windows 40..42, so a Past closure
        already carries this row's draft history.  All that remains outside
        Past is the receipt, and the slot id inside it is a local coordinate:
        it is dropped here and re-stamped by import_draft for the new slot.
        """
        self._idle()
        if slot not in self.draft_state:
            raise ValueError('only an admitted hot slot has a draft receipt')
        tail = [int(x) for x in list(self.draft_state[slot])[1:]]
        if len(tail) != 7 or tail[0]+tail[1] != self.past.pos[slot]:
            raise ValueError('a transferable row must hold a committed receipt')
        return tail

    def import_draft(self, slot, tail):
        """Re-stamp an exported receipt onto a slot holding its closure.

        Pairs with export_draft: the Past closure must already be imported, so
        the receipt is checked against this slot's cursor before it is trusted.
        """
        self._idle()
        tail = [int(x) for x in tail]
        if (type(slot) is not int or not 0 <= slot < self.past.n_slots
                or slot in self.past.free_slots or slot in self.past.replay_pending
                or slot in self.draft_state or len(tail) != 7
                or tail[0]+tail[1] != self.past.pos[slot]
                or not 1 <= tail[1] <= 6 or not 0 <= tail[2] < 129280
                or tail[3] != 1 or tail[4]):
            raise ValueError('one hot slot with an imported closure and committed receipt required')
        self.draft_state[slot] = [slot]+tail

    def release(self, slot):
        self._idle()
        self.draft_state.pop(slot,None)

    def begin(self, *, slots, history_tokens, temps=None, thinking=None):
        """Generate Q6 internally, then prepare CPU Engram hashes for verify.

        The only token source is the captured NativeDSpark proposal graph.
        D2H uses startup pinned storage; Engram currently requires host IDs.
        """
        import torch
        self._idle()
        slots = tuple(slots)
        live = len(slots)
        width = min((b for b in self.plans if 0 < live <= b), default=None)
        p = self.plans.get(width)
        if p is None or p.graph is None or p.draft_graph is None:
            raise RuntimeError('batch must have a startup-captured graph group')
        histories = tuple(tuple(r) for r in history_tokens)
        if (len(histories) != len(slots) or len(set(slots)) != len(slots)
                or any(type(s) is not int or not 0 <= s < self.past.n_slots for s in slots)):
            raise ValueError('one distinct valid slot and history per row required')
        starts = tuple(self.past.pos[s] for s in slots)
        receipts = []
        for slot,start,hist in zip(slots,starts,histories):
            row = self.draft_state.get(slot)
            if (slot in self.past.free_slots or slot in self.past.replay_pending
                    or row is None or row[1]+row[2] != start
                    or len(hist) != min(start,3)
                    or any(type(t) is not int or not 0 <= t < 129280 for t in hist)
                    or start+6 > self.capacity
                    or self.past.pt.n_alloc(slot)*self.past.page_tokens < start+6):
                raise ValueError('decode requires seeded hot slots, reserved Q6 pages and exact history')
            receipts.append(row)
        pad = width - live
        receipts.extend([[-1,0,0,0,0,0,0,0]] * pad)
        self.current, self.state = p, 'staging'
        try:
            self.stream.wait_stream(torch.cuda.current_stream(self.weights.device))
            with torch.cuda.stream(self.stream):
                p.checked_view[:] = receipts
                p.checked.copy_(p.host_checked,non_blocking=True)
                p.draft_graph.replay()
                p.host['tokens'].copy_(p.draft.ids,non_blocking=True)
            self.stream.synchronize()
            tokens = tuple(tuple(r) for r in p.host_views['tokens'].tolist())
            if any(row[0] != receipt[3] or any(not 0 <= t < 129280 for t in row)
                   for row,receipt in zip(tokens[:live],receipts)):
                raise RuntimeError('NativeDSpark returned invalid Q6 IDs')
            with torch.cuda.stream(self.stream):
                p.stage(tokens[:live]+((0,)*6,)*pad, slots+(-1,)*pad, starts+(0,)*pad,
                        (1,)*live+(0,)*pad, histories+((),)*pad,
                        temps=None if temps is None else tuple(temps)+(0.,)*pad,
                        thinking=None if thinking is None else tuple(thinking)+(None,)*pad)
            self.state = 'prepared'
        except BaseException:
            self.state = 'failed'
            raise
        return p

    def verify(self):
        import torch
        if self.state != 'prepared':
            raise RuntimeError('begin before verify')
        self.state = 'failed'
        with torch.cuda.stream(self.stream):
            p = self.current
            if max(p.starts) + 6 > self.capacity:
                raise RuntimeError('verify window exceeds capacity')
            # Publish staged Engram rows before their captured consumers.
            p.prefetch.upload(self.stream)
            p.graph.replay()
        self.state = 'verified'
        return self.current.result

    def commit(self):
        """Submit exactly once; finish() is mandatory before any Past consumer."""
        import torch
        if self.state != 'verified':
            raise RuntimeError('verify before accepted-prefix commit')
        self.state = 'failed'
        with torch.cuda.stream(self.stream):
            self.current.commit(P(self.stream.cuda_stream))
        self.state = 'committing'

    def finish(self):
        """D2H at acceptance boundary, batch-wide validation, host pos mirror."""
        import torch
        if self.state != 'committing':
            raise RuntimeError('commit before finish')
        p = self.current
        self.state = 'failed'
        with torch.cuda.stream(self.stream):
            p.host_checked.copy_(p.checked,non_blocking=True)
        self.stream.synchronize()
        rows = p.checked_view.tolist()
        # Validate the complete receipt before updating ANY host cursor.
        for row,slot,start in zip(rows,p.slots,p.starts):
            if slot == -1:
                if row[0] != -1 or row[1] or row[2] or row[4] or row[5]:
                    raise RuntimeError(f'inactive row published a receipt: {row}')
                continue
            if (row[5] or row[0] != slot or row[1] != start or row[4] != 1
                    or not 1 <= row[2] <= 6 or not 0 <= row[3] < 129280
                    or self.past.pos[slot] != start):
                raise RuntimeError(f'decode commit receipt failed: {rows}')
        # Seed accepted target features before any target scratch is reused.
        with torch.cuda.stream(self.stream):
            p.seed_graph.replay()
        rows = [row for row in rows if row[4]]
        for row in rows:
            self.past.pos[row[0]] = row[1]+row[2]
            self.draft_state[row[0]] = row
        p.drain(completed_stream=self.stream.cuda_stream)
        self.current, self.state = None, 'idle'
        return rows

    def discard(self):
        """Drop an uncommitted verify; never discard a submitted commit receipt."""
        if self.state not in ('prepared','verified','staging'):
            raise RuntimeError('only an uncommitted window may be discarded')
        self.stream.synchronize()
        self.current.drain(completed_stream=self.stream.cuda_stream)
        self.current, self.state = None, 'idle'

    def close(self):
        if self.state == 'closed':
            return
        self.stream.synchronize()
        for plan in reversed(tuple(self.plans.values())):
            plan.close()
        self.plans.clear()
        self.draft_state.clear()
        self.draft_windows = self.draft_slots = ()
        self.current, self.state = None, 'closed'
        self.storage.clear()
        self.prepared.clear()
        self.shared.clear()
        self.w8_prepared.clear()
        self.w4_scales.clear()
        self.workspace = self.inv_freq = self.rope = None
        self.host_tables.clear()
        self.weights = self.past = self.parallel = self.hasher = None


class DecodeBatch:
    """Fixed addresses for one batch; no owning weights, Past or transport."""
    def __init__(self, owner, batch):
        import torch
        from model.decode_source import Source, source_resource_specs
        from model.decode_engram import NativeEngram, EngramPrefetch, engram_resource_specs
        from model.decode_head import NativeHead, NativeDSpark, dspark_resource_specs
        from ops.decode.window import Commit, commit_resource_specs
        self.owner, self.batch, self.graph = owner, batch, None
        self.layers, self.sources, self.engrams, self.targets = [], {}, {}, {}
        self.head = self.draft = None
        self.seed_graph = self.draft_graph = self.sample_graph = None
        self.shared_stream = torch.cuda.Stream(device=owner.weights.device)
        self.hc_stream = torch.cuda.Stream(device=owner.weights.device)
        self.engram_stream = torch.cuda.Stream(device=owner.weights.device)
        owner.plans[batch] = self
        o, b, r = owner, batch, batch*6
        c, past, parallel = o.config, o.past, o.parallel
        bf, fp, ix = torch.bfloat16, torch.float32, torch.int64
        a = o.alloc
        norm, attn, gemm, window = (o.libs[k] for k in ('norm','attention','gemm','window'))
        self.tokens, self.meta = a((b,6),ix), a((b,8),ix)
        self.slot_ids, self.start, self.active = (a((b,),ix) for _ in range(3))
        self.greedy, self.result, self.checked = a((b,6),ix), a((b,8),ix), a((b,8),ix)
        # Sampling state. temp[B] is per-request (0 = greedy, reproducing the
        # greedy kernel token for token); sample_seed[1] is the shared draw
        # counter, identical on every rank and bumped inside the graph.
        self.temp, self.sample_seed = a((b,),fp), a((1,),torch.int32)
        self.end_bias = a((b,6),fp)
        self.end_bias.zero_()
        self.temp.zero_()
        self.sample_seed.fill_(1)
        # A single pinned transfer publishes the complete verify descriptor.
        # Each view starts on the backend-required 32-byte boundary.
        fields = (('tokens','tokens'),('meta','meta'),('slots','slot_ids'),
                  ('start','start'),('active','active'),('temp','temp'),('end_bias','end_bias'))
        layout = [(key,name,getattr(self,name)) for key,name in fields]
        size = sum((t.numel()*t.element_size()+31)//32*32 for _,_,t in layout)
        device = a((size,),torch.uint8)
        host = torch.empty(size,dtype=torch.uint8,device='cpu',pin_memory=True)
        self.host = {}; offset = 0
        for key,name,t in layout:
            n = t.numel()*t.element_size()
            view = device.narrow(0,offset,n).view(t.dtype).view_as(t)
            view.copy_(t)
            setattr(self,name,view)
            self.host[key] = host.narrow(0,offset,n).view(t.dtype).view(t.shape)
            offset += (n + 31)//32*32
        self.host_checked = torch.empty((b,8),dtype=ix,device='cpu',pin_memory=True)
        self.host_views = {k:t.numpy() for k,t in self.host.items()}
        self.checked_view = self.host_checked.numpy()
        self.uploads = tuple((t,self.host[k]) for k,t in (
            ('tokens',self.tokens),('meta',self.meta),('slots',self.slot_ids),
            ('start',self.start),('active',self.active),('temp',self.temp),
            ('end_bias',self.end_bias)))
        self._all_uploads = self.uploads
        self._packed_upload = ((device,host),)
        self.features = a((r,15360),bf)
        self.feature_rows = {n:self.features[:n] for n in range(1,7)}
        hidden, alternate = a((r,20480),bf), a((r,20480),bf)
        pre, freq = a((r,4),fp), a((r,32,2),fp)
        self.hidden, self.freqs, self.legacy_pre = hidden, freq, a((b,6,8),fp)
        pre.zero_()
        pre[:,0].fill_(1.)
        self.events = tuple(torch.cuda.Event() for _ in range(4))
        scratch = dict(o.shared,normalized=a((r,5120),bf))
        transient = {}
        def resources(specs, supplied, persistent=()):
            out = dict(supplied)
            for name,(shape,dtype) in specs.items():
                if name in out:
                    continue
                key = (name,shape,dtype)
                if name in persistent:
                    out[name] = a(shape,getattr(torch,dtype))
                else:
                    if key not in transient:
                        transient[key] = a(shape,getattr(torch,dtype))
                    out[name] = transient[key]
            return out
        # Dedicated per-query HSI pool: live from layer 20 through layer 36.
        self.candidate_rows = a((b,6,16384),ix)
        _src_mt = (b * 6 + 15) // 16
        if getattr(o.weights, 'allow_w8a8', True):
            self._src_d12 = (
                a((80, _src_mt, 64, 16), torch.int8),
                a((b * 6,), fp),
                a((20, _src_mt, 64, 16), torch.int8),
                a((b * 6,), fp),
                a((8 if b * 6 <= 32 else 2, max(32, b * 6), 5120), fp),
            )
            self._src_fp8 = None
        else:
            self._src_d12 = None
            scratch['fp8_norm_xp'] = a((160, _src_mt, 64, 16), torch.uint8)
            scratch['fp8_norm_xs'] = a((b * 6,), fp)
            scratch['fp8_qn_xp'] = a((40, _src_mt, 64, 16), torch.uint8)
            scratch['fp8_qn_xs'] = a((b * 6,), fp)
            scratch['fp8_part'] = a((8 if b * 6 <= 48 else 2, max(32, b * 6), 5120), fp)
            self._src_fp8 = (
                scratch['fp8_norm_xp'],
                scratch['fp8_norm_xs'],
                scratch['fp8_qn_xp'],
                scratch['fp8_qn_xs'],
                scratch['fp8_part'],
            )
        for layer in range(40):
            view = past.views[layer]
            source = None
            if view.mode in ('full','reindex'):
                canonical = past.sources[view.kv_source_layer]
                borrowed = self.sources.get(view.kv_source_layer) if view.mode == 'reindex' else None
                width = ((o.capacity+view.ratio-1)//view.ratio+7)//8*8
                if view.mode == 'reindex':
                    width = 16384
                specs = source_resource_specs(world=o.parallel.world,batch=b,ratio=view.ratio,score_width=width,
                                              reindex=borrowed is not None)
                supplied = dict(hidden=scratch['normalized'],slots=self.slot_ids,start=self.start,
                    active=self.active,index_bank=canonical.index_pool.data,table=past.pt.table)
                # Source scoring/reduction/selection finishes before this layer's
                # FFN expands experts on the same stream. Only selected IDs and
                # pending rows survive; those remain separate persistent storage.
                score_bank = o.shared['routed_bank13'].view(-1).view(fp)
                score_count = b*6*width
                if 2*score_count > score_bank.numel():
                    raise ValueError('decode scores exceed shared expert scratch')
                supplied.update(
                    local_scores=score_bank[:score_count].view(b,6,width),
                    scores=score_bank[score_count:2*score_count].view(b,6,width))
                if view.ratio == 2:
                    supplied.update(carry_values=canonical.kv_state,carry_scores=canonical.score_state)
                tensors = resources(specs,supplied,('pending','index_pending','values','gates',
                                                       'selected','token_freqs','group_freqs'))
                prefix = f'layers.{layer}.attn.'
                names = {'q_norm':'q_norm.weight'}
                if borrowed is None:
                    names.update(c_norm='compressor.norm.weight',i_norm='indexer.k_norm.weight')
                    if view.ratio == 2:
                        names.update(c_wkv='compressor.wkv.weight',c_wgate='compressor.wgate.weight')
                prepared = {k:o.weight(prefix+name,fp) for k,name in names.items()}
                source = Source(o.weights,layer,tensors,prepared,batch=b,ratio=view.ratio,
                    score_width=width,norm_library=norm,gemm_library=gemm,eps=c['norm_eps'],
                    borrowed=borrowed,w8_prepared=o.w8_prepared,scratch_pages=canonical.index_pool.reserve,
                    candidate_rows=self.candidate_rows if layer >= c['candidate_source_layer'] else None,
                    produce_candidates=layer == c['candidate_source_layer'], parallel=o.parallel, d12_scratch=self._src_d12, fp8_scratch=self._src_fp8)
                self.sources[layer] = source
            compressed = None
            layer_freq = freq
            if view.ratio:
                kv, index = self.sources[view.kv_source_layer], self.sources[view.index_source_layer]
                compressed = dict(bank=past.sources[view.kv_source_layer].ckv_pool.data,
                    table=past.pt.table,compressed_pending=kv.pending,ids=index.selected)
                layer_freq = index.token_freqs
            if layer in c['engram_layer_ids']:
                specs = engram_resource_specs(batch=b,world=o.parallel.world)
                eh = hidden.view(r,4,5120)
                # Packed rows must survive host staging of BOTH Engram layers.
                et = resources(specs,dict(hidden=eh,out=eh),('packed',))
                prefix = f'layers.{layer}.engram.'
                key = ('engram_qk',layer)
                if key not in o.prepared:
                    qk = a((4,5120),fp)
                    torch.mul(o.weight(prefix+'q_weight',fp),
                              o.weight(prefix+'k_weight',fp),out=qk)
                    o.prepared[key] = qk
                engram = NativeEngram(o.weights,layer,o.hasher,o.host_tables[layer],et,
                    {'qk':o.prepared[key]},batch=b,norm_library=norm,acl=o.acl,
                    parallel=parallel,eps=c['norm_eps'])
                self.engrams[layer] = engram
            # Keep the last three full HC states for the public DSpark boundary.
            output = a((r,20480),bf) if layer in c['dspark_target_layer_ids'] else alternate
            target = TargetLayer(o.weights,c,layer=layer,batch=b,parallel=parallel,
                past=past.windows[layer],x=hidden,incoming=pre,output=output,freqs=layer_freq,
                slots=self.slot_ids,start=self.start,active=self.active,norm_library=norm,
                attention_library=attn,gemm_library=gemm,scratch=scratch,compressed=compressed,
                allocator=a,prepare_weight=o.weight,w8_prepared=o.w8_prepared,
                prepare_routed_scale=o.routed_scale, ep_layer=None if o.expert_layers is None else o.expert_layers[layer],
                wo_b_tiling=o.shared['wo_b_tiling_%d' % b],
                query_latent=self.sources[layer].query_latent if layer in self.sources else None,
                query_latent_fp8=(getattr(self.sources[layer], 'fp8_qn_packed', False) if layer in self.sources else False))
            self.layers.append(target)
            hidden, alternate, pre = output, hidden, target.pre
            if layer in c['dspark_target_layer_ids']:
                self.targets[layer] = (hidden,pre)
        self.prefetch = EngramPrefetch(self.engrams,
            {layer:a((4,),ix) for layer in self.engrams},torch.cuda.Event(),o.acl)
        self.head = NativeHead(o.weights,world=o.parallel.world,batch=b,hidden=hidden.view(b*6,20480),pre=pre,
            norm_weight=a((5120,),fp),normalized=a((r,5120),bf),logits=a((r,129280//o.parallel.world),fp),
            norm_library=norm,eps=c['norm_eps'],
            projection_input=(a((r,5120),fp)
                              if o.weights['head.weight'].dtype == fp else None))
        from ops.decode.sampling import TopPSampler
        self.top_p = TopPSampler(b, a, parallel, self.temp, self.sample_seed,
                                self.end_bias, self.greedy)
        self.host_sample = torch.empty((b,6), dtype=ix, device='cpu', pin_memory=True)
        accept = _function(window,'dec_accept',[P]*5+[U]*2)
        self.accept_fn = accept
        self.accept_args = tuple(P(t.data_ptr()) for t in
            (self.tokens,self.greedy,self.meta,self.result))+(b,past.n_slots)
        # Draft direct projections use small explicit quantized scratch.
        self.draft = None
        if not o.verify_only:
            draft_resources = {}
            for key,(shape,dtype) in dspark_resource_specs(b,o.weights,world=parallel.world).items():
                if key in draft_resources:
                    continue
                if key.startswith(('dense:', 'fp:')):
                    # Immutable, identically initialized before any graph capture.
                    shared_key = 'draft:' + key
                    if shared_key not in o.shared:
                        o.shared[shared_key] = (o.weight(key[3:],dtype)
                                               if key.startswith('fp:') else a(shape,dtype))
                    draft_resources[key] = o.shared[shared_key]
                else:
                    draft_resources[key] = a(shape,dtype)
            comm = parallel.comm.value if isinstance(parallel.comm, P) else parallel.comm
            self.draft = NativeDSpark(o.weights,batch=b,features=self.features,
                result=self.checked,windows=o.draft_windows,resources=draft_resources,
                norm_library=norm,window_library=window,
                parallel=parallel,comm=comm,all_gather=C.cast(parallel.lib.mcclAllGather,P).value,
                config=c,wo_b_tiling=o.shared['wo_b_tiling_%d' % b],
                draft_vocab_tiling=o.shared['draft_vocab_tiling_%d' % b],
                markov_tiling=o.shared['markov_tiling_%d' % b],
                draft_down_tiling=o.shared['draft_down_tiling_%d' % b],
                prepare_routed_scale=o.routed_scale)
        spec = commit_resource_specs(b,40,4)
        descriptors = a(spec['descriptors'][0],ix)
        host_descriptors = torch.empty(spec['host_descriptors'][0],dtype=ix,device='cpu')
        self.commit = Commit(self.result,past.pos_dev,past.pt.table,descriptors,host_descriptors,
            self.checked,windows=[(past.windows[l],t.pending_kv) for l,t in enumerate(self.layers)],
            sources=[(past.sources[l],self.sources[l]) for l in c['kv_source_layers']],
            page_tokens=past.page_tokens,max_seq=past.max_seq,library=o.paths['window'])
        descriptors.copy_(host_descriptors)
        self.workspace_bytes = max([self.head.workspace_bytes,0 if self.draft is None else self.draft.workspace_bytes]+
            [x.workspace_bytes for x in self.layers]+[x.workspace_bytes for x in self.sources.values()]+
            [x.workspace_bytes for x in self.engrams.values()])

    def stage(self, tokens, slots, starts, active, histories, temps=None, thinking=None):
        self.slots, self.starts = slots, starts
        if temps is None:
            temps = (0.,)*self.batch
        if len(temps) != self.batch or any(not 0. <= float(t) < 100. for t in temps):
            raise ValueError('one finite non-negative temperature per batch row')
        if thinking is not None and len(thinking) != self.batch:
            raise ValueError('one thinking state per batch row required')
        bias = ([state.preview(ids) if enabled else [0.0]*6
                 for state,ids,enabled in zip(thinking,tokens,active)]
                if thinking is not None else [[0.0]*6 for _ in range(self.batch)])
        self.host_views['end_bias'][:] = bias
        for key,value in (('tokens',tokens),('slots',slots),('start',starts),
                          ('active',active),('temp',temps)):
            self.host_views[key][:] = value
        meta = self.host_views['meta']
        meta.fill(0)
        meta[:,0],meta[:,1],meta[:,2] = slots,starts,active
        uploads = self._packed_upload if self.uploads is self._all_uploads else self.uploads
        for device,host in uploads:
            device.copy_(host,non_blocking=True)
        self.prefetch.stage(tokens,starts,histories)

    def seed(self):
        self.draft.seed(self.owner.workspace)

    def propose(self):
        # NativeDSpark owns the single prepare that refreshes IDs/phases after
        # rebatching. It does not publish seed KV; seed has its own prepare.
        self.draft.propose(self.owner.workspace)

    def verify(self):
        import torch
        o = self.owner
        native(o.libs['window'], 'dec_window_prepare',
               (self.meta,o.inv_freq,self.freqs,self.legacy_pre), self.batch)
        if o.parallel.world==16:
            native(o.libs['window'],'dec_window_phase_table',(self.meta,o.plain_rope,self.freqs),self.batch,len(o.plain_rope))
        native(o.libs['window'], 'dec_embed_shard',
               (self.tokens,self.meta,o.weights['embed.weight'],self.hidden),
               self.batch,129280//o.parallel.world,o.weights.rank*(129280//o.parallel.world))
        o.parallel.sum(self.hidden)
        for layer in self.layers:
            if layer.layer in (37,38,39):
                native(o.libs['norm'], 'dec_ds_features',
                       (layer.am['x'],self.features), self.batch,layer.layer-37)
            if layer.layer in self.engrams:
                self.prefetch.run_device(layer.layer, o.workspace)
            layer.execute(o.workspace, self.sources.get(layer.layer),
                          self.shared_stream, self.hc_stream, self.events, o)
        self.head.run(self.owner.workspace)
        self.sample()
        stream = P(torch.cuda.current_stream(self.owner.weights.device).cuda_stream)
        _check(self.accept_fn(stream,*self.accept_args),'accept')

    def sample(self):
        self.top_p.sample(self.head.logits)

    def drain(self, *, completed_stream=None):
        for engram in self.engrams.values():
            engram.drain(completed_stream=completed_stream)

    def close(self):
        for name in ('graph','seed_graph','draft_graph','sample_graph'):
            graph = getattr(self,name,None)
            if graph is not None:
                graph.reset()
                setattr(self,name,None)
        for component in [self.draft,self.head,*reversed(self.layers),*reversed(tuple(self.sources.values())),
                          *reversed(tuple(self.engrams.values()))]:
            if component is not None:
                component.close()
        # Returned plans may outlive the runtime; drop tensors and closure cycles.
        self.__dict__.clear()
        self.graph = self.seed_graph = self.draft_graph = self.sample_graph = None
        self.top_p = None
        self.head = self.draft = None
        self.layers, self.sources, self.engrams = [], {}, {}


class TargetLayer:
    """Fixed Q6 target-layer storage; all plans are built before graph capture.

    A runtime owns x/incoming/output, canonical Past, and the shared scratch
    dictionary. Layers execute serially; scratch must never be used concurrently.
    bind() partitions the caller workspace for concurrent expert branches.
    This is target attention+FFN, not Engram/source staging or a draft decoder.
    """
    def __init__(self, weights, config, *, layer, batch, parallel, past,
                 x, incoming, output, freqs, slots, start, active,
                 norm_library, attention_library, gemm_library, scratch,
                 compressed=None, allocator=None, prepare_weight=None, wo_b_tiling=None,
                 w8_prepared=None, prepare_routed_scale=None, query_latent=None, ep_layer=None, query_latent_fp8=False):
        self.ep_layer = ep_layer
        import torch
        from ops.decode.gemm import Matmul, W8Matmul
        from ops.decode.w4a8 import W4A8GroupedMatmul
        from ops.decode.wo_b import WoB
        from ops.decode.hc_project import HCProject
        if not 1 <= batch <= KERNEL_MAX_BATCH or not 0 <= layer < config['n_layers']:
            raise ValueError('invalid fixed target layer')
        if parallel.world not in (8,16) or x.device != parallel.device:
            raise ValueError('target layer requires its owning TP8 device')
        self.heads=h=64//parallel.world; self.mid=2304//parallel.world
        self.batch, self.config, self.parallel = batch, config, parallel
        self.norm, self.attention, self.gemm = norm_library, attention_library, gemm_library
        from ops.native_lib import library
        self.hc_fused=library('libfork.so');self.route_kernel=library('libr24_route.so')
        self.layer, self.projections = layer, []
        self.storage, self.scratch = [], scratch
        self.closed = False
        t, pairs, device = batch * 6, batch * 36, x.device
        bf, fp, i64 = torch.bfloat16, torch.float32, torch.int64
        def alloc(shape, dtype=bf, name=None):
            shape = tuple(shape)
            if name is not None and name in scratch:
                value = scratch[name]
                if tuple(value.shape) != shape or value.dtype != dtype or value.device != device:
                    raise ValueError('incompatible decode scratch: '+name)
            else:
                value = (torch.empty(shape, dtype=dtype, device=device) if allocator is None
                         else allocator(shape, dtype))
                if name is not None:
                    scratch[name] = value
            self.storage.append(value)
            return value
        def weight(name, dtype=None, shape=None):
            value = weights[name]
            if value.device != device or not value.is_contiguous():
                raise ValueError('weight device/layout mismatch: '+name)
            if dtype is not None and value.dtype != dtype:
                value = (value.to(dtype=dtype) if prepare_weight is None
                         else prepare_weight(name, dtype))
            if shape is not None:
                value = value.view(shape)
            self.storage.append(value)
            return value
        def keep(plan):
            self.projections.append(plan)
            return plan
        def linear(src, name, dst):
            w = weight(name+'.weight')
            if w8_prepared is not None and name in w8_prepared:
                dense = w8_prepared[name]
                if (w.dtype not in (torch.int8,bf) or dense.shape != w.shape
                        or dense.dtype != bf or dense.device != device
                        or not dense.is_contiguous() or dense.data_ptr() % 32):
                    raise ValueError('invalid prepared W8 binding: '+name)
                return keep(Matmul(src, dense, dst))
            if w.dtype == torch.int8:
                sc = weight(name+'.scale', bf)
                projected = (alloc(tuple(dst.shape), name='w8_projected')
                             if dst.dtype == fp else None)
                return keep(W8Matmul(src, w, sc, dst, projected=projected))
            if w.dtype != src.dtype:
                raise ValueError('unexpected unquantized projection dtype: '+name)
            return keep(Matmul(src, w, dst))
        prefix = f'layers.{layer}.'
        def hc(kind, value):
            m = dict(x=value,
                stats=alloc((t,),fp,name='hc_stats'),
                z=alloc((t,24),fp,name='hc_z'),
                pre=alloc((t,4),fp), post=alloc((t,4),fp,name='hc_post'),
                comb=alloc((t,4,4),fp,name='hc_comb'),
                weight=weight(prefix+f'hc_{kind}_fn',fp,(24,20480)),
                scale=weight(prefix+f'hc_{kind}_scale',fp,(3,)),
                base=weight(prefix+f'hc_{kind}_base',fp,(24,)))
            return m, keep(HCProject(m['x'],m['weight'],m['z'],m['stats'],
                                     eps=config['norm_eps']))
        try:
            middle = alloc((t,20480),name='attention_residual')
            self.am, self.ah = hc('attn',x)
            self.fm, self.fh = hc('ffn',middle)
            normed = alloc((t,5120),name='normalized')
            def residual(src, pre, mix, dst, norm):
                return dict(x=src,pre=pre,post=mix['post'],comb=mix['comb'],
                    norm_weight=weight(prefix+norm,fp),normed=normed,out=dst)
            self.ar = residual(x,incoming,self.am,middle,'attn_norm.weight')
            self.fr = residual(middle,self.am['pre'],self.fm,output,'ffn_norm.weight')
            self.pre = self.fm['pre']
            a = dict(qr=alloc((t,1280),name='qr'),
                qn=query_latent if query_latent is not None else alloc((t,1280),name='qn'),
                qraw=alloc((t,h*512),name='qraw'), q=alloc((t,h,512),name='q'),
                kr=alloc((t,512),name='kr'), kv=alloc((t,512)),
                ao=alloc((t,h,512),name='ao'), inv=alloc((t,h,512),name='inv'),
                freq=freqs, ring=past.main_kv, slots=slots, start=start, active=active,
                q_norm=weight(prefix+'attn.q_norm.weight',fp),
                kv_norm=weight(prefix+'attn.kv_norm.weight',fp),
                sink=weight(prefix+'attn.attn_sink',fp))
            self.ratio = int(config['compress_ratios'][layer])
            self.mma_attn = (h == 4)
            if h == 4:
                self.join_bank = alloc((16, t, 2048), name='join_bank')
                self.csa_partial = alloc((t * h * 16 * 514,), fp, name='csa_split_pv')
                self.attention = library('libmla.so')
            if self.ratio:
                if compressed is None:
                    raise ValueError('compressed target layer needs explicit source storage')
                a.update(compressed)
            elif compressed is not None:
                raise ValueError('SWA target layer cannot bind compressed storage')
            self.a, self.pending_kv = a, a['kv']
            joined=a['inv'].view(t,4096) if h==8 else alloc((t,4096),name='wo_join')
            if h==4:a.update(peer=alloc((t,2048),name='wo_peer'),joined=joined)
            low = alloc((t,8192//parallel.world),name='output_low')
            local = alloc((t,5120),fp,name='attention_local')
            self.ap = (
                linear(normed,prefix+'attn.wq_a',a['qr']),
                linear(a['qn'],prefix+'attn.wq_b',a['qraw']),
                linear(normed,prefix+'attn.wkv',a['kr']),
                linear(joined,prefix+'attn.wo_a',low),
                keep(Matmul(low,weight(prefix+'attn.wo_b.weight'),local)))
            # Both expert branches write disjoint FP32 views of caller-owned storage.
            # The decode MoE module owns the single packed TP collective.
            self.moe_reduction = alloc((2,t,5120),fp,name='moe_reduction')
            mt = dict(x=normed,ids=alloc((t,6),i64,name='expert_ids'),
                probabilities=alloc((t,6),fp,name='expert_probability'),
                sorted_probability=alloc((pairs,),fp,name='sorted_probability'),
                inverse=alloc((pairs,),i64,name='route_inverse'),
                out=self.moe_reduction[0])
            self.bf16_gate = batch >= 8 and ep_layer is None
            router_in = normed if self.bf16_gate else alloc((t,5120),fp,name='router_in')
            logits = alloc((t,384),fp,name='router_logits')
            self.route = keep(Matmul(router_in,weight(prefix+'ffn.gate.weight',router_in.dtype),logits))
            self.bias = weight(prefix+'ffn.gate.bias',fp)
            if ep_layer is None:
                rows = alloc((pairs,5120),name='expert_rows')
                hidden = alloc((pairs,576),torch.float16,name='expert_hidden')
                activated = alloc((pairs,320 if batch >= 8 else 288),name='expert_activated')
                down = alloc((pairs,5120),torch.float16,name='expert_down')
                ends = alloc((384,),i64,name='expert_ends')
                if prepare_routed_scale is None:
                    raise ValueError('target requires owner-shared encoded routed scales')
                projections = []
                for name,src,dst,kp in (('w13',rows,hidden,5120),('w2',activated,down,320)):
                    stem = prefix+'ffn.'+name
                    q = alloc((pairs,kp),torch.int8,name='expert_quantized_'+name)
                    counts = alloc((384,),i64,name='expert_counts_'+name)
                    projections.append(keep(W4A8GroupedMatmul(src,weight(stem+'.weight'),
                        prepare_routed_scale(stem+'.scale'),weight(stem+'.hp_bias'),ends,dst,
                        quantized=q,counts=counts,
                        raw_quantized=alloc(tuple(src.shape),torch.int8,name='expert_raw_'+name),
                        token_scale=alloc((pairs,),fp,name='expert_token_scale_'+name))))
                self.routed = tuple(projections)
            sg = alloc((t,self.mid),name='shared_gate')
            su = alloc((t,self.mid),name='shared_up')
            sa = alloc((t,self.mid),name='shared_activation')
            st = self.moe_reduction[1]
            self.shared = tuple(linear(src,prefix+'ffn.shared_experts.'+n,dst)
                for n,src,dst in [('w1',normed,sg),('w3',normed,su),('w2',sa,st)])
            from ops.decode.c588_dense import Dense
            ga,up=self.shared[:2]; assert ga.dense and up.dense and ga.storage[0] is up.storage[0]
            gw_bf16 = weight(prefix+'ffn.gate.weight', torch.bfloat16)
            if not hasattr(Dense,'shared_route_weights'):Dense.shared_route_weights={}
            rkey=(ga.dense.w.data_ptr(),up.dense.w.data_ptr(),gw_bf16.data_ptr());rbanks=Dense.shared_route_weights
            if rkey not in rbanks:rbanks[rkey]=torch.cat((ga.dense.w,up.dense.w,gw_bf16)).contiguous()
            self.shared_route_pair=Dense(normed,rbanks[rkey],alloc((t,2*self.mid+384),name='shared_route_pair'))
            qa_p, _, kv_p = self.ap[:3]
            if getattr(qa_p, 'dense', None) and getattr(kv_p, 'dense', None):
                if not hasattr(Dense, 'qakv_weights'): Dense.qakv_weights = {}
                qkey = (qa_p.dense.w.data_ptr(), kv_p.dense.w.data_ptr())
                qbanks = Dense.qakv_weights
                if qkey not in qbanks:
                    qbanks[qkey] = torch.cat((qa_p.dense.w, kv_p.dense.w)).contiguous()
                a['qkr'] = alloc((t, 1792), name='qkr')
                self.qakv_pair = Dense(normed, qbanks[qkey], a['qkr'])
            else:
                self.qakv_pair = None
            import ctypes as C
            self.d12_w8a8 = batch <= 32 and getattr(weights, 'allow_w8a8', True)
            self.fp8_dense = False
            self.d12_qakv = self.d12_wkv = self.d12_wqb = self.d12_wqb_src = None
            self.d12_woa = self.d12_wob = self.d12_shared_route = self.d12_shared_down = None
            self.d12_qakv_prepare_xp = None
            if self.d12_w8a8:
                from ops.decode.c588_dense import D12Dense
                d12_mt = (t + 15) // 16
                self.d12_sk = alloc((8 if t <= 32 else 2, max(32, t), 5120), fp, name='d12_sk')
                self.d12_norm_xp = alloc((80, d12_mt, 64, 16), torch.int8, name='d12_norm_xp')
                self.d12_norm_xs = alloc((t,), fp, name='d12_norm_xs')
                self.d12_qn_xp = alloc((20, d12_mt, 64, 16), torch.int8, name='d12_qn_xp')
                self.d12_qn_xs = alloc((t,), fp, name='d12_qn_xs')
                self.d12_join_xp = alloc((64, d12_mt, 64, 16), torch.int8, name='d12_join_xp')
                self.d12_join_xs = alloc((t,), fp, name='d12_join_xs')
                self.d12_low_xp = alloc((8, d12_mt, 64, 16), torch.int8, name='d12_low_xp')
                self.d12_low_xs = alloc((t,), fp, name='d12_low_xs')
                def _raw_ws(name):
                    w0 = weights[name + '.weight']
                    if w0.dtype == torch.int8 and (name + '.scale') in weights:
                        return w0, weights[name + '.scale']
                    return w0, None
                if self.qakv_pair is not None and self.qakv_pair.w.shape == (1792, 5120):
                    self.d12_qakv = D12Dense(self.d12_norm_xp, self.d12_norm_xs, self.qakv_pair.w, a['qkr'], self.d12_sk)
                    res_lib = library('libljqinfer_c588_ops.so')
                    self.d12_qakv_prepare_xp = res_lib.ljq_qakv_prepare_xp
                    self.d12_qakv_prepare_xp.argtypes = [C.c_void_p]*8 + [C.c_int, C.c_float, C.c_void_p]
                w_kv, s_kv = _raw_ws(prefix + 'attn.wkv')
                if w_kv.shape == (512, 5120):
                    self.d12_wkv = D12Dense(self.d12_norm_xp, self.d12_norm_xs, w_kv, a['kr'], self.d12_sk, scale=s_kv)
                w_qb, s_qb = _raw_ws(prefix + 'attn.wq_b')
                if w_qb.shape[0] % 32 == 0 and w_qb.shape[1] == 1280:
                    self.d12_wqb = D12Dense(self.d12_qn_xp, self.d12_qn_xs, w_qb, a['qraw'], self.d12_sk, scale=s_qb)
                    self.d12_wqb_src = D12Dense(self.d12_qn_xp, self.d12_qn_xs, w_qb, a['qraw'], self.d12_sk, scale=s_qb, src_bf16=a['qn'])
                w_oa, s_oa = _raw_ws(prefix + 'attn.wo_a')
                w_ob, s_ob = _raw_ws(prefix + 'attn.wo_b')
                if w_oa.shape == (512, 4096) and w_ob.shape == (5120, 512):
                    self.d12_woa = D12Dense(self.d12_join_xp, self.d12_join_xs, w_oa, low, self.d12_sk, scale=s_oa,
                                            out_xp=self.d12_low_xp, out_xs=self.d12_low_xs, src_bf16=joined)
                    self.d12_wob = D12Dense(self.d12_low_xp, self.d12_low_xs, w_ob, local, self.d12_sk, scale=s_ob)
                if (self.shared_route_pair.w.shape[0] % 32 == 0
                        and self.shared_route_pair.w.shape[1] == 5120):
                    self.d12_shared_route = D12Dense(self.d12_norm_xp, self.d12_norm_xs,
                                                     self.shared_route_pair.w, self.shared_route_pair.y, self.d12_sk)
            else:
                from ops.decode.c588_fp8_dense import FP8Dense
                self.fp8_dense = True
                fp8_mt = (t + 15) // 16
                self.d12_norm_xp = alloc((160, fp8_mt, 64, 16), torch.uint8, name='fp8_norm_xp')
                self.d12_norm_xs = alloc((t,), fp, name='fp8_norm_xs')
                self.d12_qn_xp = alloc((40, fp8_mt, 64, 16), torch.uint8, name='fp8_qn_xp')
                self.d12_qn_xs = alloc((t,), fp, name='fp8_qn_xs')
                fp8_xp = alloc((160, fp8_mt, 64, 16), torch.uint8, name='fp8_xp')
                fp8_xs = alloc((t,), fp, name='fp8_xs')
                fp8_part = alloc((8 if t <= 48 else 2, max(32, t), 5120), fp, name='fp8_part')
                _qp = library('libljqinfer_c588_ops.so').ljq_qakv_prepare_fp8_xp
                _qp.argtypes = [C.c_void_p]*8 + [C.c_int, C.c_float, C.c_void_p]
                _qp.restype = C.c_int
                self.d12_qakv_prepare_xp = _qp
                if self.qakv_pair is not None:
                    self.d12_qakv = FP8Dense(self.d12_norm_xp, self.d12_norm_xs, self.qakv_pair.w, a['qkr'], fp8_part, src_bf16=None)
                w_kv = weights[prefix + 'attn.wkv.weight']
                self.d12_wkv = FP8Dense(self.d12_norm_xp, self.d12_norm_xs, w_kv, a['kr'], fp8_part, src_bf16=None)
                w_qb = weights[prefix + 'attn.wq_b.weight']
                self.d12_wqb = FP8Dense(self.d12_qn_xp, self.d12_qn_xs, w_qb, a['qraw'], fp8_part, src_bf16=None)
                self.d12_wqb_src = FP8Dense(self.d12_qn_xp, self.d12_qn_xs, w_qb, a['qraw'], fp8_part,
                                            src_bf16=None if query_latent_fp8 else a['qn'])
                w_oa = weights[prefix + 'attn.wo_a.weight']
                w_ob = weights[prefix + 'attn.wo_b.weight']
                self.d12_woa = FP8Dense(fp8_xp, fp8_xs, w_oa, low, fp8_part, src_bf16=joined)
                self.d12_wob = FP8Dense(fp8_xp, fp8_xs, w_ob, local, fp8_part, src_bf16=low)
                self.d12_shared_route = FP8Dense(self.d12_norm_xp, self.d12_norm_xs, self.shared_route_pair.w,
                                                 self.shared_route_pair.y, fp8_part, src_bf16=None)
                w_sdown = weights[prefix + 'ffn.shared_experts.w2.weight']
                self.d12_shared_down = FP8Dense(fp8_xp, fp8_xs, w_sdown, st, fp8_part)
            if self.fp8_dense:
                self.route_shared = self.route_kernel.dec_route_shared_xp
                self.shared_dst = (fp8_xp.data_ptr(), fp8_xs.data_ptr())
            else:
                self.route_shared = self.route_kernel.dec_route_shared
                self.shared_dst = (sa.data_ptr(),)
            self.route_shared.argtypes = [C.c_void_p]*(5 + len(self.shared_dst)) + [C.c_int, C.c_int, C.c_float]
            self.moe = mt
            self.modulus, self.pad = past.ring, past.pad
        except BaseException:
            # Close every completed child, but preserve the original build error.
            try:
                self.close()
            except BaseException:
                pass
            raise

    @property
    def workspace_bytes(self):
        main = max(p.workspace_bytes for p in self.projections if p not in self.shared)
        side = max(p.workspace_bytes for p in self.shared)
        return max(32, (main+31)//32*32) + max(32, side)

    def execute(self, workspace, source, side_stream, hc_stream, events, owner):
        import torch
        main_size = max(p.workspace_bytes for p in self.projections if p not in self.shared)
        split = max(32, (main_size+31)//32*32)
        if workspace.numel() < self.workspace_bytes:
            raise ValueError('target dual-stream workspace is too small')
        main_workspace, side_workspace = workspace[:split], workspace[split:]
        for op, mix, residual, attention in ((self.ah,self.am,self.ar,True),
                                           (self.fh,self.fm,self.fr,False)):
            main = torch.cuda.current_stream(self.parallel.device)
            fork, ready = events[:2]
            op(workspace)
            if self.d12_w8a8 or self.fp8_dense:
                native(self.hc_fused, 'r8hc_xp' if self.d12_w8a8 else 'r8hc_fp8_xp',
                       tuple(mix[k] for k in ('z','stats','scale','base','pre','post','comb')) +
                       tuple(residual[k] for k in ('x','pre','norm_weight','normed')) +
                       (self.d12_norm_xp, self.d12_norm_xs),
                       self.batch,self.config['hc_sinkhorn_iters'],float(self.config['hc_eps']),float(self.config['norm_eps']))
            else:
                native(self.hc_fused, 'r8hc',
                       tuple(mix[k] for k in ('z','stats','scale','base','pre','post','comb')) +
                       tuple(residual[k] for k in ('x','pre','norm_weight','normed')),
                       self.batch,self.config['hc_sinkhorn_iters'],float(self.config['hc_eps']),float(self.config['norm_eps']))
            if attention:
                if source is not None:
                    source.run(workspace, owner.rope, owner.libs['attention'])
                self.attend(main_workspace, source)
                self.parallel.sum(self.ap[4].storage[2])
            else:
                self.experts(main_workspace, side_workspace, side_stream, events[2:])
            value = self.ap[4].storage[2] if attention else self.moe['out']
            shared = None if (attention or self.ep_layer is not None) else self.shared[2].storage[2]
            if self.parallel.world==16 and shared is None:
                native(self.norm,'dec_residual_ep',(value,residual['x'],residual['post'],residual['comb'],residual['out']),self.batch)
            else:
                hc_finish(value, shared, residual['x'], residual['post'],
                          residual['comb'], residual['out'], self.batch)

    def attend(self, workspace, source):
        import torch
        a, b, eps = self.a, self.batch, float(self.config['norm_eps'])
        p, ws = self.ap, workspace
        if source is None:
            if self.d12_qakv is not None and self.d12_wqb is not None:
                self.d12_qakv()
                if self.d12_qakv_prepare_xp is not None:
                    rc = self.d12_qakv_prepare_xp(
                        a['qkr'].data_ptr(), a['q_norm'].data_ptr(), a['kv_norm'].data_ptr(),
                        a['freq'].data_ptr(), a['qn'].data_ptr(), a['kv'].data_ptr(),
                        self.d12_qn_xp.data_ptr(), self.d12_qn_xs.data_ptr(), b, eps,
                        torch.cuda.current_stream().cuda_stream)
                    if rc: raise RuntimeError(('ljq_qakv_prepare_xp', rc))
                else:
                    qakv_prepare(a['qkr'],a['q_norm'],a['kv_norm'],a['freq'],a['qn'],a['kv'],b,eps)
                self.d12_wqb()
            elif self.qakv_pair is not None:
                self.qakv_pair()
                qakv_prepare(a['qkr'],a['q_norm'],a['kv_norm'],a['freq'],a['qn'],a['kv'],b,eps)
                p[1](ws)
            else:
                p[0](ws)
                native(self.norm, 'dec_rms_norm_f32', (a['qr'],a['q_norm'],a['qn']), b,1280,eps)
                p[2](ws)
                kv_prepare(a['kr'],a['kv_norm'],a['freq'],a['kv'],b,eps)
                p[1](ws)
            if not self.mma_attn:
                native(self.norm, 'dec_rope', (a['qraw'],a['freq'],a['q']), b,self.heads,512,0)
        else:
            if self.d12_wqb_src is not None:
                self.d12_wqb_src()
            else:
                p[1](ws)
            if not self.mma_attn:
                native(self.norm, 'dec_rope', (a['qraw'],a['freq'],a['q']), b,self.heads,512,0)
            if self.d12_wkv is not None:
                self.d12_wkv()
            else:
                p[2](ws)
            kv_prepare(a['kr'],a['kv_norm'],a['freq'],a['kv'],b,eps)
        dims = (b,self.heads,a['ring'].shape[0],self.modulus,self.pad)
        if self.mma_attn:
            margs = (a['qraw'],a['freq'],a['ring'],a['kv'],a['slots'],a['start'],a['active'],a['sink'],a['inv'])
            if self.ratio:
                mextra = (a['bank'],a['table'],a['compressed_pending'],a['ids'],self.csa_partial)
                mdims = (a['bank'].shape[0],a['table'].shape[1],a['bank'].shape[1],self.ratio)
            else:
                mextra = (a['qraw'],a['slots'],a['qraw'],a['slots'],self.csa_partial)
                mdims = (0,0,1,0)
            native(self.attention, 'split_csa_mma', margs+mextra, *dims, *mdims)
        else:
            args = tuple(a[k] for k in ('q','ring','kv','slots','start','active','sink','ao'))
            if self.ratio:
                native(self.attention, 'dec_csa_q6', args+tuple(a[k] for k in
                       ('bank','table','compressed_pending','ids')), *dims,
                       a['bank'].shape[0],a['table'].shape[1],a['bank'].shape[1],self.ratio)
            else:
                native(self.attention, 'dec_swa_q6', args, *dims)
            native(self.norm, 'dec_rope', (a['ao'],a['freq'],a['inv']), b,self.heads,512,1)
        if self.heads==4:self.parallel.decode_join(a['inv'].view(-1,2048),self.join_bank,a['joined'])
        if self.d12_woa is not None and self.d12_wob is not None:
            self.d12_woa()
            self.d12_wob()
        else:
            p[3](ws)
            p[4](ws)

    def experts(self, workspace, side_workspace, side_stream, events):
        import torch
        b, t, ws = self.batch, self.moe, workspace
        main = torch.cuda.current_stream(self.parallel.device)
        fork, done = events
        gate, up, down = self.shared
        pair = self.d12_shared_route() if self.d12_shared_route is not None else self.shared_route_pair()
        rc = self.route_shared(main.cuda_stream, pair.data_ptr(), self.bias.data_ptr(),
                               t['ids'].data_ptr(), t['probabilities'].data_ptr(),
                               *self.shared_dst, len(pair), self.mid, float(self.config['route_scale']))
        if rc: raise RuntimeError(('route and shared SwiGLU', rc))
        if self.d12_shared_down is not None:
            self.d12_shared_down()
        else:
            down(side_workspace)
        done=None
        if self.ep_layer is not None:
            self.ep_layer(t['x'], t['ids'], t['probabilities'],
                          local_out=t['out'],
                          shared_out=self.moe_reduction[1],
                          shared_done=done)
            return
        first, second = self.routed
        native(self.norm, 'dec_dispatch', (t['x'],t['ids'],t['probabilities'],first.storage[0],
               t['sorted_probability'],t['inverse'],first.storage[3]), b)
        first(ws)
        native(self.norm, 'dec_routed_act_padded' if b >= 8 else 'dec_routed_act', (first.storage[2],t['sorted_probability'],second.storage[0]), b)
        second(ws)
        native(self.norm, 'dec_routed_combine', (second.storage[2],t['inverse'],t['out']), b)
        if done is not None: main.wait_event(done)
        self.parallel.sum(self.moe_reduction)

    def close(self):
        if getattr(self, 'closed', False):
            return
        self.closed = True
        error = None
        projections = getattr(self, 'projections', [])
        while projections:
            op = projections.pop()
            try:
                op.close()
            except BaseException as exc:
                if error is None:
                    error = exc
        # Discard our references only; weights/Past/TP/scratch remain caller-owned.
        self.__dict__.clear()
        self.closed, self.projections, self.storage = True, [], []
        if error is not None:
            raise error
