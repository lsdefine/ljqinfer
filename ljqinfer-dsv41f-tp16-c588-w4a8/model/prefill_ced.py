"""C588 1214 TP16 CED128. Bind immutable geometry once; enqueue on the caller stream.

No captured BLAS/collectives. A serialized Past lane owns this object. Only the
128-row scratch and weights have fixed addresses, never slot data or pages.
"""
import ctypes as C
import torch
from model.prefill import PrefillOutput
from model.prefill_config import rotary_frequencies
from model.prefill_linears import NAMES
from ops.c588_abi import _lib, bound, P, I
from ops.native_lib import library
from ops.decode.c588_dense import pack
from ops.prefill import residual as r, gemm
from ops.prefill.long32_select import index32_ord


F = C.c_float
B = torch.bfloat16
FP = torch.float32


def check(rc, op):
    if rc:
        raise RuntimeError((op, rc))


def ptr(x):
    if not x.is_contiguous():
        raise ValueError('noncontiguous CED operand')
    return P(x.data_ptr())


class _Tape:
    """Calls in one uninterrupted static section. Keep all tensor owners alive."""
    def __init__(self):
        self.ops = []
        self.keep = []

    def add(self, fn, *args, stream_first=False):
        self.keep.extend(x for x in args if isinstance(x, torch.Tensor))
        args = tuple(ptr(x) if isinstance(x, torch.Tensor) else x for x in args)
        self.ops.append((fn, args, stream_first))

    def __call__(self, stream):
        for fn, args, first in self.ops:
            rc = fn(stream, *args) if first else fn(*args, stream)
            if rc:
                raise RuntimeError((fn.__name__, rc))


class CEDPlan:
    def __init__(self, model):
        self.model = model
        self.comm = model.parallel
        self.dev = model.device
        self.plans = {}
        self.layers = []
        self.last = torch.cuda.current_stream(self.dev)
        c = model.c
        if (self.comm.world != 16 or c['dim'] != 5120 or c['index_topk'] != 512 or
                c['hc_sinkhorn_iters'] != 20 or not self.comm.whole_shared or self.comm.ep_bf16):
            raise ValueError('CED128 requires C588 TP16 with FP32 reductions')
        self.eps = F(c['norm_eps'])
        self.ops = C.CDLL(_lib()._name)
        self.create = self.ops.ljq_gemm_plan
        self.create.argtypes = [C.POINTER(P), I, I, I, I, C.c_size_t]
        self.mm = bound(self.ops, 'ljq_gemm')
        self.ws = torch.empty(gemm._workspace, device=self.dev, dtype=torch.uint8)
        self.rot = bound(self.ops, 'ljq_table_rot')
        self.norm = bound(self.ops, 'ljq_norm_any')
        self.hc = C.CDLL(library('libhc4.so')._name)
        self.flash = library('libdirect_flash4.so').direct_flash
        self.radix = library('libmma.so')['split_top512']
        self.radix.argtypes = [P]*8 + [I]*8
        def buf(*cols, dtype=B):
            return torch.empty((128, *cols), device=self.dev, dtype=dtype)
        self.h, self.mid = buf(4, 5120), buf(4, 5120)
        self.pre, self.apre, self.post = [buf(4, dtype=FP) for _ in range(3)]
        self.comb, self.z, self.stats = buf(4, 4, dtype=FP), buf(24, dtype=FP), buf(1, dtype=FP)
        self.x, self.y, self.total = buf(5120), buf(5120), buf(5120, dtype=FP)
        self.qa, self.qr, self.q = buf(1280), buf(1280), buf(2048)
        self.raw, self.kv = buf(512), buf(512)
        self.ir, self.iq, self.iw = buf(256), buf(2, 128), buf(2)
        self.freq = buf(32, 2, dtype=FP)
        self.oy, self.peer, self.joined, self.oa = buf(2048), buf(2048), buf(4096), buf(512)
        self.tmp = buf(4, 8, 514, dtype=FP)
        self.gate, self.up, self.act = buf(144), buf(144), buf(144)
        self.ids = buf(512, dtype=torch.long)
        self.all_q = self.iq.new_empty((16, 128, 2, 128))
        self.all_w = self.iw.new_empty((16, 128, 2), dtype=FP)
        self.local_ids = self.ids.new_empty((8, 512))
        self.parts = self.ids.new_empty((8, 8, 1024), dtype=torch.int32)
        self.scores = self.parts.new_empty((8 * ((model.past.max_seq + 3) & ~3),))
        self.offsets = torch.arange(-128, 0, device=self.dev)
        self.head = model.weights['head.weight'].float().t()
        try:
            if [b.layer for b in model.decoder] != list(range(20, 40)):
                raise ValueError('expected CED layers 20..39')
            for block in model.decoder:
                self.layers.append(self._layer(block))
        except BaseException:
            self.close()
            raise

    def _linear(self, tape, layer, name, x, y):
        # Reuse the immutable BF16 projection shared with decode. The release
        # layout carries row scales; the original layout is already expanded.
        stem = f'layers.{layer}.{NAMES[name]}'
        weights = self.model.weights
        raw, scale = weights[stem + '.weight'], weights.get(stem + '.scale')
        if scale is not None and (raw.dtype != torch.int8 or scale.dtype != FP or scale.numel() != raw.size(0)):
            raise ValueError(f'invalid W8 projection: {stem}')
        if scale is None and raw.dtype != B:
            raise ValueError(f'expected BF16 projection: {stem}')
        w = pack(raw, scale)
        shape = y[0].numel(), x[0].numel()
        if w.dtype != B or w.shape != shape or w.device != self.dev:
            raise ValueError((layer, name, w.shape, shape, w.dtype))
        if shape not in self.plans:
            plan = P()
            check(self.create(C.byref(plan), 128, *shape, 0, self.ws.numel()), 'plan')
            self.plans[shape] = plan
        tape.add(self.mm, self.plans[shape], w, x, y, self.ws)

    def _layer(self, block):
        i, w, c = block.layer, self.model.weights, self.model.c
        view = self.model.past.views[i]
        if view.kv_source_layer != 20 or view.ratio != 1:
            raise ValueError('expected 1214 source20')
        new_index = view.mode != 'reuse'
        before, inverse, output, shared, down, finish = [_Tape() for _ in range(6)]
        def mix(tape, name, h, pre, new):
            p = f'layers.{i}.hc_{name}'
            fn, scale, base = (w[p + suffix].float().contiguous() for suffix in ('_fn', '_scale', '_base'))
            norm = w[f'layers.{i}.{name}_norm.weight']
            if fn.shape != (24, 20480) or norm.numel() != 5120 or norm.dtype not in (B, FP):
                raise ValueError('HC layout')
            tape.add(self.hc.hc4_project, h, fn, self.z, self.stats, 128, self.eps, stream_first=True)
            tape.add(self.hc.scaled_gates, self.z, self.stats, scale, base, new, self.post,
                     self.comb, 128, F(c['hc_eps']))
            tape.add(self.hc.hc4_collapse, h, pre, norm, self.x, 128, int(norm.dtype == FP), self.eps)
        def rms(name, x, y):
            weight = block.attention.norms[name]
            if weight.dtype not in (B, FP) or weight.numel() != x.size(1):
                raise ValueError('norm layout')
            before.add(self.norm, x, weight, y, 128, x.size(1), 0, int(weight.dtype == FP), self.eps)
        mix(before, 'attn', self.h, self.pre, self.apre)
        self._linear(before, i, 'wq_a', self.x, self.qa)
        self._linear(before, i, 'wkv', self.x, self.raw)
        rms('q', self.qa, self.qr)
        self._linear(before, i, 'wq_b', self.qr, self.q)
        before.add(self.rot, self.q, self.freq, 128, 4, 512, 64, 0)
        rms('kv', self.raw, self.kv)
        before.add(self.rot, self.kv, self.freq, 128, 1, 512, 64, 0)
        before.add(bound(self.ops, 'ljq_qdq'), self.kv, 128)
        if new_index:
            self._linear(before, i, 'i_wq_b', self.qr, self.ir)
            before.add(self.rot, self.ir, self.freq, 128, 2, 128, 64, 0)
            before.add(bound(self.ops, 'ljq_fp4'), self.ir, self.iq, self.iq.numel(), 32)
            self._linear(before, i, 'i_weights', self.x, self.iw)
        inverse.add(self.rot, self.oy, self.freq, 128, 4, 512, 64, 1)
        self._linear(output, i, 'wo_a', self.joined, self.oa)
        self._linear(output, i, 'wo_b', self.oa, self.y)
        shared.add(self.hc.hc4_finish, self.y, self.h, self.post, self.comb, self.mid, 128)
        mix(shared, 'ffn', self.mid, self.apre, self.pre)
        self._linear(shared, i, 's_w1', self.x, self.gate)
        self._linear(shared, i, 's_w3', self.x, self.up)
        self._linear(down, i, 's_w2', self.act, self.y)
        finish.add(self.hc.hc4_finish, self.y, self.mid, self.post, self.comb, self.h, 128)
        return (i, new_index, before, w[f'layers.{i}.attn.attn_sink'].float().contiguous(),
                inverse, output, shared, down, w[f'layers.{i}.ffn.gate.weight'].float(),
                w[f'layers.{i}.ffn.gate.bias'], block.ffn.routed, finish)

    def _select(self, keys, limit, stream):
        # Each rank owns eight queries. Ordered stripes and the same stable merge
        # as long prefill; the limits include the left-padded case.
        comm, n = self.comm, len(keys)
        rows = slice(8*comm.rank, 8*comm.rank+8)
        comm.logits(self.iq, out=self.all_q)
        comm.logits(self.iw.float(), out=self.all_w)
        q = self.all_q[:, rows].transpose(0, 1).contiguous().view(8, 32, 128)
        w = self.all_w[:, rows].transpose(0, 1).contiguous().view(8, 32)
        stride = (n+3) & ~3
        scores = self.scores[:8*stride].view(8, stride)
        index32_ord(q, w, keys, scores)
        parts = 8 if n >= 131072 else 1
        check(self.radix(stream, ptr(scores), ptr(self.local_ids), None, None,
                         ptr(self.parts) if parts > 1 else None, None, ptr(limit[rows]),
                         8, 0, 0, 0, 1, stride, 0, parts), 'split_top512')
        comm.logits(self.local_ids, out=self.ids)

    def __call__(self, slot):
        m, comm = self.model, self.comm
        past, c = m.past, m.c
        tail = past.prefill_tails[slot]
        end = tail['end']
        if not self.layers or not 0 < end <= past.max_seq:
            raise ValueError('invalid CED invocation')
        current = torch.cuda.current_stream(self.dev)
        if current != self.last:
            current.wait_stream(self.last)
            self.last = current
        stream = P(current.cuda_stream)
        self.h.copy_(tail['h'])
        self.pre.copy_(tail['pre'])
        pos = self.offsets + end
        meta = torch.tensor([end-128, end], device=self.dev)
        self.freq.copy_(torch.view_as_real(rotary_frequencies(c, 20, 128, device=self.dev, positions=pos)))
        source = past.sources[20]
        bank = source.ckv_pool.read(slot, 0, end, borrow=True)
        limit = (pos + 1).clamp_min_(0)
        if bank.dtype != B or bank.shape != (end, 512):
            raise ValueError('invalid source20 KV bank')
        if end > 512:
            keys = source.index_pool.read(slot, 0, end, borrow=True)
        else:
            cols = torch.arange(512, device=self.dev)
            self.ids.copy_(torch.where(cols < limit[:, None], cols, -1))
        lo = max(0, 128-end)
        rows = past.windows[20].rows(max(0, end-128), end)
        features = []
        for (i, new_index, before, sink, inverse, output, shared, down, weight,
             bias, routed, finish) in self.layers:
            if i in (37, 38, 39):
                features.append(self.h.mean(dim=1))
            before(stream)
            if new_index and end > 512:
                self._select(keys, limit, stream)
            check(self.flash(ptr(self.q), ptr(self.kv), ptr(sink), ptr(bank), ptr(self.ids),
                             ptr(pos), ptr(meta), ptr(self.oy), 1, end, 128, 512, 128,
                             ptr(self.tmp), stream), 'direct_flash')
            past.windows[i].main_kv[slot].index_copy_(0, rows, self.kv[lo:])
            inverse(stream)
            comm.exchange_heads(self.oy, self.peer, self.joined)
            output(stream)
            self.total.copy_(self.y)
            comm.sum(self.total)
            self.y.copy_(self.total)
            shared(stream)
            self.act.copy_(r.swiglu(self.gate, self.up, c['swiglu_limit']))
            down(stream)
            p, ids = r.route(self.x, weight, bias, topk=c['n_activated_experts'],
                             temperature=c['gate_temp'], scale=c['route_scale'],
                             normalize=c['norm_topk_prob'], score=c['score_func'])
            total = routed(self.x, ids, p, reduce=False)
            total.add_(self.y)
            comm.ep_sum(total)
            self.y.copy_(total)
            finish(stream)
        hidden = r.collapse_norm(self.h[-1:], self.pre[-1:], m.weights['norm.weight'], c['norm_eps'])
        local = hidden.float() @ self.head
        logits = local.new_empty((1, c['vocab_size']))
        comm.logits(local, out=logits)
        return PrefillOutput(logits, torch.cat(features, dim=-1))

    def close(self):
        if self.plans:
            self.last.synchronize()
            release = self.ops.ljq_gemm_close
            release.argtypes, release.restype = [P], None
            for plan in self.plans.values():
                release(plan)
            self.plans.clear()
        self.layers.clear()
        self.model = None
