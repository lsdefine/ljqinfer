"""Residual block and TP Engram, driven exclusively by the incoming rows."""
import torch
from functools import partial
from ops.prefill import residual as r
from model.engram import EngramRows
from model.prefill_linears import projection
from model.prefill_layer import PrefillAttention
from ops.prefill.moe import PrefillMoE
from ops.prefill.hc import hc_prepare, hc_finish
from ops.prefill.engram import engram_apply


class PrefillBlock:
    def __init__(self, layer, config, weights, parallel, hasher=None, tables=None, library=None, *, routed_workspace):
        self.layer, self.c, self.w = layer, config, weights
        self.p = f'layers.{layer}'
        self.hc = {name: partial(hc_prepare,
            fn=weights[f'{self.p}.hc_{name}_fn'],
            scale=weights[f'{self.p}.hc_{name}_scale'],
            base=weights[f'{self.p}.hc_{name}_base'],
            norm_weight=weights[f'{self.p}.{name}_norm.weight'],
            norm_eps=config['norm_eps'], hc_eps=config['hc_eps'],
            iters=config['hc_sinkhorn_iters']) for name in ('attn', 'ffn')}
        self.attention = PrefillAttention(layer, config, weights, parallel, library)
        self.ffn = PrefillMoE(layer, config, weights, self.attention.lin, parallel, routed_workspace)
        self.engram = (PrefillEngram(layer, config, weights, parallel, hasher, tables[layer])
                       if layer in config['engram_layer_ids'] else None)

    def mix(self, h, name):
        p, c, w = self.p+'.hc_'+name, self.c, self.w
        return r.mixes(h, w[p+'_fn'].float(), w[p+'_scale'].float(), w[p+'_base'].float(),
                       norm_eps=c['norm_eps'], hc_eps=c['hc_eps'], iters=c['hc_sinkhorn_iters'])

    def norm(self, h, pre, name):
        return r.collapse_norm(h, pre, self.w[self.p+'.'+name+'_norm.weight'], self.c['norm_eps'])

    def _prepare(self, h, pre, name):
        if len(h) < 256 or (len(h) & 7) != 0 or h.device.type != 'cuda':
            return self.hc[name](h, pre)
        comm = self.attention.parallel
        if comm.world not in (8,16) or len(h)%comm.world:
            return self.hc[name](h, pre)
        rows, heads = len(h) // comm.world, h.shape[1]
        a, b, c = self.mix(h.narrow(0, comm.rank * rows, rows), name)
        local = torch.cat((a, b, c.flatten(1)), dim=1)
        full = comm.logits(local, out=local.new_empty((len(h), local.shape[1])))
        a, b, c = full.split((heads, heads, heads*heads), dim=1)
        return self.norm(h, pre, name), a.contiguous(), b.contiguous(), c.reshape(len(h), heads, heads).contiguous()

    def gather_rows(self, x, live=None):
        p = self.attention.parallel
        out = x.new_empty((len(x) * p.world, *x.shape[1:]))
        out = p.logits(x.contiguous(), out=out)
        return out if live is None or live == len(out) else out[:live].contiguous()

    def sharded(self, h, pre, state):
        m = state.end - state.start
        p = self.attention.parallel
        rows = (m + p.world - 1) // p.world
        lo = min(p.rank * rows, m)
        hi = min(lo + rows, m)
        sl = slice(lo, hi)
        valid = hi - lo
        if len(h) == m:
            if valid == rows:
                h, pre = h[sl], pre[sl]
            else:
                hs = h.new_zeros((rows, *h.shape[1:]))
                ps = pre.new_zeros((rows, *pre.shape[1:]))
                if valid:
                    hs[:valid].copy_(h[sl])
                    ps[:valid].copy_(pre[sl])
                h, pre = hs, ps
        for name in ('attn', 'ffn'):
            x = self.norm(h, pre, name)
            # SWA/reuse only need the gathered Q-A/KV pair, not the full hidden state.
            if not (name == 'attn' and m >= 4096 and m % p.world == 0 and p.world == 16
                    and state.past.views[self.attention.layer].mode in ('swa', 'reuse')):
                x = self.gather_rows(x, live=m)
            pre, post, comb = self.mix(h, name)
            out = self.attention(x, state, output_rows=sl) if name == 'attn' else self.ffn(x, output_rows=sl)
            if valid == rows:
                h = hc_finish(out, h, post, comb)
            else:
                if valid:
                    h[:valid].copy_(hc_finish(out, h[:valid], post[:valid], comb[:valid]))
                h[valid:].zero_()
        return h, pre

    def __call__(self, h, pre, state):
        # The generated PRE gates the NEXT sublayer, not the producer itself.
        x, apre, post, comb = self._prepare(h, pre, 'attn')
        h = hc_finish(self.attention(x, state), h, post, comb)
        x, fpre, post, comb = self._prepare(h, apre, 'ffn')
        return hc_finish(self.ffn(x), h, post, comb), fpre


class PrefillEngram:
    def __init__(self, layer, config, weights, parallel, hasher, table):
        if hasher is None:
            raise ValueError('Engram requires its canonical host hasher')
        self.rows = EngramRows(hasher, layer, table, rank=parallel.rank if parallel.world == 8 else parallel.rank//2,
                               half=parallel.rank%2 if parallel.world == 16 else None)
        self.p, self.c, self.w = f'layers.{layer}.engram', config, weights
        self.parallel = parallel
        self.project = partial(projection, weights, self.p+'.wkv')
        self.weight = weights[self.p+'.q_weight'].float() * weights[self.p+'.k_weight'].float()
        self.rotation = weights['engram.rotation'].float()

    def __call__(self, h, prepared, workspace):
        return engram_apply(h, prepared, project=self.project,
            weight=self.weight, rotation=self.rotation, eps=self.c['norm_eps'],
            comm=self.parallel, workspace=workspace)
