# Serial TP8 text CED128. Six fixed slices separated by five dynamic selects.
import torch
from ops.prefill import attention as ops
from .prefill_attention import PrefillScratch


class CEDGraph:
    def __init__(self, model, past, tail):
        self.past = past
        self.source = past.sources[20]
        self.freqs = model.blocks[20].attention.freqs
        self.f = torch.empty_like(self.freqs[:128])
        self.h, self.pre = (torch.empty_like(tail[k]) for k in ('h', 'pre'))
        self.table = torch.empty_like(self.source.pt.table[0])
        self.rows = torch.empty(128, device=self.h.device, dtype=torch.long)
        self.pos = torch.empty_like(self.rows)
        self.selected = self.rows.new_empty((128, 512))
        self.parts = []
        self.queries = []
        self.pool = torch.cuda.graph_pool_handle()
        self.stream = torch.cuda.Stream()
        self.targets = []
        # Slices always replay in capture order. No dynamic history in graph.
        torch.cuda.synchronize()
        with torch.cuda.stream(self.stream):
            scratch = PrefillScratch(read_global_only=True, replay_start=0, ced=self)
            h, pre = self.h, self.pre
            self._begin()
            for block in model.blocks[20:]:
                if block.layer in model.targets:
                    self.targets.append(h.mean(dim=-2))
                h, pre = block(h, pre, past=past, slot=0, start=0, scratch=scratch)
            self.parts[-1].capture_end()
            self.output = h, pre

    def _begin(self):
        graph = torch.cuda.CUDAGraph()
        self.parts.append(graph)
        graph.capture_begin(pool=self.pool)

    def attend(self, layer, q, kv, iq, iw, sink, scale, ws, parallel):
        if iq is not None:
            self.queries.append((iq, iw, parallel))
            self.parts[-1].capture_end()
            self._begin()
        # SWA is truncated to this tail, global IDs are absolute.
        t = len(q)
        ws.q[:t].copy_(q)
        ws.bank[:t].copy_(kv)
        ws.sink.copy_(sink)
        local = torch.arange(t, device=q.device)[:, None] - ws.delta
        ws.ix[:t, :t].copy_(local.clamp_min(0))
        ws.bad[:t, :t].copy_(local < 0)
        ws.ix[:t, t:].copy_(self.selected)
        ws.bad[:t, t:].copy_((self.selected < 0) | (self.selected > self.pos[:, None]))
        ws.mod.sparse_attn_paged(ws.q[:t], ws.bank, ws.ix[:t], ws.bad[:t],
                                 ws.sink, ws.out[:t], scale, self.source.ckv_pool.data,
                                 self.table, t)
        window = self.past.windows[layer]
        window.main_kv.view(-1, kv.size(-1)).index_copy_(0, self.rows, kv)
        return ws.out[:t]

    def run(self, tail, slot, targets):
        end = tail['end']
        torch.arange(end-128, end, out=self.pos)
        self.h.copy_(tail['h'])
        self.pre.copy_(tail['pre'])
        self.f.copy_(self.freqs[end-128:end])
        self.table.copy_(self.source.pt.table[slot])
        window = self.past.windows[20]
        self.rows.copy_(self.pos % window.ring + window.pad + slot * window.main_kv.size(1))
        keys = self.source.index_k(slot, end)
        for graph, (iq, iw, parallel) in zip(self.parts, self.queries):
            graph.replay()
            self.selected.copy_(ops.select(iq, iw, keys, self.pos, 1, 512,
                                           total_heads=32, reduce_scores=parallel))
        self.parts[-1].replay()
        targets.extend(self.targets)
        return self.output
