"""Call-local Past adapter. No private persistent KV, frame or bound plan."""
import torch
from ops.prefill.attention_units import index_select, sparse_attention


class AttentionState:
    def __init__(self, past, slot, start, end, phase, library, index_workspace):
        self.past, self.slot = past, slot
        self.start, self.end, self.phase = start, end, phase
        self.library = library
        self.index_workspace = index_workspace
        self.append_start = past.pos[slot] if phase == 'encoder_resume' else start
        self.banks, self.selections, self.candidates = {}, {}, None
        self.freqs = {}
        self._position_cache, self._meta_cache = {}, {}

    def positions(self, device):
        if device not in self._position_cache:
            self._position_cache[device] = torch.arange(self.start, self.end, dtype=torch.int64, device=device)
        return self._position_cache[device]

    def bank(self, layer):
        source = self.past.sources[layer]
        if layer not in self.banks:
            count = self.end // source.ratio

            def history(pool):
                # Kernels require a non-null bank even before the first pair exists.
                if not count:
                    return pool.data.new_zeros((1, pool.data.shape[-1]))
                return pool.read(self.slot, 0, count, borrow=True)

            self.banks[layer] = history(source.ckv_pool), history(source.index_pool)
        return self.banks[layer]

    def publish(self, layer, kv, index):
        if self.phase not in ('encoder_append', 'encoder_resume'):
            raise ValueError('only encoder append publishes shared sources')
        source = self.past.sources[layer]
        offset = self.append_start // source.ratio
        if len(kv):
            source.ckv_pool.write(self.slot, offset, kv)
            source.index_pool.write(self.slot, offset, index)
        self.banks.pop(layer, None)

    def attend(self, layer, q, kv, iq, iw, sink, parallel, total_heads, topk):
        past, slot = self.past, self.slot
        view, window = past.views[layer], past.windows[layer]
        pos = self.positions(q.device)
        history = 127 if self.phase == 'encoder_append' and self.start > 0 else 0
        if history:
            old = torch.arange(self.start-history, self.start, device=q.device)
            prior = window.gather(slot, old).clone()
            prior.masked_fill_((old < 0)[:, None], 0)
            local = torch.cat((prior, kv))
        else:
            local = kv
        count = self.end // view.ratio if view.ratio else 0
        # sparse_meta = logical start represented by local[0], valid bank rows.
        key = (q.device, history, count)
        if key not in self._meta_cache:
            self._meta_cache[key] = torch.tensor([self.start-history, count], dtype=torch.int64, device=q.device)
        meta = self._meta_cache[key]
        if view.mode == 'swa':
            bank, selected = None, None
        else:
            bank, index = self.bank(view.kv_source_layer)
            if view.mode != 'reuse':
                valid = meta[1:]
                kwargs = dict(ratio=view.ratio, total_heads=total_heads,
                              parallel=parallel, library=self.library, workspace=self.index_workspace, start=self.start)
                if self.phase == 'ced' and view.mode == 'full':
                    self.candidates, selected = index_select(
                        iq, iw, index, pos, valid, topk=topk, make_candidates=True, **kwargs)
                else:
                    selected = index_select(iq, iw, index, pos, valid, topk=topk,
                                        candidates=self.candidates, **kwargs)
                self.selections[view.index_source_layer] = selected
            selected = self.selections[view.index_source_layer]
        out = sparse_attention(q, local, bank, selected, pos, meta, sink,
                       ratio=view.ratio, library=self.library)
        lo = max(0, len(kv)-window.window, -self.start)
        window.write(slot, self.start+lo, kv[lo:])
        return out
