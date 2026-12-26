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
        self._positions = None
        self._meta = {}
        self._lengths = {}

    def positions(self, device):
        if self._positions is None:
            self._positions = torch.arange(self.start, self.end, dtype=torch.int64, device=device)
        return self._positions

    def bank(self, layer):
        source = self.past.sources[layer]
        if layer not in self.banks:
            count = self.end // source.ratio
            kv = source.ckv_pool.read(self.slot, 0, count)
            index = source.index_pool.read(self.slot, 0, count)
            # Kernels require a non-null bank even before the first pair exists.
            if not count:
                kv = source.ckv_pool.data.new_zeros((1, kv.shape[-1]))
                index = source.index_pool.data.new_zeros((1, index.shape[-1]))
            self.banks[layer] = (kv.contiguous(), index.contiguous())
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
        history = 127 if self.phase == 'encoder_append' else 0
        local = window.append_context(slot, self.start, history, kv) if history else kv
        count = self.end // view.ratio if view.ratio else 0
        # sparse_meta = logical start represented by local[0], valid bank rows.
        # Immutable per encoder call. All layers see the same position range.
        # At full chunk size keep the layer boundary: unbounded eager
        # run-ahead can exhaust the allocator headroom after graph capture.
        # Keep short cold chunks asynchronous. On replay, bank reads can
        # dominate even when only a small suffix is being appended.
        paced = len(q) > 2048 or (self.start > 0 and len(q) >= 1024)
        if len(q) > 4096 or (paced and layer % 2 == 0):
            torch.npu.current_stream(q.device).synchronize()
        if count not in self._meta:
            self._meta[count] = torch.tensor([self.start-history, count], dtype=torch.int64, device=q.device)
        meta = self._meta[count]
        if view.mode == 'swa':
            bank, selected = None, None
        else:
            bank, index = self.bank(view.kv_source_layer)
            if view.mode != 'reuse':
                valid = meta[1:]
                kwargs = dict(ratio=view.ratio, total_heads=total_heads, start=self.start,
                              lengths=self._lengths,
                              parallel=parallel, library=self.library, workspace=self.index_workspace)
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
