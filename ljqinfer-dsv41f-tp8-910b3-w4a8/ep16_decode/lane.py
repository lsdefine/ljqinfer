"""Lockstep decode consumer. All 16 ranks call step with equal lane widths.
The control plane must not let one lane enter a collective without the other.
"""
from strategy.decode_worker import Engine, EngineConfig, Row, ThinkingBudget, CACHE_ROOT

class DecodeLane:
    def __init__(self, mesh, weights, past, model):
        e = Engine(EngineConfig(CACHE_ROOT, mesh.rank % 8, slots=past.n_slots,
                                max_seq=model.capacity, pool_tokens=65536))
        e.weights, e.past, e.decode_compute = weights, past, model
        e.rows, e.failed, e.max_batch, e.row_cap = {}, None, max(model.plans), model.capacity
        e.cold_enabled = False
        self.engine, self.mesh = e, mesh

    def admit(self, closure, draft, meta):
        e = self.engine
        slot = e.past.alloc()
        try:
            e.past.import_closure(slot, closure)
            e.past.ensure(slot, e.past.pos[slot] + 6)
            e.decode_compute.import_draft(slot, draft)
            return Row(slot=slot, tokens=list(meta['tokens']), first=meta['first'],
                       anchor=meta['anchor'], temp=meta['temp'],
                       thinking=ThinkingBudget(**meta['thinking']))
        except BaseException as exc:
            e.failed = exc  # quarantine partial installation
            raise

    def step(self, rows):
        if len(rows) not in self.engine.decode_compute.plans:
            raise ValueError('choose a captured width on BOTH lanes')
        return self.engine.step_rows(rows)

    def release(self, row):
        self.engine.close_row(row)
