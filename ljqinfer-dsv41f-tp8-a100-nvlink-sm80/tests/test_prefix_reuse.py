"""CPU prefix contracts: real KV store/restore, synthetic model compute."""
import random
from types import SimpleNamespace

import numpy as np
import torch

from model.cold import fields_for
from model.past import SlotPool
from strategy.cold_kv import ColdCache, Field
from strategy.decode_worker import image_keys
from strategy.strategy import Strategy


def test_radix_branch_clip_and_evict():
    c = ColdCache([Field(('k',), (1,), torch.float32)], 48, namespace='t')
    rng = random.Random(417)
    live = {}
    for i in range(300):
        seq = (5,) * 96 + tuple(rng.choices(range(3), k=rng.randrange(1, 15)))
        with c.lookup(seq, namespace='t') as lease:
            n = lease.token_count
            assert n == max((next((j for j, (x, y) in enumerate(zip(seq, old)) if x != y),
                                  min(len(seq), len(old))) for old in live.values()), default=0)
            for key, a, b in c.spans(lease):
                assert seq[a:b] == live[key][a:b]
            if n < len(seq):
                with c.prepare(lease, seq[n:]) as plan:
                    plan.write(('k',), torch.tensor([float(i)]))
                    plan.commit()
                with c.lookup_suffix(lease, seq[n:], namespace='t') as exact:
                    live[exact.ids[-1]] = seq
        live = {k: live[k] for k in c.entries}
        assert len(c.nodes) <= 2 * len(live) + 1


def test_replay_and_image_keys(monkeypatch):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    pool = SlotPool(1, 1024, page_tokens=128).configure_default(kv_dim=4, index_dim=2)
    cache = ColdCache(fields_for(pool), 4_000_000, namespace='t')
    tokens = (3,) * 768
    img = dict(grid=[2, 2], llm_grid=[1, 1], start=320, length=4)
    patch = np.zeros((4, 588), dtype=np.float32)
    red = image_keys(tokens, [img], [patch])
    blue = image_keys(tokens, [img], [patch + 1])
    assert red[320] < 0 and red != blue
    assert red == image_keys(tokens, [dict(img, url='different')], [patch.copy()])
    assert red != image_keys(tokens, [dict(img, grid=[1, 4])], [patch])

    def prefill(slot, suffix, **kwargs):
        assert min(suffix) == 3
        end = pool.pos[slot] + len(suffix)
        pool.ensure(slot, end)
        pool.set_pos(slot, end)
        return SimpleNamespace(output=None)

    def replay(slot, prefix, **kwargs):
        assert prefix == tokens[:len(prefix)] and slot in pool.image_spans
        pool.replay_pending.discard(slot)
        return pool.window

    model = SimpleNamespace(past=pool, prefill_chunk_tokens=256,
                            prefill_chunk=prefill, replay_prefix=replay, merge_replay=True)
    flow = Strategy(model, cache, namespace='t', device='cpu')
    for keys, expected in [(red, 0), (red, 768-pool.ring),
                           (blue, 320-pool.ring), (red, 768-pool.ring)]:
        starts = []
        session = flow.open(tokens, cache_keys=keys, bind_images=lambda x: starts.append(x) or ())
        assert session.hit_tokens == expected
        assert starts == [max(0, expected - pool.window - 3)]
        while not session.done:
            session.step()
        session.close()
        assert not pool.image_spans


def test_merged_replay_counts_only_suffix(monkeypatch):
    from model.model_api import ModelExecution
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: None)
    pool = SlotPool(1, 1024, page_tokens=128).configure_default(kv_dim=4, index_dim=2)
    cache = ColdCache(fields_for(pool), 4_000_000, namespace='t')
    calls = []

    def forward(tokens, *, past, slot, start, history_tokens):
        calls.append((start, tokens, history_tokens, slot in past.replay_pending))

    model = ModelExecution(SimpleNamespace(forward=forward), pool,
                           prefill_chunk_tokens=256, merge_replay=True)
    flow = Strategy(model, cache, namespace='t', device='cpu')
    ids = tuple(range(770))
    hit = 513
    with flow.open(ids[:hit + pool.ring]) as session:
        session.run()
    with flow.open(ids) as session:
        assert session.slot in pool.replay_pending  # close before first step
    assert not pool.replay_pending
    calls.clear()
    with flow.open(ids) as session:
        assert session.hit_tokens == hit and not session.replayed_tokens
        session.run()
        assert session.metrics.chunk_tokens == [256, 1]
        assert session.replayed_tokens == pool.window
        assert session.position == len(ids) and session.lease.token_count == len(ids)
    start = hit - pool.window
    assert calls == [(start, ids[start:769], ids[start-3:start], True),
                     (769, ids[769:], ids[766:769], False)]
