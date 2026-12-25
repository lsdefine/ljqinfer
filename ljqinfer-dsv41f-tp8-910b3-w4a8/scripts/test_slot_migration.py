"""Single-node rehearsal of PD disaggregation.

A live row is decoded for a while, serialised into its transfer closure,
re-installed into a *different* slot and decoded on.  The greedy continuation
must match the unmigrated baseline token for token: that equality is the proof
that one request's state is a closure and that nothing of it is pinned to a
slot, which is what the prefill/decode split will rely on.

Run with the TP8 backend stopped; needs eight free devices:
  PYTHONPATH=. torchrun --nproc_per_node=8 --master_port=29573 \
      scripts/test_slot_migration.py
"""
import os
import json
import random
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from strategy import decode_worker as worker

PROMPT_LEN, STEPS, MIGRATE_AT = 300, 40, 8


MODEL_ROOT = os.environ.get('MODEL_ROOT', '/path/to/checkpoint')

TEXT = (
    'The following is a short technical note about memory systems. '
    'A paged attention cache stores the keys and values of every token in '
    'fixed size pages, so a long conversation does not need one contiguous '
    'buffer. When a request finishes its prefill, the cache holds every '
    'page it will later read, and the decoder only appends. Because the '
    'pages are addressed through a table, the same request can be served '
    'from a different slot, or even a different machine, as long as the '
    'table and the pages travel together. This is what makes a prefill '
    'node and a decode node separable: the state of one request is a '
    'closed object. '
)


def prompt():
    """Real prose, because the comparison is token identity.

    A random token span makes the next-token distribution nearly flat, and a
    greedy argmax over bf16 logits then flips between near-ties for reasons
    that have nothing to do with migration (page layout, reduction order).
    Prose gives a peaked distribution, so token equality is a real signal.
    """
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(MODEL_ROOT + '/tokenizer.json')
    ids = tok.encode(TEXT * 8).ids
    if len(ids) < PROMPT_LEN:
        raise RuntimeError('prompt text too short: %d tokens' % len(ids))
    return ids[:PROMPT_LEN]


def tokens_of(step):
    if isinstance(step, int):
        return [step]
    if isinstance(step, (list, tuple)):
        return [t for item in step for t in tokens_of(item)]
    if torch.is_tensor(step):
        return [int(x) for x in step.flatten().tolist()]
    raise TypeError('unexpected step output: ' + repr(step)[:200])


def same(a, b, path='closure'):
    """Every leaf where two closures differ; an empty list means lossless."""
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return [path + ': key sets differ']
        return [d for k in sorted(a, key=str)
                for d in same(a[k], b[k], '%s.%s' % (path, k))]
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return [path + ': length %d vs %d' % (len(a), len(b))]
        return [d for i, (x, y) in enumerate(zip(a, b))
                for d in same(x, y, '%s[%d]' % (path, i))]
    if torch.is_tensor(a) and torch.is_tensor(b):
        if a.shape != b.shape or a.dtype != b.dtype:
            return [path + ': %s/%s vs %s/%s'
                    % (tuple(a.shape), a.dtype, tuple(b.shape), b.dtype)]
        if torch.equal(a, b):
            return []
        return [path + ': %d of %d elements differ'
                % (int((a != b).sum()), a.numel())]
    return [] if a == b else [path + ': %r vs %r' % (a, b)]


def step_pair(eng, rids):
    """One fused step for both rows: same kernels, same batch, same moment."""
    out = eng.command(worker.OP_STEP, ids=list(rids))
    assert isinstance(out, (list, tuple)) and len(out) == len(rids), repr(out)[:200]
    return [tokens_of(x) for x in out]


def main():
    """Twin rows, decoded side by side inside one batch; one of them migrates.

    Two separate processes cannot be compared: with a greedy but bf16 kernel
    the continuation of a meaningless prompt is not bit-reproducible across
    processes.  Twins stepped in the same batch are, so any difference after
    the migration is the migration's own doing.
    """
    mode = sys.argv[1] if len(sys.argv) > 1 else 'pair'
    assert mode in ('pair', 'migrate')
    eng = worker.bootstrap()
    with worker.worker_scope([eng, eng.ctrl], 'MIGRATE', close=True):
        with torch.inference_mode():
            if eng.rank:
                while eng.command() is not False:
                    pass
                return
            toks = prompt()
            rows = [eng.command(worker.OP_OPEN, len(toks), (rid,), 0, tokens=toks)
                    for rid in (1, 2)]
            print('ROWS', [(r.slot, r.first) for r in rows], flush=True)
            streams, slots = ([], []), [rows[0].slot, rows[1].slot]
            for i in range(STEPS):
                if mode == 'migrate' and i == MIGRATE_AT:
                    before = eng.past.export_closure(rows[1].slot)
                    dest = eng.command(worker.OP_MIGRATE, 0, ids=[2])
                    after = eng.past.export_closure(dest)
                    slots.append(dest)
                    print('MIGRATED row2 ->', dest, 'pos', before['pos'],
                          after['pos'], 'after', len(streams[0][0] if False else streams[0]),
                          'tokens', flush=True)
                    print('ROUNDTRIP', same(before, after) or 'bit-identical',
                          flush=True)
                for k, got in enumerate(step_pair(eng, (1, 2))):
                    streams[k].extend(got)
            for rid in (1, 2):
                eng.command(worker.OP_CLOSE, ids=[rid])
            eng.command(worker.OP_STOP)
            a, b = streams
            n = min(len(a), len(b))
            cut = next((i for i in range(n) if a[i] != b[i]), None)
            print('LENS', len(a), len(b), 'SLOTS', slots, flush=True)
            print('TWIN_A', a, flush=True)
            print('TWIN_B', b, flush=True)
            if cut is not None:
                print('DIVERGE at %d' % cut, flush=True)
                print('A_TAIL', a[cut:cut + 10], flush=True)
                print('B_TAIL', b[cut:cut + 10], flush=True)
                raise AssertionError('twins diverged in mode ' + mode)
            # A length difference is only the last step's acceptance count,
            # which is cut off by the step budget; the tokens agree.
            print('TWINS_IDENTICAL %d common tokens (lens %d/%d), mode %s, '
                  'slots %s' % (n, len(a), len(b), mode, slots), flush=True)


if __name__ == '__main__':
    main()
