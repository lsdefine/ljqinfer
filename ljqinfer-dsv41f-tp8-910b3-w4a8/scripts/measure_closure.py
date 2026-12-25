"""Measure what one request's transfer closure actually weighs.

Two rows of very different length are opened in one process and their
closures are measured leaf by leaf, so the cost splits into a fixed part
(the hot rings and the compressor carry, one per layer) and a per-token
part (the paged history).  Only rank 0 is measured; with TP8 every rank
holds an equal shard of the same row, so a whole-row figure is eight
times this, and the script prints both.

  PYTHONPATH=. torchrun --nproc_per_node=8 --master_port=29584 \
      scripts/measure_closure.py
"""
import os
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from strategy import decode_worker as worker

MODEL_ROOT = os.environ.get('MODEL_ROOT', '/path/to/checkpoint')
LENGTHS = (300, 4200)
RANKS = 8
OUT = '/data/logs/closure_size.json'


def prompt(n):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(MODEL_ROOT + '/tokenizer.json')
    text = Path('/data/ljqinfer_dsv41f_tp8/AGENT.md').read_text(errors='replace')
    ids = tok.encode(text * 8).ids
    if len(ids) < n:
        raise RuntimeError('source text too short: %d < %d' % (len(ids), n))
    return ids[:n]


def walk(node, path, out):
    """Every tensor leaf of a closure, with the path that reaches it."""
    if torch.is_tensor(node):
        out.append((path, tuple(node.shape), str(node.dtype),
                    node.numel() * node.element_size(), node.device.type))
    elif isinstance(node, dict):
        for k in node:
            walk(node[k], '%s.%s' % (path, k), out)
    elif isinstance(node, (list, tuple)):
        for i, v in enumerate(node):
            walk(v, '%s[%d]' % (path, i), out)
    return out


def measure(closure):
    leaves = walk(closure, '', [])
    groups = {}
    for path, shape, dtype, nbytes, dev in leaves:
        key = path.split('.')[1] if path.startswith('.') and '.' in path[1:] else path
        key = key.split('[')[0]
        g = groups.setdefault(key, {'tensors': 0, 'bytes': 0, 'dtypes': {}, 'devices': {}})
        g['tensors'] += 1
        g['bytes'] += nbytes
        g['dtypes'][dtype] = g['dtypes'].get(dtype, 0) + nbytes
        g['devices'][dev] = g['devices'].get(dev, 0) + 1
    total = sum(g['bytes'] for g in groups.values())
    return {'pos': int(closure['pos']), 'tensors': len(leaves),
            'bytes_rank0': total, 'groups': groups,
            'widest': sorted(((n, p, s) for p, s, d, n, _ in leaves),
                             reverse=True)[:6]}


def main():
    eng = worker.bootstrap()
    with worker.worker_scope([eng, eng.ctrl], 'CLOSURE_SIZE', close=True):
        with torch.inference_mode():
            if eng.rank:
                while eng.command() is not False:
                    pass
                return
            report = []
            for rid, n in enumerate(LENGTHS, start=1):
                toks = prompt(n)
                row = eng.command(worker.OP_OPEN, len(toks), (rid,), 0, tokens=toks)
                eng.command(worker.OP_STEP, ids=[rid])
                m = measure(eng.past.export_closure(row.slot))
                m['prompt_tokens'] = n
                m['bytes_row_tp8'] = m['bytes_rank0'] * RANKS
                report.append(m)
                print('CLOSURE', json.dumps(m), flush=True)
                eng.command(worker.OP_CLOSE, ids=[rid])
            eng.command(worker.OP_STOP)
            if len(report) == 2:
                a, b = report
                dp = b['pos'] - a['pos']
                per_tok = (b['bytes_rank0'] - a['bytes_rank0']) / dp
                fixed = a['bytes_rank0'] - per_tok * a['pos']
                print('FIT rank0: fixed %.1f KiB + %.1f B/token  (row x8: '
                      '%.1f MiB + %.1f B/token)'
                      % (fixed / 1024, per_tok, fixed * RANKS / 1048576,
                         per_tok * RANKS), flush=True)
                for ctx in (1024, 8192, 32768, 131072):
                    print('PROJECT %7d tok -> %8.1f MiB per row (TP8 total)'
                          % (ctx, (fixed + per_tok * ctx) * RANKS / 1048576),
                          flush=True)
            Path(OUT).write_text(json.dumps(report, indent=1))
            print('WROTE', OUT, flush=True)


if __name__ == '__main__':
    main()
