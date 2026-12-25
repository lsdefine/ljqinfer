"""Mount either checkpoint into the same C588 prefill and decode runtime."""
import ctypes as C
import json
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open
from tokenizers import Tokenizer

from model import c588_original, c588_release
from model.capacity import allocate_past
from model.engram import EngramHash
from model.prefill_build import build_prefill
from model.weights import prepare_rank
from ops.prefill.parallel16 import die_weights


def checkpoint(root):
    formats = {'model.safetensors.index.json': c588_original,
               'quant_model_weights.safetensors.index.json': c588_release}
    matches = [(root / name, fmt) for name, fmt in formats.items() if (root / name).is_file()]
    if len(matches) != 1:
        raise ValueError(f'{root}: expected exactly one index: {", ".join(formats)}')
    path, adapter = matches[0]
    return adapter, json.loads(path.read_text())['weight_map']


def _draft(adapter, get, stem, rank, dev):
    banks = {}
    for name, projections, n, k in [('w13', (1, 3), 288, 5120), ('w2', (2,), 5120, 144)]:
        bank = torch.empty((128, n, k), device=dev, dtype=torch.bfloat16)
        for expert in range(128):
            prefix = f'{stem}.ffn.experts.{expert}'
            for dst, j in zip(bank[expert].chunk(len(projections)), projections):
                dst.copy_(adapter.draft(get, f'{prefix}.w{j}', rank))
        banks[f'{stem}.ffn.{name}.bf16'] = bank
    return banks


def mount(root, rank, dev, comm, limits, chunk):
    adapter, index = checkpoint(root)
    cfg = json.loads(Path('model/v41_config.json').read_text())
    if adapter is c588_original:
        cfg['routed_format'] = 'fp4'
    ordinal = C.CDLL('build/libr23_ordinal.so')
    ordinal.reorder.argtypes = [C.c_void_p, C.c_int, C.c_int, C.c_void_p]
    weights, tables, readers = {}, {}, {}
    groups = defaultdict(list)
    for key in index:
        if key in ('embed.weight', 'norm.weight', 'head.weight'):
            groups['root'].append(key)
        elif key.startswith(('layers.', 'mtp.')) and '.experts.' not in key and '.engram.embed.' not in key:
            groups['.'.join(key.split('.', 2)[:2])].append(key)

    with ExitStack() as stack:
        def get(key):
            name = index[key]
            if name not in readers:
                readers[name] = stack.enter_context(safe_open(root / name, framework='pt'))
            return readers[name].get_tensor(key)

        def load_dense(group):
            board = prepare_rank(adapter.dense(get, groups[group]), rank // 2)
            for key, value in die_weights(board, rank).items():
                weights[key] = value.to(dev).contiguous()

        load_dense('root')
        for i in range(40):
            stem = f'layers.{i}'
            load_dense(stem)
            weights.update(adapter.routed(get, stem + '.ffn', rank, dev, ordinal))
            if i in (1, 14):
                tables[i] = adapter.host_table(root, index, get, stem + '.engram.embed')
            if rank == 0:
                print('mounted', i, flush=True)
        for i in range(3):
            stem = f'mtp.{i}'
            load_dense(stem)
            weights.update(_draft(adapter, get, stem, rank, dev))
            if rank == 0:
                print('MOUNT_DRAFT', i, flush=True)

    adapter.finish(root, weights, dev)

    class Tok:
        backend_tokenizer = Tokenizer.from_file(str(root / 'tokenizer.json'))

        def __len__(self):
            return self.backend_tokenizer.get_vocab_size()

    hashfn = EngramHash(cfg, Tok())
    past = allocate_past(dev, slots=limits.slots, max_seq=limits.max_seq, pool_tokens=limits.pool_tokens)
    lane = build_prefill(cfg, weights, hashfn, tables, device=dev, length=chunk,
                         capacity=past.max_seq, parallel=comm, past=past)
    return cfg, weights, tables, hashfn, past, lane, ordinal
