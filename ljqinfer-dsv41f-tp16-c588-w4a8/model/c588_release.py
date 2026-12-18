"""Normalize release checkpoint storage to the existing C588 compute layout."""
from types import SimpleNamespace

import torch


def dense(get, names):
    """Only expand projections consumed as BF16 by the fused kernels."""
    out = {}
    for name in names:
        stem, _, field = name.rpartition('.')
        convert = stem.endswith(('.attn.wq_a', '.attn.wkv')) or (
            stem.startswith('mtp.') and (stem.endswith('.attn.wq_b') or '.shared_experts.' in stem))
        if convert and field in ('weight_offset', 'weight_scale'):
            continue
        x = get(name)
        if convert and field == 'weight' and x.dtype == torch.int8:
            if torch.count_nonzero(get(stem + '.weight_offset')):
                raise ValueError('asymmetric checkpoint: ' + stem)
            x = (x.float() * get(stem + '.weight_scale')).bfloat16()
        elif x.dtype == torch.float32 and (name in ('head.weight', 'norm.weight') or
                name.endswith(('_norm.weight', '.compressor.norm.weight', '.attn_sink',
                               '.ffn.gate.bias', '.compressor.wkv.weight', '.compressor.wgate.weight'))):
            x = x.bfloat16()
        out[name] = x
    return out


def draft(get, stem, rank):
    """Slice before expanding packed signed W4 rows; w2 shards the input axis."""
    axis = int(stem.endswith('.w2'))
    x = get(stem + '.weight')
    if x.dtype == torch.bfloat16:
        return x.narrow(axis, rank * 144, 144)
    if x.dtype != torch.int8 or torch.count_nonzero(get(stem + '.weight_offset')):
        raise ValueError('unsupported expert: ' + stem)
    scale = get(stem + '.weight_scale')
    if axis:
        x = x.narrow(1, rank * 144, 144)
    else:
        x = x.narrow(0, rank * 72, 72)
        scale = scale.narrow(0, rank * 144, 144)
    rows = torch.stack((x << 4 >> 4, x >> 4), dim=1).flatten(0, 1)
    return (rows.float() * scale).bfloat16()


def host_table(root, index, get, prefix):
    weight, scale = prefix + '.weight', prefix + '.scale'
    if index[weight] != index[scale]:
        return SimpleNamespace(weight=get(weight), scale=get(scale))
    from ops.eptp16_engram import EngramRows
    table = EngramRows(root / index[weight], prefix)
    table.scale = table.exponent
    return table
