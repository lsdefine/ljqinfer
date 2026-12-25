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


def _pack(x, dev):
    """Transpose packed W4 rows into the MMA K64 layout, one expert at a time."""
    x = x.to(dev).view(torch.uint8)
    n, k = x.shape
    z = torch.empty((2 * n, k // 2), device=dev, dtype=torch.uint8)
    a, b = x[:, 0::2], x[:, 1::2]
    z[0::2] = (a & 15) | ((b & 15) << 4)
    z[1::2] = (a >> 4) | (b & 240)
    tiles = z.view(2 * n, k // 64, 32).permute(1, 0, 2).contiguous()
    return tiles.view(torch.int32).view(k, 2 * n // 8)


def routed(get, stem, rank, dev, ordinal):
    board, half = divmod(rank, 2)
    packed = slice(half * 576, (half + 1) * 576)
    shard = slice(half * 1152, (half + 1) * 1152)
    banks = {}
    for name, k, n in [('w13', 5120, 2304), ('w2', 1152, 5120)]:
        bank = torch.empty((48, k, n // 8), dtype=torch.int32, device=dev)
        scale = torch.empty((48, n), dtype=torch.float32, device=dev)
        for local in range(48):
            prefix = f'{stem}.experts.{48 * board + local}'
            if name == 'w13':
                x = torch.cat([get(f'{prefix}.w{j}.weight')[packed] for j in (1, 3)])
                s = torch.cat([get(f'{prefix}.w{j}.weight_scale').view(-1)[shard] for j in (1, 3)])
            else:
                x = get(prefix + '.w2.weight')[:, shard]
                s = get(prefix + '.w2.weight_scale').view(-1)
            bank[local].copy_(_pack(x, dev))
            scale[local].copy_(s)
        rc = ordinal.reorder(bank.data_ptr(), bank.nbytes // 512, 0, torch.cuda.current_stream().cuda_stream)
        if rc:
            raise RuntimeError(f'{stem}.{name}: W4 reorder failed ({rc})')
        bank._ordinal = True
        banks[f'{stem}.{name}.weight'] = bank
        banks[f'{stem}.{name}.scale'] = scale
    return banks


def finish(root, weights, dev):
    from safetensors import safe_open
    with safe_open(root / 'optional/quarot.safetensors', framework='pt') as f:
        weights['engram.rotation'] = f.get_tensor('global_rotation')[:32, :32].float().contiguous().to(dev)
