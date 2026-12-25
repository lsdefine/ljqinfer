"""Original E4M3 / packed E2M1 checkpoint -> C588 compute layout, on CPU."""
from types import SimpleNamespace

import torch

from .routed_fp4 import pack_expert


def _scale(t):
    if t.dtype != torch.float8_e8m0fnu:
        raise ValueError('expected E8M0 scale')
    b = t.view(torch.uint8)
    if (b == 255).any():
        raise ValueError('invalid E8M0')
    return torch.ldexp(torch.ones_like(b, dtype=torch.float32), b.int()-127)


def dense(get, names):
    out = {}
    for name in names:
        if name.endswith('.scale'):
            continue
        x = get(name)
        if x.dtype == torch.float8_e4m3fn:
            m, k = x.shape
            s = _scale(get(name.removesuffix('.weight') + '.scale'))
            if s.shape != (m//32, k//32) or m%32 or k%32:
                raise ValueError('invalid block scale: ' + name)
            # Limit FP32 scratch even for the 25600 x 6144 Engram projection.
            y = torch.empty((m,k), dtype=torch.bfloat16)
            for i in range(0,m,512):
                v = x[i:i+512].float().view(-1,32,k//32,32)
                v.mul_(s[i//32:i//32+16,None,:,None])
                y[i:i+512].copy_(v.flatten(1).reshape(-1,k))
            x = y
        out[name] = x
    return out


def _slice(get, stem, start, length):
    x, s = get(stem+'.weight'), get(stem+'.scale')
    if x.dtype != torch.int8 or s.dtype != torch.float8_e8m0fnu or s.shape != (len(x), x.size(1)//16):
        raise ValueError('bad E2M1 tensor: '+stem)
    end = start + length
    if stem.endswith('.w2'):
        return x[:,start//2:end//2], s[:,start//32:(end+31)//32]
    return x[start:end], s[start:end]


_E2M1 = torch.tensor([0.,.5,1.,1.5,2.,3.,4.,6.,-0.,-.5,-1.,-1.5,-2.,-3.,-4.,-6.])


def draft(get, stem, rank):
    # 144 columns per die: odd dies start halfway through a scale group.
    x,s = _slice(get, stem, rank*144, 144)
    codes = torch.stack((x & 15, (x >> 4) & 15), -1).flatten(1)
    offset = (rank*144)%32 if stem.endswith('.w2') else 0
    sc = _scale(s).repeat_interleave(32,dim=1)[:,offset:offset+codes.size(1)]
    return (_E2M1[codes.long()] * sc).bfloat16()


def routed(get, stem, rank, dev, ordinal):
    banks = {}
    for local in range(48):
        prefix = f'{stem}.experts.{48*(rank//2)+local}.'
        parts = (t.view(torch.uint8).numpy() for j in (1,3,2)
                 for t in _slice(get, prefix+f'w{j}', (rank%2)*1152, 1152))
        for suffix, data in zip(('w13.weight','w13.scale','w2.weight','w2.scale'), pack_expert(*parts)):
            key = stem+'.'+suffix
            if not local:
                banks[key] = torch.empty((48,data.size),device=dev,dtype=torch.uint8)
            banks[key][local].copy_(torch.from_numpy(data.reshape(-1)))
    return banks


def host_table(root, index, get, prefix):
    w, s = get(prefix+'.weight'), get(prefix+'.scale')
    if w.dtype != torch.float8_e4m3fn or s.dtype != torch.float8_e8m0fnu:
        raise ValueError('invalid original Engram table')
    return SimpleNamespace(weight=w, scale=s.view(torch.uint8))


def finish(root, weights, dev):
    weights['mtp.0.embed.weight'] = weights['embed.weight']
    weights['mtp.2.head.weight'] = weights['head.weight']
    weights['engram.rotation'] = torch.eye(32, device=dev, dtype=torch.float32)
