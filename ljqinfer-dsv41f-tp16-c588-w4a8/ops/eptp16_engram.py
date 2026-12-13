"""Cold host mapping of release Engram bytes; decode only selected E8M0 groups."""
import json
import struct
import torch

from .eptp16_layout import engram_columns


class EngramRows:
    def __init__(self, path, prefix):
        with open(path, 'rb') as f:
            n = struct.unpack('<Q', f.read(8))[0]
            h = json.loads(f.read(n))
        raw = torch.from_file(str(path), shared=False, size=path.stat().st_size, dtype=torch.uint8)
        def field(suffix, dtype, width):
            rec = h[prefix + '.' + suffix]; lo, hi = rec['data_offsets']; rows, cols = rec['shape']
            if rec['dtype'] != dtype or cols != width or hi-lo != rows*cols or 8+n+hi > raw.numel():
                raise ValueError('invalid Engram payload: '+suffix)
            return raw.narrow(0,8+n+lo,hi-lo).view(rows,cols)
        self.weight = field('weight','I8',256).view(torch.int8)
        self.exponent = field('scale','F8_E8M0',8)
        if self.weight.size(0) != self.exponent.size(0):
            raise ValueError('inconsistent row count')

    def gather_rank(self, ids, rank):
        spans = engram_columns(rank)
        if ids.device.type != 'cpu' or ids.dtype != torch.int64 or ids.ndim == 0 or ids.shape[-1] != 24:
            raise ValueError('expected CPU int64 hash IDs [...,24]')
        start = spans[0].start // 256; half = spans[0].start % 256
        local = ids[...,start:start+3]
        if local.numel() and (local.min() < 0 or local.max() >= self.weight.size(0)):
            raise IndexError('Engram row outside mapped table')
        w = self.weight[:,half:half+128][local]; e = self.exponent[:,half//32:half//32+4][local].to(torch.int32)
        # E8M0 has no zero: 0 maps to 2^-127, 255 is NaN.
        scale = torch.ldexp(torch.ones_like(e,dtype=torch.float32), e-127)
        return w, scale.masked_fill_(e == 255, float('nan'))
