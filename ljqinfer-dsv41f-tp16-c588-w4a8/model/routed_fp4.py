"""Pack one TP2 expert slice, preserving every E2M1 code and E8M0 exponent."""
import numpy as np


def _pair(w, scale):
    n, k = len(w), w.shape[1] * 2
    if w.dtype != np.uint8 or scale.dtype != np.uint8 or scale.shape != (n, k//32):
        raise ValueError('expected packed FP4 bytes and one E8M0 byte per K32')
    if scale.min() < 113 or scale.max() > 127:
        raise ValueError('expert outside FP4 half fast path')
    # Each wave lane owns K4 in four K16 steps. Pair K16 siblings by nibble.
    a = w.reshape(n//32,2,16,k//64,2,2,4,2)
    p = a[:,:,:,:,:,0]
    q = a[:,:,:,:,:,1]
    bits = np.stack(((p&15) | (q<<4), (p>>4) | (q&240)), -1)
    bank = bits.transpose(3,0,5,2,1,4,6,7).copy()
    lo, hi = (scale-112).reshape(n,k//64,2).transpose(2,1,0)
    sc = (lo | (hi<<4)).reshape(k//64,n//32,2,16).swapaxes(2,3).copy()
    return bank, sc


def pack_expert(w1, s1, w3, s3, w2, s2):
    def interleave(a, b, width):
        if a.shape != (1152,width) or b.shape != a.shape:
            raise ValueError('invalid gate/up slice')
        return np.stack((a.reshape(72,16,width), b.reshape(72,16,width)),1).reshape(2304,width)
    if w2.shape != (5120,576):
        raise ValueError('invalid down slice')
    return (*_pair(interleave(w1,w3,2560), interleave(s1,s3,160)), *_pair(w2,s2))
