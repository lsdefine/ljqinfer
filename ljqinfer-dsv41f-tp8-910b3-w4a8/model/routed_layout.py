"""CPU preparation of routed signed INT4 and runtime NPU FRACTAL_NZ adaptation.
HP physical storage: [E, Kpad/64, N, 32 packed bytes] exposed as int32 [E, Kpad, N//8].
Standard FRACTAL_NZ storage (910B4-1 / LJQINFER_ROUTED_GMM=nz): identical byte count,
exposed as contiguous int8 [E, Kpad, N//2] carrying raw ACL_FORMAT_FRACTAL_NZ bytes.
"""
import ctypes
import os
import torch

_ACL_LIB = None


def _acl():
    global _ACL_LIB
    if _ACL_LIB is None:
        _ACL_LIB = ctypes.CDLL('libascendcl.so')
        _ACL_LIB.aclrtGetSocName.restype = ctypes.c_char_p
    return _ACL_LIB


def _soc_name():
    try:
        raw = _acl().aclrtGetSocName()
        if raw:
            return raw.decode('utf-8', errors='ignore')
    except Exception:
        pass
    try:
        if hasattr(torch, 'npu') and torch.npu.is_available():
            return str(torch.npu.get_device_name(0))
    except Exception:
        pass
    return ''


def is_routed_weight(name):
    return name.endswith(('.ffn.w13.weight', '.ffn.w2.weight'))


def routed_gmm_mode():
    mode = os.environ.get('LJQINFER_ROUTED_GMM', 'auto').strip().lower()
    if mode in ('hp', 'nz'):
        return mode
    if mode != 'auto':
        raise ValueError(f'unsupported LJQINFER_ROUTED_GMM={mode!r} (expected auto|hp|nz)')
    return 'nz' if '910B4' in _soc_name().upper() else 'hp'


def pack_projection(weight, scale):
    if weight.device.type != 'cpu' or scale.device.type != 'cpu':
        raise ValueError('offline preparation requires CPU tensors')
    if weight.dtype != torch.int8 or not weight.is_contiguous():
        raise ValueError('expected contiguous checkpoint INT4 byte storage')
    e, k = weight.shape[0], weight.shape[-1]
    n = weight.numel() // (e*k) * 2
    if n % 64 or k % 32 or tuple(scale.shape[:1]) != (e,) or scale.numel() != e*n:
        raise ValueError('invalid expert projection geometry')
    kp = (k+63)//64*64
    ws = scale.float().reshape(e,n)
    if not torch.isfinite(ws).all():
        raise ValueError('nonfinite scale')
    src = weight.view(torch.uint8).reshape(e,n//2,k)
    nz = torch.zeros((e,kp//64,n,32),dtype=torch.uint8)
    bias = torch.empty((e,n),dtype=torch.float32)
    # Bound temporary memory to one expert, not a dense whole-model expansion.
    for expert in range(e):
        x = src[expert]
        z = torch.zeros((n,kp//2),dtype=torch.uint8)
        z[0::2,:k//2] = (x[:,0::2]&15) | ((x[:,1::2]&15)<<4)
        z[1::2,:k//2] = (x[:,0::2]>>4) | (x[:,1::2]&240)
        nz[expert].copy_(z.reshape(n,kp//64,32).permute(1,0,2))
        low=(x&15).to(torch.int32); high=(x>>4).to(torch.int32)
        low=torch.where(low>=8,low-16,low)
        high=torch.where(high>=8,high-16,high)
        sums=torch.empty(n,dtype=torch.int64)
        sums[0::2]=low.sum(1);sums[1::2]=high.sum(1)
        bias[expert]=sums.float()*8*ws[expert]
    return nz.view(torch.int32).reshape(e,kp,n//8), ws.contiguous(), bias


def _hp_chunk_to_std_u8(raw_chunk, kp, n):
    """Pure-AIV arithmetic inverse of HP INT4 packing for one expert chunk -> uint8 [c, kp, n//2]."""
    c = raw_chunk.shape[0]
    z = raw_chunk.permute(0, 2, 1, 3).reshape(c, n // 2, 2, kp // 2)
    ze = z[:, :, 0, :].to(torch.int16)
    zo = z[:, :, 1, :].to(torch.int16)
    ze_hi = torch.div(ze, 16, rounding_mode='trunc')
    ze_lo = ze - ze_hi * 16
    zo_hi = torch.div(zo, 16, rounding_mode='trunc')
    zo_lo = zo - zo_hi * 16
    ke = (ze_lo + zo_lo * 16).to(torch.uint8)
    ko = (ze_hi + zo_hi * 16).to(torch.uint8)
    return torch.stack((ke, ko), dim=-1).reshape(c, n // 2, kp).transpose(1, 2)


def hp_to_std_int8(weight):
    """Exact inverse of pack_projection: HP int32 [E, Kpad, N//8] -> standard int8 [E, Kpad, N//2]."""
    if weight.dtype != torch.int32 or weight.ndim != 3 or not weight.is_contiguous():
        raise ValueError('expected contiguous HP int32 routed weight')
    e, kp, n8 = weight.shape
    n = n8 * 8
    if kp % 64 or n % 64:
        raise ValueError('invalid routed projection geometry')
    out = torch.empty((e, kp, n // 2), dtype=torch.uint8, device=weight.device)
    raw = weight.view(torch.uint8).reshape(e, kp // 64, n, 32)
    step = 64
    for start in range(0, e, step):
        end = min(start + step, e)
        out[start:end].copy_(_hp_chunk_to_std_u8(raw[start:end], kp, n))
    return out.view(torch.int8)


def hp_to_nz(weight, *, out=None):
    """Convert HP int32 [E, Kpad, N//8] into raw FRACTAL_NZ int8 [E, Kpad, N//2].

    Standard INT4 FRACTAL_NZ (format=29, storage=[E, N//64, K//16, 16, 64] INT4) is
    bit-identical to permuting standard ND uint8 [E, K//16, 16, N//64, 32] ->
    [E, N//64, K//16, 16, 32], avoiding npu_format_cast and allow_internal_format.
    When `out` aliases `weight` (e.g. a snapshot slab), conversion runs chunk-by-chunk
    in place with zero extra resident HBM.
    """
    if weight.dtype != torch.int32 or weight.ndim != 3 or not weight.is_contiguous():
        raise ValueError('expected contiguous HP int32 routed weight')
    e, kp, n8 = weight.shape
    n = n8 * 8
    if kp % 64 or n % 64:
        raise ValueError('invalid routed projection geometry')
    nbytes = weight.numel() * weight.element_size()
    if out is None:
        dst = torch.empty((e, kp, n // 2), dtype=torch.int8, device=weight.device)
    else:
        dst = out.view(torch.int8).reshape(e, kp, n // 2)
    if dst.numel() * dst.element_size() != nbytes or not dst.is_contiguous():
        raise ValueError('invalid FRACTAL_NZ output buffer')
    raw = weight.view(torch.uint8).reshape(e, kp // 64, n, 32)
    k16, n64 = kp // 16, n // 64
    step = 64
    for start in range(0, e, step):
        end = min(start + step, e)
        c = end - start
        std = _hp_chunk_to_std_u8(raw[start:end], kp, n)
        nz = (
            std.reshape(c, k16, 16, n64, 32)
            .permute(0, 3, 1, 2, 4)
            .contiguous()
            .view(torch.int8)
            .reshape(c, kp, n // 2)
        )
        dst[start:end].copy_(nz)
    return dst
