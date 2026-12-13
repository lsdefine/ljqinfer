"""Gather only requested host rows, with FP32 dequantization."""
import ctypes as C
from pathlib import Path
from functools import lru_cache
import torch

@lru_cache(maxsize=1)
def _half_kernel():
    path = Path(__file__).resolve().parents[2] / 'build' / 'libengram_half14.so'
    if not path.is_file():
        return None
    fn = C.CDLL(str(path)).gather_half
    fn.argtypes = [C.c_void_p]*4 + [C.c_int64, C.c_int, C.c_int, C.c_int]
    fn.restype = C.c_int
    return fn

def gather(weight, scale, ids, half=None):
    """Contiguous CPU table + selected int64 IDs -> owned BF16[...,256]."""
    if (weight.device.type != 'cpu' or scale.device.type != 'cpu'
            or weight.dtype != torch.int8 or scale.dtype not in (torch.float32, torch.uint8)
            or weight.ndim != 2 or weight.shape[1] != 256
            or scale.shape != (weight.shape[0], 8)
            or not weight.is_contiguous() or not scale.is_contiguous()):
        raise ValueError('expected CPU contiguous int8 [rows,256], float32 [rows,8]')
    if ids.device.type != 'cpu' or ids.dtype != torch.int64:
        raise ValueError('expected CPU int64 IDs')
    flat = ids.reshape(-1)
    if half in (0, 1) and flat.numel() < (1 << 31) and (fn := _half_kernel()) is not None:
        out = torch.empty((*ids.shape, 128), device='cpu', dtype=torch.bfloat16)
        flat = flat.contiguous()
        if fn(weight.data_ptr(), scale.data_ptr(), flat.data_ptr(), out.data_ptr(),
              weight.size(0), flat.numel(), half, int(scale.dtype == torch.uint8)):
            raise ValueError('hash row out of range')
        return out
    if flat.numel() and (flat.min() < 0 or flat.max() >= weight.size(0)):
        raise ValueError('hash row out of range')
    rows = weight.index_select(0, flat).view(-1, 8, 32)
    sc = scale.index_select(0,flat)
    if half is not None:
        if half not in (0, 1):raise ValueError("invalid Engram half")
        rows = rows[:, 4*half:4*half+4]
        sc = sc[:, 4*half:4*half+4]
    if sc.dtype == torch.uint8:
        sc = torch.ldexp(torch.ones_like(sc,dtype=torch.float32),sc.int()-127).masked_fill(sc==255,float("nan"))
    return (rows.float() * sc.unsqueeze(-1)).bfloat16().reshape(*ids.shape, 256 if half is None else 128)
