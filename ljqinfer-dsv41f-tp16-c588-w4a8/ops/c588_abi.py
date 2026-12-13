"""Lazy MACA ABI: no Torch import/allocator or device work at module import."""
import ctypes as C
from pathlib import Path
from functools import lru_cache
@lru_cache(None)
def _lib():
    return C.CDLL(str(Path(__file__).resolve().parents[1]/'build/libljqinfer_c588_ops.so'))
P=C.c_void_p;I=C.c_int;F=C.c_float
SIGNATURES={'ljq_decode_hp':(P,)*6+(I,)*4+(P,),'ljq_shortatt':(P,)*8+(I,)*7+(P,),'ljq_shortdot':(P,)*4+(I,)*5+(P,),'ljq_norm_any':(P,)*3+(I,)*4+(F,P),'ljq_w8':(P,)*3+(I,I,P),'ljq_gemm':(P,)*6,'ljq_table_rot':(P,)*2+(I,)*5+(P,), 'ljq_qdq':(P,I,P), 'ljq_fp4':(P,P,I,I,P), 'ljq_fold':(P,)*5+(I,I,I,P), 'ljq_freqs':(P,P,P,I,I,P), 'ljq_kv_prepare':(P,P,P,P,I,F,P), 'ljq_qakv_prepare':(P,)*6+(I,F,P)}

def bound(lib,name):
    fn=getattr(lib,name);fn.argtypes=SIGNATURES[name];fn.restype=I;return fn

def call(name, tensors, scalars, library=None):
    import torch
    device=tensors[0].device
    if device.type!='cuda' or any(t.device!=device or not t.is_contiguous() for t in tensors):
        raise ValueError('expected contiguous tensors on one MACA CUDA-compatible device')
    with torch.cuda.device(device):
        st=torch.cuda.current_stream(device)
        rc=bound(library if library is not None else _lib(),name)(*[C.c_void_p(t.data_ptr()) for t in tensors],*scalars,C.c_void_p(st.cuda_stream))
        if rc: raise RuntimeError(f'{name}: MACA status {rc}')
        for t in tensors:t.record_stream(st)
