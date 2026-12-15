"""Eager BF16 mcblasLt. Each plan owns a ~256 KiB handle; bound the cache across all shapes and streams."""
import ctypes as C
import threading
from collections import OrderedDict
from itertools import islice
from ops.c588_abi import _lib,bound,call,P,I
_MAX_PLANS = 256
_plans=OrderedDict();_ws_cache={};_w8_cache={};_lock=threading.Lock();_workspace=4<<20

def _get_ws(dev, stream_id):
    import torch
    key = (dev.index, stream_id)
    buf = _ws_cache.get(key)
    if buf is None:
        buf = torch.empty((_workspace,), dtype=torch.uint8, device=dev)
        _ws_cache[key] = buf
    return buf

def _get_w8_scratch(dev, stream_id, n, k):
    import torch
    key = (dev.index, stream_id)
    need = n * k
    buf = _w8_cache.get(key)
    if buf is None or buf.numel() < need:
        buf = torch.empty((need,), dtype=torch.bfloat16, device=dev)
        _w8_cache[key] = buf
    return buf[:need].view(n, k)

def linear(x, weight, scale=None):
    import torch
    rows=x.numel()//x.shape[-1]
    if (0<rows<=8 and x.device.type=='cuda' and weight.device==x.device and weight.ndim==2 and x.shape[-1]==weight.shape[-1] and x.is_contiguous() and weight.is_contiguous()):
        mode=2 if x.dtype==torch.float32 else 1 if scale is not None else 0
        if (mode==2 and (scale is not None or weight.dtype not in (torch.float32,torch.bfloat16))) or (mode!=2 and x.dtype!=torch.bfloat16) or (mode==0 and weight.dtype!=torch.bfloat16) or (mode==1 and (weight.dtype!=torch.int8 or scale.device!=x.device or scale.dtype!=torch.float32 or scale.numel()!=weight.shape[0] or not scale.is_contiguous())):raise ValueError('short projection dtype/scale')
        y=x.new_empty((*x.shape[:-1],weight.shape[0]));call('ljq_shortdot',(x,weight,scale if scale is not None else x,y),(rows,*weight.shape,mode,int(weight.dtype==torch.float32)));return y
    if x.dtype==torch.float32 and scale is None and weight.ndim==2 and x.device==weight.device and x.device.type=="cuda":
        return x @ weight.float().T
    if x.dtype!=torch.bfloat16 or weight.ndim!=2 or x.shape[-1]!=weight.shape[1] or not x.is_contiguous() or not weight.is_contiguous() or x.device.type!='cuda' or weight.device!=x.device:raise ValueError('contiguous BF16 activations required')
    n,k=weight.shape;m=x.numel()//k;y=x.new_empty((*x.shape[:-1],n));w=weight
    if not m:return y
    with torch.cuda.device(x.device):
        st=torch.cuda.current_stream(x.device)
        if scale is not None:
            if weight.dtype!=torch.int8 or scale.numel()!=n or scale.dtype!=torch.float32:raise ValueError('W8 row scale shape/dtype')
            from ops.decode.c588_dense import _packed
            w=_packed.get((weight.device,weight.data_ptr(),(n,k),scale.data_ptr()))
            if w is None:
                w=_get_w8_scratch(x.device,st.cuda_stream,n,k);call('ljq_w8',(weight,scale,w),(n,k))
        elif w.dtype!=x.dtype:raise ValueError('BF16 weights required')
        key=(x.device.index,st.cuda_stream,m,n,k);lib=_lib();ws=_get_ws(x.device,st.cuda_stream)
        with _lock:
            if key in _plans:
                _plans.move_to_end(key)
            else:
                if len(_plans) >= _MAX_PLANS:
                    _release_oldest(_MAX_PLANS // 4)
                p=P();fn=lib.ljq_gemm_plan;fn.argtypes=[C.POINTER(P),I,I,I,I,C.c_size_t];fn.restype=I;rc=fn(C.byref(p),m,n,k,0,_workspace)
                if rc:raise RuntimeError(f'gemm_plan {rc}')
                _plans[key]=(p,st)
            rc=bound(lib,'ljq_gemm')(_plans[key][0],w.data_ptr(),x.data_ptr(),y.data_ptr(),ws.data_ptr(),st.cuda_stream)
        if rc:raise RuntimeError(f'gemm {rc}')
        for t in (w,x,y,ws):t.record_stream(st)
    return y

def _release_oldest(count):
    """Caller holds _lock. Drain each affected stream once before deleting plans."""
    import torch
    close = _lib().ljq_gemm_close
    close.argtypes, close.restype = [P], None
    streams = {}
    for key in islice(_plans, count):
        streams.setdefault(key[:2], []).append(key)
    for (device, _), keys in streams.items():
        with torch.cuda.device(device):
            _plans[keys[0]][1].synchronize()
            for key in keys:
                close(_plans.pop(key)[0])


def close_plans():
    with _lock:
        _release_oldest(len(_plans))
        _ws_cache.clear()
        _w8_cache.clear()
