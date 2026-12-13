"""Direct selected-KV MMA, encoder and CED. Sink is a denominator-only lane."""
import ctypes as C
from ops.native_lib import library

def attend(q,local,bank,selected,pos,meta,sink,ratio):
    import torch
    if q.shape[1:] not in ((4,512),(8,512)) or not q.is_cuda:return None
    bank=bank if ratio else local; ids=selected if ratio else pos
    if any(x.dtype!=torch.bfloat16 or not x.is_contiguous() for x in (q,bank,local)) or local.shape[1:]!=(512,) or bank.shape[1:]!=(512,):return None
    if any(x.dtype!=torch.int64 or not x.is_contiguous() for x in (ids,pos,meta)) or pos.shape!=(len(q),) or meta.numel()!=2 or sink.numel()!=q.shape[1]:return None
    if ratio not in (0,1,2) or ratio and (ids.ndim!=2 or len(ids)!=len(q)):return None
    y=torch.empty_like(q);s=sink.float().contiguous();args=(q,local,s,bank,ids,pos,meta,y)
    if any(x.device!=q.device for x in args):raise ValueError('attention device mismatch')
    tmp=q.new_empty((len(q),4,8,514),dtype=torch.float32) if len(q)==128 else None
    rc=library('libdirect_flash4.so' if q.shape[1]==4 else 'libdirect_flash.so').direct_flash(*(C.c_void_p(x.data_ptr()) for x in args),ratio,len(bank),len(local),ids.shape[1] if ratio else 0,len(q),C.c_void_p(tmp.data_ptr() if tmp is not None else 0),C.c_void_p(torch.cuda.current_stream(q.device).cuda_stream))
    if rc:raise RuntimeError(('direct flash launch',rc))
    return y
