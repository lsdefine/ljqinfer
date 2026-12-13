import ctypes as C
from functools import lru_cache
from ops.native_lib import library as native_library
import torch
from ops.c588_abi import call, SIGNATURES, P, I, F

@lru_cache(None)
def library():
    SIGNATURES.update(hc4_finish=(P,)*5+(I,P),hc4_gates=(P,)*6+(I,F,P))
    return native_library('libhc4.so')

def finish(y,h,post,comb):
    n=len(h)
    if (n<1 or h.shape!=(n,4,5120) or y.shape!=(n,5120) or post.shape!=(n,4) or comb.shape!=(n,4,4) or
        not h.is_cuda or h.dtype!=torch.bfloat16 or y.dtype!=h.dtype or post.dtype!=torch.float32 or comb.dtype!=post.dtype):return None
    out=torch.empty_like(h);call('hc4_finish',(y.contiguous(),h.contiguous(),post.contiguous(),comb.contiguous(),out),(n,),library());return out

def gates(z,scale,base,eps):
    n=len(z);p=z.new_empty((n,4));q=z.new_empty((n,4));c=z.new_empty((n,4,4));call('hc4_gates',(z,scale,base,p,q,c),(n,F(eps)),library());return p,q,c
