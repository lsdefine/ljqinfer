"""Fixed-Q6 current-stream leaf. Caller owns output; no host sync."""
import ctypes as C
from ops.c588_abi import call

def kv_prepare(x, weight, freqs, out, batch, eps):
    import torch
    if tuple(freqs.shape)==(6*batch,32,2) and freqs.is_contiguous(): freqs=freqs.view(6*batch,64)
    if (not 1<=batch<=128 or tuple(x.shape)!=(6*batch,512) or x.shape!=out.shape or weight.shape!=(512,) or freqs.shape!=(6*batch,64) or x.dtype!=torch.bfloat16 or out.dtype!=x.dtype or weight.dtype!=torch.float32 or freqs.dtype!=torch.float32):raise ValueError('unexpected Q6 storage')
    lo=out.data_ptr();hi=lo+out.numel()*out.element_size()
    for t in (x,weight,freqs):
        if t is x and t.data_ptr()==lo:continue
        a=t.data_ptr();b=a+t.numel()*t.element_size()
        if a<hi and lo<b:raise ValueError('partial alias')
    call('ljq_kv_prepare',(x,weight,freqs,out),(batch,C.c_float(eps)))


def qakv_prepare(qkr, q_weight, kv_weight, freqs, qn, kv, batch, eps):
    import torch
    if tuple(freqs.shape)==(6*batch,32,2) and freqs.is_contiguous(): freqs=freqs.view(6*batch,64)
    if (not 1<=batch<=128 or tuple(qkr.shape)!=(6*batch,1792) or tuple(qn.shape)!=(6*batch,1280) or tuple(kv.shape)!=(6*batch,512)
        or q_weight.shape!=(1280,) or kv_weight.shape!=(512,) or freqs.shape!=(6*batch,64)
        or qkr.dtype!=torch.bfloat16 or qn.dtype!=torch.bfloat16 or kv.dtype!=torch.bfloat16
        or q_weight.dtype!=torch.float32 or kv_weight.dtype!=torch.float32 or freqs.dtype!=torch.float32):
        raise ValueError('unexpected Q6 qakv storage')
    call('ljq_qakv_prepare',(qkr,q_weight,kv_weight,freqs,qn,kv),(batch,C.c_float(eps)))
