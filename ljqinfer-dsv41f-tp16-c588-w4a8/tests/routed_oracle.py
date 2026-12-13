"""Test-only signed W4A8 oracle for HP-packed rank-local weights; short rows.
No persistent unpacked weights. Signed arithmetic has no unsigned-dot bias.
"""
import torch
from ops.prefill import residual as r

def _quant(x):
    scale=x.float().abs().amax(-1,keepdim=True)/127
    safe=torch.where(scale==0,torch.ones_like(scale),scale)
    return (x.float()/safe).round().clamp(-127,127),scale

def _dot(x,w,sc,e):
    if w.dtype!=torch.int32:raise ValueError('HP-packed int32 expected')
    n=sc.shape[-1];kp=w.shape[1];raw=w[e].view(torch.uint8).reshape(kp//64,n,32).transpose(0,1).reshape(n,kp//2)
    u=torch.stack((raw&15,raw>>4),-1).reshape(n,kp);signed=(u.to(torch.int16)^8)-8
    quant,ts=_quant(x);dot=quant @ signed[:,:x.shape[-1]].float().T
    return (dot*sc[e].float()*ts).half().bfloat16()

class PackedRouted:
    def __init__(self,prefix,config,weights,parallel):self.p,self.w,self.parallel,self.limit=prefix,weights,parallel,config['swiglu_limit']
    def __call__(self,x,ids,probabilities,*,before_sum=None,reduce=True):
        w,p=self.w,self.p;out=torch.empty((*ids.shape,x.shape[-1]),dtype=x.dtype,device=x.device)
        for e in ids.unique().tolist():
            row,lane=torch.where(ids==e)
            h=_dot(x[row],w[p+'.w13.weight'],w[p+'.w13.scale'],e);g,u=h.chunk(2,-1)
            a=r.swiglu(g,u,self.limit,probabilities[row,lane,None]);out[row,lane]=_dot(a,w[p+'.w2.weight'],w[p+'.w2.scale'],e)
        total=out[:,0].float()
        for i in range(1,ids.shape[1]):total=total+out[:,i].float()
        if reduce:
            if before_sum is not None:torch.cuda.current_stream(x.device).wait_event(before_sum)
            self.parallel.sum(total)
        return total
