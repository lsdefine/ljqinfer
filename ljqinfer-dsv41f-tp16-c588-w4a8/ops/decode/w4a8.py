"""Decode dynamic per-row quantization and signed HP grouped matmul."""
import torch
from ops.c588_abi import call

class W4A8GroupedMatmul:
    workspace_bytes=0
    def __init__(self,x,weight,scale,bias,ends,out,*,quantized,counts,raw_quantized,token_scale,projected=None):
        m,k=x.shape; e=len(ends); n=out.shape[1]; kp=(k+63)//64*64
        if weight.shape!=(e,kp,n//8) or weight.dtype!=torch.int32 or scale.shape!=(e,1,n) or scale.dtype!=torch.int64: raise ValueError('signed HP layout required')
        self.storage=x,weight,out,ends
        self.scale,self.q,self.counts,self.raw,self.ts=scale,quantized,counts,raw_quantized,token_scale
        self.half=out if projected is None else projected
        if self.half.dtype!=torch.float16 or self.half.shape!=out.shape or self.q.shape!=(m,kp): raise ValueError('W4 working storage')
        specs=((x,(m,k),torch.bfloat16),(ends,(e,),torch.int64),(bias,(e,n),torch.float32),
               (counts,(e,),torch.int64),(quantized,(m,kp),torch.int8),(raw_quantized,(m,k),torch.int8),
               (token_scale,(m,),torch.float32))
        if n%8 or e<=0 or min(m,k,n)<1 or out.shape!=(m,n) or out.dtype not in (torch.float16,torch.bfloat16): raise ValueError('invalid output shape or type')
        if any(t.shape!=shape or t.dtype!=kind for t,shape,kind in specs): raise ValueError('invalid grouped buffer')
        if x.device.type!='cuda' or any(t.device!=x.device or not t.is_contiguous() for t in (x,weight,bias,ends,out,counts,quantized,raw_quantized,token_scale,scale,self.half)): raise ValueError('grouped buffers must be contiguous on one die')
        self.closed=False
    def __call__(self,workspace):
        if self.closed: raise RuntimeError('closed projection')
        x,w,y,ends=self.storage; m,k=x.shape
        self.ts.copy_(x.float().abs().amax(1)/127)
        self.raw.copy_((x.float()/torch.where(self.ts==0,1,self.ts)[:,None]).round().clamp(-127,127))
        self.q[:,:k].copy_(self.raw);self.q[:,k:].zero_()
        self.counts[:1].copy_(ends[:1]);self.counts[1:].copy_(ends[1:]-ends[:-1])
        call('ljq_decode_hp',(self.q,w,self.scale,ends,self.ts,self.half),(m,len(ends),self.q.shape[1],y.shape[1]))
        if y is not self.half:y.copy_(self.half)
        return y
    def close(self):self.closed=True
