"""Eager hardware path for the routed callback; not a captured worker."""
import torch
class Experts:
    def __init__(self,bank,device):
        import torch_npu
        self.bank={}
        for name,(w,s,b) in bank.items():
            enc=torch_npu.npu_trans_quant_param(s.to(device).flatten()).reshape(s.shape[0],1,s.shape[1]);self.bank[name]=(w.to(device),enc,b.to(device))
    def __call__(self,x,eid,prob):
        from ops.prefill.native import ops
        cnt=torch.zeros(24,dtype=torch.int64,device=x.device);cnt.scatter_add_(0,eid,torch.ones_like(eid))
        q,s=ops.dynamic_quant(x.contiguous());h=ops.grouped_int4(q,*self.bank['w13'],s,cnt).bfloat16().float();g,u=h.chunk(2,dim=-1)
        a=(torch.nn.functional.silu(g.clamp(max=10))*u.clamp(-10,10)*prob[:,None]).bfloat16();q,s=ops.dynamic_quant(a)
        return ops.grouped_int4(q,*self.bank['w2'],s,cnt).bfloat16()
