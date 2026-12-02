"""Route each quantized token once; merge the two expert-owner contributions first."""
import torch
import torch.distributed as dist
from ops.prefill.native import ops

class FastLayer:
    def __init__(self,mesh,bank):
        self.mesh,self.bank=mesh,bank.bank

    def gather(self,t):
        out=t.new_empty((2*len(t),*t.shape[1:]))
        dist.all_gather_into_tensor(out,t.contiguous(),group=self.mesh.peer)
        return out

    def __call__(self,x,ids,prob):
        m=self.mesh
        q,scale=ops.dynamic_quant(x)
        q=self.gather(q)
        header=torch.cat((ids.int(),prob.view(torch.int32),scale.reshape(-1,1).view(torch.int32)),dim=1)
        keys,weights,scales=self.gather(header).split((6,6,1),dim=1)
        weights=weights.contiguous().view(torch.float32).flatten()
        scales=scales.contiguous().view(torch.float32).flatten()
        k=keys.flatten().long()-24*m.rank
        valid=(k>=0)&(k<24)
        k=torch.where(valid,k,24)
        order=k.float().argsort(stable=True)
        rows=order//6
        cnt=torch.zeros(25,dtype=torch.int64,device=x.device)
        cnt.scatter_add_(0,k,torch.ones_like(k))
        cnt=cnt[:24]
        raw=ops.grouped_int4(q[rows],*self.bank['w13'],scales[rows],cnt)
        g,u=raw.bfloat16().float().chunk(2,dim=1)
        a=(torch.nn.functional.silu(g.clamp(max=10))*u.clamp(-10,10)*weights[order,None]).bfloat16()
        # Uninitialized GMM tail must never feed quantization or reduction.
        keep=valid[order,None]
        qa,sa=ops.dynamic_quant(torch.where(keep,a,0))
        z=ops.grouped_int4(qa,*self.bank['w2'],sa,cnt)
        part=torch.zeros((2*len(x),x.shape[1]),dtype=torch.float32,device=x.device)
        part.index_add_(0,rows,torch.where(keep,z,0).bfloat16().float())
        out=torch.empty_like(part[:len(x)])
        dist.reduce_scatter_tensor(out,part,group=m.peer)
        dist.all_reduce(out,group=m.tp)
        return out
