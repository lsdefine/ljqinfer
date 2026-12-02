"""Fixed maximum routing storage; HP group counts delimit the initialized prefix."""
import torch,torch.distributed as dist
from ops.prefill.native import ops
class FixedLayer:
    def __init__(self,mesh,bank):self.mesh,self.bank=mesh,bank.bank
    def __call__(self,x,ids,prob):
        m=self.mesh; h=m.gather_pair(x);meta=torch.cat((ids.int(),prob.view(torch.int32)),1); keys,w=m.gather_pair(meta).split(6,dim=1);k=keys.flatten().long()-24*m.rank;w=w.contiguous().view(torch.float32).flatten();valid=(k>=0)&(k<24);k=torch.where(valid,k,24); order=k.float().argsort(stable=True);rows=order//6;keep=valid[order];cnt=torch.zeros(25,dtype=torch.int64,device=x.device);cnt.scatter_add_(0,k,torch.ones_like(k));cnt=cnt[:24]
        q,s=ops.dynamic_quant(h[rows]);raw=ops.grouped_int4(q,*self.bank['w13'],s,cnt);v=torch.where(keep[:,None],raw,0).bfloat16().float();g,u=v.chunk(2,dim=1);a=(torch.nn.functional.silu(g.clamp(max=10))*u.clamp(-10,10)*w[order,None]).bfloat16();q,s=ops.dynamic_quant(a);z=ops.grouped_int4(q,*self.bank['w2'],s,cnt);z=torch.where(keep[:,None],z,0).bfloat16().float();part=torch.zeros_like(h,dtype=torch.float32);part.index_add_(0,rows,z);dist.all_reduce(part,group=m.tp);parts=part.chunk(2);remote=m.gather_pair(parts[1-m.lane].contiguous()).chunk(2)[1-m.lane];return parts[m.lane]+remote
