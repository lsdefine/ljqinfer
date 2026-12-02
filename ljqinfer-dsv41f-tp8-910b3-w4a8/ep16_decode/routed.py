"""Eager EP16 oracle. Two TP8 lanes; local attention/Past sharding is unchanged.
Each peer pair exchanges the two lane inputs once (not six copies per token).
Only one global rank evaluates each expert. Not graph-capture safe.
"""
import torch
import torch.distributed as dist

class Mesh:
    def __init__(self):
        if dist.get_world_size()!=16: raise ValueError('requires exactly two TP8 lanes')
        self.rank=dist.get_rank(); self.lane,self.local=divmod(self.rank,8)
        for i in range(2):
            g=dist.new_group(list(range(8*i,8*i+8)))
            if i==self.lane: self.tp=g
        for i in range(8):
            g=dist.new_group([i,i+8]);
            if i==self.local: self.peer=g

    def gather_pair(self,v):
        parts=[torch.empty_like(v) for _ in range(2)]
        dist.all_gather(parts,v.contiguous(),group=self.peer)
        return torch.cat(parts)

    def routed(self,x,ids,prob,expert):
        # Each lane must present the same physical B; inactive rows are padded by caller.
        if x.ndim!=2 or ids.shape!=(len(x),6) or prob.shape!=ids.shape: raise ValueError('invalid route')
        if ids.dtype!=torch.int64 or prob.dtype!=torch.float32: raise ValueError('invalid metadata')
        h=self.gather_pair(x); keys=self.gather_pair(ids).flatten(); w=self.gather_pair(prob).flatten()
        mask=(keys>=self.rank*24)&(keys<(self.rank+1)*24); loc=mask.nonzero().flatten()
        part=torch.zeros(h.shape,dtype=torch.float32,device=x.device)
        if loc.numel():
            eid=keys[loc]-self.rank*24; order=eid.float().argsort(stable=True); loc=loc[order]; eid=eid[order]
            rows=loc//6; vals=expert(h[rows],eid,w[loc]); part.index_add_(0,rows,vals.float())
        # Grouped sum once, then exchange only the foreign lane partial, not both lanes.
        dist.all_reduce(part,group=self.tp); own,foreign=(part.chunk(2)[j] for j in (self.lane,1-self.lane))
        # Symmetric all_gather is a portable oracle; production can use pairwise sendrecv.
        recv=[torch.empty_like(foreign) for _ in range(2)];dist.all_gather(recv,foreign.contiguous(),group=self.peer)
        return own+recv[1-self.lane]
