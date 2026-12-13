"""Resident routed FFN: wave64 grouped MMA for long rows, direct dots for short rows."""
import ctypes as C
from pathlib import Path
from ops.maca import P,I,checked
class Slots:
    def __init__(self,r):
        self.r=r;m=r.m
        if not 1<=m<=8192:raise ValueError('slot row count')
        lib=C.CDLL(str(Path(__file__).resolve().parents[2]/'build/libljq_slots.so'))
        self.short_up=checked(lib,'slots_up',*([P]*8),I,P);self.short_down=checked(lib,'slots_down',*([P]*7),I,P);self.emit=checked(lib,'slots_emit',*([P]*5),I,P)
        self.up=checked(lib,'grouped_up',*([P]*11),I,P)
        self.down=checked(lib,'grouped_down',*([P]*9),I,P)
        self.s=[[(r.arena.take(l,('slot',i),n*6*m) if r.arena else l.buffer(n*6*m)) for i,n in enumerate((5120*4,144*4,4,144,4))] for l in r.lanes]
    def run(self,x,logits,bias,reduce=True):
        r=self.r;m=r.m;slab=r.weights.expert_slabs.base
        for l,b,(dot,h,mx,q,sc),xx,zz,bb in zip(r.lanes,r.b,self.s,x,logits,bias):
            i=l.device;l.select(i);r.route(zz,bb,*b[:5],m,l.stream);r.quant(xx,b[5],b[6],m,5120,l.stream);(self.up if m>=16 else self.short_up)(slab[r.layer,i],b[0],*([b[3],b[2],b[4]] if m>=16 else []),b[5],b[6],b[1],dot,h,mx,m,l.stream)
        for j,p in enumerate(r.pairs):p.allreduce([v[2] for v in self.s[j*2:j*2+2]],6*m,op='max')
        for l,b,(dot,h,mx,q,sc) in zip(r.lanes,r.b,self.s):
            i=l.device;l.select(i);(self.down if m>=16 else self.short_down)(slab[r.layer,i],*([b[3],b[2],b[4]] if m>=16 else [b[0]]),h,mx,q,sc,dot,m,l.stream)
        out=[]
        for j,p in enumerate(r.pairs):
            i=j*2;p.allreduce([v[0] for v in self.s[i:i+2]],6*m*5120,dtype='i32');l=r.lanes[i];l.select(i);y=r.tmp[i].out;self.emit(slab[r.layer,i],r.b[i][0],self.s[i][0],self.s[i][4],y,m,l.stream);out.append(y)
        if reduce:r.tp.allreduce(out,m*5120)
        return out

"""Shared TP plus complete routed expert result, with one merged FP32 reduction."""
import torch

from ops.prefill import residual as r
from ops.prefill.maca_routed import PackedRouted


def _sharded_route(x, weight, bias, *, topk, temperature, scale, normalize, score, parallel):
    rows, world = len(x), parallel.world
    share = rows // world
    x_loc = x.narrow(0, parallel.rank * share, share)
    p_loc, ids_loc = r.route(
        x_loc, weight, bias,
        topk=topk, temperature=temperature, scale=scale,
        normalize=normalize, score=score)
    p_full = p_loc.new_empty((world, share, topk))
    parallel.logits(p_loc.contiguous(), out=p_full)
    ids_i32 = ids_loc.to(torch.int32).contiguous()
    ids_f32 = torch.empty((world, share, topk), device=x.device, dtype=torch.float32)
    parallel.logits(ids_i32.view(torch.float32), out=ids_f32)
    return p_full.reshape(rows, topk), ids_f32.view(torch.int32).reshape(rows, topk).long()


class PrefillMoE:
    def __init__(self, layer, config, weights, linear, parallel, workspace):
        self.p, self.c, self.w = f'layers.{layer}.ffn', config, weights
        self.linear, self.parallel = linear, parallel
        backend = PackedRouted
        if hasattr(parallel, "ep_rank"):
            from ops.prefill.ep16_routed import PackedRouted as backend
        self.routed = backend(self.p, config, weights, parallel, workspace)

    def __call__(self, x, *, output_rows=None):
        cap = getattr(self.routed.workspace, 'capacity', len(x)) if hasattr(self.routed, 'workspace') else len(x)
        world = getattr(self.parallel, 'world', 1)
        shard = output_rows is not None and world == 16 and len(x) % world == 0
        if shard and len(x) > cap and cap % world == 0:
            # Each workspace tile contributes an equal stripe to each residual owner.
            tiles = x.view(world, -1, x.size(1)).split(cap // world, dim=1)
            rank = self.parallel.rank
            return torch.cat([self(t.contiguous().flatten(0, 1), output_rows=slice(rank * t.size(1), (rank + 1) * t.size(1)))
                              for t in tiles])
        if len(x) > cap:
            # Collective sequence must remain identical on all ranks.
            parts = []
            for start in range(0, len(x), cap):
                part = self(x[start:start+cap]); lo, hi = (start,start+len(part)) if output_rows is None else (max(start,output_rows.start),min(start+len(part),output_rows.stop))
                if hi > lo: parts.append(part[lo-start:hi-start])
            return torch.cat(parts)
        c, lin, w, p = self.c, self.linear, self.w, self.p
        def shared_ffn():
            gate,up=lin.pair('s_w1','s_w3',x) if hasattr(lin,'pair') else (lin('s_w1',x),lin('s_w3',x))
            act=r.swiglu(gate,up,c['swiglu_limit'])
            return lin('s_w2',act)
        overlap = getattr(self.routed,'copies',0)>1 and len(x)>=256 and x.is_cuda
        if not overlap:shared=shared_ffn()
        if world > 1 and len(x) >= 256 and len(x) % world == 0 and x.device.type == 'cuda':
            probabilities, ids = _sharded_route(
                x, w[p+'.gate.weight'], w[p+'.gate.bias'],
                topk=c['n_activated_experts'], temperature=c['gate_temp'],
                scale=c['route_scale'], normalize=c['norm_topk_prob'],
                score=c['score_func'], parallel=self.parallel)
        else:
            probabilities, ids = r.route(
                x, w[p+'.gate.weight'], w[p+'.gate.bias'],
                topk=c['n_activated_experts'], temperature=c['gate_temp'],
                scale=c['route_scale'], normalize=c['norm_topk_prob'], score=c['score_func'])
        if overlap:
            total,shared = self.routed(x,ids,probabilities,reduce=False,shared_ffn=shared_ffn)
        else:total = self.routed(x, ids, probabilities, reduce=False)
        if hasattr(self.parallel,"ep_rank"):
            if shared is not None and (getattr(self.parallel,"whole_shared",False) or not self.parallel.ep_rank % 2):
                total.add_(shared)
            if getattr(self.parallel,"ep_bf16",False): total=total.to(x.dtype)
            if shard:
                local = total.new_empty((len(x) // world, total.size(1)))
                return self.parallel.scatter(total, out=local).to(x.dtype)
            self.parallel.ep_sum(total)
        else:
            total.add_(shared)
            self.parallel.sum(total)
        return (total if output_rows is None else total[output_rows]).to(x.dtype)
