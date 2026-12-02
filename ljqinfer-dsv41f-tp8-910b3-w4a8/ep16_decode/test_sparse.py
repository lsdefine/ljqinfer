"""B32/Q6 hardware acceptance of one routed layer, not an engine benchmark."""
import os,time,statistics
import torch,torch_npu,torch.distributed as dist
from .bank import load_layer
from .expert import Experts
from .routed import Mesh
from ops.prefill.native import ops

def run():
    torch.npu.set_device(int(os.environ['LOCAL_RANK']));dev=torch.device('npu',int(os.environ['LOCAL_RANK']));dist.init_process_group('hccl');m=Mesh();t=96
    bank=load_layer(os.environ['MODEL_ROOT'],0,m.rank);e=Experts(bank,dev);del bank
    def inputs(lane):
        gen=torch.Generator().manual_seed(31+lane);x=torch.randn(t,5120,generator=gen).bfloat16();prob=torch.rand(t,6,generator=gen).softmax(-1);ids=torch.rand(t,384,generator=gen).topk(6).indices;return x.to(dev),ids.to(dev),prob.to(dev)
    x,ids,prob=inputs(m.lane);y=m.routed(x,ids,prob,e);torch.npu.synchronize()
    # Independent owner loop: for each lane and owned expert, pack in Python,
    # then combine global partials across all 16 ranks, not via Mesh.routed.
    for lane in range(2):
        h,k,w=inputs(lane); pairs=[];ks=k.cpu();ws=w.cpu()
        for local in range(24):
            rows,pos=(ks==m.rank*24+local).nonzero(as_tuple=True);pairs.extend((int(r),local,float(ws[r,c])) for r,c in zip(rows,pos))
        part=torch.zeros((t,5120),dtype=torch.float32,device=dev)
        if pairs:
            rows,ei,wt=zip(*pairs);rows=torch.tensor(rows,device=dev);z=e(h[rows],torch.tensor(ei,device=dev),torch.tensor(wt,device=dev));part.index_add_(0,rows,z.float())
        dist.all_reduce(part);torch.npu.synchronize()
        if lane==m.lane:torch.testing.assert_close(y.cpu(),part.cpu(),atol=2e-5,rtol=1e-5)
    from .fast import FastLayer as FixedLayer
    op=FixedLayer(m,e); out=op(x,ids,prob);torch.npu.synchronize();torch.testing.assert_close(out.cpu(),y.cpu(),atol=2e-5,rtol=1e-5);print('FIXED_EAGER_PASS',m.rank,flush=True)
    graph=torch.npu.NPUGraph();torch.npu.synchronize()
    with torch.npu.graph(graph):out=op(x,ids,prob)
    ids.copy_((ids+17)%384);y=m.routed(x,ids,prob,e);graph.replay();torch.npu.synchronize();torch.testing.assert_close(out.cpu(),y.cpu(),atol=2e-5,rtol=1e-5);print('FIXED_GRAPH_PASS',m.rank,flush=True)
    from .sparse import SparseLayer as FastLayer
    fast=FastLayer(m,e); fy=fast(x,ids,prob);torch.npu.synchronize();torch.testing.assert_close(fy.cpu(),y.cpu(),atol=2e-5,rtol=1e-5)
    fg=torch.npu.NPUGraph()
    with torch.npu.graph(fg):fy=fast(x,ids,prob)
    for skew in (True,False):
        ids.copy_(torch.arange(6,device=dev).expand_as(ids) if skew else inputs(m.lane)[1]);y=m.routed(x,ids,prob,e);fg.replay();torch.npu.synchronize();torch.testing.assert_close(fy.cpu(),y.cpu(),atol=3e-5,rtol=1e-5)
    for g,name in ((graph,'base'),(fg,'fast'),(fg,'fast'),(graph,'base')):
        dist.barrier();torch.npu.synchronize();st=time.perf_counter()
        for _ in range(96):g.replay()
        torch.npu.synchronize();ms=torch.tensor([(time.perf_counter()-st)*1000/96],device=dev);dist.all_reduce(ms,op=dist.ReduceOp.MAX)
        if m.rank==0:print('AB96',name,float(ms.cpu()),flush=True)
    dist.destroy_process_group()
if __name__=='__main__':run()
