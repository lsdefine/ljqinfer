import torch, json
from routed_oracle import PackedRouted as Reference
from ops.prefill.maca_routed import PackedRouted, RoutedWorkspace
torch.manual_seed(1414);d='cuda';e,k,n=384,5120,576;w={};c={'swiglu_limit':10}
for stem,kp,nc in [('w13',k,n),('w2',320,k)]:
 w['ff.'+stem+'.weight']=torch.randint(-2147483647,2147483647,(e,kp,nc//8),device=d,dtype=torch.int32)
 w['ff.'+stem+'.scale']=torch.rand(e,nc,device=d)*.003
ref=Reference('ff',c,w,None);ws=RoutedWorkspace(d,8192,e,10);op=PackedRouted('ff',c,w,None,ws)
for m in (128,8192):
 x=torch.randn(m,k,device=d).bfloat16();ids=torch.randint(0,e,(m,6),device=d);p=torch.rand(m,6,device=d)
 def sample(f):
  a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True);a.record();y=f(x,ids,p,reduce=False);b.record();b.synchronize();return y,a.elapsed_time(b)
 exp,old=sample(ref);y,new=sample(op);diff=(exp-y).abs();print('full geometry',m,'neq',(diff!=0).sum().item(),'max',diff.max().item(),'old/new ms',old,new,flush=True);assert torch.equal(y,exp)
 stream=torch.cuda.Stream();torch.cuda.synchronize();print('warm side stream',m,flush=True)
 with torch.cuda.stream(stream):op(x,ids,p,reduce=False)
 stream.synchronize();g=torch.cuda.CUDAGraph();print('capture',flush=True)
 with torch.cuda.graph(g,stream=stream):z=op(x,ids,p,reduce=False)
 print('captured',flush=True);before=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats()
 with torch.cuda.stream(stream):
  for i in range(100):g.replay()
 stream.synchronize();peak=torch.cuda.max_memory_allocated();assert torch.equal(z,exp) and before==peak
 print('100 replays final exact; no peak growth',m,before,flush=True)
