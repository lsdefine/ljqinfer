import torch,torch_npu,statistics,time
from ep16_decode.bucket import bucket
torch.npu.set_device(0);dev='npu';torch.manual_seed(761)
def ref(packed,rank):
 q,h=packed.split((5120,52),1);keys,w,s=h.contiguous().view(torch.int32).split((6,6,1),1);w=w.contiguous().view(torch.float32).flatten();s=s.contiguous().view(torch.float32).flatten();k=keys.flatten().long()-24*rank;v=(k>=0)&(k<24);k=torch.where(v,k,24);o=k.float().argsort(stable=True);rows=o//6;cnt=torch.zeros(25,dtype=torch.int64,device=dev);cnt.scatter_add_(0,k,torch.ones_like(k));inv=torch.empty_like(k,dtype=torch.int32);inv.scatter_(0,o,torch.arange(len(k),device=dev,dtype=torch.int32));return q[rows],s[rows],w[o],cnt[:24],torch.where(v,inv,-1)
x=torch.randint(-128,128,(192,5120),device=dev,dtype=torch.int8);w=torch.rand(192,6,device=dev);sc=torch.rand(192,1,device=dev);rank=7
for case in ('zero','one','hot','stripe','random'):
 k=torch.randint(0,384,(192,6),device=dev,dtype=torch.int32)
 if case in ('zero','one'):k.zero_();k[0,0]=rank*24 if case=='one' else 0
 if case=='hot':k.fill_(rank*24+23)
 if case=='stripe':k=(torch.arange(1152,device=dev)%24+24*rank).int().reshape(192,6)
 xh=torch.cat((x,torch.cat((k,w.view(torch.int32),sc.view(torch.int32)),1).view(torch.int8)),1);gs=[]
 for f in (ref,bucket):
  g=torch.npu.NPUGraph()
  with torch.npu.graph(g):y=f(xh,rank)
  g.replay();torch.npu.synchronize();gs.append((g,y))
 a,b=[y for g,y in gs];n=int(a[3].sum());assert all(torch.equal(a[j][:n].cpu(),b[j][:n].cpu()) for j in range(3)) and all(torch.equal(a[j].cpu(),b[j].cpu()) for j in (3,4)),case
 ts=[[],[]]
 for j in (0,1,1,0)*3:
  g=gs[j][0];torch.npu.synchronize();t=time.perf_counter()
  for _ in range(64):g.replay()
  torch.npu.synchronize();ts[j].append((time.perf_counter()-t)*1e6/64)
 print('BUCKET_US',case,n,*map(statistics.median,ts),flush=True)
