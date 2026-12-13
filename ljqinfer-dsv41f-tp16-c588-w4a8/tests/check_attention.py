import torch,json
from ops.prefill.attention import attend
torch.manual_seed(304);ms=[]
for ratio,start,n in [(0,0,128),(2,0,256),(1,-120,128),(2,407,512)]:
 dev='cuda';p=torch.arange(n,device=dev)+start;shift=127 if ratio==2 else 0;meta=torch.tensor([start-shift,289],device=dev);rng=lambda *s:torch.randn(*s,device=dev).bfloat16();q=rng(n,8,512);l=rng(n+shift,512);b=rng(289,512);ids=torch.rand(n,289,device=dev).argsort(dim=-1)[:,:134].contiguous();sink=torch.randn(8,device=dev);o=attend(q,l,b,ids,p,meta,sink,ratio=ratio);ref=attend(q.cpu(),l.cpu(),b.cpu(),ids.cpu(),p.cpu(),meta.cpu(),sink.cpu(),ratio=ratio);d=(o.cpu().float()-ref.float()).abs();ms.append([ratio,start,n,d.max().item(),d.mean().item()]);assert d.max()<0.016
print(json.dumps(ms))
