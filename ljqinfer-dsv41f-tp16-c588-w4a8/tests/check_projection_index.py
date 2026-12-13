import json,os,torch
from pathlib import Path
from ops.prefill.attention import select
from ops.decode.gemm import Matmul,W8Matmul
torch.manual_seed(121);dev='cuda';q=torch.randint(-4,5,(777,4,128),device=dev).bfloat16();bank=torch.randint(-4,5,(617,128),device=dev).bfloat16();wt=torch.randint(-3,4,(777,4),device=dev).float();pos=torch.arange(777,device=dev)+19
class P:
 calls=0
 def sum(self,x):self.calls+=1
p=P();ids=select(q,wt,bank,pos,torch.tensor(617,device=dev),ratio=1,total_heads=4,parallel=p,workspace=None);a=q.cpu().double();b=bank.cpu().double();v=((a@b.T).clamp_min(0)*wt.cpu().double()[:,:,None]).sum(1);lim=(pos.cpu()+1).clamp_max(len(b));v.masked_fill_(torch.arange(len(b))[None,:]>=lim[:,None],-float('inf'));ref=v.argsort(dim=1,descending=True,stable=True)[:,:512];ref=torch.where(ref<lim[:,None],ref,-1);assert torch.equal(ids.cpu(),ref)
s=torch.cuda.Stream();out={'index_matches':ids.numel(),'calls':p.calls,'dense':[]}
with torch.cuda.stream(s):
 for quant in (False,True):
  a=q.reshape(-1,128)[:6].contiguous();w=bank[:83].char() if quant else bank[:83];y=torch.empty((6,83),dtype=torch.float32,device=dev);sc=torch.arange(83,device=dev).float()/17;tmp=torch.empty_like(y,dtype=torch.bfloat16);plan=W8Matmul(a,w,sc,y,projected=tmp) if quant else Matmul(a,w,y);plan(None);ref=a.float()@w.float().T;ref=(ref*sc).bfloat16().float() if quant else ref;assert torch.equal(ref,y);out['dense'].append(y.numel())
print(json.dumps(out))
