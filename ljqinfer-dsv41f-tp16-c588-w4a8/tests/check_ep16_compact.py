import ctypes as C,sys,json,statistics
from pathlib import Path
from types import SimpleNamespace
from contextlib import ExitStack
import torch
from safetensors import safe_open
from ops.prefill.ep16_routed import RoutedWorkspace,PackedRouted
root=Path(sys.argv[1]);index=json.loads((root/'quant_model_weights.safetensors.index.json').read_text())['weight_map'];torch.manual_seed(75);dev=torch.device('cuda',0);ws=RoutedWorkspace(dev,8192,24,10.);w={};stem='layers.0.ffn'
def hp(x):
 x=x.to(dev).view(torch.uint8);n,k=x.shape;z=torch.empty((2*n,k//2),device=dev,dtype=torch.uint8);a,b=x[:,0::2],x[:,1::2];z[0::2]=(a&15)|((b&15)<<4);z[1::2]=(a>>4)|(b&240);return z.view(2*n,k//64,32).permute(1,0,2).contiguous().view(torch.int32).view(k,2*n//8)
with ExitStack() as stack:
 readers={}
 def get(name):
  fn=index[name];
  if fn not in readers:readers[fn]=stack.enter_context(safe_open(root/fn,framework='pt'))
  return readers[fn].get_tensor(name)
 for key,k,n in [('w13',5120,4608),('w2',2304,5120)]:
  bank=torch.empty((24,k,n//8),dtype=torch.int32,device=dev);scale=torch.empty((24,n),dtype=torch.float32,device=dev)
  for l in range(24):
   names=[f'{stem}.experts.{l}.w{j}' for j in ([1,3] if key=='w13' else [2])];bank[l].copy_(hp(torch.cat([get(a+'.weight') for a in names])));scale[l].copy_(torch.cat([get(a+'.weight_scale').view(-1) for a in names]))
  w[stem+'.'+key+'.weight']=bank;w[stem+'.'+key+'.scale']=scale
op=PackedRouted(stem,{'swiglu_limit':10.},w,SimpleNamespace(ep_rank=0),ws);lib=C.CDLL('build/libep16_compact.so');cand=lib.ep16_routed;cand.argtypes=[C.c_void_p]*16+[C.c_int,C.c_int,C.c_float,C.c_void_p,C.c_void_p];extra=torch.empty(6*8192*5120,device=dev,dtype=torch.int8);old=ws.run;ptrs=ws.ptrs
for m,mode in [(6,'empty'),(512,'hot'),(8192,'uniform')]:
 x=torch.randn(m,5120,device=dev).bfloat16();ids=torch.randint(384,(m,6),device=dev);p=torch.rand(m,6,device=dev);p/=p.sum(-1,keepdim=True)
 if mode=='empty':ids.fill_(25)
 if mode=='hot':ids[:,0]=3;ids[:,1]=11
 times=[];outs=[]
 for fn,ptr in [(old,ptrs),(cand,(*ptrs,extra.data_ptr()))]:
  ws.run,ws.ptrs=fn,ptr;op(x,ids,p,reduce=False);samples=[]
  for i in range(5):
   a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True);a.record();y=op(x,ids,p,reduce=False);b.record();b.synchronize();samples.append(a.elapsed_time(b))
  times.append(statistics.median(samples));outs.append(y.clone())
 d=(outs[1]-outs[0]).abs();mx=d.max().item();rel=(d.norm()/outs[0].norm().clamp_min(1e-20)).item();print(m,mode,'old/new_ms',times,'max/rel',mx,rel,flush=True);assert rel<1e-6 and mx<1e-4
