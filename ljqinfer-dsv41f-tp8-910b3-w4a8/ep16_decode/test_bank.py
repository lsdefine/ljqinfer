"""Audit actual owner ordering and packed bytes against independent nibble decode."""
from .bank import load_layer
import torch,json,sys
from pathlib import Path
from safetensors import safe_open
def check(root,rank):
 root=Path(root);idx=json.loads((root/'quant_model_weights.safetensors.index.json').read_text())['weight_map'];bank=load_layer(root,0,rank)
 for i in (0,23):
  for name,cols in [('w13',('w1','w3')),('w2',('w2',))]:
   w,s,b=bank[name];n=s.shape[1];k=w.shape[1];raw=w[i].view(torch.uint8).reshape(k//64,n,32).permute(1,0,2).reshape(n,k//2);actual=torch.stack([raw&15,raw>>4],dim=-1).reshape(n,k);src=[];sc=[]
   for c in cols:
    prefix=f'layers.0.ffn.experts.{rank*24+i}.{c}.'
    for key,ls in [('weight',src),('weight_scale',sc)]:
     tag=prefix+key
     with safe_open(str(root/idx[tag]),framework='pt',device='cpu') as f: ls.append(f.get_tensor(tag))
   z=torch.cat(src).view(torch.uint8).reshape(n//2,k);truth=torch.stack([z&15,z>>4],dim=1).reshape(n,k);assert torch.equal(actual,truth);assert torch.equal(s[i],torch.cat(sc).float().flatten());sign=(truth.to(torch.int8)<<4)>>4;assert torch.equal(b[i],sign.sum(1).float()*8*s[i]);print('bit exact',rank*24+i,name,flush=True)
if __name__=='__main__':check(sys.argv[1],int(sys.argv[2]))
