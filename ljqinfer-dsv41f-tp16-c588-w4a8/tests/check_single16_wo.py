"""Cold CPU grouped L0 Wo oracle against one device communicator, six rows."""
import os,sys,json,torch
import torch.distributed as dist
from pathlib import Path
from safetensors import safe_open
from ops.tp16_prefill import Parallel16,die_weights
from model.weights import prepare_rank
from model.prefill_linears import Linears
rank=int(os.environ['OMPI_COMM_WORLD_RANK']);torch.cuda.set_device(rank)
root=Path(sys.argv[1]);idx=json.loads((root/'quant_model_weights.safetensors.index.json').read_text())['weight_map'];raw={}
for name in ('layers.0.attn.wo_a.weight','layers.0.attn.wo_b.weight'):
    with safe_open(root/idx[name],framework='pt') as f:raw[name]=f.get_tensor(name)
a,b=raw.values();x=torch.randn(6,8,4096,generator=torch.Generator().manual_seed(451)).bfloat16()
ref=sum(((x[:,g].float()@a[g*1024:(g+1)*1024].float().T).bfloat16().float() @ b[:,g*1024:(g+1)*1024].float().T) for g in range(8))
w={k:v.cuda() for k,v in die_weights(prepare_rank(raw,rank//2),rank).items()};lin=Linears(w,0)
dist.init_process_group('gloo',store=dist.FileStore(sys.argv[2],16),world_size=16,rank=rank);comm=Parallel16()
try:
    t=x[:,rank//2].chunk(2,dim=1)[rank%2].contiguous().cuda();peer=torch.empty_like(t);joined=t.new_empty((6,4096));y=comm.exchange_heads(t,peer,joined)
    assert torch.equal(y.cpu(),x[:,rank//2]);local=lin('wo_b',lin('wo_a',y)).float();comm.sum(local);got=local.cpu();rel=float((got-ref).norm()/ref.norm());assert rel<0.005,(rank,rel);print(f'WO_OK rank={rank} relative_l2={rel:.8g}',flush=True)
finally:
    comm.close();dist.destroy_process_group()
