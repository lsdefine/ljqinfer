"""Real L0 grouped output projection, adjacent pairs + 16-way world sum.
MPI launches one torch process per die. Tests layout, not serving throughput.
"""
import json, os, sys
from pathlib import Path
from contextlib import ExitStack
import torch
import torch.distributed as dist
from safetensors import safe_open
from ops.eptp16_layout import WORLD, engram_columns, experts, output_weights

rank = int(os.environ['OMPI_COMM_WORLD_RANK'])
assert int(os.environ['OMPI_COMM_WORLD_SIZE']) == torch.cuda.device_count() == WORLD
torch.cuda.set_device(rank)
dev = torch.device('cuda', rank)
root = Path(sys.argv[1]); index = json.loads((root/'quant_model_weights.safetensors.index.json').read_text())['weight_map']
store = dist.FileStore(sys.argv[2], WORLD)
dist.init_process_group('nccl', store=store, rank=rank, world_size=WORLD)
pairs = [dist.new_group([2*i, 2*i+1]) for i in range(8)]
group = pairs[rank//2]
with ExitStack() as ctx:
    def load(name):
        f = ctx.enter_context(safe_open(root/index[name], framework='pt', device='cpu'))
        return f.get_tensor(name)
    a,b = [load('layers.0.attn.'+key+'.weight') for key in ('wo_a','wo_b')]
    aa,bb = output_weights(a,b,rank)
    assert aa.is_contiguous() and bb.is_contiguous()
    # Reference keeps all eight groups; deterministic input is not model output.
    torch.set_num_threads(2)
    x = torch.randn((6,8,4096),generator=torch.Generator().manual_seed(451)).bfloat16()
    ref = torch.cat([x[:,g].float() @ a[g*1024:(g+1)*1024].float().T for g in range(8)],1) @ b.float().T
    h = rank%2
    local = x[:,rank//2,h*2048:(h+1)*2048].to(dev,torch.float32) @ aa.to(dev,torch.float32).T
    send = local.reshape(6,2,512).transpose(0,1).contiguous().view(12,512)
    part = torch.empty((6,512),device=dev)
    dist.reduce_scatter_tensor(part,send,group=group)
    out = part @ bb.to(dev,torch.float32).T
    dist.all_reduce(out)
    got = out.cpu(); rel = ((got-ref).norm()/ref.norm()).item(); assert rel < 1e-4, (rank,rel)
    import hashlib
    digest = hashlib.sha256(bytes(got.contiguous().untyped_storage())).hexdigest()
    store.set('out'+str(rank),digest)
    assert len({store.get('out'+str(r)) for r in range(WORLD)}) == 1
    for draft,count,prefix in [(False,384,'layers.0'),(True,128,'mtp.0')]:
        assert [e for r in range(WORLD) for e in experts(r,draft=draft)] == list(range(count))
        for e in experts(rank,draft=draft):
            key=f'{prefix}.ffn.experts.{e}.w1.weight'; assert key in index
    cols = [i for r in range(WORLD) for s in engram_columns(r) for i in range(s.start,s.stop)]; assert sorted(cols)==list(range(6144))
    print(f'rank={rank} rel_l2={rel:.8g} world_sha256={digest}',flush=True)
dist.barrier(); dist.destroy_process_group()
