"""Target release L0: exercise each die's first and last local expert, W1/W3/W2."""
import ctypes as C, os, json, sys
from pathlib import Path
import torch
from safetensors import safe_open
from ops.eptp16_layout import experts
rank=int(os.environ['OMPI_COMM_WORLD_RANK']); assert int(os.environ['OMPI_COMM_WORLD_SIZE'])==16
lib=C.CDLL(sys.argv[2]); dot=lib.eptp16_whole_dot; dot.argtypes=[C.c_void_p]*4+[C.c_int]*3;dot.restype=C.c_int
root=Path(sys.argv[1]);idx=json.loads((root/'quant_model_weights.safetensors.index.json').read_text())['weight_map'];torch.cuda.set_device(rank);dev=torch.device('cuda',rank)
for e in (experts(rank)[0],experts(rank)[-1]):
    for j in (1,3,2):
        k=f'layers.0.ffn.experts.{e}.w{j}.weight'
        with safe_open(root/idx[k],framework='pt',device='cpu') as f:w=f.get_tensor(k)
        pairs,cols=w.shape; wgpu=w.to(dev); x=torch.randint(-128,128,(6,cols),dtype=torch.int8,generator=torch.Generator().manual_seed(17+e)); xgpu=x.to(dev); y=torch.empty((6,2*pairs),dtype=torch.int32,device=dev)
        assert dot(torch.cuda.current_stream().cuda_stream,wgpu.data_ptr(),xgpu.data_ptr(),y.data_ptr(),2*pairs,cols,6)==0; got=y.cpu()
        # Independently unpack signed nibbles; FP32 dot is exact here (sum(abs)<2^24).
        u=w.view(torch.uint8);lo=(u&15).to(torch.int16);hi=(u>>4).to(torch.int16)
        ref=torch.stack((x.float()@torch.where(lo>=8,lo-16,lo).float().T,x.float()@torch.where(hi>=8,hi-16,hi).float().T),-1).reshape_as(got).int()
        assert torch.equal(got,ref),(rank,e,j,(got-ref).abs().max().item())
print(f'whole_dot_rank={rank} projections=6 rows_per_probe=6 int32_exact=1',flush=True)
