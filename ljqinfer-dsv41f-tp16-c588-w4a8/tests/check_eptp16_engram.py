"""Independent file seeks + scalar byte interpretation at both table boundaries."""
import math, sys, struct, json
from pathlib import Path
import torch
from ops.eptp16_engram import EngramRows

root=Path(sys.argv[1]); idx=json.loads((root/'quant_model_weights.safetensors.index.json').read_text())['weight_map']
for layer in (1,14):
    prefix=f'layers.{layer}.engram.embed'; path=root/idx[prefix+'.weight']; table=EngramRows(path,prefix)
    rows=table.weight.size(0); ids=torch.tensor([[0,rows-1,64000]+[i*139319 for i in range(21)]],dtype=torch.int64)
    with path.open('rb') as f:
        n=struct.unpack('<Q',f.read(8))[0]; h=json.loads(f.read(n)); base=8+n
        for r in range(16):
            w,s=table.gather_rank(ids,r); assert w.shape==(1,3,128) and s.shape==(1,3,4)
            for j in range(3):
                row=int(ids[0,(r//2)*3+j]); off=(r%2)*128
                f.seek(base+h[prefix+'.weight']['data_offsets'][0]+row*256+off)
                assert w[0,j].tolist()==list(struct.unpack('128b',f.read(128)))
                f.seek(base+h[prefix+'.scale']['data_offsets'][0]+row*8+off//32)
                for got,exp in zip(s[0,j].tolist(),f.read(4)):
                    assert (math.isnan(got) if exp==255 else got==2.0**(exp-127))
    print('layer',layer,'rows',rows,'rank_layouts_verified',16)
