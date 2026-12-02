"""Load one rank's 24 whole experts from the released checkpoint, never TP slices."""
import json
from contextlib import ExitStack
from pathlib import Path
import torch
from safetensors import safe_open
from model.routed_layout import pack_projection

def load_layer(root,layer,rank):
    if not 0<=rank<16 or not 0<=layer<40: raise ValueError('invalid rank/layer')
    root=Path(root);index=json.loads((root/'quant_model_weights.safetensors.index.json').read_text())['weight_map']; out={}
    with ExitStack() as stack:
        files={}
        def get(k):
            f=index[k]
            if f not in files: files[f]=stack.enter_context(safe_open(str(root/f),framework='pt',device='cpu'))
            return files[f].get_tensor(k)
        for name,cols in [('w13',('w1','w3')),('w2',('w2',))]:
            ws=[];ss=[]
            for e in range(24*rank,24*(rank+1)):
                ks=[f'layers.{layer}.ffn.experts.{e}.{c}.' for c in cols];
                if any(bool(get(k+'weight_offset').any()) for k in ks if k+'weight_offset' in index): raise ValueError('asymmetric weights')
                ws.append(torch.cat([get(k+'weight') for k in ks])); ss.append(torch.cat([get(k+'weight_scale') for k in ks]))
            out[name]=pack_projection(torch.stack(ws),torch.stack(ss))
    return out
