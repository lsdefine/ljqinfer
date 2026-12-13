"""No writes to the model directory. Snapshot arrival via symlinks in a tempdir."""
import json,tempfile,sys
from pathlib import Path
import numpy as np
from model.weights import placement
from model.checkpoint_weights import Checkpoint, DTYPES

def main(root):
    w=Checkpoint(root,allow_placeholders=True);report=w.coverage();count=0
    for k,(dt,shape) in w.spec.items():
        role=placement(k)
        if role.kind=='tp' and shape[role.axis]%8:raise ValueError(k)
        if w.index[k] in w.local:
            ent=w.header(w.index[k])[1][k];assert (ent['dtype'],ent['shape'])==(dt,shape);count+=1
    assert report['real']['tensors']==count and sum(report[k]['bytes'] for k in ('real','placeholder'))==528014601944
    with tempfile.TemporaryDirectory() as tmp:
        dst=Path(tmp);(dst/'quant_model_weights.safetensors.index.json').symlink_to(root/'quant_model_weights.safetensors.index.json');a=Checkpoint(dst,allow_placeholders=True);k='layers.0.ffn.experts.0.w2.weight';r=2
        x=a.tensor(k,r,rows=(5,21));halves=[a.tensor(k,r,half=h,rows=(5,21)) for h in range(2)];np.testing.assert_array_equal(x,np.concatenate(halves,axis=1));np.testing.assert_array_equal(x,a.tensor(k,r)[5:21]);f=a.index[k];(dst/f).symlink_to(root/f);b=Checkpoint(dst,allow_placeholders=True);assert not np.array_equal(x,b.tensor(k,r,rows=(5,21)));np.testing.assert_array_equal(x,a.tensor(k,r,rows=(5,21)));np.testing.assert_array_equal(b.tensor(k,r,rows=(5,21)),w.tensor(k,r,rows=(5,21)))
        sc=next(k for k,(dt,shape) in a.spec.items() if dt=='F8_E8M0');assert np.all(a.tensor(sc,0,rows=(0,1))==120)
    print(json.dumps(dict(coverage=report,all_real_specs_checked=count,rank_halves_and_rows_exact=True,new_snapshot_prefers_real=True,old_snapshot_unchanged=True)))
if __name__=='__main__': main(Path(sys.argv[1]).resolve())
