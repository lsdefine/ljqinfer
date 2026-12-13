import sys,time,json,numpy as np
from contextlib import ExitStack
from ops.maca import Lane
from model.checkpoint_weights import Checkpoint
from model.wcache import ExpertSlabs
from ops.prefill.moe_units import Expert

def main(root):
 w=Checkpoint(root,allow_placeholders=True)
 with ExitStack() as st:
    lanes=[st.enter_context(Lane(i)) for i in range(16)];tick=time.monotonic();b=ExpertSlabs(lanes,w);sec=time.monotonic()-tick;w.expert_slabs=b;cnt=0
    for i,l in enumerate(lanes):
        l.select(i);rank,half=divmod(i,2)
        for j,e in [(0,0),(19,193),(39,383)]:
            ex=Expert(l,w,j,e,1);keys=[f'layers.{j}.ffn.experts.{e}.{t}.' for t in ['w1','w3','w2']];v=[w.tensor(k+'weight',rank,half=half) for k in keys];a=[w.tensor(k+'weight_scale',rank,half=half) for k in keys];ref=[np.concatenate(v[:2]),v[2],np.concatenate(a[:2]),a[2]]
            for src,out in zip(ref,[ex.up.packed,ex.down.packed,ex.ch,ex.c2]):
                got=np.empty(src.shape,src.dtype);l.copy(got.ctypes.data,out,got.nbytes,2);assert np.array_equal(src,got);cnt+=1
    print(json.dumps(dict(layers=40,experts_per_layer=384,dies=16,packed_and_scales_bytes_per_die=b.per_die,free_before=b.free_before,load_seconds=sec,checked_arrays=cnt,coverage=w.coverage())),flush=True)
if __name__=='__main__':main(sys.argv[1])
