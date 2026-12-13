from contextlib import ExitStack
import json,sys
import numpy as np
from model.checkpoint_weights import Checkpoint
from model.maca_head import Head
from model.prefill_swa import rounded,floats
from ops.maca import Lane
from ops.maca_collective import Group
from ops.prefill.moe_units import upload
from maca_swa_layer import read,metrics

def test(root):
    w=Checkpoint(root,allow_placeholders=True);rng=np.random.default_rng(818);a=rounded(rng.standard_normal((4,4,5120),dtype=np.float32));p=rng.random((4,4),dtype=np.float32);p/=p.sum(1,keepdims=True);x=rounded(np.einsum('mhd,mh->md',a,p));x=rounded(x/np.sqrt(np.mean(x*x,axis=1,keepdims=True)+1e-20)*floats(w.tensor('norm.weight',0)));ref=np.concatenate([x@floats(w.tensor('head.weight',r)).T for r in range(8)],axis=1)
    with ExitStack() as st:
        lanes=[st.enter_context(Lane(r*2)) for r in range(8)];g=st.enter_context(Group(lanes));head=Head(g,w,4);aa=[upload(l,a) for l in lanes];pp=[upload(l,p) for l in lanes];out=head.run(aa,pp,4);vals=[read(l,y,ref.shape) for l,y in zip(lanes,out)];assert all(np.array_equal(vals[0],v) for v in vals);err=metrics(vals[0],ref);top=np.argmax(vals[0],1);same=np.array_equal(top,ref.argmax(1));print(json.dumps(dict(rows=4,vocab=ref.shape[1],head_source='real' if w.index['head.weight'] in w.local else 'placeholder',norm_source='real' if w.index['norm.weight'] in w.local else 'placeholder',scope='isolated head synthetic HC input',logits=err,top1=top.tolist(),top1_matches=bool(same),all_ranks_identical=True)));assert same and err['rel_l2']<.001
if __name__=='__main__':test(sys.argv[1])
