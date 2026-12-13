import sys,json,time,numpy as np
from contextlib import ExitStack
from ops.prefill.moe import Slots
from ops.prefill.routed import Routed
from model.wcache import ExpertSlabs
from model.checkpoint_weights import Checkpoint
from maca_swa_layer import read,metrics,Lane,Group,upload

def test(root):
 w=Checkpoint(root,allow_placeholders=True);rng=np.random.default_rng(123);report=[]
 with ExitStack() as st:
    ls=[st.enter_context(Lane(i)) for i in range(16)];ps=[st.enter_context(Group(ls[i:i+2])) for i in range(0,16,2)];g=st.enter_context(Group(ls[::2]));w.expert_slabs=ExpertSlabs(ls,w,[0])
    for m in range(1,5):
        r=Routed(ls,ps,g,w,0,m);s=Slots(r);args=[[upload(l,a) for l in ls] for a in ((rng.normal(size=(m,5120)).astype('f4').view('u4')>>16).astype('u2'),rng.normal(size=(m,384)).astype('f4'),w.tensor('layers.0.ffn.gate.bias',0).astype('f4'))];tim=[];res=[]
        for fn in (r.run,s.run):
            fn(*args);ts=[]
            for i in range(5):
                t=time.monotonic();ys=fn(*args);v=[read(l,d,(m,5120)) for l,d in zip(ls[::2],ys)];ts.append(time.monotonic()-t)
            tim.append(ts);res.append(np.stack(v))
        err=metrics(*res);report.append(dict(rows=m,old_s=tim[0],fused_s=tim[1],error=err));assert err['exact']==1,report[-1]
 print(json.dumps(dict(scope='routed sublayer only, wall includes readback; not TPOT',coverage=w.coverage(),rows=report)),flush=True)
if __name__=='__main__':test(sys.argv[1])
