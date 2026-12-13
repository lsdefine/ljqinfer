import json,sys,time,numpy as np
from contextlib import ExitStack
from model.prefill_text import TextPass
from model.checkpoint_weights import Checkpoint
from ops.maca import Lane
from ops.maca_collective import Group
from maca_swa_layer import read

def execute(w,tokens,m):
    with ExitStack() as st:
        ls=[st.enter_context(Lane(i)) for i in range(16)];p=[st.enter_context(Group(ls[i:i+2])) for i in range(0,16,2)];g=[st.enter_context(Group(ls[i::2])) for i in range(2)];model=TextPass(ls,p,g,w,m);ys=[];tick=time.monotonic()
        for i in range(0,len(tokens),m):
            out=model.run(tokens[i:i+m]);rows=[read(l,d,(m,129280)) for l,d in zip(ls[::2],out)];assert all(np.array_equal(rows[0],v) for v in rows);ys.append(rows[0]);assert np.isfinite(rows[0]).all()
        return np.concatenate(ys),model.times,time.monotonic()-tick
if __name__=='__main__':
    w=Checkpoint(sys.argv[1],allow_placeholders=True);tokens=[252,503];x,t,s=execute(w,tokens,2);print(json.dumps(dict(dies=16,layers=len(t[0]),tokens=tokens,vocab=x.shape[1],finite=True,top1=x.argmax(1).tolist(),layer_seconds=t[0],cold_wall_s=s,coverage=w.coverage())),flush=True)
