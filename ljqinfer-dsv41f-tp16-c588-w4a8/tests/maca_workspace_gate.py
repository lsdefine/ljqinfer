import sys,json,time,numpy as np
from contextlib import ExitStack
from maca_text_forward import TextPass,Lane,Group,read
from model.checkpoint_weights import Checkpoint
from model.wcache import TextWeights
from maca_swa_layer import metrics

def test(root):
    w=Checkpoint(root,allow_placeholders=True);tokens=[252,503,198,42]
    with ExitStack() as st:
        ls=[st.enter_context(Lane(i)) for i in range(16)]; ps=[st.enter_context(Group(ls[i:i+2])) for i in range(0,16,2)]; gs=[st.enter_context(Group(ls[k::2])) for k in (0,1)]
        print('loading',w.coverage(),flush=True);owner=TextWeights(ls,w);print('resident',flush=True)
        def forbidden(*args,**kw): raise AssertionError('hot checkpoint read')
        w.tensor=forbidden
        old=TextPass(ls,ps,gs,w,4,shared=False); fresh=TextPass(ls,ps,gs,w,4);inc=TextPass(ls,ps,gs,w,1)
        def run(p,t):return read(ls[0],p.run(t)[0],(len(t),129280))
        ref=run(old,tokens);out=run(fresh,tokens);a=[];times=[]
        for t in tokens:
            before=time.perf_counter();a.append(run(inc,[t]));times.append(time.perf_counter()-before)
        np.testing.assert_array_equal(out,ref);np.testing.assert_array_equal(np.concatenate(a),ref)
        print(json.dumps(dict(passed=True,coverage=w.coverage(),old_vs_fused=metrics(out,ref),four_vs_append=metrics(np.concatenate(a),ref),tops=ref.argmax(1).tolist(),arena_bytes=fresh.arena.bytes,eager_single_row_s=times)),flush=True)
if __name__=='__main__':test(sys.argv[1])
