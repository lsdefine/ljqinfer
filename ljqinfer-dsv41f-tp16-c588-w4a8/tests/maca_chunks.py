"""Real encoder + tail + last-row head. No decode/scheduling throughput implied."""
import json,sys,time,numpy as np
from contextlib import ExitStack
from maca_text_forward import TextPass,Lane,Group,read
from model.wcache import TextWeights
from model.checkpoint_weights import Checkpoint
from maca_swa_layer import metrics

def test(root):
    w=Checkpoint(root,allow_placeholders=True); print(json.dumps(dict(coverage=w.coverage())),flush=True)
    with ExitStack() as st:
        ls=[st.enter_context(Lane(i)) for i in range(16)];ps=[st.enter_context(Group(ls[i:i+2])) for i in range(0,16,2)];gs=[st.enter_context(Group(ls[k::2])) for k in (0,1)]
        owner=TextWeights(ls,w); print('resident ready',flush=True)
        def forbidden(*args,**kw):raise AssertionError('hot weight read')
        w.tensor=forbidden;refs={}
        for m,length in [(128,128),(4096,4096),(8192,8192),(4096,8192)]:
            # Reuse weights/streams. Detach resident cleanup stacks; free only this pass's buffers.
            with ExitStack() as scope:
                for l in ls:
                    resident=ExitStack();resident._exit_callbacks,l._exit_callbacks=l._exit_callbacks,resident._exit_callbacks;scope.callback(l.push,resident)
                    scope.callback(l.close);scope.callback(l.select,l.device)
                p=TextPass(ls,ps,gs,w,m,length,encoder=True);ts=[];last=None
                tokens=(np.random.default_rng(588).integers(0,129280,length)).tolist()
                for iteration in range(3):
                    p.sync();tick=time.monotonic()
                    for i in range(0,length,m):p.run(tokens[i:i+m]);print('encoder',m,i+m,iteration,flush=True)
                    t1=time.monotonic();dev=p.finish();finish=time.monotonic();y=read(ls[0],dev[0],(1,129280));assert np.isfinite(y).all()
                    if last is not None:np.testing.assert_array_equal(y,last)
                    last=y.copy();ts.append([t1-tick,finish-t1]);p.sync();p.history.clear();p.tail=None
                    for b in p.blocks:b.position=0
                    for src in p.src.values():src.pos.fill(0)
                    p.t.release(0)
                    print(json.dumps(dict(chunk=m,length=length,iteration=iteration,encoder_s=ts[-1][0],ced_head_s=ts[-1][1],top1=int(y.argmax()),wall_tok_s=length/sum(ts[-1]))),flush=True)
                same=metrics(y,refs[length]) if length in refs else None;refs[length]=y.copy();print(json.dumps(dict(chunk=m,length=length,repeat_exact=True,split_error=same,arena_bytes=p.arena.bytes)),flush=True)
if __name__=='__main__':test(sys.argv[1])
