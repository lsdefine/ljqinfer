import sys,json,time,numpy as np
from contextlib import ExitStack
from model.checkpoint_weights import Checkpoint
from model.wcache import TextWeights
from maca_text_forward import execute,TextPass,Lane,Group,read
from maca_swa_layer import metrics

def test(root):
 w=Checkpoint(root,allow_placeholders=True);tok=[252,503];ref,_,_=execute(w,tok,2);print('baseline ready',flush=True)
 with ExitStack() as st:
    ls=[st.enter_context(Lane(i)) for i in range(16)];ps=[st.enter_context(Group(ls[i:i+2])) for i in range(0,16,2)];gs=[st.enter_context(Group(ls[k::2])) for k in (0,1)];t=time.monotonic();owner=TextWeights(ls,w);sec=time.monotonic()-t;print('resident ready',sec,owner.bytes,flush=True)
    def forbid(*a,**kw):raise AssertionError('unexpected weight read after residency '+str(a))
    w.tensor=forbid;batch=TextPass(ls,ps,gs,w,2);inc=TextPass(ls,ps,gs,w,1);y=read(ls[0],batch.run(tok)[0],ref.shape);ys=[];times=[]
    for tkn in tok:
        t=time.monotonic();ys.append(read(ls[0],inc.run([tkn])[0],(1,129280)));times.append(time.monotonic()-t)
    ys=np.concatenate(ys);cmp=metrics(ys,y);cmpref=metrics(y,ref);tops=[x.argmax(1).tolist() for x in (ref,y,ys)];passed=cmp['rel_l2']<.015 and cmpref['rel_l2']<.015 and tops[0]==tops[1]==tops[2];print(json.dumps(dict(passed=passed,coverage=w.coverage(),weights_bytes_per_die=owner.bytes,load_s=sec,incremental_wall_s=times,against_nonresident=cmpref,whole_vs_append=cmp,tops=tops)),flush=True);assert passed
if __name__=='__main__':test(sys.argv[1])
