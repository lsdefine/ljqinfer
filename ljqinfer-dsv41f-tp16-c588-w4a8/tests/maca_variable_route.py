import sys,time,json
from contextlib import ExitStack
import numpy as np
from maca_dispatched import ROOT,Checkpoint,reference,bf16,Lane,Group,upload
from ops.prefill.routed import Routed

def test(m):
    w=Checkpoint(ROOT);rng=np.random.default_rng(280);x=bf16(rng.normal(size=(m,5120)).astype('f4'));z=np.full((m,384),-30,'f4');bias=np.linspace(0,.12,384,dtype='f4');z[:,:9]=rng.normal(size=(m,9));score=np.sqrt(np.logaddexp(z,np.float32(0)));ids=np.argsort(-(score+bias),kind='stable')[:,:6];p=np.take_along_axis(score,ids,axis=1);p=p/(p.sum(1,keepdims=True)+1.e-20)*1.5
    rows=np.unique(np.linspace(0,m-1,min(4,m),dtype=int));ref=np.concatenate([reference(w,x[i:i+1],p[i,:,None],ids[i]) for i in rows]);counts=np.bincount(ids.ravel(),minlength=384)
    with ExitStack() as st:
        lanes=[st.enter_context(Lane(i)) for i in range(16)];pairs=[st.enter_context(Group(lanes[i:i+2])) for i in range(0,16,2)];tp=st.enter_context(Group(lanes[::2]));xx=[upload(l,x) for l in lanes];zz=[upload(l,z) for l in lanes];bb=[upload(l,bias) for l in lanes];r=Routed(lanes,pairs,tp,w,0,m)
        def run():
            out=r.run(xx,zz,bb)
            for l in lanes:l.select(l.device);l.sync(l.stream)
            return out
        run();t=time.perf_counter();out=run();ms=(time.perf_counter()-t)*1000;worst=0
        for l,d in zip(lanes[::2],out):
            y=np.empty((m,5120),'f4');l.select(l.device);l.copy(y.ctypes.data,d,y.nbytes,2);diff=np.abs(y[rows]-ref);worst=max(worst,float(diff.max()));np.testing.assert_allclose(y[rows],ref,rtol=1.e-5,atol=1.e-6)
        print(json.dumps(dict(m=m,sampled=len(rows),counts=counts[:9].tolist(),max_abs=worst,ms=ms)))
if __name__=='__main__':test(int(sys.argv[1]))
