"""Checkpoint W1/W3 with deterministic BF16 activations; operator oracle only."""
import sys,time,json
import numpy as np
from model.checkpoint_weights import ExpertWeights
from ops.maca import Lane
from ops.prefill.maca_expert import ExpertUp
from maca_linear import ROOT

def bf16(x):
    u=x.view(np.uint32); return ((u+32767+((u>>16)&1))>>16).astype(np.uint16)

def test(device,tag,m):
    weights=ExpertWeights(ROOT,*divmod(device,2))
    w,ch=weights.load('layers.0.ffn.experts.0',tag);n,k=len(ch),w.shape[1]
    rng=np.random.default_rng(875);x=bf16(rng.standard_normal((m,k),dtype=np.float32));x[0]=0
    with Lane(device) as l:
        def upload(a):
            d=l.buffer(a.nbytes);l.copy(d,a.ctypes.data,a.nbytes,1);return d
        op=ExpertUp(l,upload(w),upload(ch),n,k,m); dx=upload(x);y=np.zeros((m,n),np.uint16);dy=l.buffer(y.nbytes)
        op.prepare(m);submit=lambda: op.run(m,dx,dy);submit();l.sync(l.stream)
        if m<=4:submit=l.capture(submit)
        t=time.perf_counter()
        for i in range(10): submit()
        l.sync(l.stream);us=(time.perf_counter()-t)*1e5;l.copy(y.ctypes.data,dy,y.nbytes,2)
        rows=np.unique(np.linspace(0,m-1,min(65,m),dtype=int));v=(x[rows].astype(np.uint32)<<16).view(np.float32)
        scales=np.max(np.abs(v),1)/np.float32(127);scales[scales==0]=1;q=np.rint(v/scales[:,None]).astype(np.int32)
        wi=np.empty((n,k),np.int32);wi[::2]=((w&15)^8).astype(np.int32)-8;wi[1::2]=((w>>4)^8).astype(np.int32)-8
        ref=bf16((((q@wi.T).astype(np.float32)*ch)*scales[:,None]).astype(np.float16).astype(np.float32));np.testing.assert_array_equal(y[rows],ref)
        print(json.dumps(dict(die=device,tag=tag,m=m,checked=len(rows),us=us)),flush=True)

if __name__=='__main__':
    for tag in ('w1','w3'):
        for m in (4,8192): test(int(sys.argv[1]),tag,m)
