"""Predispatched six real L0 experts, synthetic BF16 hidden and route probabilities."""
import sys,time,json
from contextlib import ExitStack
import numpy as np
from model.checkpoint_weights import Checkpoint
from ops.maca import Lane
from ops.maca_collective import Group
from ops.prefill.moe_units import Expert,Workspace,upload,dispatched
from maca_linear import ROOT
from maca_expert import bf16

def f(bits):return (bits.astype(np.uint32)<<16).view(np.float32)
def q(x):
    s=np.max(np.abs(x),axis=1,keepdims=True)/np.float32(127);s[s==0]=1
    return np.rint(x/s).astype(np.int32),s

def reference(weights,x,p,expert_ids=range(6)):
    a,sc=q(f(x));res=[]
    for r in range(8):
        out=np.zeros((len(x),5120),np.float32)
        for slot,e in enumerate(expert_ids):
            def proj(tag,qx,s):
                base=f'layers.0.ffn.experts.{e}.{tag}.';w=weights.tensor(base+'weight',r).view(np.uint8);ch=weights.tensor(base+'weight_scale',r).ravel()
                wi=np.empty((2*len(w),w.shape[1]),np.int32);wi[::2]=((w&15)^8).astype(np.int32)-8;wi[1::2]=((w>>4)^8).astype(np.int32)-8
                return f(bf16((((qx@wi.T).astype(np.float32)*ch)*s).astype(np.float16).astype(np.float32)))
            g=np.minimum(proj('w1',a,sc),10);u=np.clip(proj('w3',a,sc),-10,10);mid=f(bf16((g/(1+np.exp(-g))*u)*p[slot,:,None]));b,s=q(mid);out+=proj('w2',b,s)
        res.append(out)
    return sum(res)

def test(m):
    weights=Checkpoint(ROOT);rng=np.random.default_rng(756);x=bf16(rng.standard_normal((m,5120),dtype=np.float32));x[0]=0
    p=rng.uniform(.04,.3,(6,m)).astype(np.float32);p*=1.5/p.sum(0);idx=np.unique(np.linspace(0,m-1,min(4,m),dtype=int));ref=reference(weights,x[idx],p[:,idx]);
    with ExitStack() as st:
        lanes=[st.enter_context(Lane(i)) for i in range(16)];pairs=[st.enter_context(Group(lanes[i:i+2])) for i in range(0,16,2)];tp=st.enter_context(Group(lanes[::2]));inputs=[upload(l,x) for l in lanes];probs=[[upload(l,row) for l in lanes] for row in p];tmp=[Workspace(l,m) for l in lanes];bank=[[Expert(l,weights,0,e,m) for l in lanes] for e in range(6)]
        def run():
            dispatched(lanes,pairs,tp,bank,tmp,inputs,probs)
            for l in lanes:l.select(l.device);l.sync(l.stream)
        run();t=time.perf_counter();run();ms=(time.perf_counter()-t)*1000;worst=0.
        for l,b in zip(lanes[::2],tmp[::2]):
            y=np.empty((m,5120),np.float32);l.select(l.device);l.copy(y.ctypes.data,b.out,y.nbytes,2);diff=np.abs(y[idx]-ref);worst=max(worst,float(diff.max()));np.testing.assert_allclose(y[idx],ref,rtol=1.e-5,atol=1.e-6)
        print(json.dumps(dict(rows=m,sampled=len(idx),experts=6,dies=16,ms=ms,max_abs=worst)),flush=True)
if __name__=='__main__':test(int(sys.argv[1]))
