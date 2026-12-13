"""All 8 TP ranks / 16 dies active together, real expert W2, quantized input.
Checks pair-before-rounding, then rank FP32 reduction. No routing or model TPS.
"""
from contextlib import ExitStack
import ctypes as C
import numpy as np
from ops.maca import Lane,W4Projection,checked,P,I
from ops.maca_collective import Group
from model.checkpoint_weights import ExpertWeights
from maca_linear import ROOT
from maca_expert import bf16

def test(m):
    rng=np.random.default_rng(145);n=5120;k=144; pieces=[];ref=np.zeros((m,n),np.float32)
    with ExitStack() as resources:
        lanes=[resources.enter_context(Lane(i)) for i in range(16)]
        groups=[resources.enter_context(Group(lanes[r:r+2])) for r in range(0,16,2)]
        tp=resources.enter_context(Group(lanes[::2]));out=[]
        for r in range(8):
            row=rng.uniform(.001,.02,m).astype(np.float32);pair=np.zeros((m,n),np.int32);dots=[]
            for half in range(2):
                l=lanes[2*r+half];w,ch=ExpertWeights(ROOT,r,half).load('layers.0.ffn.experts.0','w2')
                assert w.shape==(n//2,k);x=rng.integers(-127,128,(m,k),dtype=np.int8)
                def up(a):
                    d=l.buffer(a.nbytes);l.copy(d,a.ctypes.data,a.nbytes,1);return d
                op=W4Projection(l,up(w),n,k);dot=l.buffer(m*n*4);dots.append(dot)
                if m>4:op.prepare(m)
                op.run(m,up(x),dot);wi=np.empty((n,k),np.int32);wi[::2]=((w&15)^8).astype(np.int32)-8;wi[1::2]=((w>>4)^8).astype(np.int32)-8
                pair+=x.astype(np.int32)@wi.T
            groups[r].allreduce(dots,m*n,dtype='i32');l=lanes[2*r];l.select(l.device);result=l.buffer(m*n*4);out.append(result)
            checked(op.lib,'linear_rank_output',P,P,P,P,I,I,P)(dots[0],up(row),up(ch),result,m,n,l.stream)
            bits=bf16(((pair.astype(np.float32)*ch)*row[:,None]).astype(np.float16).astype(np.float32));ref+=(bits.astype(np.uint32)<<16).view(np.float32)
        tp.allreduce(out,m*n)
        for l,d in zip(lanes[::2],out):
            l.select(l.device);l.sync(l.stream);a=np.empty_like(ref);l.copy(a.ctypes.data,d,a.nbytes,2);np.testing.assert_array_equal(a,ref)
        print('W2 verified TP8/16 die, M=',m,'channels=',n,flush=True)

if __name__=='__main__':
    for m in (4,32):test(m)
