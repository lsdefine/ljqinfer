"""Nonzero chunk starts, nonidentity page tables, incomplete tiles and local ring wrap."""
import ctypes as C,os,json,hashlib
from pathlib import Path
import numpy as np
from ops.maca import Lane,checked,P,I
from ops.prefill.moe_units import upload
from model.prefill_swa import rounded

def gate(m,start):
    rng=np.random.default_rng(m);n=(start+m)//2;pg=32;pages=(n+pg-1)//pg
    make=lambda shape:rounded(rng.standard_normal(shape,dtype=np.float32))
    ids=np.full((m,512),-1,'i4')
    for r in range(m):
        lim=(start+r+1)//2;k=min(lim,512);ids[r,:k]=np.sort(rng.choice(lim,k,replace=False))
    with Lane(0) as l:
        q,kv,ring,sink,bk,tab,ids=[upload(l,x) for x in [make((m,4096)),make((m,512)),make((160,512)),make(8),(make((pages*pg,512)).view('u4')>>16).astype('u2'),rng.permutation(pages).astype('i4'),ids]];o=l.buffer(m*4096*4)
        initial=np.empty((160,512),np.float32);l.copy(initial.ctypes.data,ring,initial.nbytes,2)
        for sparse in (False,True):
            outs=[];hs=[]
            for lib,reps in [(os.environ['ATTN_FP32_REFERENCE'],1),(str(Path(__file__).resolve().parents[1]/'build/libljq_linear.so'),3)]:
                args=([q,kv,ring,sink,bk,tab,ids,o,start,2,m,n,pg,l.stream] if sparse else [q,kv,ring,sink,o,m,start,l.stream]); fn=checked(C.CDLL(lib),'sparse_joint' if sparse else 'swa_attend',*([P]*(8 if sparse else 5)),*([I]*(5 if sparse else 2)),P)
                for _ in range(reps):
                    l.copy(ring,initial.ctypes.data,initial.nbytes,1)
                    fn(*args);l.sync(l.stream);a=np.empty(m*4096,'f4');l.copy(a.ctypes.data,o,a.nbytes,2);hs.append(hashlib.sha256(a).hexdigest())
                    post=np.empty_like(initial);l.copy(post.ctypes.data,ring,post.nbytes,2)
                    if reps==1:ref_ring=post
                    else:assert np.array_equal(ref_ring,post)
                outs.append(a.astype('f8'))
            x,y=outs;rr=np.linalg.norm(y-x)/np.linalg.norm(x);co=(x@y)/(np.linalg.norm(x)*np.linalg.norm(y));print(json.dumps(dict(m=m,start=start,sparse=sparse,cosine=co,rel_l2=rr,replay=len(set(hs[1:]))==1)),flush=True);assert rr<=.002 and co>=.9998 and len(set(hs[1:]))==1
if __name__=='__main__':
    for m,start in [(7,142),(129,285),(257,1095)]:gate(m,start)
