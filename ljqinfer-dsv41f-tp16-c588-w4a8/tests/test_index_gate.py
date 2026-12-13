"""Frozen library A/B. Usage: PYTHONPATH=. python tests/test_index_gate.py REF_SO."""
import ctypes as C
import hashlib
import json
import sys
import time
from pathlib import Path
import numpy as np
from ops.maca import Lane,P,I,checked
from ops.prefill.moe_units import upload


def probe(n,m=8192,start=0,ratio=None,ties=False):
    ratio=m//n if ratio is None else ratio; page=32; padded=(n+page-1)//page*page
    rng=np.random.default_rng(20261208); results=[]
    with Lane(0) as l:
        src=[rng.normal(size=(m,512)).astype('f4'),rng.normal(size=(m,4)).astype('f4'),(rng.normal(size=(padded,128)).astype('f4').view('u4')>>16).astype('u2'),rng.permutation(padded//page).astype('i4')];
        if ties:src[1].fill(0)
        inp=[upload(l,a) for a in src];z=l.buffer(m*n*4);ids=l.buffer(m*512*4)
        for lib in [sys.argv[1],str(Path(__file__).resolve().parents[1]/'build/libljq_linear.so')]:
            so=C.CDLL(lib);score=checked(so,'sparse_scores',*([P]*5),*([I]*5),P);select=checked(so,'sparse_ids',P,P,I,I,I,I,P);ts=[];hashes=[]
            ref_select=select if not results else ref_select
            for rep in range(4):
                l.sync(l.stream);t=time.perf_counter();score(*inp,z,start,ratio,m,n,page,l.stream);l.sync(l.stream);u=time.perf_counter();select(z,ids,start,ratio,m,n,l.stream);l.sync(l.stream);v=time.perf_counter()
                if rep:
                    ts.append([(u-t)*1000,(v-u)*1000]);a=np.empty((m,n),'f4');b=np.empty((m,512),'i4');l.copy(a.ctypes.data,z,a.nbytes,2);l.copy(b.ctypes.data,ids,b.nbytes,2); hashes.append((hashlib.sha256(a).digest(),hashlib.sha256(b).digest()))
            if results:
                ref_select(z,ids,start,ratio,m,n,l.stream);l.sync(l.stream);same=np.empty_like(b);l.copy(same.ctypes.data,ids,b.nbytes,2);assert np.array_equal(np.sort(b,axis=1),np.sort(same,axis=1)), "selector changed set on identical scores"
            assert hashes[0]==hashes[1]==hashes[2];results.append((a,b,ts))
    a,x,rt=results[0];b,y,ct=results[1];worst=1.;missing=total=0
    for r in range(m):
        lim=min(n,(start+r+1)//ratio);count=min(512,lim);xx=x[r,:count];yy=y[r,:count];assert np.all(y[r,count:]==-1) and np.all((yy>=0)&(yy<lim)) and np.all(yy[1:]>yy[:-1])
        k=count-len(np.intersect1d(xx,yy));missing+=k;total+=count;worst=min(worst,1-k/max(count,1))
    err=float(np.max(np.abs(a-b)));print(json.dumps(dict(rows=m,n=n,start=start,score_max_abs=err,topk_overlap=1-missing/max(total,1),min_row_overlap=worst,same_score_set_exact=True,exact_replay=True,reference_score_ids_ms=rt,candidate_score_ids_ms=ct)),flush=True);assert err<=1e-4 and worst>=.999

if __name__=='__main__':
    for n in (2048,4096):probe(n)
    probe(519,17,1021,2)
    probe(519,7,1031,2,ties=True)
    probe(4101,17,8179,2,ties=True)
