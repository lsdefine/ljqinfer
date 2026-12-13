import numpy as np,ctypes as C,hashlib,time,json,sys
from ops.maca import Lane,checked,P,I
from ops.prefill.moe_units import upload
rng=np.random.default_rng(412);m=8192;n=6*m
with Lane(0) as l:
    stride=1127552;z=rng.integers(0,256,(384,stride),dtype='u1');z[:,1105920:1107072].view('f4')[:]=.0001;sl=upload(l,z);del z
    x=upload(l,rng.integers(-126,127,(m,5120),dtype='i1'));scale=upload(l,np.full(m,.01,'f4'));prob=upload(l,np.full(n,.16,'f4'));dot,h,mx=[l.buffer(4*n*k) for k in (288,144,1)];
    for skew in (0,1):
        ids=rng.integers(0,384,n,dtype='i4');ids[:skew*n//2]=0;counts=np.bincount(ids,minlength=384).astype('i4');base=np.cumsum(counts,dtype='i4')-counts;di,db,dc,do=[upload(l,a) for a in [ids,base,counts,np.argsort(ids,kind='stable').astype('i4')]];ref=None
        for path in sys.argv[1:]:
            op=checked(C.CDLL(path),'grouped_up',*([P]*11),I,P);samples=[];hs=[]
            for rep in range(4):
                t=time.perf_counter();op(sl,di,db,dc,do,x,scale,prob,dot,h,mx,m,l.stream);l.sync(l.stream);ms=(time.perf_counter()-t)*1000
                if rep:
                    samples.append(ms);hashes=[]
                    for v,k in [(dot,288),(h,144),(mx,1)]:
                        out=np.empty(n*k,'u4');l.copy(out.ctypes.data,v,out.nbytes,2);hashes.append(hashlib.sha256(out).hexdigest())
                    hs.append(hashes)
            if ref is None:ref=hs[0]
            print(json.dumps(dict(path=path,skew=skew,ms=samples,exact=all(a==ref for a in hs))),flush=True);assert all(a==ref for a in hs)
