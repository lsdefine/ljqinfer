import json,ctypes as C,hashlib,time,sys
import numpy as np
from ops.maca import Lane,P,I,checked
from ops.prefill.moe_units import upload
rng=np.random.default_rng(98)
for m in (7,8192):
 with Lane(0) as l:
    def make(n):return upload(l,rng.standard_normal(n,dtype='f4'))
    h,pre,sc,base,y=[make(n) for n in (m*20480,m*4,3,24,m*5120)];zi=rng.standard_normal(m*24,dtype='f4');z=upload(l,zi);x=l.buffer(m*5120*4);out=l.buffer(m*20480*4);pre2=l.buffer(m*4*4);refs=None
    for path in sys.argv[1:]:
        lib=C.CDLL(path);hc=checked(lib,'swa_hc',*[P]*6,I,P);fi=checked(lib,'swa_finish',*[P]*5,I,P);times=[];hs=[]
        for i in range(4):
            l.copy(z,zi.ctypes.data,zi.nbytes,1);l.sync(l.stream);t=time.perf_counter();hc(h,pre,sc,base,z,x,m,l.stream);fi(h,y,z,out,pre2,m,l.stream);l.sync(l.stream);ms=(time.perf_counter()-t)*1000
            if i:
                times.append(ms);dig=[]
                for k,ptr in [(24,z),(5120,x),(20480,out),(4,pre2)]:
                    a=np.empty(m*k,'f4');l.copy(a.ctypes.data,ptr,a.nbytes,2);dig.append(hashlib.sha256(a).hexdigest())
                hs.append(dig)
        if refs is None:refs=hs[0]
        print(json.dumps(dict(path=path,m=m,ms=times,exact=all(q==refs for q in hs))),flush=True);assert all(q==refs for q in hs)
