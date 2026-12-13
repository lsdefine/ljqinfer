import numpy as np,time,json
from model.checkpoint_weights import placeholder, native_placeholder
assert native_placeholder()
r={}
for kind in ('F32','I8','BF16'):
    for shape,sl in [([1231],[slice(101,1031)]),([1000,5120],[slice(502,570),slice(711,5120)]),([1024,5120],[slice(0,1024),slice(0,5120)])]:
        v=[];ts=[]
        for mode in (False,True):
            t=time.monotonic();v.append(placeholder('testspan',kind,shape,sl,native=mode));ts.append(time.monotonic()-t)
        assert np.array_equal(*v);r[kind]=ts
print(json.dumps(dict(bit_exact=True,rows=1024,cols=5120,seconds_numpy_native=r)))
