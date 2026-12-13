"""Isolated selection/dispatch for finite synthetic released-shape logits."""
from pathlib import Path
import json,ctypes as C,time
import numpy as np
from ops.maca import Lane,checked,P,I

def test(m):
    rng=np.random.default_rng(884); x=rng.standard_normal((m,384),dtype=np.float32);bias=rng.standard_normal(384,dtype=np.float32)*.1
    # Strong and unequal margins in skewed routes; some experts receive zero rows.
    for j in range(6):x[np.arange(m),(np.arange(m)%29+j*47)%384]+=8+j
    ref=np.sqrt(np.logaddexp(x,np.float32(0))); ids=np.argsort(-(ref+bias),axis=1,kind='stable')[:,:6];p=np.take_along_axis(ref,ids,axis=1);p=p/p.sum(1,keepdims=True)*1.5;order=np.argsort(ids.flatten(),kind='stable')
    with Lane(0) as l:
        def up(a):d=l.buffer(a.nbytes);l.copy(d,a.ctypes.data,a.nbytes,1);return d
        def get(d,shape,ty):a=np.empty(shape,ty);l.copy(a.ctypes.data,d,a.nbytes,2);return a
        a,b=up(x),up(bias);di,dp,dc,tmp,do=[l.buffer(n*4) for n in (6*m,6*m,384,384*((6*m+255)//256),6*m)];op=checked(C.CDLL(str(Path(__file__).resolve().parents[1]/'build/libljq_linear.so')),'route384',P,P,P,P,P,P,P,I,P)
        def run():op(a,b,di,dp,dc,tmp,do,m,l.stream)
        run();l.sync(l.stream);t=time.perf_counter();
        for _ in range(20):run()
        l.sync(l.stream);us=(time.perf_counter()-t)*50000
        np.testing.assert_array_equal(get(di,ids.shape,'i4'),ids);np.testing.assert_array_equal(get(do,order.shape,'i4'),order);np.testing.assert_array_equal(get(dc,384,'i4'),np.bincount(ids.flatten(),minlength=384));err=float(np.abs(p-get(dp,p.shape,'f4')).max());assert err<2.e-7
        print(json.dumps(dict(m=m,us=us,max_probability_error=err,unique_experts=int(len(np.unique(ids))),stable_order_exact=True)))
if __name__=='__main__':
    for m in (1,2,3,4,4096,8192):test(m)
