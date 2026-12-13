from contextlib import ExitStack
from pathlib import Path
import ctypes as C,json
import numpy as np
from ops.maca import Lane,P,I,checked
from ops.prefill.moe_units import upload

def test():
    rng=np.random.default_rng(1017);x=rng.standard_normal((8192,512),dtype='f4');s=rng.standard_normal(x.shape,dtype='f4')*70;sa=s[::2].astype('f8');sb=s[1::2].astype('f8');hi=np.maximum(sa,sb);ea=np.exp(sa-hi);eb=np.exp(sb-hi);ref=((ea*x[::2]+eb*x[1::2])/(ea+eb)).astype('f4');lib=C.CDLL(str(Path(__file__).resolve().parents[1]/'build/libljq_linear.so'));op=checked(lib,'source_pair',P,P,P,P,P,I,I,I,P);worst=0
    for device in range(16):
        with Lane(device) as l:
            a=upload(l,x);b=upload(l,s);cv=l.buffer(8192);cs=l.buffer(8192);y=l.buffer(ref.nbytes);copies=[]
            for parts in ([8192],[1,2,1,2045,1,3,6139]):
                pos=0
                for m in parts:
                    op(a.value+pos*2048,b.value+pos*2048,cv,cs,y.value+(pos//2)*2048,pos,m,512,l.stream);pos+=m
                assert pos==len(x);l.sync(l.stream);v=np.empty_like(ref);l.copy(v.ctypes.data,y,v.nbytes,2);copies.append(v);worst=max(worst,float(abs(v-ref).max()));np.testing.assert_allclose(v,ref,atol=7e-7,rtol=2e-6)
                for ptr,expected in [(cv,x[-4:]),(cs,s[-4:])]:
                    r=np.empty_like(expected);l.copy(r.ctypes.data,ptr,r.nbytes,2);np.testing.assert_array_equal(r,expected)
            np.testing.assert_array_equal(*copies)
    print(json.dumps(dict(rows=8192,width=512,dies=16,chunked_bit_exact=True,carry_exact=True,max_abs=worst,scope='ratio2 compressor after value and gate projections; no source norm/index/QDQ/page append')))
if __name__=='__main__':test()
