"""Compare the independent prefill scheduler against a CPU local expert reference."""
import sys
import numpy as np
from pathlib import Path
from fp4_projection import slice_expert
from model.routed_fp4 import pack_expert
from check_fp4 import P, C, alloc, upload, read, ok, rt, bf, fp8, matrices


def main():
    fn=C.CDLL('build/libep16_fp4_prefill.so').ep16_routed
    fn.argtypes=[P]*14+[C.c_int,C.c_int,C.c_float,P,P]
    raw=[]
    with open(sys.argv[1],'rb') as f:
        for n,k in [(1152,5120),(1152,5120),(5120,1152)]:
            raw.extend(np.fromfile(f,'u1',n*k//d).reshape(n,k//d) for d in (2,32))
        assert not f.read(1)
        f.seek(0)
        w13,w2=[pair[1][2] for pair in matrices(f,list(slice_expert(Path(sys.argv[2]),False)))]
    bank=[upload(a,48) for a in pack_expert(*raw)]
    gate=(np.arange(65536,dtype='u4')<<16).view('f')
    with np.errstate(all='ignore'):
        gate=np.minimum(gate,10)
        table=gate/(1+np.exp(-gate))
    lut=upload(table)
    rng=np.random.default_rng(82)
    capacity=4096
    ws=[alloc(n) for n in (65536,capacity*24,capacity*13824,capacity*10240,
                            capacity*13824,capacity*61440,capacity*20480)]
    for m in (1,17,97,193,1024,4096,7):
        x=bf(rng.standard_normal((m,5120),dtype='f'))
        ids=rng.integers(-48,336,(m,6),dtype='i8')
        if m in (17,4096): ids.fill(47)
        if m in (1,7): ids.fill(-1)
        p=rng.random(ids.shape,dtype='f')
        inputs=[upload(a) for a in ((x.view('u4')>>16).astype('u2'),ids,p)]
        ok(fn(*inputs,*bank,*ws,m,48,10.,lut,None))
        y=read(ws[-1],x.shape,'f')
        idx=np.unique(np.linspace(0,m-1,min(m,97)).astype(int))
        i,j=np.where((ids[idx]>=0)&(ids[idx]<48))
        ref=np.zeros_like(y[idx])
        if len(i):
            g,u=np.split(bf(fp8(x[idx])@w13.T),2,axis=1)
            act=bf((table[g.view('u4')>>16]*u.clip(-10,10))[i]*p[idx[i],j,None])
            np.add.at(ref,i,bf(fp8(act)@w2.T))
        err=np.linalg.norm(y[idx]-ref)/max(1e-10,np.linalg.norm(ref))
        print(m,len(i),err,flush=True)
        assert np.isfinite(y).all() and err<.001
        for v in inputs: ok(rt.mcFree(v))
    for v in [*bank,*ws,lut]: ok(rt.mcFree(v))


if __name__=='__main__': main()
