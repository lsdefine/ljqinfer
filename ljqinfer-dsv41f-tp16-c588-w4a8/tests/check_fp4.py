"""PYTHONPATH=. python tests/check_fp4.py build/lab/real.bin /path/to/W4
Use the default MACA stream. This is a single-die test, not a model benchmark.
"""
import ctypes as C
from pathlib import Path
import sys
import numpy as np
from fp4_projection import fp8, slice_expert, matrices
from model.routed_fp4 import pack_expert


P = C.c_void_p
rt = C.CDLL('libmcruntime.so')
lib = C.CDLL('build/libr23_ordinal.so')


def ok(rc):
    if rc:
        raise RuntimeError(f'MACA status {rc}')


def alloc(size):
    p = P()
    ok(rt.mcMalloc(C.byref(p), C.c_size_t(size)))
    return p


def upload(x, copies=1):
    x = np.ascontiguousarray(x)
    p = alloc(copies*x.nbytes)
    ok(rt.mcMemcpy(p, P(x.ctypes.data), C.c_size_t(x.nbytes), 1))
    for j in range(1,copies):
        ok(rt.mcMemcpy(P(p.value+j*x.nbytes), p, C.c_size_t(x.nbytes), 3))
    return p


def read(p, shape, dtype):
    x = np.empty(shape, dtype)
    ok(rt.mcMemcpy(P(x.ctypes.data), p, C.c_size_t(x.nbytes), 2))
    return x


def bf(x):
    a = x.view('u4')
    return ((a + 32767 + ((a>>16)&1)) & np.uint32(0xffff0000)).view('f')


def main():
    free,total = C.c_size_t(),C.c_size_t()
    ok(rt.mcMemGetInfo(C.byref(free),C.byref(total)))
    if free.value < 2**31:
        raise MemoryError('test needs 2 GiB headroom')
    raw=[]
    with open(sys.argv[1],'rb') as f:
        for n,k in [(1152,5120),(1152,5120),(5120,1152)]:
            raw.extend(np.fromfile(f,'u1',n*j).reshape(n,j) for j in (k//2,k//32))
        f.seek(0)
        ab=list(matrices(f,list(slice_expert(Path(sys.argv[2]),False))))
    w13,w2=[pair[1][2] for pair in ab]
    data=([a for pair in ab for a in pair[0][:2]],pack_expert(*raw))
    banks=[[upload(a,48) for a in group] for group in data]
    gate=(np.arange(65536,dtype='u4')<<16).view('f')
    with np.errstate(all='ignore'):
        gate=np.minimum(gate,10)
        table=gate/(1+np.exp(-gate))
    lut=upload(table)
    # sh, sx, qa, ss, qx, act, part, y, meta
    ws=[alloc(192*n) for n in (20480,4,13824,24,10240,13824,61440,20480,256)]
    rng=np.random.default_rng(int(sys.argv[4]) if len(sys.argv)>4 else 73)
    start,end=P(),P()
    for e in (start,end): ok(rt.mcEventCreate(C.byref(e)))
    funcs=(lib.ep16_routed_v4,lib.ep16_fp4)
    old=C.CDLL(sys.argv[3]).ep16_routed_v4 if len(sys.argv)>3 else None
    for fn in funcs+((old,) if old else ()):
        fn.argtypes=[P]*16+[C.c_int,C.c_int,C.c_longlong,C.c_float,P,P]
    for m in (1,6,12,24,48,72,96,144,192,18):
        x=bf(rng.standard_normal((m,5120),dtype='f'))
        ids=rng.integers(0,384,(m,6),dtype='i8')
        if m==1:
            ids.fill(0)
            x[0,:128]=0
            x[0,32:36]=[1.75,1.0625,1.1875,-1.75]
            x[0,64:68]=[1.7578125,-.00390625,.001953125,.0009765625]
            x[0,96:100]=[1e-4,1e-7,0,1e-6]
            x=bf(x)
        if m==6: ids[:,0]=np.arange(48,54)
        if m==18: ids.fill(48)
        p=rng.random((m,6),dtype='f')
        sh=rng.random(x.shape,dtype='f')*.001
        ok(rt.mcMemcpy(ws[0],P(sh.ctypes.data),C.c_size_t(sh.nbytes),1))
        inputs=[upload(a) for a in ((x.view('u4')>>16).astype('u2'),ids,p)]
        def run(i):
            ok(funcs[i](*inputs,*banks[i],*ws,m,48,48,10.,lut,None))
        run(1)
        xq=fp8(x)
        np.testing.assert_array_equal(read(ws[4],(m,80,4,4,4),'f2'),xq.reshape(m,80,4,4,4).swapaxes(2,3).astype('f2'))
        i,j=np.where((ids>=48)&(ids<96))
        ref=sh.copy()
        if len(i):
            g,u=np.split(bf(xq@w13.T),2,axis=1)
            act=bf((table[g.view('u4')>>16]*u.clip(-10,10))[i]*p[i,j,None])
            # Fused up+SwiGLU+FP8 writes qa directly (ws[5] is bypassed).
            qa=read(ws[2],(m,6,18,4,4,4),'f2')[i,j].swapaxes(2,3).reshape(len(i),-1)
            assert np.linalg.norm(qa.astype('f')-fp8(act))<.001*np.linalg.norm(fp8(act))
            down=sh.copy()
            np.add.at(down,i,bf(qa.astype('f')@w2.T))
            assert np.linalg.norm(read(ws[7],x.shape,'f')-down)<.0002*np.linalg.norm(down)
            np.add.at(ref,i,bf(fp8(act)@w2.T))
        out=read(ws[7],x.shape,'f')
        err=np.linalg.norm(out-ref)/np.linalg.norm(ref)
        print('rows hits relL2',m,len(i),err,flush=True)
        assert err<.001  # rounded intermediates can cross an FP8 bin
        if old:
            ok(old(*inputs,*banks[0],*ws,m,48,48,10.,lut,None))
            before=read(ws[7],x.shape,'u4')
            run(0)
            np.testing.assert_array_equal(before,read(ws[7],x.shape,'u4'))
        times=[[],[]]
        for z in [0,1,1,0]*3:
            run(z)
            ok(rt.mcEventRecord(start,None))
            for _ in range(24): run(z)
            ok(rt.mcEventRecord(end,None)); ok(rt.mcEventSynchronize(end))
            t=C.c_float()
            ok(rt.mcEventElapsedTime(C.byref(t),start,end))
            times[z].append(t.value*1000/24)
        print('us W4 FP4',np.median(times,axis=1),flush=True)
        for v in inputs: ok(rt.mcFree(v))
    for e in (start,end): ok(rt.mcEventDestroy(e))
    for v in [*ws,*banks[0],*banks[1],lut]: ok(rt.mcFree(v))


if __name__=='__main__':
    main()
