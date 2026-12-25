"""Run from build/lab with proj.so, real.bin and the W4 checkpoint root argument.
Run from build/lab (MACA 3.10, xcore1088):
  python ../../tests/fp4_projection.py extract "$FP4_ROOT" >real.bin
  mxcc -O3 -std=c++17 -x maca -offload-arch native -fPIC -shared ../../tests/fp4_projection.cpp -o proj.so
  python ../../tests/fp4_projection.py "$W4_ROOT" 1,2,4,6,8,12 21
K, tasks, mode, relative L2 vs own CPU ref, p10/median/p90 us per launch.
0 signed W4; 1 E2M1 via I8; 2 E2M1 via BF16; 3 scaled E2M1 via half (limited range).
0/1 omit constant row dequant; 2/3 simulate block FP8 on host before packing.
Only projections are timed; activations are prepared on CPU. Identical replicated
weight data rotates through 48 independent device banks, not one hot matrix.
"""
import ctypes as C
import json
import sys
from pathlib import Path
import numpy as np


def tensor(root, name, official):
    index = 'model' if official else 'quant_model_weights'
    m = json.loads((root/(index+'.safetensors.index.json')).read_text())['weight_map']
    with (root/m[name]).open('rb') as f:
        h = json.loads(f.read(int.from_bytes(f.read(8),'little')))[name]
        a,b = h['data_offsets']
        f.seek(a,1)
        raw = f.read(b-a)
        if h['dtype']=='BF16':
            return (np.frombuffer(raw,'<u2').astype('u4')<<16).view('f').reshape(h['shape'])
        return np.frombuffer(raw,'f' if h['dtype']=='F32' else 'u1').reshape(h['shape'])


def slice_expert(root, official, layer=20, expert=0):
    for j in (1,3,2):
        prefix = f'layers.{layer}.ffn.experts.{expert}.w{j}.'
        for field in ('weight','scale' if official else 'weight_scale'):
            x = tensor(root,prefix+field,official)
            if field!='weight' and not official:
                x = x.reshape(-1).astype('f')
            if j!=2:
                x = x[:len(x)//2]
            elif x.ndim==2:
                x = x[:,:x.shape[1]//2]
            yield x


def matrices(f,w4):
    fp = []
    for n,k in [(1152,5120),(1152,5120),(5120,1152)]:
        fp.extend(np.fromfile(f,'u1',n*j).reshape(n,j) for j in (k//2,k//32))
    assert not f.read(1)
    for indices in ([0,2],[4]):
        parts = []
        for src in (w4,fp):
            w,s = [np.concatenate([src[i+j] for i in indices]) for j in range(2)]
            if src is w4:
                code = np.stack((w&15,w>>4),axis=1).reshape(len(w)*2,-1)
                ref = ((code.astype('i2')+8)%16-8).astype('f')*s[:,None]
                w = code[:,::2] | (code[:,1::2]<<4)
            else:
                assert 0 < s.min() <= s.max() < 255
                lut = np.array([0,.5,1,1.5,2,3,4,6],'f')
                code = np.stack((w&15,w>>4),axis=-1).reshape(*s.shape,32)
                ref = np.ldexp(np.r_[lut,-lut][code],s.astype('i4')[:,:,None]-127).reshape(len(s),-1)
                s = s.T.copy()
            n,k = ref.shape
            if src is w4:
                bank = w.reshape(n//16,16,k//64,4,4,2).transpose(2,0,4,1,3,5).copy()
            else:
                # Each byte pairs matching K positions from the two K16 steps.
                g = code.reshape(n//16,16,k//64,2,2,4,4)
                bank = (g[:,:,:,:,0] | (g[:,:,:,:,1]<<4)).transpose(2,0,4,1,3,5).copy()
            assert bank.nbytes==n*k//2 and s.nbytes==n*(4 if src is w4 else k//32)
            parts.append((bank,s,ref))
        yield parts


def fp8(x):
    z = x.reshape(-1,32)
    s = np.exp2(np.ceil(np.log2(np.maximum(abs(z).max(1,keepdims=True),1e-4)/448)))
    t = z/s
    ulp = np.exp2(np.floor(np.log2(np.maximum(abs(t),2**-6)))-3)
    return (np.rint(t/ulp)*ulp*s).reshape(x.shape)


def run(root,tasks,repeats,modes=(0,1,2,3)):
    if not tasks or min(tasks)<1 or max(tasks)>48 or not 1<=repeats<=10000:
        raise ValueError('tasks 1..48, repeats 1..10000')
    bench = C.CDLL('./proj.so').bench
    bench.argtypes = [C.c_int]*4+[C.c_void_p]*5
    rng = np.random.default_rng(79)
    with open('real.bin','rb') as f:
        for pair in matrices(f,list(slice_expert(root,False))):
            n,k = pair[0][-1].shape
            x = rng.standard_normal((max(tasks),k),dtype='f')
            xf = fp8(x)
            xi = np.rint(x/abs(x).max(1,keepdims=True)*127).astype('i1')
            xbf = (xf.view('u4')>>16).astype('u2')
            assert np.array_equal((xbf.astype('u4')<<16).view('f'),xf)
            for mode in modes:
                bank,s,w = pair[mode!=0]
                src = xbf if mode==2 else xi
                if mode==3:
                    # Two neighboring 16-row tiles per vector load. Each
                    # K64 row uses two exact exponent offsets in one byte.
                    if s.min()<113 or s.max()>127:
                        raise ValueError('mode 3 requires E8M0 bytes in 113..127')
                    bank = bank.reshape(k//64,n//32,2,64,8).transpose(0,1,3,2,4).copy()
                    lo,hi = (s-112).reshape(k//64,2,n).transpose(1,0,2)
                    s = (lo | (hi<<4)).reshape(k//64,n//32,2,16).swapaxes(2,3).copy()
                    src = xf.astype('f2')
                    assert np.array_equal(src.astype('f'),xf)
                packed = src.reshape(len(x),-1,4,4,4).transpose(0,1,3,2,4).copy()
                ref = (xf if mode>=2 else xi.astype('f'))@w.T
                for t in tasks:
                    y = np.full((t,n),np.nan,'f')
                    us = np.zeros(repeats,'f')
                    rc = bench(mode,k,t,repeats,*(z.ctypes.data for z in (packed,bank,s,y,us)))
                    if rc: raise RuntimeError(rc)
                    err = np.linalg.norm(y-ref[:t])/np.linalg.norm(ref[:t])
                    print(k,t,mode,'%.2g'%err,*np.round(np.percentile(us,[10,50,90]),2),flush=True)
                    assert err<1e-5 and np.all(us>0), (y[0,:6],ref[0,:6])


if __name__=='__main__':
    if sys.argv[1]=='extract':
        for data in slice_expert(Path(sys.argv[2]),True):
            sys.stdout.buffer.write(data.tobytes())
    else:
        run(Path(sys.argv[1]),list(map(int,sys.argv[2].split(','))),int(sys.argv[3]))
