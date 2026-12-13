"""Real W1, non-model int8 input. Report projection rows/s, NOT model tokens/s."""
import argparse, json, os, time
from pathlib import Path
import numpy as np
from safetensors import safe_open
from ops.maca import Lane, W4Projection

ROOT = Path('/home/pmssh/models/DeepSeek-V4.1-Flash-1017-w4a8-Ascend')
KEY = 'layers.0.ffn.experts.0.w1.weight'

def test(device):
    rank, half = divmod(device,2)
    idx=json.loads((ROOT/'quant_model_weights.safetensors.index.json').read_text())['weight_map']
    with safe_open(str(ROOT/idx[KEY]),framework='numpy') as f:
        view=f.get_slice(KEY); assert view.get_shape()==[1152,5120]
        start=(rank*2+half)*72
        packed=np.ascontiguousarray(view[start:start+72]).view(np.uint8)
    n,k=144,5120
    w=np.empty((n,k),dtype=np.int8)
    w[::2]=((packed&15)^8).astype(np.int8)-8
    w[1::2]=((packed>>4)^8).astype(np.int8)-8
    rng=np.random.default_rng(912)
    with Lane(device) as l:
        dw=l.buffer(packed.nbytes); l.copy(dw,packed.ctypes.data,packed.nbytes,1)
        op=W4Projection(l,dw,n,k)
        for m in (1,2,3,4,8192):
            x=rng.integers(-127,128,(m,k),dtype=np.int8)
            y=np.empty((m,n),dtype=np.int32); dx=l.buffer(x.nbytes); dy=l.buffer(y.nbytes)
            l.copy(dx,x.ctypes.data,x.nbytes,1)
            if m>4: op.prepare(m)
            submit=lambda: op.run(m,dx,dy)
            submit();l.sync(l.stream)
            if m<=4:
                submit=l.capture(submit)
                # Change inputs after capture; catch frozen pointers/results.
                x[:]=rng.integers(-127,128,x.shape,dtype=np.int8);l.copy(dx,x.ctypes.data,x.nbytes,1)
            count=40 if m<=4 else 8
            t=time.perf_counter()
            for _ in range(count):submit()
            l.sync(l.stream); elapsed=(time.perf_counter()-t)/count
            l.copy(y.ctypes.data,dy,y.nbytes,2)
            rows=np.arange(m) if m<=4 else np.unique(np.r_[0,m-1,rng.choice(m,32,replace=False)])
            np.testing.assert_array_equal(y[rows],x[rows].astype(np.int32)@w.astype(np.int32).T)
            print(json.dumps(dict(device=device,rank=rank,half=half,m=m,n=n,k=k,exact_rows=len(rows),graph=m<=4,us=elapsed*1e6,rows_s=m/elapsed)),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--device',type=int,required=True)
    test(parser.parse_args().device)
