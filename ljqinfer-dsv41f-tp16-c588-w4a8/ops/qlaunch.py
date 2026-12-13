"""Direct C ABI submission on the active PyTorch-MACA stream (no PTA queue)."""
import ctypes as C
from functools import lru_cache
import torch
_types=dict(p=C.c_void_p,u=C.c_uint32,i=C.c_int32,q=C.c_int64,f=C.c_float,d=C.c_double)
@lru_cache(maxsize=512)
def _function(address,kinds,result):
    if not address:raise ValueError('null entry point')
    return C.CFUNCTYPE(result,*(_types[k] for k in kinds))(address)

def post(fn,args,*,kinds=None,stream_slot=-1,name='qlaunch',check_status=False):
    args=list(args);kinds=kinds or 'q'*len(args)
    if len(kinds)!=len(args):raise ValueError('wrong arity')
    if stream_slot>=0:args[stream_slot]=torch.cuda.current_stream().cuda_stream
    rc=_function(int(fn),kinds,C.c_int if check_status else None)(*args)
    if check_status and rc:raise RuntimeError(f'{name}: MACA status {rc}')

def bind(fn,args,*,kinds=None,stream_slot=-1,name='qlaunch'):
    frozen=tuple(args)
    class Launch:
        def run(self):post(fn,frozen,kinds=kinds,stream_slot=stream_slot,name=name)
        __call__=run
    return Launch()
