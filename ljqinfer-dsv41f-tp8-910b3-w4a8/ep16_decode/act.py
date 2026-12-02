import ctypes as C
from pathlib import Path
import torch
from ops import qlaunch
from ops.prefill.native import ops
_lib=C.CDLL(str(Path(__file__).with_name('libact.so')))
_addr=C.cast(_lib.ep_act,C.c_void_p).value
def act(raw,w,c,blocks=40):
    n,k=raw.shape;k//=2
    assert raw.is_contiguous() and raw.dtype==torch.float16 and c.shape==(24,) and c.dtype==torch.int64 and w.is_contiguous() and w.dtype==torch.float32 and w.numel()==n
    q=torch.empty((n,k),dtype=torch.int8,device=raw.device);scale=torch.empty(n,dtype=torch.float32,device=raw.device)
    qlaunch.post(_addr,[0,raw.data_ptr(),w.data_ptr(),c.data_ptr(),q.data_ptr(),scale.data_ptr(),k,n,blocks],kinds='ppppppiii',stream_slot=0,name='ep_act',check_status=True)
    return q,scale
