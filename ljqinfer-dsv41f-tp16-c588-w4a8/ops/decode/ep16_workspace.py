"""Decode-only routed scratch and kernel selection, independent of prefill."""
import ctypes as C
import torch
from ops.prefill.ep16_routed import RoutedWorkspace

class DecodeRoutedWorkspace(RoutedWorkspace):
    def __init__(self,device,limit,capacity,lib,*,fp4=False):
        super().__init__(device,capacity,48,limit)
        if fp4:
            if capacity>192:
                raise ValueError('FP4 decode capacity exceeds metadata')
            b=list(self.buffers)
            b[2]=torch.empty(6*capacity*1152,dtype=torch.float16,device=device)
            b[4]=torch.empty(capacity*5120,dtype=torch.float16,device=device)
            self.buffers=tuple(b)
        self.meta=torch.empty(max(8192,169*(capacity//6)),device=device,dtype=torch.int32)
        self.ptrs=tuple(t.data_ptr() for t in self.buffers[:8])+(self.meta.data_ptr(),)
        self.lib=lib
        self.run=lib.ep16_fp4 if fp4 else lib.ep16_routed_v4
        self.run.argtypes=[C.c_void_p]*16+[C.c_int,C.c_int,C.c_longlong,C.c_float,C.c_void_p,C.c_void_p]
        self.run.restype=C.c_int
