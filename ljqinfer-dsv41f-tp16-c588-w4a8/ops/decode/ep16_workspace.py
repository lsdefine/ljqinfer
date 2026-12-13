"""B1Q6-only eight-way integer Split-K; independent of the prefill workspace."""
import ctypes as C
import os
from pathlib import Path
import torch
from ops.prefill.ep16_routed import RoutedWorkspace

class DecodeRoutedWorkspace(RoutedWorkspace):
    def __init__(self,device,limit,capacity,lib):
        super().__init__(device,capacity,48,limit)
        self.meta=torch.empty(max(8192,169*(capacity//6)),device=device,dtype=torch.int32)
        self.ptrs=tuple(t.data_ptr() for t in self.buffers[:8])+(self.meta.data_ptr(),)
        self.lib=lib
        self.run=lib.ep16_routed_v4
        self.run.argtypes=[C.c_void_p]*16+[C.c_int,C.c_int,C.c_longlong,C.c_float,C.c_void_p,C.c_void_p]
        self.run.restype=C.c_int
