import torch, ctypes as C
from ops.native_lib import library
from .gemm import Matmul

class HCProject(Matmul):
    _w_bf16_cache = {}
    def __init__(self, x, weight, z, stats, *, eps):
        super().__init__(x, weight, z)
        if x.shape[1] != 20480 or weight.shape[0] != 24 or stats.shape != (len(x),) or eps <= 0:
            raise ValueError('HC geometry')
        self.stats, self.eps = stats, eps
        if x.dtype != torch.bfloat16 or any(v.dtype != torch.float32 for v in (weight, z, stats)) or not all(v.is_contiguous() for v in (x, weight, z, stats)):
            raise ValueError('HC native dtype/layout')
        self.lib = library('libdot.so')
        self.fn_bf16 = self.lib.ljq_hc_project_bf16
        self.fn_bf16.argtypes = [C.c_void_p]*5 + [C.c_int, C.c_float]
        # M<=32 (B=1,2,4): fused BF16 dot+stats single kernel; M>32 (B>=8): TC torch.mm + hc_stats
        self.use_tc = len(x) > 32
        key = weight.data_ptr()
        wb = HCProject._w_bf16_cache.get(key)
        if wb is None:
            wb = weight.to(torch.bfloat16).contiguous()
            HCProject._w_bf16_cache[key] = wb
        self._w_bf16 = wb
        if self.use_tc:
            self._w_bf16_t = wb.t()
            self._z_bf16 = torch.empty(z.shape, dtype=torch.bfloat16, device=x.device)
            self.stats_fn = self.lib.hc_stats
            self.stats_fn.argtypes = [C.c_void_p]*3 + [C.c_int, C.c_float]
        else:
            self.ptrs = tuple(v.data_ptr() for v in (x, wb, z, stats))

    def __call__(self, workspace):
        x, _, z = self.storage
        if self.use_tc:
            torch.mm(x, self._w_bf16_t, out=self._z_bf16)
            z.copy_(self._z_bf16)
            rc = self.stats_fn(torch.cuda.current_stream(x.device).cuda_stream, x.data_ptr(), self.stats.data_ptr(), len(x), self.eps)
            if rc: raise RuntimeError(f'HCProject stats: MACA status {rc}')
            return z
        rc = self.fn_bf16(torch.cuda.current_stream(x.device).cuda_stream, *self.ptrs, len(x), self.eps)
        if rc: raise RuntimeError(f'HCProject: MACA status {rc}')
        return z
