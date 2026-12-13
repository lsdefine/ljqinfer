"""Signed HP W4A8. One workspace per serialized prefill lane, shared by its layers."""
import ctypes as C
from pathlib import Path
import torch


class RoutedWorkspace:
    def __init__(self, device, capacity, experts, limit):
        if not 1 <= capacity <= 12288 or not 1 <= experts <= 384:
            raise ValueError('invalid routed workspace geometry')
        self.capacity, self.experts = capacity, experts
        self.limit = limit
        codes = torch.arange(65536, device=device, dtype=torch.int32).to(torch.int16)
        self.silu = torch.nn.functional.silu(codes.view(torch.bfloat16).float().clamp(max=limit))
        rows = 6 * capacity
        def alloc(shape, dtype):
            return torch.empty(shape, device=device, dtype=dtype)
        self.output = alloc((capacity, 5120), torch.float32)
        self.buffers = (alloc(3*experts, torch.int32), alloc(rows, torch.int32),
                        alloc(capacity*5120, torch.int8), alloc(rows, torch.float32),
                        alloc(rows*576, torch.bfloat16), alloc(rows*288, torch.bfloat16),
                        alloc(rows*5120, torch.bfloat16), self.output)
        self.ptrs = tuple(t.data_ptr() for t in self.buffers)
        self.lib = C.CDLL(str(Path(__file__).resolve().parents[2]/'build/librouted_w4a8.so'))
        self.run = self.lib.routed_w4a8
        self.run.argtypes = [C.c_void_p]*15 + [C.c_int, C.c_int, C.c_float, C.c_void_p, C.c_void_p]
        self.run.restype = C.c_int


class PackedRouted:
    def __init__(self, prefix, config, weights, parallel, workspace):
        self.workspace, self.parallel = workspace, parallel
        self.limit = config['swiglu_limit']
        if self.limit != workspace.limit:
            raise ValueError('SwiGLU limit does not match lane')
        e = workspace.experts
        self.bank = tuple(weights[f'{prefix}.{name}'] for name in
                          ('w13.weight', 'w13.scale', 'w2.weight', 'w2.scale'))
        for t, shape, dtype in zip(self.bank, ((e,5120,72),(e,576),(e,320,640),(e,5120)),
                                   (torch.int32,torch.float32,torch.int32,torch.float32)):
            if t.shape != shape or t.dtype != dtype or t.device != workspace.output.device or not t.is_contiguous():
                raise ValueError(f'incompatible {prefix} HP weight: {t.shape}, {t.dtype}, {t.device}')
        self.ptrs = tuple(t.data_ptr() for t in self.bank)

    def __call__(self, x, ids, probabilities, *, before_sum=None, reduce=True):
        ws, m = self.workspace, x.shape[0]
        if not 1 <= m <= ws.capacity or x.shape != (m,5120) or ids.shape != (m,6) or probabilities.shape != ids.shape:
            raise ValueError('invalid top6 dispatch geometry')
        if (x.dtype != torch.bfloat16 or ids.dtype != torch.long or probabilities.dtype != torch.float32 or
                x.device != ws.output.device or ids.device != x.device or probabilities.device != x.device or
                not x.is_contiguous() or not ids.is_contiguous() or not probabilities.is_contiguous()):
            raise ValueError('invalid top6 dispatch storage')
        stream = torch.cuda.current_stream(x.device)
        rc = ws.run(x.data_ptr(), ids.data_ptr(), probabilities.data_ptr(), *self.ptrs, *ws.ptrs,
                    m, ws.experts, self.limit, ws.silu.data_ptr(), stream.cuda_stream)
        if rc:
            raise RuntimeError(f'routed_w4a8 launch failed: {rc}')
        out = ws.output[:m]
        if reduce:
            if before_sum is not None:
                stream.wait_event(before_sum)
            self.parallel.sum(out)
        return out
