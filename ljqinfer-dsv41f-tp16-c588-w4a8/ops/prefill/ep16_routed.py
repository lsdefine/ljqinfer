"""One workspace per serialized prefill lane, shared by its layers."""
import ctypes as C
from pathlib import Path
import torch


class RoutedWorkspace:
    def __init__(self, device, capacity, experts, limit, *, compact=False, fp4=False):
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
        self.fp4 = fp4
        if fp4:
            if experts != 48 or not compact:
                raise ValueError('FP4 prefill needs one TP2 bank per board')
            # Counts, prefix sums, cursors and packed (expert, first, valid) tiles.
            meta = 3*experts + 1 + 3*((rows+15)//16 + experts)
            self.buffers = (alloc(meta, torch.int32), alloc(rows, torch.int32),
                            alloc(rows*1152, torch.float16), alloc(capacity*5120, torch.float16),
                            alloc(rows*1152, torch.bfloat16), alloc(rows*5120, torch.bfloat16), self.output)
            lib = 'libep16_fp4_prefill.so'
        else:
            lib = 'libep16_compact.so' if compact else 'libep16_routed.so'
            self.buffers = (alloc(3*experts, torch.int32), alloc(rows, torch.int32),
                        alloc(rows*1152, torch.int8), alloc(rows, torch.float32),
                        alloc(rows*2304, torch.bfloat16), alloc(rows*1152, torch.bfloat16),
                        alloc(rows*5120, torch.bfloat16), self.output)
            if compact: self.buffers += (alloc(rows*5120,torch.int8),)
        self.ptrs = tuple(t.data_ptr() for t in self.buffers)
        self.lib = C.CDLL(str(Path(__file__).resolve().parents[2]/'build'/lib))
        self.run = self.lib.ep16_routed
        self.run.argtypes = [C.c_void_p]*(7+len(self.ptrs)) + [C.c_int, C.c_int, C.c_float, C.c_void_p, C.c_void_p]
        self.run.restype = C.c_int


def vector_pack_bank(bank):
    """Reorder a freshly allocated, exclusively owned long-prefill HP bank."""
    if getattr(bank, '_ep16_vector', False) or bank.dtype != torch.int32 or not bank.is_contiguous():
        raise ValueError('expected a new contiguous HP bank')
    for expert in bank:
        tile = expert.view(torch.int16).reshape(-1, 4, 4)
        tile.copy_(tile.transpose(1, 2).contiguous())
    bank._ep16_vector = True
    return bank


class PackedRouted:
    def __init__(self, prefix, config, weights, parallel, workspace):
        self.workspace, self.parallel = workspace, parallel
        self.limit = config['swiglu_limit']
        if self.limit != workspace.limit:
            raise ValueError('SwiGLU limit does not match lane')
        self.bank = tuple(weights[f'{prefix}.{name}'] for name in
                          ('w13.weight', 'w13.scale', 'w2.weight', 'w2.scale'))
        self.vector_run = None
        if getattr(self.bank[0], '_ordinal', False):
            assert getattr(self.bank[2], '_ordinal', False) and Path(workspace.lib._name).name == 'libep16_compact.so'
            from ops.native_lib import library
            self.vector_run = library('libep16_ordinal_prefill.so').ep16_routed
            self.vector_run.argtypes, self.vector_run.restype = workspace.run.argtypes, workspace.run.restype
        elif getattr(self.bank[0], '_ep16_vector', False):
            raise ValueError('retired vector weight format')
        e = self.bank[0].shape[0]
        self.copies = e // 48
        if e > workspace.experts or self.copies not in (1,2,4) or e != 48*self.copies:
            raise ValueError("invalid contiguous replica bank")
        self.experts = e
        if workspace.fp4:
            shapes = ((48,5898240), (48,184320), (48,2949120), (48,92160))
            types = (torch.uint8,)*4
        else:
            shapes = ((e,5120,288),(e,2304),(e,1152,640),(e,5120))
            types = (torch.int32,torch.float32,torch.int32,torch.float32)
        for t, shape, dtype in zip(self.bank, shapes, types):
            if t.shape != shape or t.dtype != dtype or t.device != workspace.output.device or not t.is_contiguous():
                raise ValueError(f'incompatible {prefix} HP weight: {t.shape}, {t.dtype}, {t.device}')
        self.ptrs = tuple(t.data_ptr() for t in self.bank)

    def __call__(self, x, ids, probabilities, *, before_sum=None, reduce=True, shared_ffn=None):
        ws, m = self.workspace, x.shape[0]
        if not 1 <= m <= ws.capacity or x.shape != (m,5120) or ids.shape != (m,6) or probabilities.shape != ids.shape:
            raise ValueError('invalid top6 dispatch geometry')
        if (x.dtype != torch.bfloat16 or ids.dtype != torch.long or probabilities.dtype != torch.float32 or
                x.device != ws.output.device or ids.device != x.device or probabilities.device != x.device or
                not x.is_contiguous() or not ids.is_contiguous() or not probabilities.is_contiguous()):
            raise ValueError('invalid top6 dispatch storage')
        stream = torch.cuda.current_stream(x.device)
        if self.copies > 1:
            return self._replica_to_owner(x, ids, probabilities, stream, before_sum, reduce, shared_ffn)
        ids = ids - (self.parallel.ep_rank // 2) * self.experts
        rc = (self.vector_run or ws.run)(x.data_ptr(), ids.data_ptr(), probabilities.data_ptr(), *self.ptrs, *ws.ptrs,
                    m, self.experts, self.limit, ws.silu.data_ptr(), stream.cuda_stream)
        if rc:
            raise RuntimeError(f'routed launch failed: {rc}')
        out = ws.output[:m]
        if reduce:
            if before_sum is not None:
                stream.wait_event(before_sum)
            self.parallel.sum(out)
        return out

    def _replica_to_owner(self, x, ids, probabilities, stream, before_sum, reduce, shared_ffn):
        """Regroup 32-token stripes on their canonical owner before adding shared FFN."""
        ws, m = self.workspace, len(x)
        parallel = self.parallel; rank = parallel.ep_rank; n = self.copies
        regular = m >= 4096 and m % (32*n) == 0
        if regular:
            # Preserve the exact 32-row stripe order. No per-layer device
            # arange/split/cat or indexed scatter for the rectangular layout.
            def stripe(v, j):
                return v.view(m//(32*n), n, 32, *v.shape[1:])[:, j]
            local_rows = m//n
            lengths = (local_rows,)*n
            def take(v):
                return stripe(v, rank % n).contiguous().view(local_rows, *v.shape[1:])
        else:
            ar = torch.arange(m,device=x.device).split(32)
            chunks = [torch.cat(ar[j::n]) if ar[j::n] else ids.new_empty(0) for j in range(n)]
            lengths = tuple(map(len, chunks))
            local_rows = lengths[rank % n]
            def take(v):
                return v[chunks[rank % n]]
        send=ws.output.new_empty((n,local_rows,5120))
        recv=[ws.output.new_empty((length,5120)) if j != rank % n else None for j,length in enumerate(lengths)]
        if local_rows:
            xx=take(x);pp=take(probabilities);codes=take(ids)-24*(rank//n*n);ptrs=list(ws.ptrs);ptrs[-2]=send.data_ptr()
            rc=(self.vector_run or ws.run)(xx.data_ptr(),codes.data_ptr(),pp.data_ptr(),*self.ptrs,*ptrs,local_rows,-self.experts,self.limit,ws.silu.data_ptr(),stream.cuda_stream)
            if rc:raise RuntimeError(('owner route',rc))
        lane=stream
        if shared_ffn is not None:
            lane=getattr(parallel,'_owner_lane',None)
            if lane is None:lane=torch.cuda.Stream(device=x.device);parallel._owner_lane=lane
            lane.wait_stream(stream)
        parallel._call('mcclGroupStart')
        try:
            for j in range(n):
                if j == rank % n:continue
                peer=rank//n*n+j;args=(parallel._buffer(ws.output),peer,parallel.comm,lane.cuda_stream)
                if local_rows:parallel._call('mcclSend',send[j].data_ptr(),send[j].numel(),*args)
                if lengths[j]:parallel._call('mcclRecv',recv[j].data_ptr(),recv[j].numel(),*args)
        finally:parallel._call('mcclGroupEnd')
        if shared_ffn is not None:
            shared=shared_ffn();stream.wait_stream(lane)
        out=ws.output[:m]
        for j in range(n):
            value = send[j] if j==rank%n else recv[j]
            if regular:
                dst = stripe(out, j)
                if shared_ffn is not None and getattr(parallel,'whole_shared',False):
                    torch.add(value.view_as(dst), stripe(shared,j), out=dst)
                else:
                    dst.copy_(value.view_as(dst))
            else:
                out.index_copy_(0,chunks[j],value)
        if reduce:
            if before_sum is not None:stream.wait_event(before_sum)
            parallel.sum(out)
        return (out,None if regular and getattr(parallel,"whole_shared",False) else shared) if shared_ffn is not None else out
