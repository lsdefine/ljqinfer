"""Adjacent-die W4A8 prefill layout. One world communicator, no subgroups."""
import ctypes as C
import torch
from model.weights import placement
from model.prefill_build import PrefillParallel


def die_weights(board, rank):
    """Split canonical TP8 non-expert shards before moving them to the die."""
    if not 0 <= rank < 16:
        raise ValueError('invalid die rank')
    side = rank % 2
    out = {}
    for k, w in board.items():
        name = k[:-6] + '.weight_scale' if k.endswith('.scale') else k
        p = placement(name)
        if k.endswith('.engram.wkv.weight'):
            if w.shape[1] != 768:
                raise ValueError('Engram board must own three 256-channel slots')
            w = w.reshape(w.size(0), 3, 256)[:, :, side*128:(side+1)*128].reshape(w.size(0), 384)
        elif p.kind == 'tp':
            if w.size(p.axis) % 2:
                raise ValueError(f'die boundary cuts {k}')
            w = w.chunk(2, dim=p.axis)[side]
        out[k] = w.contiguous()
    return out


class Parallel16(PrefillParallel):
    token_shard_encoder = True
    expected_world = 16
    whole_shared = True
    ep_bf16 = False
    long_scaled = False

    def _call(self, name, *args):
        if name in ('mcclAllReduce', 'mcclReduceScatter') and args[3] != 7:
            raise ValueError(f'{name} requires FP32 on the 16-die world')
        if name in ('mcclSend','mcclRecv','mcclAllGather','mcclAllToAll'):
            i = 2 if name in ('mcclSend','mcclRecv') else 3
            if args[i] == 9:  # Copy BF16 bits, without using MCCL BF16.
                args = list(args); args[i-1] *= 2; args[i] = 0
        return super()._call(name, *args)

    def scatter(self, tensor, *, out):
        if tensor.dtype != out.dtype or tensor.numel() != out.numel()*self.world:
            raise ValueError('invalid TP16 reduce-scatter geometry')
        if tensor.dtype != torch.float32:
            tmp = torch.empty_like(out, dtype=torch.float32)
            super().scatter(tensor.float(), out=tmp)
            out.copy_(tmp)
            return out
        return super().scatter(tensor, out=out)

    def sum(self, tensor):
        if tensor.dtype == torch.bfloat16 and tensor.is_contiguous():
            stream = torch.cuda.current_stream(self.device).cuda_stream
            if not tensor.numel(): return tensor
            scratch = self._fp32_scratch.get(stream)
            if scratch is None:
                if not self._graph_scratch:
                    raise RuntimeError('TP16 SUM exceeded the preallocated stream budget')
                scratch = self._fp32_scratch[stream] = self._graph_scratch.pop()
            for part in tensor.view(-1).split(scratch.numel()):
                rc = self._sum32(part.data_ptr(), scratch.data_ptr(), part.numel(), self.comm, stream)
                if rc: raise RuntimeError(f'ljq_sum_fp32: {rc}')
        else:
            if tensor.dtype not in (torch.float32, torch.bfloat16, torch.float16):
                raise TypeError('TP16 floating-point AllReduce only')
            parts = tensor.split(4096) if tensor.ndim == 2 and tensor.size(0) > 4096 else (tensor,)
            for part in parts:
                buf = part.float().contiguous()
                super().sum(buf)
                if buf.data_ptr() != part.data_ptr(): part.copy_(buf)
        return tensor

    ep_sum = sum

    def __init__(self):
        super().__init__()
        from pathlib import Path
        self._sumlib = C.CDLL(str(Path(__file__).resolve().parents[2]/'build/libljqinfer_c588_ops.so'))
        self._sum32 = self._sumlib.ljq_sum_fp32
        self._sum32.argtypes = [C.c_void_p,C.c_void_p,C.c_int,C.c_void_p,C.c_void_p]
        self._sum32.restype = C.c_int
        # Stable addresses for graph replay. Each stream orders its own reductions;
        # varying input lengths change only the native count, never the allocation.
        main = torch.cuda.current_stream(self.device).cuda_stream
        # Match the original 4096 x 5120 collective limit on every stream.
        # Graph capture order must not affect the number of collectives.
        def workspace():
            return torch.empty(4096 * 5120, device=self.device, dtype=torch.float32)
        self._fp32_scratch = {main: workspace()}  # eager prefill + vision
        self._graph_scratch = [workspace(), workspace()]  # decode and CED
        self.ep_rank = self.rank
        for name in ('mcclSend','mcclRecv'):
            getattr(self.lib, name).argtypes = [C.c_void_p,C.c_size_t,C.c_int,C.c_int,C.c_void_p,C.c_void_p]
        for name in ('mcclGroupStart','mcclGroupEnd'):
            getattr(self.lib, name).argtypes = []
        self._twin_ctx = None
        self._twin_join = None
        self._twin_free = None
        self._init_twin_p2p()

    def _init_twin_p2p(self):
        import torch.distributed as dist
        try:
            sz_fn = self._sumlib.ljq_twin_ipc_size
            sz_fn.restype = C.c_int
            hsz = sz_fn()
            alloc_fn = self._sumlib.ljq_twin_alloc
            alloc_fn.argtypes = [C.c_int, C.c_int, C.c_int, C.POINTER(C.c_void_p), C.c_void_p]
            alloc_fn.restype = C.c_int
            open_fn = self._sumlib.ljq_twin_open
            open_fn.argtypes = [C.c_void_p, C.c_void_p]
            open_fn.restype = C.c_int
            join_fn = self._sumlib.ljq_twin_join
            join_fn.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p, C.c_int, C.c_void_p]
            join_fn.restype = C.c_int
            free_fn = self._sumlib.ljq_twin_free
            free_fn.argtypes = [C.c_void_p]
            free_fn.restype = None
        except AttributeError:
            return
        dev_id = int(torch.cuda.current_device())
        devs = [None] * self.world
        dist.all_gather_object(devs, dev_id, group=self.group)
        peer_dev = devs[self.rank ^ 1]
        ctx = C.c_void_p()
        hbuf = (C.c_ubyte * (4 * hsz))()
        rc = alloc_fn(dev_id, peer_dev, self.rank & 1, C.byref(ctx), hbuf)
        my_bytes = bytes(hbuf) if rc == 0 else None
        all_h = [None] * self.world
        dist.all_gather_object(all_h, my_bytes, group=self.group)
        if all(x is not None for x in all_h):
            peer_bytes = all_h[self.rank ^ 1]
            pbuf = (C.c_ubyte * (4 * hsz)).from_buffer_copy(peer_bytes)
            rc2 = open_fn(ctx, pbuf)
        else:
            rc2 = -1
        oks = [None] * self.world
        dist.all_gather_object(oks, rc == 0 and rc2 == 0, group=self.group)
        if all(oks):
            self._twin_ctx = ctx
            self._twin_join = join_fn
            self._twin_free = free_fn
        elif ctx.value:
            free_fn(ctx)

    def close(self):
        if self._twin_ctx is not None:
            import torch.distributed as dist
            torch.cuda.synchronize(self.device)
            if dist.is_initialized():
                dist.barrier(group=self.group)
            self._twin_free(self._twin_ctx)
            self._twin_ctx = None
        super().close()

    def broadcast_bytes(self, packet, *, root):
        if packet.dtype!=torch.uint8 or not packet.is_contiguous(): raise ValueError('cold packet layout')
        f=self.lib.mcclBroadcast; f.argtypes=[C.c_void_p,C.c_void_p,C.c_size_t,C.c_int,C.c_int,C.c_void_p,C.c_void_p]
        self._call('mcclBroadcast',packet.data_ptr(),packet.data_ptr(),packet.numel(),0,root,self.comm,torch.cuda.current_stream(self.device).cuda_stream)

    def decode_join(self, x, bank, out):
        rows=x.shape[0]; st=torch.cuda.current_stream(x.device).cuda_stream
        assert x.shape==(rows,2048) and out.shape==(rows,4096) and bank.shape==(16,rows,2048)
        if (self._twin_ctx is not None and 0 < rows <= 256
                and x.dtype == torch.bfloat16 and out.dtype == torch.bfloat16
                and x.is_contiguous() and out.is_contiguous()):
            rc = self._twin_join(self._twin_ctx, x.data_ptr(), out.data_ptr(), rows, st)
            if rc: raise RuntimeError(('decode_join_p2p', rc))
            return out
        import ctypes as C
        from ops.native_lib import library
        self._call('mcclAllGather',x.data_ptr(),bank.data_ptr(),x.numel()//4,4,self.comm,st)
        fn=library('libq6_packed.so').r3join;fn.argtypes=[C.c_void_p]*4+[C.c_int]
        rc=fn(st,bank[self.rank&~1].data_ptr(),bank[self.rank|1].data_ptr(),out.data_ptr(),rows)
        if rc:raise RuntimeError(('decode_join',rc))
        return out

    def exchange_heads(self, x, peer_buf, joined_buf):
        peer = peer_buf[:len(x)]; joined = joined_buf[:len(x)]
        dtype = self._buffer(x)
        if x.shape != peer.shape or self._buffer(peer) != dtype or joined.shape != (len(x), 2*x.shape[1]):
            raise ValueError('invalid grouped Wo geometry')
        args = (x.numel(), dtype, self.rank ^ 1, self.comm, torch.cuda.current_stream(x.device).cuda_stream)
        self._call('mcclGroupStart')
        try:
            self._call('mcclSend', x.data_ptr(), *args)
            self._call('mcclRecv', peer.data_ptr(), *args)
        finally:
            self._call('mcclGroupEnd')
        left,right = joined.chunk(2,dim=1)
        left.copy_(peer if self.rank%2 else x); right.copy_(x if self.rank%2 else peer)
        return joined


def bind_wo(lane):
    # Wo_a has eight groups, not sixteen. Each die computes distinct output
    # rows on the group's complete input, preserving the original rounding.
    peer = torch.empty((lane.length,2048),device=lane.device,dtype=torch.bfloat16)
    joined = torch.empty((lane.length,4096),device=lane.device,dtype=torch.bfloat16)
    for block in lane.blocks:
        orig = block.attention.lin
        orig.token_parallel = lane.parallel
        def project(name, x, orig=orig, *, sharded=False):
            if sharded:
                return orig.pair(*name, x, sharded=True)
            if name == 'wo_a':
                x = lane.parallel.exchange_heads(x,peer,joined)
            return orig(name,x)
        block.attention.lin = project
