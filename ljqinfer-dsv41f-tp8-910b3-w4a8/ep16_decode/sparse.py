"""Route each quantized token once; merge TP shards before cross-node peer combine."""
import ctypes as C
from pathlib import Path
import torch
import torch.distributed as dist
from ops import qlaunch
from ops.prefill.native import ops
from .bucket import pack, bucket
from .act import act

_lib = C.CDLL(str(Path(__file__).with_name('libsparse.so')))
_addr_tp = C.cast(_lib.ep_sparse_tp, C.c_void_p).value


class SparseLayer:
    def __init__(self, mesh, bank):
        self.mesh, self.bank = mesh, bank.bank

    def __call__(self, x, ids, prob, *, local_out=None, shared_out=None, shared_done=None):
        m = self.mesh
        t = len(x)
        q, scale = ops.dynamic_quant(x)
        send = pack(q, ids, prob, scale)
        packed = send.new_empty((2 * t, 5184))
        dist.all_gather_into_tensor(packed, send, group=m.peer)

        inp, scales, weights, cnt, inv = bucket(packed, m.rank)
        raw = ops.grouped_int4(inp, *self.bank['w13'], scales, cnt)
        qa, sa = act(raw, weights, cnt)
        z = ops.grouped_int4(qa, *self.bank['w2'], sa, cnt)

        if shared_done is not None:
            torch.npu.current_stream(x.device).wait_event(shared_done)

        pad = ((t + 7) // 8) * 8
        shard = pad >> 3
        here = m.rank >> 3
        part = torch.empty((8, 2, shard, 5120), dtype=torch.float32, device=x.device)
        sh_ptr = shared_out.data_ptr() if shared_out is not None else 0
        qlaunch.post(_addr_tp, [0, z.data_ptr(), inv.data_ptr(), sh_ptr, part.data_ptr(), t, pad, here],
                     kinds='pppppiii', stream_slot=0, name='ep_sparse_tp', check_status=True)

        tp_rs = torch.empty((2, shard, 5120), dtype=torch.float32, device=x.device)
        dist.reduce_scatter_tensor(tp_rs, part, group=m.tp)
        peer_rs = torch.empty((shard, 5120), dtype=torch.float32, device=x.device)
        dist.reduce_scatter_tensor(peer_rs, tp_rs, group=m.peer)

        if pad == t:
            out = torch.empty((t, 5120), dtype=torch.float32, device=x.device) if local_out is None else local_out
            dist.all_gather_into_tensor(out, peer_rs, group=m.tp)
            return out
        full = torch.empty((pad, 5120), dtype=torch.float32, device=x.device)
        dist.all_gather_into_tensor(full, peer_rs, group=m.tp)
        if local_out is None:
            return full[:t]
        local_out.copy_(full[:t])
        return local_out
