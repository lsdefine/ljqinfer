from pathlib import Path
import ctypes as C, torch
from ops import qlaunch

_lib = C.CDLL(str(Path(__file__).with_name('libbucket.so')))
_pack = C.cast(_lib.ep_pack, C.c_void_p).value
_bg = C.cast(_lib.ep_bucket_gather, C.c_void_p).value

def pack(q, ids, prob, scale):
    t = q.shape[0]
    out = q.new_empty((t, 5184))
    qlaunch.post(_pack, [0, q.data_ptr(), ids.data_ptr(), prob.data_ptr(),
                         scale.data_ptr(), out.data_ptr(), t],
                 kinds='ppppppi', stream_slot=0, name='ep_pack', check_status=True)
    return out

def bucket(packed, rank):
    t2 = packed.shape[0]
    n = t2 * 6
    dev = packed.device
    cnt = torch.empty(24, dtype=torch.int64, device=dev)
    inv = torch.empty(n, dtype=torch.int32, device=dev)
    weight = torch.empty(n, dtype=torch.float32, device=dev)
    scale = torch.empty(n, dtype=torch.float32, device=dev)
    y = packed.new_empty((n, 5120))
    qlaunch.post(_bg, [0, packed.data_ptr(), cnt.data_ptr(), inv.data_ptr(),
                       weight.data_ptr(), scale.data_ptr(), y.data_ptr(), rank, t2],
                 kinds='pppppppii', stream_slot=0, name='ep_bucket_gather', check_status=True)
    return y, scale, weight, cnt, inv
