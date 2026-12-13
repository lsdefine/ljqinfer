"""Device-only Engram; prepared rows must be ready on the current stream.

h BF16[T,H,D], prepared BF16[T,F]. workspace supplies padded send, KV,
BF16 KV, local residual and all-gather buffers. Output borrows gathered
storage and remains valid until workspace reuse. Hash/table IO stays outside.
"""
from . import residual as r


def engram_apply(h, prepared, *, project, weight, rotation,
                 eps, comm, workspace):
    par = comm
    live = len(prepared)
    share = (live + par.world - 1) // par.world
    if live >= 256 and len(h) == share and par.world == 16:
        # Residual rows are already on their final gate owner. Keep the
        # identical projection and FP32 scatter; the next HC consumes local rows.
        proj = project(prepared)
        kv = workspace.kv[:share]
        padded = share * par.world
        if padded == live and proj.dtype == kv.dtype and proj.is_contiguous():
            par.scatter(proj, out=kv)
        else:
            send = workspace.send[:padded]
            if padded > live:
                send[live:].zero_()
            send[:live].copy_(proj)
            par.scatter(send, out=kv)
        bkv = workspace.bkv[:share]
        bkv.copy_(kv)
        return r.engram_gate(h, bkv, weight, rotation, eps)
    live, copies, dim = h.shape
    share = (live+par.world-1)//par.world
    send, kv, bkv, local, gathered = workspace.views(h)
    proj = project(prepared)
    lo, hi = min(par.rank*share, live), min((par.rank+1)*share, live)
    if live % par.world == 0 and proj.shape == send.shape and proj.dtype == send.dtype and proj.is_contiguous():
        par.scatter(proj, out=kv)
        bkv.copy_(kv)
        gated = r.engram_gate(h[lo:hi], bkv, weight, rotation, eps)
    else:
        send[live:].zero_()
        send[:live].copy_(proj)
        par.scatter(send, out=kv)
        local[hi-lo:].zero_()
        local[:hi-lo].copy_(h[lo:hi])
        bkv.copy_(kv)
        gated = r.engram_gate(local, bkv, weight, rotation, eps)
    par.logits(gated, out=gathered)
    return gathered[:live].contiguous()
