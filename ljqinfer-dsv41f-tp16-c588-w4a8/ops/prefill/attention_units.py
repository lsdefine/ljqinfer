"""Eager attention semantic operators, independent of Past and slot allocation.

Inputs/weights are read-only except compressor carries. Results are owned
current-stream tensors; no cached request addresses. `linear` is a bound
weight projection callable, `norms` only contains this attention's RMS weights.
"""
import torch
from . import attention as a, residual as r


def attention_prepare(x, freqs, *, linear, norms, eps, heads, head_dim,
                      index_heads, index_dim, needs_index, library=None):
    """BF16[T,D] -> q BF16[T,H,Dh], kv BF16[T,Dh], iq/iw or None.

    Index Q uses released RoPE/QDQ; index weights accumulate as FP32.
    """
    if getattr(linear, '__module__', '') == 'ops.prefill.parallel16':
        qa, kv_raw = linear(('wq_a', 'wkv'), x, sharded=len(x) != len(freqs))
    elif hasattr(linear, 'pair'):
        qa, kv_raw = linear.pair('wq_a', 'wkv', x)
    else:
        qa, kv_raw = linear('wq_a', x), linear('wkv', x)
    qr = r.rms(qa, norms['q'], eps)
    q = linear('wq_b', qr).view(len(qa), heads, head_dim)
    q = a.rope(q, freqs, library=library)
    kv = a.rope(r.rms(kv_raw, norms['kv'], eps), freqs, library=library)
    kv = a.qdq(kv, 'local', library=library)
    iq = iw = None
    if needs_index:
        iq = linear('i_wq_b', qr).view(len(x), index_heads, index_dim)
        iq = a.qdq(a.rope(iq, freqs, library=library), 'index', library=library)
        iw = linear('i_weights', x).float()
    return q, kv, iq, iw


def source_append(x, *, linear, norm_weight, index_norm_weight, eps, ratio,
                  carry_kv, carry_score, start, frequencies, library=None):
    """Append-only source transform -> (compressed KV, index keys) or None.

    x contains ONLY newly appended BF16 rows. carry_{kv,score} are one slot's
    FP32 compressor views, mutated for ratio2 including odd tails. `start` is
    absolute input position. Model writes returned rows into reserved pages,
    selects slot and commits position. No page allocation occurs here.
    """
    values = linear('c_wkv', x).float()
    if ratio == 2:
        scores = linear('c_wgate', x).float()
        raw = a.compress(values, scores, carry_kv, carry_score, start, library=library)
    else:
        raw = values
    if not len(raw):
        return None
    pos = torch.arange(start//ratio, (start+len(x))//ratio,
                       device=x.device, dtype=torch.int64) * ratio
    freqs = frequencies(pos)
    latent = r.rms(raw.to(torch.bfloat16), norm_weight, eps).to(torch.bfloat16)
    index = r.rms(linear('i_wk', latent), index_norm_weight, eps)
    latent = a.qdq(a.rope(latent, freqs, library=library), 'compressed', library=library)
    index = a.qdq(a.rope(index, freqs, library=library), 'index', library=library)
    return latent, index


def attention_finish(out, freqs, *, linear, comm, dtype, library=None, output_rows=None):
    """Inverse RoPE, low-rank output projection, FP32 TP sum, output rounding."""
    n = out.shape[0]
    if n >= 1024 and (n & 3) == 0 and out.device.type == 'npu' and getattr(comm, 'world', 1) > 1:
        lane = getattr(comm, '_attn_pipe_lane', None)
        if lane is None:
            lane = (torch.npu.Stream(device=out.device),
                    [torch.npu.Event() for _ in range(4)],
                    [torch.npu.Event() for _ in range(4)])
            comm._attn_pipe_lane = lane
        side, ev_in, ev_out = lane
        main = torch.npu.current_stream(out.device)
        cs = n >> 2
        chunks = []
        for k in range(4):
            s_i, e_i = k * cs, (k + 1) * cs
            o_k = a.rope(out[s_i:e_i], freqs[s_i:e_i], inverse=True, library=library).flatten(1)
            res = linear('wo_b', linear('wo_a', o_k)).float()
            res.record_stream(side)
            ev_in[k].record(main)
            with torch.npu.stream(side):
                side.wait_event(ev_in[k])
                comm.sum(res)
                ev_out[k].record(side)
            chunks.append((res, ev_out[k], s_i, e_i))
        full = torch.empty((n, chunks[0][0].shape[1]), dtype=dtype, device=out.device)
        for res, ev_k, s_i, e_i in chunks:
            main.wait_event(ev_k)
            full[s_i:e_i] = res.to(dtype)
        return full if output_rows is None else full[output_rows]
    out = a.rope(out, freqs, inverse=True, library=library)
    projected = linear('wo_a', out.flatten(1))
    result = linear('wo_b', projected)
    if output_rows is not None and n % comm.world == 0 and comm.world == 16:
        local = result.new_empty((n // comm.world, result.size(1)), dtype=torch.float32)
        return comm.scatter(result.float(), out=local).to(dtype)
    result=result.float();comm.sum(result)
    return (result if output_rows is None else result[output_rows]).to(dtype)


# These semantic entry points already encapsulate score tiling/TP and pack/
# correction. Keep a single implementation, including CED's existing callers.
index_select = a.select
sparse_attention = a.attend
