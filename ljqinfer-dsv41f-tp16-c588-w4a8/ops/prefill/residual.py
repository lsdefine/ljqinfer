import ctypes as C
from ops.c588_abi import call

def rms(x, weight=None, eps=1e-6):
    import torch
    kinds={torch.bfloat16:0,torch.float32:1};k=x.shape[-1]
    if k<1 or x.dtype not in kinds or weight is not None and (weight.numel()!=k or weight.dtype not in kinds):raise ValueError('RMS dtype/geometry')
    y=torch.empty_like(x);wf=-1 if weight is None else kinds[weight.dtype]
    call('ljq_norm_any',(x,x if weight is None else weight,y),(x.numel()//k,k,kinds[x.dtype],wf,C.c_float(eps)));return y

import torch
import torch.nn.functional as F

def collapse(x,pre):
    return (x.float()*pre[:,:,None]).sum(1).to(x.dtype)

def _cast_w(w,dtype):return w.to(dtype)

def collapse_norm(x, pre, weight, eps=1e-6):
    if x.is_cuda and len(x)>0 and x.shape[1:]==(4,5120) and x.dtype==torch.bfloat16 and pre.dtype==torch.float32 and weight.dtype in (torch.float32,torch.bfloat16) and all(v.is_contiguous() for v in (x,pre,weight)):
        from .hc_native import library
        y=x.new_empty((len(x),5120));rc=library().hc4_collapse(*(C.c_void_p(v.data_ptr()) for v in (x,pre,weight,y)),len(x),int(weight.dtype==torch.float32),C.c_float(eps),C.c_void_p(torch.cuda.current_stream(x.device).cuda_stream))
        if rc:raise RuntimeError(('hc collapse',rc))
        return y
    return rms(collapse(x, pre), weight, eps)


def mixes(x, fn, scale, base, *, norm_eps=1e-06, hc_eps=1e-06, iters=20):
    """Hyper-connection gates (pre[T,h], post[T,h], comb[T,h,h]).

    The BF16->FP32 cast with its RMS statistic and the Sinkhorn sweep are the
    two released kernels; both take the live row count, so only the rows that
    the caller passes in are ever touched.
    """
    if 1<len(x)<=8 and x.is_cuda and x.shape[1:]!=(4,5120):
        rows=[mixes(row,fn,scale,base,norm_eps=norm_eps,hc_eps=hc_eps,iters=iters) for row in x.split(1)]
        return tuple(torch.cat(parts) for parts in zip(*rows))
    t, h, d = x.shape
    if x.is_cuda and h==4 and d==5120 and fn.shape==(24,20480):
        from ops.native_lib import library
        stream=torch.cuda.current_stream(x.device);xc=x.contiguous();wc=fn.contiguous()
        z=fn.new_empty((t,24));stats=fn.new_empty((t,1))
        project=(library('libhc4.so').hc4_project if t>=4 and t%4==0 else library('libhc_project.so').ljq_hc_project)
        rc=project(C.c_void_p(stream.cuda_stream),*(C.c_void_p(v.data_ptr()) for v in (xc,wc,z,stats)),t,C.c_float(norm_eps))
        if rc:raise RuntimeError(('HC projection',rc))
        if t>=1 and iters==20:
            p=z.new_empty((t,4));post=torch.empty_like(p);comb=z.new_empty((t,4,4));rc=library('libhc4.so').scaled_gates(*(C.c_void_p(v.contiguous().data_ptr()) for v in (z,stats,scale,base,p,post,comb)),t,C.c_float(hc_eps),C.c_void_p(stream.cuda_stream));assert rc==0;return p,post,comb
        z.mul_(stats)
    else:
        flat = x.flatten(1).float()
        stats = (flat.square().mean(-1,keepdim=True)+norm_eps).rsqrt()
        if t == 128 and flat.is_cuda:
            # Fixed CED geometry: avoid the backend's split-K float GEMM.
            z = torch.stack([(flat * row).sum(dim=-1) for row in fn],dim=1)
        else:
            z = flat @ fn.t()
        z.mul_(stats)
    from . import hc_native
    if t>=1 and h==4 and iters==20 and z.is_cuda and hc_native.library():
        return hc_native.gates(z,scale,base,hc_eps)
    pre = z[:, :h] * scale[0]
    pre.add_(base[:h]).sigmoid_().add_(hc_eps)
    post = z[:, h:2 * h] * scale[1]
    post.add_(base[h:2 * h]).sigmoid_().mul_(2)
    comb = z[:, 2 * h:] * scale[2]
    comb.add_(base[2 * h:])
    comb = comb.view(t, h, h).softmax(-1)
    comb.add_(hc_eps)
    denom = comb.sum(-2, keepdim=True)
    denom.add_(hc_eps)
    comb.div_(denom)
    if iters > 1:
        for _ in range(iters-1):
            comb = comb/(comb.sum(-1,keepdim=True)+hc_eps)
            comb = comb/(comb.sum(-2,keepdim=True)+hc_eps)
    return (pre, post, comb)

def expand(y,h,post,comb):
    from . import hc_native
    fused=hc_native.finish(y,h,post,comb)
    if fused is not None:return fused
    if 1<len(y)<=8 and y.is_cuda:
        return torch.cat([expand(*row) for row in zip(y.split(1),h.split(1),post.split(1),comb.split(1))])
    return (comb.transpose(1,2) @ h.float() + post[:,:,None]*y.float()[:,None,:]).to(h.dtype)


def engram_gate(x, kv, weight, rotation, eps=1e-20):
    """Gate in the original basis; weight is the released FP32 q*k product.

    Only the gate query is rotated back through the 32x32 block: V inside kv is
    already rotated, so the residual stream adds the untouched value.
    """
    n, c, d = x.shape
    xf = x.float()
    query = (xf.reshape(-1, 32) @ rotation.t()).view(n, c, d)
    key, value = kv.float().split([c * d, d], -1)
    key = key.view(n, c, d)
    qr = query.square().mean(-1, keepdim=True)
    qr.add_(eps).rsqrt_()
    kr = key.square().mean(-1, keepdim=True)
    kr.add_(eps).rsqrt_()
    qr.mul_(kr)
    dot = query * weight
    dot.mul_(key)
    dot = dot.sum(-1, keepdim=True)
    dot.mul_(qr).mul_(d ** (-0.5))
    magnitude = dot.abs()
    magnitude.clamp_min_(1e-06).sqrt_()
    negative = dot.contiguous().view(torch.int32) < 0
    gate = torch.where(negative, -magnitude, magnitude)
    gate.sigmoid_()
    out = gate * value.unsqueeze(-2)
    out.add_(xf)
    return out.to(x.dtype)


def swiglu(gate, up, limit, route_weight=None):
    g, u = gate.float(), up.float()
    if limit > 0:
        g, u = g.clamp(max=limit), u.clamp(-limit, limit)
    y = F.silu(g) * u
    if route_weight is not None:
        y = y * route_weight
    return y.to(gate.dtype)


def route(x, weight, bias, *, topk, temperature, scale,
          normalize=True, score='sqrtsoftplus'):
    if 1<len(x)<=8 and x.is_cuda:
        rows=[route(row,weight,bias,topk=topk,temperature=temperature,scale=scale,normalize=normalize,score=score) for row in x.split(1)]
        return tuple(torch.cat(parts) for parts in zip(*rows))
    z = F.linear(x.float(), _cast_w(weight, torch.float32)) / temperature
    if score == 'softmax':
        z = z.softmax(-1)
    elif score == 'sigmoid':
        z = z.sigmoid()
    elif score == 'sqrtsoftplus':
        z = F.softplus(z).sqrt()
    else:
        raise ValueError(score)
    ids = (z + bias).topk(topk, dim=-1).indices
    p = z.gather(-1, ids)
    if normalize and topk > 1:
        p = p / (p.sum(-1, keepdim=True) + 1e-20)
    return p * scale, ids
