"""Shared TP plus complete routed expert result, with single merged FP32 AllReduce."""
import torch

from ops.prefill import residual as r
from ops.prefill.npu_routed import PackedRouted


def _sharded_route(x, weight, bias, *, topk, temperature, scale, normalize, score, parallel):
    rows, world = len(x), parallel.world
    x_loc = r.tp_rows(x, parallel)
    p_loc, ids_loc = r.route(
        x_loc, weight, bias,
        topk=topk, temperature=temperature, scale=scale,
        normalize=normalize, score=score)
    # One rank-major packet. Transport int32 IDs by bitcast, never by
    # numerical conversion or reduction. The consumer wants token-major rows.
    packed = torch.cat((p_loc, ids_loc.int().view(torch.float32)), dim=1)
    full = parallel.logits(packed, out=packed.new_empty((len(packed) * world, 2 * topk)))[:rows]
    prob, ids = full.split(topk, dim=1)
    return prob.contiguous(), ids.contiguous().view(torch.int32).long()


class PrefillMoE:
    def __init__(self, layer, config, weights, linear, parallel):
        self.p, self.c, self.w = f'layers.{layer}.ffn', config, weights
        self.linear, self.parallel = linear, parallel
        self.routed = PackedRouted(self.p, config, weights, parallel)

    def __call__(self, x):
        c, lin, w, p = self.c, self.linear, self.w, self.p
        act = r.swiglu(lin('s_w1', x), lin('s_w3', x), c['swiglu_limit'])
        shared = lin('s_w2', act).float()
        world = getattr(self.parallel, 'world', 1)
        if world > 1 and len(x) >= 256 and x.device.type == 'npu':
            probabilities, ids = _sharded_route(
                x, w[p+'.gate.weight'], w[p+'.gate.bias'],
                topk=c['n_activated_experts'], temperature=c['gate_temp'],
                scale=c['route_scale'], normalize=c['norm_topk_prob'],
                score=c['score_func'], parallel=self.parallel)
        else:
            probabilities, ids = r.route(
                x, w[p+'.gate.weight'], w[p+'.gate.bias'],
                topk=c['n_activated_experts'], temperature=c['gate_temp'],
                scale=c['route_scale'], normalize=c['norm_topk_prob'], score=c['score_func'])
        total = self.routed(x, ids, probabilities, reduce=False)
        total.add_(shared)
        self.parallel.sum(total)
        return total.to(x.dtype)
