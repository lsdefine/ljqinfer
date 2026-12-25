"""Checkpoint naming only: live inputs determine every projection's T."""
from ops.prefill.token_rows import gather, local_rows
from ops.prefill.gemm import linear

NAMES = {
    'wq_a': 'attn.wq_a', 'wq_b': 'attn.wq_b', 'wkv': 'attn.wkv',
    'wo_a': 'attn.wo_a', 'wo_b': 'attn.wo_b',
    'c_wkv': 'attn.compressor.wkv', 'c_wgate': 'attn.compressor.wgate',
    'i_wk': 'attn.indexer.wk', 'i_wq_b': 'attn.indexer.wq_b',
    'i_weights': 'attn.indexer.weights_proj',
    's_w1': 'ffn.shared_experts.w1', 's_w3': 'ffn.shared_experts.w3',
    's_w2': 'ffn.shared_experts.w2',
}


def projection(weights, name, x):
    return linear(x, weights[name + '.weight'], weights.get(name + '.scale'))


class Linears:
    def __init__(self, weights, layer):
        self.packs = {}
        self.weights, self.prefix = weights, f'layers.{layer}.'

    def pair(self, a, b, x, *, sharded=False):
        if (not sharded and x.shape[0] < 4096 and (a, b) not in self.packs) or not x.is_cuda:
            return self(a,x), self(b,x)
        import torch
        from ops.c588_abi import call
        key = (a,b)
        if key not in self.packs:
            names = [self.prefix + NAMES[k] for k in key]
            wa,wb = [self.weights[k+'.weight'] for k in names]
            n = wa.size(0); packed = x.new_empty((n+wb.size(0), wa.size(1)))
            for name,w,dst in zip(names,(wa,wb),(packed[:n],packed[n:])):
                scale = self.weights.get(name+'.scale')
                if scale is None:
                    if w.dtype != x.dtype: raise ValueError('packed projection dtype')
                    dst.copy_(w)
                else:
                    if w.dtype != torch.int8 or scale.dtype != torch.float32 or scale.numel()!=len(w):
                        raise ValueError('packed W8 layout')
                    call('ljq_w8',(w,scale,dst),tuple(w.shape))
            self.packs[key] = packed,n
        packed,n = self.packs[key]
        comm = getattr(self, 'token_parallel', None)
        if comm is not None and key == ('wq_a', 'wkv') and len(x) >= 256:
            xi = x if sharded else local_rows(x, comm)
            y = gather(linear(xi, packed), comm, None if sharded else len(x))
        else:
            y = linear(x,packed)
        return y[:,:n].contiguous(), y[:,n:].contiguous()

    def __call__(self, short, x):
        if isinstance(short, tuple):
            return self.pair(*short,x)
        name = self.prefix + NAMES[short]
        if short in ('c_wkv', 'c_wgate') and self.prefix + NAMES['c_wgate'] + '.weight' in self.weights:
            # Gather FP32 compressor projections in token order before applying carry.
            comm = getattr(self, 'token_parallel', None)
            if comm is not None and len(x) >= 4096:
                local = projection(self.weights, name, local_rows(x, comm).float())
                return gather(local, comm, len(x))
            return projection(self.weights, name, x.float())
        return projection(self.weights, name, x)
