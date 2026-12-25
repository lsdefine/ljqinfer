"""torchrun --standalone --nproc-per-node=8 bench/check_tp8_ar.py"""
import os

import torch
import torch.distributed as dist

from ops.prefill.fast_allreduce import FastAllReduce


def main():
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    dist.init_process_group('gloo')
    ar = FastAllReduce()
    sizes = (8, 491520, 30720, 524288, 122880, 24, 245760)
    assert ar.world == 8
    inputs, outputs, refs = [], [], []
    for n in sizes:
        torch.manual_seed(41 + n)
        src = torch.randn(8, n, dtype=torch.bfloat16, device='cuda')
        ref = src[rank].float()
        for q in range(1, 8):
            ref += src[(rank + q) % 8].float()
        refs.append(ref.bfloat16())
        inputs.append(src[rank].clone())
        outputs.append(ar(inputs[-1].clone()))
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for x, y in zip(inputs, outputs):
            ar(y.copy_(x))
    for _ in range(100):
        g.replay()
        for x in inputs:
            x.neg_()
        for y, ref in zip(outputs, refs):
            assert torch.equal(y, ref), (rank, y.numel())
            ref.neg_()
    dist.barrier()
    if rank == 0:
        print('700 reductions x 8 ranks exact', flush=True)
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
