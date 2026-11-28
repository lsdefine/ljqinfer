"""Lightweight cross-host D2D bandwidth probe: 16 ranks, no model weights.

rank 0-7 (host A23) send, rank 8-15 (host A22) receive, pairwise rank i <-> i+8.
Compares one fat buffer against many small leaves to tell latency cost from
link bandwidth.
"""
import os
import time

import torch
import torch_npu  # noqa: F401
import torch.distributed as dist


def main():
    rank = int(os.environ['RANK'])
    local = int(os.environ['LOCAL_RANK'])
    world = int(os.environ['WORLD_SIZE'])
    torch.npu.set_device(local)
    dist.init_process_group(backend='hccl', rank=rank, world_size=world)
    device = torch.device('npu', local)
    sender = rank < 8
    peer = rank + 8 if sender else rank - 8

    def run(label, chunks, nbytes_each, repeat=3):
        tensors = [torch.ones(nbytes_each // 2, dtype=torch.float16, device=device)
                   for _ in range(chunks)]
        dist.barrier()
        best = None
        for _ in range(repeat):
            torch.npu.synchronize()
            dist.barrier()
            t0 = time.time()
            for t in tensors:
                if sender:
                    dist.send(t, peer)
                else:
                    dist.recv(t, peer)
            torch.npu.synchronize()
            dt = time.time() - t0
            best = dt if best is None else min(best, dt)
        total = chunks * nbytes_each
        if rank == 0:
            print('BENCH', label, 'chunks=' + str(chunks),
                  'each=' + str(nbytes_each),
                  'total_MB=' + str(round(total / 1048576.0, 2)),
                  'best_s=' + str(round(best, 4)),
                  'GBps_per_rank=' + str(round(total / best / 1e9, 3)),
                  'aggregate_GBps=' + str(round(8 * total / best / 1e9, 3)), flush=True)
        del tensors
        torch.npu.empty_cache()

    # warmup link
    run('warmup', 1, 4 << 20, repeat=2)
    run('leaves57x120KB', 57, 120 * 1024)
    run('single6.8MB', 1, 6798848)
    run('single64MB', 1, 64 << 20)
    run('single256MB', 1, 256 << 20)
    run('chunks4x256MB', 4, 256 << 20)
    dist.barrier()
    if rank == 0:
        print('BENCH_DONE', flush=True)
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
