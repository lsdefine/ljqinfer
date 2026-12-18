"""Run under guard_c588.sh mpirun -np 16 with an unused FileStore path."""
import os
import sys

import torch
import torch.distributed as dist

from ops.prefill.parallel16 import Parallel16


def check(comm):
    def buffers():
        return sorted((t.data_ptr(), t.nbytes) for t in
                      (*comm._fp32_scratch.values(), *comm._graph_scratch))

    initial = buffers()
    assert len({p for p, _ in initial}) == 3
    assert all(n == 80 << 20 for _, n in initial)
    streams = [torch.cuda.current_stream(), torch.cuda.Stream(), torch.cuda.Stream()]
    x = torch.empty((8193, 5120), device=comm.device, dtype=torch.bfloat16)
    # A live allocation must not survive a shape change, even on first use.
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    # Count actual native calls, not just the workspace capacity.
    native = comm._sum32
    calls = []
    def counted(x_ptr, scratch_ptr, count, group, stream):
        calls.append(count)
        return native(x_ptr, scratch_ptr, count, group, stream)
    comm._sum32 = counted
    for i, stream in enumerate(streams):
        lengths = range(3500, 3996, 4) if not i else range(8, 129, 8)
        with torch.cuda.stream(stream):
            for n in (*lengths, 0, 1, 127, 128, 129, 32 * 6 * 4, 4095, 4096, 4097, 8193):
                v = x[:n].fill_(comm.rank + 1)
                calls.clear()
                assert comm.sum(v) is v
                expected = [min(n - k, 4096) * 5120 for k in range(0, n, 4096)]
                assert calls == expected, (i, n, calls)
                assert (v == 136).all().item(), (i, n)
        stream.synchronize()
        assert buffers() == initial and torch.cuda.memory_allocated() == baseline
    with torch.cuda.stream(torch.cuda.Stream()):
        try:
            comm.sum(x[:1])
        except RuntimeError as exc:
            assert 'stream budget' in str(exc)
        else:
            raise AssertionError('unexpected unbudgeted stream')
    assert buffers() == initial
    comm._sum32 = native
    dist.barrier()
    if not comm.rank:
        print('PASS TP16 SUM: 240 MiB, 3 streams, exact output, no growth', flush=True)


if __name__ == '__main__':
    rank = int(os.environ['OMPI_COMM_WORLD_RANK'])
    torch.cuda.set_device(rank)
    dist.init_process_group('gloo', store=dist.FileStore(sys.argv[1], 16), rank=rank, world_size=16)
    comm = Parallel16()
    try:
        check(comm)
    finally:
        comm.close()
        dist.destroy_process_group()
