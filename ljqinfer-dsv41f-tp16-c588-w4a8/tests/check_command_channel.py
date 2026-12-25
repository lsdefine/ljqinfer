"""CPU-only TP16 ordering and lifetime check. Run with PYTHONPATH=. on Linux."""
import multiprocessing as mp
import tempfile
import time
from pathlib import Path

import torch
from torch.distributed import FileStore

from strategy.command_channel import command_channel


def worker(rank, store_path, ready):
    header = torch.zeros(38, dtype=torch.int64)
    indices = torch.arange(header.numel())
    with command_channel(FileStore(store_path, 16), rank, 16) as exchange:
        ready.wait(timeout=20)
        for step in range(1, 5001):
            if rank == 0:
                if step == 2:
                    time.sleep(5.5)  # Outlive an idle wait without losing the publisher.
                torch.add(indices, step, out=header)
            elif rank == 7 and step % 509 == 0:
                time.sleep(0.02)  # Force backpressure on the next publication.
            exchange(header)
            assert torch.equal(header, indices + step), (rank, step)
        if rank == 0:
            header.zero_()  # STOP must survive immediate publisher teardown.
        exchange(header)
        assert not header.any(), rank
    try:
        exchange(header)
    except RuntimeError:
        return
    raise AssertionError('exchange after close')


if __name__ == '__main__':
    ctx = mp.get_context('fork')
    with tempfile.TemporaryDirectory() as folder:
        path = str(Path(folder) / 'store')
        ready = ctx.Barrier(16)
        workers = [ctx.Process(target=worker, args=(rank, path, ready)) for rank in range(16)]
        for process in workers:
            process.start()
        try:
            for rank, process in enumerate(workers):
                process.join(40)
                assert process.exitcode == 0, (rank, process.exitcode)
        finally:
            for process in workers:
                if process.is_alive():
                    process.terminate()
                process.join()
    print('TP16 command channel PASS')
