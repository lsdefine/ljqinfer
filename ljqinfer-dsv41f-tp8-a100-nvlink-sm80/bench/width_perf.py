"""torchrun --standalone --nproc-per-node=8 bench/width_perf.py [--profile]"""
import hashlib
import os
import statistics
import sys
import time
from collections import Counter

import torch
import torch.distributed as dist
from strategy.decode_worker import bootstrap, TOKENIZER, Tokenizer


@torch.inference_mode()
def main():
    eng = bootstrap()
    tokenizer = Tokenizer.from_file(TOKENIZER)
    for b in (1, 4, 8, 9, 16):
        rows = [eng.open_row(tokenizer.encode(
            f'Implement an efficient algorithm for sorting {i+13} distinct elements in Python. '
            'Explain in detail.\n```python\n').ids) for i in range(b)]
        slots = tuple(r.slot for r in rows)
        states = [r.state for r in rows]
        times, digest, tokens = [], hashlib.sha256(), 0
        for j in range(32):
            torch.cuda.synchronize()
            t = time.perf_counter()
            states, emits = eng.spec.step_gb(states, past=eng.past, slots=slots)
            torch.cuda.synchronize()
            if j >= 6:
                times.append((time.perf_counter() - t) * 1000)
                tokens += sum(map(len, emits))
            digest.update(str([list(map(int, e)) for e in emits]).encode())
        if not dist.get_rank():
            print('BENCH', b, 'median ms', round(statistics.median(times), 3), 'tokens', tokens,
                  'hash', digest.hexdigest()[:16], flush=True)
        if b == 16 and '--profile' in sys.argv:
            if not dist.get_rank():
                p = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA])
                p.start()
            dist.barrier()
            for _ in range(3):
                states, _ = eng.spec.step_gb(states, past=eng.past, slots=slots)
            torch.cuda.synchronize()
            if not dist.get_rank():
                p.stop()
                gpu = Counter()
                for ev in p.events():
                    if ev.device_type == torch.autograd.DeviceType.CUDA:
                        gpu[ev.name] += ev.device_time_total / 3000
                for name, ms in gpu.most_common(26):
                    print('GPU %7.3f' % ms, name[:105], flush=True)
        for row in rows:
            eng.close_row(row)
    # Destroying NCCL while graphs still own communicator references can stall.
    torch.cuda.synchronize()
    dist.barrier()
    sys.stdout.flush()
    os._exit(0)


if __name__ == '__main__':
    main()
