"""On a free node: torchrun --standalone --nproc-per-node=8 -m bench.check_ced_graph."""
import time

import torch
import torch.distributed as dist

from strategy.decode_worker import bootstrap, Tokenizer, TOKENIZER


@torch.inference_mode()
def main():
    worker = bootstrap()
    engine, past = worker.engine, worker.past
    model = engine.compute
    plan = model.ced_graph
    assert plan is not None
    tokenizer = Tokenizer.from_file(TOKENIZER)
    ids = tokenizer.encode(' river forest cloud sand tree green sky rain').ids * 1024
    assert len(ids) >= 8192
    slots = [past.alloc(), past.alloc()]

    def finish(slot):
        torch.cuda.synchronize()
        start = time.perf_counter()
        out = engine.finish_prefill(slot)
        torch.cuda.synchronize()
        ms = round(1000 * (time.perf_counter() - start), 2)
        end = past.pos[slot]
        tensors = [out.logits, out.main_hidden]
        tensors.extend(past.windows[i].read(slot, end - 128, end) for i in range(20, 40))
        return ms, [t.clone() for t in tensors]

    for slot, n in [(slots[0], 128), (slots[1], 2049), (slots[0], 65408),
                    (slots[1], 129024), (slots[0], 513)]:
        while n:
            chunk = tuple(ids[:min(n, 8192)])
            history = tuple(ids[-3:]) if past.pos[slot] else ()
            engine.prefill_chunk(slot, chunk, history_tokens=history)
            n -= len(chunk)
        model.ced_graph = None
        for block in model.blocks[20:]:
            block.moe.routed.fused = False
        finish(slot)
        eager_ms, ref = finish(slot)
        model.ced_graph = plan
        for block in model.blocks[20:]:
            block.moe.routed.fused = True
        timings = []
        for _ in range(4):
            ms, actual = finish(slot)
            timings.append(ms)
            for i, (x, y) in enumerate(zip(ref, actual, strict=True)):
                assert torch.equal(x, y), (dist.get_rank(), slot, past.pos[slot], i)
        if dist.get_rank() == 0:
            print('PASS', slot, past.pos[slot], eager_ms, timings, flush=True)
    for slot in slots:
        past.release(slot)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
