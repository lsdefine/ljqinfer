"""Cross-host rehearsal of a prefill/decode hand-off over the device fabric.

Both machines join one torchrun world, but a shard still reduces inside its
own host: the world exists only so that rank r can hand its slice of a row to
rank r+8, the rank on the other machine holding the same slice of the same
weights.  A row is opened and decoded here, exported as its closure, and
installed over there.

Token identity cannot be the judge across the gap -- two processes with bf16
kernels are not bit-reproducible -- so the proof is split in two.  The
transfer is checked by per-leaf digests taken on both sides: what landed is
what left, leaf for leaf, in walk order.  The closure property is checked by
the receiver, which installs the payload into a slot of its own choosing with
the same code path a local migration uses; no coordinate of the sender
survives the trip.

Run with both engines stopped, eight free devices on each host:
  # host 0, the sender (ranks 0-7)
  PYTHONPATH=. torchrun --nnodes=2 --node_rank=0 --nproc_per_node=8 \
      --master_addr=192.168.31.14 --master_port=29633 \
      scripts/test_pd_transfer.py
  # host 1, the receiver (ranks 8-15): the same line with --node_rank=1
"""
import os
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import torch.distributed as dist
from strategy import decode_worker as worker

PROMPT_LEN, WARM_STEPS, RID = 300, 8, 1
SENDER_HOST, RECEIVER_HOST = 0, 1

MODEL_ROOT = os.environ.get('MODEL_ROOT', '/path/to/checkpoint')

TEXT = (
    'The following is a short technical note about memory systems. '
    'A paged attention cache stores the keys and values of every token in '
    'fixed size pages, so a long conversation does not need one contiguous '
    'buffer. When a request finishes its prefill, the cache holds every '
    'page it will later read, and the decoder only appends. Because the '
    'pages are addressed through a table, the same request can be served '
    'from a different slot, or even a different machine, as long as the '
    'table and the pages travel together. This is what makes a prefill '
    'node and a decode node separable: the state of one request is a '
    'closed object. '
)


def prompt():
    """Real prose: a row carrying a flat distribution proves little."""
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(MODEL_ROOT + '/tokenizer.json')
    ids = tok.encode(TEXT * 8).ids
    if len(ids) < PROMPT_LEN:
        raise RuntimeError('prompt text too short: %d tokens' % len(ids))
    return ids[:PROMPT_LEN]


def main():
    eng = worker.bootstrap()
    world, grank = dist.get_world_size(), dist.get_rank()
    if world != 2*worker.RANKS_PER_NODE:
        raise RuntimeError('this rehearsal wants two whole hosts, saw %d ranks'
                           % world)
    host = grank//worker.RANKS_PER_NODE
    # The two hosts' leaders compare receipts on the CPU side; a new group is
    # a collective, so every rank enters it, member or not.
    leaders = dist.new_group([0, worker.RANKS_PER_NODE], backend='gloo')
    with worker.worker_scope([eng, eng.ctrl], 'PD', close=True):
        with torch.inference_mode():
            if eng.rank:
                while eng.command() is not False:
                    pass
                return
            if host == SENDER_HOST:
                toks = prompt()
                row = eng.command(worker.OP_OPEN, len(toks), (RID,), 0,
                                  tokens=toks)
                print('OPENED slot %d first %d' % (row.slot, row.first),
                      flush=True)
                for _ in range(WARM_STEPS):
                    eng.command(worker.OP_STEP, ids=[RID])
                start = time.perf_counter()
                sent = eng.command(worker.OP_SEND, RECEIVER_HOST, ids=[RID])
                seconds = time.perf_counter() - start
                print('SENT %d tensor bytes (+%d skeleton) to rank %d in '
                      '%.3fs, %.2f GB/s per rank, %d leaves'
                      % (sent['tensor_bytes'], sent['skeleton_bytes'],
                         sent['peer'], seconds,
                         sent['tensor_bytes']/seconds/1e9, len(sent['marks'])),
                      flush=True)
                marks = [sent['marks']]
            else:
                start = time.perf_counter()
                got = eng.command(worker.OP_RECV, SENDER_HOST)
                seconds = time.perf_counter() - start
                print('RECEIVED into slot %d at pos %d from rank %d, waited '
                      '%.3fs, %d leaves'
                      % (got['slot'], got['pos'], got['peer'], seconds,
                         len(got['marks'])), flush=True)
                marks = [None]
            dist.broadcast_object_list(marks, src=0, group=leaders)
            if host == RECEIVER_HOST:
                mine, theirs = got['marks'], marks[0]
                if len(mine) != len(theirs):
                    raise AssertionError('leaf counts differ: %d vs %d'
                                         % (len(theirs), len(mine)))
                bad = [i for i, (a, b) in enumerate(zip(theirs, mine)) if a != b]
                if bad:
                    raise AssertionError('leaves corrupted in transit: %s'
                                         % bad[:20])
                print('HANDOFF_LOSSLESS %d leaves identical, installed in '
                      'slot %d' % (len(mine), got['slot']), flush=True)
            eng.command(worker.OP_STOP)


if __name__ == '__main__':
    main()
