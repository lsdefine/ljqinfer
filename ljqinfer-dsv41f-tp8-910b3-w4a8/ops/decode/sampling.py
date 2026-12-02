"""Full-vocabulary p=.95: 8-rank row-sharded AllToAll sort, inverse CDF, AllGather.

Persistent graph buffers; bias precedes temperature and truncation.
Temperature zero retains lowest-ID argmax ties. RNG mixes global row index and seed so
results are bit-for-bit identical to full-batch sampling with 8x lower HCCL/compute/HBM.
"""
import ctypes as C
from pathlib import Path
import torch

_LIBRARY = None


class TopPSampler:
    def __init__(self, batch, alloc, parallel, temperature, seed, bias, output):
        self.batch, self.parallel = int(batch), parallel
        self.temperature, self.seed, self.bias, self.output = temperature, seed, bias, output
        self.rows = r = 6 * self.batch
        self.vocab = n = 129280
        self.shard = sh = (r + 7) // 8
        self.padded = sh * 8
        self.row_offset = parallel.rank * sh
        a = alloc
        self.send_buf = None if self.padded == r else a((self.padded, 16160), torch.float32)
        if self.send_buf is not None:
            self.send_buf.zero_()
        self.recv = a((8, sh, 16160), torch.float32)
        self.logits = a((sh, n), torch.float32)
        self.values = a((sh, n), torch.float32)
        self.ids = a((sh, n), torch.int64)
        self.probs = a((sh, n), torch.float32)
        self.cdf = a((sh, n), torch.float32)
        self.safe_temp = a((self.batch,), torch.float32)
        self.row_batch_idx = a((sh,), torch.int64)
        idx = [min((self.row_offset + lr) // 6, self.batch - 1) for lr in range(sh)]
        self.row_batch_idx.copy_(torch.tensor(idx, dtype=torch.int64))
        self.row_temp = a((sh, 1), torch.float32)
        self.local_greedy = a((sh,), torch.int64)
        self.local_out = a((sh,), torch.int64)
        self.gathered_out = output.view(-1) if self.padded == r else a((self.padded,), torch.int64)
        global _LIBRARY
        if _LIBRARY is None:
            _LIBRARY = C.CDLL(str(Path(__file__).with_name('libdecode_sampling.so')))
        self.library = _LIBRARY
        self.finish = self.library.dec_top_p_finish_shard
        self.finish.restype = C.c_int
        self.finish.argtypes = [C.c_void_p] * 7 + [C.c_uint32] * 4

    def sample(self, local_logits):
        if self.parallel.rank == 7:
            local_logits[:, 128822 - 7 * 16160].add_(self.bias.reshape(-1))
        if self.send_buf is None:
            send = local_logits
        else:
            self.send_buf[:self.rows].copy_(local_logits)
            send = self.send_buf
        self.parallel.all_to_all(send, out=self.recv)
        self.logits.view(self.shard, 8, 16160).copy_(self.recv.permute(1, 0, 2))
        torch.argmax(self.logits, dim=-1, out=self.local_greedy)
        torch.clamp(self.temperature, min=1e-5, out=self.safe_temp)
        torch.index_select(self.safe_temp, 0, self.row_batch_idx, out=self.row_temp.view(-1))
        self.logits.div_(self.row_temp)
        torch.sort(self.logits, dim=-1, descending=False, stable=True, out=(self.values, self.ids))
        torch.softmax(self.values, dim=-1, out=self.probs)
        torch.cumsum(self.probs, dim=-1, out=self.cdf)
        stream = torch.npu.current_stream(self.logits.device).npu_stream
        rc = self.finish(stream, self.cdf.data_ptr(), self.ids.data_ptr(),
                         self.temperature.data_ptr(), self.seed.data_ptr(),
                         self.local_out.data_ptr(), self.local_greedy.data_ptr(),
                         self.shard, self.row_offset, self.rows, self.vocab)
        if rc != 0:
            raise RuntimeError(f'dec_top_p_finish_shard returned {rc}')
        self.parallel.logits(self.local_out, out=self.gathered_out)
        if self.padded != self.rows:
            self.output.view(-1).copy_(self.gathered_out[:self.rows])
        return self.output
