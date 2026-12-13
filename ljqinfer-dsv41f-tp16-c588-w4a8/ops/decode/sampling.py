"""Full-vocabulary p=.95: world-sized row-sharded AllToAll, fused C588 sampler, AllGather.

Persistent graph buffers; bias precedes temperature and truncation.
Temperature zero retains lowest-ID argmax ties. RNG mixes global row index and seed so
results are bit-for-bit identical to full-batch sampling with sharded MCCL/compute/HBM.
"""
import ctypes as C
import torch

from ops.native_lib import library

_FN = None


def _sampler_fn():
    global _FN
    if _FN is None:
        lib = library("libdecode_sample.so")
        fn = lib.dec_topp_sample
        fn.argtypes = [C.c_void_p] * 4 + [C.c_int, C.c_void_p, C.c_void_p] + [C.c_int] * 5
        fn.restype = C.c_int
        _FN = fn
    return _FN


class TopPSampler:
    def __init__(self, batch, alloc, parallel, temperature, seed, bias, output):
        self.batch, self.parallel = int(batch), parallel
        self.temperature, self.seed, self.bias, self.output = temperature, seed, bias, output
        self.rows = r = 6 * self.batch
        self.vocab = n = 129280
        self.world = world = parallel.world
        if world not in (8, 16) or n % world:
            raise ValueError("unsupported vocabulary partition")
        self.width = width = n // world
        self.shard = sh = (r + world - 1) // world
        self.padded = sh * world
        self.row_offset = parallel.rank * sh
        a = alloc
        self.send_buf = None if self.padded == r else a((self.padded, width), torch.float32)
        if self.send_buf is not None:
            self.send_buf.zero_()
        self.recv = a((world, sh, width), torch.float32)
        # Tiny [sh, world, 4] float32 reduction workspace (~256B for B=1, ~1.5KB for B=16);
        # eliminates ~100MB/die of sorting/cdf HBM buffers.
        self.work = a((sh, world, 4), torch.float32)
        self.local_out = a((sh,), torch.int64)
        self.gathered_out = output.view(-1) if self.padded == r else a((self.padded,), torch.int64)
        self._fn = _sampler_fn()
        self._seed_is_i64 = 1 if seed.dtype == torch.int64 else 0

    def sample(self, local_logits):
        if self.parallel.rank == 128822 // self.width:
            local_logits[:, 128822 % self.width].add_(self.bias.reshape(-1))
        if self.send_buf is None:
            send = local_logits
        else:
            self.send_buf[:self.rows].copy_(local_logits)
            send = self.send_buf
        self.parallel.all_to_all(send, out=self.recv)
        st = torch.cuda.current_stream().cuda_stream
        rc = self._fn(
            st,
            self.recv.data_ptr(),
            self.temperature.data_ptr(),
            self.seed.data_ptr(),
            self._seed_is_i64,
            self.work.data_ptr(),
            self.local_out.data_ptr(),
            self.world,
            self.shard,
            self.width,
            self.rows,
            self.parallel.rank,
        )
        if rc:
            raise RuntimeError(f"dec_topp_sample failed rc={rc}")
        self.parallel.logits(self.local_out, out=self.gathered_out)
        if self.padded != self.rows:
            self.output.view(-1).copy_(self.gathered_out[:self.rows])
        return self.output
