"""Prove a closure can move between two independent engines without a shared world.

Each host runs this as a plain process: no torchrun, no torch.distributed, no
rendezvous.  Rank 0 mints a 4108-byte root info, the caller ships it out of band,
and both sides build a two-rank HCCL communicator from it.  Then one side sends
device memory straight to the other and the receiver checks the bytes.
"""

import ctypes
import hashlib
import sys
import time

import torch
import torch_npu  # noqa: F401  (registers the npu device)

ROOT_INFO_BYTES = 4108
HCCL_DATA_TYPE_FP16 = 3


class RootInfo(ctypes.Structure):
    _fields_ = [('internal', ctypes.c_char * ROOT_INFO_BYTES)]


def load():
    lib = ctypes.CDLL('libhccl.so')
    lib.HcclGetRootInfo.argtypes = [ctypes.POINTER(RootInfo)]
    lib.HcclCommInitRootInfo.argtypes = [ctypes.c_uint32, ctypes.POINTER(RootInfo),
                                         ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p)]
    for fn in (lib.HcclSend, lib.HcclRecv):
        fn.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int,
                       ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p]
    return lib


def check(name, code):
    if code != 0:
        raise RuntimeError('%s failed: HcclResult=%d' % (name, code))


def main():
    rank = int(sys.argv[1])
    path = sys.argv[2]
    megabytes = int(sys.argv[3]) if len(sys.argv) > 3 else 256
    rounds = int(sys.argv[4]) if len(sys.argv) > 4 else 5

    lib = load()
    torch.npu.set_device(0)
    print('rank %d device ready' % rank, flush=True)

    info = RootInfo()
    if rank == 0:
        check('HcclGetRootInfo', lib.HcclGetRootInfo(ctypes.byref(info)))
        # The struct is a fixed 4108-byte blob, not a C string: reading the
        # c_char array as an attribute would stop at the first NUL byte and
        # ship only the leading address text.
        blob = ctypes.string_at(ctypes.addressof(info), ROOT_INFO_BYTES)
        with open(path, 'wb') as fh:
            fh.write(blob)
        print('ROOT_INFO_WRITTEN %s' % path, flush=True)
    else:
        with open(path, 'rb') as fh:
            blob = fh.read()
        if len(blob) != ROOT_INFO_BYTES:
            raise RuntimeError('root info is %d bytes, expected %d'
                               % (len(blob), ROOT_INFO_BYTES))
        ctypes.memmove(ctypes.addressof(info), blob, ROOT_INFO_BYTES)

    comm = ctypes.c_void_p()
    start = time.time()
    check('HcclCommInitRootInfo',
          lib.HcclCommInitRootInfo(2, ctypes.byref(info), rank, ctypes.byref(comm)))
    print('COMM_READY rank=%d init_s=%.3f' % (rank, time.time() - start), flush=True)

    count = megabytes * 1024 * 1024 // 2          # fp16 elements
    if rank == 0:
        payload = (torch.arange(count, dtype=torch.float32) % 977.0).to(
            torch.float16).npu()
    else:
        payload = torch.zeros(count, dtype=torch.float16, device='npu')
    torch.npu.synchronize()

    stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
    ptr = ctypes.c_void_p(payload.data_ptr())
    peer = 1 - rank
    times = []
    for i in range(rounds):
        torch.npu.synchronize()
        t0 = time.time()
        if rank == 0:
            check('HcclSend', lib.HcclSend(ptr, count, HCCL_DATA_TYPE_FP16, peer,
                                           comm, stream))
        else:
            check('HcclRecv', lib.HcclRecv(ptr, count, HCCL_DATA_TYPE_FP16, peer,
                                           comm, stream))
        torch.npu.synchronize()
        times.append(time.time() - t0)
        print('round %d %.4fs %.2f GB/s' % (i, times[-1],
                                            megabytes / 1024.0 / times[-1]), flush=True)

    host = payload.cpu()
    digest = hashlib.md5(host.numpy().tobytes()).hexdigest()
    expect = hashlib.md5((torch.arange(count, dtype=torch.float32) % 977.0).to(
        torch.float16).numpy().tobytes()).hexdigest()
    best = min(times)
    print('RESULT rank=%d mb=%d md5=%s match=%s best_s=%.4f best_GBps=%.2f'
          % (rank, megabytes, digest, digest == expect, best,
             megabytes / 1024.0 / best), flush=True)


if __name__ == '__main__':
    main()
