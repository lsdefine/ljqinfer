"""Single-node TP16 command headers. Ordered tensor payloads stay on Gloo."""
import ctypes as C
import errno
import mmap
import os
from contextlib import contextmanager
from tempfile import TemporaryFile

from ops.native_lib import library


@contextmanager
def command_channel(store, rank, world):
    """The publisher owns one anonymous page until STOP or group teardown."""
    if world != 16 or rank not in range(world):
        raise ValueError('command channel requires TP16')
    transfer = library('libc588_host.so').command_header
    transfer.argtypes = (C.c_void_p, C.c_int, C.c_uint32, C.c_void_p, C.c_size_t)
    transfer.restype = C.c_int
    with (TemporaryFile(dir='/dev/shm') if rank == 0 else open(store.get('commands'), 'r+b')) as page:
        if rank == 0:
            page.truncate(mmap.PAGESIZE)
            store.set('commands', f'/proc/{os.getpid()}/fd/{page.fileno()}')
        with mmap.mmap(page.fileno(), mmap.PAGESIZE) as mapping:
            address = C.addressof(C.c_char.from_buffer(mapping))
            ticket = 0

            def exchange(header):
                nonlocal ticket
                if mapping.closed:
                    raise RuntimeError('command channel closed')
                if header.device.type != "cpu" or not header.is_contiguous():
                    raise ValueError("expected contiguous host header")
                ticket += 1
                disconnected = False
                while True:
                    error = transfer(address, rank, ticket, header.data_ptr(), header.nbytes)
                    if not error:
                        return
                    if error != errno.ETIMEDOUT or rank == 0:
                        raise OSError(error, 'command header exchange failed')
                    # Idle followers have no deadline. A final STOP may arrive
                    # between timeout and close, so drain once after disconnect.
                    if disconnected:
                        raise ConnectionError('command publisher exited')
                    try:
                        disconnected = not os.path.samefile(page.name, page.fileno())
                    except FileNotFoundError:
                        disconnected = True

            yield exchange
