"""Out-of-band HCCL pairs: one two-rank communicator per P/D rank couple.

The shared torch world is what makes a hand-off move in lock step: every
collective wants all sixteen ranks to arrive, so a closure ends up waiting for
peers that are still inside a decode step.  A pair domain drops that coupling.
One side mints a 4108-byte root info, the caller ships it over the control
link, and both ends build a private communicator that only those two ranks
know about.  Sends on it answer to nobody else.

The surface is deliberately the slice of torch.distributed that transfer.py
already speaks -- send(tensor, dst) and recv(tensor, src) -- so the closure
layer keeps working against a backend it cannot tell apart.
"""

import base64
import ctypes

import torch
import torch_npu  # noqa: F401  (registers the npu device)

ROOT_INFO_BYTES = 4108
HCCL_DATA_TYPE_INT8 = 0
PAIR_RANKS = 2
SENDER_RANK, RECEIVER_RANK = 0, 1


class RootInfo(ctypes.Structure):
    _fields_ = [('internal', ctypes.c_char * ROOT_INFO_BYTES)]


_LIB = None


def library():
    """Bind libhccl once per process; the argtypes are what keep ctypes honest."""
    global _LIB
    if _LIB is not None:
        return _LIB
    lib = ctypes.CDLL('libhccl.so')
    lib.HcclGetRootInfo.argtypes = [ctypes.POINTER(RootInfo)]
    lib.HcclCommInitRootInfo.argtypes = [ctypes.c_uint32, ctypes.POINTER(RootInfo),
                                         ctypes.c_uint32,
                                         ctypes.POINTER(ctypes.c_void_p)]
    for fn in (lib.HcclSend, lib.HcclRecv):
        fn.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int,
                       ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p]
    lib.HcclCommDestroy.argtypes = [ctypes.c_void_p]
    _LIB = lib
    return lib


def check(name, code):
    if code != 0:
        raise RuntimeError('%s failed: HcclResult=%d' % (name, code))


def mint_root_info():
    """Called by the sending side; the bytes travel out of band as an opaque blob."""
    info = RootInfo()
    check('HcclGetRootInfo', library().HcclGetRootInfo(ctypes.byref(info)))
    # A fixed-width struct, not a C string: reading .internal as an attribute
    # stops at the first NUL and would ship only the leading address text.
    return ctypes.string_at(ctypes.addressof(info), ROOT_INFO_BYTES)


class OobPair:
    """A private two-rank HCCL domain plus the stream its traffic rides on.

    The stream matters as much as the communicator.  Traffic parked on the
    compute stream still queues behind the model, so the pair owns a stream of
    its own and a hand-off can overlap a decode step instead of interrupting it.
    """

    def __init__(self, blob, rank):
        if len(blob) != ROOT_INFO_BYTES:
            raise ValueError('root info is %d bytes, expected %d'
                             % (len(blob), ROOT_INFO_BYTES))
        if rank not in (SENDER_RANK, RECEIVER_RANK):
            raise ValueError('a pair domain holds two ranks, not rank %d' % rank)
        info = RootInfo()
        ctypes.memmove(ctypes.addressof(info), blob, ROOT_INFO_BYTES)
        comm = ctypes.c_void_p()
        lib = library()
        check('HcclCommInitRootInfo',
              lib.HcclCommInitRootInfo(PAIR_RANKS, ctypes.byref(info), rank,
                                       ctypes.byref(comm)))
        self.lib, self.comm, self.rank = lib, comm, rank
        self.peer = RECEIVER_RANK if rank == SENDER_RANK else SENDER_RANK
        self.stream = torch.npu.Stream()

    def _move(self, fn, name, tensor):
        """Bytes, not elements: INT8 carries any dtype the closure happens to hold."""
        if not tensor.is_contiguous():
            raise ValueError('a pair domain moves contiguous memory only')
        count = tensor.numel() * tensor.element_size()
        ptr = ctypes.c_void_p(tensor.data_ptr())
        handle = ctypes.c_void_p(self.stream.npu_stream)
        check(name, fn(ptr, count, HCCL_DATA_TYPE_INT8, self.peer,
                       self.comm, handle))
        return count

    def send(self, tensor, dst=None, group=None):
        """Signature mirrors dist.send; dst and group are ignored, the pair knows.

        Blocking like its namesake: the call returns once the bytes have left,
        so a caller may reuse the buffer and -- the reason this matters -- may
        read a received header on the default stream without racing ours.
        """
        count = self._move(self.lib.HcclSend, 'HcclSend', tensor)
        self.stream.synchronize()
        return count

    def recv(self, tensor, src=None, group=None):
        count = self._move(self.lib.HcclRecv, 'HcclRecv', tensor)
        self.stream.synchronize()
        return count

    def post_send(self, tensor, dst=None, group=None):
        """Enqueue a send and return before it lands.

        The blocking pair above is this call followed by drain(), and the
        split is the point: a hand-off may be posted from a thread that has
        a decode step to run next.  The caller owns one duty in exchange --
        the tensor must stay alive until the fence it was posted under has
        fired, because the fabric reads that memory on its own schedule.
        """
        return self._move(self.lib.HcclSend, 'HcclSend', tensor)

    def post_recv(self, tensor, src=None, group=None):
        """Enqueue a receive and return; the buffer fills on our stream."""
        return self._move(self.lib.HcclRecv, 'HcclRecv', tensor)

    def fence(self):
        """A marker for all traffic posted so far.

        Asking the marker whether it has fired is how a caller learns that
        posted bytes have landed without blocking on the stream itself.
        """
        event = torch.npu.Event()
        event.record(self.stream)
        return event

    def drain(self):
        """Block until the queued traffic has actually landed."""
        self.stream.synchronize()

    def close(self):
        if self.comm is not None:
            self.lib.HcclCommDestroy(self.comm)
            self.comm = None


WARM_BYTES = 1 << 20
ROOT_INFO_KIND = 'oob_root_info'


class OobFleet:
    """One pair domain per rank couple, built once while the engine starts.

    Building a domain costs seconds and the first transfer on it pays another
    link set-up, so neither can happen on the path of a live request.  The
    fleet does both up front: every P rank mints a root info, one gather over
    the start-up bridge hands each blob to the D rank that will face it, and
    each couple then warms its link with a throwaway block.

    The bridge is used for this one gather only.  Once the domains stand, a
    hand-off no longer touches the shared world -- which is the whole point.
    """

    def __init__(self, ctrl, link, lane, lanes, sender):
        self.lanes, self.sender, self.lane = lanes, sender, lane
        self.ctrl, self.link, self.pair = ctrl, link, None
        self.attach()

    def collect(self):
        """Take the peer's fresh root info off the control link (lane 0).

        Kept apart from `attach` so the driver can fail here -- a peer that
        never came back -- without having dragged its followers into a
        half-finished collective.
        """
        msg = self.link.recv()
        if msg.get('kind') != ROOT_INFO_KIND:
            raise RuntimeError('expected %r on the control link, got %r'
                               % (ROOT_INFO_KIND, msg.get('kind')))
        return [base64.b64decode(s) for s in msg['blobs']]

    def rebuild(self, blobs=None):
        """Stand the domains up again against a peer that is a new process.

        A restarted peer mints new root infos, so the comm we hold is bound
        to a process that no longer exists: it cannot be mended, only
        replaced.  Every rank must run this together, which is why it rides
        an opcode rather than happening behind the driver's back.
        """
        if self.pair is not None:
            try:
                self.pair.close()
            except Exception as dead:
                print('[oob] discarding the old pair: %r' % (dead,), flush=True)
            self.pair = None
        self.attach(blobs)

    def attach(self, blobs=None):
        import torch.distributed as dist
        ctrl, link = self.ctrl, self.link
        lane, lanes, sender = self.lane, self.lanes, self.sender
        # The blobs travel the way the hosts are actually wired: every P rank
        # publishes to its own host group, that host's driver carries the whole
        # set across the control socket, and the D driver hands it down to its
        # followers.  The socket is what keeps the hosts in separate worlds --
        # no collective spans them, so a root info could not travel as one.
        if sender:
            bag = [None] * lanes
            dist.all_gather_object(bag, mint_root_info(), group=ctrl)
            if lane == 0:
                link.send({'kind': ROOT_INFO_KIND,
                           'blobs': [base64.b64encode(b).decode() for b in bag]})
        else:
            box = [None]
            if lane == 0:
                # Already in hand when a rebuild collected it up front.
                box[0] = blobs if blobs is not None else self.collect()
            # Rank zero of this node is the driver that holds the socket; the
            # source is local now, because the world stops at this host.
            dist.broadcast_object_list(box, src=0, group=ctrl)
            bag = box[0]
        mine = bag[lane] if bag else None
        if mine is None:
            raise RuntimeError('lane %d never received a root info' % lane)
        self.pair = OobPair(mine, SENDER_RANK if sender else RECEIVER_RANK)
        self.warm()

    def warm(self):
        """Pay the first-transfer link set-up now, not on a real closure."""
        block = torch.empty(WARM_BYTES, dtype=torch.uint8, device='npu')
        if self.sender:
            block.fill_(1)
            self.pair.send(block)
        else:
            self.pair.recv(block)
        self.pair.drain()

    def backend(self):
        """What the closure layer talks to; shaped like torch.distributed."""
        return self.pair

    def close(self):
        self.pair.close()
