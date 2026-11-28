"""The thread that tells the front end this node exists, and how full it is.

Liveness and the free-slot count must reach the front end a few times a
second, but the loop that knows those numbers is the loop that drives the
device: a blocking HTTP call inside it would surface directly as decode
latency.  So the engine loop only ever does a single integer store --
``beacon.update(free)`` -- and this thread does all the talking.

Solo mode never constructs a Beacon, so the single-machine path keeps not
knowing that a front end exists.
"""
import json
import os
import socket
import threading
import urllib.error
import urllib.request

PERIOD = 2.0            # several beats inside the registry's 15s window
TIMEOUT = 3.0


def http_post(url, body, timeout=TIMEOUT):
    """Minimal POST so this module needs nothing but the standard library."""
    data = json.dumps(body).encode()
    req = urllib.request.Request(
        url, data=data, headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read() or b'{}')


class Beacon:
    """Announce this node to the front end, then keep saying how full it is.

    The front end is treated as advice, not as authority: if it is down the
    beacon keeps retrying quietly and the node carries on serving whatever
    peers it already knows.  That is the looser failure posture the engine is
    allowed -- a lost front end must not stop decoding.
    """

    def __init__(self, front, node_id, role, addr, slots,
                 period=PERIOD, poster=http_post):
        self.front = front.rstrip('/')
        self.id = node_id
        self.role = role
        self.addr = addr
        self.slots = int(slots)
        self.period = period
        self._post = poster
        self._free = int(slots)
        self._stop = threading.Event()
        self._thread = None
        self._registered = False
        self._complained = False

    # -- called from the engine loop: one store, no lock, never blocks ----
    def update(self, free):
        self._free = int(free)

    def start(self):
        if self._thread is not None:
            return self
        self._thread = threading.Thread(
            target=self._run, name='beacon-%s' % self.id, daemon=True)
        self._thread.start()
        return self

    def stop(self, timeout=TIMEOUT):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout)
        return self

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()
        return False

    # -- the talking half ------------------------------------------------
    def _announce(self):
        reply = self._post('%s/register' % self.front,
                           {'id': self.id, 'role': self.role,
                            'addr': self.addr, 'slots': self.slots,
                            'free': self._free})
        self._registered = True
        return reply

    def _beat(self):
        return self._post('%s/beat' % self.front,
                          {'id': self.id, 'free': self._free})

    def _note(self, exc):
        # One line when contact breaks, one when it returns: a front end
        # bouncing for an hour must not drown the decode log.
        if not self._complained:
            print('[beacon] front end unreachable: %r' % (exc,), flush=True)
            self._complained = True

    def _run(self):
        while not self._stop.is_set():
            try:
                if not self._registered:
                    self._announce()
                else:
                    reply = self._beat()
                    # Unknown to the front end means it restarted; the node
                    # re-announces itself rather than waiting for an operator.
                    if not reply.get('ok'):
                        self._announce()
                if self._complained:
                    print('[beacon] front end back', flush=True)
                    self._complained = False
            except Exception as exc:
                self._note(exc)
                self._registered = False
            self._stop.wait(self.period)
        try:                                    # a clean exit, best effort
            self._post('%s/unregister' % self.front, {'id': self.id})
        except Exception:
            pass

    @property
    def registered(self):
        return self._registered


class _Quiet:
    """Stand-in for a node that has no front end: every call does nothing.

    Handing this to the decode loop means the loop needs no ``if beacon`` --
    solo mode simply reports its free slots into a void, which costs one
    method call per iteration and keeps the single-machine path branch-free.
    """

    registered = False

    def update(self, free):
        pass

    def start(self):
        return self

    def stop(self, timeout=None):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def beacon_for(role, slots, front=None, addr=None, node_id=None, env=None):
    """Build a beacon from the environment, or a no-op when none is set.

    A node joins the cluster only because ``PD_FRONT_URL`` says where the
    notice board is.  Without it -- solo, or a hand-started pair -- this
    returns the quiet stand-in and nothing reaches the network.
    """
    env = os.environ if env is None else env
    # The caller derives these from the cluster file; the environment may
    # still override, which is how one tests a node against another front end.
    front = (env.get('PD_FRONT_URL') or front or '').strip().rstrip('/')
    if not front:
        return _Quiet()
    node_id = (env.get('PD_NODE_ID') or node_id or '').strip() \
        or socket.gethostname()
    addr = (env.get('PD_NODE_ADDR') or addr or '').strip()
    if not addr:
        port = (env.get('PD_CONTROL_PORT') or '29681').strip()
        addr = '%s:%s' % (socket.gethostname(), port)
    return Beacon(front, node_id, role, addr, int(slots))


QuietBeacon = _Quiet      # the name the engine imports
