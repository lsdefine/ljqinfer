"""Cluster membership: who is up, what role each one plays, how loaded.

This module is the *membership* half of the control plane and nothing else.
It answers "which hosts exist right now" -- a fact that changes only when a
machine is started or lost, so it is cheap to hold in one place and serve to
everyone.  It deliberately does **not** answer "which decoder has room for
this particular row": that is capacity, it changes with every request, and
the only parties who can know it accurately are the two ends of a hand-off.
Keeping the slow fact here and the fast fact there is what stops this file
from growing into a scheduler.

Nothing in here imports torch, touches a device or opens a socket, which is
why the whole of it can be exercised against invented nodes on a laptop --
the one way to gain confidence in many-P-many-D while only two machines
exist.  There is no special case for a single node anywhere: a lone decoder
is a list of length one travelling the same path a list of five would.
"""

import threading
import time

# A node is forgotten this long after its last word.  The figure is generous
# on purpose: a decoder that misses a beat under load is busy, not dead, and
# the cost of wrongly dropping one (a live row loses its destination) far
# exceeds the cost of briefly offering work to a host that has gone.  An
# edge router must be twitchy because it answers to strangers; inside one
# engine we would rather be slow to give up on our own machines.
NODE_TTL = 15.0

ROLES = ('prefill', 'decode')


class Registry:
    """A table of live nodes, keyed by node id.

    ``clock`` is injected so that expiry can be tested without sleeping.
    """

    def __init__(self, ttl=NODE_TTL, clock=time.monotonic):
        self._nodes = {}
        self._lock = threading.Lock()
        self._ttl = float(ttl)
        self._clock = clock

    # -- writes ----------------------------------------------------------
    def register(self, node_id, role, addr, slots=0):
        """Admit a node, or update what we know of one.

        Idempotent: a node that restarts and registers again simply
        overwrites its own row, so recovery needs no de-registration and no
        operator step.  Re-registering is also how a node corrects its own
        address or capacity after a config change.
        """
        if role not in ROLES:
            raise ValueError('unknown role %r' % (role,))
        if not node_id or not addr:
            raise ValueError('a node needs an id and an address')
        slots = int(slots)
        if slots < 0:
            raise ValueError('slots cannot be negative')
        with self._lock:
            self._nodes[node_id] = dict(
                id=node_id, role=role, addr=addr,
                slots=slots, free=slots, seen=self._clock())
            return dict(self._nodes[node_id])

    def beat(self, node_id, free=None):
        """Refresh a node's liveness, and optionally its free slot count.

        Returns False for a node we do not know, which is the signal for the
        caller to register itself again -- the path a node takes when the
        front end has restarted and lost the table.  That is the whole of
        our recovery story: no persistence, no quorum, just everyone saying
        who they are every couple of seconds.
        """
        with self._lock:
            node = self._nodes.get(node_id)
            if node is None:
                return False
            node['seen'] = self._clock()
            if free is not None:
                free = int(free)
                # Trust but bound: a node reporting nonsense should not be
                # able to starve or flood its peers.
                node['free'] = max(0, min(free, node['slots']))
            return True

    def drop(self, node_id):
        """Forget a node that said goodbye, so its work moves at once."""
        with self._lock:
            return self._nodes.pop(node_id, None) is not None

    # -- reads -----------------------------------------------------------
    def live(self, role=None):
        """Every node still inside its time-to-live, emptiest first.

        Expiry is evaluated on read rather than by a sweeper thread: there
        is no background timer to own, stop or test, and a stale row costs
        nothing until somebody asks.
        """
        now = self._clock()
        with self._lock:
            alive = [dict(n) for n in self._nodes.values()
                     if now - n['seen'] <= self._ttl]
        if role is not None:
            alive = [n for n in alive if n['role'] == role]
        # Most free capacity first, id as tie-break so the order is stable
        # and tests are not at the mercy of dict insertion order.
        alive.sort(key=lambda n: (-n['free'], n['id']))
        return alive

    def prefill_target(self):
        """The prefill node that should take the next request, or None.

        This takes the emptiest rather than the first, so adding a second P
        spreads load without further thought.  With one P it always returns
        that P -- by the same line of code, not by a shortcut around it.
        """
        hosts = self.live('prefill')
        return hosts[0] if hosts else None

    def decode_targets(self):
        """Every live decoder, emptiest first, for a prefill node to try.

        A *list* is handed out rather than a choice.  The front end knows
        who exists, but its view of free slots is a couple of seconds old
        and a decoder's slots are contended by every P at once; so the final
        decision belongs to the hand-off itself, which learns the truth from
        the accept or refusal it gets back.  Ordering the list is advice
        that saves a wasted probe, not an allocation.
        """
        return [dict(addr=n['addr'], id=n['id'], free=n['free'],
                     slots=n['slots']) for n in self.live('decode')]

    def snapshot(self):
        """Everything we hold, for an operator or a dashboard to read."""
        return dict(ttl=self._ttl, now=self._clock(),
                    nodes=self.live(),
                    roles={role: len(self.live(role)) for role in ROLES})
