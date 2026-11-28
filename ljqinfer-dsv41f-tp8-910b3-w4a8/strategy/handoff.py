"""Prefill/decode disaggregation: the control plane that sits beside the closure.

``transfer`` moves closure tensors between two devices and knows nothing about
requests.  This module moves the *decision* to decode elsewhere and knows
nothing about what a closure contains: it carries the few CPU scalars that a
row is made of, and lets the two engines do everything else exactly as they do
alone.  The decode host runs the ordinary continuous-batching loop over rows
that arrived through ADOPT, so B8, dynamic batching and the Lane accounting are
reused verbatim -- the only new thing on that side is where a row came from and
where its events go.

Both halves are driven by one rank per host (the host's rank zero), the same
single-owner rule the local driver follows: device work never has two owners.
"""

import json
import os
import queue
import struct
import socket
import time
import urllib.request

HANDOFF_NODE = 1        # the host that decodes when the stack spans two hosts
POLL_SECONDS = 0.0005   # idle wait while remote rows are outstanding
HANDOFF_SECONDS = 2.0   # bounded wait for READY before prefilling the next row
# Closures in flight at once.  HCCL point-to-point has no tag: a comm pairs
# sends and receives in issue order, so two overlapping closures would read
# each other's bytes.  Depth one is a protocol requirement, not a tuning knob.
FABRIC_DEPTH = 1


class Link:
    """Request-sized control messages between the two hosts' rank zeros.

    Message bodies are JSON, because everything here is a handful of scalars or
    one token history; bulk state never travels this way.  A length header
    precedes each body so a receiver can poll without pre-agreeing on sizes.
    Receiving happens in one reader thread doing ordinary blocking receives:
    the driver loops must never block on the peer while they still have local
    work, and a thread gives them that without relying on the completion
    reporting of an asynchronous receive, which does not become visible to a
    polling caller on this fabric.
    """

    def __init__(self, group, peer):
        import threading
        import torch.distributed as dist
        self.group, self.peer = group, peer
        self.inbox = queue.Queue()
        self.failure = None
        self.route = None   # optional fast path, see _read_forever
        self.sending = threading.Lock()
        self.reader = threading.Thread(target=self._read_forever,
                                       name='bridge', daemon=True)
        self.reader.start()

    def _read_forever(self):
        import torch
        import torch.distributed as dist
        try:
            while True:
                head = torch.zeros(1, dtype=torch.int64)
                dist.recv(head, src=self.peer, group=self.group)
                size = int(head.item())
                if size <= 0:
                    raise RuntimeError('invalid control message header')
                buf = torch.empty(size, dtype=torch.uint8)
                dist.recv(buf, src=self.peer, group=self.group)
                msg = json.loads(bytes(buf.numpy()).decode())
                route = self.route
                if route is None or not route(msg):
                    self.inbox.put(msg)
        except BaseException as exc:          # the peer died or the fabric did
            self.failure = exc
            self.inbox.put(None)

    def send(self, msg):
        import torch
        import torch.distributed as dist
        body = bytearray(json.dumps(msg).encode())
        with self.sending:
            dist.send(torch.tensor([len(body)], dtype=torch.int64),
                      dst=self.peer, group=self.group)
            dist.send(torch.frombuffer(body, dtype=torch.uint8),
                      dst=self.peer, group=self.group)

    def _unwrap(self, msg):
        if msg is None:
            raise LinkLost('control link lost') from self.failure
        return msg

    def recv(self):
        return self._unwrap(self.inbox.get())

    def poll(self):
        try:
            msg = self.inbox.get_nowait()
        except queue.Empty:
            return None
        return self._unwrap(msg)


# The cluster layout: which hosts prefill, which decode, and where the control
# plane listens.  This is deployment, not logic, so it lives in one file that
# every node reads; a node finds itself in it by host name and so needs no
# launch-time rank and no discovery.
CLUSTER_FILE = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), 'config', 'cluster.json')

ROLES = ('solo', 'prefill', 'decode')


def cluster(path=None):
    with open(path or CLUSTER_FILE) as fh:
        plan = json.load(fh)
    for node in plan['nodes']:
        if node['role'] not in ROLES:
            raise ValueError('bad role %r in %s' % (node['role'], CLUSTER_FILE))
    return plan


def hosts_with_role(role, path=None):
    return [n['address'] for n in cluster(path)['nodes'] if n['role'] == role]


def control_port(path=None):
    return int(cluster(path)['control_port'])


def front_url(path=None):
    """Where the notice board lives: on a prefill host, by convention.

    Nothing new to configure -- the file already says which host prefills,
    and that is the host that runs the API front end.
    """
    plan = cluster(path)
    port = int(plan.get('front_port', 8001))
    for node in plan['nodes']:
        if node['role'] == 'prefill':
            return 'http://%s:%d' % (node['address'], port)
    return ''


def my_address(path=None):
    """This host's control endpoint, spelled the way a peer would dial it."""
    plan = cluster(path)
    me = socket.gethostname()
    for node in plan['nodes']:
        if node['hostname'] == me:
            return '%s:%d' % (node['address'], int(plan['control_port']))
    return ''


def decode_peers(path=None, front=None, timeout=1.5):
    """Decode hosts this prefill node may dial, the emptiest one first.

    The notice board is the better answer when it is up: it only lists
    hosts that are actually beating, and it says how busy each one is.
    The config file stays the fallback, so a prefill node still starts
    on its own if the front end is not listening yet -- which is the
    usual case, since the same host starts the front end afterwards.
    """
    url = front_url(path) if front is None else front
    if url:
        try:
            with urllib.request.urlopen(url.rstrip('/') + '/nodes',
                                        timeout=timeout) as answer:
                board = json.loads(answer.read().decode('utf-8'))
            live = [n for n in board.get('nodes', ())
                    if n.get('role') == 'decode' and n.get('addr')]
            live.sort(key=lambda n: -int(n.get('free', 0)))
            hosts = [n['addr'].rsplit(':', 1)[0] for n in live]
            if hosts:
                return hosts
        except Exception:
            pass                      # board down or empty: use the file
    return hosts_with_role('decode', path)


def node_role(argv=None, path=None):
    """Which half of the stack this process is, by host name, not by rank.

    Deriving the role from a global rank is what tied the two hosts into one
    world -- rank 8 could only exist if both launches rendezvoused.  A node
    that reads its own role can start alone and meet its peer later.  An
    explicit --role overrides the file, which is how one host runs the whole
    stack by itself.
    """
    import sys
    argv = sys.argv if argv is None else argv
    if '--role' in argv:
        role = argv[argv.index('--role') + 1]
        if role not in ROLES:
            raise ValueError('role must be one of %r, got %r' % (ROLES, role))
        return role
    me = socket.gethostname()
    for node in cluster(path)['nodes']:
        if node['hostname'] == me:
            return node['role']
    raise RuntimeError('host %r is not listed in %s; add it or pass --role'
                       % (me, CLUSTER_FILE))


class LinkLost(RuntimeError):
    """The control connection ended.  Says nothing about this host's health.

    Worth its own type because the two failures a driver can see want
    opposite answers: a broken engine must stop, while a peer that merely
    went away is worth waiting for.  Telling them apart by message text
    would be guesswork.
    """


class TcpLink:
    """Same contract as Link, over an ordinary socket instead of a process group.

    A process group must be created inside a world every member already joined,
    so a decode node could never join one after the fact.  The control plane is
    a handful of JSON scalars per request, so a plain stream carries it with no
    collective at all, and a node may therefore arrive or leave while the rest
    keep serving.  The bulk path does not come through here.
    """

    def __init__(self, peer=None, port=None, timeout=None):
        port = control_port() if port is None else port
        import threading
        self.inbox = queue.Queue()
        self.failure = None
        self.route = None
        self.sending = threading.Lock()
        self.peer, self.port, self.listener = peer, port, None
        self.sock = self._accept(port, timeout) if peer is None \
            else self._connect(peer, port, timeout)
        # The deadline above belongs to the handshake only.  A control link is
        # idle most of its life, so any timeout left on the socket would make
        # a quiet peer look like a dead one.
        self.sock.settimeout(None)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.reader = threading.Thread(target=self._read_forever,
                                       name='bridge', daemon=True)
        self.reader.start()

    def _accept(self, port, timeout):
        # The listener outlives the connection on purpose.  A prefill host may
        # be restarted -- after a crash, or just to pick up new code -- and if
        # the only listening socket died with the first connection, nothing on
        # this host would ever answer again: the peer would retry forever
        # against a closed port and the only cure would be restarting a
        # perfectly healthy decode host, weights and all.
        if self.listener is None:
            listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind(('0.0.0.0', port))
            listener.listen(1)
            self.listener = listener
        self.listener.settimeout(timeout)
        sock, _ = self.listener.accept()
        return sock

    def reaccept(self, timeout=None):
        """Wait for the peer to connect again, on the same listening port.

        Only meaningful for the accepting side: the connecting side simply
        retries in `_connect`.  Everything the dead connection carried is
        dropped, because the peer that comes back has no memory of it -- it
        will offer its rows again from scratch.
        """
        if self.peer is not None:
            raise RuntimeError('only the accepting side can re-accept')
        try:
            self.sock.close()
        except BaseException:
            pass
        while True:
            try:
                self.inbox.get_nowait()
            except queue.Empty:
                break
        # route is the fast path installed by the owner of this link;
        # the reconnected peer speaks the same protocol, so it still holds.
        self.failure = None
        print('control link: waiting for the peer to come back on port %d'
              % self.port, flush=True)
        self.sock = self._accept(self.port, timeout)
        self.sock.settimeout(None)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        import threading
        self.reader = threading.Thread(target=self._read_forever,
                                       name='bridge', daemon=True)
        self.reader.start()
        print('CONTROL_LINK_UP role=decode (re-accepted)', flush=True)

    @staticmethod
    def _connect(peer, port, timeout):
        # The peer may still be loading weights, so a refused connect is
        # expected for a while and only a lasting one is a failure.
        # No deadline by default: a peer may be launched minutes later, or
        # be reloading weights, and neither is a failure.  Waiting is what a
        # node with no work yet should do, so the launch order stops mattering.
        deadline = float('inf') if timeout is None else time.time() + timeout
        waited = 0.0
        while True:
            try:
                return socket.create_connection((peer, port), timeout=10.0)
            except OSError:
                if time.time() >= deadline:
                    raise
                time.sleep(0.5)
                waited += 0.5
                if waited % 30 < 0.5:
                    print('control link: still waiting for %s:%d (%ds)'
                          % (peer, port, int(waited)), flush=True)

    def _drain(self, want):
        chunks, got = [], 0
        while got < want:
            part = self.sock.recv(want - got)
            if not part:
                raise RuntimeError('control link closed by peer')
            chunks.append(part)
            got += len(part)
        return b''.join(chunks)

    def _read_forever(self):
        try:
            while True:
                size = struct.unpack('!Q', self._drain(8))[0]
                msg = json.loads(self._drain(size).decode())
                route = self.route
                if route is None or not route(msg):
                    self.inbox.put(msg)
        except BaseException as exc:          # the peer died or the link did
            self.failure = exc
            self.inbox.put(None)

    def send(self, msg):
        body = json.dumps(msg).encode()
        with self.sending:
            self.sock.sendall(struct.pack('!Q', len(body)) + body)

    def _unwrap(self, msg):
        if msg is None:
            raise LinkLost('control link lost') from self.failure
        return msg

    def recv(self):
        return self._unwrap(self.inbox.get())

    def poll(self):
        try:
            msg = self.inbox.get_nowait()
        except queue.Empty:
            return None
        return self._unwrap(msg)


def row_meta(eng, lane):
    """Everything about a row that is not in its closure.

    Thinking state travels as state, not as a fresh allowance: a row that
    spent its budget here must not be handed a second one there.
    """
    row, think = eng.rows[lane.rid], eng.rows[lane.rid].thinking
    return {'tokens': row.tokens, 'first': row.first, 'anchor': row.anchor,
            'pages': eng.reservations[lane.rid], 'hit': row.hit,
            'temp_milli': int(round(row.temp*1000)),
            'limit': lane.limit, 'produced': lane.produced,
            'prompt': lane.prompt,
            'thinking': {'budget': think.budget, 'active': think.active,
                         'count': think.count, 'closed': think.closed}}


def drive_prefill(eng, jobs, max_batch, link, node=HANDOFF_NODE):
    """P-side driver: prefill locally, decode nowhere, forward what comes back.

    The request contract is unchanged, because the queue the front end reads is
    still fed by this host's Lane callbacks -- only the tokens now arrive from
    the decode host instead of from a local step.  A row is offered before its
    closure moves: the peer answers when it has batch room, which makes the
    hand-off naturally back-pressured instead of blocking this host's
    collective inside a send nobody is receiving.
    """
    from strategy.decode_worker import (OP_CLOSE, OP_SEND, RequestBusy,
                                        RequestRejected, fail_queued, pickup)
    import threading
    live, boarding, cancelled = {}, [], set()
    # A row stops costing us a slot when the peer takes it, so one that ends
    # before that -- a refusal, a cancel -- is still ours to free.  Freeing
    # touches the device, which only this thread may do, hence the queue.
    handed, orphans = set(), []
    guard = threading.Lock()
    busy = threading.Event()

    def deliver(msg):
        """Push one decoded token to the client queue of its row.

        Returns False if the row is unknown, leaving the complaint to the
        caller.  Safe from either thread: it touches only `live` under the
        guard and a per-request Queue.
        """
        event = msg['event']
        with guard:
            lane = live.get(msg['rid'])
            if lane is not None and event['type'] in ('end', 'error'):
                live.pop(msg['rid'], None)
                cancelled.discard(msg['rid'])
                if msg['rid'] not in handed:
                    orphans.append(msg['rid'])      # refused: still our slot
                handed.discard(msg['rid'])
        if lane is None:
            return False
        if lane.emit:
            lane.emit(event)
        return True

    queued, order = {}, threading.Lock()

    def settle(msg):
        """Account for an event the driver just handled itself."""
        rid = msg.get('rid')
        with order:
            left = queued.get(rid, 0) - 1
            if left > 0:
                queued[rid] = left
            else:
                queued.pop(rid, None)

    def forward(msg):
        """Hand a decoded token to its client from the reader thread.

        A local prefill owns this host's device for as long as it runs, and
        this driver cannot poll the link while it is inside one.  Were the
        forwarding of remote events to wait for the loop to come back around,
        every row already decoding on the peer would pause for the length of
        an unrelated prefill -- the very coupling P/D separation removes.  An
        event only touches the request's own queue, which is a Queue and has
        no single-owner rule, so it is safe to deliver here; READY is not, it
        answers with a collective, so it still goes to the driver.

        What is not safe is overtaking.  Thread safety was never the hard
        part; per-row order is.  An event that went to the inbox is still
        waiting there, and delivering a later one for the same row now would
        put it (or an `end`, which retires the row) ahead of the earlier one
        and strand that one as a stray.  So the fast path is refused per row,
        not per link: a row with nothing queued still flies, which is the
        whole point of being here, and only a row that is already waiting
        keeps waiting.
        """
        if msg.get('kind') != 'event':
            return False      # READY answers with a collective: driver's job
        rid = msg.get('rid')
        with order:
            if not busy.is_set() or queued.get(rid, 0):
                # Idle driver polls promptly, so let it batch them; a row
                # with something already queued must stay in that order.
                queued[rid] = queued.get(rid, 0) + 1
                return False
        return deliver(msg)   # False -> unknown row, driver will complain

    link.route = forward

    def handle(msg):
        """Answer one control message from the peer: the driver's own half.

        Factored out because READY is now answered from two places -- the
        top of the loop, and the bounded wait right after an offer -- and a
        second copy would drift from the first the day either one changes.
        """
        if msg['kind'] == 'event':
            # Not mid-prefill, so the reader left this one to us.
            handled = deliver(msg)
            settle(msg)
            if not handled:
                # The same race the stray branch below forgives: the client
                # went away (or the row errored) while a token for it was
                # still in flight.  Dropping a token nobody awaits costs
                # nothing; raising took the engine down for one dead client.
                print('[pd] stray event for rid=%s' % msg.get('rid'),
                      flush=True)
            return
        with guard:
            lane = live.get(msg['rid'])
        if lane is None:
            # Already finished, refused or errored out from under this
            # message.  Serving the rest matters more than being right
            # about a row nobody is waiting for.
            print('[pd] stray %s for rid=%s'
                  % (msg.get('kind'), msg.get('rid')), flush=True)
            return
        if msg['kind'] != 'ready':
            raise RuntimeError('unknown control message kind')
        # The peer has a slot; both hosts enter the fabric now.  Pushing a
        # long closure takes about as long as prefilling it, so the reader
        # must keep delivering meanwhile.
        busy.set()
        ts = time.perf_counter()
        try:
            receipt = eng.command(OP_SEND, node, (lane.rid,))
        finally:
            busy.clear()
        with guard:
            handed.add(lane.rid)        # the peer owns the slot now
        # Sizing the hand-off needs the bytes next to the seconds: the
        # fabric is shared, so a slow send is only meaningful against how
        # much of a closure actually moved.
        print('[pd] send rid=%d seconds=%.3f bytes=%d skel=%d '
              'wire=%.3f ctrl=%.3f' % (lane.rid, time.perf_counter()-ts,
              receipt.get('tensor_bytes', -1) if receipt else -1,
              receipt.get('skeleton_bytes', -1) if receipt else -1,
              receipt.get('wire_seconds', -1.0) if receipt else -1.0,
              eng.control_seconds),
              flush=True)

    try:
        while True:
            while True:
                msg = link.poll()
                if msg is None:
                    break
                handle(msg)
            while orphans:
                # A row the peer refused: free it here so its pages stop
                # standing between us and the next prefill.
                with guard:
                    rid = orphans.pop()
                eng.command(OP_CLOSE, ids=[rid])
            boarding = boarding or pickup(jobs, max_batch-len(live),
                                          block=not live)
            while boarding and len(live) < max_batch:
                job = boarding[0]
                if job.out.cancel_handle.flag.is_set():
                    # Maintain prefill -> end ordering without allocating a slot.
                    job.out.put({'type': 'prefill', 'metrics': dict(
                        input_tokens=len(job.tokens), prefill_tokens=0,
                        prefill_seconds=0.0, model_prefill_seconds=0.0,
                        queue_wait_seconds=time.perf_counter()-job.submitted_at,
                        chunks=0)})
                    job.out.put({'type': 'end', 'reason': 'cancelled',
                                 'stop_reason': 'cancelled', 'decode_steps': 0,
                                 'accepted_tokens': 0})
                    boarding.pop(0)
                    continue
                try:
                    eng.validate_request(job.tokens, job.max_new, job.temperature)
                except ValueError as exc:
                    job.out.put({'type': 'error', 'error': repr(exc)})
                    boarding.pop(0)
                    continue
                busy.set()              # device is ours for a while; reader delivers
                try:
                    lane = eng.admit(job.tokens, job.max_new,
                        temperature=job.temperature, images=job.images,
                        thinking_budget_tokens=job.thinking_budget_tokens,
                        emit=job.out.put, cancel=job.out.cancel_handle.flag,
                        queue_seconds=time.perf_counter()-job.submitted_at)
                except RequestBusy:
                    break
                except RequestRejected as exc:
                    job.out.put({'type': 'error', 'error': str(exc)})
                    boarding.pop(0)
                    continue
                finally:
                    busy.clear()
                boarding.pop(0)
                if lane.closed:
                    # Cancelled or finished during prefill: nothing to hand off.
                    eng.command(OP_CLOSE, ids=[lane.rid])
                    continue
                link.send({'kind': 'offer', 'rid': lane.rid,
                           'meta': row_meta(eng, lane)})
                with guard:
                    live[lane.rid] = lane
                # Hand this row over before prefilling the next one.  The
                # peer answers READY in milliseconds when it has a slot,
                # and OP_SEND only posts the closure -- settle_outbound
                # waits for the bytes later -- so the cost here is one
                # round trip, against the seconds the row would otherwise
                # spend waiting for the next prefill to release the driver.
                # Bounded: a peer that never answers cannot stop this host.
                deadline = time.perf_counter() + HANDOFF_SECONDS
                while time.perf_counter() < deadline:
                    with guard:
                        settled = (lane.rid in handed
                                   or lane.rid in orphans)
                    if settled or lane.closed:
                        break
                    msg = link.poll()
                    if msg is None:
                        time.sleep(POLL_SECONDS)
                        continue
                    handle(msg)
            for lane in list(live.values()):
                if (lane.cancel is not None and lane.cancel.is_set()
                        and lane.rid not in cancelled):
                    cancelled.add(lane.rid)
                    link.send({'kind': 'cancel', 'rid': lane.rid})
            if live and not boarding:
                time.sleep(POLL_SECONDS)
    except BaseException as exc:
        link.route = None
        for lane in list(live.values()):
            if lane.emit:
                lane.emit({'type': 'error', 'error': repr(exc)})
        for job in boarding:
            job.out.put({'type': 'error', 'error': repr(exc)})
        backend = getattr(eng, 'service', None)
        if backend is not None:
            backend.fail(exc)
            import server.engine_server as es
            es._state['ready'] = False
        else:
            fail_queued(jobs, exc)
        raise


def adopt(eng, link, rid, meta, node, posted=None):
    """Accept one offered row: answer, publish the CPU half, take the closure.

    ``ready`` precedes ADOPT because the closure moves over the fabric, where
    both sides must already be posted; the row only exists here afterwards.
    That ordering also splits the failures: ``posted`` records the moment the
    peer was told to send, after which a failure is no longer this row's own.
    """
    import threading
    from strategy.decode_worker import Lane, OP_ADOPT
    if posted is not None:
        posted.append(rid)
    link.send({'kind': 'ready', 'rid': rid})
    ta = time.perf_counter()
    eng.command(OP_ADOPT, node, (rid,), meta['temp_milli'], meta=meta)
    # Posting is all this does.  The closure is now on the fabric and the loop
    # returns to stepping the rows it already has -- the wait that used to sit
    # here, holding eight ranks idle until the peer got round to sending, is
    # the whole of the stall this split removes.
    return dict(meta=meta, posted_at=ta)


def _harvest(eng, link, flight, lanes, node, max_batch):
    """Publish the hand-offs that have landed, and open their lanes.

    Rank zero alone decides who is ripe -- the ranks finish microseconds
    apart and ARRIVE carries the verdict, so all eight publish the same rows.
    """
    from strategy.decode_worker import Lane, OP_ARRIVE
    import threading
    if not flight:
        return
    ripe = [rid for rid in eng.arrived() if rid in flight][:max_batch]
    if not ripe:
        return
    for receipt in eng.command(OP_ARRIVE, node, tuple(ripe)) or ():
        rid = receipt['rid']
        state = flight.pop(rid)
        meta = state['meta']
        # Splitting flight from installation says whether a stall was the
        # fabric's or this host's: one is bandwidth, the other bookkeeping.
        print('[pd] arrive rid=%d total=%.3f flight=%.3f wire=%.3f '
              'install=%.3f ctrl=%.3f' % (
                  rid, time.perf_counter()-state['posted_at'],
                  receipt.get('flight_seconds', -1.0),
                  receipt.get('wire_seconds', -1.0),
                  receipt.get('install_seconds', -1.0),
                  receipt.get('ctrl_seconds', -1.0)), flush=True)
        now = time.perf_counter()
        lane = Lane(rid, eng.rows[rid], eng.eos_id, meta['limit'],
                    emit=lambda event, rid=rid: link.send(
                        {'kind': 'event', 'rid': rid, 'event': event}),
                    cancel=threading.Event(), prompt=meta['prompt'],
                    t0=now, t1=now)
        # The first token was produced and reported by the prefill host.
        lane.produced = meta['produced']
        lanes.append(lane)


def serve_decode(eng, link, max_batch, node=0, beacon=None):
    """D-side driver: adopt rows from the peer and step them like local ones.

    This is the local decode loop with two substitutions: rows are published by
    ADOPT instead of OPEN, and a Lane's events leave over the link instead of
    into a queue.  Nothing here knows how a closure is laid out, and nothing in
    the decode path knows the row was prefilled on another host.
    """
    from strategy.decode_worker import OP_STEP
    # ``flight`` holds the rows whose closures are still on the fabric: they
    # own no slot yet and must not be stepped, but they are this host's
    # responsibility already, so the failure path below has to name them too.
    lanes, offers, flight = [], [], {}
    if beacon is None:                      # solo, or no front end configured
        from strategy.beacon import QuietBeacon
        beacon = QuietBeacon()
    try:
        _decode_forever(eng, link, max_batch, node, lanes, offers, flight,
                        OP_STEP, beacon)
    except BaseException as exc:
        # The peer owns the client connection: a failure here must become its
        # error, or every handed-over request would wait for a token forever.
        for rid in ([lane.rid for lane in lanes]+[m['rid'] for m in offers]
                    +list(flight)):
            try:
                link.send({'kind': 'event', 'rid': rid,
                           'event': {'type': 'error', 'error': repr(exc)}})
            except BaseException:
                # The usual reason this loop fails at all is that the link
                # died, so telling the peer is exactly what cannot work.  A
                # send that raises here would replace `exc` with a confusing
                # one and skip the rows after it; the local release below is
                # what actually matters once nobody is listening.
                pass
        for lane in list(lanes)+list(flight.values()):
            # Our slots, and no message is coming to free them: a row whose
            # client is unreachable has no reason to hold a slot, and the
            # engine outlives this loop.
            try:
                lane.cancel.set()
                lane.finish(eng)
            except BaseException:
                pass
        lanes[:], offers[:] = [], []
        flight.clear()
        raise


def _decode_forever(eng, link, max_batch, node, lanes, offers, flight,
                    OP_STEP, beacon):
    """The loop itself, kept separate so the caller can report what it failed on."""
    while True:
        # Rows on the wire count as work: blocking on recv() with a closure
        # still arriving would be a deadlock, since nothing more is coming.
        if lanes or offers or flight:
            msg = link.poll()
        else:
            # Idle: no rows here at all, so the whole batch is free.  Say
            # so before blocking, or the beacon keeps a stale count until
            # the next offer wakes this loop up.
            beacon.update(max_batch)
            msg = link.recv()
        while msg is not None:
            if msg['kind'] == 'offer':
                offers.append(msg)
            elif msg['kind'] == 'cancel':
                for lane in lanes:
                    if lane.rid == msg['rid']:
                        lane.cancel.set()
                offers[:] = [m for m in offers if m['rid'] != msg['rid']]
            else:
                # A peer that speaks a newer protocol, or a stray
                # message from a connection that just came back, is
                # not a reason to take this host down: log and skip.
                print('[pd] ignoring unknown control message: %r'
                      % (msg,), flush=True)
            msg = link.poll()
        _harvest(eng, link, flight, lanes, node, max_batch)
        # One integer store: how many rows this host could still adopt.  The
        # beacon thread, not this loop, is what talks to the front end.
        beacon.update(max_batch - len(lanes) - len(flight))
        while (offers and len(lanes)+len(flight) < max_batch
               and len(flight) < FABRIC_DEPTH):
            offer, meta = offers[0], offers[0]['meta']
            if not eng.can_adopt(meta['tokens'], meta['limit'], meta['pages']):
                if lanes:
                    # Full for now: the offer waits here and the peer keeps the
                    # closure, which is what holds its own prefill back too.
                    break
                # Nothing is decoding, so no amount of waiting frees a page:
                # this row does not fit this host at all, and saying so is the
                # only alternative to both sides waiting forever.
                offers.pop(0)
                link.send({'kind': 'event', 'rid': offer['rid'],
                           'event': {'type': 'error',
                                     'error': 'row exceeds decode budget'}})
                continue
            offers.pop(0)
            posted, ta = [], time.perf_counter()
            try:
                flight[offer['rid']] = adopt(eng, link, offer['rid'], meta,
                                             node, posted)
            except BaseException as exc:
                if posted:
                    raise       # mid-transfer: this host has no way back
                # Refused before READY, so the fabric never moved: the row dies
                # alone and every other row keeps decoding.
                link.send({'kind': 'event', 'rid': offer['rid'],
                           'event': {'type': 'error', 'error': repr(exc)}})
                continue
            # Every rank of this host joins the closure's arrival, so the whole
            # decode batch waits for it: worth a line to size the stall.
            print('[pd] adopt rid=%d tokens=%d seconds=%.3f'
                  % (offer['rid'], len(offer['meta']['tokens']),
                     time.perf_counter()-ta), flush=True)
        riding = [lane for lane in lanes if not lane.check_cancel()]
        if riding:
            ts = time.perf_counter()
            outputs = eng.command(OP_STEP, ids=[lane.rid for lane in riding])
            elapsed = time.perf_counter()-ts
            if elapsed > 0.15:
                # A step this long is a stall for every row in the batch.
                print('[pd] slow step rows=%d seconds=%.3f control=%.3f'
                      % (len(riding), elapsed, eng.control_seconds), flush=True)
            for lane, ids in zip(riding, outputs):
                lane.batch_steps[len(riding)] = lane.batch_steps.get(len(riding), 0) + 1
                lane.control_seconds += eng.control_seconds
                lane.step_seconds += elapsed-eng.control_seconds
                lane.take(ids)
        for lane in lanes:
            if lane.check_cancel():
                lane.finish(eng)
        lanes[:] = [lane for lane in lanes if not lane.closed]
