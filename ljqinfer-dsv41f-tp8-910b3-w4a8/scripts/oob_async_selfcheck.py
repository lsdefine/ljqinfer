"""Prove that a posted recv does not pin the host thread.

recv side posts first and then keeps computing on the default stream while
the sender deliberately holds the device for LAG seconds before it posts.
If the host were pinned by the post, the receiver could not take a single
step in that window.  Steps taken plus a matching digest is the proof.
"""

import hashlib
import socket
import sys
import time

import torch
import torch_npu  # noqa: F401

sys.path.insert(0, '/data/ljqinfer_dsv41f_tp8')
from strategy import oob  # noqa: E402

PORT = 29683
PATTERN = 977.0
LAG = 2.0


def exchange(role, host):
    if role == 'recv':
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((host, PORT))
        srv.listen(1)
        print('listening', flush=True)
        conn, _ = srv.accept()
        blob = b''
        while len(blob) < oob.ROOT_INFO_BYTES:
            chunk = conn.recv(oob.ROOT_INFO_BYTES - len(blob))
            if not chunk:
                raise RuntimeError('control link closed mid root info')
            blob += chunk
        conn.close(); srv.close()
        return blob
    blob = oob.mint_root_info()
    for _ in range(40):
        try:
            sock = socket.create_connection((host, PORT), timeout=5)
            break
        except OSError:
            time.sleep(1)
    else:
        raise RuntimeError('peer never came up')
    sock.sendall(blob); sock.close()
    return blob


def landed(event, pair):
    try:
        return bool(event.query())
    except Exception:
        return bool(pair.stream.query())


def main():
    role, host = sys.argv[1], sys.argv[2]
    mb = int(sys.argv[3]) if len(sys.argv) > 3 else 64
    rounds = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    count = mb * 1024 * 1024 // 2

    torch.npu.set_device(0)
    blob = exchange(role, host)
    pair = oob.OobPair(blob, oob.SENDER_RANK if role == 'send'
                       else oob.RECEIVER_RANK)
    print('PAIR_READY %s' % role, flush=True)

    if role == 'send':
        payload = (torch.arange(count, dtype=torch.float32) % PATTERN).to(
            torch.float16).npu()
    else:
        payload = torch.zeros(count, dtype=torch.float16, device='npu')
    work = torch.randn(2048, 2048, dtype=torch.float16, device='npu')
    torch.npu.synchronize()

    # A pair domain charges a toll on its first transfer.  Pay it here, so the
    # rounds below describe steady state instead of one-time setup.
    warm = torch.zeros(oob.WARM_BYTES // 2, dtype=torch.float16, device='npu')
    t0 = time.time()
    if role == 'send':
        pair.send(warm)
    else:
        pair.recv(warm)
    torch.npu.synchronize()
    print('WARM %s %.4fs' % (role, time.time() - t0), flush=True)

    want = None
    if role != 'send':
        want = hashlib.md5((torch.arange(count, dtype=torch.float32) % PATTERN)
                           .to(torch.float16).numpy().tobytes()).hexdigest()

    for index in range(rounds):
        if role == 'send':
            start = time.time()
            while time.time() - start < LAG:
                _ = work @ work
            torch.npu.synchronize()
            t0 = time.time()
            pair.post_send(payload)
            queued = time.time() - t0
            pair.drain()
            print('SEND r%d queued=%.4fs drained=%.4fs'
                  % (index, queued, time.time() - t0), flush=True)
        else:
            payload.zero_()
            torch.npu.synchronize()
            t0 = time.time()
            pair.post_recv(payload)
            queued = time.time() - t0
            event = pair.fence()
            steps = 0
            worst = 0.0
            arrived = None
            while time.time() - t0 < 60:
                s = time.time()
                _ = work @ work
                torch.npu.current_stream().synchronize()
                step = time.time() - s
                steps += 1
                worst = max(worst, step)
                if landed(event, pair):
                    arrived = time.time() - t0
                    break
                time.sleep(0.002)
            pair.drain()
            got = hashlib.md5(payload.cpu().numpy().tobytes()).hexdigest()
            print('RECV r%d queued=%.4fs landed=%.4fs steps=%d worst=%.4fs '
                  'match=%s' % (index, queued, -1 if arrived is None else
                                arrived, steps, worst, got == want), flush=True)
    pair.close()


if __name__ == '__main__':
    main()
