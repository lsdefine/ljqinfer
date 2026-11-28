"""Move bytes between two hosts over a pair domain, with no torch world at all.

Run as:  python3 oob_selfcheck.py send <peer_ip> [megabytes]   on the P host
         python3 oob_selfcheck.py recv <bind_ip> [megabytes]   on the D host

The receiver listens, the sender mints the root info and ships it down a plain
socket, and both sides then build the same two-rank communicator.  A digest on
the far end is what proves the transfer, not the absence of an error code.
"""

import hashlib
import socket
import sys
import time

import torch
import torch_npu  # noqa: F401

sys.path.insert(0, '/data/ljqinfer_dsv41f_tp8')
from strategy import oob  # noqa: E402

PORT = 29682
PATTERN = 977.0


def exchange(role, host, nbytes):
    """Hand the root info across before either side touches the device."""
    if role == 'recv':
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((host, PORT))
        srv.listen(1)
        print('listening on %s:%d' % (host, PORT), flush=True)
        conn, _ = srv.accept()
        blob = b''
        while len(blob) < oob.ROOT_INFO_BYTES:
            chunk = conn.recv(oob.ROOT_INFO_BYTES - len(blob))
            if not chunk:
                raise RuntimeError('control link closed mid root info')
            blob += chunk
        conn.close()
        srv.close()
        return blob
    blob = oob.mint_root_info()
    for attempt in range(30):
        try:
            sock = socket.create_connection((host, PORT), timeout=5)
            break
        except OSError:
            time.sleep(1)
    else:
        raise RuntimeError('peer never came up on %s:%d' % (host, PORT))
    sock.settimeout(None)
    sock.sendall(blob)
    sock.close()
    return blob


def main():
    role, host = sys.argv[1], sys.argv[2]
    megabytes = int(sys.argv[3]) if len(sys.argv) > 3 else 64
    nbytes = megabytes * 1024 * 1024

    torch.npu.set_device(0)
    blob = exchange(role, host, nbytes)

    t0 = time.time()
    pair = oob.OobPair(blob, oob.SENDER_RANK if role == 'send' else oob.RECEIVER_RANK)
    print('PAIR_READY role=%s init_s=%.3f' % (role, time.time() - t0), flush=True)

    count = nbytes // 2
    if role == 'send':
        payload = (torch.arange(count, dtype=torch.float32) % PATTERN).to(
            torch.float16).npu()
    else:
        payload = torch.zeros(count, dtype=torch.float16, device='npu')
    torch.npu.synchronize()

    best = None
    for i in range(5):
        if role == 'recv':
            payload.zero_()
        torch.npu.synchronize()
        t0 = time.time()
        if role == 'send':
            pair.send(payload)
        else:
            pair.recv(payload)
        queued = time.time() - t0
        pair.drain()
        done = time.time() - t0
        best = done if best is None else min(best, done)
        print('round %d queued=%.4fs done=%.4fs %.2f GB/s'
              % (i, queued, done, megabytes / 1024.0 / done), flush=True)

    digest = hashlib.md5(payload.cpu().numpy().tobytes()).hexdigest()
    expect = hashlib.md5((torch.arange(count, dtype=torch.float32) % PATTERN).to(
        torch.float16).numpy().tobytes()).hexdigest()
    print('RESULT role=%s mb=%d md5=%s match=%s best_s=%.4f best_GBps=%.2f'
          % (role, megabytes, digest, digest == expect, best,
             megabytes / 1024.0 / best), flush=True)
    pair.close()


if __name__ == '__main__':
    main()
