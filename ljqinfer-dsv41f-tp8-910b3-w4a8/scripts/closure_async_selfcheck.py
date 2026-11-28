"""Prove a whole closure can cross the fabric without stalling the receiver.

The receiver opens a ClosureReceiver and then keeps stepping on the default
stream while the sender deliberately holds its device for LAG seconds.  A
blocking receive would freeze the receiver for that entire window; here the
proof is steps taken during the wait plus a digest equal to the sender's.
"""

import hashlib
import socket
import sys
import time

import torch
import torch_npu  # noqa: F401

sys.path.insert(0, '/data/ljqinfer_dsv41f_tp8')
from strategy import oob, transfer  # noqa: E402

PORT = 29684
LAG = 2.0
PATTERN = 977.0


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


def ramp(count, dtype, seed, device):
    body = (torch.arange(count, dtype=torch.float32) + seed * 7) % PATTERN
    return body.to(dtype).to(device)


def build(device):
    """Shaped like a real hand-off: nested, mixed dtypes, one leaf too big to glue."""
    layers = {}
    for index in range(6):
        layers['layer%d' % index] = {
            'k': ramp(2 * 128 * 64, torch.float16, index, device).reshape(2, 128, 64),
            'v': ramp(2 * 128 * 64, torch.float16, index + 100, device).reshape(2, 128, 64),
            'tag': ramp(4, torch.int32, index, device),
        }
    return {'closure': {'layers': layers,
                        'pages': ramp(1024, torch.int32, 7, device),
                        'bulk': ramp(16 * 1024 * 1024 // 2, torch.float16, 3, device)},
            'draft': {'ids': ramp(32, torch.int64, 5, device),
                      'state': ramp(256, torch.float32, 9, device)}}


def digest(tree):
    _, leaves = transfer.flatten(tree)
    sponge = hashlib.md5()
    for leaf in leaves:
        sponge.update(leaf.cpu().numpy().tobytes())
    return sponge.hexdigest(), len(leaves)


def main():
    role, host = sys.argv[1], sys.argv[2]
    torch.npu.set_device(0)
    blob = exchange(role, host)
    pair = oob.OobPair(blob, oob.SENDER_RANK if role == 'send' else oob.RECEIVER_RANK)
    print('PAIR_READY %s' % role, flush=True)

    work = torch.randn(2048, 2048, dtype=torch.float16, device='npu')
    warm = torch.zeros(oob.WARM_BYTES // 2, dtype=torch.float16, device='npu')
    torch.npu.synchronize()
    if role == 'send':
        pair.send(warm)
    else:
        pair.recv(warm)
    torch.npu.synchronize()
    print('WARM %s done' % role, flush=True)

    if role == 'send':
        payload = build('npu')
        torch.npu.synchronize()
        mark = transfer.fingerprint(payload)
        print('SEND marks=%s digest=%s leaves=%d' % (mark, ) + ('',) if False else
              'SEND marks=%s digest=%s leaves=%d' % ((mark,) + digest(payload)), flush=True)
        start = time.time()
        while time.time() - start < LAG:
            _ = work @ work
        torch.npu.synchronize()
        t0 = time.time()
        skeleton, body, event, keep = transfer.post_closure(payload, 0, wire=pair)
        queued = time.time() - t0
        pair.drain()
        print('SEND queued=%.4fs drained=%.4fs skeleton=%dB tensors=%dB held=%d'
              % (queued, time.time() - t0, skeleton, body, len(keep)), flush=True)
    else:
        want_mark = transfer.fingerprint(build('npu'))
        want_digest = digest(build('npu'))
        torch.npu.synchronize()
        t0 = time.time()
        receiver = transfer.ClosureReceiver(0, 'npu', wire=pair)
        queued = time.time() - t0
        steps = 0
        worst = 0.0
        stages = []
        landed = None
        while time.time() - t0 < 60:
            tick = time.time()
            _ = work @ work
            torch.npu.current_stream().synchronize()
            step = time.time() - tick
            steps += 1
            worst = max(worst, step)
            before = receiver.stage
            if receiver.poll():
                landed = time.time() - t0
                break
            if receiver.stage != before:
                stages.append('%s@%.3fs/%d' % (receiver.stage, time.time() - t0, steps))
            time.sleep(0.002)
        pair.drain()
        got = digest(receiver.closure)
        print('RECV queued=%.4fs landed=%.4fs steps=%d worst=%.4fs stages=%s'
              % (queued, -1 if landed is None else landed, steps, worst, ','.join(stages)),
              flush=True)
        print('RECV marks_match=%s digest_match=%s leaves=%d/%d skeleton=%dB tensors=%dB'
              % (transfer.fingerprint(receiver.closure) == want_mark,
                 got[0] == want_digest[0], got[1], want_digest[1],
                 receiver.skeleton_bytes, receiver.tensor_bytes), flush=True)
    pair.close()


if __name__ == '__main__':
    main()
