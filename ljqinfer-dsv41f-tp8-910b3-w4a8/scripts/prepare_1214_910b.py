"""Build resumable 1214 W4A8 host and TP8 rank caches."""
import argparse, json, os, subprocess, sys, time
from pathlib import Path

# Set thread limits before importing torch, including in rank subprocesses.
os.environ['OMP_NUM_THREADS'] = '4'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
ROOT = os.environ.get('MODEL_ROOT', '/path/to/checkpoint')
CACHE = '/dev/shm/ljqinfer_dsv41f_tp8/wcache_1214_nz_v3'
ATT = os.path.join(CACHE, 'attest_1214.json')


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def do_attest():
    from model.checkpoint_weights import attest
    t = time.time()
    r = attest(ROOT, ATT, workers=8)
    log('ATTEST_OK', r['source_sha256'], r['tensor_count'], r['total_bytes'], '%.0fs' % (time.time() - t))


def do_host():
    from model.checkpoint_weights import build_host
    t = time.time()
    m = build_host(ROOT, CACHE, ATT)
    log('HOST_OK', len(m['tensors']), '%.0fs' % (time.time() - t))


def do_rank(rank):
    from model.checkpoint_weights import build_rank
    t = time.time()
    m = build_rank(ROOT, CACHE, ATT, rank)
    log('RANK_OK', rank, len(m['units']), m['payload_bytes'], '%.0fs' % (time.time() - t))


def rank_done(rank):
    from model.weights import LAYOUT_ABI
    p = os.path.join(CACHE, 'rank%d.json' % rank)
    if not os.path.exists(p):
        return False
    try:
        m = json.loads(Path(p).read_text())
        att = json.loads(Path(ATT).read_text())
        if m['rank'] != rank or m['pack_abi'] != LAYOUT_ABI or not m['units']:
            return False
        if not all((Path(CACHE) / unit['file']).is_file() for unit in m['units']):
            return False
        return m.get('complete') is True and m.get('source_sha256') == att['source_sha256']
    except (OSError, ValueError, KeyError, TypeError):
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['attest', 'host', 'rank', 'all'])
    ap.add_argument('--rank', type=int, choices=range(8))
    ap.add_argument('--jobs', type=int, choices=range(1, 9), default=8)
    a = ap.parse_args()
    if a.stage == 'rank' and a.rank is None:
        ap.error('rank requires --rank')
    os.makedirs(CACHE, exist_ok=True)
    if a.stage == 'attest':
        do_attest()
    elif a.stage == 'host':
        do_host()
    elif a.stage == 'rank':
        do_rank(a.rank)
    else:
        if not os.path.exists(ATT):
            do_attest()
        do_host()
        todo = [r for r in range(8) if not rank_done(r)]
        log('RANKS_TODO', todo)
        procs = {}
        try:
            while todo or procs:
                while todo and len(procs) < a.jobs:
                    r = todo.pop(0)
                    procs[r] = subprocess.Popen([sys.executable, __file__, 'rank', '--rank', str(r)])
                for r, p in list(procs.items()):
                    if p.poll() is not None:
                        if p.returncode != 0:
                            log('RANK_FAIL', r, p.returncode)
                            sys.exit(1)
                        del procs[r]
                time.sleep(2)
        finally:
            for child in procs.values():
                if child.poll() is None:
                    child.terminate()
                child.wait()
        log('ALL_OK')


if __name__ == '__main__':
    main()
