"""Concurrency bench for the PD split: aggregate throughput and decode jitter.

Experiment A: C concurrent streaming requests, long input + medium output.
Experiment B: one long streaming decode, with heavy prefill requests injected
periodically; the inter-token latency of the victim stream shows whether
prefill work stalls decode.
"""
import importlib
import json
import statistics
import sys
import threading
import time
import urllib.request

MOD = importlib.import_module('server.server')
KEY = None
for _n in dir(MOD):
    _v = getattr(MOD, _n)
    if ('KEY' in _n.upper() or 'TOKEN' in _n.upper()) and isinstance(_v, str) and len(_v) > 8:
        KEY = _v
        break
URL = 'http://127.0.0.1:8000/v1/messages'
SALT = int(time.time()) % 1000000
VICTIM = ('Write an extremely detailed essay of at least 2000 words on the '
          'history of the steam engine, covering inventors, thermodynamics, '
          'industrial impact and later decline. Use many paragraphs.')


def filler(words):
    return ' '.join('item%d is ordinary.' % i for i in range(words))


SRV = []   # server-reported per-request metrics, collected from stream tails


def stream(prompt, max_tokens):
    """Return (ttft, [token timestamps], text, wall)."""
    body = json.dumps({'model': 'dsv41f', 'max_tokens': max_tokens, 'stream': True,
                       'messages': [{'role': 'user', 'content': prompt}]}).encode()
    req = urllib.request.Request(URL, data=body, headers={
        'content-type': 'application/json', 'x-api-key': KEY,
        'anthropic-version': '2023-06-01'})
    t0 = time.time()
    stamps, chunks = [], []
    srv = {}
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            line = raw.decode('utf-8', 'replace').strip()
            if not line.startswith('data:'):
                continue
            try:
                ev = json.loads(line[5:].strip())
            except Exception:
                continue
            if isinstance(ev.get('ljqinfer'), dict):   # top-level in message_delta
                srv = ev['ljqinfer']
                SRV.append(srv)
            if ev.get('type') == 'content_block_delta':
                piece = (ev.get('delta') or {}).get('text') or ''
                if piece:
                    stamps.append(time.time())
                    chunks.append(piece)
    return t0, stamps, ''.join(chunks), time.time() - t0, srv


def blocking(prompt, max_tokens):
    body = json.dumps({'model': 'dsv41f', 'max_tokens': max_tokens, 'stream': False,
                       'messages': [{'role': 'user', 'content': prompt}]}).encode()
    req = urllib.request.Request(URL, data=body, headers={
        'content-type': 'application/json', 'x-api-key': KEY,
        'anthropic-version': '2023-06-01'})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        out = json.loads(r.read())
    return time.time() - t0, out


def pct(xs, q):
    if not xs:
        return None
    xs = sorted(xs)
    i = min(len(xs) - 1, int(round(q * (len(xs) - 1))))
    return xs[i]


def summarize_itl(stamps, t0, srv=None):
    if len(stamps) < 3:
        return {}
    itl = [(stamps[i] - stamps[i - 1]) * 1000 for i in range(1, len(stamps))]
    med = statistics.median(itl)
    srv = srv or {}
    ot = srv.get('output_tokens')
    # chunks != tokens: MTP emits ~1.9 tokens per decode step, bundled per delta.
    return {'ttft_s': round(stamps[0] - t0, 3), 'chunks': len(stamps),
            'out_tokens': ot, 'srv_decode_tps': srv.get('decode_tps'),
            'tok_per_step': srv.get('decode_tokens_per_step'),
            'mtp_acc_per_step': srv.get('mtp_accepted_per_step'),
            'ms_per_step': round(med, 2),
            'ms_per_token': (round(med / srv['decode_tokens_per_step'], 2)
                             if srv.get('decode_tokens_per_step') else None),
            'itl_p50_ms': round(med, 2), 'itl_p90_ms': round(pct(itl, .90), 2),
            'itl_p99_ms': round(pct(itl, .99), 2), 'itl_max_ms': round(max(itl), 2),
            'spikes_gt_5x': sum(1 for v in itl if v > 5 * med),
            'stall_ms_total': round(sum(v - med for v in itl if v > 5 * med), 1),
            'itl_ms': [round(v, 1) for v in itl]}


def exp_a(label, conc, words, out_tokens):
    prompt_tpl = ('variant %d. ' + filler(words) + '\n\nIgnore the list above. '
                  + VICTIM)
    res, lock = [], threading.Lock()

    def one(i):
        t0, stamps, text, wall, srv = stream(prompt_tpl % (i * 104729), out_tokens)
        with lock:
            res.append({'i': i, 't0': t0, 'wall': round(wall, 3),
                        'end': time.time(), **summarize_itl(stamps, t0, srv)})

    th = [threading.Thread(target=one, args=(i,)) for i in range(conc)]
    wall0 = time.time()
    for t in th:
        t.start()
    for t in th:
        t.join()
    wall = time.time() - wall0
    toks = sum((r.get('out_tokens') or 0) for r in res)
    out = {'exp': 'A', 'label': label, 'conc': conc, 'input_words': words,
           'out_tokens_req': out_tokens, 'wall_s': round(wall, 2),
           'total_out_tokens': toks, 'agg_tps': round(toks / wall, 2),
           'ttft_p50_s': pct([r['ttft_s'] for r in res], .5),
           'ttft_max_s': max(r['ttft_s'] for r in res),
           'itl_p50_ms': round(statistics.median([r['itl_p50_ms'] for r in res]), 2),
           'itl_p99_ms': max(r['itl_p99_ms'] for r in res),
           'per_req': sorted(res, key=lambda r: r['i'])}
    return out


def exp_b(label, words, out_tokens, injects, gap, vconc=1):
    vres, inj, lock = [], [], threading.Lock()

    def run_victim(j):
        t0, stamps, text, wall, srv = stream(('variant %d. ' % j) + VICTIM, out_tokens)
        r = {'j': j, 'wall': round(wall, 3), 'head': text[:40],
             **summarize_itl(stamps, t0, srv)}
        with lock:
            vres.append(r)

    ths = [threading.Thread(target=run_victim, args=(j,)) for j in range(vconc)]
    for t in ths:
        t.start()
    th = ths[0]
    time.sleep(2.0)
    base = filler(words)
    for k in range(injects):
        if not th.is_alive():
            break
        t = time.time()
        try:
            big = ('request %d unique salt %d. ' % (k, SALT + k)) + base \
                  + '\n\nSummarize the list above in one sentence.'
            wall, out = blocking(big, 8)
            inj.append({'k': k, 'wall': round(wall, 2),
                        'ttft': out.get('ljqinfer', {}).get('time_to_first_token_seconds'),
                        'prefill': out.get('ljqinfer', {}).get('prefill_tokens')})
        except Exception as e:
            inj.append({'k': k, 'err': str(e)[:80]})
        time.sleep(max(0.0, gap - (time.time() - t)))
    for t in ths:
        t.join()
    vres.sort(key=lambda r: r['j'])
    for r in vres:
        r.pop('itl_ms', None)
    return {'exp': 'B', 'label': label, 'inject_words': words, 'vconc': vconc,
            'injects': inj, 'victims': vres,
            'victim': dict(vres[0], itl_ms=[])}


if __name__ == '__main__':
    mode, label = sys.argv[1], sys.argv[2]
    if mode == 'A':
        conc = int(sys.argv[3]); words = int(sys.argv[4]); out_t = int(sys.argv[5])
        r = exp_a(label, conc, words, out_t)
    elif mode in ('B', 'C'):
        words = int(sys.argv[3]); out_t = int(sys.argv[4]); n = int(sys.argv[5]); vc = int(sys.argv[7]) if len(sys.argv) > 7 else 1
        r = exp_b(label, words, out_t, n, float(sys.argv[6]), vc)
    elif mode == 'BASE':
        t0, stamps, text, wall, srv = stream(
            VICTIM, int(sys.argv[3]))
        r = {'exp': 'BASE', 'label': label, 'wall': round(wall, 3),
             **summarize_itl(stamps, t0, srv)}
    else:
        raise SystemExit('mode?')
    path = '/tmp/bench_%s_%s.json' % (label, mode)
    with open(path, 'w') as f:
        json.dump(r, f, indent=1)
    cut = dict(r)
    cut.pop('per_req', None)
    v = cut.get('victim') or cut
    itl = v.pop('itl_ms', [])
    print(json.dumps(cut))
    med = statistics.median(itl) if itl else 0
    for i, x in enumerate(itl):
        if med and x > 5 * med:
            print('spike at %d: %s' % (i, itl[max(0, i - 2):i + 6]))
    if SRV:
        keep = ('decode_tps', 'decode_seconds', 'decode_steps', 'output_tokens',
                'time_to_first_token_seconds', 'total_seconds')
        for m in SRV:
            print('SRV', json.dumps({k: m[k] for k in keep if k in m}))
    print('saved', path)
