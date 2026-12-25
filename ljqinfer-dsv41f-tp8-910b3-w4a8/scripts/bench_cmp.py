
"""One bench, two shapes: PD front end, or several solo nodes in parallel.

The only honest way to compare a 1P1D pair against two lone machines is to
drive both with the same prompt, the same output length and the same clock,
and to read throughput off what the server itself reports per request.
"""
import os
import argparse, json, statistics, sys, threading, time, urllib.request

ASK = ("Write a complete, production quality Python implementation of a "
       "red-black tree. Include insert, delete, search, in-order traversal "
       "and a validator that checks every red-black invariant. Comment the "
       "rotation and fixup logic carefully. Run %d.")

FILL = 0   # words of filler, to make prefill the dominant cost

def pad(seed):
    body = ASK % seed
    if FILL:
        body = ('Here is a log to study. ' + ' '.join(
            'line%d value %d status ordinary' % (i, (i * 7919 + seed) % 9973)
            for i in range(FILL)) + '\n\n') + body
    return body

def one(url, key, max_tokens, seed, out, idx):
    body = json.dumps({'model': 'dsv41f', 'max_tokens': max_tokens, 'stream': True,
                       'messages': [{'role': 'user', 'content': pad(seed)}]}).encode()
    req = urllib.request.Request(url.rstrip('/') + '/v1/messages', data=body, headers={
        'content-type': 'application/json', 'x-api-key': key,
        'anthropic-version': '2023-06-01'})
    rec = {'url': url, 'ok': False, 'ttft': None, 'srv': {}, 'err': None, 'chars': 0}
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            for raw in r:
                line = raw.decode('utf-8', 'replace').strip()
                if not line.startswith('data:'):
                    continue
                try:
                    ev = json.loads(line[5:].strip())
                except Exception:
                    continue
                if isinstance(ev.get('ljqinfer'), dict):
                    rec['srv'] = ev['ljqinfer']
                if ev.get('type') == 'content_block_delta':
                    piece = (ev.get('delta') or {}).get('text') or ''
                    if piece:
                        if rec['ttft'] is None:
                            rec['ttft'] = time.time() - t0
                        rec['chars'] += len(piece)
        rec['ok'] = rec['chars'] > 0
    except Exception as exc:
        rec['err'] = '%s: %s' % (type(exc).__name__, exc)
    rec['wall'] = time.time() - t0
    out[idx] = rec

def pct(xs, q):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    return round(xs[min(len(xs) - 1, int(q * (len(xs) - 1) + 0.5))], 3)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--urls', required=True)        # comma separated, load is split round robin
    ap.add_argument('--conc', type=int, required=True)
    ap.add_argument('--max-tokens', type=int, default=300)
    ap.add_argument('--key', default=os.environ.get('OPENAI_API_KEY'))
    ap.add_argument('--label', default='')
    ap.add_argument('--fill', type=int, default=0)
    a = ap.parse_args()
    if not a.key: ap.error("Set OPENAI_API_KEY or supply --key")
    global FILL
    FILL = a.fill
    urls = [u for u in a.urls.split(',') if u]
    out = [None] * a.conc
    seed = int(time.time() * 1000) % 1000000
    ts = [threading.Thread(target=one, args=(urls[i % len(urls)], a.key, a.max_tokens,
                                             seed + i * 7919, out, i)) for i in range(a.conc)]
    w0 = time.time()
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    wall = time.time() - w0
    recs = [r for r in out if r]
    ok = [r for r in recs if r['ok']]
    tps = [r['srv'].get('decode_tps') for r in ok if r['srv'].get('decode_tps')]
    gen = [r['srv'].get('completion_tokens') or r['srv'].get('output_tokens') or 0 for r in ok]
    res = {'label': a.label, 'fill': a.fill,
           'in_tok': (ok[0]['srv'].get('prompt_tokens') or ok[0]['srv'].get('input_tokens')) if ok else None,
           'ttft_max': pct([r['ttft'] for r in ok], 1.0), 'urls': urls, 'conc': a.conc, 'max_tokens': a.max_tokens,
           'ok': len(ok), 'fail': len(recs) - len(ok),
           'sum_decode_tps': round(sum(tps), 1) if tps else None,
           'per_req_tps_p50': pct(tps, .5), 'per_req_tps_min': round(min(tps), 1) if tps else None,
           'ttft_p50': pct([r['ttft'] for r in ok], .5),
           'ttft_p95': pct([r['ttft'] for r in ok], .95),
           'wall': round(wall, 2), 'gen_tokens': sum(gen),
           'wall_tps': round(sum(gen) / wall, 1) if wall else None,
           'errs': [r['err'] for r in recs if r['err']][:3]}
    print('BENCH ' + json.dumps(res))

main()
