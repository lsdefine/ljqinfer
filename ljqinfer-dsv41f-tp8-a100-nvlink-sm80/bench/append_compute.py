"""Stratified append lengths. Same prefix, order and RUN on fresh services."""
import os
import random
import requests


rng = random.Random(187)
unit = ' river forest cloud sand tree green sky rain'
k = int(os.getenv('BASE', '128'))
prefix = f"Session {os.getenv('RUN', 'rg')} {k}. Remember the amber number is 738624.\n" + unit*(128*k)
lengths = [rng.randrange(i, i+1024) for i in range(0, 16384, 1024)]
rng.shuffle(lengths)
for i, n in enumerate([0, 5383, 8001, 13009]+(lengths+[8031, 8032, 8033])*int(os.getenv('REPS', '2'))):
    p = prefix + f'\nBranch {i}:\n' + ' code text input data'*(n//4) + ' code'*(n%4)
    p += '\nWhat is the amber number? Return only the number.'
    r = requests.post('http://localhost:8000/v1/chat/completions', timeout=600,
                      headers={'Authorization': 'Bearer '+os.environ['OPENAI_API_KEY']},
                      json=dict(model='deepseek-flash-hh', temperature=0, max_tokens=12,
                                messages=[dict(role='user', content=p)], thinking={'type':'disabled'}))
    r.raise_for_status()
    j = r.json()
    m = j['ljqinfer']
    assert j['choices'][0]['message']['content'].strip() == '738624'
    if i == 1:
        hit = m['cache_hit_tokens']
    if i and not (1024*k-160 <= hit == m['cache_hit_tokens'] <= 1024*k+160):
        raise RuntimeError(f"unexpected prefix hit {m['cache_hit_tokens']}; use a fresh RUN")
    print(i, n, m['cache_hit_tokens'], m['prefill_tokens'], m['prefill_compute_seconds'], flush=True)
