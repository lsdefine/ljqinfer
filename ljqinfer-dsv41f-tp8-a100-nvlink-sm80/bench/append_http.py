"""Serial prefix reuse; use the same RUN on each fresh server for A/B."""
import os
import time
import requests


unit = ' river forest cloud sand tree green sky rain'
for k in map(int, os.getenv('BASES', '32 128 256').split()):
    prefix = f"Session {os.getenv('RUN','ab')} {k}. Remember the amber number is 738624.\n" + unit*(128*k)
    for i, n in enumerate([0, 4096]+[512, 4096, 6401, 8192, 12288, 16384]*int(os.getenv('REPS', '2'))):
        p = prefix + f'\nBranch {i}:\n' + ' code text input data'*(n//4) + ' code'*(n%4)
        p += '\nWhat is the amber number? Return only the number.'
        t = time.monotonic()
        r = requests.post('http://localhost:8000/v1/chat/completions', timeout=600,
                          headers={'Authorization': 'Bearer '+os.environ['OPENAI_API_KEY']},
                          json=dict(model='deepseek-flash-hh', temperature=0, max_tokens=12,
                                    messages=[dict(role='user', content=p)], thinking={'type':'disabled'}))
        wall = time.monotonic()-t
        r.raise_for_status()
        j = r.json()
        m = j['ljqinfer']
        assert j['choices'][0]['message']['content'].strip() == '738624'
        assert i == 0 or m['cache_hit_tokens'] >= 1024*k-160
        print(k, i, n, round(wall, 4), j['choices'][0]['message']['content'].strip(),
              {a:b for a,b in m.items() if 'seconds' in a or 'tokens' in a}, flush=True)
