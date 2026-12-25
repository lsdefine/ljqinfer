"""Local HTTP long-context smoke. Run twice with the same RUN for prefix reuse."""
import os
import sys
import time

import requests


sweep = '--sweep' in sys.argv
sizes = (1024, 4096, 8192, 16384, 32768, 65536, 131072, 196608, 262144, 262144, 262144)
filler = ' river forest cloud sand tree green sky rain'
for i, n in enumerate(sizes if sweep else (8192, 250000, 1048504, 1048576)):
    # For this tokenizer/template, two-character RUNs like z9 add 35 tokens.
    length = n - 35 if sweep else n
    code = str(719364 + i * 371)
    prompt = (f'Run {os.getenv("RUN", "v0")} {i}. Remember: the amber record number is {code}.\n'
              + filler * (length // 8) + ''.join(' '+w for w in filler.split()[:length % 8])
              + '\nWhat is the amber record number? Reply with only the number.')
    start = time.monotonic()
    r = requests.post('http://localhost:8000/v1/chat/completions', timeout=900,
                      headers={'Authorization': 'Bearer ' + os.environ['OPENAI_API_KEY']},
                      json=dict(model='deepseek-flash-hh', temperature=0, max_tokens=16,
                                messages=[dict(role='user', content=prompt)],
                                thinking={'type': 'disabled'}))
    data = r.json()
    print(n, round(time.monotonic()-start, 3), r.status_code,
          data.get('ljqinfer', data.get('error')), flush=True)
    if sweep:
        r.raise_for_status()
        m = data['ljqinfer']
        assert m['cache_hit_tokens'] == 0, 'set a fresh RUN or restart the service'
        print('model_tps', round(m['prefill_tokens']/m['model_prefill_seconds']), flush=True)
    if n == 1048576:
        assert r.status_code == 400 and 'max-total-tokens' in data['error']['message']
    else:
        r.raise_for_status()
        assert data['choices'][0]['message']['content'].strip() == code
