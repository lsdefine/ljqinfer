"""Growing synthetic Python repository. Measure first nonempty SSE text at client."""
import json
import os
import random
import time

import requests
from tokenizers import Tokenizer

from server.service import DEFAULT_TOKENIZER


rng = random.Random(458)
tok = Tokenizer.from_file(DEFAULT_TOKENIZER)
text = ''.join(f'def convert_{i}(item, index):\n    # Batch {rng.randrange(1000000)}: verify input\n'
               f'    if index < {rng.randrange(256)}:\n'
               f'        return item.get("{rng.getrandbits(40):x}", 0) * {rng.random():.7f}\n'
               '    return index\n\n' for i in range(6200))
ids = tok.encode(text, add_special_tokens=False).ids
code = os.getenv('PROJECT', '573457')
last = size = 0
for add in [128*1024, 4096, 512, 4096, 6401, 7900, 8192, 12288, 16000, 16384]:
    size += add
    assert size <= len(ids)
    prompt = (f'Project {code}. Report this six digit project ID after reading these functions.\n'
              + tok.decode(ids[:size]) + '\nWhat is the project ID from the first line? Return only the number.')
    body = dict(model='deepseek-flash-hh', stream=True, temperature=0, max_tokens=16,
                messages=[dict(role='user', content=prompt)], thinking={'type':'disabled'})
    result, metrics, first = '', {}, None
    t = time.monotonic()
    with requests.post('http://localhost:8000/v1/chat/completions', json=body, stream=True,
                       headers={'Authorization':'Bearer '+os.environ['OPENAI_API_KEY']}, timeout=300) as r:
        r.raise_for_status()
        for line in r.iter_lines(chunk_size=1):
            if not line.startswith(b'data: ') or line == b'data: [DONE]':
                continue
            event = json.loads(line[6:])
            metrics.update(event.get('ljqinfer', {}))
            for choice in event['choices']:
                result += choice['delta'].get('content') or ''
                if result and first is None:
                    first = time.monotonic()-t
    print(add, result.strip(), round(first, 4), round(time.monotonic()-t, 4),
          {k:metrics[k] for k in ('input_tokens', 'cache_hit_tokens', 'prefill_tokens',
                                  'cache_load_seconds', 'prefill_compute_seconds')}, flush=True)
    assert result.strip() == code and metrics['cache_hit_tokens'] >= last-256
    last = metrics['input_tokens']
