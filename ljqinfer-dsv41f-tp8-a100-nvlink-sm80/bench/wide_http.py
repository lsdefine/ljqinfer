"""Local OpenAI smoke and wall throughput. Cross-check actual B in engine log."""
import concurrent.futures
import os
import statistics
import sys
import threading
import time

import requests


TASKS = ('LRU_cache JSON_parser vector_class async_queue binary_heap trie csv_parser '
         'URL_builder matrix_class spreadsheet linked_list topological_sort '
         'interval_tree tokenizer union_find segment_tree').split()


def burst(width, length, coding=False):
    base = 'http://127.0.0.1:8000'
    name = requests.get(base + '/health', timeout=5).json()['model']
    gate = threading.Barrier(width)

    def ask(i):
        tag = 'ID%03d' % (i + 101)
        prompt = f'First print {tag} and a newline. Then list the numbers from 1 to 500, one per line. No other text.'
        if coding:
            prompt = (f'Implement a production-grade {TASKS[i % len(TASKS)]} in Python, '
                      'with type hints, docstrings, error handling, and extensive unit tests. '
                      'Include a detailed explanation and examples.')
        data = dict(model=name, temperature=0, max_tokens=length,
                    thinking={'type': 'disabled'}, messages=[dict(role='user', content=prompt)])
        gate.wait(timeout=10)
        r = requests.post(base + '/v1/chat/completions', json=data, timeout=120,
                          headers={'Authorization': 'Bearer ' + os.environ['OPENAI_API_KEY']})
        if not r.ok:
            raise RuntimeError(r.status_code, r.text[:150])
        body = r.json()
        text = body['choices'][0]['message']['content']
        m = body['ljqinfer']
        assert body['model'] == name and text and (coding or text.startswith(tag)), (i, text[:60])
        assert m['output_tokens'] == length, (i, m['output_tokens'])
        return m['wall_ms_per_step'], (text if coding else text[len(tag):])

    with concurrent.futures.ThreadPoolExecutor(width) as pool:
        t = time.monotonic()
        rows = list(pool.map(ask, range(width)))
        elapsed = time.monotonic() - t
    print(f'{width=} {length=} wall={elapsed:.3f}s total={width*length/elapsed:.1f} tok/s '
          f'median={statistics.median(x for x, _ in rows):.2f} ms/step '
          f'unique_suffixes={len(set(s for _, s in rows))}', flush=True)


if __name__ == '__main__':
    coding = '--coding' in sys.argv
    for w in sys.argv[2:]:
        if w != '--coding':
            burst(int(w), int(sys.argv[1]), coding)
