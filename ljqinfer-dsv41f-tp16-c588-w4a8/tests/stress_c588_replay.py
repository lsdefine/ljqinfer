"""Run against one isolated C588 engine, no public API required."""
import concurrent.futures as cf
import os, time
from strategy.remote_strategy import RemoteStrategy
from tokenizers import Tokenizer

T = Tokenizer.from_file(os.environ['LJQINFER_TOKENIZER'])
ids = T.encode('Write a long technical manual on compilers and GPU inference scheduling. ').ids


def run(n, i=0, cap=24, temp=0):
    toks = ([300+i] + ids * ((n+len(ids)-1)//len(ids)))[:n]
    t = time.monotonic()
    q = RemoteStrategy().query(toks, cap, temp)
    steps, out = {}, 0
    while True:
        e = q.get(timeout=360)
        if e['type'] == 'token':
            out += len(e['token_ids'])
        if e['type'] == 'error':
            raise RuntimeError(n, e)
        if e['type'] == 'end':
            steps = e.get('decode_batch_steps', {})
            break
    assert 0 < out <= cap, (n, out)
    print('OK', n, i, out, max(map(int, steps), default=0), round(time.monotonic()-t, 3), flush=True)


if __name__ == '__main__':
    for n in (1, 7, 15, 16, 17, 127, 128, 255, 256, 257, 272, 511, 512, 513, 1023, 1024, 1025, 2049, 4095, 4096, 8191, 8192, 16383, 16384, 16385, 32769, 65535, 131073):
        run(n, n % 100000, temp=n % 2)
    for n in (131073, 131074, 131089, 131346, 132373, 148756):
        run(n, 131073 % 100000)
    for b in (4, 16, 32, 40):
        with cf.ThreadPoolExecutor(b) as ex:
            fs = [ex.submit(run, (33, 72, 128, 273)[k % 4], 512+k, 128, k % 2) for k in range(b)]
            for f in fs:
                f.result()
        print('PASS burst', b)
    run(32768, 5, 256)
    print('PASS mixed')
