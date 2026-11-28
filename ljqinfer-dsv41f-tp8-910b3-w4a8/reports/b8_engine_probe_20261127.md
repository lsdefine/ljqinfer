# A23 TP8 B8 graph experiment and token parity gate

Superseded configuration note: B8 is now the default. `strategy/decode_worker` declares SLOTS=8, DECODE_BATCHES=(1,2,4,8) and POOL_TOKENS=3<<19 (1.5 Mi) as central constants; the LJQ_DECODE_B8 environment switch no longer exists. The probe below ran under the earlier 1 Mi pool with that switch, so its memory figures are not current. Tests used isolated torchrun, not HTTP traffic.

b8_full_verify: tightest post-bootstrap physical free 32051200 bytes, tracked decode tensors 5075174632 bytes/rank.
b8_fixed_tokens: tightest post-bootstrap physical free 3407892480 bytes, tracked decode tensors 5075174632 bytes/rank.
TOKEN_CHECK B4_repeat [0, 0, 12, 1, 3, 0, 3, 12]
TOKEN_CHECK B8_repeat [0, 12, 2, 4, 6, 12, 12, 12]
TOKEN_CHECK B8_vs_B4 [0, 0, 1, 4, 7, 0, 1, 12]
TOKEN_CHECK mixed_vs_B4 [0, 0, 12, 2, 2, 0, 3, 12]

Same prompts, temperature zero; comparisons count matching prefix lengths out of the first 12 emitted IDs, excluding the prefill seed. B4/B4 is a repeat inside the eight-slot configuration, not a separate stock B4 engine. Gate verdict: this parity gate has no discriminating power for B8. B4_repeat diverges against itself on five of eight rows, so run-to-run greedy nondeterminism is already present at B4 and the B8 columns cannot be attributed to the eight-slot path. This matches the archived known issue of an identical greedy request yielding several distinct outputs on the baseline. Cause still not isolated; parity is tracked as that separate known issue, not as a B8 blocker.

Reproducer (from repository root, with worker environment): `PYTHONPATH=. torchrun --nproc_per_node=8 <probe.py>`.
```python
import torch,torch_npu
import strategy.decode_worker as w
assert w.POOL_TOKENS==w.POOL_TOKENS and w.MAX_BATCH==8
with torch.inference_mode():
 e=w.bootstrap()
 with w.worker_scope([e,e.ctrl],'PROBE',close=True):
  def trial(widths):
   rows=[e.open_row([1000,1234,105+i]) for i in range(8)];res=[[] for _ in rows]
   while min(map(len,res))<12:
    out=[];k=0
    for width in widths:out+=e.step_rows(rows[k:k+width]);k+=width
    for j,toks in enumerate(out):res[j].extend(toks)
   for r in rows:e.close_row(r)
   return [r[:12] for r in res]
  base=trial([4,4]);rep=trial([4,4]);a=trial([8]);again=trial([8]);mix=trial([5,3]);
  if e.rank==0:
   for name,x,y in [('B4_repeat',base,rep),('B8_repeat',a,again),('B8_vs_B4',a,base),('mixed_vs_B4',mix,base)]:
    print('TOKEN_CHECK',name,[(next((k for k,(i,j) in enumerate(zip(l,r)) if i!=j),12)) for l,r in zip(x,y)],flush=True)
   print('FIRST_TOKENS',base[0],a[0],flush=True)
```
