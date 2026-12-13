import ctypes as C, torch
from pathlib import Path
U=C.c_uint64;P=C.c_void_p
class Row(C.Structure):_fields_=[('mul',U*4),('cols',(U*3)*3)]+[(x,U) for x in ('w','s','n','sz','d','cap')]
def install(plan):
 pf=plan.prefetch;es=tuple(pf.engrams.values());b=plan.batch;assert 1<=b<=32 and pf.same_stream_only and es;h=es[0].hasher;mp=(U*len(h.token_map))(*h.token_map); rr=(Row*len(es))();lib=C.CDLL('build/libc588_engram_prepare.so');fn=lib.prepare;fn.argtypes=[P,C.c_int,P,U,U,P,P,C.c_int,P];g=C.CDLL('build/libc588_host.so').gather;raw=(U*(9*b))();ns=(C.c_int*b)()
 for e,r in zip(es,rr):
  assert e.hasher is h;idx=h.layers.index(e.layer); r.mul[:]=h.multipliers[idx];
  for j,col in enumerate(h.rank_columns[idx][e.rank]):r.cols[j][:]=col
  r.w,r.s,r.n,r.sz,r.d,r.cap=e.raw.weight,e.raw.scale,e.raw.count,e.raw.scale_bytes,e.host.value,e.raw_bytes
 gpu=torch.empty(sum(e.raw_bytes for e in es),dtype=torch.uint8,device=es[0].device);cpu=torch.empty(gpu.numel(),dtype=torch.uint8,pin_memory=True);off=0
 for e,r in zip(es,rr):
  r.d=cpu.data_ptr()+off;e._ptr['packed']=P(gpu.data_ptr()+off);e._scale=P(gpu.data_ptr()+off+e.nrows*256);off+=e.raw_bytes
 def fill(tokens,starts,hist):
  if not len(tokens)==len(starts)==len(hist)==b:raise ValueError('Engram geometry')
  for r,(ts,st,hs) in enumerate(zip(tokens,starts,hist)):
   ids=tuple(hs)+tuple(ts);n=len(hs)
   if n!=min(st,3) or len(ids)!=n+6 or any(type(i)!=int or not 0<=i<len(mp) for i in ids):raise ValueError('Engram history')
   raw[9*r:9*r+len(ids)]=ids;ns[r]=n
  return fn(rr,len(es),mp,len(mp),h.pad_id,raw,ns,b,g)
 for nh in range(4):
  starts=tuple((nh+r)%4 for r in range(b));hist=tuple(tuple(range(1000+r,1000+r+n)) for r,n in enumerate(starts));tokens=tuple(tuple(range(1500+7*r,1506+7*r)) for r in range(b));assert fill(tokens,starts,hist)==0
  for e,r in zip(es,rr):
   e.raw.copy(e.hashes(tokens,starts,hist),e.host.value,e.raw_bytes);assert C.string_at(e.host.value,e.raw_bytes)==C.string_at(r.d,e.raw_bytes)
 def publish(stream):
  sh=stream.cuda_stream
  if pf.inputs is None or sh!=pf.owner_handle or any(e.closed or e.state!='idle' for e in es):raise RuntimeError('invalid Engram publication')
  rc=fill(*pf.inputs)
  if rc:raise RuntimeError(f'Q6 gather {rc}')
  for e in es:e._stream,e.state=sh,'failed'
  rc=es[0]._copy(P(gpu.data_ptr()),P(cpu.data_ptr()),gpu.numel(),1,P(sh))
  if rc:raise RuntimeError(f'H2D {rc}')
  for e in es:e.state='uploaded'
  pf.inputs=None
 pf.upload=publish
