import os,mmap,ctypes as C,time,torch,torch.distributed as dist
from pathlib import Path
class StepControl:
 def __init__(self,rank,store,lib):
  from pathlib import Path
  import hashlib
  self.rank=rank;self.seq=0;self.fn=C.CDLL(str(lib)).step;self.fn.argtypes=[C.c_void_p,C.c_uint64,C.c_int,C.c_int];path=Path('/dev/shm')/('c588-stop-'+hashlib.sha256(str(store).encode()).hexdigest()[:24]);fd=None
  if not rank:fd=os.open(path,os.O_CREAT|os.O_EXCL|os.O_RDWR,0o600);os.ftruncate(fd,4096)
  dist.barrier();fd=fd if fd is not None else os.open(path,os.O_RDWR);self.mm=mmap.mmap(fd,4096);os.close(fd);self.ptr=C.addressof(C.c_char.from_buffer(self.mm));dist.barrier()
  if not rank:path.unlink()
 def stop(self,value):
  self.seq+=1;v=self.fn(self.ptr,self.seq,self.rank,int(value));
  if v<0:raise RuntimeError('SHM generation failed: '+str(v))
  return bool(v)
 def close(self):self.mm.close()
def bind_raw(raw,g):
 def call(rows,d,cap):
  ids=tuple(i for req in rows for pos in req for i in pos);n=len(ids)
  if not rows or any(len(req)!=6 or any(len(pos)!=3 for pos in req) for req in rows) or any(type(i)!=int or not 0<=i<raw.count for i in ids):raise ValueError('invalid hash IDs')
  if type(d)!=int or d<=0 or type(cap)!=int or cap<n*288 or any(d<src+size and src<d+n*288 for src,size in ((raw.weight,raw.count*256),(raw.scale,raw.count*8*raw.scale_bytes))):raise ValueError('invalid gather destination')
  if g((C.c_uint64*n)(*ids),n,raw.weight,raw.scale,raw.count,raw.scale_bytes,d,cap)!=n:raise RuntimeError('raw gather')
  return n
 return call

def install(dec,rank,store):
 lib=Path(__file__).resolve().parents[1]/'build/libc588_host.so'
 ctl=StepControl(rank,store,lib);g=C.CDLL(str(lib)).gather
 g.argtypes=[C.c_void_p,C.c_int,C.c_void_p,C.c_void_p,C.c_size_t,C.c_int,C.c_void_p,C.c_size_t]
 for plan in dec.plans.values():
  for e in plan.prefetch.engrams.values():e.raw.copy=bind_raw(e.raw,g)
 return ctl
