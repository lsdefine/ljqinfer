"""Physical single16 ABI test: exact buffers, canaries, dynamic graph inputs."""
import ctypes as C, os,sys,torch,torch.distributed as dist
from ops.tp16_prefill import Parallel16
from ops.native_lib import library
from model.decode_engram import engram_resource_specs
rank=int(os.environ['OMPI_COMM_WORLD_RANK']);dev=torch.device('cuda',rank);torch.cuda.set_device(dev);dist.init_process_group('gloo',init_method='file://'+sys.argv[2],rank=rank,world_size=16);comm=Parallel16();P=C.c_void_p;I=C.c_int
def ptr(x):return P(x.data_ptr())
def bind(name,n,m):
 f=getattr(lib,name);f.argtypes=[P]*n+[I]*m;f.restype=I;return f
try:
 lib=library('libdecode_c588.so');b=2;s=torch.cuda.Stream();st=P(s.cuda_stream);allg=C.cast(comm.lib.mcclAllGather,P);gpu=lambda shape,dtype:torch.zeros(shape,device=dev,dtype=dtype);f=torch.float32;ix=torch.int64;bf=torch.bfloat16
 x=gpu((b,6,8080),f);m=gpu((b,8080),f);z=x.clone();tmp=gpu((b,2),f);pair=tmp.clone();arena=gpu((16*b*2+16,),f);arena.fill_(191);recv=arena[8:-8].view(16,b,2);ids=gpu((b,6),ix);step=3
 greedy=bind('dec_draft_greedy_tp16',8,4);bias=bind('dec_ds_bias_tp16',4,2);eng=bind('dec_engram_rows_tp16',4,2);lookup=bind('dec_ds_lookup_tp16',4,4)
 raw=torch.arange(b*18*256,device=dev).view(b*18,256).to(torch.int8);scale=torch.arange(1,9,device=dev,dtype=f).expand(b*18,-1).contiguous();rows=gpu((b*18,128),bf);assert engram_resource_specs(batch=b,world=16)['rows'][0]==(b*6,384)
 tokens=gpu((b,6),ix);tokens[:,step]=torch.tensor([0,129279],device=dev);w=torch.arange(8080,device=dev).to(bf).view(-1,1).expand(-1,256).contiguous();embed=gpu((b,256),bf)
 torch.cuda.synchronize();dist.barrier()
 from types import SimpleNamespace
 from model.decode_head import NativeDSpark,dspark_resource_specs
 spec=dspark_resource_specs(b,SimpleNamespace(data={}),world=16);assert spec["greedy_gathered"][0]==recv.shape and spec["bias"][0]==(6*b,8080)
 owner=SimpleNamespace(parallel=comm,resources=dict(bias=z,greedy_partial=tmp,greedy_pair=pair,greedy_gathered=recv,greedy_ids=ids),libs=(lib,lib),comm=comm.comm.value,all_gather=allg.value,batch=b,rank=rank,device=dev)
 def submit():
  assert eng(st,ptr(raw),ptr(scale),ptr(rows),b,rank%2)==0
  assert lookup(st,ptr(tokens),ptr(w),ptr(embed),b,rank,step,1)==0
  assert bias(st,ptr(x),ptr(m),ptr(z),b,step)==0
  NativeDSpark._greedy(owner,step)
 with torch.cuda.stream(s):
  submit();s.synchronize();g=torch.cuda.CUDAGraph()
  with torch.cuda.graph(g,stream=s):submit()
  for tok in (0,8080,129279):
   m.zero_();m[1,0]=2
   if rank==tok//8080:m[0,tok%8080]=3
   g.replay();s.synchronize();assert ids[:,step].tolist()==[tok,0];assert torch.equal(rows,(raw.float()*scale.repeat_interleave(32,dim=1))[:,(rank%2)*128:(rank%2+1)*128].to(bf));assert bool((arena[:8]==191).all() and (arena[-8:]==191).all());assert torch.equal(embed[1],w[-1] if rank==15 else torch.zeros_like(w[-1]))
  if rank==9:m[0,17]=float('nan')
  for _ in range(30):g.replay()
  s.synchronize();assert ids[:,step].tolist()==[-1,0];g.reset();del g
 torch.cuda.synchronize();dist.barrier();print('LEAVES_OK',rank,flush=True)
finally:comm.close();dist.destroy_process_group()
