import os
import ctypes as C,time,torch,statistics
from pathlib import Path
from ops.decode.ep16_workspace import DecodeRoutedWorkspace
D=Path('build/c588_routed6'); torch.manual_seed(17);s=torch.cuda.Stream();dev='cuda:0';lim=8.;lib=C.CDLL(str(D/os.getenv('C588_ROUTED_CANDIDATE','routed.so')));print('START',flush=True)
with torch.cuda.stream(s):
 w=DecodeRoutedWorkspace(torch.device(dev),lim);alt=lib.ep16_routed;alt.argtypes=w.run.argtypes;bank=[torch.randint(-2147483647,2147483647,(24,5120,576),device=dev,dtype=torch.int32),torch.rand(24,4608,device=dev)*0.003,torch.randint(-2147483647,2147483647,(24,2304,640),device=dev,dtype=torch.int32),torch.rand(24,5120,device=dev)*0.003];x=torch.randn(6,5120,device=dev,dtype=torch.bfloat16);p=torch.rand(6,6,device=dev);ids=torch.empty(6,6,device=dev,dtype=torch.long);args=[x.data_ptr(),ids.data_ptr(),p.data_ptr(),*[v.data_ptr() for v in bank],*w.ptrs,6,24,lim,w.silu.data_ptr(),s.cuda_stream];
 def call(fn):assert fn(*args)==0
 gs=[]
 for fn in (w.run,alt):
  g=torch.cuda.CUDAGraph();
  with torch.cuda.graph(g,stream=s):call(fn)
  gs.append(g)
 for tag,t in [('none',torch.full_like(ids,-1)),('one',torch.cat([torch.zeros(1,device=dev,dtype=torch.long),torch.full((35,),-1,device=dev,dtype=torch.long)]).view_as(ids)),('sparse',torch.randint(-12,160,ids.shape,device=dev)),('dense',torch.randint(0,24,ids.shape,device=dev)),('one_expert',torch.zeros_like(ids))]:
  ids.copy_(t);gs[0].replay();ref=w.output.clone();gs[1].replay();assert torch.equal(ref.view(torch.int32),w.output.view(torch.int32)),(tag,(ref-w.output).abs().max().item());times=[[],[]];
  for idx in [0,1,1,0,0,1]:
   a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)];a.record();
   for _ in range(32):gs[idx].replay()
   b.record();b.synchronize();times[idx].append(a.elapsed_time(b)/32)
  print('ROUTE_BITWISE',tag,[statistics.median(z) for z in times],flush=True)
