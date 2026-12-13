from runtime.topology import configure
configure()
import os,sys,tempfile,subprocess,ctypes as C,json
from pathlib import Path
if 'LOCAL_RANK' not in os.environ:
 with tempfile.TemporaryDirectory() as td:
  ps=[subprocess.Popen([sys.executable,'-u',__file__],env=dict(os.environ,LOCAL_RANK=str(i),IPC_TEST_STORE=td+'/store')) for i in range(8)];sys.exit(int(any([p.wait() for p in ps])))
import torch,torch.distributed as dist
r=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(r);store=dist.FileStore(os.environ['IPC_TEST_STORE'],8);seq=0
def barrier():
 global seq
 store.set(f'{seq}/{r}',b'1');store.wait([f'{seq}/{i}' for i in range(8)]);seq+=1
lib=C.CDLL('build/libipc.so');P=C.c_void_p;ptrs=(P*8)(); st=torch.cuda.Stream();res={};path=Path('build/ipc-validation');path.mkdir(parents=True,exist_ok=True)
def call(name,types,*args):
 f=getattr(lib,name);f.argtypes=types;rc=f(*args);assert rc==0,(r,name,rc)
runtime=C.CDLL('libmcruntime.so')
for j in range(8):
 if j!=r:
  reachable=C.c_int();assert runtime.mcDeviceCanAccessPeer(C.byref(reachable),r,j)==0 and reachable.value==1,(r,j)
  rc=runtime.mcDeviceEnablePeerAccess(j,0); assert rc in (0,704),(r,j,rc)
nmax=33554432;p=P();h=C.create_string_buffer(lib.stage_handle_bytes());call('stage_alloc',[C.POINTER(P),P,C.c_size_t],C.byref(p),h,nmax);store.set(f'handle{r}',h.raw);handles=[store.get(f'handle{i}') for i in range(8)]
for j,hj in enumerate(handles):
 if j==r:ptrs[j]=p;continue
 v=P();call('stage_open',[C.POINTER(P),P],C.byref(v),C.create_string_buffer(hj));ptrs[j]=v
with torch.cuda.stream(st):
 for n in (16384,1048576,33554432):
  x=torch.full((n//4,),float(r+1),device='cuda'); y=torch.empty_like(x);call('stage_copy',[P,P,P,C.c_size_t],st.cuda_stream,p,x.data_ptr(),n);st.synchronize();barrier();times=[]
  for i in range(7):
   a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True);a.record();call('tp8_ipc_sum',[P,C.POINTER(P),P,C.c_int],st.cuda_stream,ptrs,y.data_ptr(),n//4);b.record();b.synchronize();times.append(a.elapsed_time(b)*1000)
  bad=(y!=36).nonzero().flatten();assert not bad.numel(),(r,n,bad.numel(),bad[:4].tolist(),y[bad[:4]].tolist());res[n]=times;barrier();(path/f'ipc{r}.json').write_text(json.dumps(res))
for i in range(8):
 if i!=r:call('stage_close',[P,C.c_int],ptrs[i],0)
barrier();call('stage_close',[P,C.c_int],p,1)
