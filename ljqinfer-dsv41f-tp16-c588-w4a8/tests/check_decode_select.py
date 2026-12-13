from runtime.topology import configure
configure()
import os,sys,subprocess,tempfile
if 'SELECT_TEST_STORE' not in os.environ:
    with tempfile.TemporaryDirectory() as td:
        ps=[subprocess.Popen([sys.executable,__file__],env=dict(os.environ,RANK=str(r),SELECT_TEST_STORE=td+'/store')) for r in range(8)];sys.exit(int(any([p.wait() for p in ps])))
import torch,torch.distributed as dist
from model.prefill_build import PrefillParallel
from ops.decode.vendor_select import VendorSelect
r=int(os.environ['RANK']);torch.cuda.set_device(r);dev=torch.device('cuda',r);dist.init_process_group('nccl',store=dist.FileStore(os.environ['SELECT_TEST_STORE'],8),rank=r,world_size=8);comm=PrefillParallel()
def rand(shape,seed):return torch.randint(-4,5,shape,generator=torch.Generator().manual_seed(seed)).bfloat16()
def load(x):return x.to(dev).contiguous()
k=rand((6,128,128),11);p=rand((1,6,128),12);bank=load(k);tab=torch.tensor([[3,2,1,4,0]]);ratio=2
for base in (5,1063):
    v=VendorSelect(bank=bank,table=load(tab),slots=load(torch.tensor([0])),start=load(torch.tensor([base])),pending=load(p),batch=1,rank=r,hccl_library=comm.lib,hccl_comm=comm.comm.value,device=dev,ratio=ratio,scratch_pages=1)
    def operands(r):return rand((6,4,128),100+r),rand((6,4),150+r)
    q,w=operands(r);y=torch.empty((1,6,512),dtype=torch.int64,device=dev);v.prepare();v.dispatch(load(q),load(w),y);out=y.cpu()[0];kb=torch.cat((k[tab[0]].reshape(-1,128)[:base//2],p[0])).double();score=torch.zeros(6,kb.size(0),dtype=torch.double)
    for t in range(8):
        a,b=operands(t);score+=(torch.einsum('rhd,jd->rhj',a.double(),kb).relu()*b.double()[:,:,None]).sum(1)
    for row in range(6):
        ids=score[row,:(base+row+1)//2].argsort(descending=True,stable=True)[:512];assert torch.equal(out[row,:len(ids)],ids) and (out[row,len(ids):]==-1).all()
    assert torch.equal(bank.cpu(),k);v.close();print('select PASS',r,base,flush=True)
import ctypes as C
P=C.c_void_p;lib=C.CDLL('build/libdecode_c588.so');fn=lib.dec_draft_greedy_tp8;fn.argtypes=[P]*8+[C.c_int]*4
x=torch.zeros((1,6,16160),device=dev);x[0,3,100]=2 if r in (3,4) else 1;tmp=x.new_empty(256);pair=x.new_empty(2);ga=x.new_empty(16);out=torch.empty(6,dtype=torch.int64,device=dev)
for bad in (False,True):
    if bad and r==7:x[0,3,77]=float('nan')
    rc=fn(P(torch.cuda.current_stream().cuda_stream),*[P(t.data_ptr()) for t in (x,tmp,pair,ga,out)],comm.comm,C.cast(comm.lib.mcclAllGather,P),1,r,8,3);assert not rc;assert out.cpu().tolist()==[-1,-1,-1,-1 if bad else 48580,-1,-1];print('greedy PASS',r,bad,flush=True)
comm.close();dist.destroy_process_group()
