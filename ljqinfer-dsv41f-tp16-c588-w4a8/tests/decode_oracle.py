import ctypes as C, os, torch
lib=C.CDLL('build/libdecode_c588.so');torch.manual_seed(701);torch.cuda.set_device(0)
P=C.c_void_p
B=torch.bfloat16

def run(name,*args):
    assert all(x.is_contiguous() for x in args if isinstance(x,torch.Tensor)),name
    fn=getattr(lib,name);xs=[P(torch.cuda.current_stream().cuda_stream)]+[P(x.data_ptr()) if isinstance(x,torch.Tensor) else P() if x is None else C.c_float(x) if isinstance(x,float) else C.c_int(x) for x in args];fn.argtypes=[type(x) for x in xs];assert fn(*xs)==0;torch.cuda.synchronize()
def ck(name,got,truth,tol=0):
    err=(got.cpu().double()-truth.cpu().double()).abs().max().item();print(name,err,flush=True);assert err<=tol

def rand(*shape):return torch.randn(shape).bfloat16().cuda().contiguous()
