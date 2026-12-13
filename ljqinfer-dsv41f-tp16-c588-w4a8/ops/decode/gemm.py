"""MACA eager projection plans; output storage belongs to the Decode arena."""
import torch, ctypes as C
from ops.native_lib import library
from .c588_dense import Dense

def _build(tensors):
    x,w,y=tensors
    if not all(t.device==x.device and t.is_cuda and t.is_contiguous() for t in tensors): raise ValueError('fixed projection requires contiguous device operands')
    if x.ndim!=2 or w.ndim!=2 or tuple(y.shape)!=(len(x),len(w)) or x.shape[1]!=w.shape[1]:raise ValueError(f"fixed GEMM geometry: {x.shape}, {w.shape}, {y.shape}")
    types={torch.bfloat16:0,torch.float32:1,torch.int8:2}
    dx,dw,dy=(types[t.dtype] for t in tensors)
    if dx>1 or dy>1:raise ValueError('unsupported projection')
    fn=library('libfixed_project.so').fixed_project;fn.argtypes=[C.c_void_p]*6+[C.c_int]*7;fn.restype=C.c_int
    return fn,(len(x),len(w),x.size(1),dx,dw,dy)

def _fixed(plan,sc=None,projected=None):
    x,w,y=plan.storage;fn,(m,n,k,dx,dw,dy)=plan.fixed
    if sc is not None and (sc.device!=x.device or not sc.is_contiguous() or sc.dtype not in (torch.bfloat16,torch.float32)):raise ValueError('invalid channel scales')
    rc=fn(torch.cuda.current_stream(x.device).cuda_stream,x.data_ptr(),w.data_ptr(),None if sc is None else sc.data_ptr(),y.data_ptr(),None if projected is None else projected.data_ptr(),m,n,k,dx,dw,int(sc is not None and sc.dtype==torch.float32),dy)
    if rc:raise RuntimeError('fixed_project: '+str(rc))
    return y

class Matmul:
    workspace_bytes = 0
    def __init__(self, x, weight, out):
        if x.ndim != 2 or weight.ndim != 2 or x.shape[1] != weight.shape[1] or out.shape != (len(x),len(weight)):
            raise ValueError('projection geometry')
        self.storage, self.closed = (x, weight, out), False
        self.fixed=_build(self.storage)
        self.dense=Dense(x,weight,out) if type(self) is Matmul and (weight.dtype==torch.bfloat16 or (weight.shape[0]>=128 and weight.shape[1]>=256)) else None
    def __call__(self, workspace):
        if self.closed: raise RuntimeError('closed projection')
        return self.dense() if self.dense is not None else _fixed(self)
    def close(self): self.closed=True

class W8Matmul(Matmul):
    def __init__(self, x, weight, scale, out, *, projected=None):
        super().__init__(x, weight, out)
        if weight.dtype != torch.int8 or scale.numel()!=len(weight): raise ValueError('W8 channel shape')
        self.scale, self.projected = scale.reshape(-1), out if projected is None else projected
        self.dense=Dense(x,weight,self.projected,self.scale)
        if self.projected.dtype!=torch.bfloat16: raise ValueError('explicit BF16 projection required')
    def __call__(self, workspace):
        if self.closed: raise RuntimeError('closed projection')
        self.dense()
        if self.storage[2] is not self.projected:self.storage[2].copy_(self.projected)
        return self.storage[2]
