"""C588 tensor-core projections; packed immutable weights shared by graph buckets."""
import ctypes as C
from functools import lru_cache
import torch
from ops.native_lib import library
P=C.c_void_p
@lru_cache(None)
def _handle(device):
    lib=library('libq6_dense.so')
    lib.r2_handle.argtypes=[C.POINTER(P)]
    lib.r2_mm.argtypes=[P]*5+[C.c_int]*4
    lib.d12_pack_w_i8.argtypes=[P]*3+[C.c_int]*2
    lib.d12_quant_pack_w_bf16.argtypes=[P]*4+[C.c_int]*2
    lib.d12_quant_xp64.argtypes=[P]*4+[C.c_int]*2
    lib.d12_w8a8_mm.argtypes=[P]*7+[C.c_int]*4
    lib.d12_w8a8_mm_to_xp.argtypes=[P]*9+[C.c_int]*3
    h=P();rc=lib.r2_handle(C.byref(h));
    if rc:raise RuntimeError(('mcblasCreate',rc))
    return lib,h
_packed={}
_d12_packed={}
def pack(w,scale):
    if scale is None and w.dtype==torch.bfloat16:return w
    key=(w.device,w.data_ptr(),tuple(w.shape),0 if scale is None else scale.data_ptr());v=_packed.get(key)
    if v is None:
        v=(w.bfloat16() if scale is None else (w.float()*scale.float().reshape(-1,1)).bfloat16()).contiguous();_packed[key]=v
    return v
def pack_d12(w,scale=None):
    """Offline W8 packing into Xp64 MMA tile layout [K//64, N//16, 64, 16] + float32 scale [N]."""
    key=(w.device,w.data_ptr(),tuple(w.shape),0 if scale is None else scale.data_ptr())
    v=_d12_packed.get(key)
    if v is not None:return v
    N,K=w.shape
    assert N%32==0 and K%64==0, f'D12 requires N%32==0 and K%64==0, got {(N,K)}'
    lib,_=_handle(w.device)
    st=torch.cuda.current_stream(w.device).cuda_stream
    wp=torch.empty((K//64,N//16,64,16),dtype=torch.int8,device=w.device)
    if w.dtype==torch.int8 and scale is not None:
        ws=scale.float().contiguous()
        rc=lib.d12_pack_w_i8(st,w.data_ptr(),wp.data_ptr(),N,K)
        if rc:raise RuntimeError(('d12_pack_w_i8',rc))
    else:
        wb=w if w.dtype==torch.bfloat16 else pack(w,scale)
        ws=torch.empty((N,),dtype=torch.float32,device=w.device)
        rc=lib.d12_quant_pack_w_bf16(st,wb.data_ptr(),wp.data_ptr(),ws.data_ptr(),N,K)
        if rc:raise RuntimeError(('d12_quant_pack_w_bf16',rc))
    torch.cuda.current_stream(w.device).synchronize()
    v=(wp,ws);_d12_packed[key]=v
    return v
def quant_xp64(x,xp,xs):
    lib,_=_handle(x.device)
    rc=lib.d12_quant_xp64(torch.cuda.current_stream().cuda_stream,x.data_ptr(),xp.data_ptr(),xs.data_ptr(),x.size(0),x.size(1))
    if rc:raise RuntimeError(('d12_quant_xp64',rc))
class D12Dense:
    """Cut D12 W8A8 MMA projection reading pre-packed Xp64 activations (zero-overhead fusion)."""
    def __init__(self,xp,xs,w,y,sk_buf,scale=None,out_xp=None,out_xs=None,src_bf16=None):
        self.lib,_=_handle(y.device)
        self.xp,self.xs,self.y,self.sk_buf=xp,xs,y,sk_buf
        self.out_xp,self.out_xs,self.src_bf16=out_xp,out_xs,src_bf16
        self.M=y.size(0);self.N,self.K=w.shape
        self.wp,self.ws=pack_d12(w,scale)
        self.out_f32=int(y.dtype==torch.float32)
    def __call__(self):
        st=torch.cuda.current_stream().cuda_stream
        if self.src_bf16 is not None:
            rc=self.lib.d12_quant_xp64(st,self.src_bf16.data_ptr(),self.xp.data_ptr(),self.xs.data_ptr(),self.M,self.K)
            if rc:raise RuntimeError(('d12_quant_xp64',rc))
        if self.out_xp is not None:
            rc=self.lib.d12_w8a8_mm_to_xp(st,self.xp.data_ptr(),self.xs.data_ptr(),self.wp.data_ptr(),self.ws.data_ptr(),0,self.out_xp.data_ptr(),self.out_xs.data_ptr(),self.sk_buf.data_ptr(),self.M,self.N,self.K)
            if rc:raise RuntimeError(('d12_w8a8_mm_to_xp',rc))
        else:
            rc=self.lib.d12_w8a8_mm(st,self.xp.data_ptr(),self.xs.data_ptr(),self.wp.data_ptr(),self.ws.data_ptr(),self.y.data_ptr(),self.sk_buf.data_ptr(),self.M,self.N,self.K,self.out_f32)
            if rc:raise RuntimeError(('d12_w8a8_mm',rc))
        return self.y
class Dense:
    def __init__(self,x,w,y,scale=None):
        self.lib,self.handle=_handle(x.device);self.x=x;self.input=x if x.dtype==torch.bfloat16 else torch.empty_like(x,dtype=torch.bfloat16);self.w=pack(w,scale);self.y=y
    def __call__(self):
        x,w,y=self.input,self.w,self.y
        if x is not self.x:x.copy_(self.x)
        rc=self.lib.r2_mm(self.handle,torch.cuda.current_stream().cuda_stream,x.data_ptr(),w.data_ptr(),y.data_ptr(),len(x),len(w),x.size(1),int(y.dtype==torch.float32))
        if rc:raise RuntimeError(('mcblasGemmEx',rc))
        return y
class Grouped:
    workspace_bytes=0
    def __init__(self,x,w,e,y):
        self.x,self.w,self.e,self.y=x,w,e,y;self.ptr=torch.empty(3*len(x),device=x.device,dtype=torch.int64);self.lib=library('libr16_ptr.so');self.lib.bg.argtypes=[P]*7+[C.c_int]*5;self.handle=_handle(x.device)[1]
    def __call__(self,workspace):
        x,w,e,y=self.x,self.w,self.e,self.y;E,n,k=w.shape
        rc=self.lib.bg(self.handle,torch.cuda.current_stream().cuda_stream,w.data_ptr(),x.data_ptr(),y.data_ptr(),e.data_ptr(),self.ptr.data_ptr(),len(x),n,k,E,e.element_size())
        if rc:raise RuntimeError(('mcblasGemmBatchedEx',rc))
    def close(self):pass
