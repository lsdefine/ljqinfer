"""Minimal MACA device/stream bindings. No torch or host compute fallback."""
import ctypes as C
from contextlib import ExitStack
from pathlib import Path

P, I, Z = C.c_void_p, C.c_int, C.c_size_t
PP = C.POINTER(P)

def checked(lib, name, *types):
    f = getattr(lib, name)
    f.argtypes, f.restype = types, I
    def call(*args):
        rc = f(*args)
        if rc:
            raise RuntimeError(f'{name}: status {rc}')
    return call

class Lane(ExitStack):
    """One serialized caller, one device. Close on the owning thread."""
    def __init__(self, device):
        super().__init__()
        self.device = device
        r = C.CDLL('libmcruntime.so')
        self.select = checked(r, 'mcSetDevice', I)
        self.select(device)
        self.stream = P()
        checked(r,'mcStreamCreate',PP)(C.byref(self.stream))
        self.callback(checked(r,'mcStreamDestroy',P), self.stream)
        self.alloc = checked(r,'mcMalloc',PP,Z)
        self.free = checked(r,'mcFree',P)
        self.copy = checked(r,'mcMemcpy',P,P,Z,I)
        self.sync = checked(r,'mcStreamSynchronize',P)
        self.r = r
    def buffer(self, size):
        ptr = P(); self.select(self.device)
        self.alloc(C.byref(ptr), size); self.callback(self.free, ptr)
        return ptr
    def capture(self, submit):
        r, st = self.r, self.stream
        graph, exe = P(), P()
        checked(r,'mcStreamBeginCapture',P,I)(st, 0)
        try:
            submit()
        finally:
            checked(r,'mcStreamEndCapture',P,PP)(st,C.byref(graph))
            self.callback(checked(r,'mcGraphDestroy',P),graph)
        checked(r,'mcGraphInstantiate',PP,P,P,P,Z)(C.byref(exe),graph,None,None,0)
        self.callback(checked(r,'mcGraphExecDestroy',P),exe)
        launch = checked(r,'mcGraphLaunch',P,P)
        return lambda: launch(exe, st)
    def __exit__(self, *exc):
        self.select(self.device)
        try:
            self.sync(self.stream)
        finally:
            super().__exit__(*exc)

class W4Projection:
    """Packed [N/2,K] -> signed int32 dots. Scales applied by the caller.

    Prepare once, then run with stable device pointers. Decode reads original
    nibbles; large GEMM reads signed bytes prepared outside the timed path.
    """
    def __init__(self, lane, packed, n, k):
        if n%2 or k%4 or n<=0 or k<=0: raise ValueError('invalid packed geometry')
        self.lib = lib = C.CDLL(str(Path(__file__).resolve().parents[1]/'build/libljq_linear.so'))
        self.lane, self.n, self.k, self.packed = lane,n,k,packed
        self.expanded = None
        self.decode = checked(lib,'linear_decode',P,P,P,I,I,I,P)
        self.prefill = checked(lib,'linear_prefill',P,P,P,P,P)
        self.plans = {}
    def prepare(self, rows):
        if rows in self.plans: return
        if rows<=4 or rows>12288: raise ValueError('prefill plan requires 5..12288 rows')
        l = self.lane; l.select(l.device)
        if self.expanded is None:
            buf = l.buffer(self.n*self.k)
            checked(self.lib,'linear_expand',P,P,I,I,P)(self.packed,buf,self.n,self.k,l.stream)
            self.expanded = buf
        p = P(); checked(self.lib,'linear_plan',PP,I,I,I)(C.byref(p),rows,self.n,self.k)
        destroy = self.lib.linear_destroy; destroy.argtypes=[P]; destroy.restype=None
        l.callback(destroy,p); self.plans[rows]=p
    def run(self, rows, x, y):
        l = self.lane; l.select(l.device)
        if 1<=rows<=4:
            self.decode(self.packed,x,y,rows,self.n,self.k,l.stream)
        else:
            self.prefill(self.plans[rows],self.expanded,x,y,l.stream)
