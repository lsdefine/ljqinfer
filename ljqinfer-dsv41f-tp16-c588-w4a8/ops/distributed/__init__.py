"""Native MCCL communicator for rank processes bootstrapped by torch.distributed."""
import ctypes as C
import torch
import torch.distributed as dist
P=C.c_void_p;I=C.c_int;Z=C.c_size_t
class UniqueId(C.Structure):
    _fields_=[('internal',C.c_char*128)]

def bootstrap(group,device,world,rank):
    from runtime.topology import check
    if world == 8 and group is None: check()
    lib=C.CDLL('libmccl.so');uid=UniqueId();comm=P()
    for name,args in {'mcclGetUniqueId':[C.POINTER(UniqueId)],'mcclCommInitRank':[C.POINTER(P),I,UniqueId,I], 'mcclAllReduce':[P,P,Z,I,I,P,P],'mcclReduceScatter':[P,P,Z,I,I,P,P], 'mcclAllGather':[P,P,Z,I,P,P],'mcclAllToAll':[P,P,Z,I,P,P],'mcclCommDestroy':[P]}.items():
        fn=getattr(lib,name);fn.argtypes=args;fn.restype=I
    def checked(rc):
        if rc:raise RuntimeError(f'MCCL bootstrap returned {rc}')
    if rank==0:checked(lib.mcclGetUniqueId(C.byref(uid)))
    buf=torch.tensor(list(bytes(uid)),dtype=torch.uint8,device=("cpu" if dist.get_backend(group)=="gloo" else device))
    dist.broadcast(buf,src=0 if group is None else dist.get_global_rank(group,0),group=group)
    uid=UniqueId.from_buffer_copy(bytes(buf.cpu().tolist()))
    checked(lib.mcclCommInitRank(C.byref(comm),world,uid,rank));return lib,comm
