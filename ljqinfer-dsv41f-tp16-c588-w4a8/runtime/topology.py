"""C588 TP16 launch contract. Import before initializing the accelerator."""
import ctypes as C
import os

VISIBLE_DIES = ','.join(str(i) for i in range(16))

def configure():
    selected = os.environ.setdefault('MACA_VISIBLE_DEVICES', VISIBLE_DIES)
    if selected != VISIBLE_DIES:
        raise RuntimeError(f'TP16 requires MACA_VISIBLE_DEVICES={VISIBLE_DIES}, got {selected}')

def check():
    lib = C.CDLL('libmcruntime.so'); n = C.c_int()
    if lib.mcGetDeviceCount(C.byref(n)) or n.value != 16:
        raise RuntimeError('Expected sixteen visible C588 devices; set visibility before runtime initialization')
    buses = set()
    for rank in range(16):
        bus = C.create_string_buffer(32)
        if lib.mcDeviceGetPCIBusId(bus, len(bus), rank): raise RuntimeError('PCI lookup failed')
        buses.add(bus.value)
    if len(buses) != 8: raise RuntimeError('Expected eight physical PCI devices for sixteen dies')
