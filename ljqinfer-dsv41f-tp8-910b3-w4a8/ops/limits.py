"""Compile-time kernel capacity, shared by the kernels and the engine.

KERNEL_MAX_BATCH is the widest decode batch the compiled kernels accept. It
matches the MAX_BATCH and row bounds baked into ops/decode/*.cpp and their
tiling; raising it means editing those bounds and rebuilding every .so via
ops/build.sh, while lowering it needs no rebuild. A deployment picks its own
SLOTS (see strategy/decode_worker.py) and must stay at or below this value.
"""

KERNEL_MAX_BATCH = 16

# Draft rows the wo_b kernels emit per slot (ops/decode/wo_b*.cpp).
WO_B_ROW_STEP = 6
