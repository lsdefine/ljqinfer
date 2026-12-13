B1 Q6 / 24 local experts: experimental six-launch split-K routed lane.
Not the production default. Keeps two split-K GEMVs and fuses stable dispatch,
activation+quantization, and down folding+combine. Does not include shared merge or MCCL.
Run on one idle C588 die, never alongside the 16-rank server:

    source /etc/profile; module load maca/3.10.0
    mkdir -p build/c588_routed6
    mxcc -O3 -std=c++17 -fPIC -shared -x maca tests/c588_routed6/kernel.cpp -o build/c588_routed6/routed.so
    PYTHONPATH=.:build/r3deps ~/py310_maca/bin/python3 tests/c588_routed6/ab.py

Requires the baseline native plans. Seeded synthetic HP weights, five dispatch
patterns, bitwise FP32 final outputs, alternating graph replay, median of three
32-replay event batches per implementation. These are leaf measurements.
ROUTE_BITWISE none [0.16326400637626648, 0.1493919938802719]
ROUTE_BITWISE one [0.21532000601291656, 0.2059279978275299]
ROUTE_BITWISE sparse [0.4081760048866272, 0.39818400144577026]
ROUTE_BITWISE dense [1.075103998184204, 1.0638799667358398]
ROUTE_BITWISE one_expert [0.340039998292923, 0.326992005109787]

Direct two-launch alternative: build direct2.cpp with the same flags as kernel.cpp
into build/c588_routed6/two.so and run ab.py with C588_ROUTED_CANDIDATE=two.so.
A single hot expert can regress; opt-in experiment only. Max-rank graph timing
is needed before selecting this globally. Baseline/candidate in ms:
ROUTE_BITWISE none [0.16286399960517883, 0.030408000573515892]
ROUTE_BITWISE one [0.21481600403785706, 0.13657599687576294]
ROUTE_BITWISE sparse [0.40799999237060547, 0.23610399663448334]
ROUTE_BITWISE dense [1.0747040510177612, 0.7403039932250977]
ROUTE_BITWISE one_expert [0.33936798572540283, 0.6796560287475586]

Single16 runtime opt-in: `C588_Q6_ROUTED=direct2`; default `split`.
Build both with scripts/build_native_plans.sh. No prefill changes. On one
14-token prefix, 21 same-Q6 windows / 126 full-vocabulary rows: minimum
cosine 0.99999046, top-1 126/126, short graph median 55.668 -> 51.144 ms.
Free-running greedy: 96/96 three times; warm 61.066/61.467 -> 56.630/57.101
ms per step on the control/candidate pair. Not a 4K or production SLA.
