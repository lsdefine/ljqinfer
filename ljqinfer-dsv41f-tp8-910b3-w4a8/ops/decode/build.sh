#!/bin/bash
# AscendC kernel build (910B3/910B4 = dav-c220). Usage: bash build.sh [--all|--kernels|<src.cpp> <out.so>] (no args: all decode libraries)
set -euo pipefail
A=${ASCEND_HOME_PATH:?source the CANN environment first}
ROOT=$(cd -- "$(dirname -- "$0")" && pwd)
# Explicit build-time convenience; never invoked by the runtime.
if [ "$#" -eq 0 ] || [ "${1:-}" = "--all" ]; then
  ROOT=$(cd -- "$(dirname -- "$0")" && pwd)
  for name in sampling norm attention gemm window hc_project hc_finish kv_prepare w4_prepare wo_b_cube draft_vocab_cube markov_cube draft_down_cube source_cube; do
    bash "$ROOT/build.sh" "$ROOT/$name.cpp" "$ROOT/libdecode_$name.so"
  done
  bash "$ROOT/build.sh" --tiling "$ROOT"
  bash "$ROOT/build.sh" --draft-vocab-tiling "$ROOT"
  bash "$ROOT/build.sh" --markov-tiling "$ROOT"
  bash "$ROOT/build.sh" --draft-down-tiling "$ROOT"
  bash "$ROOT/build.sh" --source-cube-tiling "$ROOT"
  if [ "${1:-}" = "--all" ]; then
    bash "$ROOT/build.sh" --kernels
  fi
  exit 0
fi
if [ "${1:-}" = "--kernels" ]; then
  ROOT=$(cd -- "$(dirname -- "$0")" && pwd)
  KROOT=$(cd -- "$ROOT/../kernels" && pwd)
  bash "$ROOT/build.sh" "$KROOT/attention.cpp" "$KROOT/libattention.so"
  bash "$ROOT/build.sh" "$KROOT/dequant.cpp" "$KROOT/libdq.so"
  bash "$ROOT/build.sh" "$KROOT/hc_residual.cpp" "$KROOT/libhc.so"
  exit 0
fi
# Host-only build step; runtime never compiles or generates tiling.
if [ "${1:-}" = "--tiling" ] || [ "${1:-}" = "--draft-vocab-tiling" ] || [ "${1:-}" = "--markov-tiling" ] || [ "${1:-}" = "--draft-down-tiling" ] || [ "${1:-}" = "--source-cube-tiling" ]; then
  TILING_SOURCE=wo_b_tiling.cpp
  PREFIX=
  KEY=m
  ROWS="6 12 18 24 30 36 42 48 54 60 66 72 78 84 90 96"
  if [ "$1" = "--draft-vocab-tiling" ]; then
    TILING_SOURCE=draft_vocab_tiling.cpp
    PREFIX=draft_vocab_
  fi
  if [ "$1" = "--markov-tiling" ]; then
    TILING_SOURCE=markov_tiling.cpp
    PREFIX=markov_
    ROWS="1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16"
  fi
  if [ "$1" = "--draft-down-tiling" ]; then
    TILING_SOURCE=draft_down_tiling.cpp
    PREFIX=draft_down_
  fi
  if [ "$1" = "--source-cube-tiling" ]; then
    TILING_SOURCE=source_cube_tiling.cpp
    PREFIX=source_cube_
    KEY=n
    ROWS="1024 2048"
  fi
  OUT=${2:?tiling output directory required}
  mkdir -p "$OUT"
  OUT=$(cd -- "$OUT" && pwd)
  WORK=$(mktemp -d "$OUT/.wo_b_tiling.XXXXXX")
  trap 'rm -rf -- "$WORK"' EXIT
  export LD_LIBRARY_PATH="$A/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
/usr/bin/g++ -std=c++17 -O2 "$ROOT/$TILING_SOURCE" -o "$WORK/host_tiling" -I${A}/aarch64-linux/asc/include/adv_api/matmul -I${A}/aarch64-linux/asc -I${A}/aarch64-linux/tikcpp/tikcfw -I${A}/include -L${A}/lib64 -ltiling_api -lplatform -ldl -lunified_dlog -lc_sec -lregister
  (cd -- "$WORK" && ./host_tiling)
  for m in $ROWS; do
    test "$(wc -c < "$WORK/${PREFIX}tiling_${KEY}$m.bin")" -eq 200
  done
  for m in $ROWS; do
    mv -- "$WORK/${PREFIX}tiling_${KEY}$m.bin" "$OUT/${PREFIX}tiling_${KEY}$m.bin"
  done
  exit 0
fi
SRC=${1:?source.cpp required}
OUT=${2:?output.so required}
ARCH=dav-c220
CXXINC=$(ls -d "$A"/tools/hcc/aarch64-target-linux-gnu/include/c++/*/ 2>/dev/null | sort -V | tail -1); CXXINC=${CXXINC%/}
# Resolve ARCH by directory+file (avoid silent basename collisions across ops/decode and ops/kernels).
SRC_ABS=$(cd -- "$(dirname -- "$SRC")" && pwd)/$(basename -- "$SRC")
SRC_DIR=$(basename -- "$(dirname -- "$SRC_ABS")")
SRC_BASE=$(basename -- "$SRC_ABS")
if [[ "$SRC_BASE" == *_cube.cpp ]]; then
  ARCH=dav-c220-cube
elif [ "$SRC_DIR" = "decode" ]; then
  case "$SRC_BASE" in
    sampling.cpp|kv_prepare.cpp|hc_finish.cpp|norm.cpp|attention.cpp|hc_project.cpp|w4_prepare.cpp)
      ARCH=dav-c220-vec ;;
  esac
elif [ "$SRC_DIR" = "kernels" ] && [ "$SRC_BASE" = "attention.cpp" ]; then
  # ops/kernels/attention.cpp uses explicit <<<2*b>>> AIV launches + GetBlockNum() for 40-AIV portability.
  ARCH=dav-c220-vec
fi
"$A/tools/ccec_compiler/bin/bisheng" -x cce --cce-aicore-arch="$ARCH" \
  -O2 -std=c++17 -shared -fPIC \
  -I "$A/aarch64-linux/asc" \
  -I $A/aarch64-linux/tikcpp/tikcfw \
  -I $A/aarch64-linux/tikcpp/tikcfw/impl \
  -I $A/aarch64-linux/tikcpp/tikcfw/interface \
  -I $A/aarch64-linux/ascendc/include/basic_api \
  -isystem $CXXINC -isystem $CXXINC/aarch64-target-linux-gnu -isystem $A/tools/hcc/aarch64-target-linux-gnu/include -I $A/include \
  -o "$OUT" "$SRC" \
  -L $A/lib64 -lruntime -lascendcl
echo "built $OUT"
