#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PY="${PY:-$(command -v python)}"
: "${OPENAI_API_KEY:?Set OPENAI_API_KEY}"
: "${DSV41F_WEIGHTS:?Set DSV41F_WEIGHTS}"
: "${DSV41F_RANK_CACHE:?Set DSV41F_RANK_CACHE}"
export PATH="$(dirname "$PY"):/usr/local/cuda/bin:$PATH"
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
export PYTHONPATH=.
export OMP_NUM_THREADS=1
exec 9>/tmp/ljqinfer_dsv41f_service.lock
flock -n 9 || { echo "DSV41F service launcher already running" >&2; exit 1; }
ENGINE_PID=""
HTTP_PID=""
cleanup() {
  trap - EXIT INT TERM
  [ -z "$HTTP_PID" ] || kill -TERM "$HTTP_PID" 2>/dev/null || true
  [ -z "$ENGINE_PID" ] || kill -TERM "$ENGINE_PID" 2>/dev/null || true
  wait || true
}
trap cleanup EXIT INT TERM
"$PY" -m torch.distributed.run --standalone --nproc-per-node=8 -m strategy.decode_worker &
ENGINE_PID=$!
ready=0
for ((i=0; i<1800; i++)); do
  kill -0 "$ENGINE_PID" 2>/dev/null || { echo "Engine exited" >&2; exit 1; }
  if "$PY" -c 'import requests; r=requests.get("http://127.0.0.1:62001/health",timeout=2); assert r.json()["status"]=="ok"' 2>/dev/null; then ready=1; break; fi
  sleep 2
done
[ "$ready" = 1 ] || { echo "Engine readiness timeout" >&2; exit 1; }
"$PY" -m server.server &
HTTP_PID=$!
wait -n "$ENGINE_PID" "$HTTP_PID"
