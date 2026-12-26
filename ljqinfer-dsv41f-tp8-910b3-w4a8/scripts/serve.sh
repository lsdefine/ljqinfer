#!/usr/bin/env bash
# Two-stage serving stack for ljqinfer-dsv41f (TP8 on Atlas 800 A2).
#   bash scripts/serve.sh check|start|stop|status
# Stage 1: torchrun engine, 8 ranks; rank0 exposes the private RPC on 127.0.0.1:62001.
# Stage 2: protocol front-end (Anthropic /v1/messages + OpenAI /v1/chat/completions) on 0.0.0.0:8000.
# NOTE: the engine MUST be launched as a module (-m strategy.decode_worker).  Launching the
# file by path puts strategy/ itself on sys.path, so "import strategy.cold_kv" fails with
# "'strategy' is not a package".
set -uo pipefail
ROOT=$(cd -- "$(dirname -- "$0")/.." && pwd -P) || exit 1
LOGS=/data/logs
ENGINE_LOG=$LOGS/engine_serve.log
FRONT_LOG=$LOGS/api_front.log
ENGINE_URL=http://127.0.0.1:62001/health
FRONT_PORT=8000
ENV_SH=/data/apps/ascend-cann9/env.sh

start_engine() {
  # Source once: both the engine and HTTP frontend inherit this environment.
  set +u; . "$ENV_SH" || return 1
  export LD_LIBRARY_PATH=${LD_LIBRARY_PATH#/data/apps/cann_compat:}
  export LJQINFER_ROUTED_GMM=nz
  export LJQINFER_TOKENIZER="${MODEL_ROOT:?Set MODEL_ROOT}/tokenizer.json"
  test -r "$LJQINFER_TOKENIZER" || { echo "missing tokenizer: $LJQINFER_TOKENIZER" >&2; return 1; }

  set -u
  mkdir -p "$LOGS" || return 1
  cd "$ROOT" || exit 1
  TASK_QUEUE_ENABLE=${LJQ_TQE:-1} OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONPATH="$ROOT" \
    setsid nohup torchrun --nproc_per_node=8 --master_port=29571 \
    -m strategy.decode_worker --role solo > "$ENGINE_LOG" 2>&1 < /dev/null &
  local engine_pid=$!
  echo "engine launching, log: $ENGINE_LOG"
  for _ in $(seq 1 240); do
    sleep 5
    kill -0 "$engine_pid" 2>/dev/null || break
    if grep -q ENGINE_READY "$ENGINE_LOG" && curl -fs --max-time 2 "$ENGINE_URL" >/dev/null; then
      echo ENGINE_READY; return 0
    fi
  done
  echo "engine failed to report ENGINE_READY; see $ENGINE_LOG"; return 1
}

start_front() {
  cd "$ROOT" || exit 1
  PYTHONPATH="$ROOT" setsid nohup python3 -m server.server > "$FRONT_LOG" 2>&1 < /dev/null &
  local front_pid=$!
  for _ in $(seq 1 20); do
    sleep 2
    kill -0 "$front_pid" 2>/dev/null || break
    curl -sf -m 2 "http://127.0.0.1:$FRONT_PORT/health" > /dev/null && { echo "front ready on :$FRONT_PORT"; return 0; }
  done
  echo "front-end failed to answer /health; see $FRONT_LOG"; return 1
}

owned() {
  local pid
  for pid in $(pgrep -f '[s]trategy.decode_worker|[s]erver.server' || :); do
    [[ $(readlink /proc/$pid/cwd) == "$ROOT" ]] && echo "$pid"
  done
  return 0
}

check() {
  local sockets file cache=/dev/shm/ljqinfer_dsv41f_tp8/wcache_1214_nz_v3
  sockets=$(ss -Hltn '( sport = :8000 or sport = :62001 or sport = :29571 )') || return 1
  if [[ -n $sockets ]] || pgrep -f '[s]trategy.decode_worker|[s]erver.server' >/dev/null; then
    echo 'BUSY: drain and stop the other stack first' >&2; return 3
  fi
  for file in "${MODEL_ROOT:?Set MODEL_ROOT}/tokenizer.json" "$cache/host.json" "$cache"/rank{0..7}.json; do
    test -s "$file" || { echo "missing: $file" >&2; return 1; }
  done
  (cd "$ROOT" && sha256sum --quiet -c scripts/ops_1m.sha256) || return 1
}

case "${1:-status}" in
  check) check ;;
  start)
    exec 9>/run/lock/ljqinfer.lock || exit 1
    flock -n 9 || exit 3
    check || exit $?
    start_engine 9>&- && start_front 9>&- ;;
  stop)
    for pid in $(owned); do
      [[ $(readlink /proc/$pid/cwd) == "$ROOT" ]] || continue
      if grep -aqE 'torchrun|server[.]server' /proc/$pid/cmdline; then kill -TERM "$pid"; fi
    done ;;
  status)
    pids=$(owned)
    if [[ -z $pids ]]; then echo 'ljqinfer TP8: stopped'; exit 0; fi
    echo "ljqinfer TP8 pids: $pids"
    curl -fsSm2 "$ENGINE_URL" && curl -fsSm2 "http://127.0.0.1:$FRONT_PORT/health" ;;
  *) echo "usage: $0 check|start|stop|status"; exit 2 ;;
esac
