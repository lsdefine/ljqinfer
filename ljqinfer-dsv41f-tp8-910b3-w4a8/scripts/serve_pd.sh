#!/usr/bin/env bash
# Disaggregated serving stack for ljqinfer-dsv41f: a prefill node serves the API,
# a decode node only decodes.  Each node rendezvouses with itself -- its torchrun
# world is its own eight ranks and nothing more.  The nodes find each other over
# the control socket, and a request's closure rides a two-rank HCCL domain built
# from root info passed along that socket.  So the launches are independent: the
# order they start in does not matter and neither has to wait for the other to
# be told how big the world is.
#   prefill node (+ front-end):    ./scripts/serve_pd.sh start prefill   (or 0)
#   decode node:                   ./scripts/serve_pd.sh start decode    (or 1)
#   single host, no hand-off:      ./scripts/serve_pd.sh start solo
#   either host:                   ./scripts/serve_pd.sh stop|status
set -o pipefail

ROOT=/data/ljqinfer_dsv41f_tp8
LOGS=/data/logs
# A node's rendezvous never leaves the box: the world it joins is its own.
MASTER=127.0.0.1
MASTER_PORT=29581
FRONT_PORT=8000
ENV_SH=/data/apps/ascend-cann9/env.sh

# The role is a launch choice, not a position in a shared world.  The old 0/1
# still work so the habit and the log names survive.
case "${2:-0}" in
  0|prefill) ROLE=prefill; NODE=0 ;;
  1|decode)  ROLE=decode;  NODE=1 ;;
  solo)      ROLE=solo;    NODE=0 ;;
  *) echo "usage: $0 start|stop|status [prefill|decode|solo]"; exit 2 ;;
esac
LOG=$LOGS/pd_node$NODE.log
FRONT_LOG=$LOGS/api_front.log

start_engine() {
  # Source once: both the engine and HTTP frontend inherit this environment.
  set +u; . "$ENV_SH" || return 1
  export LD_LIBRARY_PATH=${LD_LIBRARY_PATH#/data/apps/cann_compat:}
  export LJQINFER_TOKENIZER="${MODEL_ROOT:?Set MODEL_ROOT}/tokenizer.json"
  test -r "$LJQINFER_TOKENIZER" || { echo "missing tokenizer: $LJQINFER_TOKENIZER" >&2; return 1; }
  mkdir -p "$LOGS"
  rm -f /root/.cache/torch_extensions/*/lock 2>/dev/null
  cd "$ROOT" || exit 1
  TASK_QUEUE_ENABLE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONPATH="$ROOT" \
  GLOO_SOCKET_IFNAME=bond0 TP_SOCKET_IFNAME=bond0 \
    setsid nohup torchrun --nnodes=1 --nproc_per_node=8 \
      --master_addr="$MASTER" --master_port="$MASTER_PORT" \
      -m strategy.decode_worker --role "$ROLE" > "$LOG" 2>&1 < /dev/null &
  echo "$ROLE node launching, log: $LOG"
  want=ENGINE_READY
  [ "$ROLE" != decode ] || want=DECODE_READY
  # The engine waits for its peer without a deadline, so this script must not
  # impose one of its own: a gap between the two launches is deployment, not
  # failure.  We give up only once the engine itself is gone.
  waited=0
  while :; do
    sleep 2
    waited=$((waited + 2))
    if grep -q "$want" "$LOG" 2>/dev/null; then echo "$want"; return 0; fi
    if ! pgrep -f '[s]trategy.decode_worker' > /dev/null 2>&1; then
      echo "engine exited before $want, see $LOG"; return 1
    fi
    [ $((waited % 60)) -ne 0 ] || echo "still waiting for $want (${waited}s)"
  done
}

start_front() {
  cd "$ROOT" || exit 1
  PYTHONPATH="$ROOT" setsid nohup python3 -m server.server > "$FRONT_LOG" 2>&1 < /dev/null &
  for _ in $(seq 1 30); do
    sleep 2
    if curl -sf -m 2 "http://127.0.0.1:$FRONT_PORT/health" > /dev/null; then
      echo "front ready on :$FRONT_PORT"; return 0
    fi
  done
  echo "front not ready, see $FRONT_LOG"
  return 1
}

case "${1:-status}" in
  start)
    start_engine || exit 1
    if [ "$ROLE" != decode ]; then start_front; fi ;;
  stop)
    pkill -f '[t]orch.distributed.run'
    pkill -f '[t]orchrun'
    pkill -f '[s]trategy.decode_worker'
    pkill -f '[s]erver.server'
    sleep 2
    rm -f /root/.cache/torch_extensions/*/lock 2>/dev/null
    echo stopped ;;
  status)
    echo -n "front : "; curl -sf -m 2 "http://127.0.0.1:$FRONT_PORT/health" || echo down; echo
    pgrep -fc '[s]trategy.decode_worker' | sed 's/^/engine ranks: /' ;;
  *) echo "usage: $0 start|stop|status [prefill|decode|solo]"; exit 2 ;;
esac
