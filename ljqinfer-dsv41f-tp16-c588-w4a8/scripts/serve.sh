#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."; root=$(pwd -P); R=$root/build/run; LOGS=${LJQINFER_LOG_DIR:-$root/logs}; mkdir -p "$R" "$LOGS"; ENGINE_LOG="$LOGS/engine_serve.log"; FRONT_LOG="$LOGS/api_front.log"; exec 8>"$R/control.lock";flock -n 8 || exit 75
ENGINE_PORT=62001; FRONT_PORT=${PORT:-8000}; [[ $FRONT_PORT = 8000 ]] || { echo "standard server listens on 8000" >&2; exit 2; }
export MODEL_ROOT=${MODEL_ROOT:-$HOME/models/DeepSeek-V4.1-Flash-1214-w4a8-Ascend} LJQINFER_TOKENIZER=${MODEL_ROOT:-$HOME/models/DeepSeek-V4.1-Flash-1214-w4a8-Ascend}/tokenizer.json
py=${PYTHON:-$HOME/py310_maca/bin/python3};export PYTHONPATH="$root:$root/build/pydeps" OMP_NUM_THREADS=1 USE_LIBUV=0 MACA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
owned(){ local pid;read -r pid < "$R/$1.pid" 2>/dev/null || return 1;[[ $(readlink -f /proc/$pid/cwd) == "$root" ]] && tr '\0' ' ' </proc/$pid/cmdline|grep -Fq -- "$2"; }
stop_one(){ if owned "$1" "$2";then kill -TERM "$(cat "$R/$1.pid")";for i in $(seq 1 24);do owned "$1" "$2" || return 0;sleep 1;done;return 1;fi; }
stop_all(){ stop_one front 'server.server';stop_one engine 'scripts/guard_c588.sh'; }
ready(){ sleep 1;for i in $(seq 1 "$4");do owned "$1" "$2" || return 1;if curl -fsS --max-time 1 "http://127.0.0.1:$3/health" >/dev/null 2>&1;then [[ -z "${5:-}" ]] || grep -Eq "$5" "$6" 2>/dev/null && return 0;fi;sleep 1;done;return 1; }
case ${1:-status} in
start) test -s build/native.sha256 && sha256sum --quiet -c build/native.sha256 || exit 2
 for p in "$ENGINE_PORT" "$FRONT_PORT";do ! ss -H -ltn "sport = :$p"|grep -q . || { echo "port busy: $p";exit 75;};done
 source /etc/profile; module load maca/3.10.0 maca/ompi; r=$(mktemp -d "$R/session.XXXXXX");trap 'stop_all' ERR
 nohup bash scripts/guard_c588.sh mpirun --bind-to none -np 16 "$py" -m strategy.decode_worker "$MODEL_ROOT" "$r/store" 8>&- >"$ENGINE_LOG" 2>&1 </dev/null & echo $! >"$R/engine.pid"
 ready engine scripts/guard_c588.sh "$ENGINE_PORT" 320 '^ENGINE_READY ' "$ENGINE_LOG"
 nohup "$py" -m server.server 8>&- >"$FRONT_LOG" 2>&1 </dev/null & echo $! >"$R/front.pid";ready front server.server "$FRONT_PORT" 20;;
stop) stop_all;;
status) owned engine scripts/guard_c588.sh && owned front server.server && curl -fsS --max-time 2 "http://127.0.0.1:$ENGINE_PORT/health" && curl -fsS --max-time 2 "http://127.0.0.1:$FRONT_PORT/health";;
*) exit 64;;esac
