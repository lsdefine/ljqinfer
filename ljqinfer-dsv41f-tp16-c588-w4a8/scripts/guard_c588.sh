#!/bin/bash
# Foreground watchdog; signal only the dedicated MPI process group on loss.
set -eu
health(){ local snapshot; snapshot=$(timeout 8 mx-smi) && ! grep -q 'Not Available' <<<"$snapshot" && [[ $(grep -c '| Available ' <<<"$snapshot") == 8 ]] && { [[ ${1:-run} != idle ]] || grep -qi "no process found" <<<"$snapshot"; }; }
[[ $(hostname) =~ ^pm-7628(000[123])?$ ]] && health idle || { echo 'device gate refused launch' >&2; exit 75; }
setsid "$@" & job=$!
stop(){ kill -TERM -- "-$job" 2>/dev/null || true; }
trap 'stop; exit 75' HUP INT TERM
while kill -0 "$job" 2>/dev/null; do
 if ! health; then echo 'device gate lost: stopping workload' >&2; stop; wait "$job" || :; exit 75; fi
 sleep 1
done
wait "$job"
health idle || { echo "post-run device gate failed" >&2; exit 75; }
