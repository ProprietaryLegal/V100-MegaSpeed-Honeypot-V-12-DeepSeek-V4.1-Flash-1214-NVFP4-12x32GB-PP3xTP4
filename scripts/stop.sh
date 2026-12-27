#!/usr/bin/env bash
# stop.sh: end the server that scripts/start.sh started, and wait until its cards are free.
source "$(dirname "$0")/common.sh"
if pid=$(server); then
  log=$BUILD_DIR/run/server.log
  at=$HOST
  [ "$at" != 0.0.0.0 ] || at=127.0.0.1
  saving=0
  if grep -zqx 'VLLM_V41_STORE=1' "/proc/$pid/environ"; then
    saving=1
    folder=$STORE_DIR
    writers=12
    if grep -zqx 'VLLM_V41_PP_DIAGNOSTIC_LAYOUT=1' "/proc/$pid/environ"; then
      folder=$STORE_DIR-five-stages
      writers=20
    fi
    "$PY" -IB "$ROOT/scripts/store_wait.py" "http://$at:$PORT" "$folder" "$log" "$writers"
  else
    [ "$?" = 1 ] || die "cannot read server settings"
  fi
  kill -TERM -- "-$pid"
  for _ in $(seq 120); do pgrep -g "$pid" > /dev/null || break; sleep 1; done
  if pgrep -g "$pid" > /dev/null; then die "it has not ended after two minutes: process group $pid. Check pending saves in $log before taking further action."; fi
  if [ "$saving" = 1 ]; then
    "$PY" -IB "$ROOT/scripts/check_workers.py" stop "$log"
  fi
  say "stopped"
else say "no server of this folder is running"; fi
rm -f "$BUILD_DIR/run/server.pid"
# The MPS service of the five-stage layout outlives a server that ended by itself.
mps=$BUILD_DIR/run/mps
if [ "$(cat "/proc/$(cat "$mps/nvidia-cuda-mps-control.pid" 2> /dev/null)/comm" 2> /dev/null)" = nvidia-cuda-mps ]; then
  echo "quit -t 30" | CUDA_MPS_PIPE_DIRECTORY=$mps nvidia-cuda-mps-control; say "the MPS service of the five-stage layout ended"
fi
