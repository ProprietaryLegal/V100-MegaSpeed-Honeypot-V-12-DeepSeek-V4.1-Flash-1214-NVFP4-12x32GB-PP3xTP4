#!/usr/bin/env bash
# build.sh OUT: v41dk23_ops.so for the V100, the drafter's kernels with their torch operators, and its digest, from the source that serves; with
# EVICT=1 v41dk23_ops_evict.so, VLLM_V41_EVICT6's. PYTHON: the interpreter that will load it, for its torch. No card needed; nothing may spill.
set -euo pipefail
here=$(realpath "$(dirname "$0")"); out=$(realpath -m "$1"); name=v41dk23_ops${EVICT:+_evict}; mkdir -p "$out"
nvcc --version | grep 'release 12\.' > /dev/null
CUDA_VISIBLE_DEVICES= "${PYTHON:-python3}" "$here/build.py" "$out" > "$out/$name.log" 2>&1 || { tail -n 40 "$out/$name.log" >&2; exit 1; }
[ "$(grep -c "0 bytes spill stores, 0 bytes spill loads" "$out/$name.log")" = "$(grep -c "Compiling entry function" "$out/$name.log")" ]
