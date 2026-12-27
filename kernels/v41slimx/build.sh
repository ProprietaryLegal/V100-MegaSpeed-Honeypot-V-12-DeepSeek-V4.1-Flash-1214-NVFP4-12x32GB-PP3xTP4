#!/usr/bin/env bash
# build.sh OUT: v41slimx.so for the V100 with its digest, from the source that serves; with EVICT=1 v41slimx_evict.so, VLLM_V41_EVICT6's.
# No card needed; nothing may spill.
set -euo pipefail
here=$(realpath "$(dirname "$0")"); out=$(realpath -m "$1"); name=v41slimx${EVICT:+_evict}; mkdir -p "$out"
nvcc --version | grep 'release 12\.' > /dev/null
nvcc -O3 -std=c++17 ${EVICT:+-DV41_EVICT} -Xcompiler=-fPIC,-fvisibility=default -gencode arch=compute_70,code=sm_70 -I "$here" -Xptxas=-v -shared "$here/slim_experts.cu" -o "$out/$name.so" 2> "$out/$name.log" || { cat "$out/$name.log" >&2; exit 1; }
[ "$(grep -c "0 bytes spill stores, 0 bytes spill loads" "$out/$name.log")" = "$(grep -c "Compiling entry function" "$out/$name.log")" ]
sha256sum "$out/$name.so" | cut -d' ' -f1 > "$out/$name.sha256"
