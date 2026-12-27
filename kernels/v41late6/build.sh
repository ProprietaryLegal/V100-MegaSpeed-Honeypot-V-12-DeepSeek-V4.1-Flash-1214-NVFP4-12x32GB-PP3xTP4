#!/usr/bin/env bash
# build.sh OUT [FOLDER NAME]: v41late6.so for the V100 with its digest: this folder's settle, and choose6 and turn6 with a block more.
# FOLDER: a csrc/ with other sources, whose library is NAME.so. CHOOSE=v41unit6 with NAME v41unit6: VLLM_V41_UNIT6's.
# FLAGS: -DSAYS for a settle that says when a wait ends. EVICT=1: VLLM_V41_EVICT6's build, NAME_evict.so. No card needed; nothing may spill.
set -euo pipefail
from=$(realpath "${2:-$(dirname "$0")/..}"); name=${3:-v41late6}${EVICT:+_evict}; out=$(realpath -m "$1"); mkdir -p "$out"
nvcc --version | grep 'release 12\.' > /dev/null
nv=(nvcc -O3 -std=c++17 "-Xcompiler=-fPIC,-fvisibility=default" -gencode "arch=compute_70,code=sm_70" -Xptxas=-v -DLATE6 ${EVICT:+-DV41_EVICT} ${FLAGS:-} -I "$from/v41late6")
: > "$out/$name.log"
for part in v41late6/settle "${CHOOSE:-v41choose6}/choose6" v41turn6/turn6; do
  "${nv[@]}" -c "$from/$part.cu" -o "$out/$name.$(basename "$part").o" 2>> "$out/$name.log" || { cat "$out/$name.log" >&2; exit 1; }
done
nvcc -shared "$out/$name".{settle,choose6,turn6}.o -o "$out/$name.so"; rm "$out/$name".{settle,choose6,turn6}.o
[ "$(grep -c "0 bytes spill stores, 0 bytes spill loads" "$out/$name.log")" = "$(grep -c "Compiling entry function" "$out/$name.log")" ]
sha256sum "$out/$name.so" | cut -d' ' -f1 > "$out/$name.sha256"
