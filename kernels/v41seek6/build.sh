#!/usr/bin/env bash
# build.sh OUT [SOURCE]: v41seek6.so for the V100 with its digest, or SOURCE under its own name. No card needed; nothing may spill or keep a stack.
set -euo pipefail
source=$(realpath "${2:-$(dirname "$0")/seek6.cu}"); out=$(realpath -m "$1"); mkdir -p "$out"
name=$([ -n "${2:-}" ] && basename "$source" .cu || echo v41seek6)
nvcc --version | grep 'release 12\.' > /dev/null
nvcc -O3 -std=c++17 -Xcompiler=-fPIC,-fvisibility=default -gencode arch=compute_70,code=sm_70 -Xptxas=-v -shared "$source" -o "$out/$name.so" 2> "$out/$name.log" || { cat "$out/$name.log" >&2; exit 1; }
[ "$(grep -c "\b0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads" "$out/$name.log")" = "$(grep -c "Compiling entry function" "$out/$name.log")" ]
sha256sum "$out/$name.so" | cut -d' ' -f1 > "$out/$name.sha256"
