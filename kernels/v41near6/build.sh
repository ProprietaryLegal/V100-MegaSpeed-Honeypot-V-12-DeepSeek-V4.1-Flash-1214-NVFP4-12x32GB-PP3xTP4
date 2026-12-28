#!/usr/bin/env bash
# build.sh OUT [SOURCE]: v41near6.so for the V100 with its digest, or SOURCE under its own name. No card needed; nothing may spill.
set -euo pipefail
here=$(realpath "$(dirname "$0")"); source=$(realpath "${2:-$here/near6.cu}"); out=$(realpath -m "$1"); mkdir -p "$out"
name=$([ -n "${2:-}" ] && basename "$source" .cu || echo v41near6)
nvcc --version | grep 'release 12\.' > /dev/null
nvcc -O3 -std=c++17 -Xcompiler=-fPIC,-fvisibility=default -gencode arch=compute_70,code=sm_70 -Xptxas=-v -I "$here" -shared "$source" -o "$out/$name.so" 2> "$out/$name.log" || { cat "$out/$name.log" >&2; exit 1; }
grep -q "0 bytes spill stores, 0 bytes spill loads" "$out/$name.log"; ! grep -E "[1-9][0-9]* bytes spill" "$out/$name.log" || exit 1
sha256sum "$out/$name.so" | cut -d' ' -f1 > "$out/$name.sha256"
