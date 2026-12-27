#!/usr/bin/env bash
# build.sh OUT [SOURCE]: v41quick6.so for the V100 with its digest, or SOURCE under its own name. No card needed; nothing may spill.
# It has the block for a settle's coefficients (LATE6), which runs where the launch is given a settle. STAMPS=1: a clock in every block in place of it.
set -euo pipefail
here=$(realpath "$(dirname "$0")"); source=$(realpath "${2:-$here/quick6.cu}"); out=$(realpath -m "$1"); mkdir -p "$out"
name=$([ -n "${2:-}" ] && basename "$source" .cu || echo v41quick6); more=-DLATE6; [ -z "${STAMPS:-}" ] || more=-DSTAMPS
nvcc --version | grep 'release 12\.' > /dev/null
nvcc -O3 -std=c++17 -Xcompiler=-fPIC,-fvisibility=default -gencode arch=compute_70,code=sm_70 -Xptxas=-v $more "-I$here" -shared "$source" -o "$out/$name.so" 2> "$out/$name.log" || { cat "$out/$name.log" >&2; exit 1; }
[ "$(grep -c "0 bytes spill stores, 0 bytes spill loads" "$out/$name.log")" = "$(grep -c "Compiling entry function" "$out/$name.log")" ]
sha256sum "$out/$name.so" | cut -d' ' -f1 > "$out/$name.sha256"
