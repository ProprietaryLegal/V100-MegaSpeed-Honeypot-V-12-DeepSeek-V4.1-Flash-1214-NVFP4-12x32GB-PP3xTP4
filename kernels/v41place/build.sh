#!/usr/bin/env bash
# build.sh OUT [BREAK]: v41place.so for the V100 with its digest, or the build broken on purpose number BREAK as OUT/bBREAK.so. No card needed; nothing may spill.
set -euo pipefail
source=$(dirname "$(realpath "$0")")/place.cu; out=$(realpath -m "$1"); b=${2:-0}; mkdir -p "$out"
name=$([ "$b" = 0 ] && echo v41place || echo "b$b")
nvcc --version | grep 'release 12\.' > /dev/null
nvcc -O3 -std=c++17 -DXBREAK="$b" ${PLACE_FLAGS:-} -Xcompiler=-fPIC,-fvisibility=default -gencode arch=compute_70,code=sm_70 -Xptxas=-v -shared "$source" -o "$out/$name.so" 2> "$out/$name.log" || { cat "$out/$name.log" >&2; exit 1; }
[ "$(grep -c "0 bytes spill stores, 0 bytes spill loads" "$out/$name.log")" = "$(grep -c "Compiling entry function" "$out/$name.log")" ]
sha256sum "$out/$name.so" | cut -d' ' -f1 > "$out/$name.sha256"
