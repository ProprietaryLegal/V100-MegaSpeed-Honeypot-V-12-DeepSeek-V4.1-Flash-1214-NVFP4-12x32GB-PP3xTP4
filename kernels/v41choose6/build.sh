#!/usr/bin/env bash
# build.sh OUT [SOURCE]: v41choose6.so for the V100 with its digest, or SOURCE under its own name. No card needed; nothing may spill.
# PLAN=1: v41plan6.so, the same source with a settle's coefficients (LATE6) and the experts' plan (PLAN6), both where they are asked for.
set -euo pipefail
source=$(realpath "${2:-$(dirname "$0")/choose6.cu}"); out=$(realpath -m "$1"); mkdir -p "$out"
own=v41choose6; more=(); [ -z "${PLAN:-}" ] || { own=v41plan6; more=(-DLATE6 -DPLAN6 "-I$(realpath "$(dirname "$0")")"); }
name=$([ -n "${2:-}" ] && basename "$source" .cu || echo "$own")
nvcc --version | grep 'release 12\.' > /dev/null
nvcc -O3 -std=c++17 -Xcompiler=-fPIC,-fvisibility=default -gencode arch=compute_70,code=sm_70 -Xptxas=-v ${PER:+-DPER=$PER} "${more[@]}" -shared "$source" -o "$out/$name.so" 2> "$out/$name.log" || { cat "$out/$name.log" >&2; exit 1; }
[ "$(grep -c "0 bytes spill stores, 0 bytes spill loads" "$out/$name.log")" = "$(grep -c "Compiling entry function" "$out/$name.log")" ]
sha256sum "$out/$name.so" | cut -d' ' -f1 > "$out/$name.sha256"
