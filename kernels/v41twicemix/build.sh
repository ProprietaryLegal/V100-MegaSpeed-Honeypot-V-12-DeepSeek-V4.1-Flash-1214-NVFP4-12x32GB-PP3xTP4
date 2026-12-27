#!/usr/bin/env bash
# build.sh OUT [n]: v41twicemix.so for the V100 with its digest; with n the form that is broken on purpose in that way (tmN.so). No card needed; nothing may spill.
set -euo pipefail
source=$(realpath "$(dirname "$0")/mix.cu"); out=$(realpath -m "$1"); mkdir -p "$out"; name=v41twicemix; [ -z "${2:-}" ] || name=tm$2
nvcc --version | grep 'release 12\.' > /dev/null
nvcc -O3 -std=c++17 -Xcompiler=-fPIC,-fvisibility=default -gencode arch=compute_70,code=sm_70 -Xptxas=-v ${2:+-DBREAK=$2} -shared "$source" -o "$out/$name.so" 2> "$out/$name.log" || { cat "$out/$name.log" >&2; exit 1; }
[ "$(grep -c "0 bytes spill stores, 0 bytes spill loads" "$out/$name.log")" = "$(grep -c "Compiling entry function" "$out/$name.log")" ]
sha256sum "$out/$name.so" | cut -d' ' -f1 > "$out/$name.sha256"
