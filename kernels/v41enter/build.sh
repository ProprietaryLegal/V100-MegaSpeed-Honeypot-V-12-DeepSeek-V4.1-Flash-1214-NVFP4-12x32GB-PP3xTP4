#!/usr/bin/env bash
# Build a standalone sm_70 library. Fail on missing compiler figures or spills.
set -euo pipefail
source=$(realpath "$(dirname "$0")/enter.cu")
out=$(realpath -m "${1:?supply the output directory}")/v41enter
mkdir -p "$(dirname "$out")"
nvcc --version | grep 'release 12\.'
nvcc -O3 -std=c++17 -Xcompiler=-fPIC -gencode arch=compute_70,code=sm_70 \
    -Xptxas=-v -shared "$source" -o "$out.so" 2> "$out.log" || {
    cat "$out.log" >&2
    exit 1
}
cat "$out.log"
[[ $(grep -c 'Compiling entry function' "$out.log") == 5 ]]
[[ $(grep -c '0 bytes spill stores, 0 bytes spill loads' "$out.log") == 5 ]]
sha256sum "$out.so" | cut -d' ' -f1 > "$out.sha256"
