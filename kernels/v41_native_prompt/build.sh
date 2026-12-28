#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# build.sh OUT, CUDA 12.8. No card access.
set -euo pipefail
here=$(realpath "$(dirname "$0")")
mkdir -p "$1"
out=$(realpath "$1")/v41_native_prompt
nvcc --version | grep 'release 12\.8,'
nvcc -O3 -std=c++17 -Xcompiler=-fPIC -gencode arch=compute_70,code=sm_70 \
    -Xptxas=-v -shared "$here/native_prompt.cu" -Xlinker -Bsymbolic \
    -o "$out.so" 2>&1 | tee "$out.log"
if [[ $(grep -c 'Compiling entry function' "$out.log") != 6 ||
      $(grep -c '0 bytes spill stores, 0 bytes spill loads' "$out.log") != 6 ]]; then
    echo "expected six spill-free SM70 entries" >&2
    exit 1
fi
sha256sum "$out.so" | cut -d' ' -f1 | tee "$out.sha256"
