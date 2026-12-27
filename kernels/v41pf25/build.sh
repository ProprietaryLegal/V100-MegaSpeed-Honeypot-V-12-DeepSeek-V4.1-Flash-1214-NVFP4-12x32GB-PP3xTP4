#!/usr/bin/env bash
# build.sh OUT attn|norm [BREAK]: v41pf25_NAME.so for the V100 with its digest; BREAK 1 to 7 (norm: 6): NAME-broken-N.so, a build that must fail its test.
# No card needed; nothing may spill.
set -euo pipefail
here=$(realpath "$(dirname "$0")"); out=$(realpath -m "$1"); name=$2; b=${3:-0}; mkdir -p "$out"
so=v41pf25_$name; [ "$b" = 0 ] || so=$name-broken-$b
nvcc --version | grep 'release 12\.' > /dev/null
nvcc -O3 -std=c++17 -DBREAK="$b" -Xcompiler=-fPIC -gencode arch=compute_70,code=sm_70 -Xptxas=-v -shared "$here/$name.cu" -o "$out/$so.so" 2> "$out/$so.log" || { cat "$out/$so.log" >&2; exit 1; }
[ "$(grep -c "0 bytes spill stores, 0 bytes spill loads" "$out/$so.log")" = "$(grep -c "Compiling entry function" "$out/$so.log")" ]
sha256sum "$out/$so.so" | cut -d' ' -f1 > "$out/$so.sha256"
