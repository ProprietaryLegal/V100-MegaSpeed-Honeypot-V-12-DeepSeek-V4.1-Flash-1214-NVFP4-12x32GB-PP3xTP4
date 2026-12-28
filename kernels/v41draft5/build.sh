#!/usr/bin/env bash
# build.sh OUT [one] [cpu] [SOURCE]: v41draft5.so, the drafter's kernels for the V100, with its digest. No card needed; nothing may spill.
# one: for tests on one card, whose waiting threads send the other three cards' packets themselves. cpu: the same text as a library for the processor.
# SOURCE: that file alone as a library under its own name: a test's changed copy, with a changed shared.h beside it or not.
set -euo pipefail
here=$(dirname "$(realpath "$0")"); mkdir -p "$1"; out=$(realpath "$1"); shift
cpu= flags=(); if [ "${1:-}" = one ]; then flags=(-DONE_CARD); shift; fi; if [ "${1:-}" = cpu ]; then cpu=1; shift; fi
if [ -n "${1:-}" ]; then sources=("$(realpath "$1")"); name=$(basename "$1" .cu); else sources=("$here"/{attend,settle,open,down,guess,round}.cu); name=v41draft5; fi
work=$out/$name.parts; mkdir -p "$work"  # what each source became; it stays
parts=(); jobs=()
for source in "${sources[@]}"; do
  part=$work/$(basename "$source" .cu); parts+=("$part.o")
  if [ -n "$cpu" ]; then
    python3 - "$source" "$part.cpp" <<'PY'
import re, sys
text = open(sys.argv[1]).read()
text, n = re.subn(r"([\w<>]+)<<<(.*?), (\w+), [^<>]*?, stream>>>\((.*?)\);", r"cpu::launch(\2, \3, [&] { \1(\4); });", text)
if n != text.count("cudaGetLastError()") or "<<<" in text: raise SystemExit(f"{sys.argv[1]}: {n} launches found, not all")
open(sys.argv[2], "w").write(text)
PY
    g++ -O2 -march=native -ffp-contract=off -std=c++20 -pthread -fPIC -Wno-attributes -Wno-unknown-pragmas -I "$here/on_cpu" -I "$(dirname "$source")" -I "$here" "${flags[@]}" -c "$part.cpp" -o "$part.o" & jobs+=($!)
  else
    nvcc -O3 -std=c++17 -gencode arch=compute_70,code=sm_70 -I "$here" -Xcompiler=-fPIC,-fvisibility=default -Xptxas=-v "${flags[@]}" -c "$source" -o "$part.o" 2> "$part.log" & jobs+=($!)
  fi
done
bad=0; for job in "${jobs[@]}"; do wait "$job" || bad=1; done
if [ -n "$cpu" ]; then [ $bad = 0 ]; exec g++ -shared -pthread "${parts[@]}" -o "$out/$name.so"; fi
cat "${parts[@]/%.o/.log}" > "$out/$name.log"; [ $bad = 0 ] || { cat "$out/$name.log" >&2; exit 1; }
nvcc --version | grep 'release 12\.' > /dev/null
[ "$(grep -c "0 bytes spill stores, 0 bytes spill loads" "$out/$name.log")" = "$(grep -c "Compiling entry function" "$out/$name.log")" ]
nvcc -shared "${parts[@]}" -o "$out/$name.so"
sha256sum "$out/$name.so" | cut -d' ' -f1 > "$out/$name.sha256"
