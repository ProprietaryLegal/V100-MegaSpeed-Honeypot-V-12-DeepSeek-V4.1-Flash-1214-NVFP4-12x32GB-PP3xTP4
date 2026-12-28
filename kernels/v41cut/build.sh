#!/usr/bin/env bash
# build.sh OUT [SOURCE]: v41cut.so for the V100 with its digest, or SOURCE under its own name (then DEFINES as well). No card needed; nothing may spill.
# CUTLASS_INCLUDE names the include folder of NVIDIA CUTLASS v4.4.2, the version CMakeLists.txt pins; without it, that version is fetched beside OUT.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P); source=$(realpath "${2:-$here/cut.cu}"); out=$(realpath -m "$1"); mkdir -p "$out"
name=${NAME:-$([ -n "${2:-}" ] && basename "$source" .cu || echo v41cut)}
if [ -z "${CUTLASS_INCLUDE:-}" ]; then
  CUTLASS_INCLUDE=$out/cutlass-v4.4.2/include
  if [ ! -s "$CUTLASS_INCLUDE/cutlass/cutlass.h" ]; then
    mkdir -p "$out/cutlass-v4.4.2"
    curl -sSfL https://github.com/NVIDIA/cutlass/archive/refs/tags/v4.4.2.tar.gz -o "$out/cutlass-v4.4.2.tar.gz"
    echo "ef62816841b8cbcd0ed3ec45d3ab56cf67d569a0f39329b43eeeebea86f58473  $out/cutlass-v4.4.2.tar.gz" | sha256sum -c --quiet
    tar -xzf "$out/cutlass-v4.4.2.tar.gz" -C "$out/cutlass-v4.4.2" --strip-components=1 cutlass-4.4.2/include cutlass-4.4.2/LICENSE.txt
  fi
fi
for n in "MAJOR 4" "MINOR 4" "PATCH 2"; do grep -q "define CUTLASS_$n\$" "$CUTLASS_INCLUDE/cutlass/version.h" || { echo "build: $CUTLASS_INCLUDE is not CUTLASS 4.4.2" >&2; exit 1; }; done
nvcc --version | grep 'release 12\.' > /dev/null
# shellcheck disable=SC2086
nvcc -O3 -std=c++17 -Xcompiler=-fPIC,-fvisibility=default -gencode arch=compute_70,code=sm_70 -Xptxas=-v -w -isystem "$CUTLASS_INCLUDE" ${DEFINES:-} -shared "$source" -o "$out/$name.so" 2> "$out/$name.log" || { cat "$out/$name.log" >&2; exit 1; }
[ "$(grep -c "0 bytes spill stores, 0 bytes spill loads" "$out/$name.log")" = "$(grep -c "Compiling entry function" "$out/$name.log")" ]
sha256sum "$out/$name.so" | cut -d' ' -f1 > "$out/$name.sha256"
