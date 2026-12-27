#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""build.py OUT: v41dk23_ops.so, the drafter's kernels with their torch operators, and its digest. Run by build.sh, with the interpreter that will load it."""

import hashlib
import os
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from torch.utils.cpp_extension import load

HERE = Path(__file__).resolve().parent
KERNELS = ("dense8.cu", "attend.cu", "experts.cu", "open.cu", "transition.cu", "accept.cu", "tokens.cu", "settle6.cu", "attend6.cu")


def main() -> None:
    out, marked = Path(sys.argv[1]).resolve(), "EVICT" in os.environ
    name = f"v41dk23_ops{'_evict' if marked else ''}"
    os.environ["TORCH_CUDA_ARCH_LIST"] = "7.0"
    os.environ.setdefault("MAX_JOBS", "4")
    with TemporaryDirectory(dir=out) as folder:
        load(
            name=name,
            sources=[str(HERE / part) for part in (*KERNELS, "binding.cpp", "binding6.cpp")],
            build_directory=folder,
            extra_cflags=["-O3", "-Werror=return-type", "-fvisibility=hidden"],
            extra_cuda_cflags=["-O3", "--diag-error=940", "-Xcompiler=-Werror=return-type", "-Xptxas=-v", "-lineinfo", "-Xcompiler=-fvisibility=hidden", *(["-DV41_EVICT"] if marked else [])],
            is_python_module=False,
            verbose=True,
        )
        library = Path(shutil.move(Path(folder) / f"{name}.so", out / f"{name}.so"))
    library.with_suffix(".sha256").write_text(hashlib.sha256(library.read_bytes()).hexdigest() + "\n")


if __name__ == "__main__":
    main()
