// SPDX-License-Identifier: Apache-2.0
// VLLM_V41_CUTLASS: a prompt step's FP16 multiplies by NVIDIA CUTLASS programs of our choice, where cuBLAS picks its own from the shape.
//
// out[m, n] = x[m, k] w[k, n], all FP16 and row-major, one matrix or several side by side in one launch. CUTLASS (BSD-3-Clause, LICENSE.cutlass)
// is used as it is: cutlass::gemm::device::GemmUniversal with tiles from NVIDIA's own list for this card (python/cutlass_library/generator.py,
// GenerateSM70_TensorOp_884). One block adds a whole sum, in the order of k, in FP32 on the tensor cores (mma.sync.m8n8k4), and rounds once to FP16:
// the order of the packed multiply and of cuBLAS's programs 100 to 107, so the bytes are the same whichever program runs.
//
// The defines are for builds broken on purpose.
#include <cuda_runtime.h>

#include <cstdint>

#include "cutlass/cutlass.h"
#include "cutlass/epilogue/thread/linear_combination.h"
#include "cutlass/gemm/device/gemm_universal.h"
#include "cutlass/gemm/gemm.h"
#include "cutlass/gemm/kernel/default_gemm_universal.h"

#ifndef ALPHA
#define ALPHA 1.0f
#endif
#ifndef ROWS
#define ROWS(m) (m)
#endif
#ifndef COLUMNS
#define COLUMNS(n) (n)
#endif
#ifndef NEXT_W
#define NEXT_W(n) (n)
#endif
#ifndef PARTS
#define PARTS 1  // the pieces a sum is added in, one after the other, each rounded to FP16
#endif

struct Call {
  const void *x, *w;
  void* out;
  int64_t ldx, ldw, ldo;        // from one row to the next, in numbers
  int64_t m, n, k;              // of one matrix
  int64_t groups;               // group g: x + g k, w + g n, out + g n
};

namespace {

using Half = cutlass::half_t;
using Row = cutlass::layout::RowMajor;
using Mode = cutlass::gemm::GemmUniversalMode;
using Status = cutlass::Status;

template <int TileM, int TileN, int WarpM, int WarpN, int Swizzle>
int run(const Call& c, cudaStream_t stream) {
  using Gemm = cutlass::gemm::device::GemmUniversal<
      Half, Row, Half, Row, Half, Row, float, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm70, cutlass::gemm::GemmShape<TileM, TileN, 32>,
      cutlass::gemm::GemmShape<WarpM, WarpN, 32>, cutlass::gemm::GemmShape<8, 8, 4>, cutlass::epilogue::thread::LinearCombination<Half, 8, float, float>,
      cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<Swizzle>, 2>;
  const bool many = c.groups > 1;
  typename Gemm::Arguments a{many ? Mode::kBatched : Mode::kGemm, {int(ROWS(c.m)), int(COLUMNS(c.n)), int(c.k)}, many ? int(c.groups) : PARTS,
                             {ALPHA, 0.0f}, c.x, c.w, nullptr, c.out, c.k, NEXT_W(c.n), c.n, c.n, int(c.ldx), int(c.ldw), int(c.ldo), int(c.ldo)};
  if (Gemm::can_implement(a) != Status::kSuccess) return -1;
  void* room = nullptr;  // only a sum in pieces needs any
  if (const size_t bytes = Gemm::get_workspace_size(a); bytes && (PARTS == 1 || cudaMalloc(&room, bytes))) return -2;
  Gemm gemm;
  const Status said = gemm(a, room, stream);
  if (room) cudaStreamSynchronize(stream), cudaFree(room);
  return said == Status::kSuccess ? 0 : -3;
}

constexpr int (*Programs[])(const Call&, cudaStream_t) = {
    run<64, 64, 32, 32, 1>, run<64, 128, 32, 64, 1>, run<128, 128, 64, 64, 8>, run<128, 256, 64, 64, 8>};

}  // namespace

// 0, or what went wrong: below 0 CUTLASS refuses the shape, a pointer or a stride; above 0 CUDA's own number.
extern "C" int cut_launch(const Call* c, int program, void* stream) {
  if (program < 0 || program >= int(sizeof(Programs) / sizeof(*Programs))) return -4;
  if (const int said = Programs[program](*c, static_cast<cudaStream_t>(stream))) return said;
  return int(cudaPeekAtLastError());
}
