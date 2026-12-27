// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// VLLM_V41_ACT6: the routed experts' second multiply of a six-row round with the limited SwiGLU before it, in one launch.
//
// It stands for two: kit 23's v41tiles swiglu (act.cu) and slim_experts.cu's slim_down, adapted from the grouped SM70
// MoE and QPN code in vLLM, derived from dnv2003/v100-skinny (MIT); see LICENSE.v100-skinny here for the retained notice. The same
// bytes: every sum in slim_down's order, and act.cu's instructions for the activation, rounded to FP16 before they are multiplied.
//
// Every block needs all 576 activated numbers of its expert's rows, at most six. It makes them itself, from what the first multiply
// has written, in shared memory: two or three a thread for a row, while the block's first weights are on their way. The launch that
// made them once for all blocks took 3 us, nearly all of it the launch itself, and stood alone on the card.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

// ONCE(load, address): a read of weights that nothing reads again in the round. VLLM_V41_EVICT6's build (V41_EVICT) marks it, so that its line is the first to leave
// the second cache (ld.global.cs, st.global.cs) and the round's programs stay there. No value changes; without V41_EVICT the machine code is what it was.
#ifdef V41_EVICT
#define ONCE(load, address) __ldcs(address)
#else
#define ONCE(load, address) load(address)
#endif

namespace {
constexpr int Rows = 6, NT = 2, K = 576, N = 5120, G = K / 16, Warps = 8, Threads = 32 * Warps;

struct Args {
  const uint2* code;       // [384, 5120 / 32, 36, 32], in the order of the tensor cores' lanes
  const uint8_t* scale;    // the same, a scale for two steps
  const float* gs;         // [384]
  const half* up;          // [36, 1152]: a route's 576 gates, then its 576 numbers that they pass on
  half2* y;                // [36, 2560]
  const int *perm, *ids, *off;  // the plan: routes by expert, the experts, where each one's routes begin
};

// Two numbers of this launch's output, which the next launch reads and nothing after it: marked like a weight.
__device__ __forceinline__ void put(half2* to, half2 v) {
#ifdef V41_EVICT
  __stcs(reinterpret_cast<unsigned*>(to), reinterpret_cast<const unsigned&>(v));
#else
  *to = v;
#endif
}

__device__ __forceinline__ void trap() { asm volatile("trap;"); }
__device__ __forceinline__ void row_col(float (&c)[8], uint32_t ax, uint32_t ay, uint32_t bx, uint32_t by) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]) : "r"(ax), "r"(ay), "r"(bx), "r"(by));
}
__device__ __forceinline__ uint32_t times(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}

// A rebased E8M0 scale as FP16 twice, times the expert's own factor.
__device__ __forceinline__ uint32_t factor_of(uint8_t scale, half2 own) {
  const half h = __ushort_as_half(static_cast<unsigned short>((unsigned(scale) - 112u) << 10));
  const half2 f = __hmul2(__halves2half2(h, h), own);
  return *reinterpret_cast<const uint32_t*>(&f);
}
// Eight FP4 values as the high bytes of eight FP16 numbers, before their scale.
__device__ __forceinline__ void eight(uint32_t q, uint32_t* out) {
  const uint32_t evens = ((q << 4) & 0x80808080u) | ((q << 1) & 0x0e0e0e0eu), odds = (q & 0x80808080u) | ((q >> 3) & 0x0e0e0e0eu);
  out[0] = __byte_perm(evens, 0, 0x2404), out[1] = __byte_perm(odds, 0, 0x2404);
  out[2] = __byte_perm(evens, 0, 0x3414), out[3] = __byte_perm(odds, 0, 0x3414);
}
__device__ __forceinline__ void sixteen(float (&c)[8], uint4 a, uint4 b, uint2 v, uint32_t factor) {
  uint32_t t[8];
  eight(v.x, t), eight(v.y, t + 4);
#pragma unroll
  for (int i = 0; i < 8; ++i) t[i] = times(t[i], factor);
  row_col(c, a.x, a.y, t[0], t[1]);
  row_col(c, a.z, a.w, t[2], t[3]);
  row_col(c, b.x, b.y, t[4], t[5]);
  row_col(c, b.z, b.w, t[6], t[7]);
}

__device__ __forceinline__ float act(float g, float u) {
  g = g > 10.f ? 10.f : g;
  u = u > 10.f ? 10.f : u;
  u = u < -10.f ? -10.f : u;
  return __fmul_rn(__fdiv_rn(g, __fadd_rn(1.f, expf(-g))), u);
}

// Two adjacent tiles of 32 columns share the inputs. Warp w holds steps 5 w .. 5 w + 4 of 36; warp 7 has one.
__global__ void __launch_bounds__(Threads, 3) act6_down(const __grid_constant__ Args p) {
  const int grp = blockIdx.y, first = p.off[grp], rows = p.off[grp + 1] - first;
  if (rows <= 0) return;
  if (rows > Rows) trap();  // a row asks an expert once
  __shared__ __align__(16) half in[Rows][K];
  __shared__ float2 parts[Warps][NT][Rows][16];
  const int tid = threadIdx.x, l = tid & 31, w = tid >> 5, r = (l & 3) + (l >> 4) * 4;
  const int e = p.ids[grp], tile = e * (N / 32) + blockIdx.x * NT;
  const uint2* cb = p.code + tile * G * 32 + l;
  const uint8_t* sb = p.scale + tile * (G / 2) * 32 + l;
  const half2 own = __float2half2_rn(p.gs[e] * 16384.f);
  float c[NT][8] = {};
#pragma unroll 1
  for (int g = w * 5; g < min(w * 5 + 5, G); ++g) {
    uint2 v[NT];
    uint32_t factor[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) v[t] = __ldcs(cb + (g + t * G) * 32), factor[t] = factor_of(ONCE(__ldg, sb + (g / 2 + t * (G / 2)) * 32), own);
    if (g == w * 5) {  // every warp comes here once, with its first weights on their way
#pragma unroll 1
      for (int i = tid; i < rows * K; i += Threads) {
        const half* from = p.up + p.perm[first + i / K] * (2 * K) + i % K;
        in[i / K][i % K] = __float2half_rn(act(__half2float(from[0]), __half2float(from[K])));
      }
      __syncthreads();
    }
    uint4 a{}, b{};
    if (r < rows) {
      const uint4* x = reinterpret_cast<const uint4*>(in[r]) + 2 * g;
      a = x[0], b = x[1];
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) sixteen(c[t], a, b, v[t], factor[t]);
  }
#pragma unroll
  for (int t = 0; t < NT; ++t)
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
      const int row = (l & 1) + (i & 2) + (l >> 4) * 4, pair = (l & 12) + (l & 2) / 2 + (i >> 2) * 2;
      if (row < rows) parts[w][t][row][pair ^ ((row & 1) * 2)] = make_float2(c[t][i], c[t][i + 1]);
    }
  __syncthreads();
  const int row = tid / 32, t = tid / 16 % NT, col = tid % 16;
  if (row < rows) {
    float2 v{};
#pragma unroll
    for (int k = 0; k < Warps; ++k) {
      const float2 q = parts[k][t][row][col ^ ((row & 1) * 2)];
      v.x += q.x, v.y += q.y;
    }
    put(p.y + (p.perm[first + row] * (N / 2) + (blockIdx.x * NT + t) * 16 + col), __floats2half2_rn(v.x, v.y));
  }
}
}  // namespace

// at: codes, scales, global scales, the first multiply's rows, perm, ids, off, the routes' rows. Returns the runtime's error.
extern "C" int act6(void* const* at, cudaStream_t stream) {
  const Args a{static_cast<const uint2*>(at[0]), static_cast<const uint8_t*>(at[1]), static_cast<const float*>(at[2]), static_cast<const half*>(at[3]),
               static_cast<half2*>(at[7]), static_cast<const int*>(at[4]), static_cast<const int*>(at[5]), static_cast<const int*>(at[6])};
  act6_down<<<dim3(N / 32 / NT, 36), Threads, 0, stream>>>(a);
  return cudaGetLastError();
}
