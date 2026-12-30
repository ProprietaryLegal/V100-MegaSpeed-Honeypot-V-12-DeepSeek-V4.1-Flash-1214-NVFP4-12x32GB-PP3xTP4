// SPDX-License-Identifier: Apache-2.0
// What two or more of the drafter's kernels do alike.
#pragma once
#include "../v41_wait.h"
#include <card.h>  // or on_cpu/card.h: the build says which

constexpr int Cards = 4, Hidden = 5120, Rows = 5, Heads = 16, KeyDim = 512, Context = 128, Inner = 576;  // of the drafter; Rows: a round's guesses
constexpr float NormEps = 1.0e-20f;
constexpr uint32_t Nothing = 0x7f7f7f7fu;  // "no packet yet": 3.4e38 as FP32, a NaN pair as FP16

__device__ __forceinline__ float2 halves(uint32_t bits) {
  return make_float2(__half2float(__ushort_as_half(uint16_t(bits))), __half2float(__ushort_as_half(uint16_t(bits >> 16))));
}
__device__ __forceinline__ uint32_t rounded(float2 v) {
  return uint32_t(__half_as_ushort(__float2half_rn(v.x))) | uint32_t(__half_as_ushort(__float2half_rn(v.y))) << 16;
}
__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
  for (int i = 16; i; i >>= 1) x = __fadd_rn(x, __shfl_xor_sync(~0u, x, i));
  return x;
}
__device__ __forceinline__ float warp_most(float x) {
#pragma unroll
  for (int i = 16; i; i >>= 1) x = fmaxf(x, __shfl_xor_sync(~0u, x, i));
  return x;
}
// N sums over a warp, lanes 16 apart first, then 8, 4, 2, 1, each lane keeping half of them while more than one is left. Lane k * 32 / N ends with sum k.
template <int N>
__device__ __forceinline__ float fold(const float (&v)[N], int step = 16) {
  const int lane = threadIdx.x & 31;
  if constexpr (N == 1) {
    float s = v[0];
#pragma unroll
    for (int i = step; i; i >>= 1) s = __fadd_rn(s, __shfl_xor_sync(~0u, s, i));
    return s;
  } else {
    const bool upper = lane & step;
    float half_of[N / 2];
#pragma unroll
    for (int i = 0; i < N / 2; ++i) half_of[i] = __fadd_rn(upper ? v[i + N / 2] : v[i], __shfl_xor_sync(~0u, upper ? v[i] : v[i + N / 2], step));
    return fold<N / 2>(half_of, step >> 1);
  }
}

__device__ __forceinline__ float2 rotate(float2 v, float c, float s) {
  return make_float2(__fsub_rn(__fmul_rn(v.x, c), __fmul_rn(v.y, s)), __fadd_rn(__fmul_rn(v.x, s), __fmul_rn(v.y, c)));
}
// The E4M3 round trip of keys and answers: the group's largest value fixes a power of two, and adding and taking away a power of two with the step's size
// rounds to the step, ties to even. Nothing clips.
__device__ __forceinline__ int trip_exponent(float most) {
  return ((__float_as_int(__fmul_rn(fmaxf(most, 1.0e-4f), 1.0f / 448.0f)) + 0x7fffff) & 0x7f800000) - (6 << 23);
}
__device__ __forceinline__ float trip(float x, int lowest) {
  const float a = fabsf(x), bias = __int_as_float(max(__float_as_int(a) & 0x7f800000, lowest) + (20 << 23));
  return copysignf(__fsub_rn(__fadd_rn(a, bias), bias), x);
}

// A matrix of FP8 as draft_pack.pack_dense8 lays it: [tile of 32 outputs][16 inputs][lane 32] x 16 codes, and a scale byte for each 32 x 32 block. A code
// becomes FP16 by moving its bits, its value times 2^-8; the block's scale is a power of two and moves the FP32 sum instead.
struct Dense {
  const uint4* codes;
  const uint8_t* scale;
};
// Bytes 0 and 2 hold one pair of neighbouring inputs, bytes 1 and 3 the next one.
__device__ __forceinline__ void pairs(uint32_t w, uint32_t& lo, uint32_t& hi) {
  lo = ((w & 0x007f007fu) << 7) | ((w << 8) & 0x80008000u);
  hi = ((w & 0x7f007f00u) >> 1) | (w & 0x80008000u);
}
__device__ __forceinline__ float two_to(int e) { return __uint_as_float(uint32_t(127 + e) << 23); }

// Between cards. A packet's word that would read as "nothing" loses its last bit: no finite FP16 value, and no FP32 value a row reaches.
__device__ __forceinline__ uint32_t mark(uint32_t w) { return w == Nothing ? w ^ 1u : w; }
__device__ __forceinline__ bool absent(uint4 v) { return v.x == Nothing || v.y == Nothing || v.z == Nothing || v.w == Nothing; }
// Another card's packet, taken out of this card's box: the place is empty for the round after next.
__device__ __forceinline__ uint4 take_packet(uint4* from, uint4 own, const char* wait, long long patience) {
  uint4 w = get_packet(from);
  for (const long long since = now(); absent(w); w = get_packet(from)) look(since, patience, wait, w.x, from, own);
  put_packet(from, make_uint4(Nothing, Nothing, Nothing, Nothing));
  return w;
}

// The step that balances a mix: twenty rounds over a 4 x 4 grid of lanes, rows and columns in turn to sum 1. Lane = 4 * source + output; lanes 16 to 31 do
// the same. `v`: the lane's weight before.
__device__ __forceinline__ float balanced(float v) {
  constexpr float Eps = 1.0e-6f;
  float top = fmaxf(v, __shfl_xor_sync(~0u, v, 1));
  top = fmaxf(top, __shfl_xor_sync(~0u, top, 2));
  v = exponential(__fsub_rn(v, top));
  auto across = [](float x, int bit) {
    x = __fadd_rn(x, __shfl_xor_sync(~0u, x, bit));
    return __fadd_rn(x, __shfl_xor_sync(~0u, x, bit * 2));
  };
  v = __fadd_rn(div_full(v, across(v, 1)), Eps);
  v = div_full(v, __fadd_rn(across(v, 4), Eps));
#pragma unroll 1
  for (int i = 1; i < 20; ++i) {
    v = div_full(v, __fadd_rn(across(v, 1), Eps));
    v = div_full(v, __fadd_rn(across(v, 4), Eps));
  }
  return v;
}
// A row's next weights from its 24 sums `m` and the mean square of its residual: one warp. Lane 0 to 3 `pre` and `post`, 0 to 15 `comb`.
struct Weights {
  float *pre, *post, *comb;  // [4], [4], [16]
};
__device__ __forceinline__ void weigh(const float* m, float square, const float* scale, const float* base, Weights to) {
  constexpr float Eps = 1.0e-6f;
  const int lane = threadIdx.x & 31, id = lane & 15;
  const float inv = rsqrt_ftz(__fadd_rn(div_full(square, float(4 * Hidden)), NormEps));
  auto mixed = [&](int k, int s) { return __fadd_rn(__fmul_rn(__fmul_rn(m[k], inv), scale[s]), base[k]); };
  auto sigmoid = [](float x) { return div_full(1.f, __fadd_rn(1.f, exponential(-x))); };
  if (lane < 4) to.pre[lane] = __fadd_rn(sigmoid(mixed(lane, 0)), Eps), to.post[lane] = 2.f * sigmoid(mixed(4 + lane, 1));
  const float v = balanced(mixed(8 + id, 2));
  if (lane < 16) to.comb[lane] = v;
}
