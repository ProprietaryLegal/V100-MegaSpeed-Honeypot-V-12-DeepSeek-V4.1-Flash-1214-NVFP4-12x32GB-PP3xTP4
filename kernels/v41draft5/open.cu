// SPDX-License-Identifier: Apache-2.0
// The start of the expert half of a layer of the V4.1 drafter: its router and, beside it, the first two matrices of the shared expert, for the five rows of a
// round. Codes, scales, products, sums and their order are those of open.cu in v41dk23: the same bytes in every output, from a program a tenth of the
// size. That is what it is for: a unit keeps 128 KB of programs, and a layer of the drafter runs behind a layer of the target that brings 200.
#include "shared.h"

namespace {
constexpr int Experts = 128, Top = 3, Routes = Rows * Top, Outs = 3, GateBlocks = (Experts + Outs - 1) / Outs, Pairs = 5;
constexpr int Tiles = 2 * Inner / 32, Warps = 16, Threads = Warps * 32, Steps = Hidden / 32 / Warps;  // a warp's steps of 32 inputs

struct Open {
  Dense shared[2];           // the shared expert's gate and up, 18 tiles of 32 outputs each
  const half* x;             // [5, 5120]
  half* both;                // [5, 1152]: gate, then up
  const float *gate, *bias;  // the router: [128, 5120], [128]
  float *logits, *probs;     // [5, 128], [5, 3]
  int *perm, *groups, *off;  // [15], [15], [16]: routes sorted by expert, distinct experts, their starts
  int* count;                // [1], zero between launches
};
struct Step {
  uint4 w[2], x[4];
  int unit;
};

// One tile of a shared matrix: each warp its ten steps in ascending order, the warps' sums in line, rounded once.
__device__ __forceinline__ void dense(const Open& a, int tile) {
  __shared__ float2 part[Warps][8][16];
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5, first = warp * Steps, row = (lane & 3) + (lane >> 4) * 4;
  const Dense& m = a.shared[tile / (Tiles / 2)];
  const size_t at = size_t(tile % (Tiles / 2)) * (Hidden / 32) + first;
  const uint4 *x = reinterpret_cast<const uint4*>(a.x + min(row, Rows - 1) * Hidden) + first * 4, *codes = m.codes + at * 64 + lane;
  const uint8_t* scale = m.scale + at;
  auto fetch = [&](Step& s, int j) {
    s.unit = __ldg(scale + j);
#pragma unroll
    for (int i = 0; i < 2; ++i) s.w[i] = __ldcs(codes + (j * 2 + i) * 32);
#pragma unroll
    for (int i = 0; i < 4; ++i) s.x[i] = __ldg(x + j * 4 + i);
  };
  float c[8] = {};
  Step ahead[2];  // two steps are on their way while one is multiplied
  fetch(ahead[0], 0), fetch(ahead[1], 1);
  int unit = ahead[0].unit;
#pragma unroll 2
  for (int j = 0; j < Steps; ++j) {
    const Step here = ahead[j & 1];
    if (j + 2 < Steps) fetch(ahead[j & 1], j + 2);
    const float move = two_to(unit - here.unit);
    unit = here.unit;
#pragma unroll
    for (int i = 0; i < 8; ++i) c[i] = __fmul_rn(c[i], move);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const uint32_t q[4] = {here.w[i].x, here.w[i].y, here.w[i].z, here.w[i].w};
      const uint4 x0 = here.x[2 * i], x1 = here.x[2 * i + 1];
      const uint32_t v[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        uint32_t lo, hi;
        pairs(q[k], lo, hi);
        MMA(c, v[2 * k], v[2 * k + 1], lo, hi);
      }
    }
  }
  const float last = two_to(unit - 127 + 8);
#pragma unroll
  for (int i = 0; i < 8; i += 2)
    part[warp][(lane & 1) + (i & 2) + (lane >> 4) * 4][(lane & 12) + (lane & 2) / 2 + (i >> 2) * 2] = make_float2(__fmul_rn(c[i], last), __fmul_rn(c[i + 1], last));
  __syncthreads();
  const int r = t >> 4, pair = t & 15;
  if (r >= Rows) return;
  float2 v = part[0][r][pair];
#pragma unroll 1
  for (int w = 1; w < Warps; ++w) {
    const float2 one = part[w][r][pair];
    v.x = __fadd_rn(v.x, one.x), v.y = __fadd_rn(v.y, one.y);
  }
  *reinterpret_cast<half2*>(a.both + r * 2 * Inner + tile * 32 + pair * 2) = __floats2half2_rn(v.x, v.y);
}

// The three experts of each row, and the fifteen routes sorted by expert. The block of `gate` that ends last does it.
__device__ __forceinline__ void route(const Open& a) {
  __shared__ float score[Rows][Experts];
  __shared__ int id[Routes], sorted[Routes];
  const int t = threadIdx.x, row = t >> 5, lane = t & 31;
#pragma unroll 1
  for (int at = t; at < Rows * Experts; at += Threads) {
    const float g = __ldcg(a.logits + at);
    score[at / Experts][at % Experts] = sqrtf(g > 20.f ? g : logf(1.f + expf(fminf(g, 20.f))));
  }
  __syncthreads();
  if (row < Rows) {
    int64_t key[4];  // the largest score with its bias first, the lowest number on a tie
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int bits = __float_as_int(score[row][i * 32 + lane] + __ldg(a.bias + i * 32 + lane));
      key[i] = (int64_t(bits >= 0 ? bits : bits ^ 0x7fffffff) << 32) | int64_t(Experts - 1 - (i * 32 + lane));
    }
    float mine = 0.f, total = 0.f;
#pragma unroll 1
    for (int j = 0; j < Top; ++j) {
      long long best = max(max(key[0], key[1]), max(key[2], key[3]));
#pragma unroll 1
      for (int s = 16; s; s >>= 1) best = max(best, __shfl_xor_sync(~0u, best, s));
      const int e = Experts - 1 - int(best & 0xffffffffll);
      const float v = score[row][e];
      total = __fadd_rn(total, v);
      if (lane == j) mine = v, id[row * Top + j] = e;
#pragma unroll
      for (int i = 0; i < 4; ++i)
        if (i * 32 + lane == e) key[i] = INT64_MIN;
    }
    if (lane < Top) a.probs[row * Top + lane] = mine / (total + 1e-20f) * 1.5f;
  }
  __syncthreads();
  if (t < Routes) {
    const int mine = id[t] * 16 + t;
    int rank = 0;
#pragma unroll 5
    for (int i = 0; i < Routes; ++i) rank += id[i] * 16 + i < mine;
    a.perm[rank] = t;
    sorted[rank] = id[t];
  }
  __syncthreads();
  if (t < 2 * Routes + 1) {  // the first fifteen threads name the groups, the others close those past the last one: both of their bounds are 15
    const int upto = min(t, Routes - 1);
    int group = 0;
#pragma unroll 7
    for (int i = 1; i < Routes; ++i) group += i <= upto && sorted[i] != sorted[i - 1];
    if (t < Routes) {
      if (!t || sorted[t] != sorted[t - 1]) a.groups[group] = sorted[t], a.off[group] = t;
    } else if (t - Routes > group) {
      a.off[t - Routes] = Routes;
      if (t - Routes < Routes) a.groups[t - Routes] = 0;
    }
  }
}

// Three outputs of the router, FP32. An output's sum: each thread its five pairs of inputs in ascending order, first and second of a pair apart, then the
// two, then halves of the block's threads against each other.
__device__ __forceinline__ void gate(const Open& a, int block) {
  __shared__ float part[Warps][Rows * Outs];
  __shared__ int done;
  const int t = threadIdx.x, warp = t >> 5, lane = t & 31, first = block * Outs;
  float2 w[Pairs][Outs], x[Pairs][Rows];
#pragma unroll
  for (int i = 0; i < Pairs; ++i) {
#pragma unroll
    for (int o = 0; o < Outs; ++o)  // the last block's third output is another block's, and its sum is not stored
      w[i][o] = __ldcs(reinterpret_cast<const float2*>(a.gate + min(first + o, Experts - 1) * Hidden) + i * Threads + t);
#pragma unroll
    for (int r = 0; r < Rows; ++r) x[i][r] = __half22float2(__ldg(reinterpret_cast<const half2*>(a.x + r * Hidden) + i * Threads + t));
  }
#pragma unroll
  for (int r = 0; r < Rows; ++r) {
#pragma unroll
    for (int o = 0; o < Outs; ++o) {
      float u = __fmul_rn(x[0][r].x, w[0][o].x), v = __fmul_rn(x[0][r].y, w[0][o].y);
#pragma unroll
      for (int i = 1; i < Pairs; ++i) u = fmaf(x[i][r].x, w[i][o].x, u), v = fmaf(x[i][r].y, w[i][o].y, v);
      u = warp_sum(__fadd_rn(u, v));
      if (!lane) part[warp][r * Outs + o] = u;
    }
  }
#pragma unroll 1
  for (int s = Warps / 2; s; s >>= 1) {
    __syncthreads();
    if (lane < Rows * Outs && warp < s) part[warp][lane] = __fadd_rn(part[warp][lane], part[warp + s][lane]);
  }
  if (t < Rows * Outs && first + t % Outs < Experts) a.logits[t / Outs * Experts + first + t % Outs] = part[0][t];
  __threadfence();
  __syncthreads();
  if (!t) {
    done = atomicAdd(a.count, 1);
    if (done == GateBlocks - 1) *a.count = 0;
  }
  __syncthreads();
  if (done == GateBlocks - 1) {
    __threadfence();
    route(a);
  }
}

__global__ void __launch_bounds__(Threads, 1) open_kernel(const __grid_constant__ Open a) {
  const int block = blockIdx.x;
  if (block < GateBlocks)
    gate(a, block);
  else
    dense(a, block - GateBlocks);
}
}  // namespace

extern "C" long long draft5_open_size() { return sizeof(Open); }
extern "C" int draft5_open(const Open* a, cudaStream_t stream) {
  open_kernel<<<GateBlocks + Tiles, Threads, 0, stream>>>(*a);
  return cudaGetLastError();
}
