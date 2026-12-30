// SPDX-License-Identifier: Apache-2.0
// Between the choice of a round's tokens and the drafter's first attention, in one launch where the engine takes some twenty-five:
//
//   books  one block. The request's state after the round, the drafter's positions and their slots: what the runner's and the speculator's small launches
//          write (input_batch.py post_update, spec_decode/dflash/speculator.py), same values. (VLLM_V41_TAIL6)
//   keys   36 blocks. The keys a round of at most six tokens leaves in the drafter's three caches. The model takes the residual after three target layers side
//          by side, [n, 15360], and computes main_proj, main_norm; then for each draft layer wkv, kv_norm, the rotation and the FP8 round trip. What main_norm
//          divides a row by is one number, and kv_norm divides it out again. So
//              key = trip(rotate(kv_norm(M x))),   M = wkv diag(main_norm) main_proj,
//          three matrices of [512, 15360] in FP16, merged once at load (tail6.py). Each card multiplies its quarter of the outputs, 11.8 of 47.2 MB, and the
//          last block of a layer gives it to the other three. (VLLM_V41_TAIL6)
//   start  20 blocks. The last token's embedding, from the card that holds it, and the hyper-connection step in front of the first layer. The four rows
//          behind it are the same placeholder in every round: theirs was computed once, at load, by this same code. (VLLM_V41_DRAFT5)
//
// Only guesses depend on any of this, and the target checks every guess. No block waits for another of its card; three wait for the other cards.
#include "shared.h"

#include "../v41open6/q5_K.h"

namespace d5 {
constexpr int Layers = 3, Taps = 3, Checked = 6;           // Checked: positions of a round
constexpr int Own = KeyDim / Cards, Tiles = Own / 32;      // of a key's outputs, a card's
struct KeyMail {
  uint32_t epoch[4];                                       // by layer
  uint4 part[2][Layers][Cards][Checked * Own / 4];
};

// What the drafter's captured graph reads of a round beside positions and slots, its first row above all.
struct Start {
  const int64_t* tokens;         // the round's; the last of them is the drafter's first input
  const int* kept;               // [1], how many
  const uint4* table[Cards];     // the embedding's packed rows, by card
  const float *fn, *scale, *base, *norm;  // of the first layer's attention half
  float* sums;                   // work space: [80, 32]
  int* arrived;                  // [1], zero between launches
  half* x;                       // [5120], the attention's input
  float* residual;               // [4, 5120]
  Weights to;
  int64_t *anchor, *key;         // [1] each: the token, and the three figures below
  float* temperature;
  int* bank;
  int64_t key_is;
  float temperature_is;
  int bank_is, vocab, per_card;
};
struct Keys {
  KeyMail* box[Cards];
  const half* tap[Taps];         // [rows, 5120]
  const uint4* matrix;           // [Layers, Taps, Tiles, 640, 32]: this card's outputs, a lane's one for eight inputs in line, FP16
  const float* norm[Layers];     // [512]
  const float* rope;             // [length, 64] cosines and sines, then the 32 frequencies
  half* cache[Layers];           // [pages, block, 512], a page every `stride` values
  float* sums;                   // work space: [Layers, Taps, Checked, Own]
  int* arrived;                  // [Layers], zero between launches
  int64_t stride, length;
  int rank;
};
// One request's round, `rows` positions checked. It wrote `kept` tokens, 1 to rows.
struct Books {
  const int64_t* positions;      // [rows], the checked ones
  const int* table;              // the request's row of the draft layers' block table, `pages` long; 0: no block
  int* rejected;                 // [1], rows - kept
  int64_t* last;                 // [1], the last token written
  int* total;                    // [1], the request's tokens so far
  int* all;                      // the request's row of all its tokens
  int* bins;                     // the request's count of each token written
  int* computed;                 // [1], its positions that stand
  int64_t *at, *predicted, *map; // [5] each: the drafter's positions, below `most`; those of the tokens they predict; their slots
  int pages, block, most, rows;
};
struct Round {
  Start start;
  Keys keys;
  Books books;
};
}  // namespace d5

namespace {
using namespace d5;
constexpr int Threads = 512, Warps = Threads / 32;
constexpr int KeyParts = Taps * Tiles, KeyBlocks = Layers * KeyParts;  // a block computes 32 outputs from one tap
constexpr int StartBlocks = Hidden / 256, SuperWords = sizeof(Super) / sizeof(uint4);  // a packed block of the embedding each
constexpr int BookBlock = StartBlocks, FirstKeyBlock = StartBlocks + 1;

// Where a position's key lies. Page 0 is no page: the position has left the window.
struct Place {
  int page, row;
};
__device__ __forceinline__ Place place_of(const Books& b, unsigned position) {
  const unsigned nth = position / b.block;
  return {b.table[min(nth, unsigned(b.pages - 1))], int(position - nth * b.block)};
}

// ---- books: each thread one entry, all it needs read before anybody writes
__device__ __forceinline__ void keep_books(const Start& s, const Books& b) {
  const int t = threadIdx.x, kept = *s.kept, total = *b.total, computed = *b.computed;
  const int64_t last = s.tokens[kept - 1], base = b.positions[kept - 1] + 1;
  __syncthreads();
  if (!t) *b.rejected = b.rows - kept, *b.last = last, *b.total = total + kept, *b.computed = computed + kept;
  if (t < kept) {
    const int64_t token = s.tokens[t];
    b.all[total + t] = int(token);
    atomicAdd(b.bins + token, 1);  // a round may write a token twice
  }
  if (t < Rows) {
    const Place to = place_of(b, unsigned(base) + t);
    b.at[t] = min(base + t, int64_t(b.most - 1)), b.predicted[t] = base + t + 1;
    b.map[t] = to.page ? int64_t(to.page) * b.block + to.row : -1;
  }
}

// ---- keys
struct Lane {  // a lane's weights of 32 inputs
  uint4 w[4];
};

// This card's 32 outputs of one tap: a warp takes ten steps of 32 inputs, the warps' sums are added in line.
__device__ __forceinline__ void multiply(const Keys& a, int block, int n) {
  constexpr int Steps = Hidden / Warps / 32;
  __shared__ float2 part[Warps][Checked][16];
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5, row = (lane & 3) + (lane >> 4) * 4;
  const int layer = block / KeyParts, tap = block % KeyParts / Tiles, tile = block % Tiles;
  const bool live = row < n;
  const uint4* wp = a.matrix + (size_t(block) * (Hidden / 8) + warp * Steps * 4) * 32 + lane;
  const uint4* xp = reinterpret_cast<const uint4*>(a.tap[tap] + row * Hidden + warp * Steps * 32);
  const auto fetch = [&](int j) { return Lane{{__ldcs(wp + 4 * j * 32), __ldcs(wp + (4 * j + 1) * 32), __ldcs(wp + (4 * j + 2) * 32), __ldcs(wp + (4 * j + 3) * 32)}}; };
  const uint4 none = make_uint4(0, 0, 0, 0);
  float d[8] = {};
  Lane next = fetch(0);
#pragma unroll 1
  for (int j = 0; j < Steps; ++j) {
    const Lane s = next;
    if (j + 1 < Steps) next = fetch(j + 1);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint4 w = s.w[i], x = live ? __ldg(xp + 4 * j + i) : none;
      MMA(d, x.x, x.y, w.x, w.y);
      MMA(d, x.z, x.w, w.z, w.w);
    }
  }
#pragma unroll
  for (int i = 0; i < 8; i += 2) {
    const int r = (lane & 1) + (i & 2) + (lane >> 4) * 4, pair = (lane & 12) + (lane & 2) / 2 + (i >> 2) * 2;
    if (r < n) part[warp][r][pair] = make_float2(d[i], d[i + 1]);
  }
  __syncthreads();
  if (t >= n * 16) return;
  const int r = t / 16, pair = t % 16, first = tile * 32 + pair * 2;
  float2 v = part[0][r][pair];
#pragma unroll
  for (int w = 1; w < Warps; ++w) v.x = __fadd_rn(v.x, part[w][r][pair].x), v.y = __fadd_rn(v.y, part[w][r][pair].y);
  *reinterpret_cast<float2*>(a.sums + ((layer * Taps + tap) * Checked + r) * Own + first) = v;
}

// The layer's last block: the three taps' sum, the other cards' outputs, then thread t takes output t of every row: norm, rotation, round trip.
__device__ __forceinline__ void finish(const Keys& a, const Books& b, int kept, int layer, long long patience) {
  constexpr int Turning = KeyDim - 64, Packets = Own / 4;  // the last 32 pairs of a key are rotated; a row's packets of a card
  __shared__ __align__(16) float whole[Checked][KeyDim];
  __shared__ float every[Checked][Warps];
  __shared__ float2 turn[Checked][32];  // a row's cosines and sines
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5, n = b.rows;
  const uint32_t epoch = a.box[a.rank]->epoch[layer];
  if (t < n * Packets) {
    const int r = t / Packets, p = t % Packets;
    float v[4] = {};
#pragma unroll
    for (int tap = 0; tap < Taps; ++tap) {
      const float4 one = __ldcg(reinterpret_cast<const float4*>(a.sums + ((layer * Taps + tap) * Checked + r) * Own) + p);
      v[0] = __fadd_rn(v[0], one.x), v[1] = __fadd_rn(v[1], one.y), v[2] = __fadd_rn(v[2], one.z), v[3] = __fadd_rn(v[3], one.w);
    }
    const uint4 own = make_uint4(mark(__float_as_uint(v[0])), mark(__float_as_uint(v[1])), mark(__float_as_uint(v[2])), mark(__float_as_uint(v[3])));
#pragma unroll
    for (int k = 0; k < Cards; ++k)
      if (k != a.rank) put_packet(&a.box[k]->part[epoch][layer][a.rank][t], own);
#pragma unroll 1
    for (int k = 0; k < Cards; ++k)
      reinterpret_cast<uint4*>(whole[r])[k * Packets + p] = k == a.rank ? own : take_packet(&a.box[a.rank]->part[epoch][layer][k][t], own, "the keys: another card's part", patience);
  }
  if (warp < n) {
    const int64_t position = b.positions[warp];
    if (position < a.length) {
      const float* const at = a.rope + position * 64 + lane;
      turn[warp][lane] = make_float2(__ldg(at), __ldg(at + 32));
    } else {
      const float angle = float(position) * __ldg(a.rope + a.length * 64 + lane);
      turn[warp][lane] = make_float2(cosf(angle), sinf(angle));
    }
  }
  __syncthreads();
  if (!t) a.box[a.rank]->epoch[layer] = epoch ^ 1u;
  float v[Checked];
#pragma unroll
  for (int r = 0; r < Checked; ++r) {
    if (r >= n) break;
    v[r] = whole[r][t];
    const float sum = warp_sum(__fmul_rn(v[r], v[r]));
    if (!lane) every[r][warp] = sum;
  }
  __syncthreads();
  const float weight = __ldg(a.norm[layer] + t);
#pragma unroll
  for (int r = 0; r < Checked; ++r) {
    if (r >= n) break;
    float sum = every[r][0];
#pragma unroll
    for (int w = 1; w < Warps; ++w) sum = __fadd_rn(sum, every[r][w]);
    v[r] = __half2float(__float2half_rn(v[r] * rsqrtf(sum / KeyDim + NormEps) * weight));
    if (warp >= Turning / 32) {
      const float2 cs = turn[r][(t - Turning) >> 1];
      const float other = __shfl_xor_sync(~0u, v[r], 1), mine = __fmul_rn(v[r], cs.x), its = __fmul_rn(other, cs.y);
      v[r] = __half2float(__float2half_rn(t & 1 ? __fadd_rn(its, mine) : __fsub_rn(mine, its)));
    }
  }
  __syncthreads();
#pragma unroll
  for (int r = 0; r < Checked; ++r) {
    if (r >= n) break;
    const float most = warp_most(fabsf(v[r]));
    if (!lane) every[r][warp] = most;
  }
  __syncthreads();
#pragma unroll
  for (int r = 0; r < Checked; ++r) {
    if (r >= kept) break;  // a guess that was refused leaves no key
    const Place to = place_of(b, unsigned(b.positions[r]));
    const float* const group = every[r] + (warp & ~3);  // 128 values share a scale
    if (to.page)
      a.cache[layer][to.page * a.stride + to.row * KeyDim + t] =
          __float2half_rn(trip(v[r], trip_exponent(fmaxf(fmaxf(group[0], group[1]), fmaxf(group[2], group[3])))));
  }
}

// The last of `all` blocks to come here is told so.
__device__ __forceinline__ bool comes_last(int* arrived, int all) {
  __shared__ int before;
  __threadfence();
  __syncthreads();
  if (!threadIdx.x) {
    before = atomicAdd(arrived, 1);
    if (before == all - 1) *arrived = 0;
  }
  __syncthreads();
  if (before != all - 1) return false;
  __threadfence();
  return true;
}

__device__ __forceinline__ void keys(const Keys& a, const Start& s, const Books& b, int block, long long patience) {
  multiply(a, block, b.rows);
  if (comes_last(a.arrived + block / KeyParts, KeyParts)) finish(a, b, *s.kept, block / KeyParts, patience);
}

// ---- start: settle.cu's sums in settle.cu's order, for one row whose four streams are all the embedding. A warp has 64 columns and six of the 24 rows of `fn`.
__device__ __forceinline__ void start(const Start& a, int block) {
  constexpr int Groups = 4, F = 24 / Groups, Chunks = Hidden / 64, Square = 24, Input = 25, Kinds = 32;
  __shared__ uint4 raw[SuperWords];
  __shared__ float whole[Kinds];
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5, group = warp >> 2, pair = t & 127, col = block * 256 + pair * 2;
  // The last token of a step that writes nothing may be none at all; its guesses are thrown away.
  const int64_t given = a.tokens[*a.kept - 1];
  const int token = int(given < 0 ? 0 : given >= a.vocab ? a.vocab - 1 : given);
  if (t < SuperWords) raw[t] = a.table[token / a.per_card][(token % a.per_card * StartBlocks + block) * SuperWords + t];
  __syncthreads();
  half h[2];
  {
    const Super& x = *reinterpret_cast<const Super*>(raw);
    const int part = pair >> 4, at = pair * 2 & 31;  // 32 values share a scale
    uint8_t sc, m;
    scale_min(part, x.scales, sc, m);
    const float scale = __half2float(__low2half(x.dm)) * sc, least = __half2float(__high2half(x.dm)) * m;
#pragma unroll
    for (int i = 0; i < 2; ++i) h[i] = decoded(scale, least, x.low[(part >> 1) * 32 + at + i], x.high[at + i], part & 1, part);
  }
  const float2 v = make_float2(__fadd_rn(__half2float(h[0]), 0.f), __fadd_rn(__half2float(h[1]), 0.f));  // as the four cards' sum has it: no zero below zero
  float sum[8] = {};
#pragma unroll
  for (int f = 0; f < F; ++f) {
    const float* const at = a.fn + (group * F + f) * (4 * Hidden) + col;
    float x = 0.f, y = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 w = __ldcs(reinterpret_cast<const float2*>(at + i * Hidden));
      x = i ? fmaf(v.x, w.x, x) : __fmul_rn(v.x, w.x), y = i ? fmaf(v.y, w.y, y) : __fmul_rn(v.y, w.y);
    }
    sum[f] = __fadd_rn(x, y);
  }
  if (!group) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      *reinterpret_cast<float2*>(a.residual + i * Hidden + col) = v;
      sum[6] = fmaf(v.x, v.x, fmaf(v.y, v.y, sum[6]));
    }
    sum[7] = fmaf(v.x, v.x, __fmul_rn(v.y, v.y));
  }
  const float one = fold<8>(sum);
  const int kind = lane >> 2;
  if (lane % 4 == 0 && (kind < F || !group)) a.sums[(block * 4 + (warp & 3)) * Kinds + (kind < F ? group * F + kind : Square + kind - F)] = one;
  if (!comes_last(a.arrived, StartBlocks)) return;

  float2 c[Hidden / 2 / Threads];
#pragma unroll
  for (int i = 0; i < Hidden / 2 / Threads; ++i) c[i] = __ldcg(reinterpret_cast<const float2*>(a.residual) + t + i * Threads);  // the row again: the other blocks had its pieces
  if (warp < Kinds / 8) {  // the 80 partial sums of eight kinds: lanes 32 and 64 further first, then the warp's
    float s[8] = {};
#pragma unroll
    for (int i = 0; i < 3; ++i)
      if (lane + i * 32 < Chunks) {
        const float4* at = reinterpret_cast<const float4*>(a.sums + (lane + i * 32) * Kinds + warp * 8);
        const float4 x = __ldcg(at), y = __ldcg(at + 1);
        const float now_[8] = {x.x, x.y, x.z, x.w, y.x, y.y, y.z, y.w};
#pragma unroll
        for (int k = 0; k < 8; ++k) s[k] = i ? __fadd_rn(s[k], now_[k]) : now_[k];
      }
    const float all = fold<8>(s);
    if (lane % 4 == 0) whole[warp * 8 + lane / 4] = all;
  }
  __syncthreads();
  const float inv = rsqrt_ftz(__fadd_rn(div_full(whole[Input], float(Hidden)), NormEps));
#pragma unroll
  for (int i = 0; i < Hidden / 2 / Threads; ++i) {
    const float2 w = __ldg(reinterpret_cast<const float2*>(a.norm) + t + i * Threads);
    reinterpret_cast<half2*>(a.x)[t + i * Threads] = __floats2half2_rn(__fmul_rn(__fmul_rn(c[i].x, inv), w.x), __fmul_rn(__fmul_rn(c[i].y, inv), w.y));
  }
  if (!warp) weigh(whole, whole[Square], a.scale, a.base, a.to);
  if (!t) *a.anchor = given, *a.key = a.key_is, *a.temperature = a.temperature_is, *a.bank = a.bank_is;
}

__global__ void __launch_bounds__(Threads, 1) round_kernel(const __grid_constant__ Round a, long long patience) {
  const int block = blockIdx.x;
  if (block < StartBlocks) start(a.start, block);
  else if (block == BookBlock) keep_books(a.start, a.books);
  else keys(a.keys, a.start, a.books, block - FirstKeyBlock, patience);
}
}  // namespace

extern "C" int draft5_cards() { return CardsNeeded; }
extern "C" long long draft5_round_size(int which) { return which ? sizeof(Round) : sizeof(KeyMail); }
// This card's own box, once, before any card writes into it.
extern "C" int draft5_round_open(void* own) {
  auto* box = static_cast<KeyMail*>(own);
  if (const auto rc = cudaMemset(box->part, 0x7f, sizeof(box->part))) return rc;
  if (const auto rc = cudaMemset(box->epoch, 0, sizeof(box->epoch))) return rc;
  return cudaDeviceSynchronize();
}
extern "C" int draft5_share(void* base, void* handle) { return cudaIpcGetMemHandle(static_cast<cudaIpcMemHandle_t*>(handle), base); }
// The start alone, or with the books and the keys of a round.
extern "C" int draft5_round(const Round* a, int whole, cudaStream_t stream) {
  if (whole && (a->books.rows < 1 || a->books.rows > Checked)) return cudaErrorInvalidValue;
  const int blocks = whole ? FirstKeyBlock + KeyBlocks : StartBlocks;
  round_kernel<<<blocks, Threads, 0, stream>>>(*a, v41_wait::cycles());
  return cudaGetLastError();
}
