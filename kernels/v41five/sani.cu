// SPDX-License-Identifier: Apache-2.0
// The three kernels without torch, for compute-sanitizer, on one card: ranks 0 and 3 in turn, the other three cards' packets sent by the waiting
// thread itself (card.h, ONE_CARD). Every buffer is a cudaMalloc of its exact size, 0xff before each run; each case runs twice and must give the
// same bytes, no unwritten token and an empty mailbox. Whether the numbers are right is test_five.py's part.
//   nvcc -DONE_CARD ... sani.cu -o sani
#include "five.cu"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {
using Bytes = std::vector<uint8_t>;
std::mt19937 rng(1223);
void ok(cudaError_t rc, const char* what) {
  if (rc != cudaSuccess) std::printf("RESULT FAIL %s: %s\n", what, cudaGetErrorString(rc)), std::exit(1);
}
template <class T, class F>
T* fill(size_t n, F f) {
  std::vector<T> v(n);
  for (auto& x : v) x = f();
  void* p;
  ok(cudaMalloc(&p, n * sizeof(T)), "cudaMalloc");
  ok(cudaMemcpy(p, v.data(), n * sizeof(T), cudaMemcpyHostToDevice), "cudaMemcpy");
  return static_cast<T*>(p);
}
template <class T>
std::vector<T> take(const T* p, size_t n) {
  std::vector<T> v(n);
  ok(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "cudaMemcpy");
  return v;
}
uint16_t small_half() { return uint16_t((rng() & 0x83ff) | ((12 + rng() % 5) << 10)); }  // finite, about 2^-3 to 2^2
}  // namespace

int main() {
  constexpr int kSlots = 2, kStride[2] = {32320, 32328};
  int bad = 0, cases = 0;
  for (const int count : {32320, 2500, 700}) {
    const int vocab = 4 * count, pitch = (count + 7) / 8 * 8, dead = vocab - 1;
    for (const int rank : {0, 3})
      for (const int rows : {6, 4, 2, 1}) {
        const int stride = count == 32320 ? kStride[rows & 1] : count, slot = rows & 1;
        const bool weighed = rows != 4;
        Mail* box[kCards];
        for (auto& b : box) b = fill<Mail>(1, [] { return Mail{}; }), ok(cudaError_t(five_open(b)), "open");
        const size_t tail = size_t(stride - count);  // the last row ends with the part, as the engine's views do
        Draw d{};
        Check c{};
        for (int k = 0; k < kCards; ++k) d.box[k] = c.box[k] = box[k];
        d.rank = c.rank = rank, d.start = c.start = rank * count, d.count = c.count = count, d.stride = c.stride = stride, d.vocab = vocab;
        d.dead = c.dead = dead, d.scale = c.scale = 0.85f, d.keyed = 0.7f, d.pitch = c.pitch = pitch, c.rows = rows, c.width = 6, c.slot = slot;
        d.logits = reinterpret_cast<half*>(fill<uint16_t>(size_t(kGuesses) * stride - tail, small_half));
        c.logits = reinterpret_cast<half*>(fill<uint16_t>(size_t(rows) * stride - tail, small_half));
        d.code = fill<uint4>(size_t(count) * 8, [] { return make_uint4(rng(), rng(), rng(), rng()); });
        d.row = fill<float4>(count, [] { return make_float4(0.01f, 100.f, 0.f, 0.f); });
        d.embed = reinterpret_cast<half*>(fill<uint16_t>(size_t(vocab) * kRank, small_half));
        d.token = fill<float4>(vocab, [] { return make_float4(0.05f, 20.f, 0.f, 7.f); });
        d.anchor = fill<int64_t>(1, [&] { return int64_t(vocab - 1); });
        int64_t* const key = fill<int64_t>(1, [] { return int64_t(rng()) << 32 | rng(); });
        d.key = c.key = key;
        int64_t place = 1000;
        d.positions = fill<int64_t>(kGuesses, [&] { return ++place; });
        place = 999;
        c.positions = fill<int64_t>(rows, [&] { return ++place; });
        float* const heat = fill<float>(1, [] { return 0.9f; });
        d.temperature = c.temperature = heat;
        d.slot = fill<int32_t>(1, [&] { return slot; });
        d.best = fill<int2>((count + kWide - 1) / kWide, [] { return make_int2(-1, -1); });
        d.arrived = fill<int32_t>(1, [] { return 0; }), d.flag = fill<int32_t>(2, [] { return 0; });
        d.tokens = fill<int64_t>(kGuesses, [] { return int64_t(-1); });
        c.score = d.score = fill<float>(size_t(kSlots) * kGuesses * pitch, [] { return 0.f; });
        c.drawn = d.drawn = fill<int64_t>(size_t(kSlots) * kGuesses * 2, [] { return int64_t(-1); });
        if (weighed) {
          d.trust = fill<float>(2 * kGuesses, [] { return 3.f; });
          d.trust_embed = fill<float>(kRank, [] { return 0.01f; }), d.row_cost = fill<float>(1, [] { return 0.03f; });
        }
        int32_t* const drafts = fill<int32_t>(rows, [] { return 0; });
        c.drafts = drafts;
        c.part = fill<float2>(size_t(kLaws) * kChunks, [] { return make_float2(0.f, 0.f); });
        c.arrived = fill<int32_t>(1, [] { return 0; }), c.state = fill<int32_t>(4, [] { return 0; }), c.norm = fill<float>(kLaws + kRows, [] { return 0.f; });
        c.best = fill<uint4>(size_t((count + kPiece - 1) / kPiece) * kRows, [] { return make_uint4(~0u, ~0u, ~0u, ~0u); });
        c.tokens = fill<int64_t>(6, [] { return int64_t(-1); }), c.kept = fill<int32_t>(1, [] { return -1; });
        std::vector<int64_t> before;
        for (int run = 0; run < 2; ++run) {
          ok(cudaMemset(d.tokens, 0xff, 8 * kGuesses), "memset"), ok(cudaMemset(c.tokens, 0xff, 48), "memset"), ok(cudaMemset(c.kept, 0xff, 4), "memset");
          ok(cudaError_t(five_draw(&d, nullptr)), "draw"), ok(cudaDeviceSynchronize(), "end of draw");
          auto all = take(d.tokens, kGuesses);
          std::vector<int32_t> ids(rows, 5);
          for (int r = 1; r < rows; ++r) ids[r] = int32_t(all[r - 1]);
          ok(cudaMemcpy(drafts, ids.data(), 4 * rows, cudaMemcpyHostToDevice), "cudaMemcpy");
          ok(cudaError_t(five_check(&c, nullptr)), "check"), ok(cudaDeviceSynchronize(), "end of check");
          for (const auto x : take(c.tokens, 6)) all.push_back(x);
          all.push_back(take(c.kept, 1)[0]);
          for (const auto x : all) bad += x < 0;
          if (run) bad += all != before;
          before = all;
          const auto mine = take(&box[rank]->data[0][0][0], 2 * kCards * kLaws);
          for (const auto& w : mine) bad += w.x != kNone || w.y != kNone || w.z != kNone || w.w != kNone;
          bad += take(c.arrived, 1)[0] != 0 || take(d.arrived, 1)[0] != 0 || take(c.state, 4)[2] != 0;
          for (int g = 0; g < kGuesses; ++g) bad += take(c.drawn + (slot * kGuesses + g) * 2 + 1, 1)[0] != -1;
        }
        ++cases;
        for (void* p : {(void*)d.logits, (void*)c.logits, (void*)d.code, (void*)d.row, (void*)d.embed, (void*)d.token, (void*)d.anchor, (void*)key, (void*)d.positions,
                        (void*)c.positions, (void*)heat, (void*)d.slot, (void*)d.best, (void*)d.arrived, (void*)d.flag, (void*)d.tokens, (void*)d.score, (void*)d.drawn,
                        (void*)d.trust, (void*)d.trust_embed, (void*)d.row_cost, (void*)drafts, (void*)c.part, (void*)c.arrived, (void*)c.state, (void*)c.norm, (void*)c.best,
                        (void*)c.tokens, (void*)c.kept, (void*)box[0], (void*)box[1], (void*)box[2], (void*)box[3]})
          if (p) ok(cudaFree(p), "cudaFree");
      }
  }
  std::printf("RESULT %s cases %d bad %d\n", bad ? "FAIL" : "OK", cases, bad);
  return bad != 0;
}
