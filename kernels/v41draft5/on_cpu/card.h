// SPDX-License-Identifier: Apache-2.0
// card.h for a run on the processor: a kernel's own text, for its logic and its waits, not for speed and not for the card's memory order.
// A card has 80 units; a unit is an OS thread and runs one block at a time to its end, so a block that waits keeps its unit. A block's threads are fibers with
// real barriers and warp operations; a barrier that not all threads reach, or a warp operation that lanes reach at different lines, ends the run with a
// message. __shared__ is one per unit. Atomics and the mail between cards are the host's.
#pragma once
#include <immintrin.h>

#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>

#define __device__
#define __host__
#define __global__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __grid_constant__
#define __constant__
#define __shared__ static thread_local
#define __align__(n) __attribute__((aligned(n)))

struct int2 { int x, y; };
struct alignas(8) uint2 { unsigned x, y; };
struct float2 { float x, y; };
struct alignas(16) uint4 { unsigned x, y, z, w; };
struct alignas(16) float4 { float x, y, z, w; };
inline uint2 make_uint2(unsigned x, unsigned y) { return {x, y}; }
inline float2 make_float2(float x, float y) { return {x, y}; }
inline uint4 make_uint4(unsigned x, unsigned y, unsigned z, unsigned w) { return {x, y, z, w}; }

struct half { _Float16 v; };
using __half = half;
struct half2 { half x, y; };
inline uint16_t __half_as_ushort(half h) { uint16_t u; std::memcpy(&u, &h, 2); return u; }
inline half __ushort_as_half(uint16_t u) { half h; std::memcpy(&h, &u, 2); return h; }
inline half2 __halves2half2(half a, half b) { return {a, b}; }
inline half __low2half(half2 h) { return h.x; }
inline half __high2half(half2 h) { return h.y; }
inline half2 __hsub2(half2 a, half2 b) { return {{static_cast<_Float16>(a.x.v - b.x.v)}, {static_cast<_Float16>(a.y.v - b.y.v)}}; }
inline half __hfma(half a, half b, half c) { return {static_cast<_Float16>(double(a.v) * double(b.v) + double(c.v))}; }  // exact, then rounded once
inline half2 __hfma2(half2 a, half2 b, half2 c) { return {__hfma(a.x, b.x, c.x), __hfma(a.y, b.y, c.y)}; }
inline float __half2float(half h) { return h.v; }
inline half __float2half_rn(float f) { return {static_cast<_Float16>(f)}; }
inline float2 __half22float2(half2 h) { return {float(h.x.v), float(h.y.v)}; }
inline half2 __floats2half2_rn(float a, float b) { return {__float2half_rn(a), __float2half_rn(b)}; }

using std::max;
using std::min;
inline float __uint_as_float(unsigned u) { float f; std::memcpy(&f, &u, 4); return f; }
inline float __int_as_float(int u) { float f; std::memcpy(&f, &u, 4); return f; }
inline unsigned __float_as_uint(float f) { unsigned u; std::memcpy(&u, &f, 4); return u; }
inline int __float_as_int(float f) { int u; std::memcpy(&u, &f, 4); return u; }
inline int __float2int_rn(float f) { return int(std::nearbyintf(f)); }
inline float __fadd_rn(float a, float b) { return a + b; }
inline float __fsub_rn(float a, float b) { return a - b; }
inline float __fmul_rn(float a, float b) { return a * b; }
inline float rsqrtf(float x) { return 1.f / std::sqrt(x); }
inline float rsqrt_ftz(float a) { return 1.f / std::sqrt(a); }
inline float div_full(float a, float b) { return a / b; }
inline float exponential(float a) { return std::exp(a); }
inline uint32_t times(uint32_t a, uint32_t b) {
  _Float16 x[2], y[2];
  std::memcpy(x, &a, 4), std::memcpy(y, &b, 4);
  for (int i = 0; i < 2; ++i) x[i] = _Float16(double(x[i]) * double(y[i]));
  std::memcpy(&a, x, 4);
  return a;
}
inline unsigned __byte_perm(unsigned x, unsigned y, unsigned s) {
  const uint64_t both = uint64_t(y) << 32 | x;
  unsigned r = 0;
  for (int i = 0; i < 4; ++i) r |= unsigned(both >> 8 * (s >> 4 * i & 7) & 0xff) << 8 * i;
  return r;
}
inline int dot4(uint32_t nibbles, int e, int sum) {
  for (int i = 0; i < 4; ++i) sum += int(int8_t(nibbles >> 8 * i)) * int(int8_t(uint32_t(e) >> 8 * i));
  return sum;
}

template <typename T> inline T __ldg(const T* p) { return *p; }
template <typename T> inline T __ldcg(const T* p) { return *p; }
template <typename T> inline T __ldcs(const T* p) { return *p; }
template <typename T> inline void __stcg(T* p, T v) { *p = v; }
inline void warm(const void* at) { (void)*static_cast<const volatile unsigned*>(at); }

namespace cpu {
struct Index { unsigned x; };
[[noreturn]] inline void die(const char* what, long long line) {
  std::printf("RESULT FAIL %s, %lld\n", what, line), std::fflush(stdout), std::_Exit(1);
}
// From one fiber to another: the registers a call keeps, and the stack. (swapcontext asks the system each time, and that would be most of a run.)
extern "C" void draft5_switch(void** from, void* to);
asm(R"(
.text
.weak draft5_switch
.type draft5_switch,@function
draft5_switch:
  pushq %rbp
  pushq %rbx
  pushq %r12
  pushq %r13
  pushq %r14
  pushq %r15
  movq %rsp, (%rdi)
  movq %rsi, %rsp
  popq %r15
  popq %r14
  popq %r13
  popq %r12
  popq %rbx
  popq %rbp
  ret
)");
constexpr int Units = 80, Most = 1024;  // threads a block
constexpr size_t Stack = 64 << 10;
// The stacks of a unit's fibers. They go from launch to launch, so that the pages a fiber uses are asked of the system once.
struct Stacks {
  std::mutex one;
  std::vector<std::unique_ptr<char[]>> free;
  std::unique_ptr<char[]> take() {
    const std::lock_guard<std::mutex> own(one);
    if (free.empty()) return std::unique_ptr<char[]>(new char[Most * Stack + 16]);
    auto last = std::move(free.back());
    free.pop_back();
    return last;
  }
  void give(std::unique_ptr<char[]> s) {
    const std::lock_guard<std::mutex> own(one);
    free.push_back(std::move(s));
  }
};
inline Stacks stacks;
struct Warp { uint64_t value[2][32]; int came = 0, turn = 0, line = 0; };
struct Block {
  void* home;
  std::vector<void*> fiber;
  std::vector<char> done;
  std::unique_ptr<char[]> stack = stacks.take();
  ~Block() { stacks.give(std::move(stack)); }
  std::vector<Warp> warp;
  std::function<void()> body;
  int threads = 0, came = 0, turn = 0, line = 0, live = 0, now = 0;
  long long moved = 0;
};
inline thread_local Block block;
}  // namespace cpu
inline thread_local cpu::Index threadIdx, blockIdx, gridDim;
inline int own_thread() { return threadIdx.x; }
inline int own_block() { return blockIdx.x; }

namespace cpu {
inline void yield() {
  Block& b = block;
  const int me = b.now;
  draft5_switch(&b.fiber[me], b.home);
  threadIdx.x = me;
}
inline void barrier(int line) {
  Block& b = block;
  if (b.came && b.line != line) die("threads of a block meet at two different barriers, the later one in line", line);
  b.line = line;
  ++b.moved;
  if (++b.came == b.threads) { b.came = 0, ++b.turn; return; }
  for (const int turn = b.turn; b.turn == turn;) yield();
}
inline const uint64_t* meet(uint64_t v, int line) {
  Block& b = block;
  Warp& w = b.warp[threadIdx.x / 32];
  if (w.came && w.line != line) die("lanes of a warp meet at two different operations, the later one in line", line);
  w.line = line;
  ++b.moved;
  const int turn = w.turn;
  w.value[turn & 1][threadIdx.x % 32] = v;
  if (++w.came == 32) { w.came = 0, ++w.turn; return w.value[turn & 1]; }
  while (w.turn == turn) yield();
  return w.value[turn & 1];
}
inline void enter() {
  Block& b = block;
  b.body();
  b.done[b.now] = 1, --b.live, ++b.moved;
  draft5_switch(&b.fiber[b.now], b.home);  // nobody comes back
}
inline void run(int index, int threads, const std::function<void()>& body) {
  Block& b = block;
  b.body = body, b.threads = b.live = threads, b.came = 0;
  b.fiber.resize(threads), b.done.assign(threads, 0), b.warp.assign(threads / 32, {});
  if (threads > Most) die("more threads a block than there are stacks", threads);
  blockIdx.x = index;
  char* const first = b.stack.get() + (16 - reinterpret_cast<uintptr_t>(b.stack.get()) % 16) % 16;
  for (int t = 0; t < threads; ++t) {  // its first switch returns into `enter`, as if that had been called
    void** const top = reinterpret_cast<void**>(first + (t + 1) * Stack);
    top[-1] = nullptr, top[-2] = reinterpret_cast<void*>(&enter);
    b.fiber[t] = top - 8;
  }
  while (b.live) {
    const long long before = b.moved;
    for (int t = 0; t < threads; ++t)
      if (!b.done[t]) b.now = threadIdx.x = t, draft5_switch(&b.home, b.fiber[t]);
    if (b.live && b.moved == before) die("a block's threads wait for ones that have left or are elsewhere, at line", b.line);
  }
}
inline void launch(int blocks, int threads, const std::function<void()>& body) {
  std::atomic<int> next{0};
  std::vector<std::thread> units;
  for (int u = 0; u < min(blocks, Units); ++u)
    units.emplace_back([&] {
      for (int i; (i = next++) < blocks;) gridDim.x = blocks, run(i, threads, body);
    });
  for (auto& u : units) u.join();
}
}  // namespace cpu
#define __syncthreads() cpu::barrier(__LINE__)
template <typename T> inline uint64_t cpu_bits(T v) { static_assert(sizeof v <= 8); uint64_t u = 0; std::memcpy(&u, &v, sizeof v); return u; }
template <typename T> inline T cpu_from(uint64_t b) { T v; std::memcpy(&v, &b, sizeof v); return v; }
#define __shfl_xor_sync(mask, v, k) cpu_from<std::remove_cvref_t<decltype(v)>>(cpu::meet(cpu_bits(v), __LINE__)[(threadIdx.x & 31) ^ (k)])
#define __shfl_sync(mask, v, k) cpu_from<std::remove_cvref_t<decltype(v)>>(cpu::meet(cpu_bits(v), __LINE__)[(k) & 31])
template <typename T> inline T atomicAdd(T* p, T v) { return __atomic_fetch_add(p, v, __ATOMIC_SEQ_CST); }
inline unsigned atomicInc(unsigned* p, unsigned most) {
  unsigned old = __atomic_load_n(p, __ATOMIC_RELAXED);
  while (!__atomic_compare_exchange_n(p, &old, old >= most ? 0u : old + 1u, false, __ATOMIC_SEQ_CST, __ATOMIC_RELAXED)) {}
  return old;
}
inline void __threadfence() { std::atomic_thread_fence(std::memory_order_seq_cst); }

#ifdef ONE_CARD
constexpr int CardsNeeded = 1;
#else
constexpr int CardsNeeded = 4;
#endif
// A look at another card or block: let the others run, and sleep if it takes them long; two minutes without an answer end the test.
inline long long now() { return std::chrono::steady_clock::now().time_since_epoch() / std::chrono::nanoseconds(1); }
inline void look(long long since, [[maybe_unused]] long long patience, const char* wait, uint32_t seen) {
  static thread_local unsigned looks = 0;
  if (++looks % 64) return;
  const long long waited = now() - since;
  if (waited > 120'000'000'000ll) cpu::die(wait, seen);
  if (waited < 200'000) std::this_thread::yield();
  else std::this_thread::sleep_for(std::chrono::microseconds(100));
}
inline std::atomic_ref<unsigned> cpu_word(const unsigned& w) { return std::atomic_ref<unsigned>(const_cast<unsigned&>(w)); }
// Sixteen aligned bytes in one piece, as on the card: any of the four words may be the one that tells of the packet's arrival.
inline void put_packet(uint4* to, uint4 v) { asm volatile("vmovdqa %1, %0" : "=m"(*to) : "x"(std::bit_cast<__m128i>(v)) : "memory"); }
inline uint4 get_packet(const uint4* from) {
  __m128i v;
  asm volatile("vmovdqa %1, %0" : "=x"(v) : "m"(*from) : "memory");
  return std::bit_cast<uint4>(v);
}
inline void look(long long since, [[maybe_unused]] long long patience, const char* wait, uint32_t seen, [[maybe_unused]] uint4* from, [[maybe_unused]] uint4 own) {
#ifdef ONE_CARD
  put_packet(from, own);
#endif
  look(since, patience, wait, seen);
}

// A tensor-core step, each entry's four products added exactly and rounded once into the FP32 sum.
#define MMA(C, A0, A1, B0, B1) cpu::mma<false>(C, uint64_t(A0) | uint64_t(A1) << 32, uint64_t(B0) | uint64_t(B1) << 32, __LINE__)
#define MMA_ROWS(C, A0, A1, B0, B1) cpu::mma<true>(C, uint64_t(A0) | uint64_t(A1) << 32, uint64_t(B0) | uint64_t(B1) << 32, __LINE__)
namespace cpu {
template <bool ByRows>
inline void mma(float (&sum)[8], uint64_t a, uint64_t b, int line) {
  uint64_t A[32], B[32];
  std::memcpy(A, meet(a, line), sizeof A);
  std::memcpy(B, meet(b, line), sizeof B);
  const int lane = threadIdx.x & 31, group = lane & 12;
  for (int i = 0; i < 8; ++i) {
    const int r = (lane & 1) + (i & 2) + 4 * (lane >> 4), c = (lane & 2) + 4 * (i >> 2) + (i & 1);
    _Float16 x[4], y[4];
    std::memcpy(x, A + ((r & 3) | group | (r >> 2) << 4), 8);
    double s = sum[i];
    for (int k = 0; k < 4; ++k) {
      std::memcpy(y, B + ((ByRows ? k : c & 3) | group | (c >> 2) << 4), 8);
      s += double(x[k]) * double(y[ByRows ? c & 3 : k]);
    }
    sum[i] = float(s);
  }
}
}  // namespace cpu

using cudaStream_t = void*;
using cudaError_t = int;
constexpr int cudaSuccess = 0, cudaErrorInvalidValue = 1, cudaFuncAttributeMaxDynamicSharedMemorySize = 0;
inline int cudaMemset(void* p, int v, size_t n) { return std::memset(p, v, n), 0; }
inline int cudaGetLastError() { return 0; }
inline int cudaDeviceSynchronize() { return 0; }
template <class F> int cudaFuncSetAttribute(F, int, size_t) { return 0; }
using cudaIpcMemHandle_t = void*;
inline int cudaIpcGetMemHandle(cudaIpcMemHandle_t*, void*) { return 0; }
#define ROOM(T, name) static thread_local std::unique_ptr<T> name##_(new T); T& name = *name##_
