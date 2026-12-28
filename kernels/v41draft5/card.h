// SPDX-License-Identifier: Apache-2.0
// What the drafter's kernels in this folder need of SM70 beyond CUDA C++: packets of 16 bytes that arrive whole, waits that end, tensor-core steps,
// the short forms of a root, a quotient and e^x. on_cpu/card.h has the same names for a run on the processor; shared.h uses either.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cassert>
#include <cstdint>

// One card can stand for four in a test: a waiting thread then sends the other cards' packets itself. Such a build says so, and the engine refuses it.
#ifdef ONE_CARD
constexpr int CardsNeeded = 1;
#else
constexpr int CardsNeeded = 4;
#endif

__device__ __forceinline__ void put_packet(uint4* to, uint4 v) {
  asm volatile("st.volatile.global.v4.b32 [%0], {%1,%2,%3,%4};" : : "l"(to), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ uint4 get_packet(const uint4* from) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(from) : "memory");
  return v;
}

// No wait is endless. After half a minute the launch ends in a fault, which ends the server. CUDA then prints the wait's name, the block and the thread,
// and in the place of a line number what the thread still saw.
constexpr long long Patience = 46'000'000'000ll;  // cycles: 30 s
__device__ __forceinline__ long long now() { return clock64(); }
__device__ __forceinline__ void look(long long since, const char* wait, uint32_t seen) {
  if (clock64() - since > Patience) __assert_fail(wait, "v41draft5", seen, "waited 30 s");
}
// The same while a packet of another card is awaited.
__device__ __forceinline__ void look(long long since, const char* wait, uint32_t seen, [[maybe_unused]] uint4* from, [[maybe_unused]] uint4 own) {
#ifdef ONE_CARD
  put_packet(from, own);
#endif
  look(since, wait, seen);
}

// Brings the 32 bytes of an address into the unit's own cache; nobody waits for them here.
__device__ __forceinline__ void warm(const void* at) {
  [[maybe_unused]] unsigned v;
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(at));
}
__device__ __forceinline__ int dot4(uint32_t nibbles, int e, int sum) {  // bytes 0..15 are the same signed
  asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(sum) : "r"(nibbles), "r"(e), "r"(sum));
  return sum;
}
__device__ __forceinline__ uint32_t times(uint32_t a, uint32_t b) {  // two pairs of FP16
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(a) : "r"(a), "r"(b));
  return a;
}
__device__ __forceinline__ float rsqrt_ftz(float a) {
  float z;
  asm("rsqrt.approx.ftz.f32 %0,%1;" : "=f"(z) : "f"(a));
  return z;
}
__device__ __forceinline__ float div_full(float a, float b) {
  float z;
  asm("div.full.f32 %0,%1,%2;" : "=f"(z) : "f"(a), "f"(b));
  return z;
}
__device__ __forceinline__ float exponential(float a) {
  float z;
  asm("ex2.approx.f32 %0,%1;" : "=f"(z) : "f"(__fmul_rn(a, __uint_as_float(0x3fb8aa3b))));
  return z;
}

// C[8 x 8] += A[8 x 4] B[4 x 8] in each group of eight lanes (lane & 12): the lane brings row and column (lane & 3) + 4 (lane >> 4), four inputs each.
// Register i of C is row (lane & 1) + (i & 2) + 4 (lane >> 4), column (lane & 2) + 4 (i >> 2) + (i & 1).
#define MMA_AS(FORM, C, A0, A1, B0, B1)                                                                                                    \
  asm volatile("mma.sync.aligned.m8n8k4.row." FORM ".f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};" \
               : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]), "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                           \
               : "r"(A0), "r"(A1), "r"(B0), "r"(B1))
#define MMA(C, A0, A1, B0, B1) MMA_AS("col", C, A0, A1, B0, B1)
#define MMA_ROWS(C, A0, A1, B0, B1) MMA_AS("row", C, A0, A1, B0, B1)  // the lane brings columns 4 (lane >> 4) + 0..3 of the one input lane & 3

// The thread's and the block's number, read again where they are asked for. What the compiler sees as the same in each turn of a loop it computes before the
// loop, for all turns, and there are no registers to keep all of that.
__device__ __forceinline__ int own_thread() {
  int t;
  asm volatile("mov.u32 %0, %%tid.x;" : "=r"(t));
  return t;
}
__device__ __forceinline__ int own_block() {
  int b;
  asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(b));
  return b;
}

// Shared memory above 48 KB is given at the launch.
extern __shared__ __align__(16) unsigned char room_bytes[];
#define ROOM(T, name) T& name = *reinterpret_cast<T*>(room_bytes)
