// SPDX-License-Identifier: Apache-2.0
// PP_INPUT_FIRST, from the two pieces of the earlier six-row hop.
// A gate is one block. Copy grids only copy. No peer waits beside attention.
#include <cuda_runtime.h>
#include <cstdint>
#ifdef ENTER_CPU
#include <chrono>
#endif

namespace {
constexpr int Cards = 4, Slots = 8, Threads = 256;
constexpr int First = 5, Rest = 30, Tiles = First + Rest;
constexpr int Input = 6 * 5120 * 2 / Cards, Rows = 6 * 512 * 2 / Cards;
constexpr int Keys = 6 * 128 * 2 / Cards, Pre = 6 * 4 * 4 / Cards;
constexpr int Hidden = 6 * 4 * 5120 * 4 / Cards;
constexpr int Unit = sizeof(uint4);
static_assert(Hidden == Rest * Threads * Unit);
static_assert((Input + Rows + Keys) / Unit + Pre / 4 <= First * Threads);

struct Tile { uint4 words[Threads]; };
struct alignas(256) Landing {
  Tile tiles[Tiles];
  uint32_t flags[Tiles];
};
struct alignas(128) Relay {
  Tile tiles[Cards - 1][Tiles];
  uint32_t flags[Tiles][Cards];
  uint32_t read[Cards];
};
static_assert(sizeof(Landing) == 143616 && sizeof(Relay) == 430720);

struct Fields {
  char *input, *pre, *rows, *keys, *hidden;
};
struct Take {
  int rank;
  const uint32_t* turn;
  const Landing* landing;
  Relay* relays[Cards];
  Fields out;
  uint32_t *taken, *status;
  int64_t limit;
};

#ifndef ENTER_CPU
__device__ __forceinline__ uint32_t acquire(const uint32_t* p) {
  uint32_t n;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(n) : "l"(p) : "memory");
  return n;
}
__device__ __forceinline__ void publish(uint32_t* p, uint32_t n) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(n) : "memory");
}
#else
inline uint32_t acquire(const uint32_t* p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
inline void publish(uint32_t* p, uint32_t n) { __atomic_store_n(p, n, __ATOMIC_RELEASE); }
inline int64_t clock64() { return std::chrono::steady_clock::now().time_since_epoch().count(); }
inline void __nanosleep(int) { std::this_thread::yield(); }
inline bool __all_sync(unsigned, bool value) {
  uint32_t lane[4] = {uint32_t(value)};
  const auto* warp = cpu::meet(lane);
  for (int i = 0; i < 32; ++i) if (!warp[i][0]) return false;
  return true;
}
#endif

// One lane moves 16 bytes, except for a quarter of pre (six individual
// FP32 words). Keep padding and the absent mirror off the wire.
struct Place {
  char* p;
  bool scalar;

  __device__ uint4 get() const {
    if (scalar) return {*reinterpret_cast<uint32_t*>(p), 0, 0, 0};
    return *reinterpret_cast<uint4*>(p);
  }
  __device__ void put(uint4 value) const {
    if (scalar) *reinterpret_cast<uint32_t*>(p) = value.x;
    else *reinterpret_cast<uint4*>(p) = value;
  }
};
__device__ __forceinline__ Place place(Fields f, int rank, int tile) {
  if (tile >= First) {
    const int at = (tile - First) * Threads + threadIdx.x;
    return {f.hidden + rank * Hidden + at * Unit, false};
  }
  int offset = (tile * Threads + threadIdx.x) * Unit;
  if (offset < Input) return {f.input + rank * Input + offset, false};
  offset -= Input;
  if (offset < Rows) return {f.rows ? f.rows + rank * Rows + offset : nullptr, false};
  offset -= Rows;
  if (offset < Keys) return {f.keys ? f.keys + rank * Keys + offset : nullptr, false};
  offset = (offset - Keys) / Unit * 4;
  return {offset < Pre ? f.pre + rank * Pre + offset : nullptr, true};
}

__global__ void send(int rank, Fields f, Landing* slot, uint32_t n, int start) {
  const int tile = start + blockIdx.x;
  const Place src = place(f, rank, tile);
  if (src.p) slot->tiles[tile].words[threadIdx.x] = src.get();
  __syncthreads();
  if (threadIdx.x == 0) publish(&slot->flags[tile], n);
}

// The first gate also protects the relay writer: all three destinations
// must have finished the old round in this slot. A local host ack alone
// only frees the landing. All lanes share one deadline and one failure.
__global__ void gate(Take a, int start, bool peers) {
  const uint32_t n = *a.turn;
  if (!n) return;
  const auto& relay = a.relays[0][n % Slots];
  const int lane = threadIdx.x, tile = start + lane;
  const int64_t begin = clock64();
  while (true) {
    bool ready = true;
    if (lane < (start ? Rest : First)) {
      if (peers) {
#pragma unroll
        for (int k = 1; k < Cards; ++k)
          ready &= acquire(&relay.flags[tile][k]) == n;
      } else {
        ready = acquire(&a.landing[n % Slots].flags[tile]) == n;
        if (!start && lane > 0 && lane < Cards && n > Slots)
          ready &= acquire(&relay.read[lane]) == n - Slots;
      }
    }
    if (__all_sync(0xffffffff, ready)) return;
    if (!__all_sync(0xffffffff, clock64() - begin < a.limit)) {
      if (lane == 0) {
        publish(a.status, n);
#ifndef ENTER_CPU
        __threadfence_system();
        asm volatile("trap;");
#endif
      }
      return;
    }
    __nanosleep(500);
  }
}

__global__ void scatter(Take a, int start) {
  const uint32_t n = *a.turn;
  if (!n) return;
  const int tile = start + blockIdx.x, slot = n % Slots;
  const Place own = place(a.out, a.rank, tile);
  if (own.p) {
    const uint4 v = a.landing[slot].tiles[tile].words[threadIdx.x];
    own.put(v);
#pragma unroll
    for (int k = 1; k < Cards; ++k) {
      auto& peer = a.relays[k][slot];
      peer.tiles[Cards - k - 1][tile].words[threadIdx.x] = v;
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
#pragma unroll
    for (int k = 1; k < Cards; ++k) {
      auto& peer = a.relays[k][slot];
      publish(&peer.flags[tile][Cards - k], n);
    }
  }
}

__global__ void gather(Take a, int start) {
  const uint32_t n = *a.turn;
  if (!n) return;
  const int tile = start + blockIdx.x;
  const auto& relay = a.relays[0][n % Slots];
#pragma unroll
  for (int k = 1; k < Cards; ++k) {
    const Place dst = place(a.out, (a.rank + k) % Cards, tile);
    if (dst.p) dst.put(relay.tiles[k - 1][tile].words[threadIdx.x]);
  }
}

// A separate launch makes the receipt follow the last read in every block.
__global__ void release(Take a) {
  const uint32_t n = *a.turn;
  if (!n) return;
  if (threadIdx.x) return;
#pragma unroll
  for (int k = 1; k < Cards; ++k)
    publish(&a.relays[k][n % Slots].read[Cards - k], n);
  publish(a.taken, n);
}

bool aligned(const void* p, int bytes) {
  return p && reinterpret_cast<uintptr_t>(p) % bytes == 0;
}
bool valid(int rank, Fields f) {
  return rank >= 0 && rank < Cards && aligned(f.input, Unit) &&
         aligned(f.pre, 4) && aligned(f.hidden, Unit) &&
         ((!f.rows && !f.keys) || (aligned(f.rows, Unit) && aligned(f.keys, Unit)));
}
int move(const Take* t, int rest, bool peers, cudaStream_t stream) {
  if (!t || !valid(t->rank, t->out) || !aligned(t->landing, 256) ||
      !aligned(t->taken, 4) || !aligned(t->status, 4) || !aligned(t->turn, 4) ||
      (rest != 0 && rest != 1) || t->limit <= 0) return cudaErrorInvalidValue;
  for (auto p : t->relays) if (!aligned(p, 128)) return cudaErrorInvalidValue;
  // Rotate once on the host. A variable array index costs 120 bytes
  // of local stack per thread on Volta.
  Take a = *t;
  for (int k = 0; k < Cards; ++k) a.relays[k] = t->relays[(a.rank + k) % Cards];
  const int start = rest ? First : 0, count = rest ? Rest : First;
  gate<<<1, 32, 0, stream>>>(a, start, peers);
#ifdef ENTER_CPU
  if (*a.status) return 2;  // The device traps on this same gate.
#endif
  if (int error = cudaGetLastError()) return error;
  if (peers) {
    gather<<<count, Threads, 0, stream>>>(a, start);
    if (int error = cudaGetLastError()) return error;
    if (rest) release<<<1, 32, 0, stream>>>(a);
  } else {
    scatter<<<count, Threads, 0, stream>>>(a, start);
  }
  return cudaGetLastError();
}
}  // namespace

extern "C" int64_t v41enter_landing_bytes() { return sizeof(Landing); }
extern "C" int64_t v41enter_relay_bytes() { return sizeof(Relay); }
extern "C" int v41enter_send(int rank, char* input, char* pre, char* rows,
                             char* keys, char* hidden, Landing* slot,
                             uint32_t n, cudaStream_t stream) {
  Fields f{input, pre, rows, keys, hidden};
  if (!valid(rank, f) || !aligned(slot, 256) || !n) return cudaErrorInvalidValue;
  send<<<First, Threads, 0, stream>>>(rank, f, slot, n, 0);
  if (int error = cudaGetLastError()) return error;
  send<<<Rest, Threads, 0, stream>>>(rank, f, slot, n, First);
  return cudaGetLastError();
}
extern "C" int v41enter_post(const Take* t, int rest, cudaStream_t stream) {
  return move(t, rest, false, stream);
}
extern "C" int v41enter_finish(const Take* t, int rest, cudaStream_t stream) {
  return move(t, rest, true, stream);
}
