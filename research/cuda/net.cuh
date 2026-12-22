// net.cuh holds the compare-exchange primitives of the mapping trials. A generated
// network calls the primitives, one call per compare-exchange.
#ifndef SORTNET_CUDA_NET_CUH
#define SORTNET_CUDA_NET_CUH

#include <cstdint>
#include <cuda_runtime.h>

// Ce names one compare-exchange of a network by the two positions of the exchange. After
// the exchange, position `low` holds the smaller key and `high` the larger one. Position
// `r * lanes + lane` stands for register `r` of lane `lane`, the layout of the matrix
// construction of design decision D1. A lane is a thread of one warp, and a register is
// one of the keys that the thread holds.
struct Ce {
  uint16_t low;
  uint16_t high;
  uint16_t layer;
};

// `ce_key` compares the keys of one thread of a warp with the keys of one other thread of
// the warp. `v` holds the keys of the thread, `lane` is the number of the thread inside
// the warp, and `Lanes` is the number of threads that share one array.
//
// One shuffle serves the exchange. Every lane of the warp runs the shuffle, so the two
// partners read the key of the other partner in one instruction.
template <typename Key, int Lanes, int Keys, int Low, int High>
__device__ __forceinline__ void ce_key(Key (&v)[Keys], int lane) {
  static_assert(Low < High, "a compare-exchange names its lower position first");
  constexpr int low_lane = Low % Lanes;
  constexpr int high_lane = High % Lanes;
  constexpr int low_reg = Low / Lanes;
  constexpr int high_reg = High / Lanes;
  static_assert(low_reg < Keys && high_reg < Keys,
                "a position names a register the thread does not hold");
  const Key a = v[low_reg];
  const Key b = v[high_reg];
  if constexpr (low_lane == high_lane) {
    // Both keys already sit in one thread, so the compare needs no shuffle.
    if (lane == low_lane) {
      v[low_reg] = a < b ? a : b;
      v[high_reg] = a < b ? b : a;
    }
  } else {
    // `low_lane ^ high_lane` sends each of the two lanes the key of the other, and keeps
    // every other lane reading the key of the lane, a key the lane then ignores.
    const Key own = lane == low_lane ? a : (lane == high_lane ? b : Key(0));
    const Key other = __shfl_xor_sync(0xffffffffu, own, low_lane ^ high_lane);
    if (lane == low_lane) {
      v[low_reg] = a < other ? a : other;
    } else if (lane == high_lane) {
      v[high_reg] = other < b ? b : other;
    }
  }
}

// `my_partner` returns the far position of the compare-exchange of the layer held in
// `net[start:end]` that position `pos` belongs to, or -1 when no exchange holds `pos`.
// `side` is 0 when `pos` is the lower position and 1 when `pos` is the higher one.
//
// The compare-exchanges of one layer are disjoint, so a thread meets at most one exchange.
// The name avoids `far`, which the Windows headers define as a macro.
__device__ __forceinline__ int my_partner(const Ce *net, int start, int end, int pos, int &side) {
  for (int i = start; i < end; ++i) {
    const Ce ce = net[i];
    if (ce.low == pos) {
      side = 0;
      return ce.high;
    }
    if (ce.high == pos) {
      side = 1;
      return ce.low;
    }
  }
  side = 0;
  return -1;
}

// `sort_over_warps` sorts one array whose keys sit in the threads of `Warps` warps of
// one block, one key per thread. `v` is the key of the thread, and `buf` holds two shared
// buffers of `block_threads` keys each.
//
// A layer whose compares stay inside one warp runs on registers and one shuffle. A
// layer that reaches across warps publishes every key to shared memory first, and the
// two partners read the key of the other partner from there. The two buffers alternate,
// so one barrier per such a layer is enough: a thread reaches the barrier of the next
// layer only after every thread has finished reading the buffer that the layer writes.
template <typename Key, int Warps>
__device__ __forceinline__ void sort_over_warps(Key &v, Key *buf, const Ce *net, int count,
                                                 const uint8_t *cross, int block_threads) {
  constexpr int n = Warps * 32;
  const int thread = threadIdx.x;
  const int lane = thread & 31;
  const int pos = thread % n;
  const int base = thread - pos;
  int current = 0;
  int start = 0;
  while (start < count) {
    const int layer = net[start].layer;
    int end = start + 1;
    while (end < count && net[end].layer == layer) {
      ++end;
    }
    const bool crosses = cross[layer] != 0;
    int side = 0;
    if (crosses) {
      buf[current * block_threads + thread] = v;
      __syncthreads();
      const int partner = my_partner(net, start, end, pos, side);
      if (partner >= 0) {
        const Key other = buf[current * block_threads + base + partner];
        v = side == 0 ? (v < other ? v : other) : (other < v ? v : other);
      }
      current ^= 1;
    } else {
      const int partner = my_partner(net, start, end, pos, side);
      // Every lane runs the shuffle, so the warp stays together. A thread outside the
      // layer reads the key of the thread back, a key the thread then ignores.
      const Key other =
          __shfl_xor_sync(0xffffffffu, v, partner < 0 ? 0 : (lane ^ (partner & 31)));
      if (partner >= 0 && (partner & ~31) == (pos & ~31)) {
        v = side == 0 ? (v < other ? v : other) : (other < v ? v : other);
      }
    }
    start = end;
  }
}

#endif  // SORTNET_CUDA_NET_CUH
