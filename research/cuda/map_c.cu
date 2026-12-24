// map_c.cu times mapping C: one block per array, the keys in shared memory, one thread
// per compare, and a barrier after every layer. The network is the classic bitonic
// network, which the code builds from index rules.
//
// build.ps1 compiles map_c.cu once per size, with -DKEYS_N naming the size.
#include "case.h"
#include "common.cuh"

namespace {

constexpr int kN = KEYS_N;
constexpr int kThreads = std::min(kN, kBlock);

// `i_of` returns the i-th position whose bit `bit` is clear, so the enumeration of a
// bitonic step has no gap.
__device__ __forceinline__ int i_of(int c, int bit) {
  return ((c & ~(bit - 1)) << 1) | (c & (bit - 1));
}

template <typename Key>
__global__ void bitonic_sort(Key *src) {
  extern __shared__ unsigned char raw[];
  Key *shared = reinterpret_cast<Key *>(raw);
  Key *row = src + static_cast<size_t>(blockIdx.x) * kN;
  for (int i = threadIdx.x; i < kN; i += blockDim.x) {
    shared[i] = row[i];
  }
  __syncthreads();
  // A block of `k` keys is a bitonic sequence whose two halves of `k / 2` are sorted in
  // opposite directions, so the direction of a compare follows the block of `k` keys
  // that holds the compare.
  for (int k = 2; k <= kN; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      for (int c = threadIdx.x; c < kN / 2; c += blockDim.x) {
        const int low = i_of(c, j);
        const int high = low | j;
        const Key a = shared[low];
        const Key b = shared[high];
        const Key lo = a < b ? a : b;
        const Key hi = a < b ? b : a;
        const bool ascending = (low & k) == 0;
        shared[low] = ascending ? lo : hi;
        shared[high] = ascending ? hi : lo;
      }
      __syncthreads();
    }
  }
  for (int i = threadIdx.x; i < kN; i += blockDim.x) {
    row[i] = shared[i];
  }
}

template <typename Key>
Kernel<Key> make_kernel() {
  constexpr size_t shared = size_t(kN) * sizeof(Key);
  const auto launch = [](Key *, Key *src, int arrays) {
    bitonic_sort<Key><<<arrays, kThreads, shared>>>(src);
    CUDA_CHECK(cudaGetLastError());
  };
  return {"C shared memory", TRIAL_TEXT, kN, kThreads, 1,
          reinterpret_cast<const void *>(&bitonic_sort<Key>), shared, launch};
}

}  // namespace

int main(int argc, char **argv) {
  return run_widths(parse_options(argc, argv),
                    [](auto key) { return make_kernel<decltype(key)>(); });
}
