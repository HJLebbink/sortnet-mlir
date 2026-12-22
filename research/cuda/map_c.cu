// map_c.cu times mapping C: one block per array, the keys in shared memory, one thread
// per compare, and a barrier after every layer. The network is the classic bitonic
// network, which the code builds from index rules.
//
// build.ps1 compiles map_c.cu once per size, with -DKEYS_N naming the size.
#include <cstdio>

#include "case.h"
#include "common.cuh"

#ifndef KEYS_N
#error "build.ps1 names the size with -DKEYS_N=<n>"
#endif
#ifndef TRIAL_LABEL
#error "build.ps1 names the row with -DTRIAL_LABEL=<label>"
#endif

namespace {

constexpr int kN = KEYS_N;
constexpr int kBlock = kN < 256 ? kN : 256;

// `i_of` returns the i-th position whose bit `bit` is clear, so the enumeration of a
// bitonic step has no gap.
__device__ __forceinline__ int i_of(int c, int bit) {
  return ((c & ~(bit - 1)) << 1) | (c & (bit - 1));
}

template <typename Key>
__global__ void bitonic_sort(Key * /*dst*/, Key *src, int /*arrays*/) {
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
        if ((low & k) == 0) {
          shared[low] = lo;
          shared[high] = hi;
        } else {
          shared[low] = hi;
          shared[high] = lo;
        }
      }
      __syncthreads();
    }
  }
  for (int i = threadIdx.x; i < kN; i += blockDim.x) {
    row[i] = shared[i];
  }
}

template <typename Key>
void launch_shared(Key * /*dst*/, Key *src, int arrays) {
  // The kernel sorts in place, so the kernel reads the second argument, which is where
  // the harness puts an in-place trial.
  bitonic_sort<Key><<<arrays, kBlock, size_t(kN) * sizeof(Key)>>>(nullptr, src, arrays);
  CUDA_CHECK(cudaGetLastError());
}

template <typename Key>
Kernel<Key> make_kernel() {
  Kernel<Key> kernel{};
  kernel.mapping = "C shared memory";
  kernel.config = TRIAL_TEXT;
  kernel.n = kN;
  kernel.threads = kBlock;
  kernel.arrays_per_block = 1;
  kernel.function = reinterpret_cast<const void *>(&bitonic_sort<Key>);
  kernel.shared_bytes = size_t(kN) * sizeof(Key);
  kernel.launch = &launch_shared<Key>;
  return kernel;
}

}  // namespace

int main(int argc, char **argv) {
  const Options options = parse_options(argc, argv);
  int code = 0;
  if ((options.widths & 1) != 0) {
    code |= run_trial(make_kernel<uint32_t>(), options, "u32");
  }
  if ((options.widths & 2) != 0) {
    code |= run_trial(make_kernel<uint64_t>(), options, "u64");
  }
  return code;
}
