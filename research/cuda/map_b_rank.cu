// map_b_rank.cu times the baseline of one thread per array: one thread sorts a whole
// array alone, with no shuffle and no shared memory. The array lives in the registers
// of the sorting thread. The sort is a rank sort, because a rank sort does one amount
// of work whatever the keys are, so the timing does not depend on the input.
//
// Every key gets the number of keys that must come before the key. The rank of one of
// two equal keys follows the position of the key. The ranks come out 0, 1, ... n-1
// even when keys repeat, so each key can go straight to the position that the rank
// names. Every loop runs a fixed number of times, so no thread of a warp takes a
// different path. A comparison sort would take a path that depends on the keys.
//
// build.ps1 compiles map_b_rank.cu once per size, with -DKEYS_N naming the size.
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
constexpr int kBlock = 256;

template <typename Key>
__global__ void rank_sort(Key * /*dst*/, Key *src, int arrays) {
  const int array = blockIdx.x * blockDim.x + threadIdx.x;
  const Key *row = src + static_cast<size_t>(array) * kN;
  Key v[kN];
#pragma unroll
  for (int i = 0; i < kN; ++i) {
    v[i] = row[i];
  }
  int rank[kN];
#pragma unroll
  for (int i = 0; i < kN; ++i) {
    // before counts the keys of the array that come before key i.
    int before = 0;
#pragma unroll
    for (int j = 0; j < kN; ++j) {
      before += (v[j] < v[i]) || ((v[j] == v[i]) && (j < i));
    }
    rank[i] = before;
  }
  Key *to = src + static_cast<size_t>(array) * kN;
#pragma unroll
  for (int i = 0; i < kN; ++i) {
    // The ranks are a permutation, so each key goes straight to the position of the
    // rank.
    to[rank[i]] = v[i];
  }
}

template <typename Key>
void launch_rank(Key * /*dst*/, Key *src, int arrays) {
  const int blocks = (arrays + kBlock - 1) / kBlock;
  rank_sort<Key><<<blocks, kBlock>>>(nullptr, src, arrays);
  CUDA_CHECK(cudaGetLastError());
}

template <typename Key>
Kernel<Key> make_kernel() {
  Kernel<Key> kernel{};
  kernel.mapping = "B one thread per array";
  kernel.config = TRIAL_TEXT;
  kernel.n = kN;
  kernel.threads = kBlock;
  kernel.arrays_per_block = kBlock;  // one thread sorts one array
  kernel.function = reinterpret_cast<const void *>(&rank_sort<Key>);
  kernel.shared_bytes = 0;
  kernel.launch = &launch_rank<Key>;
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
