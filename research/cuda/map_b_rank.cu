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
#include "case.h"
#include "common.cuh"

namespace {

constexpr int kN = KEYS_N;

template <typename Key>
__global__ void rank_sort(Key *src) {
  const int array = blockIdx.x * blockDim.x + threadIdx.x;
  Key *row = src + static_cast<size_t>(array) * kN;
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
#pragma unroll
  for (int i = 0; i < kN; ++i) {
    // The ranks are a permutation, so each key goes straight to the position of the
    // rank.
    row[rank[i]] = v[i];
  }
}

template <typename Key>
Kernel<Key> make_kernel() {
  const auto launch = [](Key *, Key *src, int arrays) {
    rank_sort<Key><<<(arrays + kBlock - 1) / kBlock, kBlock>>>(src);
    CUDA_CHECK(cudaGetLastError());
  };
  // One thread sorts one array.
  return {"B one thread per array", TRIAL_TEXT, kN, kBlock, kBlock,
          reinterpret_cast<const void *>(&rank_sort<Key>), 0, launch};
}

}  // namespace

int main(int argc, char **argv) {
  return run_widths(parse_options(argc, argv),
                    [](auto key) { return make_kernel<decltype(key)>(); });
}
