// map_b.cu times mapping B: several keys per thread. Each thread holds 2, 4, 8 or 16
// keys in registers of fixed length. The compares inside one thread need no shuffle,
// and a compare across two threads uses one shuffle. The network is the matrix
// construction of design decision D1: one column per thread, and one merge of the
// columns across threads.
//
// build.ps1 compiles map_b.cu once per config, with -DNET_CASE naming the network.
// Run map_b.cu with no argument for the default sizes.
#include <cstdio>

#include "case.h"
#include "common.cuh"
#include "kernels.cuh"
#include "networks.gen.cuh"

#ifndef NET_CASE
#error "build.ps1 names one generated network with -DNET_CASE=<name>"
#endif

namespace {

constexpr int kBlock = 256;

template <typename Key>
void launch_warp(Key * /*dst*/, Key *src, int arrays) {
  const int per_block = kBlock / NET_TYPE::lanes;
  const int grid = (arrays + per_block - 1) / per_block;
  warp_sort<Key, NET_TYPE><<<grid, kBlock>>>(src, arrays);
  CUDA_CHECK(cudaGetLastError());
}

template <typename Key>
Kernel<Key> make_kernel() {
  Kernel<Key> kernel{};
  kernel.mapping = "B several keys per thread";
  kernel.config = NET_NAME;
  kernel.n = NET_TYPE::lanes * NET_TYPE::keys;
  kernel.threads = kBlock;
  kernel.arrays_per_block = kBlock / NET_TYPE::lanes;
  kernel.function = reinterpret_cast<const void *>(&warp_sort<Key, NET_TYPE>);
  kernel.shared_bytes = 0;
  kernel.launch = &launch_warp<Key>;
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
