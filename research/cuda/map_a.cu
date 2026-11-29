// map_a.cu times mapping A: one key per thread. A warp holds 32 keys, so an array of 16
// or 32 keys is the work of one warp, and one layer is a shuffle with the partner lane.
// An array of 64 to 256 keys spans the warps of one block, and the layers that reach
// across a warp boundary meet in shared memory.
//
// The build script compiles this file once per config, with -DNET_CASE naming the
// network. Run it with --help to see the timing switches.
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
constexpr int kKeysPerThread = 1;

const Ce *g_net = nullptr;        // the compare-exchanges of the network
const uint8_t *g_cross = nullptr;  // the layers that reach across a warp

template <typename Key>
void launch_warp(Key * /*dst*/, Key *src, int arrays) {
  const int per_block = kBlock / NET_TYPE::lanes;
  const int grid = (arrays + per_block - 1) / per_block;
  warp_sort<Key, NET_TYPE><<<grid, kBlock>>>(src, arrays);
  CUDA_CHECK(cudaGetLastError());
}

template <typename Key>
void launch_block(Key * /*dst*/, Key *src, int arrays) {
  const int per_block = kBlock / (NET_TYPE::lanes * NET_TYPE::keys);
  const int grid = (arrays + per_block - 1) / per_block;
  const size_t shared = 2 * size_t(kBlock) * sizeof(Key);
  block_sort<Key, NET_TYPE::keys><<<grid, kBlock, shared>>>(src, arrays, g_net, NET_TYPE::count,
                                                             g_cross, per_block);
  CUDA_CHECK(cudaGetLastError());
}

template <typename Key>
Kernel<Key> make_kernel() {
  Kernel<Key> kernel{};
  kernel.mapping = "A one key per thread";
  kernel.config = NET_NAME;
  kernel.n = NET_TYPE::lanes * NET_TYPE::keys;
  kernel.threads = kBlock;
  if constexpr (NET_TYPE::keys == kKeysPerThread) {
    kernel.arrays_per_block = kBlock / NET_TYPE::lanes;
    kernel.function = reinterpret_cast<const void *>(&warp_sort<Key, NET_TYPE>);
    kernel.shared_bytes = 0;
    kernel.launch = &launch_warp<Key>;
  } else {
    kernel.arrays_per_block = kBlock / (NET_TYPE::lanes * NET_TYPE::keys);
    kernel.function = reinterpret_cast<const void *>(&block_sort<Key, NET_TYPE::keys>);
    kernel.shared_bytes = 2 * size_t(kBlock) * sizeof(Key);
    kernel.launch = &launch_block<Key>;
  }
  return kernel;
}

}  // namespace

int main(int argc, char **argv) {
  const Options options = parse_options(argc, argv);
  if constexpr (NET_TYPE::keys > kKeysPerThread) {
    // The block kernel reads its compare-exchanges and its layer flags from memory.
    Ce *net = nullptr;
    uint8_t *cross = nullptr;
    CUDA_CHECK(cudaMalloc(&net, sizeof NET_LIST));
    CUDA_CHECK(cudaMemcpy(net, NET_LIST, sizeof NET_LIST, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&cross, sizeof NET_CROSS));
    CUDA_CHECK(cudaMemcpy(cross, NET_CROSS, sizeof NET_CROSS, cudaMemcpyHostToDevice));
    g_net = net;
    g_cross = cross;
  }
  int code = 0;
  if ((options.widths & 1) != 0) {
    code |= run_trial(make_kernel<uint32_t>(), options, "u32");
  }
  if ((options.widths & 2) != 0) {
    code |= run_trial(make_kernel<uint64_t>(), options, "u64");
  }
  return code;
}
