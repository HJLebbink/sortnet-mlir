// map_a.cu times mapping A: one key per thread. A warp holds 32 keys, so an array of 16
// or 32 keys is the work of one warp, and one layer is a shuffle with the partner lane.
// An array of 64 to 256 keys spans the warps of one block, and the layers that reach
// across a warp boundary meet in shared memory.
//
// build.ps1 compiles map_a.cu once per config, with -DNET_CASE naming the network.
#include "case.h"
#include "common.cuh"
#include "kernels.cuh"
#include "networks.gen.cuh"

namespace {

const Ce *g_net = nullptr;         // the compare-exchanges of the network
const uint8_t *g_cross = nullptr;  // the layers that reach across a warp

// `on_device` returns a device copy of a constant table.
template <typename Entry, size_t Count>
const Entry *on_device(const Entry (&table)[Count]) {
  Entry *copy = nullptr;
  CUDA_CHECK(cudaMalloc(&copy, sizeof table));
  CUDA_CHECK(cudaMemcpy(copy, table, sizeof table, cudaMemcpyHostToDevice));
  return copy;
}

template <typename Key>
Kernel<Key> make_kernel() {
  constexpr const char *mapping = "A one key per thread";
  // The generated type of a network of several warps counts the warps as keys per thread.
  constexpr int warps = NET_TYPE::keys;
  if constexpr (warps == 1) {
    return warp_trial<Key, NET_TYPE>(mapping, NET_NAME);
  } else {
    constexpr int per_block = kBlock / NET_TYPE::n;
    constexpr size_t shared = 2 * size_t(kBlock) * sizeof(Key);
    const auto launch = [](Key *, Key *src, int arrays) {
      block_sort<Key, NET_TYPE::keys><<<(arrays + per_block - 1) / per_block, kBlock, shared>>>(
          src, arrays, g_net, NET_TYPE::count, g_cross, per_block);
      CUDA_CHECK(cudaGetLastError());
    };
    return {mapping,   NET_NAME,
            NET_TYPE::n, kBlock,
            per_block, reinterpret_cast<const void *>(&block_sort<Key, warps>),
            shared,    launch};
  }
}

}  // namespace

int main(int argc, char **argv) {
  const Options options = parse_options(argc, argv);
  if constexpr (NET_TYPE::keys > 1) {
    // The block kernel reads the compare-exchanges and the layer flags from memory.
    g_net = on_device(NET_LIST);
    g_cross = on_device(NET_CROSS);
  }
  return run_widths(options, [](auto key) { return make_kernel<decltype(key)>(); });
}
