// kernels.cuh holds the two device entry points of the mapping trials. The warp kernel
// puts `Net::keys` keys of one array in every thread of a warp. The block kernel puts
// one key in every thread of a block that spans `Warps` warps.
#ifndef SORTNET_CUDA_KERNELS_CUH
#define SORTNET_CUDA_KERNELS_CUH

#include "common.cuh"
#include "net.cuh"

// `warp_sort` sorts the arrays of the grid, one array per group of `Net::lanes` threads.
// Position `r * lanes + lane` of an array is register `r` of the thread's own register
// file, so a thread reads and writes only the `Net::keys` keys of the thread.
template <typename Key, typename Net>
__global__ void warp_sort(Key *keys, int arrays) {
  constexpr int lanes = Net::lanes;
  constexpr int per_thread = Net::keys;
  constexpr int n = lanes * per_thread;
  const int thread = blockIdx.x * blockDim.x + threadIdx.x;
  const int array = thread / lanes;
  if (array >= arrays) {
    // Only the warp kernel can leave early: the warp kernel holds no barrier.
    return;
  }
  const int lane = thread % lanes;
  Key *row = keys + static_cast<size_t>(array) * n;
  Key v[per_thread];
#pragma unroll
  for (int r = 0; r < per_thread; ++r) {
    v[r] = row[r * lanes + lane];
  }
  Net::template apply<Key>(v, lane);
#pragma unroll
  for (int r = 0; r < per_thread; ++r) {
    row[r * lanes + lane] = v[r];
  }
}

// `block_sort` sorts the arrays of the grid, one array per `Warps` warps of a block.
// Every thread owns one position of the array of the thread and keeps the key of
// the position in a register; the shared memory holds two buffers of one key per
// thread of the block.
template <typename Key, int Warps>
__global__ void block_sort(Key *keys, int arrays, const Ce *net, int count, const uint8_t *cross,
                           int arrays_per_block) {
  // One dynamic shared array of bytes, cast to the key type, because two instantiations
  // of the template may not declare one extern array with two element types.
  extern __shared__ unsigned char raw[];
  Key *shared = reinterpret_cast<Key *>(raw);
  constexpr int n = Warps * 32;
  const int array_in_block = threadIdx.x / n;
  const int array = blockIdx.x * arrays_per_block + array_in_block;
  if (array >= arrays) {
    // The caller keeps the array count a multiple of arrays_per_block, so the check
    // never fires. A thread that left here would miss the barriers of the block.
    return;
  }
  const int pos = threadIdx.x % n;
  Key *row = keys + static_cast<size_t>(array) * n;
  Key v = row[pos];
  sort_over_warps<Key, Warps>(v, shared, net, count, cross, blockDim.x);
  row[pos] = v;
}

// `warp_trial` is the trial of the warp kernel of `Net`, under the names `mapping` and
// `config`.
template <typename Key, typename Net>
Kernel<Key> warp_trial(const char *mapping, const char *config) {
  constexpr int per_block = kBlock / Net::lanes;
  const auto launch = [](Key *, Key *src, int arrays) {
    warp_sort<Key, Net><<<(arrays + per_block - 1) / per_block, kBlock>>>(src, arrays);
    CUDA_CHECK(cudaGetLastError());
  };
  return {mapping,   config,
          Net::n,    kBlock,
          per_block, reinterpret_cast<const void *>(&warp_sort<Key, Net>),
          0,         launch};
}

#endif  // SORTNET_CUDA_KERNELS_CUH
