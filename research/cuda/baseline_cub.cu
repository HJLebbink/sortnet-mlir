// baseline_cub.cu times the CUB DeviceSegmentedSort library sort on the keys and the
// arrays of the mapping trials, one segment per array. docs/research-cuda.md puts the
// CUB row beside the row of every mapping.
//
// build.ps1 compiles baseline_cub.cu once per size, with -DKEYS_N naming the size.
#include <cstdio>

#include <cub/device/device_segmented_sort.cuh>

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

int *g_begin = nullptr;   // the first key of every segment
int *g_end = nullptr;     // one past the last key of every segment
void *g_temp = nullptr;   // the temporary storage CUB asks for
size_t g_temp_bytes = 0;

template <typename Key>
void launch_cub(Key *dst, Key *src, int arrays) {
  const long long items = static_cast<long long>(arrays) * kN;
  const cudaError_t error =
      cub::DeviceSegmentedSort::SortKeys(g_temp, g_temp_bytes, src, dst, items, arrays, g_begin,
                                         g_end, 0);
  if (error != cudaSuccess) {
    fprintf(stderr, "cub::DeviceSegmentedSort::SortKeys failed: %s\n",
            cudaGetErrorString(error));
    exit(1);
  }
  CUDA_CHECK(cudaGetLastError());
}

// prepare builds the segment offsets of arrays of `n` keys each, and asks CUB for the
// size of the temporary storage of CUB. Both key widths share the buffers, so the u32
// count sizes the buffers, because the u32 count is the larger of the two counts.
bool prepare(int arrays) {
  std::vector<int> first;
  std::vector<int> last;
  first.resize(size_t(arrays));
  last.resize(size_t(arrays));
  for (int array = 0; array < arrays; ++array) {
    first[size_t(array)] = array * kN;
    // One past the last key of the segment. An end equal to the begin would make every
    // segment empty, and CUB would leave the output alone without saying so.
    last[size_t(array)] = array * kN + kN;
  }
  CUDA_CHECK(cudaMalloc(&g_begin, size_t(arrays) * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&g_end, size_t(arrays) * sizeof(int)));
  CUDA_CHECK(
      cudaMemcpy(g_begin, first.data(), size_t(arrays) * sizeof(int), cudaMemcpyHostToDevice));
  CUDA_CHECK(
      cudaMemcpy(g_end, last.data(), size_t(arrays) * sizeof(int), cudaMemcpyHostToDevice));
  size_t probe = 0;
  // The size query needs the real item and segment counts, because CUB sizes the
  // temporary storage from the two counts.
  const long long items = static_cast<long long>(arrays) * kN;
  const cudaError_t error = cub::DeviceSegmentedSort::SortKeys(
      nullptr, probe, static_cast<const uint32_t *>(nullptr), static_cast<uint32_t *>(nullptr),
      items, arrays, g_begin, g_end, 0);
  if (error != cudaSuccess) {
    fprintf(stderr, "the temporary storage query failed: %s\n", cudaGetErrorString(error));
    return false;
  }
  CUDA_CHECK(cudaMalloc(&g_temp, probe));
  g_temp_bytes = probe;
  printf("info CUB temporary storage: %zu bytes\n", g_temp_bytes);
  fflush(stdout);
  return true;
}

template <typename Key>
Kernel<Key> make_kernel() {
  Kernel<Key> kernel{};
  kernel.mapping = "D CUB segmented sort";
  kernel.config = TRIAL_TEXT;
  kernel.n = kN;
  kernel.threads = 0;
  kernel.arrays_per_block = 1;
  kernel.function = nullptr;  // CUB starts its own kernels
  kernel.shared_bytes = 0;
  kernel.out_of_place = true;
  kernel.launch = &launch_cub<Key>;
  return kernel;
}

}  // namespace

int main(int argc, char **argv) {
  const Options options = parse_options(argc, argv);
  // The harness takes the widest trial that the byte budget allows, the u32 trial.
  int arrays = int(options.byte_budget / (static_cast<long long>(kN) * sizeof(uint32_t)));
  if (!prepare(arrays)) {
    return 1;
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
