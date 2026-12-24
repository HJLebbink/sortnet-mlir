// baseline_cub.cu times the CUB DeviceSegmentedSort library sort on the keys and the
// arrays of the mapping trials, one segment per array. docs/research-cuda.md puts the
// CUB row beside the row of every mapping.
//
// build.ps1 compiles baseline_cub.cu once per size, with -DKEYS_N naming the size.
#include <cub/device/device_segmented_sort.cuh>

#include "case.h"
#include "common.cuh"

namespace {

constexpr int kN = KEYS_N;

int *g_offsets = nullptr;  // where every segment starts, and the end of the last segment
void *g_temp = nullptr;    // the temporary storage CUB asks for
size_t g_temp_bytes = 0;

// `segmented_sort` sorts the arrays of `src` into `dst`, or writes the size of the
// temporary storage to `bytes` when `temp` is null.
template <typename Key>
void segmented_sort(void *temp, size_t &bytes, const Key *src, Key *dst, int arrays) {
  CUDA_CHECK(cub::DeviceSegmentedSort::SortKeys(temp, bytes, src, dst,
                                                static_cast<long long>(arrays) * kN, arrays,
                                                g_offsets, g_offsets + 1, 0));
}

template <typename Key>
Kernel<Key> make_kernel() {
  const auto launch = [](Key *dst, Key *src, int arrays) {
    segmented_sort(g_temp, g_temp_bytes, static_cast<const Key *>(src), dst, arrays);
  };
  // CUB starts kernels of CUB, which the harness cannot name.
  return {"D CUB segmented sort", TRIAL_TEXT, kN, 0, 1, nullptr, 0, launch,
          /*out_of_place=*/true};
}

}  // namespace

int main(int argc, char **argv) {
  const Options options = parse_options(argc, argv);
  // Both key widths share the offsets and the temporary storage, so each has the size of the
  // larger need. The u32 trial holds the larger count of arrays, unless the check holds more
  // arrays than the trial.
  const int arrays = std::max(trial_arrays<uint32_t>(options, kN, 1), options.check_arrays);
  std::vector<int> offsets(size_t(arrays) + 1);
  for (size_t array = 0; array < offsets.size(); ++array) {
    offsets[array] = int(array) * kN;
  }
  const size_t bytes = offsets.size() * sizeof(int);
  CUDA_CHECK(cudaMalloc(&g_offsets, bytes));
  CUDA_CHECK(cudaMemcpy(g_offsets, offsets.data(), bytes, cudaMemcpyHostToDevice));
  size_t of_u64 = 0;
  segmented_sort<uint32_t>(nullptr, g_temp_bytes, nullptr, nullptr, arrays);
  segmented_sort<uint64_t>(nullptr, of_u64, nullptr, nullptr, arrays);
  g_temp_bytes = std::max(g_temp_bytes, of_u64);
  CUDA_CHECK(cudaMalloc(&g_temp, g_temp_bytes));
  printf("info CUB temporary storage: %zu bytes\n", g_temp_bytes);
  return run_widths(options, [](auto key) { return make_kernel<decltype(key)>(); });
}
