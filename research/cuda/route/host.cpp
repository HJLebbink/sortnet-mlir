// host.cpp loads a cubin that route.sh produced. host.cpp checks the kernel of
// the cubin against a sort on the CPU. host.cpp calls the CUDA driver API only,
// never the CUDA runtime library, and no nvcc is involved. The tools of the
// project write the kernel, and host.cpp only loads the result.
//
// One block of 32 threads sorts one array of 32 unsigned 32-bit values. A
// launch of n blocks sorts n arrays. host.cpp passes each memref argument as
// the five fields of a memref descriptor: base, aligned, offset, size and
// stride.
//
// Usage: host <cubin> <kernel> <mode> [arrays] [seed]
// The mode names the check. "ceswap" expects one compare-exchange of the pairs
// (0,1), (2,3), and so on. "net32" expects the ascending sort of the 14-layer
// network whose partner table is below. For "net32" host.cpp also checks the
// partner table against std::sort on the input of the run. The separate check
// keeps a wrong table from hiding behind a wrong kernel.
//
// The random input comes from one seeded generator. host.cpp prints the seed, so
// a failure can be repeated (rule 12). The seed argument names the seed of a
// run, and 0 stands for the default.

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include <cuda.h>

namespace {

// check stops the program with the CUDA error text unless the call succeeded.
void check(const char *what, CUresult result) {
  if (result == CUDA_SUCCESS) {
    return;
  }
  const char *text = nullptr;
  cuGetErrorString(result, &text);
  std::printf("FAILED %s: %s (%d)\n", what, text ? text : "unknown",
              static_cast<int>(result));
  std::exit(1);
}

// Rng is the only seeded generator of host.cpp, an xorshift64* generator. A run
// repeats from the seed that host.cpp printed.
struct Rng {
  unsigned long long state;

  unsigned int next_u32() {
    state ^= state >> 12;
    state ^= state << 25;
    state ^= state >> 27;
    return static_cast<unsigned int>((state * 0x2545f4914f6cdd1dull) >> 32);
  }
};

// Memref is device memory for `count` values, passed as the five kernel
// parameters of one memref argument. A launch reads the parameters through the
// addresses of the fields, so a Memref outlives the launch.
struct Memref {
  CUdeviceptr base = 0;
  unsigned long long offset = 0;
  unsigned long long size;
  unsigned long long stride = 1;

  // A null `values` leaves the memory as the driver hands the memory out.
  Memref(const unsigned int *values, std::size_t count) : size(count) {
    const std::size_t bytes = count * sizeof(unsigned int);
    check("cuMemAlloc", cuMemAlloc(&base, bytes));
    if (values) {
      check("cuMemcpyHtoD", cuMemcpyHtoD(base, values, bytes));
    }
  }
  Memref(const Memref &) = delete;
  ~Memref() { check("cuMemFree", cuMemFree(base)); }

  // The base pointer stands twice, because the aligned pointer is the base.
  void append_to(std::vector<void *> &params) {
    params.insert(params.end(), {&base, &base, &offset, &size, &stride});
  }
};

// lanes is the number of threads of a warp, and so of the values of one array.
constexpr int lanes = 32;

// layers is the number of layers of the network of warp-net32.mlir.
constexpr int layers = 14;

// kPartners holds one row of 32 entries per layer of data/sort-032.txt. Row
// L, column i names the partner of lane i in layer L, or lane i for an idle
// lane. The kernel of warp-net32.mlir reads the table from a device copy.
// host.cpp applies the table as the host model of the net32 kernel.
const unsigned int kPartners[layers][lanes] = {
    {/* 1 */ 1,  0,  3,  2,  5,  4,  7,  6,  9,  8,  11, 10, 13, 12, 15, 14,
                17, 16, 19, 18, 21, 20, 23, 22, 25, 24, 27, 26, 29, 28, 31, 30},
    {/* 2 */ 2,  3,  0,  1,  6,  7,  4,  5,  10, 11, 8,  9,  14, 15, 12, 13,
                18, 19, 16, 17, 22, 23, 20, 21, 26, 27, 24, 25, 30, 31, 28, 29},
    {/* 3 */ 4,  5,  6,  7,  0,  1,  2,  3,  12, 13, 14, 15, 8,  9,  10, 11,
                20, 21, 22, 23, 16, 17, 18, 19, 28, 29, 30, 31, 24, 25, 26, 27},
    {/* 4 */ 8,  9,  10, 11, 12, 13, 14, 15, 0,  1,  2,  3,  4,  5,  6,  7,
                24, 25, 26, 27, 28, 29, 30, 31, 16, 17, 18, 19, 20, 21, 22, 23},
    {/* 5 */ 16, 8,  4,  12, 2,  10, 9,  14, 1,  6,  5,  13, 3,  11, 7,  31,
                0,  24, 20, 28, 18, 26, 25, 30, 17, 22, 21, 29, 19, 27, 23, 15},
    {/* 6 */ 0,  2,  1,  5,  8,  3,  22, 11, 4,  25, 12, 7,  10, 14, 13, 15,
                16, 18, 17, 21, 24, 19, 6,  27, 20, 9,  28, 23, 26, 30, 29, 31},
    {/* 7 */ 0,  17, 18, 19, 20, 10, 6,  23, 24, 9,  5,  27, 28, 29, 30, 15,
                16, 1,  2,  3,  4,  26, 22, 7,  8,  25, 21, 11, 12, 13, 14, 31},
    {/* 8 */ 0,  1,  2,  17, 16, 21, 18, 9,  20, 7,  26, 23, 12, 25, 28, 27,
                4,  3,  6,  19, 8,  5,  24, 11, 22, 13, 10, 15, 14, 29, 30, 31},
    {/* 9 */ 0,  4,  2,  8,  1,  16, 6,  17, 3,  21, 22, 19, 20, 13, 24, 26,
                5,  7,  18, 11, 12, 9,  10, 28, 14, 25, 15, 30, 23, 29, 27, 31},
    {/* 10 */ 0, 1,  5,  3,  4,  2,  6,  8,  7,  18, 10, 17, 16, 22, 20, 19,
                12, 11, 9,  15, 14, 21, 13, 24, 23, 25, 29, 27, 28, 26, 30, 31},
    {/* 11 */ 0, 1,  4,  3,  2,  5,  12, 7,  8,  16, 11, 10, 6,  17, 18, 22,
                9,  13, 14, 25, 21, 20, 15, 23, 24, 19, 26, 29, 28, 27, 30, 31},
    {/* 12 */ 0, 1,  2,  3,  4,  6,  5,  7,  12, 10, 9,  13, 8,  11, 16, 17,
                14, 15, 20, 23, 18, 22, 21, 19, 24, 26, 25, 27, 28, 29, 30, 31},
    {/* 13 */ 0, 1,  2,  5,  4,  3,  7,  6,  9,  8,  12, 14, 10, 16, 11, 18,
                13, 20, 15, 21, 17, 19, 23, 22, 25, 24, 28, 27, 26, 29, 30, 31},
    {/* 14 */ 0, 1,  2,  4,  3,  6,  5,  8,  7,  10, 9,  12, 11, 14, 13, 16,
                15, 18, 17, 20, 19, 22, 21, 24, 23, 26, 25, 28, 27, 29, 30, 31},
};

// apply_layer runs one layer of the network on the CPU. Lane i keeps the
// smaller of the value of lane i and the value of the partner of lane i. The
// lane keeps the larger value when the lane is the higher position of the pair.
// An idle lane names the lane as the partner, so both branches leave the value
// of the lane alone.
template <typename PartnerOf>
void apply_layer(std::vector<unsigned int> &values, PartnerOf partner_of) {
  const std::vector<unsigned int> source = values;
  for (int lane = 0; lane < lanes; ++lane) {
    const int with = static_cast<int>(partner_of(lane));
    values[lane] = lane < with ? std::min(source[lane], source[with])
                               : std::max(source[lane], source[with]);
  }
}

// print_row prints one array behind a label.
void print_row(const char *label, const unsigned int *row) {
  std::printf("  %s:", label);
  for (int lane = 0; lane < lanes; ++lane) {
    std::printf(" %u", row[lane]);
  }
  std::printf("\n");
}

}  // namespace

int main(int argc, char **argv) {
  if (argc < 4) {
    std::printf(
        "usage: host <cubin> <kernel> <mode: ceswap|net32> [arrays] [seed]\n");
    return 2;
  }
  const char *cubin_path = argv[1];
  const char *kernel_name = argv[2];
  const std::string mode = argv[3];
  if (mode != "net32" && mode != "ceswap") {
    std::printf("unknown mode '%s'\n", mode.c_str());
    return 2;
  }
  const bool network = mode == "net32";
  const int arrays = argc > 4 ? std::atoi(argv[4]) : 1000;
  unsigned long long seed = argc > 5 ? std::strtoull(argv[5], nullptr, 10) : 0ull;
  if (seed == 0) {
    seed = 0x5deece66dull;
  }

  // The cubin bytes are the image cuModuleLoadData expects.
  std::ifstream file(cubin_path, std::ios::binary);
  const std::vector<char> cubin(std::istreambuf_iterator<char>(file), {});
  if (cubin.empty()) {
    std::printf("cannot read %s\n", cubin_path);
    return 1;
  }
  std::vector<unsigned int> input(static_cast<std::size_t>(arrays) * lanes);
  Rng rng{seed};
  for (unsigned int &value : input) {
    value = rng.next_u32();
  }

  check("cuInit", cuInit(0));
  CUdevice device;
  check("cuDeviceGet", cuDeviceGet(&device, 0));
  CUcontext context;
  check("cuDevicePrimaryCtxRetain", cuDevicePrimaryCtxRetain(&context, device));
  check("cuCtxSetCurrent", cuCtxSetCurrent(context));
  CUmodule module;
  check("cuModuleLoadData", cuModuleLoadData(&module, cubin.data()));
  CUfunction kernel;
  check("cuModuleGetFunction",
        cuModuleGetFunction(&kernel, module, kernel_name));

  Memref source(input.data(), input.size());
  Memref target(nullptr, input.size());
  Memref partners(&kPartners[0][0], layers * lanes);
  std::vector<void *> params;
  source.append_to(params);
  target.append_to(params);
  if (network) {
    partners.append_to(params);
  }
  check("cuLaunchKernel",
        cuLaunchKernel(kernel, static_cast<unsigned>(arrays), 1, 1, lanes, 1, 1,
                       0, nullptr, params.data(), nullptr));
  check("cuCtxSynchronize", cuCtxSynchronize());
  std::vector<unsigned int> output(input.size());
  check("cuMemcpyDtoH", cuMemcpyDtoH(output.data(), target.base,
                                     output.size() * sizeof(unsigned int)));

  // The host model applies the rule of the kernel: lane i and the partner of
  // lane i exchange values, and the lower position of the pair keeps the
  // minimum. For "net32" the model must also equal the std::sort result, which
  // is the proof of the table kPartners.
  int failures = 0;
  int model_failures = 0;
  for (int array = 0; array < arrays; ++array) {
    const std::size_t start = static_cast<std::size_t>(array) * lanes;
    const unsigned int *given = input.data() + start;
    const unsigned int *got = output.data() + start;
    std::vector<unsigned int> model(given, given + lanes);
    if (network) {
      for (const auto &partner : kPartners) {
        apply_layer(model, [&](int lane) { return partner[lane]; });
      }
      std::vector<unsigned int> sorted(given, given + lanes);
      std::sort(sorted.begin(), sorted.end());
      if (model != sorted && ++model_failures <= 3) {
        std::printf("array %d: the partner table does not sort (seed %llu)\n",
                    array, seed);
      }
    } else {
      apply_layer(model, [](int lane) { return lane ^ 1; });
    }
    for (int position = 0; position < lanes; ++position) {
      if (model[position] != got[position] && ++failures <= 3) {
        std::printf("array %d position %d: expected %u, got %u (seed %llu)\n",
                    array, position, model[position], got[position], seed);
        print_row("input ", given);
        print_row("expect", model.data());
        print_row("got   ", got);
      }
    }
  }

  char device_name[128] = {};
  check("cuDeviceGetName",
        cuDeviceGetName(device_name, sizeof(device_name) - 1, device));
  int major = 0;
  int minor = 0;
  check("cuDeviceGetAttribute major",
        cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                             device));
  check("cuDeviceGetAttribute minor",
        cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                             device));

  std::printf(
      "kernel %s on %s (sm_%d%d): %d arrays of %d u32, seed %llu, %d wrong "
      "values, %d model mismatches\n",
      kernel_name, device_name, major, minor, arrays, lanes, seed,
      failures, model_failures);

  check("cuModuleUnload", cuModuleUnload(module));
  return failures == 0 && model_failures == 0 ? 0 : 1;
}
