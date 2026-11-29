// host.cpp loads a cubin that the route produced and checks its kernel against
// a sort on the CPU. It is the CUDA driver API only: cuModuleLoadData takes the
// cubin bytes, cuModuleGetFunction finds the kernel by name, and cuLaunchKernel
// runs it. No CUDA runtime library and no nvcc are involved, which is the point:
// the toolchain the project already uses writes the kernel, and this file only
// loads it.
//
// One block of 32 threads sorts one array of 32 unsigned 32-bit values, so a
// launch of n blocks sorts n arrays. Each kernel argument of memref type arrives
// as the five fields of a memref descriptor, so the host passes the base pointer,
// the aligned pointer, the offset, the size and the stride of every buffer.
//
// Usage: host <cubin> <kernel> <mode> [arrays] [seed]
// The mode names the check. "ceswap" expects one compare-exchange of the pairs
// (0,1), (2,3), and so on. "net32" expects the ascending sort of the 14-layer
// network whose partner table is below, and the host checks that table against
// std::sort as well, so a wrong table cannot hide behind a wrong kernel.
//
// The random input comes from one seeded generator and the program prints the
// seed, so a failure can be repeated (design rule 12). The seed argument names
// the seed of a run, and 0 stands for the default.

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <cuda.h>

namespace {

// fail stops the program with the CUDA error text and the call that failed.
void fail(const char *what, CUresult result) {
  const char *text = nullptr;
  cuGetErrorString(result, &text);
  std::printf("FAILED %s: %s (%d)\n", what, text ? text : "unknown",
              static_cast<int>(result));
  std::exit(1);
}

// check stops the program unless the CUDA call succeeded.
void check(const char *what, CUresult result) {
  if (result != CUDA_SUCCESS) {
    fail(what, result);
  }
}

// Rng is the one seeded generator of this program. It is xorshift64*, so a run
// repeats from the seed it printed.
struct Rng {
  unsigned long long state;

  explicit Rng(unsigned long long seed)
      : state(seed != 0 ? seed : 0x9e3779b97f4a7c15ull) {}

  unsigned int next_u32() {
    state ^= state >> 12;
    state ^= state << 25;
    state ^= state >> 27;
    return static_cast<unsigned int>((state * 0x2545f4914f6cdd1dull) >> 32);
  }
};

// Descriptor holds the five kernel parameters of one memref argument.
struct Descriptor {
  CUdeviceptr base;
  CUdeviceptr aligned;
  unsigned long long offset;
  unsigned long long size;
  unsigned long long stride;
};

// fill_params writes the five parameters of one memref argument into params. The
// descriptor must outlive the launch, so the caller owns it.
void fill_params(Descriptor &descriptor, void **params, int first) {
  params[first + 0] = &descriptor.base;
  params[first + 1] = &descriptor.aligned;
  params[first + 2] = &descriptor.offset;
  params[first + 3] = &descriptor.size;
  params[first + 4] = &descriptor.stride;
}

// layers is the number of layers of the network in net32_kernel.mlir.
constexpr int layers = 14;

// partner_table is the permutation of every layer of data/sort-032.txt, one row
// of 32 entries per layer. Row L, column i holds the lane whose value lane i
// compares against in layer L: the partner of the pair, or lane i itself when the
// layer leaves lane i idle. The kernel reads this table, and the host applies it
// to the same inputs as its model of the network.
const unsigned int kPartners[layers][32] = {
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

// apply_layer runs one layer of the network on the CPU: lane i keeps the
// minimum of its value and its partner's when i is the lower position of the
// pair, and the maximum otherwise. An idle lane has itself as its partner, so
// both branches leave its value alone.
void apply_layer(std::vector<unsigned int> &values, const unsigned int *partner) {
  const std::vector<unsigned int> source = values;
  for (int lane = 0; lane < 32; ++lane) {
    const int with = static_cast<int>(partner[lane]);
    const unsigned int mine = source[static_cast<std::size_t>(lane)];
    const unsigned int theirs = source[static_cast<std::size_t>(with)];
    values[static_cast<std::size_t>(lane)] =
        lane < with ? std::min(mine, theirs) : std::max(mine, theirs);
  }
}

// apply_network runs all layers, which is the host model of the net32 kernel.
void apply_network(std::vector<unsigned int> &values) {
  for (int layer = 0; layer < layers; ++layer) {
    apply_layer(values, kPartners[layer]);
  }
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
  constexpr int values_per_array = 32;
  unsigned long long seed = argc > 5 ? std::strtoull(argv[5], nullptr, 10) : 0ull;
  if (seed == 0) {
    seed = 0x5deece66dull;
  }

  // The cubin bytes are the image cuModuleLoadData expects.
  std::FILE *cubin_file = std::fopen(cubin_path, "rb");
  if (!cubin_file) {
    std::printf("cannot open %s\n", cubin_path);
    return 1;
  }
  std::fseek(cubin_file, 0, SEEK_END);
  const long cubin_size = std::ftell(cubin_file);
  std::fseek(cubin_file, 0, SEEK_SET);
  std::vector<char> cubin(static_cast<std::size_t>(cubin_size));
  const bool whole_cubin =
      std::fread(cubin.data(), 1, static_cast<std::size_t>(cubin_size),
                 cubin_file) == static_cast<std::size_t>(cubin_size);
  std::fclose(cubin_file);
  if (!whole_cubin) {
    std::printf("cannot read %s\n", cubin_path);
    return 1;
  }

  const int count = arrays * values_per_array;
  std::vector<unsigned int> input(static_cast<std::size_t>(count));
  std::vector<unsigned int> output(static_cast<std::size_t>(count), 0xffffffffu);
  Rng rng(seed);
  for (int i = 0; i < count; ++i) {
    input[static_cast<std::size_t>(i)] = rng.next_u32();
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

  CUdeviceptr input_buffer = 0;
  CUdeviceptr output_buffer = 0;
  CUdeviceptr partner_buffer = 0;
  const std::size_t bytes = static_cast<std::size_t>(count) * sizeof(unsigned int);
  check("cuMemAlloc input", cuMemAlloc(&input_buffer, bytes));
  check("cuMemAlloc output", cuMemAlloc(&output_buffer, bytes));
  check("cuMemcpyHtoD input", cuMemcpyHtoD(input_buffer, input.data(), bytes));

  std::vector<void *> params(15, nullptr);
  Descriptor input_descriptor{input_buffer, input_buffer, 0ull,
                              static_cast<unsigned long long>(count), 1ull};
  Descriptor output_descriptor{output_buffer, output_buffer, 0ull,
                               static_cast<unsigned long long>(count), 1ull};
  Descriptor partner_descriptor{0, 0, 0ull, 0ull, 1ull};
  fill_params(input_descriptor, params.data(), 0);
  fill_params(output_descriptor, params.data(), 5);

  if (network) {
    const std::size_t partner_bytes = layers * 32 * sizeof(unsigned int);
    check("cuMemAlloc partners", cuMemAlloc(&partner_buffer, partner_bytes));
    check("cuMemcpyHtoD partners",
          cuMemcpyHtoD(partner_buffer, kPartners, partner_bytes));
    partner_descriptor = Descriptor{partner_buffer, partner_buffer, 0ull,
                                    static_cast<unsigned long long>(layers * 32),
                                    1ull};
    fill_params(partner_descriptor, params.data(), 10);
  }

  check("cuLaunchKernel",
        cuLaunchKernel(kernel, static_cast<unsigned>(arrays), 1, 1, 32, 1, 1, 0,
                       nullptr, params.data(), nullptr));
  check("cuCtxSynchronize", cuCtxSynchronize());
  check("cuMemcpyDtoH output",
        cuMemcpyDtoH(output.data(), output_buffer, bytes));

  // The host model of a layer is the rule the kernel applies: lane i and its
  // partner exchange values, and the lower position of the pair keeps the
  // minimum. For "net32" the model must also equal std::sort, which is the check
  // that the network and its table are right.
  int failures = 0;
  int model_failures = 0;
  for (int array = 0; array < arrays; ++array) {
    const std::ptrdiff_t start =
        static_cast<std::ptrdiff_t>(array) * values_per_array;
    std::vector<unsigned int> model(input.begin() + start,
                                    input.begin() + start + values_per_array);
    if (network) {
      apply_network(model);
      std::vector<unsigned int> sorted = model;
      std::sort(sorted.begin(), sorted.end());
      if (model != sorted) {
        if (model_failures < 3) {
          std::printf("array %d: the partner table does not sort (seed %llu)\n",
                      array, seed);
        }
        ++model_failures;
      }
    } else {
      const std::vector<unsigned int> source = model;
      for (int low = 0; low < values_per_array; low += 2) {
        const unsigned int a = source[static_cast<std::size_t>(low)];
        const unsigned int b = source[static_cast<std::size_t>(low + 1)];
        model[static_cast<std::size_t>(low)] = std::min(a, b);
        model[static_cast<std::size_t>(low + 1)] = std::max(a, b);
      }
    }
    for (int position = 0; position < values_per_array; ++position) {
      const unsigned int want = model[static_cast<std::size_t>(position)];
      const unsigned int got = output[static_cast<std::size_t>(start + position)];
      if (want != got) {
        if (failures < 3) {
          std::printf("array %d position %d: expected %u, got %u (seed %llu)\n",
                      array, position, want, got, seed);
          std::printf("  input :");
          for (int p = 0; p < values_per_array; ++p) {
            std::printf(" %u", input[static_cast<std::size_t>(start + p)]);
          }
          std::printf("\n  expect:");
          for (int p = 0; p < values_per_array; ++p) {
            std::printf(" %u", model[static_cast<std::size_t>(p)]);
          }
          std::printf("\n  got   :");
          for (int p = 0; p < values_per_array; ++p) {
            std::printf(" %u", output[static_cast<std::size_t>(start + p)]);
          }
          std::printf("\n");
        }
        ++failures;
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
      kernel_name, device_name, major, minor, arrays, values_per_array, seed,
      failures, model_failures);

  check("cuMemFree input", cuMemFree(input_buffer));
  check("cuMemFree output", cuMemFree(output_buffer));
  if (partner_buffer != 0) {
    check("cuMemFree partners", cuMemFree(partner_buffer));
  }
  check("cuModuleUnload", cuModuleUnload(module));
  return failures == 0 && model_failures == 0 ? 0 : 1;
}
