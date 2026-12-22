// gpu1.cu is the host of the GPU lowering trial. The host loads the cubin that the route of
// gpu1.sh built and runs the kernel inside the cubin through the harness of
// research/cuda/common.cuh, so the numbers of the trial are the numbers the mapping trials
// print and can be put next to a hand-written kernel of one case.
//
// The kernel comes from the pass --sortnet-to-gpu: several threads of a warp hold one
// array, each thread in registers of the thread alone, and a launch of 256 threads sorts the
// arrays that share the threads. The case says how many keys an array holds, how many
// threads share the array, what a key is, and which order the sort leaves. The kernel takes
// the batch and the number of arrays in the batch, so the host passes the five fields of the
// memref descriptor and one i32.
//
// gpu1.sh names the cubin with --cubin and the kernel with --kernel, because the driver API
// reads an image rather than a linked function.
// The buffers come from the CUDA runtime, which is what the harness allocates with, and an
// address from the runtime is a device pointer the driver accepts too.
//
// Usage: gpu1 --cubin=<path> --kernel=<name> [harness options], see parse_options in
// common.cuh.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

#include <cuda.h>
#include <cuda_runtime.h>

#include "common.cuh"

#pragma comment(lib, "cuda.lib")

#ifndef SORTNET_GPU1_DEFAULT_CUBIN
#define SORTNET_GPU1_DEFAULT_CUBIN "gpu1.cubin"
#endif

#ifndef SORTNET_GPU1_DEFAULT_KERNEL
#define SORTNET_GPU1_DEFAULT_KERNEL "sort_u32_32_asc"
#endif

// The case gpu1.sh lowered, which gpu1.sh passes with -D: the keys of one array, the threads
// that share one array, the width of a key, the signedness of the key, and the order the pass
// sorted in.
#ifndef SORTNET_KEYS
#define SORTNET_KEYS 32
#endif
#ifndef SORTNET_LANES
#define SORTNET_LANES 2
#endif
#ifndef SORTNET_BITS
#define SORTNET_BITS 32
#endif
#ifndef SORTNET_SIGNED
#define SORTNET_SIGNED 0
#endif
#ifndef SORTNET_DESCENDING
#define SORTNET_DESCENDING 0
#endif

namespace {

// The geometry the pass writes: SORTNET_LANES threads share one array, each thread holding
// the keys of the thread in registers, and the block of the trials holds 256 threads.
constexpr int kKeysPerArray = SORTNET_KEYS;
constexpr int kThreadsPerArray = SORTNET_LANES;
constexpr int kBlock = 256;

#if SORTNET_BITS == 64
using PlainKey = std::conditional_t<SORTNET_SIGNED != 0, std::int64_t, std::uint64_t>;
#else
using PlainKey = std::conditional_t<SORTNET_SIGNED != 0, std::int32_t, std::uint32_t>;
#endif

// `Reverse` is the key type of a descending case. The harness checks every pattern against
// std::sort, which is the ascending order, so a descending case runs the harness on a key
// whose `<` compares in the descending direction. Only the comparison changes: `Reverse` has
// the bytes of the plain type and runs one launch on one kernel.
template <typename Plain>
struct Reverse {
  Plain value{};

  Reverse() = default;
  explicit Reverse(std::uint64_t bits) : value(static_cast<Plain>(bits)) {}
  explicit operator unsigned long long() const {
    return static_cast<unsigned long long>(value);
  }
};

template <typename Plain>
bool operator<(Reverse<Plain> left, Reverse<Plain> right) {
  return right.value < left.value;
}

template <typename Plain>
bool operator!=(Reverse<Plain> left, Reverse<Plain> right) {
  return left.value != right.value;
}

template <typename Plain>
Reverse<Plain> operator+(Reverse<Plain> left, Reverse<Plain> right) {
  return Reverse<Plain>(static_cast<std::uint64_t>(left.value + right.value));
}

template <typename Plain>
Reverse<Plain> operator*(Reverse<Plain> left, Reverse<Plain> right) {
  return Reverse<Plain>(static_cast<std::uint64_t>(left.value * right.value));
}

// The key the harness fills, checks and prints. Either key type holds the bytes of
// PlainKey, so the kernel sees identical bytes either way.
using Key = std::conditional_t<SORTNET_DESCENDING != 0, Reverse<PlainKey>, PlainKey>;

// The width the harness prints beside the row of the table.
const char *const kWidthName =
    SORTNET_BITS == 64 ? (SORTNET_SIGNED ? "i64" : "u64")
                       : (SORTNET_SIGNED ? "i32" : "u32");

// `configName` returns the name the trials of research/cuda/build.ps1 give the mapping B
// kernel of one shape, so that the two rows of one pair print side by side.
const char *configName() {
  static char name[32];
  std::snprintf(name, sizeof(name), "net_%d_k%d", kKeysPerArray,
                kKeysPerArray / kThreadsPerArray);
  return name;
}

// `read_case_options` reads the two arguments that say what the run loads: --cubin=<path>
// and --kernel=<name>. The pass named the kernel after the function that held the apply, so
// only the case knows the name, and gpu1.sh passes the name. The harness gets every other
// argument.
std::vector<char *> read_case_options(int argc, char **argv, const char *&cubin_path,
                                      const char *&kernel) {
  std::vector<char *> rest;
  rest.push_back(argv[0]);
  for (int i = 1; i < argc; ++i) {
    if (strncmp(argv[i], "--cubin=", 8) == 0) {
      cubin_path = argv[i] + 8;
    } else if (strncmp(argv[i], "--kernel=", 9) == 0) {
      kernel = argv[i] + 9;
    } else {
      rest.push_back(argv[i]);
    }
  }
  return rest;
}

CUfunction g_kernel = nullptr;

// fail ends the run with the words of the driver: a kernel that does not load or does not
// start has to stop the trial, not skew the number of the trial.
void fail(const char *what, CUresult result) {
  const char *text = nullptr;
  cuGetErrorString(result, &text);
  std::fprintf(stderr, "cuda driver error in %s: %s (%d)\n", what, text ? text : "unknown",
               static_cast<int>(result));
  std::exit(1);
}

void ok(const char *what, CUresult result) {
  if (result != CUDA_SUCCESS) {
    fail(what, result);
  }
}

// Descriptor holds the five kernel parameters of one memref argument, in the layout
// --convert-gpu-to-nvvm gives a memref of unknown extent.
struct Descriptor {
  CUdeviceptr base;
  CUdeviceptr aligned;
  unsigned long long offset;
  unsigned long long size;
  unsigned long long stride;
};

// launch starts the kernel over `arrays` arrays that sit in `src`, in place. The harness
// hands an in-place trial one buffer twice.
void launch(Key * /*dst*/, Key *src, int arrays) {
  Descriptor descriptor{reinterpret_cast<CUdeviceptr>(src), reinterpret_cast<CUdeviceptr>(src),
                        0ull, static_cast<unsigned long long>(arrays) * kKeysPerArray, 1ull};
  void *params[6] = {&descriptor.base, &descriptor.aligned, &descriptor.offset,
                     &descriptor.size, &descriptor.stride, &arrays};
  const int grid = (arrays * kThreadsPerArray + kBlock - 1) / kBlock;
  ok("cuLaunchKernel", cuLaunchKernel(g_kernel, static_cast<unsigned>(grid), 1, 1,
                                      static_cast<unsigned>(kBlock), 1, 1, 0, nullptr, params,
                                      nullptr));
}

// read returns the bytes of the cubin, which is the image cuModuleLoadData expects.
std::vector<char> read(const char *path) {
  std::FILE *file = std::fopen(path, "rb");
  if (file == nullptr) {
    std::fprintf(stderr, "cannot open the cubin at %s\n", path);
    std::exit(1);
  }
  std::fseek(file, 0, SEEK_END);
  const long size = std::ftell(file);
  std::fseek(file, 0, SEEK_SET);
  std::vector<char> bytes(static_cast<size_t>(size));
  const bool whole =
      std::fread(bytes.data(), 1, static_cast<size_t>(size), file) == static_cast<size_t>(size);
  std::fclose(file);
  if (!whole) {
    std::fprintf(stderr, "cannot read the cubin at %s\n", path);
    std::exit(1);
  }
  return bytes;
}

// report prints what the driver knows of the kernel, because the harness asks the runtime,
// which has never seen a kernel loaded from an image.
void report(const char *config, int arrays) {
  int registers = 0;
  int shared = 0;
  int local = 0;
  int blocks_per_sm = 0;
  ok("cuFuncGetAttribute registers",
     cuFuncGetAttribute(&registers, CU_FUNC_ATTRIBUTE_NUM_REGS, g_kernel));
  ok("cuFuncGetAttribute shared",
     cuFuncGetAttribute(&shared, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, g_kernel));
  ok("cuFuncGetAttribute local",
     cuFuncGetAttribute(&local, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, g_kernel));
  ok("cuOccupancy",
     cuOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, g_kernel, kBlock, 0));
  int sms = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
  std::printf("info %-24s %-16s %s driver-loaded: regs=%d smem=%d spill=%d blocksPerSM=%d "
              "(of %d SMs), %d arrays at %d per block\n",
              "pass --sortnet-to-gpu", config, kWidthName, registers, shared, local,
              blocks_per_sm, sms, arrays, kBlock / kThreadsPerArray);
  std::fflush(stdout);
}

}  // namespace

int main(int argc, char **argv) {
  const char *cubin_path = SORTNET_GPU1_DEFAULT_CUBIN;
  const char *kernel = SORTNET_GPU1_DEFAULT_KERNEL;
  std::vector<char *> harness_args = read_case_options(argc, argv, cubin_path, kernel);
  const Options options = parse_options(int(harness_args.size()), harness_args.data());

  // The runtime builds a context for the buffers alone, and the driver points at the primary
  // context of the device, which is what makes one address serve both APIs.
  ok("cuInit", cuInit(0));
  CUdevice device;
  ok("cuDeviceGet", cuDeviceGet(&device, 0));
  CUcontext context;
  ok("cuDevicePrimaryCtxRetain", cuDevicePrimaryCtxRetain(&context, device));
  ok("cuCtxSetCurrent", cuCtxSetCurrent(context));

  const std::vector<char> cubin = read(cubin_path);
  CUmodule module;
  ok("cuModuleLoadData", cuModuleLoadData(&module, cubin.data()));
  ok("cuModuleGetFunction", cuModuleGetFunction(&g_kernel, module, kernel));
  std::printf("loaded %s, kernel %s\n", cubin_path, kernel);
  std::fflush(stdout);

  Kernel<Key> trial{};
  trial.mapping = SORTNET_DESCENDING != 0 ? "pass --sortnet-to-gpu desc"
                                          : "pass --sortnet-to-gpu";
  trial.config = configName();
  trial.n = kKeysPerArray;
  trial.threads = kBlock;
  trial.arrays_per_block = kBlock / kThreadsPerArray;
  // The runtime never saw the kernel that the driver loaded, so the harness prints a
  // placeholder and report prints the answer of the driver.
  trial.function = nullptr;
  trial.shared_bytes = 0;
  trial.out_of_place = false;
  trial.data_dependent = false;
  trial.launch = &launch;

  const int code = run_trial(trial, options, kWidthName);
  const int arrays =
      int(options.byte_budget / (kKeysPerArray * sizeof(Key))) -
      int((options.byte_budget / (kKeysPerArray * sizeof(Key))) %
          (kBlock / kThreadsPerArray));
  report(trial.config, arrays);
  ok("cuModuleUnload", cuModuleUnload(module));
  return code;
}
