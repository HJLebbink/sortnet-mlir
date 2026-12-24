// gpu1.cu is the host of the GPU lowering trial. The host loads the cubin that the route of
// gpu1.sh built and runs the kernel inside the cubin through the harness of
// research/cuda/common.cuh, so the numbers of the trial are the numbers the mapping trials
// print and can be put next to a hand-written kernel of one case.
//
// The kernel comes from the pass --sortnet-to-gpu: several threads of a warp hold one
// array, each thread in registers of the thread alone, and a launch of 256 threads sorts the
// arrays that share the threads. The kernel takes the batch and the number of arrays in the
// batch, so the host passes the five fields of the memref descriptor and one i32.
//
// The driver API reads an image rather than a linked function, so gpu1.sh names the cubin
// and the kernel. The buffers come from the CUDA runtime, which is what the harness
// allocates with, and an address from the runtime is a device pointer the driver accepts
// too.
//
// Usage: gpu1 --cubin=<path> --kernel=<name> [harness options], see parse_options in
// common.cuh.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <type_traits>
#include <vector>

#include <cuda.h>
#include <cuda_runtime.h>

#include "common.cuh"

#pragma comment(lib, "cuda.lib")

// The case gpu1.sh lowered: the keys of one array, the threads that share one array, the
// width of a key, the signedness of the key, and the order the pass sorted in.
#if !defined(SORTNET_KEYS) || !defined(SORTNET_LANES) || !defined(SORTNET_BITS) || \
    !defined(SORTNET_SIGNED) || !defined(SORTNET_DESCENDING)
#error "gpu1.sh names the case with -DSORTNET_KEYS, _LANES, _BITS, _SIGNED and _DESCENDING"
#endif

namespace {

#if SORTNET_BITS == 64
using PlainKey = std::conditional_t<SORTNET_SIGNED != 0, std::int64_t, std::uint64_t>;
const char *const kWidthName = SORTNET_SIGNED ? "i64" : "u64";
#else
using PlainKey = std::conditional_t<SORTNET_SIGNED != 0, std::int32_t, std::uint32_t>;
const char *const kWidthName = SORTNET_SIGNED ? "i32" : "u32";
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

  friend bool operator<(Reverse left, Reverse right) { return right.value < left.value; }
  friend bool operator!=(Reverse left, Reverse right) { return left.value != right.value; }
  friend Reverse operator+(Reverse left, Reverse right) {
    return Reverse(static_cast<std::uint64_t>(left.value + right.value));
  }
  friend Reverse operator*(Reverse left, Reverse right) {
    return Reverse(static_cast<std::uint64_t>(left.value * right.value));
  }
};

using Key = std::conditional_t<SORTNET_DESCENDING != 0, Reverse<PlainKey>, PlainKey>;

CUfunction g_kernel = nullptr;

// `ok` ends the run with the words of the driver when a call failed: a kernel that does not
// load or does not start has to stop the trial, not skew the number of the trial.
void ok(const char *what, CUresult result) {
  if (result == CUDA_SUCCESS) {
    return;
  }
  const char *text = nullptr;
  cuGetErrorString(result, &text);
  std::fprintf(stderr, "cuda driver error in %s: %s (%d)\n", what, text ? text : "unknown",
               static_cast<int>(result));
  std::exit(1);
}

// launch starts the kernel over `arrays` arrays that sit in `src`, in place. The first five
// parameters are one memref argument in the layout --convert-gpu-to-nvvm gives a memref of
// unknown extent: base, aligned, offset, size and stride.
void launch(Key * /*dst*/, Key *src, int arrays) {
  CUdeviceptr base = reinterpret_cast<CUdeviceptr>(src);
  unsigned long long offset = 0;
  unsigned long long size = static_cast<unsigned long long>(arrays) * SORTNET_KEYS;
  unsigned long long stride = 1;
  void *params[] = {&base, &base, &offset, &size, &stride, &arrays};
  const unsigned grid = (static_cast<unsigned>(arrays) * SORTNET_LANES + kBlock - 1) / kBlock;
  ok("cuLaunchKernel",
     cuLaunchKernel(g_kernel, grid, 1, 1, kBlock, 1, 1, 0, nullptr, params, nullptr));
}

// report prints what the driver knows of the kernel, because the harness asks the runtime,
// which has never seen a kernel loaded from an image.
void report(const Kernel<Key> &trial, int arrays) {
  const auto attribute = [](CUfunction_attribute which) {
    int value = 0;
    ok("cuFuncGetAttribute", cuFuncGetAttribute(&value, which, g_kernel));
    return value;
  };
  int blocks_per_sm = 0;
  ok("cuOccupancy",
     cuOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, g_kernel, kBlock, 0));
  int sms = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
  std::printf("info %-24s %-16s %s driver-loaded: regs=%d smem=%d spill=%d blocksPerSM=%d "
              "(of %d SMs), %d arrays at %d per block\n",
              "pass --sortnet-to-gpu", trial.config, kWidthName,
              attribute(CU_FUNC_ATTRIBUTE_NUM_REGS),
              attribute(CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES),
              attribute(CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES), blocks_per_sm, sms, arrays,
              trial.arrays_per_block);
}

}  // namespace

int main(int argc, char **argv) {
  // The harness gets every argument but the two that say what the run loads.
  std::string cubin_path;
  std::string kernel;
  std::vector<char *> harness_args;
  for (int i = 0; i < argc; ++i) {
    if (strncmp(argv[i], "--cubin=", 8) == 0) {
      cubin_path = argv[i] + 8;
    } else if (strncmp(argv[i], "--kernel=", 9) == 0) {
      kernel = argv[i] + 9;
    } else {
      harness_args.push_back(argv[i]);
    }
  }
  const Options options = parse_options(int(harness_args.size()), harness_args.data());
  std::ifstream file(cubin_path, std::ios::binary);
  const std::vector<char> cubin(std::istreambuf_iterator<char>(file), {});
  if (cubin.empty()) {
    std::fprintf(stderr, "cannot read the cubin at '%s'\n", cubin_path.c_str());
    return 1;
  }

  // The runtime builds a context for the buffers alone, and the driver points at the primary
  // context of the device, which is what makes one address serve both APIs.
  ok("cuInit", cuInit(0));
  CUdevice device;
  ok("cuDeviceGet", cuDeviceGet(&device, 0));
  CUcontext context;
  ok("cuDevicePrimaryCtxRetain", cuDevicePrimaryCtxRetain(&context, device));
  ok("cuCtxSetCurrent", cuCtxSetCurrent(context));
  CUmodule module;
  ok("cuModuleLoadData", cuModuleLoadData(&module, cubin.data()));
  ok("cuModuleGetFunction", cuModuleGetFunction(&g_kernel, module, kernel.c_str()));
  std::printf("loaded %s, kernel %s\n", cubin_path.c_str(), kernel.c_str());

  // The name that the trials of research/cuda/build.ps1 give the mapping B kernel of the
  // shape, so that the two rows of one pair print side by side.
  const std::string config = "net_" + std::to_string(SORTNET_KEYS) + "_k" +
                             std::to_string(SORTNET_KEYS / SORTNET_LANES);
  // The runtime never saw the kernel that the driver loaded, so the harness prints a
  // placeholder and report prints the answer of the driver.
  const Kernel<Key> trial{
      SORTNET_DESCENDING ? "pass --sortnet-to-gpu desc" : "pass --sortnet-to-gpu",
      config.c_str(), SORTNET_KEYS, kBlock, kBlock / SORTNET_LANES, nullptr, 0, &launch};
  const int code = run_trial(trial, options, kWidthName);
  report(trial, trial_arrays<Key>(options, trial.n, trial.arrays_per_block));
  ok("cuModuleUnload", cuModuleUnload(module));
  return code;
}
