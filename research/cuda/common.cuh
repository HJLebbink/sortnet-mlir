// common.cuh holds the harness of the mapping trials: the input, the check against
// std::sort, the timing, and the printed row. Every trial binary runs one mapping at one
// size, so one harness serves all of the trial binaries.
#ifndef SORTNET_CUDA_COMMON_CUH
#define SORTNET_CUDA_COMMON_CUH

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

// Ends the run with the CUDA error, because a wrong number is worse than no number.
#define CUDA_CHECK(call)                                                       \
  do {                                                                         \
    const cudaError_t status_ = (call);                                        \
    if (status_ != cudaSuccess) {                                              \
      fprintf(stderr, "cuda error %s at %s:%d: %s\n", #call, __FILE__,        \
              __LINE__, cudaGetErrorString(status_));                          \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)

// The threads of one block of a trial that puts many arrays in a block.
constexpr int kBlock = 256;

// The input patterns a kernel must sort before the harness times the kernel.
enum class Pattern { Random, AllEqual, Sorted, Reversed };

// Rng is the single seeded generator of the trials. SplitMix64, so that the whole 64-bit
// key range is reachable and a run repeats from the seed of the run.
struct Rng {
  uint64_t state;

  uint64_t next() {
    state += 0x9e3779b97f4a7c15ull;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
  }
};

// `keys_of` returns `arrays` arrays of `n` keys in the order of `pattern`.
template <typename Key>
std::vector<Key> keys_of(int arrays, int n, Pattern pattern, uint64_t seed) {
  Rng rng{seed};
  std::vector<Key> keys(size_t(arrays) * n);
  for (size_t at = 0; at < keys.size(); ++at) {
    switch (pattern) {
      case Pattern::Random:
        keys[at] = Key(rng.next());
        break;
      case Pattern::AllEqual:
        keys[at] = Key(12345);
        break;
      case Pattern::Sorted:
      case Pattern::Reversed:
        // A part that rises with the position, and random low bits, so that the two
        // ordered patterns differ by more than the order of the values.
        keys[at] = Key(rng.next() & 0xffff) + Key(at % n) * Key(1u << 16);
        break;
    }
  }
  for (auto row = keys.begin(); row != keys.end(); row += n) {
    if (pattern == Pattern::Sorted || pattern == Pattern::Reversed) {
      std::sort(row, row + n);
    }
    if (pattern == Pattern::Reversed) {
      std::reverse(row, row + n);
    }
  }
  return keys;
}

// A trial under test: the name of the trial, the shape of the trial, and how to start the
// trial on `arrays` arrays of `n` keys that sit in one device buffer. An in-place trial
// sorts `src` in place; an out-of-place trial, such as a library sort, writes `dst` and
// leaves `src` alone.
//
// Every trial does one amount of work whatever the keys are, so the harness never puts the
// input back between two timed launches: a refill would measure the copy.
template <typename Key>
struct Kernel {
  const char *mapping;
  const char *config;
  int n;
  int threads;           // threads per block
  int arrays_per_block;  // arrays one block sorts
  // The __global__ function for the attribute queries, or null for a kernel that the
  // harness cannot name.
  const void *function;
  size_t shared_bytes;  // shared memory per block
  void (*launch)(Key *dst, Key *src, int arrays);
  bool out_of_place = false;
};

struct Options {
  int reps = 20;
  int warmup = 5;
  int batches = 3;
  int check_arrays = 1000;
  long long byte_budget = 128ll << 20;  // device memory for the keys of one buffer
  int widths = 1 | 2;                   // bit 0 is u32, bit 1 is u64
  // The fixed seed keeps the repetitions of one table comparable, and a run that names
  // --seed repeats a failure.
  uint64_t seed = 20261122ull;
};

Options parse_options(int argc, char **argv) {
  // Every line reaches a log at once, also when a kernel stops the program.
  setvbuf(stdout, nullptr, _IONBF, 0);
  Options options;
  for (int i = 1; i < argc; ++i) {
    // `takes` tells whether the argument is `--<name>=<value>`, and leaves the value behind.
    const char *value = nullptr;
    const auto takes = [&](const char *name) {
      const size_t length = strlen(name);
      value = argv[i] + length;
      return strncmp(argv[i], name, length) == 0;
    };
    if (takes("--reps=")) {
      options.reps = atoi(value);
    } else if (takes("--warmup=")) {
      options.warmup = atoi(value);
    } else if (takes("--batches=")) {
      options.batches = atoi(value);
    } else if (takes("--check-arrays=")) {
      options.check_arrays = atoi(value);
    } else if (takes("--bytes=")) {
      options.byte_budget = atoll(value);
    } else if (takes("--widths=")) {
      const int width = atoi(value);
      options.widths = width == 32 ? 1 : (width == 64 ? 2 : 3);
    } else if (takes("--seed=")) {
      options.seed = strtoull(value, nullptr, 10);
    } else {
      fprintf(stderr, "usage: %s [--reps=N] [--warmup=N] [--batches=N] "
                      "[--check-arrays=N] [--bytes=N] [--widths=32|64] [--seed=N]\n",
              argv[0]);
      exit(2);
    }
  }
  if (options.reps <= options.warmup) {
    fprintf(stderr, "--reps has to be above --warmup: %d launches warm the device up\n",
            options.warmup);
    exit(2);
  }
  return options;
}

// `trial_arrays` returns how many arrays of `n` keys of type `Key` the harness times: the
// arrays that fill the byte budget, in whole blocks of `per_block` arrays.
template <typename Key>
int trial_arrays(const Options &options, int n, int per_block) {
  const int arrays = int(options.byte_budget / (static_cast<long long>(n) * sizeof(Key)));
  return std::max(arrays - arrays % per_block, per_block);
}

// Buffer is device memory for `count` keys.
template <typename Key>
struct Buffer {
  Key *keys = nullptr;

  explicit Buffer(size_t count) { CUDA_CHECK(cudaMalloc(&keys, count * sizeof(Key))); }
  Buffer(const Buffer &) = delete;
  ~Buffer() { CUDA_CHECK(cudaFree(keys)); }

  void put(const std::vector<Key> &host) {
    CUDA_CHECK(cudaMemcpy(keys, host.data(), host.size() * sizeof(Key), cudaMemcpyHostToDevice));
  }
};

// `sorts` launches the kernel on every pattern and compares every array with the host sort
// of one input. Returns false on the first mismatch, which `sorts` prints.
template <typename Key>
bool sorts(const Kernel<Key> &kernel, int arrays, uint64_t seed) {
  const std::pair<Pattern, const char *> patterns[] = {{Pattern::Random, "random"},
                                                       {Pattern::AllEqual, "all_equal"},
                                                       {Pattern::Sorted, "sorted"},
                                                       {Pattern::Reversed, "reversed"}};
  for (const auto &[pattern, name] : patterns) {
    std::vector<Key> want = keys_of<Key>(arrays, kernel.n, pattern, seed);
    Buffer<Key> source(want.size());
    Buffer<Key> other(want.size());
    source.put(want);
    for (auto row = want.begin(); row != want.end(); row += kernel.n) {
      std::sort(row, row + kernel.n);
    }
    Key *sorted = kernel.out_of_place ? other.keys : source.keys;
    kernel.launch(sorted, source.keys, arrays);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<Key> got(want.size());
    CUDA_CHECK(
        cudaMemcpy(got.data(), sorted, got.size() * sizeof(Key), cudaMemcpyDeviceToHost));
    printf("check %-24s %-16s %-10s ", kernel.mapping, kernel.config, name);
    for (size_t i = 0; i < got.size(); ++i) {
      if (got[i] != want[i]) {
        printf("FAIL array %zu position %zu: got %llu want %llu\n", i / kernel.n, i % kernel.n,
               (unsigned long long)got[i], (unsigned long long)want[i]);
        return false;
      }
    }
    printf("ok\n");
  }
  return true;
}

// Runs `reps` single launches with CUDA events around each launch, and returns the shortest
// launch in nanoseconds. The first `warmup` launches of the `reps` count for nothing.
template <typename Key>
double time_launches(const Kernel<Key> &kernel, int arrays, Key *dst, Key *src, int reps,
                     int warmup) {
  double best = 1e300;
  for (int rep = 0; rep < reps; ++rep) {
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    kernel.launch(dst, src, arrays);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float milliseconds = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    if (rep >= warmup) {
      best = std::min(best, milliseconds * 1e6);
    }
  }
  return best;
}

// Runs one trial: the check, then the timing, then the printed row. Returns the process
// exit code, so a wrong trial fails the build script.
template <typename Key>
int run_trial(const Kernel<Key> &kernel, const Options &options, const char *width_name) {
  const int n = kernel.n;
  const int per_block = kernel.arrays_per_block;
  const int arrays = trial_arrays<Key>(options, n, per_block);
  // The check runs on whole blocks, so that every block starts with the full set of
  // threads.
  const int check_arrays = (options.check_arrays + per_block - 1) / per_block * per_block;
  if (!sorts(kernel, check_arrays, options.seed)) {
    printf("row,%s,%s,%s,%d,%d,nan,nan,nan,nan,nan,nan,%d,%d,%d,%d,fail,not timed\n",
           kernel.mapping, kernel.config, width_name, n, arrays, int(kernel.shared_bytes), 0,
           options.reps, options.batches);
    return 1;
  }

  const size_t keys = size_t(arrays) * n;
  Buffer<Key> source(keys);
  Buffer<Key> other(keys);
  source.put(keys_of<Key>(arrays, n, Pattern::Random, options.seed));

  cudaFuncAttributes attrs{};
  attrs.numRegs = -1;
  int blocks_per_sm = -1;
  if (kernel.function != nullptr) {
    CUDA_CHECK(cudaFuncGetAttributes(&attrs, kernel.function));
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, kernel.function,
                                                             kernel.threads, kernel.shared_bytes));
  }
  int sms = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));

  double best_ns = 1e300;
  double worst_ns = 0.0;
  for (int batch = 0; batch < options.batches; ++batch) {
    const double ns =
        time_launches(kernel, arrays, kernel.out_of_place ? other.keys : source.keys,
                      source.keys, options.reps, options.warmup);
    best_ns = std::min(best_ns, ns);
    worst_ns = std::max(worst_ns, ns);
  }
  const double spread = (worst_ns / best_ns - 1.0) * 100.0;
  const double keys_per_sec = double(keys) / (best_ns * 1e-9);
  const double arrays_per_sec = double(arrays) / (best_ns * 1e-9);
  const int shared = kernel.shared_bytes != 0 ? int(kernel.shared_bytes) : int(attrs.sharedSizeBytes);

  printf("row,%s,%s,%s,%d,%d,%.1f,%.4f,%.0f,%.4f,%.2f,%d,%d,%d,%d,%d,%d\n", kernel.mapping,
         kernel.config, width_name, n, arrays, arrays_per_sec, best_ns / double(keys), keys_per_sec,
         best_ns, spread, blocks_per_sm, int(attrs.numRegs), shared, options.reps, options.batches,
         int(attrs.localSizeBytes));
  printf("info %-24s %-16s %s n=%d arrays=%d best=%.0f ns  %.1f Mkeys/s  regs=%d smem=%d "
         "spill=%d blocksPerSM=%d (of %d SMs) spread=%.1f%%\n",
         kernel.mapping, kernel.config, width_name, n, arrays, best_ns, keys_per_sec / 1e6,
         int(attrs.numRegs), shared, int(attrs.localSizeBytes), blocks_per_sm, sms, spread);
  return 0;
}

// `run_widths` runs the trial at the key widths that the options name. `make` returns the
// kernel of the type of the key that `make` takes.
template <typename Make>
int run_widths(const Options &options, Make make) {
  int code = 0;
  if ((options.widths & 1) != 0) {
    code |= run_trial(make(uint32_t{}), options, "u32");
  }
  if ((options.widths & 2) != 0) {
    code |= run_trial(make(uint64_t{}), options, "u64");
  }
  return code;
}

#endif  // SORTNET_CUDA_COMMON_CUH
