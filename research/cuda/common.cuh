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
#include <vector>

#include <cuda_runtime.h>

#include "net.cuh"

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

// The input patterns a kernel must sort before the harness times the kernel.
enum class Pattern { Random, AllEqual, Sorted, Reversed };

const char *pattern_name(Pattern pattern) {
  switch (pattern) {
    case Pattern::Random:
      return "random";
    case Pattern::AllEqual:
      return "all_equal";
    case Pattern::Sorted:
      return "sorted";
    case Pattern::Reversed:
      return "reversed";
  }
  return "?";
}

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

template <typename Key>
void fill_keys(std::vector<Key> &keys, int arrays, int n, Pattern pattern, Rng &rng) {
  for (int array = 0; array < arrays; ++array) {
    Key *row = keys.data() + size_t(array) * n;
    for (int i = 0; i < n; ++i) {
      switch (pattern) {
        case Pattern::Random:
          row[i] = Key(rng.next());
          break;
        case Pattern::AllEqual:
          row[i] = Key(12345);
          break;
        case Pattern::Sorted:
          // A rising part with a random tie-break inside the part, so that the two
          // ordered patterns differ by more than the order of the values.
          row[i] = Key(rng.next() & 0xffff) + Key(i) * Key(1u << 16);
          break;
        case Pattern::Reversed:
          row[i] = Key(rng.next() & 0xffff) + Key(n - i) * Key(1u << 16);
          break;
      }
    }
    if (pattern == Pattern::Random) {
      continue;
    }
    std::sort(row, row + n);
    if (pattern == Pattern::Reversed) {
      std::reverse(row, row + n);
    }
  }
}

// A trial under test: the name of the trial, the shape of the trial, and how to start the
// trial on `arrays` arrays of `n` keys that sit in one device buffer. An in-place trial
// sorts `src` in place; an out-of-place trial, such as a library sort, writes `dst` and
// leaves `src` alone.
template <typename Key>
struct Kernel {
  const char *mapping;
  const char *config;
  int n;
  int threads;           // threads per block
  int arrays_per_block;  // arrays one block sorts
  const void *function;  // the __global__ function, for the attribute queries
  size_t shared_bytes;   // shared memory per block
  bool out_of_place = false;
  // A sorting network is data-oblivious: every repetition of one input does one set of
  // compares, so refilling the input between the repetitions would measure the copy. A
  // trial whose code looks at the data, a comparison sort for example, sets the flag, and
  // then the harness copies the pristine input back before every timed launch.
  bool data_dependent = false;
  void (*launch)(Key *dst, Key *src, int arrays);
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
  Options options;
  for (int i = 1; i < argc; ++i) {
    const char *arg = argv[i];
    if (strncmp(arg, "--reps=", 7) == 0) {
      options.reps = atoi(arg + 7);
    } else if (strncmp(arg, "--warmup=", 9) == 0) {
      options.warmup = atoi(arg + 9);
    } else if (strncmp(arg, "--batches=", 10) == 0) {
      options.batches = atoi(arg + 10);
    } else if (strncmp(arg, "--check-arrays=", 15) == 0) {
      options.check_arrays = atoi(arg + 15);
    } else if (strncmp(arg, "--bytes=", 8) == 0) {
      options.byte_budget = atoll(arg + 8);
    } else if (strncmp(arg, "--widths=", 9) == 0) {
      const int width = atoi(arg + 9);
      options.widths = width == 32 ? 1 : (width == 64 ? 2 : 3);
    } else if (strncmp(arg, "--seed=", 7) == 0) {
      options.seed = strtoull(arg + 7, nullptr, 10);
    } else {
      fprintf(stderr, "usage: %s [--reps=N] [--warmup=N] [--batches=N] "
                      "[--check-arrays=N] [--bytes=N] [--widths=32|64] [--seed=N]\n",
              argv[0]);
      exit(2);
    }
  }
  return options;
}

// Fills, launches and reads back one pattern, then compares every array with the host
// sort of one input. Returns false on the first mismatch that the function prints.
template <typename Key, typename Launch>
bool check_pattern(const char *mapping, const char *config, int n, int arrays, Pattern pattern,
                   uint64_t seed, Key *d_keys, Key *d_other, bool out_of_place, Launch launch) {
  Rng rng{seed};
  std::vector<Key> host(size_t(arrays) * n);
  fill_keys(host, arrays, n, pattern, rng);
  std::vector<Key> want(host);
  for (int array = 0; array < arrays; ++array) {
    Key *row = want.data() + size_t(array) * n;
    std::sort(row, row + n);
  }
  const size_t bytes = host.size() * sizeof(Key);
  CUDA_CHECK(cudaMemcpy(d_keys, host.data(), bytes, cudaMemcpyHostToDevice));
  launch(out_of_place ? d_other : d_keys, d_keys, arrays);
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<Key> got(host.size());
  CUDA_CHECK(cudaMemcpy(got.data(), out_of_place ? d_other : d_keys, bytes,
                        cudaMemcpyDeviceToHost));
  for (size_t i = 0; i < got.size(); ++i) {
    if (got[i] != want[i]) {
      const int array = int(i / size_t(n));
      printf("check %-24s %-16s %-10s FAIL array %d position %zu: got %llu want %llu\n", mapping,
             config, pattern_name(pattern), array, i % size_t(n), (unsigned long long)got[i],
             (unsigned long long)want[i]);
      fflush(stdout);
      return false;
    }
  }
  printf("check %-24s %-16s %-10s ok\n", mapping, config, pattern_name(pattern));
  fflush(stdout);
  return true;
}

// Runs the check of every pattern. A trial that fails is not timed.
template <typename Key, typename Launch>
bool check_all(const char *mapping, const char *config, int n, int arrays, const Options &options,
               Key *d_keys, Key *d_other, bool out_of_place, Launch launch) {
  const Pattern patterns[] = {Pattern::Random, Pattern::AllEqual, Pattern::Sorted,
                              Pattern::Reversed};
  for (Pattern pattern : patterns) {
    if (!check_pattern(mapping, config, n, arrays, pattern, options.seed, d_keys, d_other,
                       out_of_place, launch)) {
      return false;
    }
  }
  return true;
}

// Times `reps` single launches after `warmup` warmup launches, with CUDA events around
// each launch, and returns the shortest launch in nanoseconds. `d_in` holds the input,
// which an in-place trial sorts in place. For a trial that needs a refill, `d_pristine`
// holds an untouched copy that the harness puts back between two timed launches, outside
// the two events, so that no repetition sorts what the previous launch left sorted.
template <typename Key, typename Launch>
double time_launches(size_t bytes, int arrays, Key *d_in, Key *d_out, const Key *d_pristine,
                     bool out_of_place, bool refill, Launch launch, int reps, int warmup) {
  double best = 1e300;
  for (int rep = 0; rep < reps; ++rep) {
    if (rep >= warmup && refill) {
      CUDA_CHECK(cudaMemcpy(d_in, d_pristine, bytes, cudaMemcpyDeviceToDevice));
    }
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    launch(out_of_place ? d_out : d_in, d_in, arrays);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float milliseconds = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    if (rep >= warmup && milliseconds * 1e6 < best) {
      best = milliseconds * 1e6;
    }
  }
  return best;
}

// Runs one trial: the check, then the timing, then the printed row. Returns the process
// exit code, so a wrong trial fails the build script.
template <typename Key>
int run_trial(const Kernel<Key> &kernel, const Options &options, const char *width_name) {
  const int n = kernel.n;
  const int block_arrays = kernel.arrays_per_block;
  int arrays = int(options.byte_budget / (static_cast<long long>(n) * sizeof(Key)));
  arrays -= arrays % block_arrays;
  if (arrays < block_arrays) {
    arrays = block_arrays;
  }

  // The check runs on 1,000 arrays, which fits in one small pair of buffers. The count is
  // a multiple of the arrays per block, so that every block starts with the full set of
  // threads.
  int check_arrays = options.check_arrays;
  check_arrays += (block_arrays - check_arrays % block_arrays) % block_arrays;
  const size_t check_bytes = size_t(check_arrays) * n * sizeof(Key);
  Key *d_check = nullptr;
  Key *d_check_other = nullptr;
  CUDA_CHECK(cudaMalloc(&d_check, check_bytes));
  CUDA_CHECK(cudaMalloc(&d_check_other, check_bytes));
  const bool passed =
      check_all(kernel.mapping, kernel.config, n, check_arrays, options, d_check, d_check_other,
                kernel.out_of_place,
                [&](Key *dst, Key *src, int count) { kernel.launch(dst, src, count); });
  CUDA_CHECK(cudaFree(d_check));
  CUDA_CHECK(cudaFree(d_check_other));
  if (!passed) {
    printf("row,%s,%s,%s,%d,%d,nan,nan,nan,nan,nan,nan,%d,%d,%d,%d,fail,not timed\n",
           kernel.mapping, kernel.config, width_name, n, arrays, int(kernel.shared_bytes), 0,
           options.reps, options.batches);
    fflush(stdout);
    return 1;
  }

  // The timed buffers hold the whole workload: the input, the output, and for an in-place
  // trial a pristine copy that refills the input between the repetitions.
  const size_t bytes = size_t(arrays) * n * sizeof(Key);
  const bool refill = !kernel.out_of_place && kernel.data_dependent;
  Key *d_keys = nullptr;
  Key *d_other = nullptr;
  Key *d_source = nullptr;
  CUDA_CHECK(cudaMalloc(&d_keys, bytes));
  CUDA_CHECK(cudaMalloc(&d_other, bytes));
  if (refill) {
    CUDA_CHECK(cudaMalloc(&d_source, bytes));
  }
  {
    Rng rng{options.seed};
    std::vector<Key> host(size_t(arrays) * n);
    fill_keys(host, arrays, n, Pattern::Random, rng);
    CUDA_CHECK(cudaMemcpy(d_keys, host.data(), bytes, cudaMemcpyHostToDevice));
    if (refill) {
      CUDA_CHECK(cudaMemcpy(d_source, host.data(), bytes, cudaMemcpyHostToDevice));
    }
  }

  cudaFuncAttributes attrs{};
  int blocks_per_sm = 0;
  if (kernel.function != nullptr) {
    CUDA_CHECK(cudaFuncGetAttributes(&attrs, kernel.function));
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, kernel.function,
                                                             kernel.threads, kernel.shared_bytes));
  } else {
    // A library sort starts kernels that the harness cannot name.
    attrs.numRegs = -1;
    attrs.localSizeBytes = 0;
    blocks_per_sm = -1;
  }
  int sms = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));

  double best_ns = 1e300;
  double worst_batch = 0.0;
  for (int batch = 0; batch < options.batches; ++batch) {
    const double ns =
        time_launches(bytes, arrays, d_keys, d_other, d_source, kernel.out_of_place, refill,
                      [&](Key *dst, Key *src, int count) { kernel.launch(dst, src, count); },
                      options.reps, options.warmup);
    if (ns < best_ns) {
      best_ns = ns;
    }
    if (ns > worst_batch) {
      worst_batch = ns;
    }
  }
  const double spread = best_ns > 0.0 ? (worst_batch / best_ns - 1.0) * 100.0 : 0.0;
  const double keys_per_sec = double(arrays) * n / (best_ns * 1e-9);
  const double arrays_per_sec = double(arrays) / (best_ns * 1e-9);
  const double ns_per_key = best_ns / (double(arrays) * n);
  const int shared = kernel.shared_bytes != 0 ? int(kernel.shared_bytes) : int(attrs.sharedSizeBytes);

  printf("row,%s,%s,%s,%d,%d,%.1f,%.4f,%.0f,%.4f,%.2f,%d,%d,%d,%d,%d,%d\n", kernel.mapping,
         kernel.config, width_name, n, arrays, arrays_per_sec, ns_per_key, keys_per_sec, best_ns,
         spread, blocks_per_sm, int(attrs.numRegs), shared, options.reps, options.batches,
         int(attrs.localSizeBytes));
  fflush(stdout);
  printf("info %-24s %-16s %s n=%d arrays=%d best=%.0f ns  %.1f Mkeys/s  regs=%d smem=%d "
         "spill=%d blocksPerSM=%d (of %d SMs) spread=%.1f%%\n",
         kernel.mapping, kernel.config, width_name, n, arrays, best_ns, keys_per_sec / 1e6,
         int(attrs.numRegs), shared, int(attrs.localSizeBytes), blocks_per_sm, sms, spread);
  fflush(stdout);

  CUDA_CHECK(cudaFree(d_keys));
  CUDA_CHECK(cudaFree(d_other));
  if (d_source != nullptr) {
    CUDA_CHECK(cudaFree(d_source));
  }
  return 0;
}

#endif  // SORTNET_CUDA_COMMON_CUH
