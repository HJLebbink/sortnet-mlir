# sortnet-mlir

**Branch-free sorting networks for small arrays, generated through LLVM MLIR.**

<img src="docs/images/sort-008-lanes4.svg" width="420" alt="The 8-input sorting network of data/sort-008.txt: 8 horizontal lines and 19 compares in 6 layers, drawn on 4 lanes">

sortnet-mlir generates sort functions for arrays of 2 to 512 values. Each
function is a sorting network: a fixed sequence of compare-and-exchange steps.
A sorting network has no branch that depends on the data, so each function runs
the same instructions for every input. A small dialect of MLIR, the compiler
framework of the LLVM project, states each network as a single operation. The
passes of the dialect translate the operation into vector code for seven CPU
feature sets, from SSE4.2 to AVX-512 and SVE2, and into CUDA kernels for NVIDIA
GPUs.

## Highlights

- **Fast.** On an Intel Xeon w5-2455X, the AVX-512 function sorts 16 `u32`
  values in 4.75 ns. Intel's x86-simd-sort takes 22.54 ns for the same arrays.
  On an Arm Cortex-X925, the SVE2 function takes 8.11 ns and Highway's VQSort
  takes 12.61 ns. [Speed](#speed) has both tables.
- **Broad.** The generator covers 12 element types, 23 sizes, ascending and
  descending order, and seven CPU feature sets on x86-64 and 64-bit Arm.
- **More than sorting.** The same pipeline generates key-value sorts, top-k
  selection, merges of sorted arrays, and functions that sort many arrays in
  one call.
- **A drop-in sort.** `sort_unstable` takes a slice of any length and returns
  what Rust's `sort_unstable` returns. On the Intel Xeon w5-2455X, the drop-in
  sort takes 6.30 ns for a slice of 16 `u32` values, and Rust's sort takes
  124.52 ns.
- **Verified.** An exhaustive test proves every network of up to 32 inputs, and
  the tests compare every generated function with Rust's sort.
- **Explained.** [docs/design.md](docs/design.md) states every design decision
  of the project and the reason for each decision.

## Quick start

The drop-in sort takes a slice of any length:

```rust
use sortnet_mlir::{sort, sort_kv_unstable, sort_unstable, Order};

let mut values = [5u32, 3, 9, 1, 7, 2, 8, 6];
sort_unstable(&mut values);
assert_eq!(values, [1, 2, 3, 5, 6, 7, 8, 9]);

sort(&mut values, Order::Descending);
assert_eq!(values, [9, 8, 7, 6, 5, 3, 2, 1]);

// An argsort: the values start as the positions of the keys.
let mut keys = [2.5f32, -1.0, 7.0];
let mut positions = [0u32, 1, 2];
sort_kv_unstable(&mut keys, &mut positions);
assert_eq!(positions, [1, 0, 2]);
```

A slice of 2 to 512 values goes to a generated AVX-512 function. The AVX-512
function uses masked loads and stores, and therefore touches no memory outside
the slice. A longer slice is split around pivots with AVX-512 compress stores,
and a generated function sorts each part.

The fixed-size functions take an array aligned to 64 bytes. A capability token
proves that the processor has a feature set, and offers the functions of the
feature set as methods:

```rust
use sortnet_mlir::{Aligned, Avx512};

if let Some(cpu) = Avx512::detect() {
    let mut array = Aligned([7u32; 16]);
    cpu.sort_u32_16_asc(&mut array);
}
```

The crate is not on crates.io yet. Until the first release, a program depends
on the crate by path, from a checkout that has run the generator (see
[Building](#building)).
[crates/sort-functions/sortnet-mlir/README.md](crates/sort-functions/sortnet-mlir/README.md)
describes the whole API.

## Speed

Each table compares the sort functions of one CPU feature set with a vectorized
library sort of the same architecture, for three element types at three sizes:

- AVX-512 against Intel's
  [x86-simd-sort](https://github.com/intel/x86-simd-sort), on an Intel Xeon
  w5-2455X;
- SVE2 against VQSort of Google's [Highway](https://github.com/google/highway),
  on an Arm Cortex-X925.

Each cell is the mean of five timed blocks, in nanoseconds per ascending sort,
followed by the standard deviation of the five blocks.

- **Throughput** sorts many separate arrays, one after the other.
- **Latency** sorts one array again and again, so each sort waits for the
  previous sort.

<!-- cargo xtask bench writes the text from here to the end marker. Do not edit it. -->

**AVX-512 against x86-simd-sort**

- Processor: Intel(R) Xeon(R) w5-2455X
- Measured at commit: `a8fda27c3af9+dirty`
- All measurements: [`bench/results/xeon-w5-2455x.csv`](bench/results/xeon-w5-2455x.csv)

| Type  | Size | sortnet-mlir, throughput | x86-simd-sort, throughput | sortnet-mlir, latency | x86-simd-sort, latency |
| ----- | ---: | -----------------------: | ------------------------: | --------------------: | ---------------------: |
| `u32` |   16 |              4.75 ± 0.00 |              22.54 ± 0.01 |          14.15 ± 0.01 |           23.73 ± 1.69 |
| `u32` |   64 |             32.49 ± 0.04 |              52.95 ± 0.04 |          34.20 ± 1.19 |           53.57 ± 2.55 |
| `u32` |  128 |             72.09 ± 0.08 |              84.94 ± 0.36 |          75.06 ± 0.05 |           91.33 ± 7.47 |
| `u64` |   16 |             13.02 ± 0.01 |              26.85 ± 0.02 |          19.66 ± 0.01 |           26.49 ± 0.03 |
| `u64` |   64 |             70.70 ± 0.00 |              78.81 ± 2.62 |          70.41 ± 0.00 |           75.98 ± 0.07 |
| `u64` |  128 |            169.45 ± 0.17 |             186.21 ± 2.14 |         176.99 ± 1.55 |          202.66 ± 9.43 |
| `f32` |   16 |              6.13 ± 0.01 |              31.03 ± 0.05 |          15.80 ± 0.87 |           44.88 ± 0.35 |
| `f32` |   64 |             36.13 ± 0.00 |             109.06 ± 0.08 |          37.40 ± 0.00 |          110.43 ± 0.11 |
| `f32` |  128 |             85.62 ± 2.14 |             195.66 ± 0.16 |          88.48 ± 2.57 |          180.86 ± 0.31 |

**SVE2 against Highway VQSort**

- Processor: Cortex-X925
- Measured at commit: `d91e371efbea`
- All measurements: [`bench/results/cortex-x925.csv`](bench/results/cortex-x925.csv)

| Type  | Size | sortnet-mlir, throughput | Highway VQSort, throughput | sortnet-mlir, latency | Highway VQSort, latency |
| ----- | ---: | -----------------------: | -------------------------: | --------------------: | ----------------------: |
| `u32` |   16 |              8.11 ± 0.20 |               12.61 ± 0.02 |          16.64 ± 0.02 |            15.58 ± 0.28 |
| `u32` |   64 |             33.27 ± 0.25 |               43.52 ± 0.88 |          36.66 ± 0.27 |            43.07 ± 0.09 |
| `u32` |  128 |             79.60 ± 0.84 |              281.80 ± 7.08 |          80.27 ± 0.12 |           259.74 ± 0.98 |
| `u64` |   16 |              8.05 ± 0.01 |               12.96 ± 0.28 |          14.12 ± 0.01 |            14.97 ± 0.01 |
| `u64` |   64 |             48.92 ± 0.06 |              363.34 ± 2.21 |          50.14 ± 0.04 |           331.24 ± 4.18 |
| `u64` |  128 |            200.49 ± 0.19 |              872.71 ± 5.26 |         200.79 ± 0.23 |           803.45 ± 9.17 |
| `f32` |   16 |             10.60 ± 0.02 |               16.11 ± 0.37 |          20.07 ± 0.08 |            17.23 ± 0.54 |
| `f32` |   64 |             39.53 ± 1.14 |               51.15 ± 0.16 |          41.19 ± 0.16 |            50.36 ± 0.31 |
| `f32` |  128 |             86.49 ± 0.05 |              301.48 ± 2.18 |          91.08 ± 7.57 |           281.45 ± 6.49 |

<!-- End of the text that cargo xtask bench writes. -->

In every cell of the AVX-512 table, the sortnet-mlir function takes less time
than x86-simd-sort. In the SVE2 table, the sortnet-mlir function takes less
time in 16 of the 18 cells. VQSort takes less time in the other two cells: the
latency of 16 `u32` values and of 16 `f32` values. For `u32` and `f32`, the
SVE2 functions run the NEON code, because only the functions of 64-bit keys
have separate SVE2 code.

The tables compare functions with different interfaces. x86-simd-sort and
VQSort take the length of the array at run time. Each sortnet-mlir function in
the tables is generated for one length. The drop-in sort `sort_unstable` also
takes the length at run time, and
[`bench/results/xeon-w5-2455x.csv`](bench/results/xeon-w5-2455x.csv) holds the
times of the drop-in sort on the Intel Xeon w5-2455X.

`bench/results/` holds every timed row: the other types and sizes, the drop-in
sort, Rust's `sort_unstable`, the key-value sorts, the Arm rows of a
Cortex-X925, and the `ssort` runs. [bench/README.md](bench/README.md) explains
the method, and [docs/benchmarking.md](docs/benchmarking.md) follows one
function from a network file to a timed row.

## What sortnet-mlir generates

| Family           | What a function of the family does                         | Example                 |
| ---------------- | ---------------------------------------------------------- | ----------------------- |
| Sort             | Sorts an array of one length in place                      | `sort_u32_16_asc`       |
| Multi            | Sorts many arrays of one length in one call                | `sort_u32_16_asc_multi` |
| Key-value        | Sorts pairs of a key and a value by key                    | `sort_kv_f32_u32_64`    |
| Stable key-value | Sorts pairs by key, and keeps the order of equal keys      | `sort_kvs_f32_u32_64`   |
| Top-k            | Writes the `k` largest values of an array, in any order    | `topk_u32_256_k8`       |
| Merge            | Merges two sorted arrays into a third array                | `merge_u32_64x64_asc`   |

The sort functions cover 12 element types (`u8` to `u64`, `i8` to `i64`, `f16`,
`bf16`, `f32` and `f64`) at 23 sizes from 2 to 512 values, in ascending and in
descending order.
Floats sort in the order of Rust's `total_cmp`, so every value comes back bit
for bit, NaN and `-0.0` included. `f16` and `bf16` compare with the minimum and
maximum instructions of the processor, and give the numeric order.

A GPU pass lowers a sort of 16, 32 or 64 keys of 32 bits, or 64 keys of 64
bits, to one CUDA kernel that sorts many arrays per launch.
[docs/gpu-lowering.md](docs/gpu-lowering.md) describes the kernel.

## Supported processors

| Feature set  | Processors                 | Element types                              | Token        |
| ------------ | -------------------------- | ------------------------------------------ | ------------ |
| AVX-512      | x86-64-v4 with VBMI        | `u8` to `u64`, `i8` to `i64`, `f32`, `f64` | `Avx512`     |
| AVX2         | x86-64-v3                  | `u8` to `u64`, `i8` to `i64`, `f32`, `f64` | `Avx2`       |
| SSE4.2       | x86-64-v2                  | `u8` to `u64`, `i8` to `i64`, `f32`, `f64` | `Sse42`      |
| AVX-512 FP16 | x86-64 with AVX-512 FP16   | `f16`                                      | `Avx512Fp16` |
| AVX10.2      | x86-64 with AVX10.2        | `f16`, `bf16`                              | `Avx102`     |
| NEON         | Every 64-bit Arm processor | `u8` to `u64`, `i8` to `i64`, `f32`, `f64` | `Neon`       |
| SVE2         | 64-bit Arm with SVE2       | `u8` to `u64`, `i8` to `i64`, `f32`, `f64` | `Sve2`       |

The x86 functions run on Windows and Linux, and the Arm functions on Linux. The
drop-in sort runs the AVX-512 functions. On a processor without AVX-512, the
drop-in sort uses a counting sort for a long slice of `u8` or `i8`, and Rust's
sort for every other slice. No test machine has AVX10.2, so the AVX10.2
functions are built but have not run on hardware.

## How sortnet-mlir works

### A network becomes vector code

A sorting network groups the compares in layers. The image shows the 16-input
network of `data/sort-016.txt`:

![The 16-input sorting network of data/sort-016.txt: 16 horizontal lines and 61 compares in 9 layers](docs/images/sort-016-lanes16.svg)

Each horizontal line is one position of the array, and each vertical line is
one compare. After a compare, the upper line holds the smaller value and the
lower line the larger. No two compares of a layer share a line, so all compares
of a layer can run at the same time.

One AVX-512 register holds 16 signed 32-bit integers. Layer 1 then becomes the
following code, from the AVX-512 listing of `sortnet_sort_i32_16_asc`:

```asm
vmovdqa64  zmm1, [permutation]    ; constant: the partner of each position
vpermd     zmm1, zmm1, zmm0       ; the partner of each element
vpminsd    zmm2, zmm0, zmm1       ; minimum of each pair
mov        ax, -3408              ; constant: the upper position of each pair
kmovd      k1, eax
vpmaxsd    zmm2 {k1}, zmm0, zmm1  ; the maximum, kept at the upper positions
```

The permutation lists the partner of every position, `vpminsd` keeps the
smaller value of each pair everywhere, and the masked `vpmaxsd` writes the larger
value at the upper position of each pair. Every layer costs the same three
compute instructions (`vpermd`, `vpminsd` and `vpmaxsd`), however many compares
the layer holds. The two constants load once when a loop sorts many arrays.

### Several registers

When the values need more than one register, the function uses a matrix
network: position `r × L + l` is lane `l` of register `r`. The first layers
compare the same lane of two registers, which takes one minimum and one maximum
and no shuffle. The image below shows the matrix network of 16 values in 4
registers of 4 lanes:

![The matrix network of 4 registers of 4 lanes: 4 groups of 4 horizontal lines and 76 compares in 10 layers](docs/images/column-sort-4x4.svg)

### From one op to a Rust function

The MLIR dialect of sortnet-mlir is named `sortnet` and holds one op.
`sortnet.apply` applies a network to a vector:

```mlir
#network4 = #sortnet.network<4, [(0,2),(1,3)], [(0,1),(2,3)], [(1,2)]>
%sorted = sortnet.apply %in {network = #network4, order = ascending, signedness = signed} : vector<4xi32>
```

The generator, `cargo xtask gen`, writes a function around the op and sends the
function through the following pipeline, once per feature set:

```mermaid
flowchart LR
    N["Network file<br>data/sort-016.txt"] --> A["sortnet.apply<br>one MLIR op"]
    A -->|"sortnet-opt"| V["vector and arith ops"]
    V -->|"mlir-translate"| L["LLVM IR"]
    L -->|"llc"| S["Assembly listing"]
    S -->|"global_asm!"| R["Rust function"]
```

Where a function has more than one candidate network, the generator compiles
every candidate and keeps the candidate that `llvm-mca` models fastest.
`llvm-mca` is the LLVM tool that models how many cycles a processor needs for a
piece of machine code. The networks come from
[Bert Dobbelaere's list of sorting networks](https://bertdobbelaere.github.io/sorting_networks_extended.html).
[docs/design.md](docs/design.md) holds every design decision and the reason for
each decision.

## Correctness

The zero-one principle says: a network that sorts every input made of 0s and 1s
sorts every input. The tests build on the zero-one principle:

| What is checked                   | How                                                                                             |
| --------------------------------- | ----------------------------------------------------------------------------------------------- |
| Network files of up to 32 inputs  | All `2^n` inputs of 0s and 1s, which proves each network                                        |
| Network files of 34 to 128 inputs | `2^26` random inputs of 0s and 1s, and 100,000 random integer inputs                            |
| Every generated function          | Returns what Rust's sort returns for every input of 0s and 1s up to 16 values, for edge values such as NaN, and for random values |
| The drop-in sort                  | Every element type, ascending and descending order, and every length from 0 to 600. Guard values on both sides of the slice show any write outside the slice |
| The dialect                       | The FileCheck tests in `dialect/test/`                                                          |
| The GPU kernels                   | Run on a GTX 1630 and compared with the reference sort                                          |

The benchmark also checks each function against the reference sort, and times
the function only after the check passes.

## ssort

`ssort` is a faster drop-in replacement for the `sort` program of
[uutils coreutils](https://github.com/uutils/coreutils) 0.10.0 on Linux.
`ssort` accepts the same options as uutils `sort`.

The benchmark times `ssort` and uutils `sort` on 33 workloads, in two locales,
on one thread and on the default number of threads: 132 comparisons on each
machine. In every comparison, `ssort` writes the same bytes as uutils `sort`
and takes less time. The table gives the time that `ssort` saves, as a share of
the time of uutils `sort`:

| Machine              | Smallest saving | Median saving | Largest saving |
| -------------------- | --------------: | ------------: | -------------: |
| Intel Core i9-11900K |           1.3 % |        66.2 % |         92.9 % |
| Arm Cortex-X925      |           5.9 % |        57.0 % |         85.4 % |

The tests run `ssort` and uutils `sort` on the cases of the uutils test suite
and on randomly drawn command lines, and compare the output and the exit
status. [crates/ssort/ssort/README.md](crates/ssort/ssort/README.md) describes
the options, the benchmark, and every known difference from uutils `sort`.

## Building

The sort functions are generated, not checked in. A fresh clone therefore runs
the generator once before the first build. The generator needs:

- Rust, at the version that `rust-toolchain.toml` pins;
- CMake and Ninja;
- LLVM and MLIR, at a release that `tools/mlir/llvm-releases.txt` names. On
  Windows, the toolchain is a source build with clang-cl and Visual Studio 18.
  On Linux, a published release of LLVM works.

[docs/development.md](docs/development.md) says what the toolchain must hold
and where the tools look for the toolchain. Then, in PowerShell on Windows:

```powershell
. tools\mlir\env.ps1     # load the toolchain into the session
cargo xtask gen          # build the dialect and generate the sort functions
cargo test --workspace   # run the Rust tests and the execution checks
cargo xtask test-mlir    # run the MLIR tests and the C++ format check
```

On Linux, `cargo xtask gen` and `cargo xtask test-mlir` find the toolchain
without `env.ps1`, so the first line is not needed. Once `generated/` exists,
building and testing the Rust code needs no LLVM.
[docs/development.md](docs/development.md) lists every command.

## Documentation

| Document                                                     | Content                                                     |
| ------------------------------------------------------------ | ----------------------------------------------------------- |
| [docs/design.md](docs/design.md)                             | Every design decision and the reason for each decision      |
| [docs/development.md](docs/development.md)                   | The requirements, the LLVM toolchain, and every command     |
| [docs/mlir-manual.md](docs/mlir-manual.md)                   | The tested MLIR syntax, the C++ forms, and the pitfalls     |
| [docs/code-style.md](docs/code-style.md)                     | The requirements for all code                               |
| [docs/design-rules.md](docs/design-rules.md)                 | The type patterns, cited by number in review                |
| [docs/llvm-workarounds.md](docs/llvm-workarounds.md)         | The LLVM workarounds, and when to remove each workaround    |
| [docs/gpu-lowering.md](docs/gpu-lowering.md)                 | The GPU pass and the CUDA kernels                           |
| [docs/benchmarking.md](docs/benchmarking.md)                 | From a network to a timed row                               |
| `docs/research-*.md`                                         | Studies: long arrays, key-value sorts, top-k, CUDA mappings |
| [crates/ssort/ssort/README.md](crates/ssort/ssort/README.md) | `ssort`: options, tests and speed                           |

## License

Licensed under the MIT license ([LICENSE-MIT](LICENSE-MIT)). The files under
`third_party/` remain under the licenses of the original projects.
