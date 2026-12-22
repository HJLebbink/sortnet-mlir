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
  values in 5.07 ns. Intel's x86-simd-sort takes 21.55 ns for the same arrays.
  On an Arm Cortex-X925, the SVE2 function takes 7.29 ns and Highway's VQSort
  takes 11.66 ns. [Speed](#speed) has the tables.
- **Broad.** The generator covers 12 element types, 30 sizes, ascending and
  descending order, and seven CPU feature sets on x86-64 and 64-bit Arm.
- **More than sorting.** The same pipeline generates key-value sorts, top-k
  selection, merges of sorted arrays, and functions that sort many arrays in
  one call.
- **A drop-in sort.** `sort_unstable` takes a slice of any length and returns
  what Rust's `sort_unstable` returns. On the Intel Xeon w5-2455X, the drop-in
  sort takes 7.80 ns for a slice of 16 random `u32` values, Rust's sort takes
  123.63 ns, and x86-simd-sort takes 23.24 ns.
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

The drop-in sort asks the processor for the CPU feature sets and runs the
generated code of AVX-512, AVX2, SSE4.2, SVE2 or NEON. A generated function
sorts a short slice. A longer slice is split around pivots, and a generated
function sorts each part.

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
on the crate by path, from a checkout that holds the generated files (see
[Building](#building)).
[crates/sort-functions/sortnet-mlir/README.md](crates/sort-functions/sortnet-mlir/README.md)
describes the whole API.

## Speed

The tables of the drop-in sort, one for each processor, time three sorts of one
input on each row:

- `sort_unstable` of the `sortnet-mlir` crate, the drop-in sort;
- the vectorized library sort of the processor: Intel's
  [x86-simd-sort](https://github.com/intel/x86-simd-sort) on an Intel Xeon
  w5-2455X, and VQSort of Google's [Highway](https://github.com/google/highway)
  on an Arm Cortex-X925;
- Rust's `slice::sort_unstable`.

Each cell is the mean time of one ascending sort over five timed blocks,
followed by the standard deviation of the five blocks. A block sorts many
arrays one after the other, each array drawn from a separate seed, and the
three sorts of one row sort identical arrays. The input holds random values
from the whole range of the type, random values in sorted order, or sorted
values with one swap of two values for every 64 values ("nearly sorted"). The
drop-in sort runs the highest CPU feature set that the processor offers:
AVX-512 on the Intel Xeon w5-2455X, and SVE2 on the Arm Cortex-X925.

The tables of the focus set time the generated functions of one length, for
three element types at three sizes, against x86-simd-sort and VQSort, in
nanoseconds per sort. Each timed block sorts many separate arrays, one after
the other.

<!-- cargo xtask bench writes the text from here to the end marker. Do not edit it. -->

**The drop-in sort against x86-simd-sort and Rust's sort**

- Processor: Intel(R) Xeon(R) w5-2455X
- Measured at commit: `9c5e53c97435`
- All measurements: [`bench/results/xeon-w5-2455x-dropin.csv`](bench/results/xeon-w5-2455x-dropin.csv)

| Type  |    Values | Input         | sortnet-mlir `sort_unstable` |      x86-simd-sort | Rust `sort_unstable` |
| ----- | --------: | ------------- | ---------------------------: | -----------------: | -------------------: |
| `u32` |        16 | random        |               7.80 ± 0.47 ns |    23.24 ± 0.02 ns |     123.63 ± 1.40 ns |
| `u32` |       128 | random        |              80.29 ± 0.04 ns |    92.03 ± 0.09 ns |    838.48 ± 15.37 ns |
| `u32` |     1,000 | random        |           1159.69 ± 62.43 ns | 1546.15 ± 37.18 ns |   8038.46 ± 79.96 ns |
| `u32` | 1,000,000 | random        |            2549.01 ± 4.09 µs | 3068.66 ± 13.64 µs |  13803.92 ± 40.96 µs |
| `u64` |        16 | random        |              13.80 ± 0.02 ns |    27.52 ± 0.03 ns |     118.80 ± 4.04 ns |
| `u64` |       128 | random        |            203.83 ± 12.71 ns |   201.64 ± 0.33 ns |    834.77 ± 32.51 ns |
| `u64` |     1,000 | random        |           2493.75 ± 66.77 ns | 3209.38 ± 34.87 ns |  8087.50 ± 164.81 ns |
| `u64` | 1,000,000 | random        |           4941.67 ± 29.50 µs | 6585.33 ± 65.51 µs |  14487.44 ± 38.11 µs |
| `f64` |       128 | random        |             204.69 ± 0.00 ns |   239.77 ± 1.15 ns |   1546.02 ± 23.00 ns |
| `f64` | 1,000,000 | random        |           5247.96 ± 31.44 µs | 6067.85 ± 47.01 µs |  20889.70 ± 47.73 µs |
| `u32` |        16 | sorted        |               7.66 ± 0.38 ns |    23.62 ± 0.02 ns |       6.47 ± 0.10 ns |
| `u32` |       128 | sorted        |              10.80 ± 0.13 ns |    91.45 ± 0.05 ns |      36.96 ± 0.08 ns |
| `u32` |       128 | nearly sorted |              88.12 ± 6.86 ns |    91.70 ± 0.07 ns |    544.84 ± 12.90 ns |

**The drop-in sort against Highway VQSort and Rust's sort**

- Processor: Cortex-X925
- Measured at commit: `98479b0585bd`
- All measurements: [`bench/results/cortex-x925-dropin.csv`](bench/results/cortex-x925-dropin.csv)

| Type  |    Values | Input         | sortnet-mlir `sort_unstable` |       Highway VQSort | Rust `sort_unstable` |
| ----- | --------: | ------------- | ---------------------------: | -------------------: | -------------------: |
| `u32` |        16 | random        |               9.04 ± 0.18 ns |      13.07 ± 0.31 ns |      88.72 ± 2.67 ns |
| `u32` |       128 | random        |              77.14 ± 2.10 ns |     259.92 ± 7.52 ns |    498.03 ± 22.56 ns |
| `u32` |     1,000 | random        |           1744.25 ± 56.96 ns |  3302.31 ± 115.47 ns |  5613.90 ± 127.00 ns |
| `u32` | 1,000,000 | random        |           4800.70 ± 28.84 µs |   6953.70 ± 73.47 µs | 12164.56 ± 146.81 µs |
| `u64` |        16 | random        |               9.01 ± 0.16 ns |      11.76 ± 0.08 ns |      79.07 ± 8.79 ns |
| `u64` |       128 | random        |             223.20 ± 9.25 ns |     799.84 ± 4.40 ns |    470.19 ± 42.32 ns |
| `u64` |     1,000 | random        |          3047.91 ± 172.35 ns |   8275.73 ± 27.02 ns |  5464.52 ± 309.47 ns |
| `u64` | 1,000,000 | random        |          9783.55 ± 242.33 µs | 15749.38 ± 240.93 µs | 13124.82 ± 252.17 µs |
| `f64` |       128 | random        |             254.24 ± 8.89 ns |     888.84 ± 2.97 ns |    737.41 ± 52.40 ns |
| `f64` | 1,000,000 | random        |              10.15 ± 0.10 ms |      16.83 ± 0.37 ms |      15.45 ± 0.18 ms |
| `u32` |        16 | sorted        |               3.05 ± 0.00 ns |      11.95 ± 0.12 ns |       5.67 ± 0.03 ns |
| `u32` |       128 | sorted        |               8.48 ± 0.02 ns |     251.50 ± 0.99 ns |      36.40 ± 0.44 ns |
| `u32` |       128 | nearly sorted |              81.34 ± 0.51 ns |     259.36 ± 2.58 ns |     393.25 ± 2.37 ns |

**AVX-512 against x86-simd-sort**

- Processor: Intel(R) Xeon(R) w5-2455X
- Measured at commit: `67983fa06698`
- All measurements: [`bench/results/xeon-w5-2455x.csv`](bench/results/xeon-w5-2455x.csv)

| Type  | Size |  sortnet-mlir | x86-simd-sort |
| ----- | ---: | ------------: | ------------: |
| `u32` |   16 |   5.07 ± 0.01 |  21.55 ± 0.03 |
| `u32` |   64 |  31.66 ± 0.03 |  51.03 ± 0.05 |
| `u32` |  128 |  75.78 ± 0.00 |  90.35 ± 3.07 |
| `u64` |   16 |  13.54 ± 0.01 |  27.49 ± 0.00 |
| `u64` |   64 |  73.65 ± 0.04 |  81.54 ± 0.07 |
| `u64` |  128 | 178.01 ± 0.17 | 200.23 ± 0.21 |
| `f32` |   16 |   5.89 ± 0.01 |  31.87 ± 0.80 |
| `f32` |   64 |  36.60 ± 1.08 | 108.03 ± 0.24 |
| `f32` |  128 |  85.82 ± 2.36 | 193.87 ± 0.22 |

**SVE2 against Highway VQSort**

- Processor: Cortex-X925
- Measured at commit: `67983fa06698`
- All measurements: [`bench/results/cortex-x925.csv`](bench/results/cortex-x925.csv)

| Type  | Size |  sortnet-mlir | Highway VQSort |
| ----- | ---: | ------------: | -------------: |
| `u32` |   16 |   7.29 ± 0.04 |   11.66 ± 0.05 |
| `u32` |   64 |  29.82 ± 0.04 |   39.56 ± 0.44 |
| `u32` |  128 |  73.46 ± 0.71 |  253.48 ± 2.76 |
| `u64` |   16 |   7.16 ± 0.11 |   11.42 ± 0.06 |
| `u64` |   64 |  47.42 ± 3.06 |  340.11 ± 1.86 |
| `u64` |  128 | 182.93 ± 1.94 |  782.28 ± 3.85 |
| `f32` |   16 |   9.68 ± 0.01 |   14.54 ± 0.01 |
| `f32` |   64 |  36.14 ± 0.40 |   47.81 ± 0.25 |
| `f32` |  128 |  79.58 ± 0.02 |  274.66 ± 0.78 |

<!-- End of the text that cargo xtask bench writes. -->

On the Intel Xeon w5-2455X, the drop-in sort takes less time than both other
sorts in 11 of the 13 rows. The two other rows:

- On 16 sorted `u32` values, Rust's sort takes 16 % less time than the drop-in
  sort. Rust's sort uses insertion sort for up to 20 values, and insertion sort
  reads a sorted slice once.
- On 128 random `u64` values, x86-simd-sort takes 1 % less time than the
  drop-in sort, which is less than the standard deviation of the row of the
  drop-in sort.

On the Arm Cortex-X925, the drop-in sort takes less time than both other sorts
in all 13 rows. The drop-in sort runs the SVE2 listings there, and the SVE2
listings of 32-bit keys hold the NEON code. No table times the AVX2 or SSE4.2
code of the drop-in sort: the drop-in sort runs the highest CPU feature set
that the processor offers, and has no option to run a lower one.

In every row of both tables of the focus set, the sortnet-mlir function takes
less time than the library sort. The results files also hold the latency mode,
which sorts one array again and again, so that each sort waits for the previous
sort. In that mode, VQSort takes less time for 16 `u32` values (13.93 ± 0.02 ns
against 15.10 ± 0.03 ns) and for 16 `f32` values (15.88 ± 0.19 ns against
18.44 ± 0.33 ns). For `u32` and `f32`, the SVE2 functions run the NEON code,
because only the functions of 64-bit keys have separate SVE2 code.

The tables of the focus set compare functions with different interfaces.
x86-simd-sort and VQSort take the length of the array at run time, and each
sortnet-mlir function of the focus set is generated for one length. In the
tables of the drop-in sort, all three sorts take the length at run time.

`bench/results/` holds every timed row: the other types and sizes, the drop-in
sort, Rust's `sort_unstable`, the key-value sorts, and the Arm rows of a
Cortex-X925. [bench/README.md](bench/README.md) explains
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
`bf16`, `f32` and `f64`) at up to 30 sizes from 2 to 512 values, in ascending and in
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
drop-in sort runs the functions of AVX-512, AVX2, SSE4.2, SVE2 or NEON, the first
feature set that the processor has. Without AVX-512, the drop-in sort splits a
long slice around pivots, and a generated function sorts each part. A counting
sort takes a slice of more than 512 values of `u8` or `i8`. Rust's sort takes a
slice of more than 64 values of `u64` or `i64` on a processor that has SSE4.2
and no AVX2. The key-value drop-in sort chooses the functions in the order of the
drop-in sort. Without AVX-512, Rust's sort takes more than 64 pairs with `u64` or
`i64` keys. No test machine has AVX10.2, so the AVX10.2 functions are built but
have not run on hardware.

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
every candidate and keeps the candidate with the fewest memory trips, and among
those the candidate that `llvm-mca` models fastest. A memory trip is a value
that the code stores to memory because the registers are full, or the load
that brings the value back. `llvm-mca` is the LLVM tool that models how many
cycles a processor needs for a piece of machine code. The networks come from
[Bert Dobbelaere's list of sorting networks](https://bertdobbelaere.github.io/sorting_networks_extended.html).
[docs/design.md](docs/design.md) holds every design decision and the reason for
each decision.

### Memory trips

A memory trip is a store that full registers force, or the load that brings
the stored value back. A trip computes nothing, so the generator searches for
the order of operations that makes the fewest trips. The pass
`--sortnet-order-for-registers` orders the operations of a block and counts the
trips of an order with Belady's rule: the value that leaves the registers is
the value whose next read lies farthest ahead. The generator lowers each
listing with the order of LLVM and with the orders of the search, and keeps the
listing with the fewest trips (design decision D5). The kept listing never
makes more trips than the listing with the order of LLVM.
[`generated/memory-trips.md`](generated/memory-trips.md) holds both counts for
every plain ascending sort of `u32` and `u64`.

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

## Building

The sort functions are generated, not checked in. Building and testing the Rust
code needs no LLVM, because one command downloads the generated files:

```sh
cargo xtask fetch        # download the generated sort functions
cargo test --workspace   # run the Rust tests and the execution checks
```

A checkout without the file `tools/generated-files.txt` has no published files,
and runs the generator instead. A change of the dialect, the generator or a
network needs the generator too. The generator needs:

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
without `env.ps1`, so the first line is not needed.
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

## License

Licensed under the MIT license ([LICENSE-MIT](LICENSE-MIT)). The files under
`third_party/` remain under the licenses of the original projects.
