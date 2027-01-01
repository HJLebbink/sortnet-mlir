# sortnet-mlir

[![crates.io](https://img.shields.io/crates/v/sortnet-mlir.svg)](https://crates.io/crates/sortnet-mlir)
[![Documentation](https://img.shields.io/docsrs/sortnet-mlir)](https://docs.rs/sortnet-mlir)
[![Tests](https://github.com/HJLebbink/sortnet-mlir/actions/workflows/test.yml/badge.svg?branch=master)](https://github.com/HJLebbink/sortnet-mlir/actions/workflows/test.yml)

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

## Three ways to use sortnet-mlir

| You want to                                                       | You run                                          | You need                          |
| ----------------------------------------------------------------- | ------------------------------------------------ | --------------------------------- |
| Sort slices in a Rust program                                     | `cargo add sortnet-mlir`                         | Rust                              |
| Call one generated function, such as a top-k selection or a merge | `cargo xtask fetch` in a clone of the repository | Rust, `git`, `curl` and `tar`     |
| Generate a function that does not exist yet                       | `cargo xtask gen` in a clone of the repository   | Rust, CMake, Ninja, LLVM and MLIR |

**Most programs need the first way alone.** The crate on crates.io holds the
generated assembly code, ready to build. A build of the crate runs no generator
and needs no LLVM.

## Highlights

- **Fast.** On an Intel Xeon w5-2455X, the AVX-512 function sorts 16 `u32`
  values in 5.06 ns. Intel's x86-simd-sort takes 23.01 ns for equal arrays.
  On an Arm Cortex-X925, the SVE2 function takes 7.08 ns and Highway's VQSort
  takes 11.24 ns. [Speed](#speed) has the tables.
- **Broad.** The generator covers 13 element types, 30 sizes, ascending and
  descending order, and seven CPU feature sets on x86-64 and 64-bit Arm.
- **More than sorting.** The same pipeline generates key-value sorts, top-k
  selection, merges of sorted arrays, and functions that sort many arrays in
  one call.
- **A drop-in sort.** `sort_unstable` takes a slice of any length and returns
  what Rust's `sort_unstable` returns. On the Intel Xeon w5-2455X, the drop-in
  sort takes 10.11 ns for a slice of 16 random `u32` values, Rust's sort takes
  136.85 ns, and x86-simd-sort takes 23.51 ns.
- **Verified.** A test proves that every network sorts and that every CPU listing
  gives the right answer for every input. More tests compare every generated
  function with Rust's sort.
- **Explained.** [docs/design.md](docs/design.md) states every design decision
  of the project and the reason for each decision.

## Sort slices in a Rust program

```sh
cargo add sortnet-mlir
```

`sort_unstable` sorts a slice of any length. `sort_kv_unstable` sorts keys, and moves
a value with each key. Each function has a second form that takes the order:

```rust
use sortnet_mlir::{sort_kv_unstable, sort_unstable, sort_unstable_with_order, Order};

let mut values = [5u32, 3, 9, 1, 7, 2, 8, 6];
sort_unstable(&mut values);
assert_eq!(values, [1, 2, 3, 5, 6, 7, 8, 9]);

sort_unstable_with_order(&mut values, Order::Descending);
assert_eq!(values, [9, 8, 7, 6, 5, 3, 2, 1]);

// An argsort: the values start as the positions of the keys.
let mut keys = [2.5f32, -1.0, 7.0];
let mut positions = [0usize, 1, 2];
sort_kv_unstable(&mut keys, &mut positions);
assert_eq!(positions, [1, 0, 2]);
```

The functions ask the processor for the CPU feature sets and run the generated
code of AVX-512, AVX2, SSE4.2, SVE2 or NEON. A generated function sorts a short
slice. A longer slice is split around pivots, and a generated function sorts each
part. The
[README of the crate](crates/sort-functions/sortnet-mlir/README.md) describes the
four functions.

## Call one generated function

**The crate on crates.io leaves the functions of one fixed size out.** A clone of
the repository has every function, and one command downloads the generated code:

```sh
git clone https://github.com/HJLebbink/sortnet-mlir
cd sortnet-mlir
cargo xtask fetch        # needs no LLVM
```

The program then depends on the crate in the clone:

```toml
[dependencies]
sortnet-mlir = { path = "../sortnet-mlir/crates/sort-functions/sortnet-mlir" }
```

A function of one fixed size takes an array aligned to 64 bytes. A capability token
proves that the processor has a feature set, and offers the functions of the
feature set as methods:

```rust
use sortnet_mlir::{Aligned, Avx512};

if let Some(cpu) = Avx512::detect() {
    let mut array = Aligned([7u32; 16]);
    cpu.sort_u32_16_asc(&mut array);
}
```

In the clone, `cargo doc -p sortnet-mlir-avx512 --open` lists every function of one
CPU feature set.

## What is available

| Family                 | What a function of the family does                          | Example                 | On crates.io |
| ---------------------- | ----------------------------------------------------------- | ----------------------- | ------------ |
| Drop-in sort           | Sorts a slice of any length                                 | `sort_unstable`         | yes          |
| Drop-in key-value sort | Sorts any count of pairs of a key and a value by key        | `sort_kv_unstable`      | yes          |
| Sort                   | Sorts an array of one size in place                         | `sort_u32_16_asc`       | no           |
| Multi                  | Sorts many arrays of one size in one call                   | `sort_u32_16_asc_multi` | no           |
| Key-value              | Sorts one count of pairs by key                             | `sort_kv_f32_u32_64`    | no           |
| Stable key-value       | Sorts one count of pairs, and keeps the order of equal keys | `sort_kvs_f32_u32_64`   | no           |
| Top-k                  | Writes the `k` largest values of an array, in any order     | `topk_u32_256_k8`       | no           |
| Merge                  | Merges two sorted arrays into a third array                 | `merge_u32_64x64_asc`   | no           |

After `cargo xtask fetch`, a clone of the repository has every family. The families
cover the element types and the sizes below:

| Family                 | Element types                                                                                                                      | Sizes                                    |
| ---------------------- | ---------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------- |
| Drop-in sort           | `u8` to `u64`, `i8` to `i64`, `usize`, `isize`, `f32`, `f64`                                                                       | Every length                             |
| Drop-in key-value sort | `u32`, `i32`, `f32`, `u64`, `i64`, `f64`, `usize` or `isize` keys with `u32`, `i32`, `u64`, `i64`, `usize` or `isize` values       | Every count                              |
| Sort and multi         | `u8` to `u64`, `i8` to `i64`, `f32`, `f64`, `N64`, `f16` and `bf16`                                                                | Up to 30 sizes from 2 to 512 values      |
| Key-value              | Keys of 8 bits with `u8` or `u16` values, of 16 bits with `u16`, of 32 bits with `u8` or `u32`, and of 64 bits with `u32` or `u64` | 4 to 256 pairs                           |
| Stable key-value       | The pairs of the family key-value with keys of 8, 16 and 32 bits                                                                   | 16 to 256 pairs                          |
| Top-k                  | `u8` to `u64`, `i8` to `i64`, `f32`, `f64`                                                                                         | `k` is 4, 8 or 16, of 16 to 2,048 values |
| Merge                  | `u8` to `u64`, `i8` to `i64`, `f32`, `f64`                                                                                         | Two arrays of 4 to 256 values each       |

`N64` is an `f64` that is no NaN and not `-0.0`, which the processor sorts with float
instructions. Every other float sort except `f16` and `bf16` follows the order of
Rust's `total_cmp`, so every value comes back bit for bit, NaN and `-0.0` included.
`f16` and `bf16` compare with the minimum and maximum instructions of the processor,
and give the numeric order.

A GPU pass lowers a sort of 16, 32 or 64 keys of 32 bits, or 64 keys of 64
bits, to one CUDA kernel that sorts many arrays per launch.
[docs/gpu-lowering.md](docs/gpu-lowering.md) describes the kernel.

### What does not exist

- **Other element types:** no function takes `u128`, `i128`, `bool`, `char`, strings or
  structures. Only the drop-in sorts take `usize` and `isize`.
- **A compare function of the caller:** every function sorts by the value of the key.
- **A stable sort of any length:** the drop-in sorts can change the order of equal
  keys. The stable key-value functions take one fixed count of pairs.
- **Generated code for other targets:** the generated code runs on x86-64 Windows and
  Linux, and on 64-bit Arm Linux. On every other target, macOS included, the drop-in
  sorts run Rust's sort.

### What the generator can add

`cargo xtask gen` needs the LLVM toolchain (see [Building](#building)).

| New                                 | Step before `cargo xtask gen`                                                                                                |
| ----------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- |
| A size that has no function         | Add a sorting network as `data/sort-NNN.txt`, where `NNN` is the size. [data/README.md](data/README.md) describes the format |
| A better network for a size         | Add the network as a second file of the size, such as `data/sort-016-short.txt`. The generator keeps the faster code         |
| Another type, family or feature set | Change the generator: the types and the families stand in `xtask/src/catalog/`                                               |

To look at the code of one network without a change of the repository, run
`cargo xtask lower data/sort-016.txt --element u32`. The command writes the assembly
code for every CPU feature set that has the type.

## Supported processors

The drop-in sorts pick the feature set at run time. The tokens belong to the functions
of one fixed size, so a program uses the tokens in a clone of the repository alone.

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
sort takes a slice of more than 512 values of `u8` or `i8`. The key-value
drop-in sort chooses the functions in the order of the drop-in sort. Rust's sort
takes more than 32 pairs with 64-bit keys on a processor that has SSE4.2 and no
AVX2. No test machine has AVX10.2, so the AVX10.2 functions are built but have
not run on hardware.

## Speed

The tables of the drop-in sort, one for each processor, time three sorts of one
input on each row:

- `sort_unstable` of the `sortnet-mlir` crate, the drop-in sort;
- the vectorized library sort of the processor: Intel's
  [x86-simd-sort](https://github.com/intel/x86-simd-sort) on an Intel Xeon
  w5-2455X, and VQSort of Google's [Highway](https://github.com/google/highway)
  on an Arm Cortex-X925;
- Rust's `slice::sort_unstable`.

Each cell is the mean time of one ascending sort over 16 processes, followed by
the standard deviation of the 16 processes. A process times five blocks and
keeps the fastest block. A block sorts many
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
- Measured at commit: `625665cdc20d`
- All measurements: [`bench/results/xeon-w5-2455x-dropin.csv`](bench/results/xeon-w5-2455x-dropin.csv)

| Type  |    Values | Input         | sortnet-mlir `sort_unstable` |       x86-simd-sort | Rust `sort_unstable` |
| ----- | --------: | ------------- | ---------------------------: | ------------------: | -------------------: |
| `u32` |        16 | random        |              10.11 ± 1.48 ns |     23.51 ± 4.15 ns |     136.85 ± 7.38 ns |
| `u32` |       128 | random        |              78.56 ± 0.80 ns |     88.29 ± 4.68 ns |    799.79 ± 10.60 ns |
| `u32` |     1,000 | random        |           1148.94 ± 60.84 ns |  1468.65 ± 48.75 ns |   7938.85 ± 57.66 ns |
| `u32` | 1,000,000 | random        |           2366.41 ± 51.93 µs |  2885.63 ± 48.02 µs |  13132.82 ± 95.79 µs |
| `u64` |        16 | random        |              15.85 ± 0.07 ns |     27.31 ± 0.67 ns |     134.27 ± 3.04 ns |
| `u64` |       128 | random        |             193.93 ± 2.04 ns |    197.98 ± 7.21 ns |    812.33 ± 95.82 ns |
| `u64` |     1,000 | random        |          2483.40 ± 104.44 ns | 3177.54 ± 210.11 ns |  8073.24 ± 978.86 ns |
| `u64` | 1,000,000 | random        |           4687.68 ± 68.55 µs |  6044.61 ± 60.18 µs | 13803.73 ± 391.48 µs |
| `f64` |       128 | random        |             140.40 ± 5.36 ns |   227.59 ± 38.76 ns |  1996.46 ± 211.24 ns |
| `f64` | 1,000,000 | random        |           5254.38 ± 83.56 µs |  5638.71 ± 98.81 µs | 22692.81 ± 245.13 µs |
| `u32` |        16 | sorted        |               4.06 ± 0.88 ns |     23.08 ± 5.39 ns |       8.63 ± 0.75 ns |
| `u32` |       128 | sorted        |              10.70 ± 0.15 ns |     87.07 ± 3.98 ns |     53.74 ± 16.61 ns |
| `u32` |       128 | nearly sorted |              83.81 ± 0.93 ns |     86.58 ± 2.22 ns |     541.58 ± 3.75 ns |

**The drop-in sort against Highway VQSort and Rust's sort**

- Processor: Cortex-X925
- Measured at commit: `625665cdc20d`
- All measurements: [`bench/results/cortex-x925-dropin.csv`](bench/results/cortex-x925-dropin.csv)

| Type  |    Values | Input         | sortnet-mlir `sort_unstable` |       Highway VQSort | Rust `sort_unstable` |
| ----- | --------: | ------------- | ---------------------------: | -------------------: | -------------------: |
| `u32` |        16 | random        |               8.88 ± 0.10 ns |      12.29 ± 0.18 ns |      82.75 ± 1.75 ns |
| `u32` |       128 | random        |              73.01 ± 0.40 ns |     243.53 ± 1.40 ns |     479.95 ± 5.57 ns |
| `u32` |     1,000 | random        |           1670.46 ± 13.34 ns |   3076.65 ± 14.65 ns |   5385.38 ± 35.10 ns |
| `u32` | 1,000,000 | random        |          4162.81 ± 170.32 µs |  6292.47 ± 171.40 µs | 11075.80 ± 214.59 µs |
| `u64` |        16 | random        |               9.09 ± 0.08 ns |      11.22 ± 0.07 ns |      69.82 ± 2.30 ns |
| `u64` |       128 | random        |             213.00 ± 2.76 ns |     757.08 ± 6.16 ns |    472.46 ± 13.65 ns |
| `u64` |     1,000 | random        |           2829.61 ± 39.14 ns |   7841.56 ± 37.78 ns |  5331.32 ± 104.29 ns |
| `u64` | 1,000,000 | random        |          8101.86 ± 331.18 µs | 13927.18 ± 481.82 µs | 11532.61 ± 438.07 µs |
| `f64` |       128 | random        |             235.23 ± 2.49 ns |     820.17 ± 5.18 ns |    658.90 ± 23.40 ns |
| `f64` | 1,000,000 | random        |          8460.64 ± 395.73 µs | 14684.99 ± 657.12 µs | 13432.28 ± 445.76 µs |
| `u32` |        16 | sorted        |               2.76 ± 0.11 ns |      12.25 ± 0.15 ns |       5.35 ± 0.36 ns |
| `u32` |       128 | sorted        |               7.87 ± 0.17 ns |     237.49 ± 1.65 ns |      35.91 ± 2.70 ns |
| `u32` |       128 | nearly sorted |              74.30 ± 0.31 ns |     249.67 ± 1.73 ns |     373.98 ± 1.87 ns |

**AVX-512 against x86-simd-sort**

- Processor: Intel(R) Xeon(R) w5-2455X
- Measured at commit: `625665cdc20d`
- All measurements: [`bench/results/xeon-w5-2455x.csv`](bench/results/xeon-w5-2455x.csv)

| Type  | Size |   sortnet-mlir |  x86-simd-sort |
| ----- | ---: | -------------: | -------------: |
| `u32` |   16 |    5.06 ± 0.29 |   23.01 ± 2.77 |
| `u32` |   64 |   29.93 ± 2.56 |   48.63 ± 3.29 |
| `u32` |  128 |   75.10 ± 2.97 |   82.21 ± 5.37 |
| `u64` |   16 |   12.30 ± 0.78 |   25.79 ± 1.71 |
| `u64` |   64 |   71.85 ± 4.13 |   80.13 ± 4.34 |
| `u64` |  128 | 172.17 ± 10.57 | 189.25 ± 10.62 |
| `f32` |   16 |    6.37 ± 0.23 |   30.32 ± 1.13 |
| `f32` |   64 |   35.43 ± 1.01 |  107.51 ± 3.06 |
| `f32` |  128 |   83.83 ± 1.69 |  183.73 ± 7.09 |

**SVE2 against Highway VQSort**

- Processor: Cortex-X925
- Measured at commit: `6bae5a0a54af`
- All measurements: [`bench/results/cortex-x925.csv`](bench/results/cortex-x925.csv)

| Type  | Size |  sortnet-mlir | Highway VQSort |
| ----- | ---: | ------------: | -------------: |
| `u32` |   16 |   7.08 ± 0.01 |   11.24 ± 0.14 |
| `u32` |   64 |  28.92 ± 0.04 |   37.71 ± 0.13 |
| `u32` |  128 |  69.73 ± 0.14 |  243.00 ± 2.63 |
| `u64` |   16 |   6.96 ± 0.04 |   11.00 ± 0.13 |
| `u64` |   64 |  43.13 ± 0.11 |  317.53 ± 5.01 |
| `u64` |  128 | 124.48 ± 0.18 |  755.42 ± 2.79 |
| `f32` |   16 |   9.45 ± 0.01 |   14.19 ± 0.09 |
| `f32` |   64 |  34.67 ± 0.04 |   45.32 ± 0.39 |
| `f32` |  128 |  77.23 ± 0.12 |  268.51 ± 2.60 |

<!-- End of the text that cargo xtask bench writes. -->

On the Intel Xeon w5-2455X, the drop-in sort takes less time than both other
sorts in all 13 rows. Against x86-simd-sort, the drop-in sort takes 2 % less time
on 128 random `u64` values and 3 % less time on 128 nearly sorted `u32` values, both
within the standard deviation. In the other 11 rows, the drop-in sort takes at least
6 % less time than x86-simd-sort.

On the Arm Cortex-X925, the drop-in sort takes less time than both other sorts
in all 13 rows. The drop-in sort runs the SVE2 listings there, and the SVE2
listings of 32-bit keys hold the NEON code. No table times the AVX2 or SSE4.2
code of the drop-in sort: the drop-in sort runs the highest CPU feature set
that the processor offers, and has no option to run a lower one.

In every row of both tables of the focus set, the sortnet-mlir function takes
less time than the library sort. The results files also hold the latency mode,
which sorts one array again and again, so that each sort waits for the previous
sort. In that mode, VQSort takes less time for 16 `u32` values (13.62 ± 0.04 ns
against 14.60 ± 0.01 ns) and for 16 `f32` values (15.20 ± 0.23 ns against
17.87 ± 0.03 ns). For `u32` and `f32`, the SVE2 functions run the NEON code,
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
| Every network file                | Every state of 0s and 1s that the network can reach, which proves each network                  |
| Every generated function          | Returns what Rust's sort returns for every input of 0s and 1s up to 16 values, for edge values such as NaN, and for random values |
| Every generated merge             | Returns the merged values for every pair of sorted halves of 0s and 1s, which covers every input |
| Every CPU listing                 | The proof runs the assembly text with names in place of the values, rebuilds the network of the compares, and proves the network. The proof covers every input, every access to memory, and the pairs of the key-value sorts (`docs/design.md`, D30) |
| The drop-in sort                  | Every element type, ascending and descending order, and every length from 0 to 1,100. Reserved pages and guard values on both sides of the slice show any access outside the slice |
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
| [proofs/README.md](proofs/README.md)                         | The Lean proofs of the x86 listings of integer keys         |
| `docs/research-*.md`                                         | Studies: long arrays, key-value sorts, top-k, CUDA mappings |

## License

Licensed under the MIT license ([LICENSE-MIT](LICENSE-MIT)). The files under
`third_party/` remain under the licenses of the original projects.
