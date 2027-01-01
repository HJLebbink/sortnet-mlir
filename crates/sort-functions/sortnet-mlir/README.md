# sortnet-mlir

[![crates.io](https://img.shields.io/crates/v/sortnet-mlir.svg)](https://crates.io/crates/sortnet-mlir)
[![Documentation](https://img.shields.io/docsrs/sortnet-mlir)](https://docs.rs/sortnet-mlir)
[![Tests](https://github.com/HJLebbink/sortnet-mlir/actions/workflows/test.yml/badge.svg?branch=master)](https://github.com/HJLebbink/sortnet-mlir/actions/workflows/test.yml)

**A faster `sort_unstable` for slices of integers and floats.**

`sort_unstable` of sortnet-mlir sorts a slice of any length in place, and returns what
Rust's `sort_unstable` returns. A second function sorts keys, and moves a value with
each key.

- **Fast on short and on long slices.** From 16 to 1,000,000 random values, the crate
  takes 66 to 93 % less time than Rust's sort on an Intel Xeon w5-2455X, and 30 to
  89 % less time on an Arm Cortex-X925. [Speed](#speed) has the tables.
- **One program for every processor.** The crate asks the processor at run time, and
  runs AVX-512, AVX2, SSE4.2, SVE2 or NEON code. A program sets no feature and no
  compiler flag.
- **Ready to build.** The crate holds the sort functions as assembly code, and depends
  on no other crate. A build needs no LLVM and no code generator.
- **Proved.** A test proves for every assembly function of the crate that the function
  gives the right answer for every input. [Correctness](#correctness) says more.

## Usage

```sh
cargo add sortnet-mlir
```

Sort a slice:

```rust
use sortnet_mlir::{sort_unstable, sort_unstable_with_order, Order};

let mut values = [5u32, 3, 9, 1, 7, 2, 8, 6];
sort_unstable(&mut values);
assert_eq!(values, [1, 2, 3, 5, 6, 7, 8, 9]);

sort_unstable_with_order(&mut values, Order::Descending);
assert_eq!(values, [9, 8, 7, 6, 5, 3, 2, 1]);
```

Sort keys with a value beside each key. The keys stand in one slice, and the values in
a second slice:

```rust
use sortnet_mlir::sort_kv_unstable;

let mut prices = [2.5f32, -1.0, 7.0];
let mut ids = [10u64, 11, 12];
sort_kv_unstable(&mut prices, &mut ids);
assert_eq!(prices, [-1.0, 2.5, 7.0]);
assert_eq!(ids, [11, 10, 12]);
```

Values that start as 0, 1, 2 and so on end as the positions of the sorted keys, which
is an argsort:

```rust
use sortnet_mlir::{sort_kv_unstable_with_order, Order};

let mut scores = [30u32, 90, 60];
let mut positions = [0usize, 1, 2];
sort_kv_unstable_with_order(&mut scores, &mut positions, Order::Descending);
assert_eq!(positions, [1, 2, 0]);
```

[docs.rs](https://docs.rs/sortnet-mlir) describes the four functions.

## Types

| Functions                                         | Types                                                                                                |
| ------------------------------------------------- | ---------------------------------------------------------------------------------------------------- |
| `sort_unstable`, `sort_unstable_with_order`       | `u8`, `u16`, `u32`, `u64`, `usize`, `i8`, `i16`, `i32`, `i64`, `isize`, `f32` and `f64`              |
| `sort_kv_unstable`, `sort_kv_unstable_with_order` | Keys: `u32`, `u64`, `usize`, `i32`, `i64`, `isize`, `f32` and `f64`                                  |
|                                                   | Values beside every type of key: `u32`, `u64`, `usize`, `i32`, `i64` and `isize`                     |

A later version can add types. Every program that compiles with one version still
compiles then.

The crate sorts no `u128`, `i128`, `bool`, `char`, strings or structures, takes no
compare function, and has no stable sort. Use the sorts of the Rust standard library
for such a sort.

## What to expect

- **Floats** sort in the order of Rust's `total_cmp`. Every value comes back bit for
  bit, NaN and `-0.0` included.
- **Equal keys.** Pairs with equal keys can come back in any order.
- **Width of the values.** Values of the width of the keys sort in the least time, such as
  `u32` values beside `f32` keys. Beside keys of another width, the values need an extra
  copy.
- **Memory.** `sort_unstable` allocates no memory on the heap. `sort_kv_unstable`
  allocates room for the extra copy above 256 pairs, and for pairs that go to Rust's sort.
- **Worst case.** No input makes the time grow with the square of the length. The crate
  hands a part that stays long after 64 splits to Rust's sort.
- **Slices in order.** From 9 values or pairs on, a slice that stands in the requested
  order needs one read and no sort.
- **Panics.** The sorts of keys with values panic when the two slices differ in length.
- **Safety.** All four functions are safe to call. Inside, the crate uses `unsafe` code to
  call the assembly functions.
- **Requirements.** The crate needs Rust 1.100 or later and the standard library. The
  first release build takes about 15 seconds on an Intel Xeon w5-2455X, because the
  compiler assembles the code of three CPU feature sets. Cargo keeps the result.

## Speed

Each table compares `sort_unstable` of sortnet-mlir with the vectorized sort library of
the processor and with Rust's sort. The libraries are Intel's
[x86-simd-sort](https://github.com/intel/x86-simd-sort) and VQSort of Google's
[Highway](https://github.com/google/highway). Each cell is the mean time of one sort
over 16 processes, followed by the standard deviation. All three sorts get equal slices.
Nearly sorted values are sorted values with one swap of two values for every 64 values.

**Intel Xeon w5-2455X, with AVX-512, at commit `625665cdc20d`**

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
| `u32` |       128 | sorted        |              10.70 ± 0.15 ns |     87.07 ± 3.98 ns |     53.74 ± 16.61 ns |
| `u32` |       128 | nearly sorted |              83.81 ± 0.93 ns |     86.58 ± 2.22 ns |     541.58 ± 3.75 ns |

**Arm Cortex-X925, with SVE2, at commit `625665cdc20d`**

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
| `u32` |       128 | sorted        |               7.87 ± 0.17 ns |     237.49 ± 1.65 ns |      35.91 ± 2.70 ns |
| `u32` |       128 | nearly sorted |              74.30 ± 0.31 ns |     249.67 ± 1.73 ns |     373.98 ± 1.87 ns |

[bench/README.md](https://github.com/HJLebbink/sortnet-mlir/blob/master/bench/README.md)
in the repository describes the method.

### Where another sort takes less time

A wider run at commit `625665cdc20d` timed the sorts with and without values, at 34 lengths
from 2 to 1,000,000, on six shapes of input. The table counts the cases in which
sortnet-mlir takes over 5 % more time than the faster of Rust's sort and the sort
library:

| Processor           | Feature set | Sort library   | Timed cases | Slower cases |
| ------------------- | ----------- | -------------- | ----------: | -----------: |
| Intel Xeon w5-2455X | AVX-512     | x86-simd-sort  |       2,448 |            5 |
| Intel Xeon w5-2455X | AVX2        | x86-simd-sort  |       2,448 |           36 |
| Intel Xeon w5-2455X | SSE4.2      | none           |       2,448 |           64 |
| Arm Cortex-X925     | SVE2        | Highway VQSort |       2,448 |           18 |
| Arm Cortex-X925     | NEON        | Highway VQSort |       2,448 |           38 |

On the Arm Cortex-X925, 51 of the 56 slower cases have 10 to 16 values or pairs, and the
faster sort saves at most 15 ns. On the Intel Xeon w5-2455X, four groups hold 82 of the
105 slower cases:

| Input                                                                | Feature set    | Faster sort                  | The faster sort saves |
| -------------------------------------------------------------------- | -------------- | ---------------------------- | --------------------- |
| 10 to 16 values or pairs, nearly in order                            | AVX2 or SSE4.2 | Rust's sort                  | up to 42 %, or 13 ns  |
| More than 32 pairs with 64-bit keys                                  | SSE4.2         | Rust's sort                  | up to 10 %            |
| More than 64 values of 64 bits, reversed or with few distinct values | SSE4.2         | Rust's sort                  | up to 14 %            |
| 128 or more pairs with few distinct keys                             | AVX2           | x86-simd-sort or Rust's sort | up to 18 %            |

## Platforms

| Target                   | Code that runs                                                            |
| ------------------------ | ------------------------------------------------------------------------- |
| x86-64 Windows and Linux | AVX-512, AVX2 or SSE4.2, the best that the processor has                  |
| 64-bit Arm Linux         | SVE2 or NEON, the best that the processor has                             |
| Every other target       | Rust's sort, and a counting sort for a long slice of `u8` or `i8`         |

The crate builds on every target with the standard library, macOS included, so a program
needs no condition for the target. The AVX-512 code needs the features of `x86-64-v4` and
VBMI, the AVX2 code needs `x86-64-v3`, and the SSE4.2 code needs `x86-64-v2`. Rust's sort
also runs on a processor without any of the feature sets, and sorts more than 32 pairs
with 64-bit keys on a processor with SSE4.2 and without AVX2.

## How the crate sorts

A sorting network is a fixed sequence of compare-and-exchange steps. No branch of a network
depends on the data, so the processor guesses no branch wrong, and one vector instruction
runs many steps at once. The length of the slice decides the method:

| Slice                 | Method                                                                 |
| --------------------- | ---------------------------------------------------------------------- |
| Short                 | One sorting network sorts the slice                                    |
| Long                  | The crate splits the slice around pivots, and a network sorts each part |
| Long, of `u8` or `i8` | A counting sort                                                        |

With AVX-512, one network sorts up to 512 values of 8, 16 or 32 bits, or 256 values of 64
bits.

No sorting network is written by hand in assembly code. A small dialect of MLIR, the
compiler framework of the LLVM project, states each network as one operation, and LLVM
compiles the operation for each CPU feature set. The
[repository](https://github.com/HJLebbink/sortnet-mlir) holds the dialect, the generator
and the design decisions. The networks come from
[Bert Dobbelaere's list of sorting networks](https://bertdobbelaere.github.io/sorting_networks_extended.html).

## Correctness

- **Every assembly function is proved.** A test reads the assembly code of each function,
  rebuilds the sorting network from the instructions, and proves that the network sorts
  every input. The proof also covers every access to memory. The proof relies on a model of
  each processor instruction.
- **The x86 functions of integer keys are proved twice.** The
  [second proof](https://github.com/HJLebbink/sortnet-mlir/blob/master/proofs/README.md)
  is written in Lean, a language for programs and proofs. Lean has checked that the
  program behind the second proof accepts no wrong function.
- **The Rust code around the functions is tested against Rust's sort,** for every type, in
  both orders, and at every length from 0 to 1,100. Guard values and reserved pages on both
  sides of the slice show any access outside the slice.

The tests run on x86-64 Windows, x86-64 Linux, 64-bit Arm Linux and macOS.

## More functions in the repository

The crate on crates.io holds the four functions above. The repository also has sorts of
one fixed size, sorts of 16-bit floats, functions that sort many arrays in one call, stable
sorts of a fixed count of pairs, top-k selections and merges. The functions are generated
already, so a program can use the functions without LLVM:

```sh
git clone https://github.com/HJLebbink/sortnet-mlir
cd sortnet-mlir
git checkout v1.0.0    # the tag of the crate version
cargo xtask fetch      # downloads the generated code, with curl and tar
```

```toml
[dependencies]
sortnet-mlir = { path = "../sortnet-mlir/crates/sort-functions/sortnet-mlir" }
```

The [README of the repository](https://github.com/HJLebbink/sortnet-mlir#call-one-generated-function)
shows a call, lists the families of functions, and says how to generate a function that does
not exist yet.

## License

MIT, see
[LICENSE-MIT](https://github.com/HJLebbink/sortnet-mlir/blob/master/LICENSE-MIT).
