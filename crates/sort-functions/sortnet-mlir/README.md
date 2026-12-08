# sortnet-mlir

**A drop-in sort for slices of integers and floats, built from branch-free
sorting networks.**

`sort_unstable` of sortnet-mlir takes a slice of any length and returns what
Rust's `sort_unstable` returns. A short slice goes to a sorting network: a
fixed sequence of compare-and-exchange steps, with no branch that depends on
the data. Each network is generated ahead of time as AVX-512 code, so a build
of the crate needs no code generator and no LLVM.

On an Intel Xeon w5-2455X, the crate sorts a slice of 16 `u32` values in
6.30 ns. Rust's `sort_unstable` takes 124.52 ns on equal slices.
[Speed](#speed) has the table.

## Installing

A program that uses a published release adds the crate with
`cargo add sortnet-mlir`. A program that uses a checkout of the sortnet-mlir
repository depends on the crate by path, after one run of the generator
([The full set of functions](#the-full-set-of-functions)).

## Sorting a slice

`sort_unstable` sorts in ascending order, and `sort` takes the order as an
argument:

```rust
use sortnet_mlir::{sort, sort_unstable, Order};

let mut values = [5u32, 3, 9, 1, 7, 2, 8, 6];
sort_unstable(&mut values);
assert_eq!(values, [1, 2, 3, 5, 6, 7, 8, 9]);

sort(&mut values, Order::Descending);
assert_eq!(values, [9, 8, 7, 6, 5, 3, 2, 1]);
```

The element types are `u8`, `u16`, `u32`, `u64`, `i8`, `i16`, `i32`, `i64`,
`f32` and `f64`. Floats sort in the order of Rust's `total_cmp`, so every value
comes back bit for bit, NaN and `-0.0` included.

The length of the slice and the processor decide the method of the sort:

| Slice                                       | Method                                                                                  |
| ------------------------------------------- | --------------------------------------------------------------------------------------- |
| 2 to 512 values (2 to 256 for 64-bit types) | The generated network of the smallest generated size that holds the slice               |
| Longer, of a 16-bit, 32-bit or 64-bit type  | The long-list sort splits the slice around pivots, and a network sorts each part        |
| Longer, of `u8` or `i8`                     | A counting sort, which needs no CPU feature                                             |
| Any length, on a processor without AVX-512  | Rust's sort, or the counting sort for a long slice of `u8` or `i8`                      |

The long-list sort splits with the compress stores of AVX-512, which write the
values below a pivot to one side and the remaining values to the other side.

A network reads and writes the slice with masked loads and stores. The sort
therefore works in place, copies nothing into an aligned buffer, and touches no
memory outside the slice.

## Sorting keys with values

`sort_kv_unstable` sorts pairs of a key and a value by key. The keys stand in
one slice and the values in a second slice. `sort_kv` takes the order as an
argument. Pairs with equal keys can come back in any order.

```rust
use sortnet_mlir::{sort_kv, sort_kv_unstable, Order};

// An argsort: the values start as the positions of the keys.
let mut keys = [2.5f32, -1.0, 7.0];
let mut positions = [0u32, 1, 2];
sort_kv_unstable(&mut keys, &mut positions);
assert_eq!(positions, [1, 0, 2]);

let mut keys = [3u64, 1, 4, 2, 5];
let mut values = [30u64, 10, 40, 20, 50];
sort_kv(&mut keys, &mut values, Order::Descending);
assert_eq!(keys, [5, 4, 3, 2, 1]);
assert_eq!(values, [50, 40, 30, 20, 10]);
```

| Keys                | Values |
| ------------------- | ------ |
| `u32`, `i32`, `f32` | `u32`  |
| `u64`, `i64`, `f64` | `u64`  |

The two slices must hold equal counts of elements, and the sort panics on
unequal counts. A short count of pairs goes to a generated key-value network,
and a long count goes to the long-list sort. On a processor without AVX-512,
Rust's sort sorts the pairs.

## Speed

The table compares `sort_unstable` of sortnet-mlir with Rust's `sort_unstable`
on an Intel Xeon w5-2455X, which has AVX-512. Each cell is the mean of five
timed blocks, in nanoseconds per ascending sort, followed by the standard
deviation of the five blocks. A block sorts many separate slices of random
values, one after the other, and both sorts get equal slices.

| Type  | Length |  sortnet-mlir | Rust `sort_unstable` |
| ----- | -----: | ------------: | -------------------: |
| `u32` |     16 |   6.30 ± 0.25 |        124.52 ± 0.60 |
| `u32` |     64 |  32.97 ± 0.57 |        362.44 ± 3.43 |
| `u32` |    128 |  75.20 ± 0.07 |       808.87 ± 11.29 |
| `u64` |     16 |  13.81 ± 0.01 |        132.24 ± 2.37 |
| `u64` |     64 |  74.67 ± 0.05 |        348.75 ± 8.41 |
| `u64` |    128 | 185.16 ± 4.91 |       820.31 ± 17.62 |
| `f32` |     16 |   6.90 ± 0.15 |        154.36 ± 1.09 |
| `f32` |     64 |  36.90 ± 1.08 |        744.57 ± 8.11 |
| `f32` |    128 |  87.21 ± 0.12 |      1598.09 ± 28.23 |

The repository holds every timed row, the method, and the comparison of the
fixed-size functions with x86-simd-sort and with Highway's VQSort.

## Platforms

| Target             | What the published crate runs                                       |
| ------------------ | ------------------------------------------------------------------- |
| x86-64 Windows     | The generated AVX-512 code, where the processor has AVX-512         |
| x86-64 Linux       | The generated AVX-512 code, where the processor has AVX-512         |
| Every other target | Rust's sort, and the counting sort for a long slice of `u8` or `i8` |

The crate checks the processor at run time, so one binary runs on every x86-64
processor. The AVX-512 code needs the `x86-64-v4` features and VBMI.

## What the package holds

The release consists of three packages:

| Package               | Content                                                      |
| --------------------- | ------------------------------------------------------------ |
| `sortnet-mlir`        | `sort`, `sort_unstable`, `sort_kv`, `sort_kv_unstable`, `Order`, and the method choice |
| `sortnet-mlir-avx512` | The generated AVX-512 code and the `Avx512` capability token |
| `sortnet-mlir-core`   | The `Aligned` wrapper and the two 16-bit float types         |

A program depends on `sortnet-mlir` alone. The packages hold the code that the
sort functions of `sortnet-mlir` run, and nothing else.

## The full set of functions

The generator of the repository writes far more than the packages hold:

- fixed-size sort functions for every element type at every generated size, in
  ascending and in descending order;
- functions that sort many arrays in one call;
- stable key-value sorts, top-k selections and merges of sorted arrays;
- every function of the list for AVX2, SSE4.2, AVX-512 FP16, AVX10.2, NEON and SVE2.

A capability token proves that the processor has a feature set, and offers the
functions of the feature set as methods. A fixed-size function takes an array
that starts at a 64-byte boundary, which the wrapper `Aligned` ensures:

```rust
use sortnet_mlir::{Aligned, Avx512};

let mut values = Aligned([5u32, 3, 9, 1, 7, 2, 8, 6, 4, 0, 15, 11, 13, 12, 10, 14]);
if let Some(cpu) = Avx512::detect() {
    cpu.sort_u32_16_asc(&mut values);
}
```

The example builds against a checkout of the repository, not against the
published packages. To use the fixed-size functions:

1. Check the repository out at the commit of the crate version that you use.
   The symbol names of the generated code carry the crate version.
2. Install the LLVM and MLIR toolchain that `docs/development.md` of the
   repository describes.
3. Run `cargo xtask gen` in the checkout. The command writes the code and the
   Rust bindings of every function into the folder `generated/`.
4. Depend on the crate of the checkout by path:

   ```toml
   [dependencies]
   sortnet-mlir = { path = "../sortnet-mlir/crates/sort-functions/sortnet-mlir" }
   ```

On AArch64 Linux, the four steps give the NEON and SVE2 functions, behind the
`Neon` and `Sve2` tokens.

## How the code is generated

No network is written in assembly or with intrinsics. A small MLIR dialect,
`sortnet`, states each network as a single operation. A pass of the dialect
translates the operation into the portable `vector` and `arith` dialects of
MLIR, and LLVM compiles the result for each target. A better network or a new
target therefore needs no hand-written code. The repository holds the dialect,
the generator, the tests and the design decisions.

The networks come from
[Bert Dobbelaere's list of sorting networks](https://bertdobbelaere.github.io/sorting_networks_extended.html).

## License

Licensed under the MIT license (`LICENSE-MIT`).
