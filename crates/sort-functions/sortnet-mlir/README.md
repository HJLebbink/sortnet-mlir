# sortnet-mlir

**A drop-in sort for slices of integers and floats, built from branch-free
sorting networks.**

`sort_unstable` of sortnet-mlir takes a slice of any length and returns what
Rust's `sort_unstable` returns. A short slice goes to a sorting network: a
fixed sequence of compare-and-exchange steps, with no branch that depends on
the data. The crate holds the networks as ready assembly code for five CPU
feature sets: AVX-512, AVX2 and SSE4.2 on x86-64, NEON and SVE2 on 64-bit Arm.
A build of the crate needs no code generator and no LLVM.

On an Intel Xeon w5-2455X, the crate sorts a slice of 16 `u32` values in
9.30 ns. Rust's `sort_unstable` takes 124.28 ns on equal slices.
[Speed](#speed) has the table.

## Installing

```sh
cargo add sortnet-mlir
```

The crate holds the sort functions as ready assembly code. A build needs Rust 1.100
or later and nothing else: no LLVM, no code generator and no other crate. The first
release build of version 1.0.0 takes about 15 seconds on an Intel Xeon w5-2455X,
because the compiler assembles the code of three CPU feature sets. Cargo keeps the
result, so later builds do not repeat the work.

## What the crate offers

| You need                                                                           | The crate has                                                                                 |
| ---------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------- |
| A sort of a slice of any length                                                    | `sort_unstable` and `sort_unstable_with_order`                                                |
| A sort of keys with a value beside each key                                        | `sort_kv_unstable` and `sort_kv_unstable_with_order`                                          |
| A sort of one fixed size, of many arrays in one call, a top-k selection or a merge | Nothing. [The full set of functions](#the-full-set-of-functions) says where the functions are |
| A sort of `u128`, `bool`, `char`, strings or structures                            | Nothing. Use the sorts of the Rust standard library                                           |
| A sort with a compare function, or a stable sort                                   | Nothing. Use the sorts of the Rust standard library                                           |

## Sorting a slice

`sort_unstable` sorts in ascending order, and `sort_unstable_with_order` takes the
order as an argument:

```rust
use sortnet_mlir::{sort_unstable, sort_unstable_with_order, Order};

let mut values = [5u32, 3, 9, 1, 7, 2, 8, 6];
sort_unstable(&mut values);
assert_eq!(values, [1, 2, 3, 5, 6, 7, 8, 9]);

sort_unstable_with_order(&mut values, Order::Descending);
assert_eq!(values, [9, 8, 7, 6, 5, 3, 2, 1]);
```

The element types are `u8`, `u16`, `u32`, `u64`, `usize`, `i8`, `i16`, `i32`, `i64`,
`isize`, `f32` and `f64`. `usize` and `isize` sort with the code of the integer type of
equal width. Floats sort in the order of Rust's `total_cmp`, so every value
comes back bit for bit, NaN and `-0.0` included.

The crate asks the processor once for the CPU feature sets, and runs the code of
the best feature set. The length of the slice decides the method of the sort:

| Slice                   | Method                                                                           |
| ----------------------- | -------------------------------------------------------------------------------- |
| Short                   | The network of a generated size that holds the slice                             |
| Long                    | The sort splits the slice around pivots, and a network sorts each part           |
| Long, of `u8` or `i8`   | A counting sort, which needs no CPU feature                                      |

The longest slice that one network sorts depends on the feature set and the
element type:

| Feature set                 | 8-bit types | 16-bit types | 32-bit types | 64-bit types |
| --------------------------- | ----------: | -----------: | -----------: | -----------: |
| AVX-512                     |         512 |          512 |          512 |          256 |
| AVX2, SSE4.2, NEON and SVE2 |         512 |          512 |          256 |           64 |

Rust's sort takes over on a processor without any of the feature sets. The
result equals the result of Rust's sort in every case.

2 to 8 values are sorted in registers, on every processor. With AVX-512, a longer
short slice is read and written in place. With the other feature sets, a longer short
slice is sorted in place, but for the values that fill no whole register, which go
through an array on the stack. No method touches memory outside the slice. From 5
values on, a slice that stands in the requested order needs one read and no sort. From
21 values on, a slice in the reverse order is read once and reversed.

On most processors, `f64` values sort in the least time where the slice holds no NaN
and no `-0.0`. With a NaN or `-0.0` in the slice, the result still equals the order of
`total_cmp`.

## Sorting keys with values

`sort_kv_unstable` sorts pairs of a key and a value by key. The keys stand in
one slice and the values in a second slice. `sort_kv_unstable_with_order` takes the
order as an argument. Both functions are unstable: pairs with equal keys can come back
in any order.

```rust
use sortnet_mlir::{sort_kv_unstable, sort_kv_unstable_with_order, Order};

// An argsort: the values start as the positions of the keys.
let mut keys = [2.5f32, -1.0, 7.0];
let mut positions = [0usize, 1, 2];
sort_kv_unstable(&mut keys, &mut positions);
assert_eq!(positions, [1, 0, 2]);

let mut keys = [3u64, 1, 4, 2, 5];
let mut values = [30u64, 10, 40, 20, 50];
sort_kv_unstable_with_order(&mut keys, &mut values, Order::Descending);
assert_eq!(keys, [5, 4, 3, 2, 1]);
assert_eq!(values, [50, 40, 30, 20, 10]);
```

The keys are `u32`, `i32`, `f32`, `u64`, `i64`, `f64`, `usize` or `isize`. Every key
type takes `u32`, `i32`, `u64`, `i64`, `usize` and `isize` values. Values of the width
of the keys sort in the least time, because the crate has assembly code for such pairs.
For values of another width, the crate sorts a second array beside the keys, and then
moves the values.

A later version can add a type of values. Every program that compiles with one version
still compiles then.

The two slices must hold equal counts of elements, and the sort panics on
unequal counts. A short count of pairs goes to a sorting network.
A long count splits around pivots:

- with AVX-512, AVX2, NEON and SVE2, for every key type;
- with SSE4.2, for `u32`, `i32` and `f32` keys.

Rust's sort sorts the pairs in every other case.

## Speed

The table compares `sort_unstable` of sortnet-mlir with Rust's `sort_unstable`
on an Intel Xeon w5-2455X, which has AVX-512, at commit `625665cdc20d`. Each
cell is the mean of 16 processes, in nanoseconds per ascending sort, followed by
the standard deviation of the 16 processes. A process sorts many separate slices
of random values, one after the other, and both sorts get equal slices.

| Type  | Length |   sortnet-mlir | Rust `sort_unstable` |
| ----- | -----: | -------------: | -------------------: |
| `u32` |     16 |    9.30 ± 1.62 |        124.28 ± 6.58 |
| `u32` |     64 |   33.13 ± 3.63 |       344.02 ± 47.86 |
| `u32` |    128 |   77.20 ± 3.07 |       768.49 ± 34.08 |
| `u64` |     16 |   14.99 ± 0.94 |        130.09 ± 7.59 |
| `u64` |     64 |   77.08 ± 3.79 |       348.40 ± 44.17 |
| `u64` |    128 | 187.17 ± 10.46 |       757.30 ± 41.61 |
| `f32` |     16 |    9.47 ± 0.30 |        149.07 ± 5.59 |
| `f32` |     64 |   36.53 ± 2.02 |       862.04 ± 48.20 |
| `f32` |    128 |   87.60 ± 1.75 |      1905.29 ± 34.02 |

The repository holds every timed row, the method, and the comparison of the
fixed-size functions with x86-simd-sort and with Highway's VQSort.

### Where another sort takes less time

The drop-in sorts were timed at commit `625665cdc20d`, at 34 lengths from 2 to
1,000,000, on six shapes of input, with and without values beside the keys. The
table counts the cases in which a drop-in sort takes over 5 % more time than
Rust's sort or the vectorized library sort of the processor.

| Processor           | Feature set | Library sort   | Timed cases | Slower cases |
| ------------------- | ----------- | -------------- | ----------: | -----------: |
| Intel Xeon w5-2455X | AVX-512     | x86-simd-sort  |       2,448 |            5 |
| Intel Xeon w5-2455X | AVX2        | x86-simd-sort  |       2,448 |           36 |
| Intel Xeon w5-2455X | SSE4.2      | none           |       2,448 |           64 |
| Arm Cortex-X925     | SVE2        | Highway VQSort |       2,448 |           18 |
| Arm Cortex-X925     | NEON        | Highway VQSort |       2,448 |           38 |

Four groups hold 82 of the 105 slower cases on the Intel Xeon w5-2455X:

| Input                                                                | Feature set    | Faster sort                  | The faster sort saves |
| -------------------------------------------------------------------- | -------------- | ---------------------------- | --------------------- |
| 10 to 16 values or pairs, nearly in order                            | AVX2 or SSE4.2 | Rust's sort                  | up to 42 %, or 13 ns  |
| More than 32 pairs with 64-bit keys                                  | SSE4.2         | Rust's sort                  | up to 10 %            |
| More than 64 values of 64 bits, reversed or with few distinct values | SSE4.2         | Rust's sort                  | up to 14 %            |
| 128 or more pairs with few distinct keys                             | AVX2           | x86-simd-sort or Rust's sort | up to 18 %            |

A generated function does equal work on every input, and Rust's sort moves the one
value that stands out of order. With SSE4.2, the crate hands more than 32 pairs with
64-bit keys to Rust's sort, so the difference is the time of the checks before the
call. On the Arm Cortex-X925, 51 of the 56 slower cases have 10 to 16 values or
pairs, and VQSort or Rust's sort saves at most 15 ns there.

## Platforms

| Target                   | Generated code                                                |
| ------------------------ | ------------------------------------------------------------- |
| x86-64 Windows and Linux | AVX-512, AVX2 or SSE4.2, the best that the processor has      |
| 64-bit Arm Linux         | SVE2 or NEON, the best that the processor has                 |
| Every other target       | None: Rust's sort, and the counting sort for a long slice of `u8` or `i8` |

A program names the crate once, for every target, and sets no feature and no
compiler flag. The crate checks the processor at run time, so one binary runs
on every processor of the target. The compiler builds the code of the target
alone, and the linker keeps the functions that the program can reach.

| Feature set | Needs                                |
| ----------- | ------------------------------------ |
| AVX-512     | The `x86-64-v4` features and VBMI    |
| AVX2        | The `x86-64-v3` features             |
| SSE4.2      | The `x86-64-v2` features             |
| SVE2        | SVE2                                 |
| NEON        | Every 64-bit Arm processor has NEON  |

## The full set of functions

The crate on crates.io holds the four sort functions and the code that the four
functions run. The repository of sortnet-mlir has more functions, already generated:

- sorts of one fixed size, for every element type of the crate but `usize` and `isize`,
  and for `f16` and `bf16`;
- functions that sort many arrays in one call;
- key-value sorts of one fixed size, also with the order of equal keys kept;
- top-k selections and merges of two sorted arrays;
- the code of two more CPU feature sets, AVX-512 FP16 and AVX10.2, which sort
  16-bit floats.

To use the functions, take the crate from a clone of the repository. The steps need
Rust, `git`, `curl` and `tar`, and no LLVM:

1. Clone the repository, and check out the tag of the crate version, such as `v1.0.0`:

   ```sh
   git clone https://github.com/HJLebbink/sortnet-mlir
   cd sortnet-mlir
   git checkout v1.0.0
   ```

2. Run `cargo xtask fetch`. The command downloads the generated code and the Rust
   bindings of every function.
3. Depend on the crate in the clone by path:

   ```toml
   [dependencies]
   sortnet-mlir = { path = "../sortnet-mlir/crates/sort-functions/sortnet-mlir" }
   ```

A capability token proves that the processor has a feature set, and offers the
functions of the feature set as methods. A function of one fixed size takes an array
that starts at a 64-byte boundary, which the wrapper `Aligned` ensures:

```rust
use sortnet_mlir::{Aligned, Avx512};

let mut values = Aligned([5u32, 3, 9, 1, 7, 2, 8, 6, 4, 0, 15, 11, 13, 12, 10, 14]);
if let Some(cpu) = Avx512::detect() {
    cpu.sort_u32_16_asc(&mut values);
}
```

The tokens are `Avx512`, `Avx512Fp16`, `Avx102`, `Avx2` and `Sse42` on x86-64, and
`Neon` and `Sve2` on 64-bit Arm. In the clone, `cargo doc -p sortnet-mlir-avx512
--open` lists every function of one feature set.

A function that the repository does not have, such as a sort of 14 values, needs the
generator and the LLVM toolchain. The section "What the generator can add" of the
README of the repository gives the steps.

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
