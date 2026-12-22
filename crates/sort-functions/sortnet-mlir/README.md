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

The crate asks the processor once for the CPU feature sets, and runs the code of
the best feature set. The length of the slice decides the method of the sort:

| Slice                   | Method                                                                           |
| ----------------------- | -------------------------------------------------------------------------------- |
| Short                   | The network of a generated size that holds the slice                             |
| Long                    | The sort splits the slice around pivots, and a network sorts each part           |
| Long, of `u8` or `i8`   | A counting sort, which needs no CPU feature                                      |

The longest slice that one network sorts depends on the feature set and the
element type:

| Feature set                | 8-bit types | 16-bit types | 32-bit types | 64-bit types |
| -------------------------- | ----------: | -----------: | -----------: | -----------: |
| AVX-512                    |         512 |          512 |          512 |          256 |
| AVX2, NEON and SVE2        |         512 |          512 |          256 |           64 |
| SSE4.2                     |         512 |          128 |           64 |           64 |

Rust's sort takes over where the timings of the project show that Rust's sort
needs less time: for example, for more than 64 values of `u64` or `i64` with
SSE4.2. The result equals the result of Rust's sort in every case.

With AVX-512, a network reads and writes the slice in place with masked loads
and stores. With the other feature sets, a network sorts 2 to 8 values in
registers. A longer short slice is sorted in place, but for the values that fill no
whole register: those values go through an array on the stack. No method touches
memory outside the slice. A slice of more than 128 bytes that stands in order or in
reverse order needs one read and no sort. With AVX-512, a slice of 65 to 127 bytes in order
needs no sort either.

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
unequal counts. A short count of pairs goes to a sorting network.
A long count splits around pivots:

- with AVX-512, AVX2, NEON and SVE2, for every key type;
- with SSE4.2, for `u32`, `i32` and `f32` keys.

Rust's sort sorts the pairs in every other case.

## Speed

The table compares `sort_unstable` of sortnet-mlir with Rust's `sort_unstable`
on an Intel Xeon w5-2455X, which has AVX-512, at commit `67983fa06698`. Each
cell is the mean of five timed blocks, in nanoseconds per ascending sort,
followed by the standard deviation of the five blocks. A block sorts many
separate slices of random values, one after the other, and both sorts get equal
slices.

| Type  | Length |  sortnet-mlir | Rust `sort_unstable` |
| ----- | -----: | ------------: | -------------------: |
| `u32` |     16 |   7.67 ± 0.15 |        125.35 ± 1.19 |
| `u32` |     64 |  34.22 ± 0.04 |        360.10 ± 4.97 |
| `u32` |    128 |  78.30 ± 1.71 |       820.94 ± 13.81 |
| `u64` |     16 |  14.02 ± 0.13 |        130.01 ± 3.25 |
| `u64` |     64 |  78.56 ± 0.05 |       347.97 ± 15.15 |
| `u64` |    128 | 192.89 ± 0.17 |       812.27 ± 31.80 |
| `f32` |     16 |   7.09 ± 0.04 |        157.31 ± 2.86 |
| `f32` |     64 |  38.83 ± 1.52 |        735.18 ± 7.81 |
| `f32` |    128 |  89.77 ± 0.11 |      1554.34 ± 15.84 |

The repository holds every timed row, the method, and the comparison of the
fixed-size functions with x86-simd-sort and with Highway's VQSort.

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

The package holds the four sort functions and the code that the four functions
run. The generator of the repository writes far more:

- fixed-size sort functions for every element type at every generated size, in
  ascending and in descending order;
- functions that sort many arrays in one call;
- stable key-value sorts, top-k selections and merges of sorted arrays;
- the code of two more CPU feature sets, AVX-512 FP16 and AVX10.2, which sort
  16-bit floats.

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
published package. To use the fixed-size functions:

1. Check the repository out at the commit of the crate version that you use.
   The symbol names of the generated code carry the crate version.
2. Run `cargo xtask fetch` in the checkout. The command downloads the code and
   the Rust bindings of every function into the folder `generated/`. To generate
   the files instead, install the LLVM and MLIR toolchain that
   `docs/development.md` of the repository describes, and run `cargo xtask gen`.
3. Depend on the crate of the checkout by path:

   ```toml
   [dependencies]
   sortnet-mlir = { path = "../sortnet-mlir/crates/sort-functions/sortnet-mlir" }
   ```

On AArch64 Linux, the three steps give the NEON and SVE2 functions, behind the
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
