# sortnet-mlir-sve2

The SVE2 code of the sorting networks, and the capability token `Sve2`, which
proves that the processor runs the SVE2 code. `Sve2` offers one sort method per
element type, length and order. For each sort method, `Sve2` also offers a
multi method, which sorts many arrays in one call. `cargo xtask gen` generates
the code ahead of time in the sortnet-mlir repository, so a build of the crate
needs no LLVM tool.

## Use the crate through `sortnet-mlir`

Depend on `sortnet-mlir`, not on `sortnet-mlir-sve2`. `sortnet-mlir` re-exports
`Sve2` and `Aligned`, so a program names one crate.

`Sve2::detect` returns the token when the processor has SVE2, at any vector
length. The SVE2 code runs on AArch64 Linux. Every array starts at a 64-byte
boundary, which the wrapper `Aligned` ensures.

## The methods that run NEON code

`cargo xtask gen` keeps the SVE2 code of a sort only where `llvm-mca` models
the SVE2 code with fewer cycles per call than the NEON code of the sort. At 8,
16 and 32 bits the SVE2 code and the NEON code are equal. A method of a sort
without SVE2 code runs the NEON code of the sort, and the crate assembles the
NEON code as part of the crate. SVE2 is an Armv9 feature, and Armv9 includes
Advanced SIMD, so the token proves enough for either code. The crate therefore
needs no other feature set crate.

```rust
use sortnet_mlir::{Aligned, Sve2};

let mut values = Aligned([5u64, 3, 9, 1, 7, 2, 8, 6, 4, 0, 15, 11, 13, 12, 10, 14]);
if let Some(cpu) = Sve2::detect() {
    cpu.sort_u64_16_asc(&mut values);
}
```

## License

Licensed under the MIT license (`LICENSE-MIT`).
