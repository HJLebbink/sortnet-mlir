# sortnet-mlir-avx2

The AVX2 code of the sorting networks, and the capability token `Avx2`, which
proves that the processor runs the AVX2 code. `Avx2` offers one sort method per
element type, length and order. For each sort method, `Avx2` also offers a
multi method, which sorts many arrays in one call. `cargo xtask gen` generates
the code ahead of time in the sortnet-mlir repository, so a build of the crate
needs no LLVM tool.

## Use the crate through `sortnet-mlir`

Depend on `sortnet-mlir`, not on `sortnet-mlir-avx2`. `sortnet-mlir` re-exports
`Avx2` and `Aligned`, so a program names one crate.

`Avx2::detect` returns the token when the processor has the `x86-64-v3`
feature set: AVX, AVX2, BMI1, BMI2, F16C, FMA, LZCNT and MOVBE, on top of the
SSE4.2 feature set. The AVX2 code uses the extensions of `x86-64-v3` and no
other extension. Every array starts at a 64-byte boundary, which the wrapper
`Aligned` ensures.

```rust
use sortnet_mlir::{Aligned, Avx2};

let mut values = Aligned([5u32, 3, 9, 1, 7, 2, 8, 6, 4, 0, 15, 11, 13, 12, 10, 14]);
if let Some(cpu) = Avx2::detect() {
    cpu.sort_u32_16_asc(&mut values);
}
```

## License

Licensed under the MIT license (`LICENSE-MIT`).
