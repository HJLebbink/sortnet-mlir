# sortnet-mlir-avx102

The AVX10.2 code of the sorting networks, and the capability token `Avx102`,
which proves that the processor runs the AVX10.2 code. `Avx102` offers one sort
method per length and order of the element type `bf16`. For each sort method,
`Avx102` also offers a multi method, which sorts many arrays in one call.
`cargo xtask gen` generates the code ahead of time in the sortnet-mlir
repository, so a build of the crate needs no LLVM tool.

## Use the crate through `sortnet-mlir`

Depend on `sortnet-mlir`, not on `sortnet-mlir-avx102`. `sortnet-mlir`
re-exports `Avx102` and `Aligned`, so a program names one crate.

`Avx102::detect` returns the token when the processor follows the AVX10
specification at version 2 or later and runs 512-bit vectors. Version 2 of the
specification adds the instructions `vminbf16` and `vmaxbf16`. A `bf16` sort of
the AVX10.2 feature set compares values with `vminbf16` and `vmaxbf16`. The
feature sets without the two instructions sort `bf16` values through an integer
key. Every array starts at a 64-byte boundary, which the wrapper `Aligned`
ensures.

```rust
use sortnet_mlir::{Aligned, Avx102, BF16};

let mut values = Aligned([
    BF16::from_f32(5.0),
    BF16::from_f32(3.0),
    BF16::from_f32(9.0),
    BF16::from_f32(1.0),
]);
if let Some(cpu) = Avx102::detect() {
    cpu.sort_bf16_4_asc(&mut values);
}
```

## License

Licensed under the MIT license (`LICENSE-MIT`).
