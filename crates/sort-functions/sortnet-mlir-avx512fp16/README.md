# sortnet-mlir-avx512fp16

The AVX-512 FP16 code of the sorting networks, and the capability token
`Avx512Fp16`, which proves that the processor runs the AVX-512 FP16 code.
`Avx512Fp16` offers one sort method per length and order of the element type
`f16`. For each sort method, `Avx512Fp16` also offers a multi method, which
sorts many arrays in one call. `cargo xtask gen` generates the code ahead of
time in the sortnet-mlir repository, so a build of the crate needs no LLVM
tool.

## Use the crate through `sortnet-mlir`

Depend on `sortnet-mlir`, not on `sortnet-mlir-avx512fp16`. `sortnet-mlir`
re-exports `Avx512Fp16` and `Aligned`, so a program names one crate.

`Avx512Fp16::detect` returns the token when the processor runs 512-bit vectors
and has FP16.

- The feature set holds the `f16` sorts alone. An `f16` sort compares values
  with the hardware instructions `vminph` and `vmaxph`.
- A `bf16` sort needs the AVX10.2 feature set, whose token checks for
  `vminbf16` and `vmaxbf16`.
- The feature set offers no drop-in sort. The drop-in sort of `sortnet-mlir`
  runs the code of the AVX-512 feature set alone.
- Every array starts at a 64-byte boundary, which the wrapper `Aligned`
  ensures.

```rust
use sortnet_mlir::{Aligned, Avx512Fp16, F16};

let mut values = Aligned([
    F16::from_f32(5.0),
    F16::from_f32(3.0),
    F16::from_f32(9.0),
    F16::from_f32(1.0),
]);
if let Some(cpu) = Avx512Fp16::detect() {
    cpu.sort_f16_4_asc(&mut values);
}
```

## License

Licensed under the MIT license (`LICENSE-MIT`).
