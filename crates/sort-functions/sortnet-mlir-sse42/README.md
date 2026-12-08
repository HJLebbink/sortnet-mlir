# sortnet-mlir-sse42

The SSE4.2 code of the sorting networks, and the capability token `Sse42`,
which proves that the processor runs the SSE4.2 code. `Sse42` offers one sort
method per element type, length and order. For each sort method, `Sse42` also
offers a multi method, which sorts many arrays in one call. `cargo xtask gen`
generates the code ahead of time in the sortnet-mlir repository, so a build of
the crate needs no LLVM tool.

## Use the crate through `sortnet-mlir`

Depend on `sortnet-mlir`, not on `sortnet-mlir-sse42`. `sortnet-mlir`
re-exports `Sse42` and `Aligned`, so a program names one crate.

`Sse42::detect` returns the token when the processor has the `x86-64-v2`
feature set: SSE3, SSSE3, SSE4.1, SSE4.2, POPCNT and CMPXCHG16B. The SSE4.2
code uses the extensions of `x86-64-v2` and no other extension. Every array
starts at a 64-byte boundary, which the wrapper `Aligned` ensures.

```rust
use sortnet_mlir::{Aligned, Sse42};

let mut values = Aligned([5u32, 3, 9, 1, 7, 2, 8, 6, 4, 0, 15, 11, 13, 12, 10, 14]);
if let Some(cpu) = Sse42::detect() {
    cpu.sort_u32_16_asc(&mut values);
}
```

## License

Licensed under the MIT license (`LICENSE-MIT`).
