# sortnet-mlir-neon

The NEON code of the sorting networks, and the capability token `Neon`, which
proves that the processor runs the NEON code. `Neon` offers one sort method per
element type, length and order. For each sort method, `Neon` also offers a
multi method, which sorts many arrays in one call. `cargo xtask gen` generates
the code ahead of time in the sortnet-mlir repository, so a build of the crate
needs no LLVM tool.

## Use the crate through `sortnet-mlir`

Depend on `sortnet-mlir`, not on `sortnet-mlir-neon`. `sortnet-mlir` re-exports
`Neon` and `Aligned`, so a program names one crate.

`Neon::detect` returns the token when the processor is 64-bit Arm with
Advanced SIMD, which every Armv8 CPU has. The NEON code builds for the baseline
of the architecture and uses no extension. The NEON code runs on AArch64 Linux.
Every array starts at a 64-byte boundary, which the wrapper `Aligned` ensures.

```rust
use sortnet_mlir::{Aligned, Neon};

let mut values = Aligned([5u32, 3, 9, 1, 7, 2, 8, 6, 4, 0, 15, 11, 13, 12, 10, 14]);
if let Some(cpu) = Neon::detect() {
    cpu.sort_u32_16_asc(&mut values);
}
```

## License

Licensed under the MIT license (`LICENSE-MIT`).
