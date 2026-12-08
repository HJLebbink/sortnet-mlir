# sortnet-mlir-avx512

The AVX-512 code of the sorting networks, and the capability token `Avx512`,
which proves that the processor runs the AVX-512 code.

The package holds the code that the drop-in sorts of `sortnet-mlir` run, and
nothing else:

- the sort of every generated size, for each element type that the drop-in
  sort takes, in both orders;
- the key-value sort of every generated size, for each pair of a key type and
  a value type that the key-value drop-in sort takes.

A sort of the package reads and writes the slice of the caller under a mask of
the length of the slice. The slice therefore needs neither the 64-byte
alignment nor a copy. `cargo xtask gen` generates the code ahead of time in
the sortnet-mlir repository, so a build of the crate needs no LLVM tool.

## Use the crate through `sortnet-mlir`

Depend on `sortnet-mlir`, not on `sortnet-mlir-avx512`. `sortnet-mlir`
re-exports `Avx512` and `Aligned`. The drop-in sorts of `sortnet-mlir` pick the
generated size that holds a slice and run the code of the size through the
token, so a program names no size.

```rust
use sortnet_mlir::{sort, sort_unstable, Order};

let mut values = [5u32, 3, 9, 1, 7, 2, 8, 6];
sort_unstable(&mut values);
assert_eq!(values, [1, 2, 3, 5, 6, 7, 8, 9]);

let mut sizes = [5u32, 3, 9, 1, 7, 2, 8, 6];
sort(&mut sizes, Order::Descending);
assert_eq!(sizes, [9, 8, 7, 6, 5, 3, 2, 1]);
```

`Avx512::detect` returns the token when the processor has AVX-512 F, CD, BW,
DQ and VL, plus VBMI. The AVX-512 code uses the six extensions and no other
extension.

The other CPU feature sets of the family are crates of the sortnet-mlir
repository and are not published as packages, because no drop-in sort calls
the code of another feature set.

## License

Licensed under the MIT license (`LICENSE-MIT`).
