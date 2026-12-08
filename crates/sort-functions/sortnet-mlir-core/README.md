# sortnet-mlir-core

The shared types of the `sortnet-mlir` family:

- `Aligned`, the wrapper that starts an array at a 64-byte boundary;
- `F16` and `BF16`, the two 16-bit float types.

The fixed-size sort methods of a CPU feature set take an array wrapped in
`Aligned`, because the generated code of a fixed-size sort moves the array with
aligned moves. The drop-in sorts of `sortnet-mlir` need no wrapper: the
generated code of a drop-in sort reads the slice of the caller under a mask.

## Use the crate through `sortnet-mlir`

Depend on `sortnet-mlir`, not on `sortnet-mlir-core`. `sortnet-mlir` re-exports
the three types, the capability token of the CPU feature set that the drop-in
sorts run, and the sort functions, so a program names one crate.
`sortnet-mlir-core` holds no generated code, no token and no sort function.

```rust
use sortnet_mlir::sort_unstable;

let mut values = [5u32, 3, 9, 1, 7, 2, 8, 6];
sort_unstable(&mut values);
assert_eq!(values, [1, 2, 3, 5, 6, 7, 8, 9]);
```

## License

Licensed under the MIT license (`LICENSE-MIT`).
