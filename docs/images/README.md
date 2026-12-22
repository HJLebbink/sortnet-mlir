# Images of the networks

Each image in `docs/images/` shows a network that a generated sort function
applies. The command beside an image writes the image again, so a reader can
check that the image still matches the network. Run every command from the
repository root. The intermediate network file goes to `target/`, and `draw`
needs no LLVM.

## The plain networks

The 8-input network of `data/sort-008.txt`, which the image at the top of
`README.md` shows:

```sh
cargo xtask network draw data/sort-008.txt --lanes 4 --out docs/images/sort-008-lanes4.svg
```

The 16-input network of `data/sort-016.txt`, which `sortnet_sort_i32_16_asc`
applies in one AVX-512 register:

```sh
cargo xtask network draw data/sort-016.txt --lanes 16 --out docs/images/sort-016-lanes16.svg
```

## The matrix networks

| Image                  | Function                                                                                      | Registers × lanes | Commands                                                                                                                                                                       |
| ---------------------- | --------------------------------------------------------------------------------------------- | ----------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `column-sort-4x4.svg`  | `sortnet_sort_i32_16_asc` at SSE4.2                                                           | 4 × 4             | `cargo xtask network matrix data/sort-004.txt --lanes 4 --out target/column-sort-4x4.txt`<br>`cargo xtask network draw target/column-sort-4x4.txt --lanes 4 --out docs/images/column-sort-4x4.svg` |
| `column-sort-2x16.svg` | `sortnet_sort_u32_32_asc`, `sortnet_sort_i32_32_asc` and `sortnet_sort_f32_32_asc` at AVX-512 | 2 × 16            | `cargo xtask network matrix data/sort-002.txt --lanes 16 --out target/column-sort-2x16.txt`<br>`cargo xtask network draw target/column-sort-2x16.txt --lanes 16 --out docs/images/column-sort-2x16.svg` |
| `column-sort-4x16.svg` | `sortnet_sort_u32_64_asc` and `sortnet_sort_f32_64_asc` at AVX-512                            | 4 × 16            | `cargo xtask network matrix data/sort-004.txt --lanes 16 --out target/column-sort-4x16.txt`<br>`cargo xtask network draw target/column-sort-4x16.txt --lanes 16 --out docs/images/column-sort-4x16.svg` |
| `column-sort-8x16.svg` | `sortnet_sort_u32_128_asc` and `sortnet_sort_f32_128_asc` at AVX-512                          | 8 × 16            | `cargo xtask network matrix data/sort-008.txt --lanes 16 --out target/column-sort-8x16.txt`<br>`cargo xtask network draw target/column-sort-8x16.txt --lanes 16 --out docs/images/column-sort-8x16.svg` |
| `column-sort-2x8.svg`  | `sortnet_sort_u64_16_asc` at AVX-512                                                          | 2 × 8             | `cargo xtask network matrix data/sort-002.txt --lanes 8 --out target/column-sort-2x8.txt`<br>`cargo xtask network draw target/column-sort-2x8.txt --lanes 8 --out docs/images/column-sort-2x8.svg` |
| `column-sort-8x8.svg`  | `sortnet_sort_u64_64_asc` at AVX-512                                                          | 8 × 8             | `cargo xtask network matrix data/sort-008.txt --lanes 8 --out target/column-sort-8x8.txt`<br>`cargo xtask network draw target/column-sort-8x8.txt --lanes 8 --out docs/images/column-sort-8x8.svg` |
| `column-sort-16x8.svg` | `sortnet_sort_u64_128_asc` at AVX-512                                                         | 16 × 8            | `cargo xtask network matrix data/sort-016.txt --lanes 8 --out target/column-sort-16x8.txt`<br>`cargo xtask network draw target/column-sort-16x8.txt --lanes 8 --out docs/images/column-sort-16x8.svg` |
