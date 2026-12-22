# x86-simd-sort (vendored)

Intel's x86-simd-sort sorts arrays with AVX-512 and AVX2. The benchmark
(`crates/tools/sortnet-bench`) compares this project's sort functions with it (design
decision D9). Only the benchmark uses it; the `sortnet` crate does not.

| Fact | Value |
| --- | --- |
| Upstream | https://github.com/intel/x86-simd-sort |
| Commit | `7521047beb89928cf7a1b56fec55be584c9b0916`, 2026-11-05 |
| Copied | `src/`, without its `README.md`, and `LICENSE.md` |
| License | BSD 3-Clause, in `LICENSE.md` |

The files are unchanged. To update, copy `src/` and `LICENSE.md` from a newer
commit, update the table above, and rerun `cargo xtask bench`.
