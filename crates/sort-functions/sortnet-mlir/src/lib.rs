//! `sortnet_mlir` sorts small arrays with sorting networks. The build writes each
//! network once in the MLIR dialect `sortnet`, lowers the network to MLIR's portable
//! `vector` dialect, and compiles the result with LLVM for one target. The listings
//! of that pipeline live in the crate of one CPU feature set (design decisions D6
//! and D23). A program depends on the `sortnet_mlir` crate alone (design decision D20).
//! The drop-in sorts ask the processor once and pick the CPU feature set.
//!
//! [`sort`] and [`sort_unstable`] are the drop-in sort of design decision D21: both
//! take a slice of any length and return exactly what Rust's own unstable sort
//! returns. A slice of two values or more goes to the generated AVX-512 sort of the
//! size that `llvm-mca` rates the cheapest of the sizes that hold the slice. Eight
//! types also have a long-list sort. The long-list sort splits a slice with AVX-512
//! compress stores and finishes the parts with the generated sorts. The long-list
//! sort takes `u64`, `i64` and `f64` slices of 257 values or more, and `u32`, `i32`,
//! `f32`, `u16` and `i16` slices longer than the largest generated size. The two
//! types of 8 bits go to a count instead: a histogram of the 256 values of the type,
//! and one run of equal values per value the slice holds. The counting sort needs no
//! CPU feature. On a processor without AVX-512, a network in registers sorts a slice of at
//! most 8 values. A longer slice goes to the generated sorts of AVX2, SSE4.2, SVE2 or NEON,
//! after splits around pivots where no generated sort holds the
//! slice. Every other case goes to Rust's sort, and so does every length at which Rust's
//! sort is faster.
//!
//! [`sort_kv`] and [`sort_kv_unstable`] sort keys that carry a value beside each
//! key. The two key-value functions take the two slices of one pair of slices and
//! sort the two slices together, so that every key keeps the value that entered
//! beside the key. A pair of two pairs or more goes to the generated masked
//! key-value sort of the smallest generated size that holds the pair. A pair above
//! the largest size of that family goes to the long-list
//! sort, which splits the pair with AVX-512 compress stores and finishes the parts
//! with the generated key-value sorts. On a processor without AVX-512, the pairs go to
//! the generated key-value sorts of AVX2, SSE4.2, SVE2 or NEON, in parts of at most 64
//! pairs. Every other case goes to Rust's sort of the pairs, and so does every count of
//! pairs at which Rust's sort is faster.
//!
//! The x86 sort functions exist on x86-64 Windows and Linux, and the Arm sort
//! functions exist on AArch64 Linux. On every other target the drop-in sorts run Rust's
//! sort and the counting sort.
//!
//! # What the package leaves out
//!
//! The package on crates.io holds the drop-in sorts, with the listings of AVX-512, AVX2,
//! SSE4.2, NEON and SVE2 that the drop-in sorts call (design decision D25). A checkout of
//! the repository offers more: the fixed-size sort functions, the functions that sort
//! many arrays in one call, the top-k selections and the merges, at seven CPU feature
//! sets.
//!
//! A capability token, such as `Avx512`, proves that the processor has a feature set,
//! and only the token offers the fixed-size functions of the feature set
//! (`docs/design-rules.md` rule 10). No fixed-size function picks a feature set at run
//! time. The tokens are part of a build of the repository, and no part of the package.
//!
//! To use the fixed-size functions, install the LLVM and MLIR toolchain that
//! `docs/development.md` of the repository describes, check the repository out at the
//! commit of the crate version, run `cargo xtask gen`, and depend on the crate of the
//! checkout by path. For an Arm target, copy the folder `generated/` of the checkout to
//! the machine that builds for AArch64 Linux. The `README.md` of the crate gives the
//! steps one by one.

#[cfg(sortnet_padded)]
mod blocks;
mod counting;
mod dropin;
mod kvdropin;
#[cfg(sortnet_asm_x86)]
mod neighbors;
#[cfg(sortnet_padded)]
mod order;
#[cfg(sortnet_padded)]
mod padded;
#[cfg(sortnet_padded)]
mod pairs;
#[cfg(sortnet_asm_x86)]
mod qsort;
#[cfg(any(sortnet_padded, sortnet_asm_x86))]
mod raw;
#[cfg(test)]
mod shapes;
#[cfg(sortnet_padded)]
mod short;
#[cfg(sortnet_padded)]
mod split;

pub use dropin::{Order, SortElement, sort, sort_unstable};
pub use kvdropin::{KvElement, sort_kv, sort_kv_unstable};

// `cargo xtask package` writes one crate, with a copy of the sources of every crate that the drop-in
// sorts need (design decision D20). The copy of a CPU feature set is a module with the name of the
// crate of the feature set, so one path names the crate in the repository and the copy in the package.
// The copies name the core crate, and the crate root stands in for the core crate.
#[cfg(sortnet_packaged)]
extern crate self as sortnet_mlir_core;

/// `copies` declares each copy as a module. The declarations stand in a macro, because `rustfmt`
/// opens the file of every module that stands outside a macro, and a checkout holds no copy.
#[cfg(sortnet_packaged)]
macro_rules! copies {
    ($($build:meta, $name:ident, $path:literal;)+) => {$(
        #[cfg($build)]
        #[allow(dead_code, unreachable_pub)]
        #[path = $path]
        mod $name;
    )+};
}
#[cfg(sortnet_packaged)]
copies! {
    all(), core_copy, "../generated/crates/core/lib.rs";
    target_arch = "x86_64", sortnet_mlir_avx512, "../generated/crates/avx512/lib.rs";
    target_arch = "x86_64", sortnet_mlir_avx2, "../generated/crates/avx2/lib.rs";
    target_arch = "x86_64", sortnet_mlir_sse42, "../generated/crates/sse42/lib.rs";
    target_arch = "aarch64", sortnet_mlir_neon, "../generated/crates/neon/lib.rs";
    target_arch = "aarch64", sortnet_mlir_sve2, "../generated/crates/sve2/lib.rs";
}

// An x86-64 target that assembles no listing, such as an Apple target, has no `drop_in`.
#[cfg(sortnet_asm_x86)]
use sortnet_mlir_avx512::drop_in;

// The names of the fixed-size functions: the capability tokens, the aligned array and the two 16-bit
// float types. The package keeps the names private, because version 0.1.0 offers the drop-in sorts
// alone (design decision D25).
#[cfg(not(sortnet_packaged))]
pub use sortnet_mlir_core::{Aligned, BF16, F16, N64};
#[cfg(all(not(sortnet_packaged), target_arch = "x86_64"))]
pub use {
    sortnet_mlir_avx2::Avx2, sortnet_mlir_avx102::Avx102, sortnet_mlir_avx512::Avx512,
    sortnet_mlir_avx512fp16::Avx512Fp16, sortnet_mlir_sse42::Sse42,
};
#[cfg(all(not(sortnet_packaged), target_arch = "aarch64"))]
pub use {sortnet_mlir_neon::Neon, sortnet_mlir_sve2::Sve2};

#[cfg(sortnet_packaged)]
use core_copy::{Aligned, N64};
#[cfg(all(sortnet_packaged, target_arch = "x86_64"))]
use {sortnet_mlir_avx2::Avx2, sortnet_mlir_avx512::Avx512, sortnet_mlir_sse42::Sse42};
#[cfg(all(sortnet_packaged, target_arch = "aarch64"))]
use {sortnet_mlir_neon::Neon, sortnet_mlir_sve2::Sve2};
