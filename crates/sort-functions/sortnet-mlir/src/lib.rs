//! A faster `sort_unstable` for slices of integers and floats, and a sort of keys with values.
//!
//! [`sort_unstable`] sorts a slice of any length in place, and returns what Rust's `sort_unstable`
//! returns. [`sort_kv_unstable`] sorts keys, and moves a value with each key. A second form of each
//! function takes the [`Order`]: [`sort_unstable_with_order`] and [`sort_kv_unstable_with_order`].
//!
//! The crate holds the sort functions as assembly code for AVX-512, AVX2, SSE4.2, SVE2 and NEON, and
//! picks the best code for the processor at run time. A program sets no feature and no compiler
//! flag.
//!
//! # Examples
//!
//! ```
//! use sortnet_mlir::{Order, sort_kv_unstable, sort_unstable, sort_unstable_with_order};
//!
//! let mut values = [5u32, 3, 9, 1, 7, 2, 8, 6];
//! sort_unstable(&mut values);
//! assert_eq!(values, [1, 2, 3, 5, 6, 7, 8, 9]);
//!
//! sort_unstable_with_order(&mut values, Order::Descending);
//! assert_eq!(values, [9, 8, 7, 6, 5, 3, 2, 1]);
//!
//! // An argsort: the values start as the positions of the keys.
//! let mut keys = [2.5f32, -1.0, 7.0];
//! let mut positions = [0usize, 1, 2];
//! sort_kv_unstable(&mut keys, &mut positions);
//! assert_eq!(positions, [1, 0, 2]);
//! ```
//!
//! # Types
//!
//! | Functions                                             | Types                                                                            |
//! | ----------------------------------------------------- | -------------------------------------------------------------------------------- |
//! | [`sort_unstable`], [`sort_unstable_with_order`]       | `u8` to `u64`, `i8` to `i64`, `usize`, `isize`, `f32` and `f64`                  |
//! | [`sort_kv_unstable`], [`sort_kv_unstable_with_order`] | Keys: `u32`, `u64`, `usize`, `i32`, `i64`, `isize`, `f32` and `f64`              |
//! |                                                       | Values beside every type of key: `u32`, `u64`, `usize`, `i32`, `i64` and `isize` |
//!
//! Floats sort in the order of [`f64::total_cmp`], so every value comes back bit for bit, NaN and
//! `-0.0` included. No function is stable, and no function takes a compare function.
//!
//! # Platforms
//!
//! The x86 code runs on x86-64 Windows and Linux, and the Arm code on 64-bit Arm Linux. On every
//! other target, macOS included, the functions run Rust's sort, and a counting sort for a long
//! slice of `u8` or `i8`.
//!
//! # Memory and time
//!
//! - [`sort_unstable`] allocates no memory on the heap. [`sort_kv_unstable`] allocates room for a
//!   copy above 256 pairs where the values and the keys have different widths, and for pairs that
//!   go to Rust's sort.
//! - No input makes the time grow with the square of the length.
//! - From 9 values or pairs on, a slice that stands in the requested order needs one read and no
//!   sort.
//!
//! The [README](https://github.com/HJLebbink/sortnet-mlir/blob/master/crates/sort-functions/sortnet-mlir/README.md)
//! has the measured times against Rust's sort and two vectorized sort libraries, names the inputs
//! on which another sort takes less time, and says how the assembly code is proved.
//!
//! # More functions in the repository
//!
//! The [repository](https://github.com/HJLebbink/sortnet-mlir) also has sorts of one fixed size,
//! functions that sort many arrays in one call, top-k selections and merges. The package on
//! crates.io leaves the functions out.

// The package leaves out the listings that no drop-in sort calls (design decision D25). A build of
// the repository has every listing, and offers the functions of one fixed size through capability
// tokens, such as `Avx512` (`docs/design-rules.md` rule 10).

/// The tests of the documentation also run the examples of `README.md`.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;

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
/// The steps of `raw.rs` that a target without listings needs.
#[cfg(not(any(sortnet_padded, sortnet_asm_x86)))]
mod raw {
    pub(crate) mod view;
}
#[cfg(test)]
mod shapes;
#[cfg(sortnet_padded)]
mod short;
#[cfg(sortnet_padded)]
mod split;

pub use dropin::{Order, SortElement, sort_unstable, sort_unstable_with_order};
pub use kvdropin::{KvElement, sort_kv_unstable, sort_kv_unstable_with_order};

// The tests and the benchmark programs of the repository read the routes of a pair of types.
#[cfg(not(sortnet_packaged))]
#[doc(hidden)]
pub use kvdropin::KvKey;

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
// float types. The package keeps the names private, because version 1.0.0 offers the drop-in sorts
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
