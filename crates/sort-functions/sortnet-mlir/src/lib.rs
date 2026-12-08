//! Sorts small arrays with sorting networks. Each network is written once in
//! the MLIR dialect `sortnet`, lowered to MLIR's portable `vector` dialect, and
//! compiled by LLVM for a target. The listings of that pipeline live in the crate
//! of their CPU feature set (design decisions D6 and D23), and this crate holds the
//! drop-in sort and re-exports every capability token and `Aligned` of those
//! crates, so that a program depends on one crate (design decision D20).
//!
//! A capability token, such as [`Avx512`], proves that the processor has a
//! feature set, and only the token offers that feature set's sort functions
//! (`docs/design-rules.md` rule 10). The portable code and a function that picks
//! the best feature set are not written yet. On Arm, the choice between the SVE2 and
//! the NEON listing of each function is still open.
//!
//! [`sort`] and [`sort_unstable`] are the drop-in sort of design decision D21:
//! they take a slice of any length and return exactly what Rust's own unstable
//! sort returns. A slice of two values or more goes to the generated AVX-512
//! sort of the smallest generated size that holds it. Eight types also have a
//! long-list sort, which splits a slice with AVX-512 compress stores and finishes
//! its parts with the generated sorts. It takes `u64`, `i64` and `f64` slices of
//! 257 values or more, and `u32`, `i32`, `f32`, `u16` and `i16` slices longer
//! than the largest generated size. The two types of 8 bits are counted instead:
//! a histogram of their 256 values, and one run of equal values per value the
//! slice holds. That needs no CPU feature. Every other case goes to Rust's sort.
//! The picker that would
//! also use the generated AVX2 and SSE4.2 code is not
//! written yet.
//!
//! [`sort_kv`] and [`sort_kv_unstable`] are the same sort for keys with a value
//! beside each of them: they take the two slices of one pair of slices and sort
//! them together, so that every key keeps the value that entered beside it. A
//! pair of two pairs or more goes to the generated masked key-value sort of the
//! smallest generated size that holds it. A pair above the largest size of that
//! family goes to the long-list sort, which splits it with AVX-512 compress stores
//! and finishes its parts with the generated key-value sorts. Every other case
//! goes to Rust's sort of the pairs.
//!
//! The x86 sort functions exist on x86-64 Windows and Linux, and the Arm ones on
//! AArch64 Linux. On Apple targets the tokens of the family exist but offer no
//! sort function, and on another processor only the drop-in sort is here: no
//! feature set crate of another instruction set is part of the build.
//!
//! # The package, and what it leaves out
//!
//! A package holds the drop-in sorts of the first release and nothing else: the masked
//! listing of every size the run built, of every element type AVX-512 builds, in both
//! orders, and the masked key-value listing of every size of the six pairs that
//! [`sort_kv`] covers. It leaves out every fixed-size sort function, every function
//! that sorts many arrays in one call, every top-k selection, every merge, and every
//! listing of a type the feature set does not build. The bindings name no method whose
//! listing the package does not carry, so a call to one is a compile error rather than
//! a link error (design decision D25).
//!
//! No other CPU feature set runs a listing the drop-in sort calls, so the package
//! carries no crate of the other feature sets, and [`Avx512`] is the only capability
//! token it re-exports. A build of this repository holds the token of every feature set
//! of its own instruction set, because there every feature-set crate is part of the
//! build.
//!
//! Everything a package leaves out is one run of the generator away. Install the
//! LLVM and MLIR toolchain that `docs/development.md` of the repository describes.
//! Check the repository out at the commit of this crate's version, run
//! `cargo xtask gen`, and depend on the crates of that checkout by path. The
//! build script of each crate reads the `generated/` folder beside the
//! checkout, so the listings and the bindings come from that one run. For an
//! Arm target, copy that folder to the machine that builds for AArch64 Linux
//! and put it at the root of the checkout there. A program checks that a method
//! has arrived by naming it, as in `cpu.sort_u32_8_asc(&mut values)`, which the
//! packaged files do not offer. The crate's `README.md` gives the same steps
//! one by one.

mod counting;
mod dropin;
mod kvdropin;
#[cfg(sortnet_asm_x86)]
mod ordered;
#[cfg(sortnet_asm_x86)]
mod qsort;
#[cfg(test)]
mod shapes;

pub use dropin::{Order, SortElement, sort, sort_unstable};
pub use kvdropin::{KvElement, sort_kv, sort_kv_unstable};
pub use sortnet_mlir_core::Aligned;
// The two 16-bit float types. A program that depends on this crate alone
// needs them to name the arrays of the `f16` and `bf16` sort methods
// (design decision D20).
pub use sortnet_mlir_core::{BF16, F16};

// The token of the one feature set a package of the release carries.
#[cfg(target_arch = "x86_64")]
pub use sortnet_mlir_avx512::Avx512;

// The tokens of the CPU feature sets whose listings no package of the release holds,
// because none of them runs a masked listing that the drop-in sort calls. Their crates
// are no part of a package, so the re-exports are no part of one either: the build
// script of this crate gives the word below to the compiler exactly when the crate
// folder holds the copies a package carries (design decision D25). A build of the
// repository holds every token of its own instruction set.
#[cfg(all(target_arch = "x86_64", not(sortnet_packaged)))]
pub use sortnet_mlir_avx2::Avx2;
#[cfg(all(target_arch = "x86_64", not(sortnet_packaged)))]
pub use sortnet_mlir_avx102::Avx102;
#[cfg(all(target_arch = "x86_64", not(sortnet_packaged)))]
pub use sortnet_mlir_avx512fp16::Avx512Fp16;
#[cfg(all(target_arch = "aarch64", not(sortnet_packaged)))]
pub use sortnet_mlir_neon::Neon;
#[cfg(all(target_arch = "x86_64", not(sortnet_packaged)))]
pub use sortnet_mlir_sse42::Sse42;
#[cfg(all(target_arch = "aarch64", not(sortnet_packaged)))]
pub use sortnet_mlir_sve2::Sve2;
