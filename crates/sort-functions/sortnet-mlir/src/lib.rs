//! `sortnet_mlir` sorts small arrays with sorting networks. The build writes each
//! network once in the MLIR dialect `sortnet`, lowers the network to MLIR's portable
//! `vector` dialect, and compiles the result with LLVM for one target. The listings
//! of that pipeline live in the crate of one CPU feature set (design decisions D6
//! and D23). The `sortnet_mlir` crate holds the drop-in sort and re-exports every
//! capability token and `Aligned` of the feature set crates, so that a program
//! depends on one crate (design decision D20).
//!
//! A capability token, such as `Avx512`, proves that the processor has a feature
//! set. Only the token offers the sort functions of that feature set
//! (`docs/design-rules.md` rule 10). No portable code path exists beside the
//! feature set listings, and no function picks the best feature set at run time. On
//! Arm both the SVE2 listing and the NEON listing of each function exist, and no
//! code chooses between the two listings.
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
//! CPU feature. Every other case goes to Rust's sort. No generated AVX2 listing and
//! no generated SSE4.2 listing has a part in the choice.
//!
//! [`sort_kv`] and [`sort_kv_unstable`] sort keys that carry a value beside each
//! key. The two key-value functions take the two slices of one pair of slices and
//! sort the two slices together, so that every key keeps the value that entered
//! beside the key. A pair of two pairs or more goes to the generated masked
//! key-value sort of the smallest generated size that holds the pair. A pair above
//! the largest size of that family goes to the long-list
//! sort, which splits the pair with AVX-512 compress stores and finishes the parts
//! with the generated key-value sorts. Every other case goes to Rust's sort of the
//! pairs.
//!
//! The x86 sort functions exist on x86-64 Windows and Linux, and the Arm sort
//! functions exist on AArch64 Linux. On Apple targets the tokens of the family exist
//! but offer no sort function. On another processor only the drop-in sort is here,
//! because no feature set crate of another instruction set is part of the build.
//!
//! # The package, and what the package leaves out
//!
//! A package holds the drop-in sorts of the first release and nothing else. A package
//! holds the masked listing of every size the run built, of every element type
//! AVX-512 builds, in both orders. A package also holds the masked key-value listing
//! of every size of the six pairs that [`sort_kv`] covers. The package leaves out
//! every fixed-size sort function, every function that sorts many arrays in one call,
//! every top-k selection, every merge, and every listing of a type the feature set
//! does not build. The bindings name no method whose listing the package does not
//! carry, so a call to a missing method is a compile error rather than a link error
//! (design decision D25).
//!
//! No other CPU feature set runs a listing the drop-in sort calls, so the package
//! carries no crate of the other feature sets. `Avx512` is the only capability token
//! the package re-exports. A build of the repository holds the token of every feature
//! set of the build's own instruction set, because there every feature set crate is
//! part of the build.
//!
//! Everything the package leaves out is one run of the generator away. Install the
//! LLVM and MLIR toolchain that `docs/development.md` of the repository describes.
//! Check the repository out at the commit of the crate's version, run
//! `cargo xtask gen`, and depend on the crates of that checkout by path. The
//! build script of each crate reads the `generated/` folder beside the
//! checkout, so the listings and the bindings come from that one run. For an
//! Arm target, copy that folder to the machine that builds for AArch64 Linux
//! and put the folder at the root of the checkout there. A program checks that a
//! method has arrived by naming the method, as in
//! `cpu.sort_u32_8_asc(&mut values)`, which the packaged files do not offer. The
//! crate's `README.md` gives the steps one by one.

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
// The two 16-bit float types. A program that depends on the `sortnet_mlir` crate
// alone needs the two types to name the arrays of the `f16` and `bf16` sort
// methods (design decision D20).
pub use sortnet_mlir_core::{BF16, F16};

// The token of the single feature set a package of the release carries.
#[cfg(target_arch = "x86_64")]
pub use sortnet_mlir_avx512::Avx512;

// The tokens of the CPU feature sets whose listings no package of the release holds,
// because none of the other feature sets runs a masked listing that the drop-in sort
// calls. The crates of the other feature sets are no part of a package, so the
// re-exports are no part of a package either: the build script of the crate gives
// `sortnet_packaged` to the compiler exactly when the crate folder holds the copies a
// package carries (design decision D25). A build of the repository holds every token
// of the build's own instruction set.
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
