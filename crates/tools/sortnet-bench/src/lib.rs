//! The steps the benchmark programs of the crate share. Each program in `src/bin/` and
//! `src/main.rs` calls the modules below from one compiled copy. The two programs that
//! `cargo xtask bench` times stand in the library whole: `cargo xtask bench` builds a program
//! in several layouts, and a layout then costs one link and no compilation.

/// The program `sortnet-bench`, whose `main` calls the module.
#[cfg(feature = "sorts")]
pub mod sorts;

/// The steps of the long tables `longsort`, `kvlongsort` and `kvwindow`.
pub mod longlist;

/// The input shapes of `longsort` and `armvqsort`.
pub mod shape;

/// The program `longsort`, whose `main` calls the module.
#[cfg(any(sortnet_asm_x86, sortnet_asm_arm))]
pub mod longsort;

/// The vector library of the architecture, by one name on every architecture.
pub mod library;

/// The `--filter`, `--repetitions` and `--seed` options of every program.
pub mod args;

/// The two aligned arrays of one key-value row.
pub mod pair;

/// Intel's x86-simd-sort, the fastest known AVX-512 code. The build of the library lives in
/// `build.rs`, which builds the library on x86-64 only.
#[cfg(sortnet_asm_x86)]
#[allow(
    unsafe_code,
    reason = "x86-simd-sort is a C++ library, and a call of the library is unsafe"
)]
pub mod xss;

/// Google Highway's `VQSort`, a vectorized quicksort that the benchmark uses as the Arm
/// baseline. The build of the library lives in `build.rs`, which builds the library on
/// AArch64 Linux and only against the checkout of the library in `third_party/highway`.
#[cfg(all(sortnet_asm_arm, highway_vqsort))]
#[allow(
    unsafe_code,
    reason = "Google Highway is a C++ library, and a call of the library is unsafe"
)]
pub mod vqsort;
