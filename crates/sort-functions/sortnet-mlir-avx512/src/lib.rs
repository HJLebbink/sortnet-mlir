//! The AVX-512 listings of the sorting networks, the capability token
//! [`Avx512`] that proves the processor runs the listings, and the sort methods of
//! that token (design decision D6, `docs/design-rules.md` rule 10).
//!
//! A program depends on `sortnet-mlir`, which re-exports [`Avx512`] and
//! `Aligned`, and on no other crate of the family (design decision D20). The
//! crate holds the listings of one CPU feature set, has no dependency but
//! `sortnet-mlir-core`, and the build of the crate runs no LLVM tool: `cargo xtask
//! gen` writes the listings into `generated/` ahead of time.
//!
//! The package of the release carries a copy of the sources of the crate. The drop-in
//! sorts call the masked listings of AVX-512 alone, so the package holds no aligned
//! AVX-512 listing (design decisions D21 and D25).

#[cfg(sortnet_asm_x86)]
#[allow(
    unsafe_code,
    reason = "a listing of the feature set is an external function, and a call of one is unsafe"
)]
mod asm;

/// The drop-in entry points of design decision D21, which the dispatcher of
/// `sortnet-mlir` calls with a slice. The masked listing of a length reads and
/// writes exactly the values of the slice, and only the AVX-512 feature set has a
/// masked move, so only the `sortnet-mlir-avx512` crate offers the entry points.
#[cfg(sortnet_asm_x86)]
#[doc(hidden)]
pub use asm::drop_in;

/// Proves that the processor has every AVX-512 extension the listings may use: the
/// `x86-64-v4` baseline with VBMI, whose checks hold the AVX2 and the SSE4.2 feature
/// set as well, because a CPU of one level runs the levels below the level too.
#[derive(Clone, Copy, Debug)]
pub struct Avx512(());

impl Avx512 {
    /// `detect` returns the token when the processor has the AVX-512 feature set. The
    /// bindings of the listings hold the checks, which `cargo xtask gen` writes from the
    /// `llc` flags of the feature set, so no listing holds an instruction the token
    /// leaves unproven (design decision D6). The checks compile for the target of the
    /// listings alone. On another target no listing of the feature set runs, so the token
    /// never appears.
    pub fn detect() -> Option<Avx512> {
        #[cfg(sortnet_asm_x86)]
        let found = asm::has_features();
        #[cfg(not(sortnet_asm_x86))]
        let found = false;
        found.then_some(Avx512(()))
    }
}
