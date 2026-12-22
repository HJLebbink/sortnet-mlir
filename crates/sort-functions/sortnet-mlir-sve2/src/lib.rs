//! The SVE2 listings of the sorting networks, the capability token [`Sve2`] that
//! proves the processor runs the listings, and the sort methods of that token (design
//! decision D23, `docs/design-rules.md` rule 10).
//!
//! A program depends on `sortnet-mlir`, which re-exports [`Sve2`] and `Aligned`,
//! and on no other crate of the family (design decision D20). The crate holds the
//! listings of one CPU feature set, has no dependency but `sortnet-mlir-core`, and the
//! build of the crate runs no LLVM tool: `cargo xtask gen` writes the listings into
//! `generated/` ahead of time.
//!
//! A form whose SVE2 listing is not faster than the NEON listing of the form has no
//! SVE2 listing, and the method of the form calls the NEON listing, which `build.rs`
//! assembles into the crate as well. SVE2 is an Armv9 feature, and Armv9 includes
//! Advanced SIMD, so the token proves enough for either listing.

#[cfg(sortnet_asm_arm)]
#[allow(
    unsafe_code,
    reason = "a listing of the feature set is an external function, and a call of one is unsafe"
)]
mod asm;

/// Proves that the processor runs the SVE2 listings: the SVE2 feature, at any
/// vector length. The `llc` flags of the SVE2 feature set turn on SVE2 alone, which is
/// the set that the token tests, and the listings hold no instruction that a longer
/// vector length would change (design decision D23).
#[derive(Clone, Copy, Debug)]
pub struct Sve2(());

impl Sve2 {
    /// `detect` returns the token when the processor has the SVE2 feature set.
    pub fn detect() -> Option<Sve2> {
        feature_set::sve2().then_some(Sve2(()))
    }
}

/// The Arm listings lower for `aarch64-unknown-linux-gnu`, and SVE2 is the single
/// feature the feature set turns on (design decision D23).
#[cfg(target_arch = "aarch64")]
mod feature_set {
    use std::arch::is_aarch64_feature_detected as has;

    pub(super) fn sve2() -> bool {
        has!("sve2")
    }
}

/// On another architecture no listing of the SVE2 feature set runs, so the token never
/// appears.
#[cfg(not(target_arch = "aarch64"))]
mod feature_set {
    pub(super) fn sve2() -> bool {
        false
    }
}
