//! The NEON listings of the sorting networks, the capability token [`Neon`] that
//! proves the processor runs the listings, and the sort methods of that token (design
//! decision D23, `docs/design-rules.md` rule 10).
//!
//! A program depends on `sortnet-mlir`, which re-exports [`Neon`] and `Aligned`,
//! and on no other crate of the family (design decision D20). The crate holds the
//! listings of one CPU feature set, has no dependency but `sortnet-mlir-core`, and the
//! build of the crate runs no LLVM tool: `cargo xtask gen` writes the listings into
//! `generated/` ahead of time.

#[cfg(sortnet_asm_arm)]
#[allow(
    unsafe_code,
    reason = "a listing of the feature set is an external function, and a call of one is unsafe"
)]
mod asm;

/// Proves that the processor runs the NEON listings: 64-bit Arm with Advanced
/// SIMD, which every Armv8 CPU has. The `llc` flags of the NEON feature set name the
/// baseline CPU and no extension, so the listings use no instruction beyond the
/// baseline.
#[derive(Clone, Copy, Debug)]
pub struct Neon(());

impl Neon {
    /// `detect` returns the token when the processor runs the NEON listings.
    ///
    /// The Arm listings lower for `aarch64-unknown-linux-gnu` (design decision D23), so the
    /// token never appears on another architecture.
    pub fn detect() -> Option<Neon> {
        #[cfg(target_arch = "aarch64")]
        let found = std::arch::is_aarch64_feature_detected!("neon");
        #[cfg(not(target_arch = "aarch64"))]
        let found = false;
        found.then_some(Neon(()))
    }
}
