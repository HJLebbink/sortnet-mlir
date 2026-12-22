//! The SSE4.2 listings of the sorting networks, the capability token [`Sse42`]
//! that proves the processor runs the listings, and the sort methods of that token
//! (design decision D6, `docs/design-rules.md` rule 10).
//!
//! A program depends on `sortnet-mlir`, which re-exports [`Sse42`] and
//! `Aligned`, and on no other crate of the family (design decision D20). The crate
//! holds the listings of one CPU feature set, has no dependency but
//! `sortnet-mlir-core`, and the build of the crate runs no LLVM tool: `cargo xtask
//! gen` writes the listings into `generated/` ahead of time.

#[cfg(sortnet_asm_x86)]
#[allow(
    unsafe_code,
    reason = "a listing of the feature set is an external function, and a call of one is unsafe"
)]
mod asm;

/// Proves that the processor has the `x86-64-v2` feature set, the feature set that the
/// SSE4.2 listings are built for.
#[derive(Clone, Copy, Debug)]
pub struct Sse42(());

impl Sse42 {
    /// `detect` returns the token when the processor has the SSE4.2 feature set. The
    /// bindings of the listings hold the checks, which `cargo xtask gen` writes from the
    /// `llc` flags of the feature set, so no listing holds an instruction the token
    /// leaves unproven (design decision D6). The checks compile for the target of the
    /// listings alone. On another target no listing of the feature set runs, so the token
    /// never appears.
    pub fn detect() -> Option<Sse42> {
        #[cfg(sortnet_asm_x86)]
        let found = asm::has_features();
        #[cfg(not(sortnet_asm_x86))]
        let found = false;
        found.then_some(Sse42(()))
    }
}
