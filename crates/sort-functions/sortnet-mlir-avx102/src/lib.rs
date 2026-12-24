//! The AVX10.2 listings of the sorting networks, the capability token
//! [`Avx102`] that proves the processor runs the listings, and the sort methods of
//! that token (design decision D6, `docs/design-rules.md` rule 10).
//!
//! A program depends on `sortnet-mlir`, which re-exports [`Avx102`] and
//! `Aligned`, and on no other crate of the family (design decision D20).
//!
//! The feature set exists for `bf16`, which AVX10.2 compares with `vminbf16` and
//! `vmaxbf16`, and for `f16`, which AVX10.2 compares with `vminph` and `vmaxph`. Once
//! the two features are on, the toolchain names no instruction of an earlier feature
//! set for either type, so the feature sets without the two features hold no listing
//! of the two types (design decision D3). The feature set offers no drop-in entry
//! point: the drop-in sort calls the masked listing of the AVX-512 feature set alone
//! (design decision D21).

#[cfg(sortnet_asm_x86)]
#[allow(
    unsafe_code,
    reason = "a listing of the feature set is an external function, and a call of one is unsafe"
)]
mod asm;

/// Proves that the processor has every feature the listings of the feature set use:
/// the AVX-512 feature set of the `x86-64-v4` baseline with VBMI and FP16, and AVX10.2
/// on top.
#[derive(Clone, Copy, Debug)]
pub struct Avx102(());

impl Avx102 {
    /// `detect` returns the token when the processor has the AVX10.2 feature set.
    /// `cargo xtask gen` writes the checks of the
    /// features that a feature list of the project's Rust version names, from the `llc`
    /// flags of the feature set, which name every feature the listings may use, so no
    /// listing holds an instruction the token leaves unproven (design decision D6). On another
    /// target no listing of the feature set runs, so the token never appears.
    pub fn detect() -> Option<Avx102> {
        #[cfg(sortnet_asm_x86)]
        let found = asm::has_features() && has_avx10_2();
        #[cfg(not(sortnet_asm_x86))]
        let found = false;
        found.then_some(Avx102(()))
    }
}

/// `has_avx10_2` returns whether the processor follows the AVX10 specification at version 2,
/// which adds the minimum and the maximum of the two 16-bit float formats.
///
/// AVX10 is in no feature list that the project's Rust version can ask about with
/// [`std::arch::is_x86_feature_detected`], so the answer comes from the
/// `CPUID` instruction, read the way the LLVM toolchain reads `CPUID` when the toolchain
/// picks the features of a host (`llvm/lib/TargetParser/Host.cpp`, the `avx10.1` and
/// `avx10.2` features). `EDX` bit 19 of leaf 7, subleaf 1, says that the
/// processor follows the AVX10 specification at all, and the low byte of `EBX` of leaf 0x24
/// is the version. A leaf that the processor does not have answers with the data of the highest
/// leaf, so the highest leaf, which leaf 0 names, is read first.
#[cfg(sortnet_asm_x86)]
fn has_avx10_2() -> bool {
    let read = std::arch::x86_64::__cpuid_count;
    read(0, 0).eax >= 0x24 && read(7, 1).edx & (1 << 19) != 0 && read(0x24, 0).ebx & 0xFF >= 2
}
