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
    pub fn detect() -> Option<Avx102> {
        feature_set::avx102().then_some(Avx102(()))
    }
}

/// The checks behind [`Avx102::detect`]. `cargo xtask gen` writes the checks of the
/// features that a feature list of the project's Rust version names, from the `llc`
/// flags of the feature set, which name every feature the listings may use, so no
/// listing holds an instruction the token leaves unproven (design decision D6). The
/// baseline holds the AVX2 and the SSE4.2 feature set as well, because a CPU of one
/// level runs the levels below the level too.
///
/// AVX10 is in no feature list that the project's Rust version can ask about with
/// [`std::arch::is_x86_feature_detected`], so the two words of AVX10 come from the
/// `CPUID` instruction, read the way the LLVM toolchain reads `CPUID` when the
/// toolchain
/// picks the features of a host (`llvm/lib/TargetParser/Host.cpp`, the `avx10.1` and
/// `avx10.2` features). The first word is leaf 7, subleaf 1, `EDX` bit 19: the
/// processor follows the AVX10 specification at all, which is what makes the version
/// of leaf 0x24 mean anything. The second word is leaf 0x24, subleaf 0, the low byte
/// of `EBX`: the version, and 2 is the version that adds the minimum and the maximum
/// of the two 16-bit float formats, the instructions the feature set exists to offer.
#[cfg(sortnet_asm_x86)]
mod feature_set {
    use std::arch::x86_64::CpuidResult;

    /// The highest leaf the processor answers for. The code reads the highest leaf
    /// before any leaf above the highest leaf, because an answer for a leaf the
    /// processor does not have repeats the data of the highest leaf.
    const HIGHEST_LEAF: u32 = 0;
    /// The leaf whose subleaf 1 holds the bit that says the processor follows
    /// the AVX10 specification.
    const AVX10_LEAF: u32 = 7;
    /// The leaf that names the version of AVX10.
    const VERSION_LEAF: u32 = 0x24;
    /// `EDX` bit 19 of leaf 7, subleaf 1.
    const AVX10_BIT: u32 = 1 << 19;
    /// The version with the minimum and the maximum of the 16-bit formats.
    const AVX10_2: u32 = 2;
    /// The low byte of `EBX` of leaf 0x24, which holds the version.
    const VERSION_MASK: u32 = 0xFF;

    /// `avx10` returns whether the processor follows the AVX10 specification at
    /// the version `version` or later.
    fn avx10(version: u32) -> bool {
        // A leaf above the highest leaf answers with the data of the highest leaf,
        // which could look like the AVX10 version, so the code reads the highest leaf
        // first.
        read(HIGHEST_LEAF, 0).eax >= VERSION_LEAF
            && read(AVX10_LEAF, 1).edx & AVX10_BIT != 0
            && read(VERSION_LEAF, 0).ebx & VERSION_MASK >= version
    }

    /// `avx102` returns whether the processor has every feature of the feature set: the
    /// checks of the bindings of the listings, which compile for the target of the
    /// listings alone, and AVX10.2, which no feature list reaches.
    pub(super) fn avx102() -> bool {
        // The FP16 check carries the half-precision compares. The AVX-512 checks
        // carry the 512-bit vectors and the state save, because a check of a
        // feature covers both the bit of the feature of the processor and the
        // saving that the operating system has enabled for the feature.
        super::asm::has_features() && avx10(AVX10_2)
    }

    /// `read` returns one leaf of the processor's `CPUID` table. `CPUID` runs in
    /// user mode on every x86-64 processor, and the two values are inputs to the
    /// instruction, so no value can make `CPUID` fault.
    fn read(leaf: u32, subleaf: u32) -> CpuidResult {
        std::arch::x86_64::__cpuid_count(leaf, subleaf)
    }
}

/// On another target no listing of the feature set runs, so the token never appears.
#[cfg(not(sortnet_asm_x86))]
mod feature_set {
    /// `avx102` returns whether the processor has every feature of the feature set. No
    /// listing of the feature set runs on the target of the listings, so the token never
    /// appears.
    pub(super) fn avx102() -> bool {
        false
    }
}
