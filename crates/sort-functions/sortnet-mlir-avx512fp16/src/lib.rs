//! The AVX-512 FP16 listings of the sorting networks, the capability token
//! [`Avx512Fp16`] that proves the processor runs the listings, and the sort methods of
//! that token (design decision D6, `docs/design-rules.md` rule 10).
//!
//! A program depends on `sortnet-mlir`, which re-exports [`Avx512Fp16`] and
//! `Aligned`, and on no other crate of the family (design decision D20).
//!
//! The feature set exists for `f16`, which AVX-512 FP16 compares with `vminph` and
//! `vmaxph`. `bf16` needs the later AVX10.2 feature set. Once AVX-512 FP16 is on, the
//! toolchain names no instruction of an earlier feature set for a half-precision
//! value, so the feature sets without AVX-512 FP16 hold no listing of `f16` (design
//! decision D3). The feature set offers no drop-in entry point: the drop-in sort calls
//! the masked listing of the AVX-512 feature set alone (design decision D21).

#[cfg(sortnet_asm_x86)]
#[allow(
    unsafe_code,
    reason = "a listing of the feature set is an external function, and a call of one is unsafe"
)]
mod asm;

/// Proves that the processor has every feature the listings of the feature set use:
/// the AVX-512 feature set of the `x86-64-v4` baseline with VBMI, and FP16 on top. The
/// check of FP16 also covers the state save that lets a program keep a 512-bit vector,
/// because an operating system that cannot save the FP16 registers refuses the 512-bit
/// registers too.
#[derive(Clone, Copy, Debug)]
pub struct Avx512Fp16(());

impl Avx512Fp16 {
    /// `detect` returns the token when the processor has the AVX-512 FP16 feature set.
    /// The bindings of the listings hold the checks, which `cargo xtask gen` writes from
    /// the `llc` flags of the feature set, so no listing holds an instruction the token
    /// leaves unproven (design decision D6). The baseline holds the AVX2 and the SSE4.2
    /// feature set as well, because a CPU of one level runs the levels below the level
    /// too. The checks compile for the target of the listings alone. On another target no
    /// listing of the feature set runs, so the token never appears.
    pub fn detect() -> Option<Avx512Fp16> {
        #[cfg(sortnet_asm_x86)]
        let found = asm::has_features();
        #[cfg(not(sortnet_asm_x86))]
        let found = false;
        found.then_some(Avx512Fp16(()))
    }
}
