//! The generated AVX-512 FP16 listings and their bindings. This is the one
//! module that may use unsafe code (`docs/design-rules.md` rule 10).
//!
//! `build.rs` joins the listings of the feature set from
//! `generated/asm/avx512fp16/` into one file, and rustc's built-in assembler
//! assembles it here. The bindings are `generated/rust/avx512fp16.rs`, which
//! `build.rs` copies: the declarations of the listings and the methods of
//! [`crate::Avx512Fp16`]. The build runs no LLVM tool.

use std::arch::global_asm;

global_asm!(
    include_str!(concat!(env!("OUT_DIR"), "/avx512fp16.s")),
    options(raw)
);

include!(concat!(env!("OUT_DIR"), "/avx512fp16.rs"));
