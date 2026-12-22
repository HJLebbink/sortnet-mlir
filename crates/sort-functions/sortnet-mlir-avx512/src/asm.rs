//! The generated AVX-512 listings and the bindings of the listings. The module is
//! the only module of the crate that may use unsafe code (`docs/design-rules.md`
//! rule 10).
//!
//! `build.rs` joins the listings of the feature set from `generated/asm/avx512/` into
//! one file, and rustc's built-in assembler assembles the file here. The bindings are
//! `generated/rust/avx512.rs`, which `build.rs` copies: the declarations of the
//! listings, the methods of [`crate::Avx512`], and the `drop_in` module of design
//! decision D21, whose functions sort a slice with the masked listing of a
//! length. The build runs no LLVM tool.

use std::arch::global_asm;

global_asm!(
    include_str!(concat!(env!("OUT_DIR"), "/avx512.s")),
    options(raw)
);

include!(concat!(env!("OUT_DIR"), "/avx512.rs"));
