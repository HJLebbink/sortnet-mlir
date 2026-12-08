//! The generated AVX10.2 listings and their bindings. This is the one module
//! that may use unsafe code (`docs/design-rules.md` rule 10).
//!
//! `build.rs` joins the listings of the feature set from `generated/asm/avx102/` into
//! one file, and rustc's built-in assembler assembles it here. The bindings are
//! `generated/rust/avx102.rs`, which `build.rs` copies: the declarations of the
//! listings and the methods of [`crate::Avx102`]. The build runs no LLVM tool.

use std::arch::global_asm;

global_asm!(
    include_str!(concat!(env!("OUT_DIR"), "/avx102.s")),
    options(raw)
);

include!(concat!(env!("OUT_DIR"), "/avx102.rs"));
