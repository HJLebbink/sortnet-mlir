//! The generated NEON listings and the bindings of the listings. The module is the
//! only module of the crate that may use unsafe code (`docs/design-rules.md`
//! rule 10).
//!
//! `build.rs` joins the listings of the feature set from `generated/asm/neon/` into
//! one file, and rustc's built-in assembler assembles the file here. The bindings are
//! `generated/rust/neon.rs`, which `build.rs` copies: the declarations of the
//! listings and the methods of [`crate::Neon`]. The build runs no LLVM tool.

use std::arch::global_asm;

global_asm!(
    include_str!(concat!(env!("OUT_DIR"), "/neon.s")),
    options(raw)
);

include!(concat!(env!("OUT_DIR"), "/neon.rs"));
