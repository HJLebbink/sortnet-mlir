//! The generated SVE2 listings and the bindings of the listings. The module is the
//! only module of the crate that may use unsafe code (`docs/design-rules.md`
//! rule 10).
//!
//! `build.rs` joins the listings of the feature set from `generated/asm/sve2/` into
//! one file, and rustc's built-in assembler assembles the file here. The bindings are
//! `generated/rust/sve2.rs`, which `build.rs` copies: the declarations of the
//! listings and the methods of [`crate::Sve2`]. The build runs no LLVM tool.
//!
//! A form whose SVE2 listing is not faster than the NEON listing of the form has no
//! SVE2 listing, and the method of the form calls the NEON listing (design decision
//! D23). `build.rs` adds the NEON listings to the unit, so the crate needs no other
//! feature set crate to link.

use std::arch::global_asm;

global_asm!(
    include_str!(concat!(env!("OUT_DIR"), "/sve2.s")),
    options(raw)
);

include!(concat!(env!("OUT_DIR"), "/sve2.rs"));
