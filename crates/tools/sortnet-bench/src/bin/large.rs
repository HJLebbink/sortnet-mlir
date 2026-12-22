//! Times the block-and-merge sort of a large array against Rust's `sort_unstable` and
//! Intel's x86-simd-sort. Every row of that report is AVX-512 code, so the run sits in
//! `../large.rs`, behind one gate that names the target assembling the listings. The
//! gate is all that the file holds.

use std::process::ExitCode;

#[cfg(sortnet_asm_x86)]
#[path = "../large.rs"]
mod program;

/// The `main` of an architecture that compiles none of the code that the program times:
/// every row of the table of the program is an AVX-512 listing.
#[cfg(not(sortnet_asm_x86))]
fn main() -> ExitCode {
    eprintln!("sortnet-large: this program needs x86-64");
    ExitCode::from(2)
}

#[cfg(sortnet_asm_x86)]
fn main() -> ExitCode {
    program::start()
}
