//! Times the ways of finding the 8 largest of 10,000 values (`docs/research-ktop.md`).
//! The program assembles the two selection listings that `cargo xtask gen` writes into
//! `generated/ktop/`, and the two listings are listings of x86-64 on Windows: the
//! listings carry the unwind lines and the sections of that object file. So the run
//! sits in `../ktop.rs`, behind one gate naming both, and the gate is all that the file
//! holds.

use std::process::ExitCode;

#[cfg(all(sortnet_asm_x86, windows))]
#[path = "../ktop.rs"]
mod program;

/// The `main` of a target that assembles none of the listings that the program times.
/// The `main` answers as the run answers on an x86 processor that lacks AVX-512.
#[cfg(not(all(sortnet_asm_x86, windows)))]
fn main() -> ExitCode {
    eprintln!("sortnet-bench ktop: this program needs the x86-64 listings of Windows");
    ExitCode::FAILURE
}

#[cfg(all(sortnet_asm_x86, windows))]
fn main() -> ExitCode {
    program::start()
}
