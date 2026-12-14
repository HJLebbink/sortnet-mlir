//! Times the long-list sort of the drop-in against the two sorts a caller would otherwise
//! reach for. Every row of that table is AVX-512 code, so the run sits in
//! `../longsort.rs`, behind one gate that names the target assembling the listings. The
//! gate is all that the file holds.

#[cfg(sortnet_asm_x86)]
#[path = "../longsort.rs"]
mod program;

/// The `main` of an architecture that compiles none of the code that the program times:
/// every row of the table of the program is an AVX-512 listing.
#[cfg(not(sortnet_asm_x86))]
fn main() -> std::process::ExitCode {
    eprintln!("sortnet-bench longsort: this program needs x86-64");
    std::process::ExitCode::from(2)
}

#[cfg(sortnet_asm_x86)]
fn main() {
    program::start();
}
