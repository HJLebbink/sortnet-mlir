//! Times the key-value sort of the drop-in above the largest size of the family table
//! beside the sorts a caller of two slices would otherwise reach for. Every row of that
//! table is AVX-512 code, so the run sits in `../kvlongsort.rs`, behind one gate that
//! names the target assembling the listings. The gate is all that the file holds.

#[cfg(sortnet_asm_x86)]
#[path = "../kvlongsort.rs"]
mod program;

/// The `main` of an architecture that compiles none of the code that the program times:
/// every row of the table of the program is an AVX-512 listing.
#[cfg(not(sortnet_asm_x86))]
fn main() -> std::process::ExitCode {
    eprintln!("sortnet-bench kvlongsort: this program needs x86-64");
    std::process::ExitCode::from(2)
}

#[cfg(sortnet_asm_x86)]
fn main() {
    program::start();
}
