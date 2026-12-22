//! Times the drop-in sorts of the crate against Rust's sort and Google Highway's VQSort on
//! Arm. Every row of that table is an Arm listing and a build of the library of the
//! baseline, so the run sits in `../armvqsort.rs`, behind the one gate that names the target
//! assembling the listings and the checkout that the build script compiled. The gate is all
//! that this file holds.

#[cfg(all(sortnet_asm_arm, highway_vqsort))]
#[path = "../armvqsort.rs"]
mod program;

/// The `main` of a target that compiles none of the code that the program times: every row
/// of the table of the program is an Arm listing timed against the library of Google
/// Highway, which `build.rs` compiles on AArch64 Linux alone.
#[cfg(not(all(sortnet_asm_arm, highway_vqsort)))]
fn main() -> std::process::ExitCode {
    eprintln!(
        "armvqsort: this program needs AArch64 Linux and a checkout of Google Highway in \
         third_party/highway (bench/README.md)"
    );
    std::process::ExitCode::from(2)
}

#[cfg(all(sortnet_asm_arm, highway_vqsort))]
fn main() {
    program::start();
}
