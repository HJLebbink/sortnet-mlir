//! Times the drop-in sort against the two sorts a caller would otherwise reach for. The
//! library of the package holds the timed code, so a build of the program in another
//! layout costs one link and no compilation.

/// The `main` of an architecture that assembles no listing, where no vector library of
/// the table exists either.
#[cfg(not(any(sortnet_asm_x86, sortnet_asm_arm)))]
fn main() -> std::process::ExitCode {
    eprintln!("sortnet-bench longsort: the program needs x86-64 or AArch64");
    std::process::ExitCode::from(2)
}

#[cfg(any(sortnet_asm_x86, sortnet_asm_arm))]
fn main() {
    sortnet_bench::longsort::start();
}
