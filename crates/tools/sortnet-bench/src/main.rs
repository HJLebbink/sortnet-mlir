//! The program of `cargo xtask bench`. The module `sorts` of the library holds the timed
//! code, so a build of the program in another layout costs one link and no compilation.

fn main() -> std::process::ExitCode {
    sortnet_bench::sorts::run()
}
