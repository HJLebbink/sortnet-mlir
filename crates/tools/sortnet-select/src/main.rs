//! The program of `cargo xtask search`. The library of the package holds the timed code, so
//! a build of the program in another layout costs one link and no compilation.

fn main() {
    sortnet_select::run();
}
