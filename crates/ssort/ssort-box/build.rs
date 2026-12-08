fn main() {
    // The program brings its own `_start` and links nothing from the system.
    for arg in [
        "-nostdlib",
        "-static",
        "-Wl,--gc-sections",
        "-Wl,-z,max-page-size=4096",
    ] {
        println!("cargo:rustc-link-arg-bins={arg}");
    }
    println!("cargo:rerun-if-changed=build.rs");
}
