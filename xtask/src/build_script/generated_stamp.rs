// The shared check of the stamp that names the run which wrote the generated files, and the
// shared copy of one of them into `OUT_DIR`. `cargo xtask gen` writes this text whole, so it
// holds only items that a carrying script calls.

/// The file beside the generated files that names the version of the run that wrote them.
const VERSION_TXT: &str = "version.txt";

/// `check_version` refuses a generated folder that a run of another crate version wrote. A
/// generated file names the functions of the crate it was written for, and those names carry
/// the part of the crate version that semver compares, so the files of another version would
/// call names that no listing defines and the link would fail with a less clear message. The
/// generator owns the name: it stamps the version it ran at into `stamp`.
fn check_version(stamp: &std::path::Path) {
    let version = std::env::var("CARGO_PKG_VERSION").expect("cargo sets it");
    let written = std::fs::read_to_string(stamp)
        .unwrap_or_else(|e| panic!("{}: {e}. {}", stamp.display(), how_to_generate()));
    assert!(
        written.trim() == version,
        "{} says version {}, written for another crate version than this crate's \
         {version}. {}",
        stamp.display(),
        written.trim(),
        how_to_generate()
    );
}

/// `how_to_generate` says which commands put the files in place.
fn how_to_generate() -> String {
    "Run `cargo xtask fetch` to download the generated files, or `cargo xtask gen` to write \
     the files, which needs the LLVM toolchain that docs/development.md describes."
        .to_string()
}

/// `copy_generated` copies one generated Rust file of `generated` into `OUT_DIR`, under the
/// name it carries beside the listings. A crate includes that copy, so the files it compiles
/// against and the listings it calls come from one run of `cargo xtask gen`.
fn copy_generated(generated: &std::path::Path, out: &std::path::Path, file: &str) {
    let from = generated.join("rust").join(file);
    let text = std::fs::read_to_string(&from)
        .unwrap_or_else(|e| panic!("{}: {e}. {}", from.display(), how_to_generate()));
    let to = out.join(file);
    std::fs::write(&to, text).unwrap_or_else(|e| panic!("{}: {e}", to.display()));
}
