// The shared answer to "where do the generated files lie", for every build script that reads
// them. `cargo xtask gen` writes this text whole, so it holds only items that a carrying
// script calls.

/// `generated_dir` returns the folder that holds the generated files: the copy inside the
/// crate where that crate carries `probe`, and else the one at the root of the repository. A
/// crate that carries a copy names through `probe` the file under `rust/` whose presence says
/// so, and a crate whose generated file is never packaged passes `None`. A program that needs
/// a listing a package leaves out builds the crates of a checkout of the repository, where
/// the root folder holds every listing of the last `cargo xtask gen` run. Almost nothing of
/// that folder is checked in, so a fresh clone runs `cargo xtask fetch` or `cargo xtask gen`
/// first (design decision D7).
fn generated_dir(manifest: &std::path::Path, probe: Option<&str>) -> std::path::PathBuf {
    let packaged = manifest.join("generated");
    match probe {
        Some(file) if packaged.join("rust").join(file).is_file() => packaged,
        Some(_) | None => manifest.join("../../../generated"),
    }
}
