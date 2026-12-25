// The program of the build script of every CPU feature set. The script joins the generated
// listings of `generated/asm/<feature set>/`, in file name order, into one file in `OUT_DIR`,
// which `src/asm.rs` assembles (design decision D6), and copies the bindings
// `generated/rust/<feature set>.rs`, which the same module includes.
//
// The script itself holds the constants of one row of `xtask/src/generation/feature_sets.rs`:
//
// - `FEATURE_SET`: the folder of listings, the bindings file and the name of the unit.
// - `DELEGATE_SET`: the second feature set whose listing a method calls when `FEATURE_SET`
//   has no listing of the form (design decision D23), or `None` when the folder holds
//   every form.
// - `ARCH_EXTENSION`: the directive that turns the feature on for the assembler, because the
//   crate builds for the baseline CPU of the target.
// - `ASM_TARGET`: the instruction set, which names the targets that assemble the unit.

use std::path::PathBuf;

fn main() {
    declare_asm_cfgs();
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("cargo sets it"));
    let bindings = format!("{FEATURE_SET}.rs");
    // The generated files of a feature set are no part of a package of the crate: the one
    // package of the release carries the listings of every feature set that the package
    // assembles, in the folder of the package (design decision D25).
    let generated = generated_dir(&manifest, None);
    let stamp = generated.join("rust").join(VERSION_TXT);
    let own = generated.join("asm").join(FEATURE_SET);
    let delegate = DELEGATE_SET.map(|name| (name, generated.join("asm").join(name)));
    let read = [&stamp, &own, &generated.join("rust").join(&bindings)];
    for path in read
        .into_iter()
        .chain(delegate.as_ref().map(|(_, dir)| dir))
    {
        println!("cargo:rerun-if-changed={}", path.display());
    }
    check_version(&stamp);
    let out = PathBuf::from(std::env::var("OUT_DIR").expect("cargo sets OUT_DIR"));
    copy_generated(&generated, &out, &bindings);
    if ASM_TARGET.runs_here() {
        let stand_in = delegate.as_ref().map(|(name, dir)| (*name, dir.as_path()));
        write_unit(ARCH_EXTENSION, &out, FEATURE_SET, &own, stand_in);
    }
}
