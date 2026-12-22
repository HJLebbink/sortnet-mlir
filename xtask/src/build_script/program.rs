use std::path::PathBuf;

fn main() {
    declare_asm_cfgs();
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("cargo sets it"));
    let bindings = format!("{FEATURE_SET}.rs");
    // The generated files of a feature set are no part of a package: the one package of the
    // release carries the listings of every feature set it assembles itself, in its own folder
    // (design decision D25).
    let generated = generated_dir(&manifest, None);
    let stamp = generated.join("rust").join(VERSION_TXT);
    println!("cargo:rerun-if-changed={}", stamp.display());
    check_version(&stamp);
    let own = generated.join("asm").join(FEATURE_SET);
    println!("cargo:rerun-if-changed={}", own.display());
    if let Some(delegate) = DELEGATE_SET {
        println!(
            "cargo:rerun-if-changed={}",
            generated.join("asm").join(delegate).display()
        );
    }
    println!(
        "cargo:rerun-if-changed={}",
        generated.join("rust").join(&bindings).display()
    );
    let out = PathBuf::from(std::env::var("OUT_DIR").expect("cargo sets OUT_DIR"));
    copy_generated(&generated, &out, &bindings);
    if !ASM_TARGET.runs_here() {
        return;
    }
    let unit = Unit {
        extension: ARCH_EXTENSION,
        coff_section: COFF_SECTION,
        elf_section: ELF_SECTION,
        elf_section_tail: ELF_SECTION_TAIL,
    };
    let delegate = DELEGATE_SET.map(|name| (name, generated.join("asm").join(name)));
    unit.join(
        &out,
        FEATURE_SET,
        &own,
        delegate.as_ref().map(|(name, dir)| (*name, dir.as_path())),
    );
}
