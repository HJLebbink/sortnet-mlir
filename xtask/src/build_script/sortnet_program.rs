// The program of `crates/sort-functions/sortnet-mlir/build.rs`, which `cargo xtask gen` writes into that script
// after the shared sources of `xtask/src/build_script/`.

use std::path::PathBuf;

/// The dispatchers of the drop-in sort, which hold the generated sizes (design decision D21).
const DISPATCH_RS: &str = "dispatch.rs";

/// The element list of the drop-in sort: one line per element type, each beside its
/// dispatcher and its reference sort, and the largest length a listing holds (design
/// decision D21).
const DISPATCH_STUB_RS: &str = "dispatch_stub.rs";

/// The dispatchers of the key-value drop-in sort, which hold the generated sizes of that
/// family (design decision D21).
const KV_DISPATCH_RS: &str = "kv_dispatch.rs";

/// The pair list of the key-value drop-in sort: one line per pair of a key type and a value
/// type, each beside its dispatcher, the compare that orders its keys and the two keys that
/// sort last (design decision D21).
const KV_DISPATCH_STUB_RS: &str = "kv_dispatch_stub.rs";

/// The generated files this script copies into `OUT_DIR`, which the two modules of the
/// drop-in sort include.
const DISPATCH_FILES: [&str; 4] = [
    DISPATCH_RS,
    DISPATCH_STUB_RS,
    KV_DISPATCH_RS,
    KV_DISPATCH_STUB_RS,
];

/// The sizes of the drop-in sort of the CPU feature sets without a masked move, which the two
/// modules of the padded drop-in sorts read (design decision D21).
const PADDED_SORTS_RS: &str = "padded_sorts.rs";

/// The folder inside the crate that holds the copies `cargo xtask package` writes, which
/// [`generated_dir`] takes when it holds `DISPATCH_RS`: the repository keeps no copy here,
/// because the command removes the copies again once cargo has written the package.
const PACKAGED_COPIES: &str = "generated";

/// The word a `#[cfg]` of this crate reads to ask whether this build holds the package of the
/// release alone.
const PACKAGED_CFG: &str = "sortnet_packaged";

/// The word a `#[cfg]` of this crate reads to ask whether this build holds the drop-in sort of
/// the CPU feature sets without a masked move.
const PADDED_CFG: &str = "sortnet_padded";

fn main() {
    declare_asm_cfgs();
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("cargo sets it"));
    let generated = generated_dir(&manifest, Some(DISPATCH_RS));
    // Cargo reruns a script, and rebuilds its crate, on every build while a path it watches
    // is missing, so the script watches the one folder it reads.
    println!(
        "cargo:rerun-if-changed={}",
        generated.join("rust").display()
    );
    // The manifest of a package names no crate of the repository, so the capability tokens of
    // the CPU feature sets come from the copies the package carries, and the crate root alone
    // names the crates the copies stand for. The word below says whether this build reads those
    // copies, which is what decides where the tokens come from (design decision D25).
    println!("cargo::rustc-check-cfg=cfg({PACKAGED_CFG})");
    let packaged = generated == manifest.join(PACKAGED_COPIES);
    if packaged {
        println!("cargo::rustc-cfg={PACKAGED_CFG}");
    }
    let out = PathBuf::from(std::env::var("OUT_DIR").expect("cargo sets OUT_DIR"));
    check_version(&generated.join("rust").join(VERSION_TXT));
    for file in DISPATCH_FILES {
        copy_generated(&generated, &out, file);
    }
    let runs = Asm::X86.runs_here() || Asm::Arm.runs_here();
    println!("cargo::rustc-check-cfg=cfg({PADDED_CFG})");
    if runs {
        println!("cargo::rustc-cfg={PADDED_CFG}");
        copy_generated(&generated, &out, PADDED_SORTS_RS);
    }
    if packaged && runs {
        build_packaged_units(&generated, &out);
    }
}

/// `build_packaged_units` writes one unit and copies one bindings file per CPU feature set of
/// the package whose target runs here, which is what a package needs to link the listings its
/// methods call: the crate of a feature set carries no build script of its own, because the
/// package compiles the sources of the crate as modules of the package (design decision D25).
fn build_packaged_units(generated: &std::path::Path, out: &std::path::Path) {
    for (name, asm, extension) in PACKAGED_SETS {
        if !asm.runs_here() {
            continue;
        }
        let own = generated.join("asm").join(name);
        println!("cargo:rerun-if-changed={}", own.display());
        copy_generated(generated, out, &format!("{name}.rs"));
        let unit = Unit {
            extension,
            coff_section: COFF_SECTION,
            elf_section: ELF_SECTION,
            elf_section_tail: ELF_SECTION_TAIL,
        };
        unit.join(out, name, &own, None);
    }
}
