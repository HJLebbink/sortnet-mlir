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

/// The folder inside the crate that holds the copies `cargo xtask package` writes, which
/// [`generated_dir`] takes when it holds `DISPATCH_RS`: the repository keeps no copy here,
/// because the command removes the copies again once cargo has written the package.
const PACKAGED_COPIES: &str = "generated";

/// The word a `#[cfg]` of this crate reads to ask whether this build holds the packages of the
/// release alone.
const PACKAGED_CFG: &str = "sortnet_packaged";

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
    // The manifest of a package names no crate outside the release, so the capability tokens
    // of the other CPU feature sets have no crate to come from here. The word below says
    // whether this build reads the copies `cargo xtask package` writes into the crate folder,
    // which is what decides whether those tokens can reach a build at all (design decision
    // D25).
    println!("cargo::rustc-check-cfg=cfg({PACKAGED_CFG})");
    if generated == manifest.join(PACKAGED_COPIES) {
        println!("cargo::rustc-cfg={PACKAGED_CFG}");
    }
    let out = PathBuf::from(std::env::var("OUT_DIR").expect("cargo sets OUT_DIR"));
    check_version(&generated.join("rust").join(VERSION_TXT));
    for file in DISPATCH_FILES {
        copy_generated(&generated, &out, file);
    }
}
