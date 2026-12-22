// The program of `crates/tools/sortnet-testkit/build.rs`, which `cargo xtask gen` writes into that script
// after the shared source of `xtask/src/build_script/asm_cfg.rs`.

use std::path::PathBuf;

/// The table, under the `generated/` folder this script reads.
const TABLE: &str = "rust/offer_table.rs";

/// The name the table carries in `OUT_DIR`, where the module `offer` includes it.
const OUT_TABLE: &str = "offer_table.rs";

/// The table of a `generated/` folder that no run has written. It names no CPU feature set,
/// so a caller that asks for one stops with this message rather than with a missing file.
const NO_TABLE: &str = "\
// The build script of sortnet-testkit wrote this table, because no run of cargo xtask
// gen has written generated/rust/offer_table.rs yet.
#[macro_export]
macro_rules! offer_table {
    ($word:ident, $($work:tt)*) => {
        compile_error!(
            \"the table of CPU feature sets is missing, so run cargo xtask gen before the \
             checks of a family\"
        );
    };
}
";

fn main() {
    declare_asm_cfgs();
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("cargo sets it"));
    let table = generated_dir(&manifest, None).join(TABLE);
    println!("cargo:rerun-if-changed={}", table.display());
    let out = PathBuf::from(std::env::var("OUT_DIR").expect("cargo names OUT_DIR"));
    let text = std::fs::read_to_string(&table).unwrap_or_else(|_| NO_TABLE.to_string());
    std::fs::write(out.join(OUT_TABLE), text).expect("OUT_DIR holds the table");
}
