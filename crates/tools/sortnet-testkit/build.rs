//! Copies the table of the CPU feature sets into `OUT_DIR`, where the module `offer` includes
//! the table. `cargo xtask gen` writes `generated/rust/offer_table.rs`, and xtask builds the
//! crate before the table exists. While the file is missing, the script writes `NO_TABLE`,
//! which names no CPU feature set: a check that asks for a feature set then stops the build
//! with a message.

use std::path::PathBuf;

include!("../../../xtask/src/build_script/asm_cfg.rs");
include!("../../../xtask/src/build_script/generated_dir.rs");

/// `TABLE` names the table under the `generated/` folder that the build script reads.
const TABLE: &str = "rust/offer_table.rs";

/// `OUT_TABLE` is the name the table carries in `OUT_DIR`, where the module `offer` includes
/// the table.
const OUT_TABLE: &str = "offer_table.rs";

/// `NO_TABLE` is the table of a `generated/` folder that no run has written. `NO_TABLE` names
/// no CPU feature set, so a caller that asks for one stops with a compile error rather than
/// with a missing file.
const NO_TABLE: &str = "\
// The build script of sortnet-testkit wrote the table, because no run of cargo xtask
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
