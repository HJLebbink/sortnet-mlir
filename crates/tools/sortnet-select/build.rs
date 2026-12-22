//! Hands the crate the two `cfg` names that say whose listings the build target assembles. The
//! timing rows of `src/lib.rs` read the names.

include!("../../../xtask/src/build_script/asm_cfg.rs");

fn main() {
    declare_asm_cfgs();
}
