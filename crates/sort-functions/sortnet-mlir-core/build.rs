//! Hands the crate the two `cfg` names that say whose listings the build target assembles. The
//! module of the stack probe that the listings call reads the names.

include!("../../../xtask/src/build_script/asm_cfg.rs");

fn main() {
    declare_asm_cfgs();
}
