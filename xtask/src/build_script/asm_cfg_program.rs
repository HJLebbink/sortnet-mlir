// The program of a crate that reads no generated file and needs the two `cfg` words of `Asm`
// alone, which `cargo xtask gen` writes after the shared rule of the same folder.

fn main() {
    declare_asm_cfgs();
}
