// The rule that says whose listings the build target assembles, which every script that
// gates such a call carries. `cargo xtask gen` writes this text whole, so it holds only
// items that a carrying script calls.

/// `Asm` is one instruction set whose listings `cargo xtask gen` writes. `llc` lowers them
/// for one target, and a listing assembles nowhere else: its names, its unwind lines and
/// its calling convention follow the object file of that target (design decision D6, and design
/// decision D23 for the Arm feature sets).
#[derive(Clone, Copy)]
enum Asm {
    /// x86-64 on every system but Apple's, whose Mach-O would need other symbol names.
    X86,
    /// AArch64 on Linux, the only processor and system the Arm listings run on (design
    /// decision D23).
    Arm,
}

/// `Wanted` is one target field a rule reads: the value it has to hold, or `None` where every
/// value of it runs the listings.
type Wanted = Option<&'static str>;

/// `Rule` is one instruction set as its `cfg` word, the processor that runs its listings, the
/// system that has to run them, and the vendor that must not.
type Rule = (&'static str, &'static str, Wanted, Wanted);

impl Asm {
    /// `rule` returns the `cfg` word, the processor, the system and the vendor of this set.
    fn rule(self) -> Rule {
        match self {
            Self::X86 => ("sortnet_asm_x86", "x86_64", None, Some("apple")),
            Self::Arm => ("sortnet_asm_arm", "aarch64", Some("linux"), None),
        }
    }

    /// `runs_here` tells whether the target of the build assembles the listings of this
    /// set. A build script runs on the host, so the target comes from the environment cargo
    /// fills for the target the crate is built for, never from a `cfg` of the host.
    fn runs_here(self) -> bool {
        let (_, arch, os, refused) = self.rule();
        let target = |name| std::env::var(name).ok();
        target("CARGO_CFG_TARGET_ARCH").as_deref() == Some(arch)
            && os.is_none_or(|want| target("CARGO_CFG_TARGET_OS").as_deref() == Some(want))
            && !refused.is_some_and(|refused| {
                target("CARGO_CFG_TARGET_VENDOR").as_deref() == Some(refused)
            })
    }
}

/// `declare_asm_cfgs` hands the compiler the word of each instruction set and sets the word
/// of the set the target runs. A build script sets a `cfg` for its own crate alone, so every
/// crate that gates such a call calls this from its `main`. The `check-cfg` lines make a
/// word that answers to no instruction set a compile error rather than a silent no.
fn declare_asm_cfgs() {
    for set in [Asm::X86, Asm::Arm] {
        let (word, ..) = set.rule();
        println!("cargo::rustc-check-cfg=cfg({word})");
        if set.runs_here() {
            println!("cargo::rustc-cfg={word}");
        }
    }
}
