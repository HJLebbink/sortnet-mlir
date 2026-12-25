// The rule that says whose listings the build target assembles, for every build script that
// gates such a call.

/// `Asm` is one instruction set whose listings `cargo xtask gen` writes. `llc` lowers the listings
/// for one target, and a listing assembles nowhere else: the names and the unwind
/// lines of the listing follow the object file of that target (design decision D6, and design
/// decision D23 for the Arm feature sets).
#[derive(Clone, Copy)]
enum Asm {
    /// x86-64 on every system but Apple's, whose Mach-O would need other symbol names.
    X86,
    /// AArch64 on Linux, the only processor and system the Arm listings run on (design
    /// decision D23).
    Arm,
}

/// `Wanted` is one target field a rule reads: the value the rule requires, or `None` where every
/// value of the field runs the listings.
type Wanted = Option<&'static str>;

/// `Rule` is one instruction set with a `cfg` word, the processor that runs the listings, the
/// feature that turns on the vector registers of the target, the system that has to run the
/// listings, and the vendor that must not.
type Rule = (&'static str, &'static str, &'static str, Wanted, Wanted);

impl Asm {
    /// `rule` returns the `cfg` word, the processor, the vector feature, the system and the
    /// vendor of the instruction set.
    fn rule(self) -> Rule {
        match self {
            Self::X86 => ("sortnet_asm_x86", "x86_64", "sse2", None, Some("apple")),
            Self::Arm => ("sortnet_asm_arm", "aarch64", "neon", Some("linux"), None),
        }
    }

    /// `runs_here` tells whether the target of the build assembles the listings of the
    /// instruction set. A build script runs on the host, so the target comes from the environment
    /// cargo fills for the target the crate is built for, never from a `cfg` of the host.
    ///
    /// `llc` lowers every listing for a little-endian processor. A big-endian processor loads
    /// the lanes of a register in the opposite order, so a listing would sort wrongly there. A
    /// target without vector registers, such as UEFI, compiles no code that calls a listing. A
    /// listing reads a pointer and a count as 64 bits, and a target with pointers of 32 bits
    /// leaves the upper half of the register of a count undefined.
    fn runs_here(self) -> bool {
        let (_, arch, vectors, os, refused) = self.rule();
        let target = |name| std::env::var(name).ok();
        target("CARGO_CFG_TARGET_ENDIAN").as_deref() == Some("little")
            && target("CARGO_CFG_TARGET_POINTER_WIDTH").as_deref() == Some("64")
            && target("CARGO_CFG_TARGET_ARCH").as_deref() == Some(arch)
            && target("CARGO_CFG_TARGET_FEATURE")
                .is_some_and(|names| names.split(',').any(|name| name == vectors))
            && os.is_none_or(|want| target("CARGO_CFG_TARGET_OS").as_deref() == Some(want))
            && !refused.is_some_and(|refused| {
                target("CARGO_CFG_TARGET_VENDOR").as_deref() == Some(refused)
            })
    }
}

/// `declare_asm_cfgs` hands the compiler the word of each instruction set and sets the word
/// of the set the target runs. A build script sets a `cfg` for the crate alone, so every crate that
/// gates such a call calls `declare_asm_cfgs` from the `main` of the crate. The `check-cfg` lines
/// make a word that answers to no instruction set a compile error rather than a silent no.
fn declare_asm_cfgs() {
    for set in [Asm::X86, Asm::Arm] {
        let (word, ..) = set.rule();
        println!("cargo::rustc-check-cfg=cfg({word})");
        if set.runs_here() {
            println!("cargo::rustc-cfg={word}");
        }
    }
}
