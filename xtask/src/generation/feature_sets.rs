//! The CPU feature sets of design decision D6: the instruction-set family of a feature set,
//! the rows of [`FEATURE_SETS`], the listing of another feature set that a row may run in
//! place of the own listing of the row (design decisions D23 and D27), and the facts that
//! a row answers.

use super::*;

/// The instruction-set family a CPU feature set builds for. It holds the `llc` target
/// flags that every feature set of the family shares.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Arch {
    /// x86-64. The Windows triple makes one listing for both Windows and Linux
    /// (design decision D6).
    X86,
    /// AArch64 on Linux (`aarch64-unknown-linux-gnu`), whose listing
    /// `global_asm!` assembles there.
    Arm,
}

impl Arch {
    /// `triple` is the `-mtriple=` flag of the `llc` run of every feature set of this
    /// family.
    pub(crate) fn triple(self) -> &'static str {
        match self {
            Arch::X86 => "-mtriple=x86_64-pc-windows-msvc",
            Arch::Arm => "-mtriple=aarch64-unknown-linux-gnu",
        }
    }

    /// `common` returns the `llc` flags every feature set of this family shares,
    /// beyond [`LLC_COMMON`] and the triple. Intel syntax keeps an x86 listing
    /// free of the AT&T punctuation that reads as noise. The reserved frame pointer
    /// lets `llc` align the stack of a listing that spills a 32-byte or a 64-byte
    /// register. Without the reserved register, `llc` keeps the 16-byte alignment of the
    /// caller, and a spill can cross a cache line or a page (design decision D6).
    pub(crate) fn common(self) -> &'static [&'static str] {
        match self {
            Arch::X86 => &["-x86-asm-syntax=intel", "-frame-pointer=reserved"],
            Arch::Arm => &[],
        }
    }

    /// `comment` is the comment style of the assembly this family writes, which is
    /// how a reader of a listing tells a comment from an instruction.
    pub(crate) fn comment(self) -> Comment {
        match self {
            Arch::X86 => Comment::Line("#"),
            Arch::Arm => Comment::Line("//"),
        }
    }

    /// `timed_here` tells whether the timing program of `cargo xtask search`
    /// (design decision D22) can run the listings of this family. The program assembles
    /// the candidates with `global_asm!` and calls them as C functions of its own
    /// processor, so an x86-64 machine times the x86 listings and an aarch64 Linux
    /// machine times the NEON and SVE2 listings; a machine of another processor times
    /// nothing of the other family.
    pub(crate) fn timed_here(self) -> bool {
        match self {
            Arch::X86 => cfg!(target_arch = "x86_64"),
            Arch::Arm => cfg!(all(target_arch = "aarch64", target_os = "linux")),
        }
    }

    /// `word` names the family where the target that assembles a listing is what a
    /// reader needs: the checks of a family walk the sets of their own target alone,
    /// because `global_asm!` assembles a listing of the other one nowhere.
    pub(crate) fn word(self) -> &'static str {
        match self {
            Arch::X86 => "x86",
            Arch::Arm => "arm",
        }
    }
}

/// The listing of another CPU feature set that this one may run in place of its own
/// (design decisions D23 and D27). One row of [`FEATURE_SETS`] holds at most one.
#[derive(Clone, Copy)]
pub(crate) struct Delegate {
    /// The [`FeatureSet::name`] of the feature set whose listing may stand in.
    pub(super) to: &'static str,
    /// The share of the modelled cycles that listing must save before this feature
    /// set takes it. Zero means any saving, and the same code never counts.
    margin: f64,
    /// What the run does with a listing that stands in.
    pub(crate) when: StandsIn,
    /// The cell `generated/instruction-counts.md` writes for a row that took it.
    pub(crate) mark: &'static str,
    /// The title of the row of `generated/selection.md` that names the choice.
    pub(super) pair_title: &'static str,
    /// The two candidate words of that row, in the order its kept cell counts them.
    pub(super) candidates: [&'static str; 2],
}

/// What a CPU feature set does with a listing that stands in for its own. The two
/// decisions differ here and nowhere else, so a consumer that asks tells the two
/// policies apart (`docs/design-rules.md` rule 4).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum StandsIn {
    /// D23: write no listing of its own, let the bindings call the other listing,
    /// and let the package of this feature set carry a copy of it.
    Call,
    /// D27: write the other listing under this feature set's own name.
    Rename,
}

impl Delegate {
    /// `stands_in` tells whether the listing of the other CPU feature set takes this
    /// one's place: the two listings must be different code, `llvm-mca` must have
    /// modelled the cost of both of them, and the other must save
    /// [`Delegate::margin`] of the modelled cost of this one's.
    pub(super) fn stands_in(&self, own: Option<f64>, other: Option<f64>, same_code: bool) -> bool {
        !same_code
            && matches!(
                (own, other),
                (Some(own), Some(other)) if other < own * (1.0 - self.margin)
            )
    }

    /// `choice` returns the row of `generated/selection.md` that names which of the two
    /// listings of `function` the feature set runs: `cycles` holds the modelled cost of each,
    /// in the order of [`Delegate::candidates`], and `second` says that the second one runs.
    pub(super) fn choice(
        &self,
        function: &str,
        cycles: [Option<f64>; 2],
        second: bool,
    ) -> select::Choice {
        let names = self.candidates.map(str::to_string);
        select::Choice {
            function: function.to_string(),
            feature_set: self.pair_title,
            candidates: names.into_iter().zip(cycles).collect(),
            times: None,
            kept: usize::from(second),
        }
    }
}

/// One CPU feature set of design decision D6.
pub(crate) struct FeatureSet {
    /// The suffix of the symbols and the name of the listing folder.
    pub(crate) name: &'static str,
    /// The capability token type of `crates/sort-functions/sortnet-mlir`.
    pub(crate) token: &'static str,
    /// The feature set as the documentation names it.
    pub(crate) title: &'static str,
    /// The instruction-set family of the feature set, with its `llc` target flags.
    pub(crate) arch: Arch,
    /// The width of one vector register, in bits. It sets how many values a
    /// register holds, and so which network a function uses (design decision
    /// D1). The lowering takes its own register width from the row of the same
    /// feature set in the table of the dialect (`--sortnet-lower-cpu`), so a run
    /// that names one width here and another one there writes listings the checks
    /// of `cargo xtask gen` reject.
    pub(crate) register_bits: u16,
    /// The `llc` flags of the feature set. They name no extension beyond the ones the
    /// feature set's capability token tests, so that `llc` cannot emit an instruction
    /// the token does not prove. [`token_features`] reads the name of every feature
    /// they turn on, and `cargo xtask gen` writes a check of each into the bindings of
    /// an x86 feature set (design decision D6).
    pub(crate) llc: &'static [&'static str],
    /// The `-mcpu=` and `-mattr=` flags of the `llvm-mca` run that models the
    /// listings, or `None` for a feature set whose listings have no cycles per call.
    /// `llvm-mca` needs a scheduling model, so these name one real CPU, which
    /// the `-mcpu=` of `llc` deliberately does not: it names the oldest CPU that
    /// runs the code, so that the capability token proves it.
    pub(crate) mca: Option<&'static [&'static str]>,
    /// The masked move of design decisions D21 and D4: a load and a store that a
    /// mask register selects, so a listing reaches the first values of a slice of
    /// any length and any alignment. The pointer form of a family, the drop-in
    /// module, and the two extra forms of the key-value family stand at the
    /// feature sets that hold one: LLVM has no masked load at the others, and a
    /// listing there reads the slice one value at a time.
    pub(crate) masked_move: bool,
    /// The listing of another CPU feature set that this one may run in place of its
    /// own, or `None` where it runs its own listings alone (design decisions D23 and
    /// D27).
    pub(crate) delegate: Option<Delegate>,
    /// The features of the `-mattr=` flags that the capability token proves by
    /// reading `CPUID` itself, because `std::arch::is_x86_feature_detected` has
    /// no arm for them at this project's Rust version. The rest of them the token
    /// asks about by name. `llc` takes every name from the flags.
    /// [`token_features`] leaves these out of the checks it writes, and the test of
    /// this file fails when a feature of the flags reaches neither those checks nor
    /// this list.
    pub(crate) token_reads: &'static [&'static str],
    /// The register counts of the two top-k families of design decision D24 that the
    /// feature set builds, and no count where the feature set builds no function of
    /// the families. The constants of `catalog` that the rows name say how each list
    /// of counts was measured.
    pub(crate) topk_registers: &'static [u16],
    /// The key counts of the key-value family of design decision D18 at the feature
    /// set, and no count where the feature set holds no function of the family: the
    /// `llc` flags of the two feature sets of the 16-bit floats build one type alone
    /// (see [`FeatureSet::builds`]), and no key of the family is that type. The row
    /// of the AVX-512 feature set holds every count of [`catalog::KV_LENGTHS`], and
    /// the four rows below the AVX-512 row hold [`catalog::KV_NARROW_LENGTHS`]
    /// (design decisions D17, D18 and D21).
    pub(crate) kv_lengths: &'static [u16],
    /// Whether the package of the release carries the listings of the feature set.
    /// The package carries the feature set with the masked move, whose masked
    /// listings the two dispatchers of the drop-in sort call, and the four feature
    /// sets without a masked move, whose aligned listings the padded drop-in sorts
    /// call (design decisions D20, D21, D23 and D25). The two feature sets of the
    /// hardware compare of a 16-bit float of design decision D3 stay outside the
    /// package: no drop-in sort reaches the single type that either feature set
    /// builds.
    pub(crate) packaged: bool,
}

pub(crate) static FEATURE_SETS: [FeatureSet; 7] = [
    FeatureSet {
        name: "avx512",
        token: "Avx512",
        title: "AVX-512",
        arch: Arch::X86,
        // The pass lowers an array wider than one register one register at a
        // time, which keeps the shuffles of the cross-register compares down to
        // one per pair (design decision D5).
        register_bits: 512,
        // x86-64-v4 is AVX-512 F, CD, BW, DQ and VL. With VBMI added here, that
        // is the set Avx512::detect tests. Sapphire Rapids tuning still decides
        // the schedule, and -prefer-256-bit keeps 512-bit vectors whole.
        llc: &[
            "-mcpu=x86-64-v4",
            "-mattr=+avx512vbmi,-prefer-256-bit",
            "-mtune=sapphirerapids",
        ],
        mca: Some(&["-mcpu=sapphirerapids", "-mattr=-prefer-256-bit"]),
        masked_move: true,
        delegate: Some(Delegate {
            to: AVX2_SET,
            // The static model is not the machine: it named 37 %, 17 % and 11.5 %
            // for three listings the machine found 33 %, 4.6 % and 2.7 % faster.
            // The margin keeps a listing whose two modelled costs sit within that
            // overestimation from moving.
            margin: 0.05,
            when: StandsIn::Rename,
            mark: "AVX2 used",
            pair_title: X86_SETS_TITLE,
            candidates: ["the AVX-512 listing", "the AVX2 listing"],
        }),
        token_reads: &[],
        topk_registers: &catalog::TOPK_AVX512_REGISTERS,
        kv_lengths: &catalog::KV_LENGTHS,
        packaged: true,
    },
    FeatureSet {
        name: "avx512fp16",
        token: "Avx512Fp16",
        title: "AVX-512 FP16",
        arch: Arch::X86,
        register_bits: 512,
        // A layer of a float vector takes `arith.minnumf` and `arith.maxnumf`, and
        // with the FP16 feature on, LLVM lowers that pair to one `vminph` and one
        // `vmaxph` (design decision D3).
        // x86-64-v4 is AVX-512 F, CD, BW, DQ and VL. With VBMI and FP16 added
        // here, that is the set `Avx512Fp16::detect` tests, so `llc` emits no
        // instruction the token does not prove.
        llc: &[
            "-mcpu=x86-64-v4",
            "-mattr=+avx512vbmi,+avx512fp16,-prefer-256-bit",
            "-mtune=sapphirerapids",
        ],
        // Sapphire Rapids is the first family with AVX-512 FP16, so `llvm-mca`
        // models `vminph` and `vmaxph` there, and this machine runs them: the
        // model gives the instruction one uop, a latency of five and port 0,
        // where `vpminsd` gets a latency of one. The `-mcpu=` of `llc` still
        // names the baseline the token proves, because a baseline has no
        // scheduling model.
        mca: Some(&["-mcpu=sapphirerapids"]),
        masked_move: false,
        delegate: None,
        token_reads: &[],
        topk_registers: &[],
        kv_lengths: &[],
        packaged: false,
    },
    FeatureSet {
        name: "avx102",
        token: "Avx102",
        title: "AVX10.2",
        arch: Arch::X86,
        register_bits: 512,
        // The minimum and maximum of a `bf16` layer, `vminbf16` and `vmaxbf16`, are
        // AVX10.2 instructions, so only this feature set builds the type (design
        // decision D3).
        // The FP16 feature set's set, plus AVX10.2. Granite Rapids tuning decides the
        // schedule: it is the first family with AVX10.2, and the `-mcpu=` of
        // `llc` still names the baseline the token proves.
        llc: &[
            "-mcpu=x86-64-v4",
            "-mattr=+avx512vbmi,+avx512fp16,+avx10.2,-prefer-256-bit",
            "-mtune=graniterapids",
        ],
        // No cycles. Sapphire Rapids, the model `llvm-mca` would use here, has no
        // `vminbf16` or `vmaxbf16`: those are AVX10.2 instructions, and no CPU
        // this project runs has them. `llvm-mca` still prints a latency and a port
        // for them, without warning that the CPU it models cannot execute them. A
        // made-up latency would then choose the network, so the feature set keeps its
        // cycles cell empty. The cycles come from a machine with AVX10.2, through
        // `cargo xtask bench`.
        mca: None,
        masked_move: false,
        delegate: None,
        token_reads: &["avx10.2"],
        topk_registers: &[],
        kv_lengths: &[],
        packaged: false,
    },
    FeatureSet {
        name: "avx2",
        token: "Avx2",
        title: "AVX2",
        arch: Arch::X86,
        // The pass lowers an array wider than one register one register at a
        // time, which keeps the shuffles of the cross-register compares down to
        // one per pair (design decision D5). Where `llvm-mca` models that split
        // slower, the pass lowers the whole vector at once instead; the limits
        // of the split and their numbers sit in `lowerApply` there.
        register_bits: 256,
        llc: &["-mcpu=x86-64-v3"],
        // Alder Lake stands for Intel's client cores, which run this feature set, and
        // `llvm-mca` has a scheduling model for it. The `-mcpu=` of `llc`
        // cannot serve: it names the baseline that the capability token proves,
        // and a baseline has no scheduling model. Without a model the feature set
        // keeps its first candidate network.
        mca: Some(&["-mcpu=alderlake"]),
        masked_move: false,
        delegate: None,
        token_reads: &[],
        topk_registers: &catalog::TOPK_NARROW_X86_REGISTERS,
        kv_lengths: &catalog::KV_NARROW_LENGTHS,
        packaged: true,
    },
    FeatureSet {
        name: "sse42",
        token: "Sse42",
        title: "SSE4.2",
        arch: Arch::X86,
        // The pass lowers an array wider than one register one register at a time,
        // which keeps the shuffles of the cross-register compares down to one per
        // pair (design decision D5). Where `llvm-mca` models that split slower, the
        // pass lowers the whole vector at once instead; the limit of the split and
        // its numbers sit in `lowerApply` there.
        register_bits: 128,
        llc: &["-mcpu=x86-64-v2"],
        mca: None,
        masked_move: false,
        delegate: None,
        token_reads: &[],
        topk_registers: &catalog::TOPK_NARROW_X86_REGISTERS,
        kv_lengths: &catalog::KV_NARROW_LENGTHS,
        packaged: true,
    },
    FeatureSet {
        name: "neon",
        token: "Neon",
        title: "NEON",
        arch: Arch::Arm,
        // The 128-bit networks of the SSE4.2 feature set, which is what both Arm
        // feature sets lower (design decision D23).
        register_bits: 128,
        // `-mcpu=generic` is the baseline of the architecture, so the code runs
        // on every 64-bit Arm CPU. It names no feature, and NEON is always
        // there, so the feature set needs no extension beyond it. Neoverse V2 tuning
        // decides the schedule, as the AVX-512 feature set tunes for Sapphire Rapids.
        llc: &["-mcpu=generic", "-mtune=neoverse-v2"],
        // Cortex-X925 is the big core of the NVIDIA GB10, the machine that runs these
        // listings.
        mca: Some(&["-mcpu=cortex-x925"]),
        masked_move: false,
        delegate: None,
        token_reads: &[],
        topk_registers: &catalog::TOPK_ARM_REGISTERS,
        kv_lengths: &catalog::KV_NARROW_LENGTHS,
        packaged: true,
    },
    FeatureSet {
        name: "sve2",
        token: "Sve2",
        title: "SVE2",
        arch: Arch::Arm,
        register_bits: 128,
        // SVE2 is the one feature the feature set turns on, which is the set the
        // run-time check of the next job tests. The minimum of 128 bits lets
        // `llc` use the shortest code it can while the listing still runs at
        // every SVE vector length (design decision D23).
        llc: &[
            "-mattr=+sve2",
            "-aarch64-sve-vector-bits-min=128",
            "-mtune=neoverse-v2",
        ],
        mca: Some(&["-mcpu=cortex-x925"]),
        masked_move: false,
        delegate: Some(Delegate {
            to: NEON_SET,
            margin: 0.0,
            when: StandsIn::Call,
            mark: "NEON used",
            pair_title: ARM_SETS_TITLE,
            candidates: ["the NEON listing", "the SVE2 listing"],
        }),
        token_reads: &[],
        topk_registers: &catalog::TOPK_ARM_REGISTERS,
        kv_lengths: &catalog::KV_NARROW_LENGTHS,
        packaged: true,
    },
];

/// `delegation` returns the substitution of design decisions D23 and D27 that
/// `feature_set` made under the policy `policy`, or `None` when its row holds no
/// delegation or made it under the other policy.
pub(crate) fn delegation(feature_set: &FeatureSet, policy: StandsIn) -> Option<Delegate> {
    feature_set
        .delegate
        .filter(|delegate| delegate.when == policy)
}

/// `delegate_row` returns the CPU feature set whose listing the methods of `feature_set`
/// may call ([`StandsIn::Call`]), or `None` when the row of `feature_set` holds no such
/// delegation. A delegation names a feature set of [`FEATURE_SETS`], so the answer is one
/// of the rows, which is what a consumer that reads a folder of `generated/` or names a
/// listing needs beside the answer.
pub(crate) fn delegate_row(feature_set: &FeatureSet) -> Option<&'static FeatureSet> {
    delegation(feature_set, StandsIn::Call).map(|delegate| {
        FeatureSet::named(delegate.to).expect("a delegation names a CPU feature set of the table")
    })
}

/// `calling_row` returns the one CPU feature set that runs the listing of another
/// feature set in place of its own (design decision D23): the row whose delegation was
/// made under [`StandsIn::Call`]. The folder of `generated/asm/` that carries its name
/// holds the listings it wrote for itself, which is what [`with_own_listings`] reads.
pub(crate) fn calling_row() -> Option<&'static FeatureSet> {
    FEATURE_SETS
        .iter()
        .find(|feature_set| delegation(feature_set, StandsIn::Call).is_some())
}

/// `listing_row` returns the CPU feature set whose listing the method of `feature_set`
/// runs for `form` of `function`: that feature set's own row, or, where its row runs
/// another feature set's listing in place of its own and the run wrote no listing of
/// this form there, the row of the listing that stands in (design decision D23). Every
/// name a binding gives a listing comes from this answer, so a declaration and its
/// method cannot disagree about which listing the call runs.
pub(crate) fn listing_row<'a>(
    function: &catalog::Function,
    form: Form,
    feature_set: &'a FeatureSet,
) -> &'a FeatureSet {
    let Some(stand_in) = delegate_row(feature_set) else {
        return feature_set;
    };
    let own = function.own_listing_forms().unwrap_or_else(|| {
        panic!(
            "{} runs a listing of its own for no form of {}, because no run recorded \
             the listings it wrote for that function",
            feature_set.name, function.symbol
        )
    });
    if own.contains(&form) {
        feature_set
    } else {
        stand_in
    }
}

/// `with_own_listings` returns a copy of `functions` that carries, on each function, the
/// forms whose listing one of `files` names. The listing of a form no file names stands
/// in for it, and the method of that form calls the standing-in listing (design decision
/// D23). `files` are the listing files of the CPU feature set of [`calling_row`], as
/// `cargo xtask gen` names the files it wrote and `cargo xtask package` names those of
/// the folder it staged.
pub(crate) fn with_own_listings(
    functions: &[catalog::Function],
    files: &[PathBuf],
) -> Vec<catalog::Function> {
    let Some(caller) = calling_row() else {
        return functions.to_vec();
    };
    let stems: BTreeSet<&str> = files
        .iter()
        .filter(|file| file.extension().is_some_and(|ext| ext == "s"))
        .filter_map(|file| file.file_stem())
        .filter_map(|stem| stem.to_str())
        .collect();
    functions
        .iter()
        .cloned()
        .map(|mut function| {
            let own = function
                .forms(caller)
                .into_iter()
                .filter(|form| {
                    function
                        .listing(*form, caller)
                        .is_some_and(|listing| stems.contains(listing.stem().as_str()))
                })
                .collect();
            function.record_own_listing_forms(own);
            function
        })
        .collect()
}

impl FeatureSet {
    /// `named` returns the CPU feature set whose [`FeatureSet::name`] is `name`, or
    /// `None` when no feature set carries that name. A caller that cannot work
    /// without the feature set it asked for decides what its own missing answer
    /// means, which is why this answers `Option` and not a panic.
    pub(crate) fn named(name: &str) -> Option<&'static FeatureSet> {
        FEATURE_SETS
            .iter()
            .find(|feature_set| feature_set.name == name)
    }

    /// `row` returns the row of [`FEATURE_SETS`] whose [`FeatureSet::name`] is `name`
    /// and stops the run when none carries it. A table that describes a feature set
    /// names it with this rather than counting rows, so inserting or moving a row of
    /// [`FEATURE_SETS`] cannot lend the listings of another feature set to an entry
    /// that says which one it describes.
    pub(crate) fn row(name: &str) -> &'static FeatureSet {
        Self::named(name).unwrap_or_else(|| {
            panic!(
                "FEATURE_SETS holds no {name} feature set, so an entry that names it \
                 names no row of the table"
            )
        })
    }

    /// `builds` says whether the feature set generates functions for `element`.
    ///
    /// A type with a hardware minimum and maximum needs the feature that offers
    /// those two instructions, so only a feature set whose `llc` flags turn that feature
    /// on builds it. The pairing holds both ways: a feature set that turns on such a
    /// feature exists for that instruction, so it builds nothing else. Its code for
    /// any other type would be the AVX-512 feature set's code, byte for byte, under a
    /// second name.
    ///
    /// The one table of which type needs which feature is
    /// [`Element::hardware`], and the feature set names its features in its `llc` flags,
    /// which the test of the capability token also reads (design decision D6).
    pub(crate) fn builds(&self, element: Element) -> bool {
        match element.hardware() {
            Some(hardware) => self.turns_on(hardware.feature),
            None => !self.turns_on_any_hardware_minmax(),
        }
    }

    /// `mask_registers` tells whether a write to a mask register is one of the operations a
    /// layer costs at the feature set. A 512-bit x86 register has eight mask registers
    /// beside it, so the select of a layer writes one beside the vector work; a narrower
    /// register holds none, and the select costs vector work alone.
    pub(crate) fn mask_registers(&self) -> bool {
        self.register_bits == 512
    }

    /// `shares_masks` tells whether the run lowers at registers whose written select
    /// mask costs an operation of its own, which is where a layer that borrows the
    /// bits no pair of its layer decides saves an instruction. Only a feature set
    /// with a model can tell whether the borrowing pays, so a feature set without one
    /// lowers the plain form alone (design decision D22).
    pub(crate) fn shares_masks(&self) -> bool {
        self.mask_registers() && self.mca.is_some()
    }

    /// `mattr_entries` returns the entries of the `-mattr=` flags among the `llc` flags of
    /// the feature set, in their order. An entry names one feature, behind a `+` that
    /// turns it on or a `-` that turns it off. Every reader of those flags reads them
    /// through this one split.
    pub(crate) fn mattr_entries(&self) -> impl Iterator<Item = &'static str> {
        self.llc
            .iter()
            .filter_map(|flag| flag.strip_prefix("-mattr="))
            .flat_map(|attrs| attrs.split(','))
    }

    /// `turns_on` tells whether the `llc` flags of the feature set add the feature
    /// `feature` to the CPU its `-mcpu=` names.
    fn turns_on(&self, feature: &str) -> bool {
        self.mattr_entries()
            .any(|entry| entry.strip_prefix('+') == Some(feature))
    }

    /// `turns_on_any_hardware_minmax` tells whether the feature set adds the feature of
    /// any element type that has a hardware minimum and maximum. Such a feature set
    /// exists for that instruction, and builds only the types that need it.
    fn turns_on_any_hardware_minmax(&self) -> bool {
        Element::ALL
            .iter()
            .filter_map(|element| element.hardware())
            .any(|hardware| self.turns_on(hardware.feature))
    }
}
