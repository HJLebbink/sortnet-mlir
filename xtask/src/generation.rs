//! `cargo xtask gen` (design decision D7) builds every generated file in memory,
//! writes them, and deletes the files it no longer makes.
//!
//! Every generated file lies in the folder `generated/`, and nothing else
//! does (design decision D16). Any file there that `gen` does not make is stale.
//!
//! A run first lowers every function at every feature set, every candidate network
//! where a choice is made, and then keeps one candidate of each and makes the
//! files (design decision D22). The dynamic selection times the candidates
//! between those two steps, so it lowers each candidate once.
//!
//! With `--filter REGEX`, a run lowers and writes only the functions whose
//! symbol matches that case-insensitive regular expression. It then writes no
//! aggregate file and deletes no file: both need the whole catalog, so only a
//! run without a filter refreshes them.
//!
//! What each tool of the lowering writes is kept for the next run in a folder
//! outside the repository (see [`crate::cache`]), which a run of `--no-cache`
//! ignores. Neither the folder nor an entry of it takes part in what the run
//! writes; a run reads back only the text that the same tool wrote for the same
//! input under the same flags.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;

use crate::cache::{Cache, Holder, Stage, cached};
use crate::catalog::{Element, Form};
use crate::progress::Progress;
use crate::select::Selection;
use crate::toolchain::{self, Cuda, RUSTFMT, RUSTFMT_FLAGS, Toolchain, run_command};
use crate::{
    bench, bindings, build_script, catalog, counts, dynamic, gpu, ktop, listing, mca, select,
};

/// The options of `cargo xtask gen`. The two selection flags say how to pick
/// among the candidate networks of a function (design decision D22). `--filter`
/// limits the run to a subset of the functions. The two of `--verbose` and
/// `--quiet` set how much the run tells: `--verbose` names each function as the
/// lowering of it starts and each file as it writes it, and `--quiet` prints
/// nothing of the work itself.
#[derive(clap::Args, Default)]
pub(crate) struct Args {
    /// Keep the candidate that `llvm-mca` models fastest. This is the default.
    #[arg(short, long, conflicts_with = "dynamic_select")]
    static_select: bool,
    /// Time every candidate on this machine first, and write the winners into
    /// the selection file of the processor (design decision D22).
    #[arg(short, long)]
    dynamic_select: bool,
    /// Name each function as its lowering starts, and every generated file as it
    /// is written, one path per line.
    #[arg(long, short)]
    verbose: bool,
    /// Print nothing of the work itself: no progress line, no file paths, and no
    /// summary of what was written. Warnings and errors still print, because they
    /// ask something of the reader.
    #[arg(long, short, conflicts_with = "verbose")]
    quiet: bool,
    /// Generate only the functions whose symbol matches the case-insensitive
    /// regular expression REGEX, such as `u32_16` or `^sortnet_sort_u.*_asc$`.
    /// The aggregate files (the Rust bindings, the instruction counts, the
    /// selection table and the candidate listings) and the removal of stale
    /// files need every function, so a filtered run writes none of them. Run
    /// `cargo xtask gen` without `--filter` to refresh those and to drop files
    /// of functions the catalog no longer holds.
    #[arg(
        short = 'f',
        long,
        value_name = "REGEX",
        conflicts_with = "dynamic_select"
    )]
    filter: Option<String>,
    /// Generate only the listings of the named CPU feature set. Repeat the flag to
    /// name more than one. The name is the one the folder of the feature set carries
    /// under `generated/asm/`, such as `avx512` or `sve2`; the title of a feature set
    /// works too, so `--feature-set AVX-512` names the same one as `--feature-set
    /// avx512`. An unknown name is an error that lists the ones there are. The
    /// aggregate files (the Rust bindings, the instruction counts, the selection
    /// table and the candidate listings) and the removal of stale files need every
    /// feature set, so a run that names one writes none of them. A run that names one
    /// feature set cannot decide the two choices that compare the listings of two
    /// feature sets: the AVX2 listing at the AVX-512 feature set (design decision D27)
    /// and the shared Arm listings (design decision D23).
    #[arg(
        long = "feature-set",
        value_name = "FEATURE_SET",
        value_parser = feature_set_of,
        conflicts_with = "dynamic_select"
    )]
    feature_sets: Vec<&'static FeatureSet>,
    /// Lower every function through the tools again, instead of reading back the
    /// result an earlier run kept for the same tool, the same flags and the same
    /// input text.
    #[arg(long)]
    no_cache: bool,
    /// Keep the toolchain results of the run in FOLDER instead of in the
    /// `gen-cache` folder beside the dialect build folder. The folder is taken as
    /// it stands, and it holds nothing the repository needs: deleting it costs a
    /// run its speed and nothing else.
    #[arg(long, value_name = "FOLDER")]
    gen_cache: Option<PathBuf>,
    /// Print what the run spent its time on: the wall time of the lowering, the
    /// ten functions that took the longest of it, and how long one function was
    /// still lowering while no other thread had work left. The seconds each tool
    /// ran stand in the cache lines that the run prints either way.
    #[arg(long)]
    timings: bool,
    /// The folder of the LLVM and MLIR toolchain, shared with every command that
    /// runs a tool of it.
    #[command(flatten)]
    llvm: crate::cli::LlvmRoot,
    /// The folder of the CUDA toolkit, shared with every command that locates one.
    #[command(flatten)]
    cuda: crate::cli::CudaHome,
}

impl Args {
    /// The full run that `cargo xtask package` needs: every function at every feature
    /// set, the static choice, and no filter. Every other flag stands at its default,
    /// which keeps the progress line: the run takes minutes, and the person packaging
    /// the crate is watching it. The toolchain is the one `llvm_root` names, and the
    /// CUDA toolkit the one `cuda_home` names.
    pub(crate) fn full(llvm_root: Option<PathBuf>, cuda_home: Option<PathBuf>) -> Self {
        Self {
            llvm: crate::cli::LlvmRoot { llvm_root },
            cuda: crate::cli::CudaHome { cuda_home },
            ..Self::default()
        }
    }

    /// `selection` is the way to choose among candidates that the flags name.
    fn selection(&self) -> Selection {
        if self.dynamic_select {
            Selection::Dynamic
        } else {
            Selection::Static
        }
    }

    /// `covers_all` tells whether the run holds every function at every feature set,
    /// which the aggregate files and the removal of stale files need.
    fn covers_all(&self) -> bool {
        self.filter.is_none() && self.feature_sets.is_empty()
    }
}

/// `feature_set_of` resolves a `--feature-set` argument to its row of
/// [`FEATURE_SETS`]. The comparison ignores the case and the `-` and space that a
/// title has, so `avx512`, `AVX512` and `AVX-512` name the same feature set. An
/// argument that names no feature set is an error that lists the names there are.
fn feature_set_of(text: &str) -> Result<&'static FeatureSet, String> {
    let wanted = normalize_feature_set_name(text);
    match FEATURE_SETS.iter().find(|feature_set| {
        wanted == normalize_feature_set_name(feature_set.name)
            || wanted == normalize_feature_set_name(feature_set.title)
    }) {
        Some(feature_set) => Ok(feature_set),
        None => Err(format!(
            "{text} names no CPU feature set. The feature sets are {}.",
            FEATURE_SETS
                .iter()
                .map(|feature_set| feature_set.name)
                .collect::<Vec<_>>()
                .join(", ")
        )),
    }
}

/// `normalize_feature_set_name` returns the form of a feature-set name that
/// [`feature_set_of`] compares: lower case, without the `-` and space of a title.
fn normalize_feature_set_name(text: &str) -> String {
    text.chars()
        .filter(|c| *c != '-' && *c != ' ')
        .flat_map(char::to_lowercase)
        .collect()
}

/// `keeps` tells whether a run that named the feature sets of `only` lowers listings
/// at `feature_set`. An empty `only` keeps every feature set of a function. Both
/// [`lower_function`] and [`listing_units`] filter with this one rule, so the
/// progress line cannot count work the run does not do.
fn keeps(feature_set: &FeatureSet, only: &[&'static FeatureSet]) -> bool {
    only.is_empty() || only.iter().any(|kept| kept.name == feature_set.name)
}

/// The two choices among candidate networks that compare the listings of two feature
/// sets, each with the pair of feature sets it needs.
const CHOICES_ACROSS_FEATURE_SETS: [(&str, &str, &str); 2] = [
    (
        AVX2_SET,
        AVX512_SET,
        "the AVX2 listing at the AVX-512 feature set (design decision D27)",
    ),
    (
        NEON_SET,
        SVE2_SET,
        "the two Arm listings that share one file (design decision D23)",
    ),
];

/// `warn_unmade_choices` warns about a choice between two listings that the run
/// cannot make, because [`CHOICES_ACROSS_FEATURE_SETS`] names two feature sets and
/// `only` leaves one of them out. The run still writes the listings of the feature
/// sets it lowers, and the generated files keep the answer of the last full run. A
/// warning, so it goes to standard error and survives `--quiet`: the reader may
/// otherwise take a partial run for a full one.
fn warn_unmade_choices(only: &[&'static FeatureSet]) {
    if only.is_empty() {
        return;
    }
    let holds = |name: &str| only.iter().any(|feature_set| feature_set.name == name);
    let unanswered: Vec<&str> = CHOICES_ACROSS_FEATURE_SETS
        .iter()
        .filter(|(first, second, _)| {
            (holds(first) || holds(second)) && !(holds(first) && holds(second))
        })
        .map(|(_, _, decision)| *decision)
        .collect();
    if unanswered.is_empty() {
        return;
    }
    anstream::eprintln!(
        "warning: this run makes no choice between {}, because it lowers one feature set \
         of each pair. The generated files keep the answer of the last full run. Run \
         cargo xtask gen without --feature-set to make {} again.",
        unanswered.join(" and "),
        if unanswered.len() == 1 { "it" } else { "them" },
    );
}

/// The one folder that holds every generated file.
const GENERATED: &str = "generated";
/// Stages 1, 3 and 4 of D7.
pub(crate) const MLIR_DIR: &str = "generated/mlir";
/// The listings, one folder per CPU feature set.
pub(crate) const ASM_DIR: &str = "generated/asm";
/// The folder of the generated Rust files.
const RUST_DIR: &str = "generated/rust";
/// One line per function, included by the execution checks and the benchmark.
const SORT_FUNCTIONS_RS: &str = "generated/rust/sort_functions.rs";
/// One line per multi function, included by the execution checks.
const MULTI_FUNCTIONS_RS: &str = "generated/rust/multi_functions.rs";
/// One line per function of the drop-in sort, included by the check that no
/// masked listing moves a value outside the slice (design decision D21).
const DROP_IN_FUNCTIONS_RS: &str = "generated/rust/drop_in_functions.rs";
/// One line per function of the top-k family of design decision D24, included by
/// the check that each answers with the largest values of its array.
const TOPK_FUNCTIONS_RS: &str = "generated/rust/topk_functions.rs";
/// One line per function of the same family that answers with the smallest values
/// of its array, included by the check of those forms.
const TOPK_SMALLEST_FUNCTIONS_RS: &str = "generated/rust/topk_smallest_functions.rs";
/// One line per function of the top-k family that has the pointer form of design
/// decision D21, included by the check that the masked listing answers from the
/// values it is given and reads no byte beside them.
const TOPK_POINTER_FUNCTIONS_RS: &str = "generated/rust/topk_pointer_functions.rs";
/// One line per function of the top-k family that has the multi form of design
/// decision D17, included by the check of that form.
const TOPK_MULTI_FUNCTIONS_RS: &str = "generated/rust/topk_multi_functions.rs";
/// The list the execution checks of the key-value family of design decision D18
/// include, one line per function that sorts integer keys. The benchmark reads
/// this list too, because its row beside a listing sorts `(key, value)` pairs with
/// Rust, which needs keys that are `Ord`.
const KV_FUNCTIONS_RS: &str = "generated/rust/kv_functions.rs";
/// The list the execution checks of the same family include for the functions that
/// sort float keys, one line per function (design decisions D18 and D3).
const KV_FLOAT_FUNCTIONS_RS: &str = "generated/rust/kv_float_functions.rs";
/// The list the stability checks of the stable key-value family include, one line per
/// function (design decision D18). The release holds no listing of the family, so no
/// package copies this file (design decision D25).
const KVS_FUNCTIONS_RS: &str = "generated/rust/kvs_functions.rs";
/// The list the execution checks of the two extra forms of the key-value family
/// include, one line per function whose pointer form and multi form the run builds
/// (design decisions D17, D18 and D21).
const KV_FORM_FUNCTIONS_RS: &str = "generated/rust/kv_form_functions.rs";
/// The list the execution checks of the top-k family that carries values include,
/// one line per function that answers with the `k` largest keys (design decisions D24
/// and D18).
const TOPK_KV_FUNCTIONS_RS: &str = "generated/rust/topk_kv_functions.rs";
/// The list the execution checks of the same family include for the functions that
/// answer with the `k` smallest keys, one line per function.
const TOPK_KV_SMALLEST_FUNCTIONS_RS: &str = "generated/rust/topk_kv_smallest_functions.rs";
/// The list the execution checks of the merge family include, one line per function
/// that merges two sorted arrays into the array of the caller's own.
const MERGE_FUNCTIONS_RS: &str = "generated/rust/merge_functions.rs";
/// The dispatchers of the drop-in sort, included by `crates/sort-functions/sortnet-mlir`.
const DISPATCH_RS: &str = "generated/rust/dispatch.rs";
/// The element types of the drop-in sort, one per line of the `element_sort!`
/// call `crates/sort-functions/sortnet-mlir/src/dropin.rs` includes, each beside the dispatcher and
/// the reference sort of its type, and the largest length a listing holds (design
/// decision D21).
const DISPATCH_STUB_RS: &str = "generated/rust/dispatch_stub.rs";
/// One line per element type and size that an arm of the drop-in dispatchers calls,
/// included by the check that the masked listings of the run are exactly those
/// (`crates/sort-functions/sortnet-mlir/tests/listings.rs`, design decisions D21 and D25).
const DROP_IN_CALLS_RS: &str = "generated/rust/drop_in_calls.rs";
/// The dispatchers of the key-value drop-in sort of design decision D21, which the key
/// and the value beside it go to together. `crates/sort-functions/sortnet-mlir/src/kvdropin.rs` includes the
/// file as its `kv_dispatch` module.
const KV_DISPATCH_RS: &str = "generated/rust/kv_dispatch.rs";
/// The pairs of the key-value drop-in sort, one per line of the `sort_kv_pairs!` call
/// `crates/sort-functions/sortnet-mlir/src/kvdropin.rs` includes, each beside its dispatcher, the compare that
/// orders its keys and the two keys that sort last (design decision D21).
const KV_DISPATCH_STUB_RS: &str = "generated/rust/kv_dispatch_stub.rs";
/// The two arrays of CPU feature set names, one per instruction-set family, which
/// the checks of the listings walk folder by folder
/// (`crates/sort-functions/sortnet-mlir/tests/listings.rs`).
const FEATURE_SET_NAMES_RS: &str = "generated/rust/feature_set_names.rs";
/// The table of CPU feature sets that `sortnet_testkit::offer_at!` reads, one arm per
/// row of [`FEATURE_SETS`] (`crates/tools/sortnet-testkit/src/offer.rs`).
const OFFER_TABLE_RS: &str = "generated/rust/offer_table.rs";
/// The version that wrote the files beside it, on one line. Every build script
/// that copies a generated file compares that line with its own crate version.
const VERSION_TXT: &str = "generated/rust/version.txt";
const COUNTS_MD: &str = "generated/instruction-counts.md";
/// The candidate networks of each function and the one kept (design decision
/// D22).
const SELECTION_MD: &str = "generated/selection.md";
/// The candidate listings that the timing program of `crates/tools/sortnet-select`
/// assembles, and the list of them. They are empty unless `cargo xtask gen
/// --dynamic-select` is timing (design decision D22).
const CANDIDATES_S: &str = "generated/select/candidates.s";
const CANDIDATES_RS: &str = "generated/select/candidates.rs";

/// Lowers the `vector`, `arith`, `memref` and `func` ops to the LLVM dialect.
/// The bare-pointer convention passes a `memref` argument as one pointer.
pub(crate) const MLIR_TO_LLVM: [&str; 5] = [
    "--convert-vector-to-llvm",
    "--finalize-memref-to-llvm",
    "--convert-arith-to-llvm",
    "--convert-func-to-llvm=use-bare-ptr-memref-call-conv=1",
    "--reconcile-unrealized-casts",
];

/// The passes of [`MLIR_TO_LLVM`] plus the two the multi form needs. The multi
/// form walks its arrays with an `scf.for`, so the loop has to become branches
/// and those have to reach the LLVM dialect. The two passes sit before the
/// `arith` conversion, which then sees the index arithmetic that the loop
/// brings with it. The aligned and drop-in forms sort one array and hold no
/// loop, so their pipeline stays as it was: adding `--convert-cf-to-llvm` there
/// would make the `llvm` dialect available to every pass of the pipeline and
/// change their checks of the input (see `sortnet-opt --verify-each`).
pub(crate) const MLIR_TO_LLVM_MULTI: [&str; 7] = [
    "--convert-vector-to-llvm",
    "--finalize-memref-to-llvm",
    "--convert-scf-to-cf",
    "--convert-cf-to-llvm",
    "--convert-arith-to-llvm",
    "--convert-func-to-llvm=use-bare-ptr-memref-call-conv=1",
    "--reconcile-unrealized-casts",
];

/// The `llc` flags of every feature set, of every instruction set. The target flags
/// come from [`Arch`] and from the feature set.
pub(crate) const LLC_COMMON: [&str; 1] = ["-O3"];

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
    /// free of the AT&T punctuation that reads as noise.
    pub(crate) fn common(self) -> &'static [&'static str] {
        match self {
            Arch::X86 => &["-x86-asm-syntax=intel"],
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

    /// `timed_here` tells whether the timing program of the dynamic selection
    /// (design decision D22) can run the listings of this family. That program
    /// runs on the x86-64 machine that runs `cargo xtask gen`, so the Arm
    /// feature sets stay out of its table.
    pub(crate) fn timed_here(self) -> bool {
        self == Arch::X86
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

/// `llc_flags` returns the flags of the `llc` run that lowers `feature_set`: the
/// common flags, the target flags of its family, and the feature set's own.
pub(crate) fn llc_flags(feature_set: &FeatureSet) -> Vec<&'static str> {
    let mut flags = LLC_COMMON.to_vec();
    flags.push(feature_set.arch.triple());
    flags.extend_from_slice(feature_set.arch.common());
    flags.extend_from_slice(feature_set.llc);
    flags
}

/// `pass_flags` returns the `--sortnet-to-vector` run of `feature_set`: its register
/// width and the LLVM workarounds its row asks for. The width is named once, by
/// [`FeatureSet::register_bits`], so the `sortnet-opt` run that writes a listing and
/// the `llvm-mca` run that models it (design decision D22) cannot name two different
/// widths, which would rank a lowering the run never used.
pub(crate) fn pass_flags(feature_set: &FeatureSet) -> String {
    let mut options = Vec::new();
    if feature_set.avx512_permute {
        options.push("avx512-permute=true".to_string());
    }
    if feature_set.avx512_hide_mask {
        options.push("avx512-hide-mask=true".to_string());
    }
    options.push(format!("register-bits={}", feature_set.register_bits));
    format!("--sortnet-to-vector={}", options.join(" "))
}

/// The features that the `-mcpu=` baseline of an x86 feature set stands for, in the names
/// `std::arch::is_x86_feature_detected!` takes. LLVM defines these levels, and this is the
/// project's one copy of the instruction-set names behind them. A level adds its own
/// features to the level below it, because a CPU of one level runs the levels below it as
/// well, so a row of [`FEATURE_SETS`] names its own level alone. The names of a level are
/// the features a listing of that level may hold an instruction of, so each of them has to
/// reach one check that [`token_features`] writes.
const X86_64_LEVELS: [(&str, &[&str]); 3] = [
    (
        "x86-64-v2",
        &["sse3", "ssse3", "sse4.1", "sse4.2", "popcnt", "cmpxchg16b"],
    ),
    (
        "x86-64-v3",
        &[
            "avx", "avx2", "bmi1", "bmi2", "f16c", "fma", "lzcnt", "movbe",
        ],
    ),
    (
        "x86-64-v4",
        &["avx512f", "avx512bw", "avx512cd", "avx512dq", "avx512vl"],
    ),
];

/// `token_features` returns every feature the capability token of the x86 feature set
/// `feature_set` has to prove: the features that its `-mcpu=` baseline stands for and the
/// ones its `-mattr=` flags turn on, less the ones `-mattr=` turns off and the ones the
/// token reads from `CPUID` itself ([`FeatureSet::token_reads`]). `cargo xtask gen` writes
/// one check of every name into the bindings of the feature set, which its `detect` runs,
/// so a listing holds no instruction of a feature the token leaves unproven (design decision
/// D6, `docs/design-rules.md` rule 8). The order is that of the levels and then of the
/// flags, so the checks read from the oldest feature to the newest.
///
/// An entry of a `-mattr=` list that begins with `-` names a feature to turn off.
/// `-prefer-256-bit` is such an entry, and it names no instruction set, so it removes no
/// name here.
pub(crate) fn token_features(feature_set: &FeatureSet) -> Vec<&'static str> {
    assert_eq!(
        feature_set.arch,
        Arch::X86,
        "{} is no x86 feature set, so no flag of its row names a feature its token asks \
         the processor about",
        feature_set.name
    );
    let cpu = feature_set
        .llc
        .iter()
        .find_map(|flag| flag.strip_prefix("-mcpu="))
        .unwrap_or_else(|| panic!("{} names no -mcpu= baseline", feature_set.name));
    let level = X86_64_LEVELS
        .iter()
        .position(|(name, _)| *name == cpu)
        .unwrap_or_else(|| {
            panic!(
                "-mcpu={cpu} of the {} feature set stands for features that \
                    X86_64_LEVELS does not hold, so no capability token could prove \
                    them",
                feature_set.name
            )
        });
    let mut names: Vec<&'static str> = X86_64_LEVELS[..level + 1]
        .iter()
        .flat_map(|(_, features)| features.iter().copied())
        .collect();
    for entry in feature_set.mattr_entries() {
        match entry.strip_prefix('-') {
            Some(removed) => names.retain(|held| *held != removed),
            None => {
                let added = entry.strip_prefix('+').unwrap_or(entry);
                if !feature_set.token_reads.contains(&added) && !names.contains(&added) {
                    names.push(added);
                }
            }
        }
    }
    names
}

/// The listing of another CPU feature set that this one may run in place of its own
/// (design decisions D23 and D27). One row of [`FEATURE_SETS`] holds at most one.
#[derive(Clone, Copy)]
pub(crate) struct Delegate {
    /// The [`FeatureSet::name`] of the feature set whose listing may stand in.
    to: &'static str,
    /// The share of the modelled cycles that listing must save before this feature
    /// set takes it. Zero means any saving, and the same code never counts.
    margin: f64,
    /// What the run does with a listing that stands in.
    pub(crate) when: StandsIn,
    /// The cell `generated/instruction-counts.md` writes for a row that took it.
    pub(crate) mark: &'static str,
    /// The title of the row of `generated/selection.md` that names the choice.
    pair_title: &'static str,
    /// The two candidate words of that row, in the order its kept cell counts them.
    candidates: [&'static str; 2],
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
    fn stands_in(&self, own: Option<f64>, other: Option<f64>, same_code: bool) -> bool {
        !same_code
            && matches!(
                (own, other),
                (Some(own), Some(other)) if other < own * (1.0 - self.margin)
            )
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
    /// D1). [`pass_flags`] writes it into the run that lowers the feature set,
    /// so the model of a listing and the listing share one width.
    pub(crate) register_bits: u16,
    /// Whether the run calls an x86 permute where LLVM 23.1.3 lowers a shuffle
    /// slowly, which is the `avx512-permute` option of the pass.
    pub(crate) avx512_permute: bool,
    /// Whether the run hides a select mask that LLVM 23.1.3 turns into a
    /// shuffle, which is the `avx512-hide-mask` option of the pass.
    pub(crate) avx512_hide_mask: bool,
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
    /// Whether a write to a mask register is one of the operations a layer costs
    /// here. A 512-bit x86 register has eight of them, so the select of a layer
    /// writes one of them beside its vector work; a narrower register holds none,
    /// and its select costs vector work alone.
    pub(crate) mask_registers: bool,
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
}

/// The `-iterations=` flag of `llvm-mca`: the calls one run models.
const MCA_ITERATIONS: &str = "-iterations=100";

/// The pass option that lets a layer take the bits no pair of its layer decides
/// from a select mask the run already writes, with the value a run that tries the
/// sharing gives it. [`FeatureSet::pass_with_shared_masks`] joins it to the pass
/// string of a feature set that lowers at 512-bit registers, where a written mask
/// costs an operation of its own. The pass reads the option and is off without it.
const SHARE_SELECT_MASKS: &str = "share-select-masks=true";

/// One candidate the run lowers at one CPU feature set: a candidate network of the
/// function beside the answer it gives to [`SHARE_SELECT_MASKS`]. A feature set
/// whose [`FeatureSet::shares_masks`] says false lowers the plain answer alone; one
/// with a model lowers both, so that the choice of design decision D22 reads the two
/// listings of the network.
#[derive(Clone, Copy)]
pub(crate) struct Candidate<'a> {
    pub(crate) variant: &'a catalog::Variant,
    pub(crate) shares: bool,
}

/// The Arm feature set that every 64-bit Arm CPU runs, and whose listing the package
/// always ships (design decision D23).
pub(crate) const NEON_SET: &str = "neon";
/// The Arm feature set that only a CPU with SVE2 runs, and whose listing the package
/// ships only where it beats the NEON listing (design decision D23).
pub(crate) const SVE2_SET: &str = "sve2";
/// The `FeatureSet::title` of a row of `generated/selection.md` that chooses between
/// the two Arm listings of one form of a function.
const ARM_SETS_TITLE: &str = "NEON and SVE2";

/// The x86 feature set of 256-bit registers, named by its [`FeatureSet::name`]. Its
/// listing may stand at the AVX-512 feature set, where the model makes it the faster
/// of the two (design decision D27).
const AVX2_SET: &str = "avx2";
/// The AVX-512 feature set, named by its [`FeatureSet::name`]. The choice of design
/// decision D27 weighs its listing against that of [`AVX2_SET`], and a listing the
/// model makes the cheaper of the two stands at this feature set.
const AVX512_SET: &str = "avx512";
/// The `FeatureSet::title` of a row of `generated/selection.md` that chooses which
/// of the two x86 listings stands at the AVX-512 feature set.
const X86_SETS_TITLE: &str = "AVX-512 and AVX2";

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
        // The pass calls an x86 permute where LLVM 23.1.3 lowers a shuffle
        // slowly, and hides the select masks that LLVM 23.1.3 turns into a
        // shuffle (`docs/llvm-workarounds.md`).
        avx512_permute: true,
        avx512_hide_mask: true,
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
        mask_registers: true,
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
    },
    FeatureSet {
        name: "avx512fp16",
        token: "Avx512Fp16",
        title: "AVX-512 FP16",
        arch: Arch::X86,
        register_bits: 512,
        // The AVX-512 feature set's pass options: the same LLVM workarounds and the
        // same register split apply. A layer of a float vector takes
        // `arith.minnumf` and `arith.maxnumf`, and with the FP16 feature on,
        // LLVM lowers that pair to one `vminph` and one `vmaxph` (design decision
        // D3).
        avx512_permute: true,
        avx512_hide_mask: true,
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
        mask_registers: true,
        delegate: None,
        token_reads: &[],
    },
    FeatureSet {
        name: "avx102",
        token: "Avx102",
        title: "AVX10.2",
        arch: Arch::X86,
        register_bits: 512,
        // The AVX-512 feature set's pass options again. The minimum and maximum of a
        // `bf16` layer, `vminbf16` and `vmaxbf16`, are AVX10.2 instructions, so
        // only this feature set builds the type (design decision D3).
        avx512_permute: true,
        avx512_hide_mask: true,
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
        mask_registers: true,
        delegate: None,
        token_reads: &["avx10.2"],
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
        avx512_permute: false,
        avx512_hide_mask: false,
        llc: &["-mcpu=x86-64-v3"],
        // Alder Lake stands for Intel's client cores, which run this feature set, and
        // `llvm-mca` has a scheduling model for it. The `-mcpu=` of `llc`
        // cannot serve: it names the baseline that the capability token proves,
        // and a baseline has no scheduling model. Without a model the feature set
        // keeps its first candidate network.
        mca: Some(&["-mcpu=alderlake"]),
        masked_move: false,
        mask_registers: false,
        delegate: None,
        token_reads: &[],
    },
    FeatureSet {
        name: "sse42",
        token: "Sse42",
        title: "SSE4.2",
        arch: Arch::X86,
        // The three 128-bit feature sets lower with one pass string, which a test of
        // this file asserts. The pass lowers an array wider than one register
        // one register at a time, which keeps the shuffles of the cross-register
        // compares down to one per pair (design decision D5). Where `llvm-mca`
        // models that split slower, the pass lowers the whole vector at once
        // instead; the limit of the split and its numbers sit in `lowerApply`
        // there.
        register_bits: 128,
        avx512_permute: false,
        avx512_hide_mask: false,
        llc: &["-mcpu=x86-64-v2"],
        mca: None,
        masked_move: false,
        mask_registers: false,
        delegate: None,
        token_reads: &[],
    },
    FeatureSet {
        name: "neon",
        token: "Neon",
        title: "NEON",
        arch: Arch::Arm,
        // The 128-bit networks of the SSE4.2 feature set, which is what both Arm
        // feature sets lower (design decision D23).
        register_bits: 128,
        avx512_permute: false,
        avx512_hide_mask: false,
        // `-mcpu=generic` is the baseline of the architecture, so the code runs
        // on every 64-bit Arm CPU. It names no feature, and NEON is always
        // there, so the feature set needs no extension beyond it. Neoverse V2 tuning
        // decides the schedule, as the AVX-512 feature set tunes for Sapphire Rapids.
        llc: &["-mcpu=generic", "-mtune=neoverse-v2"],
        // Cortex-X925 is the big core of the NVIDIA GB10, the machine that runs these
        // listings.
        mca: Some(&["-mcpu=cortex-x925"]),
        masked_move: false,
        mask_registers: false,
        delegate: None,
        token_reads: &[],
    },
    FeatureSet {
        name: "sve2",
        token: "Sve2",
        title: "SVE2",
        arch: Arch::Arm,
        register_bits: 128,
        avx512_permute: false,
        avx512_hide_mask: false,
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
        mask_registers: false,
        delegate: Some(Delegate {
            to: NEON_SET,
            margin: 0.0,
            when: StandsIn::Call,
            mark: "NEON used",
            pair_title: ARM_SETS_TITLE,
            candidates: ["the NEON listing", "the SVE2 listing"],
        }),
        token_reads: &[],
    },
];

/// What one CPU feature set answers for the two families that build their functions
/// at some of the feature sets: the top-k family of design decision D24 and the
/// key-value family of design decision D18. What a feature set builds of a family is
/// measured per feature set too, so the register counts of the top-k family and the
/// key counts of the key-value family stand with those two families in `catalog.rs`,
/// keyed by the same [`FamilyRow::feature_set`] row.
pub(crate) struct FamilyRow {
    /// The [`FeatureSet::name`] of the row of [`FEATURE_SETS`] this one answers for.
    pub(crate) feature_set: &'static str,
    /// Whether the top-k families of design decision D24 build their functions here.
    /// The two feature sets that exist for the hardware compare of a 16-bit float
    /// hold no function of either family: those families compare none of their types
    /// (design decision D6). The AVX-512 feature set heads the five that do. The two
    /// Arm feature sets lower the 128-bit networks of the SSE4.2 feature set, and the
    /// run keeps the SVE2 listing of a shape alone where `llvm-mca` models it faster
    /// than the NEON listing of it (design decision D23).
    pub(crate) topk: bool,
    /// Whether the key-value family of design decision D18 builds its functions here.
    /// The two feature sets of the 16-bit floats hold none of it: their `llc` flags
    /// turn on the minimum and the maximum of one type, so they build that type alone
    /// (see [`FeatureSet::builds`]), and no key of the family is such a type.
    pub(crate) key_value: bool,
}

/// One row per CPU feature set of [`FEATURE_SETS`], in its order. The order of the
/// two tables a family measures in `catalog.rs` follows from this one. A feature set
/// that holds no function of a family says so with `false`, which is an answer and
/// not a typo.
pub(crate) static FAMILY_ROWS: [FamilyRow; 7] = [
    FamilyRow {
        feature_set: "avx512",
        topk: true,
        key_value: true,
    },
    FamilyRow {
        feature_set: "avx512fp16",
        topk: false,
        key_value: false,
    },
    FamilyRow {
        feature_set: "avx102",
        topk: false,
        key_value: false,
    },
    FamilyRow {
        feature_set: "avx2",
        topk: true,
        key_value: true,
    },
    FamilyRow {
        feature_set: "sse42",
        topk: true,
        key_value: true,
    },
    FamilyRow {
        feature_set: "neon",
        topk: true,
        key_value: true,
    },
    FamilyRow {
        feature_set: "sve2",
        topk: true,
        key_value: true,
    },
];

/// `family_row` returns the row of [`FAMILY_ROWS`] of `feature_set`, which is the
/// answer that feature set gives the two families. Every caller draws its argument
/// from [`FEATURE_SETS`], where each of the seven stands once, so a missing row is a
/// mistake in this table and not a case a caller handles.
pub(crate) fn family_row(feature_set: &FeatureSet) -> &'static FamilyRow {
    FAMILY_ROWS
        .iter()
        .find(|row| row.feature_set == feature_set.name)
        .expect("FAMILY_ROWS holds a row of every CPU feature set")
}

/// `delegation` returns the substitution of design decisions D23 and D27 that
/// `feature_set` made under the policy `policy`, or `None` when its row holds no
/// delegation or made it under the other policy.
pub(crate) fn delegation(feature_set: &FeatureSet, policy: StandsIn) -> Option<Delegate> {
    feature_set
        .delegate
        .filter(|delegate| delegate.when == policy)
}

/// `delegate_row` returns the CPU feature set whose listing may take the place of
/// `feature_set`'s own under the policy `policy`, or `None` when its row holds no
/// delegation made under that policy. A delegation names a feature set of
/// [`FEATURE_SETS`], so the answer is one of its rows, which is what a consumer that
/// reads a folder of `generated/` or names a listing needs beside the answer.
pub(crate) fn delegate_row(
    feature_set: &FeatureSet,
    policy: StandsIn,
) -> Option<&'static FeatureSet> {
    delegation(feature_set, policy).map(|delegate| {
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
    let Some(stand_in) = delegate_row(feature_set, StandsIn::Call) else {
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

    /// `shares_masks` tells whether the run lowers at registers whose written select
    /// mask costs an operation of its own, which is where a layer that borrows the
    /// bits no pair of its layer decides saves an instruction. Only a feature set
    /// with a model can tell whether the borrowing pays, so a feature set without one
    /// lowers the plain form alone (design decision D22).
    pub(crate) fn shares_masks(&self) -> bool {
        self.mask_registers && self.mca.is_some()
    }

    /// `pass_with_shared_masks` returns the pass string of the feature set with the
    /// option [`SHARE_SELECT_MASKS`] on it, which is the run that lets a layer take
    /// those bits from a select mask the run already writes. Without the option the
    /// pass lowers exactly the code of [`pass_flags`], because the option is
    /// off by default.
    pub(crate) fn pass_with_shared_masks(&self) -> String {
        format!("{} {SHARE_SELECT_MASKS}", pass_flags(self))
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

/// `mca_flags` returns the flags of the `llvm-mca` run that models a feature set: the
/// `-mtriple=` of its instruction set, the `-iterations=` of one call batch, and
/// the model flags [`FeatureSet::mca`], so that the model is of the CPU whose
/// scheduling model the cycles column promises.
fn mca_flags(feature_set: &FeatureSet, model: &[&'static str]) -> Vec<&'static str> {
    let mut flags = vec![feature_set.arch.triple(), MCA_ITERATIONS];
    flags.extend(model);
    flags
}

/// `feature_set_bindings_rs` returns the path of the bindings file of one CPU feature set:
/// the declarations of its listings and the methods of its token, which the crate
/// of that feature set copies with its build script (design decision D20).
fn feature_set_bindings_rs(feature_set: &FeatureSet) -> PathBuf {
    Path::new(RUST_DIR).join(format!("{}.rs", feature_set.name))
}

/// The version the run stamps its files with, and the version every build script
/// of the family compares its own against: xtask and the crates of the sort
/// family share one workspace version.
pub(crate) const VERSION: &str = env!("CARGO_PKG_VERSION");

/// `version_file` returns the text of [`VERSION_TXT`]: the version of the run on
/// one line and nothing else. A build script that copies a generated file reads
/// that line and compares it with its own crate version, so the rule that turns a
/// version into the tag of a symbol name stays here alone, and the build script
/// compares a string instead of working that tag out again
/// (`docs/code-style.md` section 3).
pub(crate) fn version_file() -> String {
    format!("{VERSION}\n")
}

/// `link_name` returns the name that the listing of `symbol` at `feature_set`
/// defines and that the bindings call, such as
/// `sortnet_sort_u32_16_asc_avx512_v0_1`. The name holds the part of the
/// crate version that semver compares, so two incompatible versions of the
/// crate link into one program without a duplicate symbol. xtask and the
/// crate `sortnet-mlir` share the workspace version, and the build script of a
/// crate that copies a generated file refuses the folder of another version.
pub(crate) fn link_name(symbol: &str, feature_set: &FeatureSet) -> String {
    format!(
        "{}_v{}",
        listing_name(symbol, feature_set),
        compatible_version(VERSION)
    )
}

/// `listing_name` returns the name of the generated files of `symbol` at
/// `feature_set`: the symbol with the feature set after it, such as
/// `sortnet_sort_u32_16_asc_avx512`. A symbol that ends with the name of the
/// feature set keeps it once. The symbol of a top-k function names the feature
/// set it sits at, because the family exists at the one feature set whose
/// instructions compare its values (design decision D24), and a name has no reason
/// to say that twice.
pub(crate) fn listing_name(symbol: &str, feature_set: &FeatureSet) -> String {
    let suffix = format!("_{}", feature_set.name);
    if symbol.ends_with(&suffix) {
        symbol.to_string()
    } else {
        format!("{symbol}{suffix}")
    }
}

/// `asm_stem` returns the stem of a file the run writes under [`ASM_DIR`], and nothing
/// for any other file. The stem is the name of one listing of the catalog, which
/// [`catalog::ListingId::stem`] words.
fn asm_stem(path: &Path) -> Option<&str> {
    if !path.starts_with(ASM_DIR) {
        return None;
    }
    if path.extension()? != "s" {
        return None;
    }
    path.file_stem().and_then(|stem| stem.to_str())
}

/// `compatible_version` returns the part of a semver version that decides
/// compatibility, joined by `_`: the major number from 1.0.0 on, the major
/// and minor numbers below it, and all three below 0.1.0.
fn compatible_version(version: &str) -> String {
    let parts: Vec<&str> = version.split(['.', '-', '+']).take(3).collect();
    let kept = match parts.as_slice() {
        ["0", "0", _] => 3,
        ["0", ..] => 2,
        _ => 1,
    };
    parts[..kept.min(parts.len())].join("_")
}

/// One generated file: its path relative to the repository root, and its text.
#[derive(Clone)]
pub(crate) struct Output {
    pub(crate) path: PathBuf,
    pub(crate) text: String,
}

/// `catalog_functions` returns every function whose listing a full run writes below
/// `generated/`, in the order of the builders: the value sorts, the top-k family of
/// design decision D24 with the two shapes of its parameter check, the three key-value
/// families of design decision D18, and the merge family. One set of inputs serves every
/// builder, so a run reads `data/` once and proves each network once across the
/// families. The GPU kernels stand in no family here: such a function answers through
/// one PTX file, and no crate assembles a listing of it.
///
/// The top-k family is a catalog family like the value sorts, so one run lowers, counts
/// and binds both, and the two shapes of the parameter check ride along and stand in no
/// row of the family table. In the stable form of the key-value family, the keys and
/// the positions of their pairs share one wider word, so the network of that word is
/// the plain network of the size and one gather moves the carried values to the
/// positions the sorted words carry. The merge family takes two sorted arrays read-only
/// and answers through an array of the caller's own; its network is built and proved in
/// code rather than read from `data/`.
pub(crate) fn catalog_functions(root: &Path) -> Result<Vec<catalog::Function>, String> {
    let mut inputs = catalog::Inputs::new(root)?;
    let mut functions = catalog::functions(&mut inputs)?;
    functions.extend(catalog::topk_functions(&mut inputs)?);
    functions.extend(catalog::topk_check_functions(&mut inputs)?);
    functions.extend(catalog::kv_functions(&mut inputs)?);
    functions.extend(catalog::stable_kv_functions(&mut inputs)?);
    functions.extend(catalog::topk_kv_functions(&mut inputs)?);
    functions.extend(catalog::merge_functions()?);
    Ok(functions)
}

/// `write` writes every generated file and deletes the files in the generated
/// folders that it no longer makes (design decision D22). A run whose [`Args`]
/// hold a `--filter` covers only the matching functions, so it writes no
/// aggregate file and deletes no file; see the module documentation.
///
/// With [`Selection::Dynamic`] it lowers every candidate once. It first writes
/// the files of the current choice, with the candidate listings for the
/// timing program, which builds on the crate `sortnet-mlir`. It then times
/// every candidate, writes the selection file of this processor, and writes
/// the files again with the timed winners.
///
/// A run without a filter and without `--feature-set` also writes the listings of
/// the selection networks that the benchmark program `ktop` assembles (see
/// [`ktop`]).
pub(crate) fn write(root: &Path, args: &Args) -> Result<(), String> {
    let selection = args.selection();
    let full = args.covers_all();
    let verbose = args.verbose;
    let quiet = args.quiet;
    let timings = Timings::new(args.timings);
    let mut functions = timings.step("catalog", || {
        Ok::<Vec<catalog::Function>, String>(catalog::sorted_by_symbol(catalog_functions(root)?))
    })?;
    if let Some(text) = &args.filter {
        let filter = sortnet_cli::Filter::new(text)?;
        functions.retain(|function| filter.selects(&function.symbol));
    }
    let only = args.feature_sets.as_slice();
    if !only.is_empty() {
        // A function the named feature sets do not build, such as a `u32` function
        // at the AVX-512 FP16 feature set, has nothing to lower. Leaving it in would
        // make the run report a total of zero listings rather than no work at all.
        functions.retain(|function| {
            function
                .feature_sets()
                .iter()
                .any(|feature_set| keeps(feature_set, only))
        });
    }
    if functions.is_empty() {
        let mut why = Vec::new();
        if let Some(text) = &args.filter {
            why.push(format!("--filter {text}"));
        }
        for feature_set in only {
            why.push(format!("--feature-set {}", feature_set.name));
        }
        return Err(if why.is_empty() {
            "the catalog holds no function to lower".to_string()
        } else {
            format!("no function of the catalog matches {}", why.join(" and "))
        });
    }
    warn_unmade_choices(only);
    let (toolchain, sortnet_opt) =
        timings.step("tools", || tools(root, args.llvm.llvm_root.as_deref()))?;
    // The GPU route needs the two tools of the CUDA toolkit. A machine that holds
    // none still lowers and writes everything of the CPU catalog, so the toolkit
    // staying away is a warning and not an error (`crate::gpu`).
    let cuda = Cuda::find(args.cuda.cuda_home.as_deref());
    let cache = if args.no_cache {
        Cache::off(&toolchain, &sortnet_opt, cuda.as_ref())
    } else {
        Cache::open(
            &toolchain,
            &sortnet_opt,
            cuda.as_ref(),
            rustfmt_stamp(root).as_deref(),
            args.gen_cache.as_deref(),
        )
    };
    let tools = Tools {
        toolchain: &toolchain,
        sortnet_opt: &sortnet_opt,
        cache: Some(&cache),
    };
    let mut timed = select::read_timed(root)?;
    // The lowering of the listings is the work that takes the minutes of a run, so
    // it is what the progress line counts. The counter and the lowering read the
    // same two rules, [`listing_units`] and [`lower_function`], so the line cannot
    // count something other than the work.
    let units = functions
        .iter()
        .map(|function| listing_units(function, selection, &timed, only))
        .sum();
    let progress = Progress::new("listing", units, quiet);
    let report = Report {
        progress: &progress,
        verbose,
        timings: Some(&timings),
    };
    // The line the counter left open must close before the next message, and also
    // when the lowering failed halfway through it.
    let lowering = timings.step("lowering", || {
        lower_all(&tools, &functions, &timed, selection, only, &report)
    });
    progress.finish();
    let Lowering {
        mut lowered,
        builds,
    } = lowering?;
    let research = if full {
        timings.step("study", || {
            ktop::outputs(root, &toolchain, &sortnet_opt, Some(&cache))
        })?
    } else {
        Vec::new()
    };
    // The GPU kernel family of design decision D11 rides with the CPU families of a
    // run that covers the catalog: its tools come from the same toolchain, and its
    // two aggregate files name the whole family, so a narrowed run writes none of
    // them.
    let gpu = if full {
        timings.step("kernels", || {
            gpu::outputs(root, &toolchain, &sortnet_opt, Some(&cache), cuda.as_ref())
        })?
    } else {
        gpu::Written::default()
    };
    if let Some(warning) = &gpu.warning {
        // A warning about what the machine lacks, so it survives --quiet.
        anstream::eprintln!("warning: {warning}");
    }
    if let Selection::Dynamic = selection {
        // The timing program assembles these listings into a program of this
        // machine's own instruction set and calls them through the capability
        // token of the feature set, so only a bound feature set has candidates to
        // time. The candidates stand in `builds`, which only this run keeps.
        let rows: Vec<TimingRow> = functions
            .iter()
            .zip(builds.iter().map(Vec::as_slice))
            .flat_map(|(function, builds)| {
                builds
                    .iter()
                    .filter(|build| build.built.len() > 1 && build.feature_set.arch.timed_here())
                    .map(move |build| (function, build))
            })
            .collect();
        let mut outputs =
            aggregate(root, &tools, &functions, lowered.into_iter(), &rows, full)?.outputs;
        outputs.extend_from_slice(&research);
        outputs.extend_from_slice(&gpu.outputs);
        timings.step("writing", || {
            write_outputs(root, &outputs, full, verbose, quiet)
        })?;
        let mut timings = select::TimedWinners::new();
        let mut changed = 0;
        for (index, times) in dynamic::time(root, &rows)? {
            let (function, build) = rows[index];
            let static_choice = build.static_choice();
            let kept = select::timed_choice(&times, static_choice);
            changed += usize::from(kept != static_choice);
            let timing = select::Timed {
                networks: build.networks(),
                times,
                kept,
                fingerprint: build.fingerprint(),
            };
            timings.insert(
                (function.symbol.clone(), build.feature_set.name.to_string()),
                timing,
            );
        }
        let relative = select::selection_file(&bench::cpu_name()?);
        std::fs::write(root.join(&relative), select::timed_file(&timings))
            .map_err(|e| format!("{relative}: {e}"))?;
        if !quiet {
            println!(
                "timed {} functions; timing keeps another network than the model for \
                 {changed} of them; wrote {relative}",
                timings.len()
            );
        }
        timed = select::read_timed(root)?;
        // The files of every function are made a second time, with the winner of
        // the timing in place of the choice of the model, from the candidates the
        // run kept for exactly this.
        lowered = functions
            .iter()
            .zip(builds.iter().map(Vec::as_slice))
            .map(|(function, candidates)| emit(function, candidates, &timed))
            .collect();
    }
    let mut made = aggregate(root, &tools, &functions, lowered.into_iter(), &[], full)?;
    made.outputs.extend(research);
    made.outputs.extend_from_slice(&gpu.outputs);
    timings.step("writing", || {
        write_outputs(root, &made.outputs, full, verbose, quiet)
    })?;
    if made.stale > 0 {
        // A warning, so it goes to standard error and survives --quiet: the
        // reader has a run of `--dynamic-select` to decide on.
        anstream::eprintln!(
            "warning: {} timed winners no longer match their candidates, so the model chose \
             for them. Run cargo xtask gen --dynamic-select to time them again.",
            made.stale
        );
    }
    if !quiet {
        println!("{}", cache.summary());
        if timings.on {
            println!("{}", timings.table());
        }
    }
    Ok(())
}

/// `write_outputs` writes `outputs`, naming each file when `verbose`. With
/// `full` it also deletes the generated files that are not among them. A quiet
/// run names nothing: it writes the files and says no word about them.
fn write_outputs(
    root: &Path,
    outputs: &[Output],
    full: bool,
    verbose: bool,
    quiet: bool,
) -> Result<(), String> {
    // The folders are made here, one time each, before the threads start: two
    // threads that ask for the same folder at once race its creation.
    for dir in folders_of(outputs) {
        let path = root.join(dir);
        std::fs::create_dir_all(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let failures: Vec<(usize, String)> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers(WRITERS))
            .map(|_| {
                let (next, outputs) = (&next, outputs);
                scope.spawn(move || {
                    let mut failed = Vec::new();
                    loop {
                        let at = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(output) = outputs.get(at) else { break };
                        if let Err(error) = write_one(root, output) {
                            failed.push((at, error));
                        }
                    }
                    failed
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|handle| handle.join().expect("a writing thread does not panic"))
            .collect()
    });
    if !failures.is_empty() {
        // The threads finish the files in no order, so the run reports the failure
        // of the earliest file of `outputs` whichever thread met it.
        let (_, error) = failures
            .into_iter()
            .min_by_key(|(at, _)| *at)
            .expect("a failure");
        return Err(error);
    }
    if verbose {
        for output in outputs {
            println!("{}", crate::shown(&output.path));
        }
    }
    // A filtered run writes only part of the catalog, so a file it left out is
    // not stale. Only a run that covers every function may prune.
    if full {
        for stale in stale_files(root, outputs)? {
            std::fs::remove_file(root.join(&stale))
                .map_err(|e| format!("{}: {e}", stale.display()))?;
            if !quiet {
                println!("deleted {}", crate::shown(&stale));
            }
        }
    }
    if quiet {
        return Ok(());
    }
    if full {
        println!("wrote {} files to {GENERATED}/", outputs.len());
    } else {
        println!(
            "wrote {} files to {GENERATED}/ for the matched functions; a run without --filter \
             also refreshes the aggregate files and prunes stale ones",
            outputs.len()
        );
    }
    Ok(())
}

/// The threads the run compares and writes its files on. The step waits for the
/// file system, so it runs on as many threads as the machine has cores, up to this
/// count.
const WRITERS: usize = 16;
/// The threads the run formats its Rust files on. Each of them holds a file of two
/// to five megabytes in the memory of the formatter, so the step stays well under
/// the count of the cores.
const FORMATTERS: usize = 8;

/// `workers` returns the threads one parallel step of the run uses, which is the
/// cores of the machine or `cap`, whichever is fewer.
fn workers(cap: usize) -> usize {
    std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(cap)
}

/// `folders_of` returns the folders that hold `outputs`, each once, in the order
/// of the paths.
fn folders_of(outputs: &[Output]) -> Vec<&Path> {
    let mut dirs: Vec<&Path> = outputs
        .iter()
        .filter_map(|output| output.path.parent())
        .collect();
    dirs.sort_unstable();
    dirs.dedup();
    dirs
}

/// `write_one` writes the text of `output` to its place under `root`. A file that
/// already holds those bytes is left alone, so it keeps the time stamp that tells
/// cargo whether the crate that reads it has to be built again. The length decides
/// before the bytes are read, and the bytes are read as they are, because a text
/// that differs in length cannot be the text the run holds.
fn write_one(root: &Path, output: &Output) -> Result<(), String> {
    let path = root.join(&output.path);
    let text = output.text.as_bytes();
    let kept = std::fs::metadata(&path).is_ok_and(|file| file.len() as usize == text.len())
        && std::fs::read(&path).is_ok_and(|file| file.as_slice() == text);
    if kept {
        return Ok(());
    }
    std::fs::write(&path, text).map_err(|e| format!("{}: {e}", path.display()))
}

/// One candidate network of a function at one CPU feature set, lowered to its
/// listing.
pub(crate) struct Built<'a> {
    variant: &'a catalog::Variant,
    /// The name the function in this listing carries, which is the name `llc` wrote
    /// into `raw` and the name [`listing::clean_for`] renames. A listing borrowed
    /// from another feature set (design decision D27) carries the name of that one, so
    /// the name cannot be rebuilt from the destination.
    name: String,
    stage1: String,
    llvm_mlir: String,
    ll: String,
    /// The listing as `llc` writes it, before `listing::clean`.
    pub(crate) raw: String,
    /// The cycles one call costs in the `llvm-mca` model, or `None` at a
    /// feature set without a model.
    cycles: Option<f64>,
    /// The instructions of the listing, which the choice among the candidates reads
    /// where two of them cost the same number of modelled cycles.
    instructions: usize,
    /// Whether the run took the bits no pair of a layer decides from a select mask it
    /// already wrote, which is the one thing [`SHARE_SELECT_MASKS`] answers.
    shares: bool,
}

impl Built<'_> {
    /// `same_code` tells whether the two listings are the text `llc` wrote for one
    /// of them. The model measures such a pair as one cost, so a choice between the
    /// two is a choice that did not happen.
    fn same_code(&self, other: &Built) -> bool {
        self.raw == other.raw
    }
}

#[cfg(test)]
impl<'a> Built<'a> {
    /// `fake` returns a listing of `variant` whose `llc` text is `raw`, for tests: it
    /// holds the instructions of `raw`, the cycles `cycles` and the answer `shares`,
    /// and no text of the stages before `llc`.
    fn fake(variant: &'a catalog::Variant, raw: &str, cycles: Option<f64>, shares: bool) -> Self {
        Built {
            variant,
            name: String::new(),
            stage1: String::new(),
            llvm_mlir: String::new(),
            ll: String::new(),
            raw: raw.to_string(),
            cycles,
            instructions: counts::instructions(raw),
            shares,
        }
    }
}

/// The lowered candidates of one function at one CPU feature set.
pub(crate) struct FeatureSetBuild<'a> {
    pub(crate) feature_set: &'static FeatureSet,
    pub(crate) built: Vec<Built<'a>>,
    /// The drop-in form of each candidate, in the order of `built`, at the feature
    /// set with a [`FeatureSet::masked_move`]; empty at the other feature sets (design
    /// decision D21). The drop-in form keeps the network that the selection keeps for
    /// `built`.
    masked: Vec<Built<'a>>,
    /// The multi form of each candidate, in the order of `built`, at every
    /// feature set; empty for the experiment functions of `cargo xtask lower`, which
    /// sort one array (design decision D17). The multi form keeps the network
    /// that the selection keeps for `built`.
    multi: Vec<Built<'a>>,
}

impl FeatureSetBuild<'_> {
    /// `static_choice` returns the candidate that the static selection keeps: the one
    /// the model measures cheapest, and the first, the network of the rule, where the
    /// model measured no candidate of the function.
    ///
    /// Among candidates the model measures alike, the listing with the fewer
    /// instructions wins, then the one that shares no select mask, then the earlier
    /// candidate, which is the plain form of the network of the rule of design
    /// decision D1. The last two keep the change of a shared mask a decision the
    /// model made: where it sees no gain, the listing stays the code the pass writes
    /// with the option off.
    fn static_choice(&self) -> usize {
        let Some(cycles) = self
            .built
            .iter()
            .map(|built| built.cycles)
            .collect::<Option<Vec<f64>>>()
        else {
            return 0;
        };
        // `min_by` keeps the first of equal candidates, and `false` orders before `true`,
        // so a candidate that shares no select mask wins over one that does.
        let built = &self.built;
        (0..built.len())
            .min_by(|&a, &b| {
                cycles[a]
                    .total_cmp(&cycles[b])
                    .then(built[a].instructions.cmp(&built[b].instructions))
                    .then(built[a].shares.cmp(&built[b].shares))
            })
            .unwrap_or(0)
    }

    /// `networks` returns each candidate in words: its network, and for a candidate
    /// that shares a written select mask, the sharing that set it apart. A timed
    /// selection row names its candidate by these words and by its index.
    fn networks(&self) -> Vec<String> {
        self.built
            .iter()
            .map(|built| {
                let words = built.variant.describe();
                if built.shares {
                    format!("{words}, with shared select masks")
                } else {
                    words
                }
            })
            .collect()
    }

    /// `listing` returns the kept candidate's listing of `form`, or `None` when the
    /// feature set holds no such form. The pointer form exists at the one feature
    /// set whose [`FeatureSet::masked_move`] says so, so its list is empty elsewhere.
    fn listing(&self, kept: usize, form: Form) -> Option<&Built<'_>> {
        match form {
            Form::Aligned => self.built.get(kept),
            Form::Pointer => self.masked.get(kept),
            Form::Multi => self.multi.get(kept),
        }
    }

    /// `fingerprint` returns the fingerprint of the candidate listings.
    fn fingerprint(&self) -> String {
        select::fingerprint(self.built.iter().map(|built| built.raw.as_str()))
    }
}

#[cfg(test)]
impl<'a> FeatureSetBuild<'a> {
    /// `of_listings` returns candidates of `variant` at `feature_set` that have the
    /// given listings and no cycles, for tests.
    pub(crate) fn of_listings(
        feature_set: &'static FeatureSet,
        variant: &'a catalog::Variant,
        listings: &[&str],
    ) -> Self {
        Self::of_modelled_listings(feature_set, variant, listings, None)
    }

    /// `of_modelled_listings` returns candidates of `variant` at `feature_set` that
    /// have the given listings and the given cycles per call, `None` for a
    /// listing that no model measured, for tests.
    pub(crate) fn of_modelled_listings(
        feature_set: &'static FeatureSet,
        variant: &'a catalog::Variant,
        listings: &[&str],
        cycles: Option<f64>,
    ) -> Self {
        let built = listings
            .iter()
            .map(|raw| Built::fake(variant, raw, cycles, false))
            .collect();
        FeatureSetBuild {
            feature_set,
            built,
            masked: Vec::new(),
            multi: Vec::new(),
        }
    }

    /// `of_shared_pair` returns the two candidates of one network at `feature_set`:
    /// the listing of the run that leaves the option off, and the listing of the run
    /// that lets a layer take the bits no pair of its layer decides from a select
    /// mask it already wrote, each with the cycles the model gave it, for tests.
    pub(crate) fn of_shared_pair(
        feature_set: &'static FeatureSet,
        variant: &'a catalog::Variant,
        plain: (&str, f64),
        shared: (&str, f64),
    ) -> Self {
        let built = [(plain, false), (shared, true)]
            .into_iter()
            .map(|((raw, cycles), shares)| Built::fake(variant, raw, Some(cycles), shares))
            .collect();
        FeatureSetBuild {
            feature_set,
            built,
            masked: Vec::new(),
            multi: Vec::new(),
        }
    }
}

/// A function and the feature set at which the dynamic selection times its
/// candidates.
pub(crate) type TimingRow<'a> = (&'a catalog::Function, &'a FeatureSetBuild<'a>);
/// The generated files of one run, and how many timed winners no longer
/// match their candidates.
struct Made {
    outputs: Vec<Output>,
    stale: usize,
}

/// `tools` finds the LLVM toolchain that the `--llvm-root` option of the run names,
/// and builds the dialect against it. It returns the toolchain and the path of the
/// dialect's `sortnet-opt`.
pub(crate) fn tools(root: &Path, llvm_root: Option<&Path>) -> Result<(Toolchain, PathBuf), String> {
    let toolchain = Toolchain::find(llvm_root)?;
    let sortnet_opt = crate::dialect::build(root, toolchain.root())?
        .join(format!("sortnet-opt{}", std::env::consts::EXE_SUFFIX));
    Ok((toolchain, sortnet_opt))
}

/// What the lowering of one function leaves behind on its thread: what [`emit`]
/// made of it, and the candidates that made those files.
struct Done<'a> {
    lowered: Lowered,
    /// The candidate listings, which only the run that times its candidates keeps.
    builds: Vec<FeatureSetBuild<'a>>,
}

/// What the threaded lowering of a run hands back: what [`emit`] made of every
/// function, in the order of the catalog, and the candidates of every function that
/// still has use for them.
struct Lowering<'a> {
    lowered: Vec<Lowered>,
    /// The candidates of the functions whose listings [`Selection::Dynamic`] times,
    /// in the order of `lowered`, and nothing for every other run.
    builds: Vec<Vec<FeatureSetBuild<'a>>>,
}

/// What a running lowering tells the reader: the counter of the listings it
/// finished, the name of every function as its lowering starts, and the table of
/// `--timings`. The three are read only by [`lower_all`], which is where the
/// threads reach them.
struct Report<'a> {
    progress: &'a Progress,
    verbose: bool,
    timings: Option<&'a Timings>,
}

/// `lower_all` lowers every function with [`lower_function`] on several threads and
/// keeps one candidate of it with [`emit`] on the thread that lowered it, so that the
/// texts of the listings need no memory of the run after that thread is done with
/// them. The threads pull the functions off one shared queue, so the names that
/// `report` prints arrive as the threads reach them and not in the order of the
/// catalog, and each thread reports the listings it finishes to the counter of
/// the run, which is why the line moves smoothly and not one function at a time.
/// `only` is the feature sets of `--feature-set`, empty for every feature set of
/// a function.
fn lower_all<'a>(
    tools: &Tools<'_>,
    functions: &'a [catalog::Function],
    timed: &select::TimedWinners,
    selection: Selection,
    only: &[&'static FeatureSet],
    report: &Report<'_>,
) -> Result<Lowering<'a>, String> {
    // The functions are independent, so they lower in parallel. The threads pull
    // the next function from one shared counter, the most expensive first, so no
    // thread is left alone with the big functions at the end. Each result keeps
    // the index of its function, so the outputs do not depend on the order in
    // which the threads finish (docs/design-rules.md rule 8).
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    // The dynamic selection reads the candidates again after the timing, to make
    // the files of the function once more with the winner of the timing in place of
    // the choice of the model, so that run keeps what it lowered.
    let keeps = selection == Selection::Dynamic;
    let mut order: Vec<usize> = (0..functions.len()).collect();
    // The cost of a function grows with its length and with the number of
    // networks it lowers. The sort is stable, so equal costs keep catalog order.
    let cost = |function: &catalog::Function| {
        let networks: usize = function
            .candidates()
            .iter()
            .map(|candidates| candidates.len())
            .sum();
        usize::from(function.length()) * networks.max(1)
    };
    order.sort_by_key(|&i| std::cmp::Reverse(cost(&functions[i])));
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut results: Vec<(usize, Result<Done<'a>, String>)> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                let (order, next) = (&order, &next);
                let (progress, verbose, timings) =
                    (Some(report.progress), report.verbose, report.timings);
                scope.spawn(move || {
                    let mut done = Vec::new();
                    loop {
                        let at = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(&i) = order.get(at) else { break };
                        let function = &functions[i];
                        // The toolchain runs on every candidate at every
                        // feature set, so a function is the work that takes
                        // seconds: the line goes out before it, which is
                        // what tells a waiting reader how far the run has
                        // come and what it is busy with.
                        if verbose {
                            println!("lowering {}", function.symbol)
                        }
                        let began = Instant::now();
                        let made = lower_function(
                            tools, function, timed, selection, progress, only,
                        )
                        .map(|feature_sets| {
                            let lowered = emit(function, &feature_sets, timed);
                            Done {
                                lowered,
                                builds: if keeps { feature_sets } else { Vec::new() },
                            }
                        });
                        if let Some(timings) = timings {
                            timings.lowered(&function.symbol, began);
                        }
                        done.push((i, made));
                    }
                    done
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|handle| handle.join().expect("a lowering thread does not panic"))
            .collect()
    });
    results.sort_by_key(|(i, _)| *i);
    let mut lowered = Vec::with_capacity(results.len());
    let mut builds = Vec::with_capacity(results.len());
    for (_, made) in results {
        let done = made?;
        lowered.push(done.lowered);
        builds.push(done.builds);
    }
    Ok(Lowering { lowered, builds })
}

/// `aggregate` makes the generated files that describe every function: the Rust
/// bindings, the instruction counts, the table of the choices among candidates, and
/// the candidate listings of `rows`, which the timing program assembles. `lowered`
/// holds what [`emit`] made of every function, in the order of `functions`. The
/// timing reads `rows` from the candidates [`lower_all`] kept. These files name the
/// whole catalog, so `aggregate` makes them only when `full` and returns the files of
/// the functions alone otherwise.
fn aggregate(
    root: &Path,
    tools: &Tools<'_>,
    functions: &[catalog::Function],
    lowered: impl Iterator<Item = Lowered>,
    rows: &[TimingRow],
    full: bool,
) -> Result<Made, String> {
    let mut outputs = Vec::new();
    let mut counts = Vec::new();
    let mut choices = Vec::new();
    let mut stale = 0;
    let mut kv_networks: BTreeMap<(String, &'static str), String> = BTreeMap::new();
    for (function, lowered) in functions.iter().zip(lowered) {
        if function.family() == catalog::Kind::KeyValue
            || function.family() == catalog::Kind::TopKKeyValue
        {
            // The execution checks of both families rebuild this network to carry a
            // value beside every key, so the list names the network each kept
            // listing applies. A function of the key-value family stands at several
            // feature sets, and the model of each of them picks its own candidate,
            // so the network travels with the feature set that kept it (design
            // decisions D18 and D22).
            for (feature_set, network) in function.feature_sets().iter().zip(&lowered.networks) {
                kv_networks.insert((function.symbol.clone(), feature_set.name), network.clone());
            }
        }
        outputs.extend(lowered.outputs);
        counts.extend(lowered.counts);
        choices.extend(lowered.choices);
        stale += lowered.stale;
    }
    // The name of every listing file is the name of one listing of the catalog, which
    // [`catalog::listing_map`] holds by that name. A file that no listing answers to
    // means that a second route worded its name, and the run says so with the file.
    let listings = catalog::listing_map(functions);
    for output in &outputs {
        let Some(stem) = asm_stem(&output.path) else {
            continue;
        };
        if !listings.contains_key(stem) {
            return Err(format!(
                "{}: no listing of the catalog answers to this name",
                crate::shown(&output.path)
            ));
        }
    }
    if !full {
        return Ok(Made { outputs, stale });
    }
    // The table of this run, whose cycles column is what the picker of the drop-in
    // sort compares when it chooses the size a slice goes to (design decision D21).
    let counts_table = counts::table(&counts);
    let modelled =
        counts::ModelledCycles::of_table(&counts_table, bindings::drop_in_feature_set().title);
    // The answer of that picker, read once from the costs of this run and passed to the
    // dispatcher that calls a size and to the release rule that keeps it, so the two
    // cannot drift apart (design decisions D21 and D25).
    let plan = bindings::DropInPlan::of(functions, &modelled)?;
    // The masked listing of a plain sort of a size that answer leaves out stands behind no
    // length of no caller, so the run writes none of its files and [`stale_files`] removes
    // what an earlier run left behind. Every one of them was still lowered and priced
    // above: those modelled cycles are what the picker compared, and the row of the table
    // keeps them (design decision D25).
    outputs.retain(|output| !uncalled_masked_sort(&output.path, &listings, &plan));
    // The bindings name the listing each call runs, which is the answer of this run
    // about the files it wrote, and a function carries that answer (design decision D23).
    // The catalog itself stays borrowed by the timing rows of the dynamic selection, so
    // the answer goes on a copy of it that the bindings of the listings walk.
    let written: Vec<PathBuf> = calling_row().map_or(Vec::new(), |caller| {
        let dir = Path::new(ASM_DIR).join(caller.name);
        outputs
            .iter()
            .filter(|output| output.path.starts_with(&dir))
            .map(|output| output.path.clone())
            .collect()
    });
    let listed = with_own_listings(functions, &written);
    let dispatch = bindings::dispatch_rs(functions, &plan);
    let mut rust_files: Vec<(PathBuf, String)> = bindings::bound_feature_sets()
        .map(|feature_set| {
            (
                feature_set_bindings_rs(feature_set),
                bindings::feature_set_rs(&listed, feature_set, &plan),
            )
        })
        .chain(
            [
                (SORT_FUNCTIONS_RS, bindings::sort_functions_rs(functions)),
                (MULTI_FUNCTIONS_RS, bindings::multi_functions_rs(functions)),
                (
                    DROP_IN_FUNCTIONS_RS,
                    bindings::drop_in_functions_rs(functions),
                ),
                (TOPK_FUNCTIONS_RS, bindings::topk_functions_rs(functions)),
                (
                    TOPK_SMALLEST_FUNCTIONS_RS,
                    bindings::topk_smallest_functions_rs(functions),
                ),
                (
                    TOPK_POINTER_FUNCTIONS_RS,
                    bindings::topk_pointer_functions_rs(functions),
                ),
                (
                    TOPK_MULTI_FUNCTIONS_RS,
                    bindings::topk_multi_functions_rs(functions),
                ),
                (
                    KV_FUNCTIONS_RS,
                    bindings::kv_functions_rs(&listed, &kv_networks),
                ),
                (
                    KV_FLOAT_FUNCTIONS_RS,
                    bindings::kv_float_functions_rs(&listed, &kv_networks),
                ),
                (KVS_FUNCTIONS_RS, bindings::kvs_functions_rs(functions)),
                (
                    KV_FORM_FUNCTIONS_RS,
                    bindings::kv_form_functions_rs(functions),
                ),
                (
                    TOPK_KV_FUNCTIONS_RS,
                    bindings::topk_kv_functions_rs(functions, &kv_networks),
                ),
                (
                    TOPK_KV_SMALLEST_FUNCTIONS_RS,
                    bindings::topk_kv_smallest_functions_rs(functions, &kv_networks),
                ),
                (MERGE_FUNCTIONS_RS, bindings::merge_functions_rs(functions)),
                (DISPATCH_RS, dispatch),
                (
                    DISPATCH_STUB_RS,
                    bindings::dispatch_stub_rs(functions, &plan),
                ),
                (
                    DROP_IN_CALLS_RS,
                    bindings::drop_in_calls_rs(functions, &plan),
                ),
                (KV_DISPATCH_RS, bindings::kv_dispatch_rs(functions, &plan)),
                (KV_DISPATCH_STUB_RS, bindings::kv_dispatch_stub_rs()),
                (FEATURE_SET_NAMES_RS, bindings::feature_set_names_rs()),
                (OFFER_TABLE_RS, bindings::offer_table_rs()),
            ]
            .into_iter()
            .map(|(path, text)| (PathBuf::from(path), text)),
        )
        .collect();
    // The build script of each feature set crate, which is one program written from
    // the row of that crate, and which a package carries beside its sources.
    rust_files.extend(build_script::scripts());
    outputs.extend(Rustfmt::of(root, tools.cache).all(&rust_files)?);
    // The stamp of this run, which every build script that copies a generated file
    // compares with its own crate version. It holds no Rust, so it joins the files
    // after the pass that formats them.
    outputs.push(Output {
        path: PathBuf::from(VERSION_TXT),
        text: version_file(),
    });
    let (candidate_listings, candidate_list) = dynamic::files(rows);
    outputs.extend([
        Output {
            path: PathBuf::from(COUNTS_MD),
            text: counts_table,
        },
        Output {
            path: PathBuf::from(SELECTION_MD),
            text: select::table(&choices),
        },
        Output {
            path: PathBuf::from(CANDIDATES_S),
            text: candidate_listings,
        },
        Output {
            path: PathBuf::from(CANDIDATES_RS),
            text: candidate_list,
        },
    ]);
    Ok(Made { outputs, stale })
}

/// `modelled_cycles_of_last_run` returns the cycles of the run that wrote the
/// listings in `generated/`, which the package of those listings reads so that its
/// dispatchers choose the same sizes as the dispatchers of that run
/// (design decision D21).
pub(crate) fn modelled_cycles_of_last_run() -> Result<counts::ModelledCycles, String> {
    let path = crate::repository_root().join(COUNTS_MD);
    let table = crate::read_file(&path)?;
    Ok(counts::ModelledCycles::of_table(
        &table,
        bindings::drop_in_feature_set().title,
    ))
}

/// The generated files, the instruction counts and the choices among
/// candidate networks of one function, and how many of its timed winners no
/// longer match their candidates.
pub(crate) struct Lowered {
    pub(crate) outputs: Vec<Output>,
    pub(crate) counts: Vec<counts::Counts>,
    /// The kept network of each [`FeatureSetBuild`] of the function, in the order
    /// of those, in the one-line form [`catalog::Variant::spec`] writes. Only the
    /// list of the key-value family reads them, to carry a value beside every key
    /// of the same network (design decision D18).
    pub(crate) networks: Vec<String>,
    choices: Vec<select::Choice>,
    stale: usize,
}

/// `lower` lowers `function` and makes its generated files, for the one function
/// a caller names, which reads no selection file. `only` is the feature sets whose
/// listings the caller reads, filtered with [`keeps`]; empty lowers every feature
/// set of the function. `cache` is the cache of the run, so a stage a later run
/// repeats costs a read instead of a tool call; `None` stands for a lowering whose
/// text no later run would look for.
pub(crate) fn lower(
    toolchain: &Toolchain,
    sortnet_opt: &Path,
    function: &catalog::Function,
    cache: Option<&Cache>,
    only: &[&'static FeatureSet],
) -> Result<Lowered, String> {
    let timed = select::TimedWinners::new();
    let tools = Tools {
        toolchain,
        sortnet_opt,
        cache,
    };
    // One experiment function is one screen of work, so it has no progress line.
    let feature_sets = lower_function(&tools, function, &timed, Selection::Static, None, only)?;
    Ok(emit(function, &feature_sets, &timed))
}

/// The LLVM IR made so far from a stage 1 by a pass at a form: the stage 1, the
/// form, the pass, the LLVM dialect and the LLVM IR. Feature sets whose values
/// fit in one register share one stage 1, so a later feature set reuses the IR of
/// an earlier one. The form belongs in the key of an entry because the passes
/// that made the IR are the pass plus those of the form, which the pass alone
/// does not name. The pass of two candidates of one network differs by the answer
/// to [`SHARE_SELECT_MASKS`] alone, which is part of its text.
type IrCache = Vec<(String, Form, String, String, String)>;

/// `reused` returns the LLVM dialect and the LLVM IR that an earlier lowering of
/// the same `stage1`, `form` and `pass` made, or `None` when the cache holds no
/// such pair. A tool call of a lowering reads all three, so only the three of
/// them together say that two lowerings want the same IR.
fn reused<'a>(
    cache: &'a IrCache,
    stage1: &str,
    form: Form,
    pass: &str,
) -> Option<(&'a str, &'a str)> {
    cache
        .iter()
        .find(|(text, made, name, _, _)| text.as_str() == stage1 && *made == form && name == pass)
        .map(|(_, _, _, llvm_mlir, ll)| (llvm_mlir.as_str(), ll.as_str()))
}

/// The programs one route runs. They come from one place, [`tools`], and travel
/// together through every stage of a run, so [`build`] and the GPU route take them as
/// one. The lowering of a CPU listing asks for [`Stage::Opt`] to [`Stage::Mca`], and the
/// GPU route for [`Stage::Gpu`], [`Stage::Nvvm`], [`Stage::Translate`] and
/// [`Stage::Llc`].
pub(crate) struct Tools<'a> {
    /// The installed LLVM tools.
    pub(crate) toolchain: &'a Toolchain,
    /// The `mlir-opt` built with the dialect.
    pub(crate) sortnet_opt: &'a Path,
    /// The results an earlier run left for the same tool under the same flags,
    /// or `None` for the lowering of one experiment, whose text nothing repeats.
    pub(crate) cache: Option<&'a Cache>,
}

impl Tools<'_> {
    /// `run` returns the text that the tool of `stage` writes for `stdin` under
    /// `args`, kept and read back by [`cached`]. The folder of the cache holds
    /// nothing that reaches a generated file, so a run reads back only what the
    /// same tool wrote for the same input. [`Stage::holder`] decides whose tool the
    /// stage runs. The two stages of the CUDA toolkit answer in the GPU route's own
    /// measure step, which runs a tool over a cubin file rather than over a text.
    pub(crate) fn run(&self, stage: Stage, args: &[&str], stdin: &str) -> Result<String, String> {
        let inputs: Vec<&str> = args.iter().copied().chain([stdin]).collect();
        cached(self.cache, stage, &inputs, || match stage.holder() {
            Holder::SortnetOpt => run_command(self.sortnet_opt, args, stdin.as_bytes(), None),
            Holder::Toolchain => self.toolchain.run(stage.program(), args, stdin.as_bytes()),
            Holder::Cuda => unreachable!(
                "the stage of a CUDA tool runs in the GPU route's own measure step, over a \
                 cubin file rather than over a text"
            ),
        })
    }
}

/// The configuration file that steers the formatter, which the program reads from
/// the folder it runs in.
const RUSTFMT_CONFIG: &str = ".rustfmt.toml";

/// `rustfmt_stamp` returns what decides what the formatter writes: the version line
/// it prints for itself, which names the release and the commit it was built from,
/// and the configuration file it reads. Both are asked for under `root`, the folder
/// the run also formats in, so the answer comes from the program that will write the
/// entries. A machine whose search path holds no `rustfmt` answers nothing, and its
/// run then writes no entry of the formatter and formats every file again.
fn rustfmt_stamp(root: &Path) -> Option<String> {
    let version = run_command(Path::new(RUSTFMT), &["--version"], b"", Some(root))
        .ok()
        .map(|text| text.trim().to_string())
        .filter(|text| !text.is_empty())?;
    let config = std::fs::read_to_string(root.join(RUSTFMT_CONFIG)).unwrap_or_default();
    Some(format!("{version}\n{config}"))
}

/// The formatter of the Rust the run writes: the program, the folder it runs in,
/// and the cache the run keeps of what it wrote.
struct Rustfmt<'a> {
    /// The results an earlier run left, or `None` for a run that caches nothing.
    cache: Option<&'a Cache>,
    /// The repository, which holds the configuration file the program reads.
    root: &'a Path,
}

impl<'a> Rustfmt<'a> {
    /// `of` returns the formatter of a run over `root`, reading and writing entries
    /// of `cache` when the run has one.
    fn of(root: &'a Path, cache: Option<&'a Cache>) -> Rustfmt<'a> {
        Rustfmt { cache, root }
    }

    /// `all` returns every file of `files` as the formatter writes it, in the order
    /// of `files`. The files are independent, so the threads pull them off one
    /// shared counter; only a few run at a time, because each of them holds a file
    /// of several megabytes in the memory of the program.
    fn all(&self, files: &[(PathBuf, String)]) -> Result<Vec<Output>, String> {
        let next = std::sync::atomic::AtomicUsize::new(0);
        let mut made: Vec<(usize, Result<Output, String>)> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..workers(FORMATTERS))
                .map(|_| {
                    let next = &next;
                    scope.spawn(move || {
                        let mut done = Vec::new();
                        loop {
                            let at = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            let Some((path, text)) = files.get(at) else {
                                break;
                            };
                            let formatted = self.text(text).map(|text| Output {
                                path: path.clone(),
                                text,
                            });
                            done.push((at, formatted));
                        }
                        done
                    })
                })
                .collect();
            handles
                .into_iter()
                .flat_map(|handle| handle.join().expect("a formatting thread does not panic"))
                .collect()
        });
        // The threads finish the files in no order, so the run writes them, and
        // reports the failure of a file, in the order of `files`.
        made.sort_by_key(|(at, _)| *at);
        made.into_iter().map(|(_, made)| made).collect()
    }

    /// `text` returns `text` as the formatter writes it: the text an earlier run
    /// kept for that text under the same flags, the same release of the program and
    /// the same configuration file, and the program's own answer otherwise.
    fn text(&self, text: &str) -> Result<String, String> {
        let inputs: Vec<&str> = RUSTFMT_FLAGS.iter().copied().chain([text]).collect();
        if let Some(formatted) = self.cache.and_then(|cache| cache.formatted(&inputs)) {
            return Ok(formatted);
        }
        let began = Instant::now();
        let formatted = toolchain::rustfmt(self.root, text)?;
        if let Some(cache) = self.cache {
            cache.ran_formatted(began.elapsed().as_secs_f64());
            cache.put_formatted(&inputs, &formatted);
        }
        Ok(formatted)
    }
}

/// `formatted` returns `text` as the formatter of the generated Rust writes it, the way
/// [`Rustfmt::text`] does, for a caller that holds the cache of a run and one text of its
/// own.
pub(crate) fn formatted(root: &Path, cache: Option<&Cache>, text: &str) -> Result<String, String> {
    Rustfmt::of(root, cache).text(text)
}

/// `format_package_files` formats the Rust text of every `(path, text)` of `files` and
/// writes the answer at that path. The answer an earlier run kept for the same text is
/// read back, so a package whose bindings nothing changed needs no formatter at all, and
/// the files of one package go out on the threads of [`FORMATTERS`].
pub(crate) fn format_package_files(root: &Path, files: &[(PathBuf, String)]) -> Result<(), String> {
    let cache = Cache::formatter_only(rustfmt_stamp(root).as_deref());
    for output in Rustfmt::of(root, Some(&cache)).all(files)? {
        crate::write_file(&output.text, &output.path)?;
    }
    Ok(())
}

/// The wall time of a run, for `--timings`: the steps of the run and the lowering
/// of every function in it. The seconds each tool ran stand in the cache lines of
/// [`Cache::summary`], which the run prints either way.
pub(crate) struct Timings {
    /// Whether the run measures at all, which `cargo xtask gen --timings` sets.
    on: bool,
    /// When the run started.
    began: Instant,
    /// How many threads pulled functions off the queue.
    threads: usize,
    /// The wall time of every function, in the seconds after `began`.
    spans: Mutex<Vec<Span>>,
    /// The wall time of every step of the run, in the seconds after `began`.
    steps: Mutex<Vec<Step>>,
}

/// The wall time of one step of a run.
struct Step {
    /// What the step is called in the table of the run.
    name: &'static str,
    /// When the step started, and when it ended, in the seconds after `began`.
    from: f64,
    to: f64,
}

/// The wall time of the lowering of one function.
struct Span {
    /// The symbol of the function, as the catalog spells it.
    symbol: String,
    /// When its lowering started, and when the last listing of it was written.
    from: f64,
    to: f64,
}

impl Timings {
    /// `new` returns the table of a run, timed from now, that measures only when
    /// `on`, which is what `cargo xtask gen --timings` asks for.
    fn new(on: bool) -> Self {
        Timings {
            on,
            began: Instant::now(),
            threads: std::thread::available_parallelism().map_or(1, usize::from),
            spans: Mutex::new(Vec::new()),
            steps: Mutex::new(Vec::new()),
        }
    }

    /// `step` returns what `work` returns, having measured how long it took. The
    /// steps of a run follow one another, so the table says where in the run the
    /// seconds went, and a step that runs on threads says how long the run waited
    /// for it rather than how long its threads worked.
    fn step<T>(&self, name: &'static str, work: impl FnOnce() -> T) -> T {
        let began = Instant::now();
        let made = work();
        if self.on {
            let step = Step {
                name,
                from: began.duration_since(self.began).as_secs_f64(),
                to: self.began.elapsed().as_secs_f64(),
            };
            self.steps
                .lock()
                .expect("a timing lock is never poisoned")
                .push(step);
        }
        made
    }

    /// `lowered` records that one function ran from `began` until now.
    fn lowered(&self, symbol: &str, began: Instant) {
        if !self.on {
            return;
        }
        let span = Span {
            symbol: symbol.to_string(),
            from: began.duration_since(self.began).as_secs_f64(),
            to: self.began.elapsed().as_secs_f64(),
        };
        self.spans
            .lock()
            .expect("a timing lock is never poisoned")
            .push(span);
    }

    /// `table` returns the lines that tell where the run spent its time: the steps
    /// of the run, the wall time of the whole lowering, the ten functions that took
    /// the most of it, and the seconds at the end during which the threads had
    /// nothing left to pull off the queue.
    fn table(&self) -> String {
        let steps = self.steps.lock().expect("a timing lock is never poisoned");
        let mut lines = vec![format!(
            "timings: the run took {:.1} s:",
            steps.iter().map(|step| step.to).fold(0.0, f64::max)
        )];
        for step in steps.iter() {
            lines.push(format!("  {:>8.1} s  {}", step.to - step.from, step.name));
        }
        drop(steps);
        let spans = self.spans.lock().expect("a timing lock is never poisoned");
        // The first function starts after the catalog and the tools have run, which
        // the steps above count, so the lowering is timed from that start.
        let first = spans
            .iter()
            .map(|span| span.from)
            .fold(f64::INFINITY, f64::min);
        let last = spans.iter().map(|span| span.to).fold(0.0, f64::max);
        let wall = if spans.is_empty() { 0.0 } else { last - first };
        let total: f64 = spans.iter().map(|span| span.to - span.from).sum();
        lines.push(format!(
            "  the lowering of {} functions took {wall:.1} s on {} threads; their wall \
             times sum to {total:.1} s",
            spans.len(),
            self.threads,
        ));
        lines.push("    the ten slowest:".to_string());
        let mut slowest: Vec<&Span> = spans.iter().collect();
        slowest.sort_by(|a, b| {
            (b.to - b.from)
                .total_cmp(&(a.to - a.from))
                .then_with(|| a.symbol.cmp(&b.symbol))
        });
        for span in slowest.iter().take(10) {
            lines.push(format!(
                "    {:>8.1} s {:>5.1}%  {}",
                span.to - span.from,
                (span.to - span.from) * 100.0 / total,
                span.symbol,
            ));
        }
        // The queue leaves the threads with nothing to do at the same moment, so
        // the seconds between the last function and the one before it are the
        // time one thread worked alone at the end.
        let mut ends: Vec<f64> = spans.iter().map(|span| span.to).collect();
        ends.sort_by(|a, b| b.total_cmp(a));
        let alone = |after: usize| -> f64 {
            ends.get(after).map_or(0.0, |&earlier| {
                ends.first().map_or(0.0, |&last| last - earlier)
            })
        };
        lines.push(format!(
            "  the last function ran alone for the final {:.1} s, and the last two for the \
             final {:.1} s",
            alone(1),
            alone(2),
        ));
        lines.join("\n")
    }
}

/// `lower_function` writes stage 1 of `function` at each CPU feature set the run
/// lowers and lowers each through every stage of design decision D7. Each feature set
/// has its own stage 1, because the network depends on how many values one register
/// holds (design decision D1). [`candidates_to_lower`] says which candidates it
/// lowers, and [`catalog::Function::forms`] which forms of each of them, so that
/// [`listing_units`] can count the work of the function without running it.
/// Each listing finished reports itself to `progress`, when the caller has a
/// counter. `only` is the feature sets of `--feature-set`: the run lowers the
/// function at the feature sets of the catalog that [`keeps`] keeps.
fn lower_function<'a>(
    tools: &Tools<'_>,
    function: &'a catalog::Function,
    timed: &select::TimedWinners,
    selection: Selection,
    progress: Option<&Progress>,
    only: &[&'static FeatureSet],
) -> Result<Vec<FeatureSetBuild<'a>>, String> {
    let mut cache = IrCache::new();
    let mut feature_sets = Vec::new();
    for (feature_set, candidates) in function
        .feature_sets()
        .iter()
        .copied()
        .zip(function.candidates())
        .filter(|(feature_set, _)| keeps(feature_set, only))
    {
        let candidates = candidates_to_lower(function, feature_set, candidates, selection, timed);
        let forms = function.forms(feature_set);
        // The plain candidate of a network stands right before the candidate that
        // shares its masks, so the plain listing of a form is there when the sharing
        // candidate of that form asks for it.
        let plain = plain_of(&candidates);
        let mut lower = |symbol: &str,
                         name: String,
                         candidate: Candidate<'a>,
                         stage1: String,
                         form: Form,
                         own_plain: Option<&Built<'a>>| {
            build(
                tools,
                feature_set,
                Source {
                    candidate,
                    name,
                    stage1,
                    form,
                },
                own_plain,
                &mut cache,
                progress,
            )
            .map_err(|e| format!("{symbol}_{}: {e}", feature_set.name))
        };
        let mut built: Vec<Built<'a>> = Vec::with_capacity(candidates.len());
        for (index, candidate) in candidates.iter().copied().enumerate() {
            let name = function.name_at(feature_set);
            let made = lower(
                &function.symbol,
                name.clone(),
                candidate,
                function.stage1(candidate.variant, &name),
                Form::Aligned,
                plain[index].map(|at| &built[at]),
            )?;
            built.push(made);
        }
        let mut masked: Vec<Built<'a>> = Vec::new();
        if forms.contains(&Form::Pointer) {
            masked = Vec::with_capacity(candidates.len());
            for (index, candidate) in candidates.iter().copied().enumerate() {
                let name = function.drop_in_symbol();
                let made = lower(
                    &name,
                    name.clone(),
                    candidate,
                    function.stage1_masked(candidate.variant),
                    Form::Pointer,
                    plain[index].map(|at| &masked[at]),
                )?;
                masked.push(made);
            }
        }
        let mut multi: Vec<Built<'a>> = Vec::new();
        if forms.contains(&Form::Multi) {
            multi = Vec::with_capacity(candidates.len());
            for (index, candidate) in candidates.iter().copied().enumerate() {
                let name = function.multi_symbol();
                let made = lower(
                    &name,
                    name.clone(),
                    candidate,
                    function.stage1_multi(candidate.variant),
                    Form::Multi,
                    plain[index].map(|at| &multi[at]),
                )?;
                multi.push(made);
            }
        }
        let drops = drops_shared(&candidates, &plain, &[&built, &masked, &multi]);
        let kept = |list: Vec<Built<'a>>| -> Vec<Built<'a>> {
            list.into_iter()
                .enumerate()
                .filter(|(index, _)| !drops[*index])
                .map(|(_, built)| built)
                .collect()
        };
        feature_sets.push(FeatureSetBuild {
            feature_set,
            built: kept(built),
            masked: kept(masked),
            multi: kept(multi),
        });
    }
    model_arm_multi(tools, &mut feature_sets)?;
    Ok(feature_sets)
}

/// `plain_of` returns, for each candidate of `candidates`, the index of the plain
/// candidate of its own network, and `None` for that plain candidate itself.
/// [`candidates_to_lower`] puts the two candidates of one network next to each other,
/// the plain one first, which its test pins.
fn plain_of(candidates: &[Candidate]) -> Vec<Option<usize>> {
    candidates
        .iter()
        .enumerate()
        .map(|(index, candidate)| {
            if candidate.shares {
                index.checked_sub(1)
            } else {
                None
            }
        })
        .collect()
}

/// `drops_shared` answers, per candidate of `candidates`, whether the run leaves it
/// out of the list of candidates. A candidate that shares select masks goes when
/// every listing it gave is the code the plain candidate of its own network gave.
/// Two listings that read alike through every tool are one listing: nothing chooses
/// between them, neither the model of design decision D22, nor the table it writes into
/// `generated/selection.md`, nor the timing of `cargo xtask gen --dynamic-select`.
///
/// `plain` is the answer of [`plain_of`] for the same candidates. `listings` holds the
/// listing of every candidate in each of the forms the feature set writes, each list
/// in the order of `candidates`. A form the feature set writes nothing for holds an
/// empty list and says nothing.
fn drops_shared(
    candidates: &[Candidate],
    plain: &[Option<usize>],
    listings: &[&[Built]],
) -> Vec<bool> {
    candidates
        .iter()
        .enumerate()
        .map(|(index, candidate)| {
            candidate.shares
                && plain[index].is_some_and(|at| {
                    listings
                        .iter()
                        .all(|list| list.is_empty() || list[index].same_code(&list[at]))
                })
        })
        .collect()
}

/// `candidates_to_lower` returns the candidates of `function` that the run lowers
/// at `feature_set`: every one of them where a choice is actually made, which is a
/// feature set with an `llvm-mca` model, a feature set with a timed winner, or any
/// feature set in the dynamic selection. Elsewhere nothing reads the other
/// candidates, so the run lowers the network of the rule alone (design decision D22).
///
/// At a feature set whose written select mask costs an operation of its own, each
/// network stands twice: the listing of the run that leaves [`SHARE_SELECT_MASKS`]
/// off, then the listing of the run that sets it and so lets a layer take the bits
/// no pair of its layer decides from a mask it already writes. The model of the
/// feature set chooses among all of them, as it chooses among the networks
/// ([`FeatureSetBuild::static_choice`]). A feature set without a model is offered
/// no sharing candidate, because nothing there could tell whether the borrowing
/// paid. The plain listing stands first in each pair, so a pair the model sees as
/// alike keeps it.
fn candidates_to_lower<'a>(
    function: &catalog::Function,
    feature_set: &FeatureSet,
    candidates: &'a [catalog::Variant],
    selection: Selection,
    timed: &select::TimedWinners,
) -> Vec<Candidate<'a>> {
    let chooses = feature_set.mca.is_some()
        || selection == Selection::Dynamic
        || timed.contains_key(&(function.symbol.clone(), feature_set.name.to_string()));
    let networks: &[catalog::Variant] = if chooses {
        candidates
    } else {
        &candidates[..1]
    };
    let shares = feature_set.shares_masks();
    let mut list = Vec::with_capacity(networks.len() * 2);
    for variant in networks {
        list.push(Candidate {
            variant,
            shares: false,
        });
        if shares {
            list.push(Candidate {
                variant,
                shares: true,
            });
        }
    }
    list
}

/// `listing_units` returns the work [`lower_function`] has for `function`: one
/// unit per listing it runs through the toolchain. The progress line counts these
/// units, so the two rules it reads, [`candidates_to_lower`] and
/// [`catalog::Function::forms`], are the ones the lowering itself obeys.
///
/// The number is the lowering alone. The two Arm multi models of
/// [`model_arm_multi`] and the writing of the files follow the last listing, so
/// the line can stand at its total for a short while before the run ends.
fn listing_units(
    function: &catalog::Function,
    selection: Selection,
    timed: &select::TimedWinners,
    only: &[&'static FeatureSet],
) -> usize {
    function
        .feature_sets()
        .iter()
        .copied()
        .zip(function.candidates())
        .filter(|(feature_set, _)| keeps(feature_set, only))
        .map(|(feature_set, candidates)| {
            candidates_to_lower(function, feature_set, candidates, selection, timed).len()
                * function.forms(feature_set).len()
        })
        .sum()
}

/// `model_arm_multi` models the multi listing of the two Arm feature sets of one
/// function, which is the number the choice between those two listings reads
/// (design decision D23). No other feature set models a multi listing: the instruction
/// counts of one call say nothing about a form that sorts its arrays in a loop
/// (design decision D17). A candidate whose two listings are the same code stays
/// unmeasured, because one listing has one cost, and the SVE2 copy of it goes
/// unwritten either way.
fn model_arm_multi(tools: &Tools, feature_sets: &mut [FeatureSetBuild]) -> Result<(), String> {
    let Some(sve2_at) = feature_sets
        .iter()
        .position(|build| build.feature_set.name == SVE2_SET)
    else {
        return Ok(());
    };
    let (before, from_sve2) = feature_sets.split_at_mut(sve2_at);
    let Some(neon) = before
        .iter_mut()
        .find(|build| build.feature_set.name == NEON_SET)
    else {
        return Ok(());
    };
    let sve2 = &mut from_sve2[0];
    let (neon_feature_set, sve2_feature_set) = (neon.feature_set, sve2.feature_set);
    for (neon_built, sve2_built) in neon.multi.iter_mut().zip(&mut sve2.multi) {
        if neon_built.same_code(sve2_built) {
            continue;
        }
        for (built, feature_set) in [
            (neon_built, neon_feature_set),
            (sve2_built, sve2_feature_set),
        ] {
            let Some(model) = feature_set.mca else {
                continue;
            };
            built.cycles = Some(model_cycles(
                tools,
                &mca_flags(feature_set, model),
                &built.raw,
            )?);
        }
    }
    Ok(())
}

/// `emit` keeps one candidate of `function` at each feature set and makes its
/// generated files (design decision D22). It keeps the timed winner of `timed`
/// while the candidate listings are the ones that were timed, and the static
/// choice otherwise. The multi form keeps the same network, and the drop-in form
/// the network of [`masked_candidate`].
fn emit(
    function: &catalog::Function,
    feature_sets: &[FeatureSetBuild],
    timed: &select::TimedWinners,
) -> Lowered {
    let symbol = &function.symbol;
    let mut outputs = Vec::new();
    let mut counts = Vec::new();
    let mut choices = Vec::new();
    let mut networks = Vec::new();
    let mut stale = 0;
    // The kept candidate of every feature set, with the times of the timed winner
    // that holds it, in the order of `feature_sets`. The choice between the two Arm
    // listings reads the listings of two feature sets at once, so it needs both before
    // either of them goes out (design decision D23).
    let mut chosen: Vec<(usize, Option<Vec<f64>>)> = Vec::with_capacity(feature_sets.len());
    for build in feature_sets {
        let entry = timed.get(&(symbol.clone(), build.feature_set.name.to_string()));
        let winner = entry.and_then(|entry| entry.winner(&build.fingerprint(), build.built.len()));
        if entry.is_some() && winner.is_none() {
            stale += 1;
        }
        let (kept, times) = winner.map_or_else(
            || (build.static_choice(), None),
            |(kept, times)| (kept, Some(times.to_vec())),
        );
        chosen.push((kept, times));
    }
    let kept_of: Vec<usize> = chosen.iter().map(|(kept, _)| *kept).collect();
    let arm = ArmListings::of(feature_sets, &kept_of);
    // Only a value sort lets the AVX-512 feature set run the AVX2 listing of the
    // function (design decision D27). The families below it name a CPU feature set in
    // their symbol, so a listing of one of them stays the listing of the feature set
    // the symbol names.
    let x86 = match function.family() {
        catalog::Kind::Sort => BorrowedListing::of(feature_sets, &kept_of),
        // The merge family reads two arrays and answers through a third, and D27
        // measured its margin between the two listings of a value sort alone; the
        // borrow stays closed here until the model is read at a merge listing as
        // well.
        catalog::Kind::Merge
        | catalog::Kind::TopK
        | catalog::Kind::KeyValue
        | catalog::Kind::StableKeyValue
        | catalog::Kind::TopKKeyValue
        | catalog::Kind::GpuSort => None,
    };
    for (build, (kept, times)) in feature_sets.iter().zip(chosen) {
        let feature_set = build.feature_set;
        networks.push(build.built[kept].variant.spec());
        if build.built.len() > 1 {
            choices.push(select::Choice {
                function: function.name_at(feature_set),
                feature_set: feature_set.title,
                candidates: build
                    .networks()
                    .into_iter()
                    .zip(build.built.iter().map(|built| built.cycles))
                    .collect(),
                times,
                kept,
            });
        }
        // The AVX-512 feature set sorts with the AVX2 listing when the model makes
        // that code the cheaper of the two (design decision D27).
        let borrowed = x86.as_ref().filter(|borrow| {
            borrow.borrowed && delegation(feature_set, StandsIn::Rename).is_some()
        });
        let aligned = catalog::ListingId::of_form(function, Form::Aligned, feature_set);
        let (files, row) = form_files(
            &aligned,
            &function.name_at(feature_set),
            borrowed.map_or(&build.built[kept], |borrow| borrow.plain),
            arm.ships(feature_set, Form::Aligned),
        );
        outputs.extend(files);
        counts.push(match borrowed {
            Some(_) => row.with_avx2_listing(),
            None => row,
        });
        let masked_at = masked_candidate(function, build, kept, feature_set);
        if let Some(masked) = build.masked.get(masked_at) {
            let drop_in = catalog::ListingId::of_form(function, Form::Pointer, feature_set);
            let name = drop_in.symbol();
            let (files, row) = form_files(&drop_in, &name, masked, true);
            outputs.extend(files);
            counts.push(row);
        }
        if let Some(multi) = build.multi.get(kept) {
            // The multi listing sorts its arrays inside a loop, so the
            // instruction counts of one call, which
            // `generated/instruction-counts.md` holds, say nothing about it:
            // the table keeps no row for the form (design decision D17).
            let multi_form = catalog::ListingId::of_form(function, Form::Multi, feature_set);
            let name = multi_form.symbol();
            let (files, _counts) = form_files(
                &multi_form,
                &name,
                borrowed.and_then(|borrow| borrow.multi).unwrap_or(multi),
                arm.ships(feature_set, Form::Multi),
            );
            outputs.extend(files);
        }
    }
    choices.extend(arm.choices(symbol, &function.multi_symbol()));
    if let Some(borrow) = x86.filter(|borrow| !borrow.same_code) {
        // The row compares the two listings a function has across the x86 feature
        // sets and names the function by its symbol, as the row of the two Arm
        // listings does: neither names one listing.
        choices.push(select::Choice {
            function: symbol.clone(),
            feature_set: borrow.delegate.pair_title,
            candidates: vec![
                (borrow.delegate.candidates[0].to_string(), borrow.own.cycles),
                (
                    borrow.delegate.candidates[1].to_string(),
                    borrow.plain.cycles,
                ),
            ],
            times: None,
            kept: usize::from(borrow.borrowed),
        });
    }
    Lowered {
        outputs,
        counts,
        networks,
        choices,
        stale,
    }
}

/// `masked_candidate` returns the index of the candidate whose network the masked
/// listing of `build` takes. A masked listing reads, sorts and writes one vector, so a
/// vector that ends in the middle of a register is split by the toolchain into a
/// register and a tail, and every pair of its network that straddles that split costs a
/// permute over both sources. The network of a candidate that fills whole registers
/// needs none of them, so a masked listing of that network can be the cheaper of the
/// two even though it sorts the lanes no caller holds. The moves stay within the slice
/// either way (design decision D4), and both forms see the same candidates, the model and
/// the instruction counts (design decisions D1, D21 and D22).
///
/// The padded form is therefore taken only where the listing says it is worth it: see
/// [`worth_the_padding`]. A listing shorter than one register cannot straddle, one that
/// already fills whole registers has nothing to gain, and a function whose candidates
/// hold no register-filling network wider than the kept one keeps that network.
fn masked_candidate(
    function: &catalog::Function,
    build: &FeatureSetBuild<'_>,
    kept: usize,
    feature_set: &FeatureSet,
) -> usize {
    if function.family() != catalog::Kind::Sort {
        return kept;
    }
    let Some(own) = build.built.get(kept) else {
        return kept;
    };
    let Some(straddling) = build.masked.get(kept) else {
        return kept;
    };
    let lanes = u64::from(feature_set.register_bits) / u64::from(function.element.bits());
    let inputs = u64::from(own.variant.inputs());
    if inputs <= lanes || inputs % lanes == 0 {
        return kept;
    }
    let fills = |built: &Built<'_>| {
        let wider = u64::from(built.variant.inputs());
        wider >= inputs && wider % lanes == 0
    };
    build
        .built
        .iter()
        .enumerate()
        .filter(|(_, padded)| fills(padded))
        .filter_map(|(index, _)| {
            let padded = build.masked.get(index)?;
            let wider = padded.variant.inputs();
            worth_the_padding(straddling, padded).then_some((index, wider))
        })
        .min_by_key(|&(_, wider)| wider)
        .map_or(kept, |(index, _)| index)
}

/// `worth_the_padding` tells whether the masked listing of a wider network is worth
/// padding the vector of `straddling` up to. It is where the padding takes back more
/// instructions than the extra lanes cost: the padded listing holds at least a
/// sixteenth fewer instructions, or the model measures it cheaper and adds no
/// instruction. The model cannot decide this on its own: of the two masked listings of
/// 40 values of a 16-bit type it gives the padded one, which holds no permute over both
/// sources, more cycles than the straddling one, while the processor sorts the same
/// slice in less time with it — a `vpermi2w` over a `zmm` costs more here than
/// `llvm-mca` models, and the instruction counts of the two listings tell the truth
/// about it.
fn worth_the_padding(straddling: &Built<'_>, padded: &Built<'_>) -> bool {
    let (before, after) = (straddling.instructions, padded.instructions);
    after * 16 <= before * 15
        || padded.cycles.is_some_and(|padded| {
            straddling
                .cycles
                .is_some_and(|straddling| padded < straddling && after <= before)
        })
}

/// The listings of one form of a function at the two Arm feature sets
/// (design decision D23). The two feature sets lower the same 128-bit networks, so for
/// most functions the SVE2 listing is the NEON listing under another name, and
/// the package would carry the same code twice against the 10 MiB that
/// crates.io allows (design decision D20). The `Sve2` token may call the NEON
/// listing: SVE2 is an Armv9 feature, and Armv9 includes Advanced SIMD.
#[derive(Clone, Copy)]
struct ArmPair {
    /// The cycles one call costs in the `llvm-mca` model of each listing, the
    /// NEON listing first, or `None` for a listing nothing modelled.
    cycles: (Option<f64>, Option<f64>),
    /// Whether the two listings are the same code.
    same_code: bool,
}

impl ArmPair {
    /// `ships` tells whether the run writes the SVE2 listing of the pair, which the
    /// substitution of the Arm row decides. An unmodelled feature set, or a listing
    /// the model cannot tell apart from the NEON one, keeps only the NEON listing.
    fn ships(self, delegate: Delegate) -> bool {
        delegate.stands_in(self.cycles.0, self.cycles.1, self.same_code)
    }
}

/// The choice between the two Arm listings of every form of one function
/// (design decision D23).
#[derive(Clone, Copy)]
struct ArmListings {
    /// The substitution the Arm feature set made with the NEON listing, or `None`
    /// when the run lowers no listing of it.
    delegate: Option<Delegate>,
    /// The pair of the plain form, or `None` when a feature set holds no plain form.
    plain: Option<ArmPair>,
    /// The pair of the multi form, or `None` for a function without that form.
    multi: Option<ArmPair>,
}

impl ArmListings {
    /// `of` pairs the kept listing of each form at the two Arm feature sets of one
    /// function.
    fn of(feature_sets: &[FeatureSetBuild], kept_of: &[usize]) -> ArmListings {
        let pair = |form: Form| -> Option<ArmPair> {
            let at = |name: &str| {
                feature_sets
                    .iter()
                    .zip(kept_of)
                    .find(|(build, _)| build.feature_set.name == name)
                    .and_then(|(build, &kept)| build.listing(kept, form))
            };
            let neon = at(NEON_SET)?;
            let sve2 = at(SVE2_SET)?;
            Some(ArmPair {
                cycles: (neon.cycles, sve2.cycles),
                same_code: neon.same_code(sve2),
            })
        };
        ArmListings {
            delegate: feature_sets
                .iter()
                .find_map(|build| delegation(build.feature_set, StandsIn::Call)),
            plain: pair(Form::Aligned),
            multi: pair(Form::Multi),
        }
    }

    /// `ships` tells whether the run writes the listing of `form` at `feature_set`.
    /// A feature set that does not run another one's listing always writes its own.
    fn ships(&self, feature_set: &FeatureSet, form: Form) -> bool {
        let Some(delegate) = delegation(feature_set, StandsIn::Call) else {
            return true;
        };
        let pair = match form {
            Form::Aligned => self.plain,
            // The pointer form stands at the one feature set that has a masked
            // move, which is never an Arm feature set, so nothing stands in for it.
            Form::Pointer => return true,
            Form::Multi => self.multi,
        };
        pair.is_some_and(|pair| pair.ships(delegate))
    }

    /// `choices` returns the rows of `generated/selection.md` that name which
    /// listing of each pair the package ships. A form a feature set does not hold gets
    /// no row.
    fn choices(&self, plain_symbol: &str, multi_symbol: &str) -> Vec<select::Choice> {
        let Some(delegate) = self.delegate else {
            return Vec::new();
        };
        let row = |function: &str, pair: ArmPair| select::Choice {
            function: function.to_string(),
            feature_set: delegate.pair_title,
            candidates: vec![
                (delegate.candidates[0].to_string(), pair.cycles.0),
                (delegate.candidates[1].to_string(), pair.cycles.1),
            ],
            times: None,
            kept: usize::from(pair.ships(delegate)),
        };
        let mut rows = Vec::new();
        if let Some(pair) = self.plain {
            rows.push(row(plain_symbol, pair));
        }
        if let Some(pair) = self.multi {
            rows.push(row(multi_symbol, pair));
        }
        rows
    }
}

/// The plain listing of the AVX-512 feature set, which may be the AVX2 listing of
/// the function (design decision D27). One 512-bit minimum or maximum reaches
/// one port of the modelled CPU, while a 256-bit one reaches two of them, so
/// for some shapes the narrower code is the cheaper one even though it does
/// twice the compare instructions for a value. The AVX-512 machine runs the
/// AVX2 listing as it runs any other: its capability token proves a superset
/// of the instructions.
struct BorrowedListing<'a> {
    /// The substitution the AVX-512 feature set made with the AVX2 listing: the
    /// listing that stands in, the saving it must bring, and the words of the
    /// pair's row of `generated/selection.md`.
    delegate: Delegate,
    /// The kept listing of the plain form at the AVX-512 feature set, which `plain`
    /// may stand in for.
    own: &'a Built<'a>,
    /// The kept listing of the plain form at the AVX2 feature set.
    plain: &'a Built<'a>,
    /// The kept listing of the multi form at the AVX2 feature set, or `None` for a
    /// function without that form. The multi form follows the plain form
    /// unmeasured: its loop is the same code either way, so the plain form's
    /// margin carries it.
    multi: Option<&'a Built<'a>>,
    /// Whether the two plain listings are the same code, which leaves the pair with
    /// no borrow and no row of `generated/selection.md`.
    same_code: bool,
    /// Whether the AVX-512 feature set runs `plain` in place of `own`, which
    /// [`Delegate::stands_in`] decides.
    borrowed: bool,
}

impl<'a> BorrowedListing<'a> {
    /// `of` compares the kept listings of the plain form at the two x86 feature sets
    /// of one function. It returns `None` when either feature set holds no plain
    /// form, or when `llvm-mca` left either cost unmeasured: a missing cost is no
    /// comparison, and the pair then gets neither a borrow nor a row.
    fn of(feature_sets: &'a [FeatureSetBuild<'a>], kept_of: &[usize]) -> Option<Self> {
        let at = |name: &str| {
            feature_sets
                .iter()
                .zip(kept_of)
                .find(|(build, _)| build.feature_set.name == name)
                .map(|(build, &kept)| (build, kept))
        };
        let (high, high_kept) = at(AVX512_SET)?;
        let delegate = delegation(high.feature_set, StandsIn::Rename)?;
        let (low, low_kept) = at(delegate.to)?;
        let own = high.listing(high_kept, Form::Aligned)?;
        let plain = low.listing(low_kept, Form::Aligned)?;
        let (own_cycles, plain_cycles) = (own.cycles?, plain.cycles?);
        let multi = if high.multi.is_empty() {
            None
        } else {
            low.listing(low_kept, Form::Multi)
        };
        let same_code = own.same_code(plain);
        Some(BorrowedListing {
            delegate,
            own,
            plain,
            multi,
            same_code,
            borrowed: delegate.stands_in(Some(own_cycles), Some(plain_cycles), same_code),
        })
    }
}

/// The comment style of the language a generated file is written in, which decides
/// how [`banner`] frames the line that opens the file.
#[derive(Clone, Copy)]
pub(crate) enum Comment {
    /// A comment that runs to the end of its line and opens with `marker`, as the
    /// assembly of each family, MLIR, LLVM IR and Rust write it.
    Line(&'static str),
    /// The comment of HTML, which the markdown tables of the run carry.
    Html,
}

impl Comment {
    /// `marker` is the text that opens the comment, which the reader of a listing
    /// needs too: it is what tells a comment from an instruction.
    pub(crate) fn marker(self) -> &'static str {
        match self {
            Comment::Line(marker) => marker,
            Comment::Html => "<!--",
        }
    }

    /// `closing` is the text that closes the comment on the line it opened on, and
    /// nothing for a comment that ends with its own line.
    fn closing(self) -> &'static str {
        match self {
            Comment::Line(_) => "",
            Comment::Html => " -->",
        }
    }
}

/// What the banner line of a generated file names about the text it opens.
pub(crate) enum Origin<'a> {
    /// The file or folder the text was made from.
    MadeFrom(&'a str),
    /// The package the file is written for, which its build script reads.
    WrittenFor(&'a str),
}

/// The comment style of the banner of a listing. Every listing of the run opens its
/// file with this marker, whatever family its CPU is of, while `llc` writes the
/// comments of its own body with the marker of the family ([`Arch::comment`]).
const ASM_BANNER: Comment = Comment::Line("#");

/// `banner` returns the line that opens a generated file and says where it
/// comes from, so that nobody edits by hand a file that `cargo xtask gen` owns
/// (`docs/code-style.md` section 3). `comment` is the comment style of the file's
/// language, and `origin` names what the file was generated from, or `None`
/// where the file has no single source that its own name does not already tell.
pub(crate) fn banner(comment: Comment, origin: Option<Origin<'_>>) -> String {
    let named = origin.map_or(String::new(), |origin| match origin {
        Origin::MadeFrom(source) => format!(" from {source}"),
        Origin::WrittenFor(package) => format!(" for {package}"),
    });
    format!(
        "{} Generated by cargo xtask gen{named}. Do not edit by hand.{}\n",
        comment.marker(),
        comment.closing(),
    )
}

/// `made_from` returns the words the banner that opens a stage-1 file carries about
/// the network its listing was built from. A family names the file behind its
/// network, or the construction that built it where no file of `data/` stands behind
/// the network. The top-k family of design decision D24 that answers with the kept
/// values alone names the construction instead, because the comment of its own
/// listing names the network that way, and its caller reads nothing of the network
/// but the choice that construction makes.
fn made_from(listing: &catalog::ListingId, variant: &catalog::Variant) -> String {
    match listing.kind {
        catalog::ListingKind::TopK { .. } => variant.phrase(),
        catalog::ListingKind::Sort { .. }
        | catalog::ListingKind::Experiment { .. }
        | catalog::ListingKind::KeyValue { .. }
        | catalog::ListingKind::TopKKeyValue { .. }
        | catalog::ListingKind::StableKeyValue { .. }
        | catalog::ListingKind::Merge { .. }
        | catalog::ListingKind::GpuSort { .. } => variant.provenance(),
    }
}

/// `form_files` returns the generated files of the lowered form `built` of
/// `listing`, every stage of design decision D7, and the instruction counts of its
/// listing. The name of every file and the symbol the listing defines come from the
/// listing itself (design decision D25). With `ship` false the run writes no file of the
/// listing: its counts keep their row, marked with the listing that stands in for it,
/// because the bindings of that feature set call the NEON listing (design decision D23).
fn form_files(
    listing: &catalog::ListingId,
    name: &str,
    built: &Built,
    ship: bool,
) -> (Vec<Output>, counts::Counts) {
    let feature_set = listing.feature_set;
    let file = listing.stem();
    let stage1_path = Path::new(MLIR_DIR).join(format!("{file}.sortnet.mlir"));
    let stage1_origin = crate::shown(&stage1_path);
    // The name the listing carries is the one that renames: a listing borrowed from
    // another feature set (design decision D27) carries that one's name. A candidate
    // the tests hand over names no function, and then the symbol is the name its
    // `llc` output would have carried.
    let own = listing.symbol();
    let from = if built.name.is_empty() {
        own.as_str()
    } else {
        &built.name
    };
    let asm = listing::clean_for(&built.raw, from, &listing.link_name(), feature_set.arch);
    let mut row = counts::Counts::of(name, feature_set.title, &asm, feature_set.arch);
    if let Some(cycles) = built.cycles {
        row = row.with_mca_cycles(cycles);
    }
    if !ship {
        return (Vec::new(), row.with_neon_listing());
    }
    let files = vec![
        Output {
            path: stage1_path,
            text: banner(
                Comment::Line("//"),
                Some(Origin::MadeFrom(&made_from(listing, built.variant))),
            ) + &built.stage1,
        },
        Output {
            path: Path::new(MLIR_DIR).join(format!("{file}.llvm.mlir")),
            text: banner(Comment::Line("//"), Some(Origin::MadeFrom(&stage1_origin)))
                + &built.llvm_mlir,
        },
        Output {
            path: Path::new(MLIR_DIR).join(format!("{file}.ll")),
            text: banner(Comment::Line(";"), Some(Origin::MadeFrom(&stage1_origin))) + &built.ll,
        },
        Output {
            path: Path::new(ASM_DIR)
                .join(feature_set.name)
                .join(format!("{file}.s")),
            text: banner(ASM_BANNER, Some(Origin::MadeFrom(&stage1_origin))) + &asm,
        },
    ];
    (files, row)
}

/// The stage 1 of one form of one candidate of a function, with the name its
/// function carries: the input of [`build`]. The key-value family names the
/// function differently at every feature set (design decision D18), so the name
/// travels with the text rather than being read back out of it.
pub(crate) struct Source<'a> {
    candidate: Candidate<'a>,
    name: String,
    stage1: String,
    form: Form,
}

/// `build` lowers `source`, the stage 1 of one form of one candidate of a
/// function with the network of its variant, at `feature_set` to its listing.
/// The candidate answers [`SHARE_SELECT_MASKS`], and the answer picks the pass
/// string, which is what makes two listings out of one network.
///
/// `plain` is the listing that the plain candidate of the same network gave in the
/// same form, or `None` for that plain candidate itself. The two candidates ask the
/// pass one question with two answers, so where the pass answers both with one
/// module, the tools after the pass have nothing left to decide: the same text
/// through the same flags gives the same listing and the same modelled cycles, and
/// the run keeps the plain listing instead of asking for them again.
///
/// This is the unit the progress line counts: one listing through the pass is one
/// step, reported to `progress`.
fn build<'a>(
    tools: &Tools<'_>,
    feature_set: &FeatureSet,
    source: Source<'a>,
    plain: Option<&Built<'a>>,
    cache: &mut IrCache,
    progress: Option<&Progress>,
) -> Result<Built<'a>, String> {
    let Source {
        candidate,
        name,
        stage1,
        form,
    } = source;
    let Candidate { variant, shares } = candidate;
    let pass = if shares {
        feature_set.pass_with_shared_masks()
    } else {
        pass_flags(feature_set)
    };
    let (llvm_mlir, ir) = match reused(cache, &stage1, form, &pass) {
        Some((llvm_mlir, ll)) => (llvm_mlir.to_string(), Some(ll.to_string())),
        None => {
            let mut passes = vec![pass.as_str()];
            passes.extend(form.to_llvm());
            (tools.run(Stage::Opt, &passes, &stage1)?, None)
        }
    };
    // The listing is through the pass: one unit of the run's work is done.
    if let Some(progress) = progress {
        progress.tick();
    }
    if let Some(plain) = plain.filter(|plain| plain.llvm_mlir == llvm_mlir) {
        return Ok(Built {
            variant,
            name,
            stage1,
            llvm_mlir,
            ll: plain.ll.clone(),
            raw: plain.raw.clone(),
            cycles: plain.cycles,
            instructions: plain.instructions,
            shares,
        });
    }
    let ll = match ir {
        Some(ll) => ll,
        None => {
            let ll = tools.run(Stage::Translate, &["--mlir-to-llvmir"], &llvm_mlir)?;
            cache.push((stage1.clone(), form, pass, llvm_mlir.clone(), ll.clone()));
            ll
        }
    };
    let args = llc_flags(feature_set);
    let raw = tools.run(Stage::Llc, &args, &ll)?;
    // The model reads the raw listing, not the cleaned one: `clean` removes
    // the `.intel_syntax noprefix` line that `llvm-mca` needs.
    let cycles = match (form.modelled(), feature_set.mca) {
        (true, Some(model)) => Some(model_cycles(tools, &mca_flags(feature_set, model), &raw)?),
        (false, _) | (true, None) => None,
    };
    let instructions = counts::instructions(&raw);
    Ok(Built {
        variant,
        name,
        stage1,
        llvm_mlir,
        ll,
        raw,
        cycles,
        instructions,
        shares,
    })
}

/// `model_cycles` returns the cycles that one call of `listing` costs in the
/// `llvm-mca` model that `args` names, which is the number the choice among the
/// candidates of a function reads (design decision D22). The flags hold the CPU
/// and the model, and the listing is the raw `llc` output, so the two of them
/// decide the number, and an earlier run that modelled the same listing under
/// the same flags left the number where this run can read it back.
fn model_cycles(tools: &Tools, args: &[&str], listing: &str) -> Result<f64, String> {
    let inputs: Vec<&str> = args.iter().copied().chain([listing]).collect();
    if let Some(cycles) = tools
        .cache
        .and_then(|cache| cache.get(Stage::Mca, &inputs))
        .and_then(|text| text.parse::<f64>().ok())
    {
        return Ok(cycles);
    }
    let began = Instant::now();
    let cycles = mca::cycles_per_call(tools.toolchain, args, listing)?;
    if let Some(cache) = tools.cache {
        cache.ran(Stage::Mca, began.elapsed().as_secs_f64());
        cache.put(Stage::Mca, &inputs, &cycles.to_string());
    }
    Ok(cycles)
}

/// `stale_files` returns the files under `generated/` that `gen` does not
/// make, relative to `root`.
fn stale_files(root: &Path, outputs: &[Output]) -> Result<Vec<PathBuf>, String> {
    let made: std::collections::BTreeSet<&Path> =
        outputs.iter().map(|output| output.path.as_path()).collect();
    let mut stale = Vec::new();
    let mut pending = vec![PathBuf::from(GENERATED)];
    while let Some(dir) = pending.pop() {
        if !root.join(&dir).is_dir() {
            continue;
        }
        let entries = std::fs::read_dir(root.join(&dir))
            .map_err(|e| format!("{}: {e}", crate::shown(&dir)))?;
        for entry in entries {
            let entry = entry.map_err(|e| format!("{}: {e}", crate::shown(&dir)))?;
            let path = dir.join(entry.file_name());
            if entry.path().is_dir() {
                pending.push(path);
            } else if !made.contains(path.as_path()) {
                stale.push(path);
            }
        }
    }
    stale.sort();
    Ok(stale)
}

/// `uncalled_masked_sort` tells whether `path` is one of the files of the masked listing of
/// a plain sort of a size no arm of a drop-in dispatcher calls. Those are the only files
/// that [`bindings::DropInPlan::writes`] leaves out of a run (design decisions D21 and D25).
fn uncalled_masked_sort(
    path: &Path,
    listings: &std::collections::BTreeMap<String, catalog::ListingId>,
    plan: &bindings::DropInPlan,
) -> bool {
    listing_stem(path)
        .and_then(|stem| listings.get(stem))
        .is_some_and(|listing| !plan.writes(listing))
}

/// `listing_stem` returns the name [`catalog::listing_map`] holds a listing under, when
/// `path` is one of the four files of that listing, and `None` when it names no listing (design
/// decision D7). The files of a listing share its name and differ in their suffix.
fn listing_stem(path: &Path) -> Option<&str> {
    let name = path.file_name()?.to_str()?;
    [".s", ".sortnet.mlir", ".llvm.mlir", ".ll"]
        .into_iter()
        .find_map(|suffix| name.strip_suffix(suffix))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures;
    use sortnet_cli::Filter;

    /// The progress counter counts one unit per listing the lowering runs: every
    /// candidate of a feature set the model chooses among, and the network of the rule
    /// alone at the other feature sets, each in the forms the function has. The rule
    /// lives in [`candidates_to_lower`] and [`catalog::Function::forms`], which the
    /// lowering reads too, so this pins what a run counts against what it does.
    #[test]
    fn the_progress_counts_one_unit_per_listing_of_a_function() {
        let timed = select::TimedWinners::new();
        for function in fixtures::sorts() {
            let expected: usize = units_of(function, |feature_set, candidates| {
                if feature_set.mca.is_some() {
                    candidates.len() * (1 + usize::from(feature_set.shares_masks()))
                } else {
                    1
                }
            });
            assert_eq!(
                listing_units(function, Selection::Static, &timed, &[]),
                expected,
                "{}: the counter counts another number of listings than the lowering writes",
                function.symbol
            );
        }
    }

    /// A run that names feature sets with `--feature-set` lowers only theirs, and the
    /// counter counts only theirs. The AVX-512 feature set and the AVX2 feature set
    /// are the pair this matters for: the model may let one listing stand at both
    /// (design decision D27), so a filtered run must count neither more nor less than
    /// the listings it was asked for.
    #[test]
    fn a_run_that_names_feature_sets_counts_only_their_listings() {
        let timed = select::TimedWinners::new();
        for kept in FEATURE_SETS.iter() {
            let only = [kept];
            for function in fixtures::sorts() {
                let expected: usize = units_of(function, |feature_set, candidates| {
                    if feature_set.name != kept.name {
                        0
                    } else if feature_set.mca.is_some() {
                        candidates.len() * (1 + usize::from(feature_set.shares_masks()))
                    } else {
                        1
                    }
                });
                assert_eq!(
                    listing_units(function, Selection::Static, &timed, only.as_slice()),
                    expected,
                    "{}: a run at {} counts another number of listings than it lowers",
                    function.symbol,
                    kept.name
                );
            }
        }
    }

    /// `--feature-set` takes the name of a row of `FEATURE_SETS` or its title, in any
    /// case and with or without the `-` of the title, and an unknown name is an error
    /// that lists the names there are.
    #[test]
    fn the_feature_set_flag_takes_a_name_or_a_title() {
        for (asked, name) in [
            ("avx512", "avx512"),
            ("AVX512", "avx512"),
            ("AVX-512", "avx512"),
            ("avx-512 fp16", "avx512fp16"),
            ("avx10.2", "avx102"),
            ("SSE4.2", "sse42"),
            ("neon", "neon"),
            ("SVE2", "sve2"),
        ] {
            assert_eq!(
                feature_set_of(asked).map(|feature_set| feature_set.name),
                Ok(name),
                "{asked}"
            );
        }
        let error = feature_set_of("sse4")
            .err()
            .expect("sse4 is no feature set");
        assert!(error.contains("sse42"), "the error lists sse42: {error}");
    }

    /// The dynamic selection times every candidate on the machine, so it has no
    /// model to trust and lowers every one of them at every feature set
    /// (design decision D22). The counter counts them all, both answers of the sharing
    /// option included, because a timed winner can be the listing that shares.
    #[test]
    fn the_dynamic_selection_counts_every_candidate() {
        let timed = select::TimedWinners::new();
        for function in fixtures::sorts() {
            let expected: usize = units_of(function, |feature_set, candidates| {
                candidates.len() * (1 + usize::from(feature_set.shares_masks()))
            });
            assert_eq!(
                listing_units(function, Selection::Dynamic, &timed, &[]),
                expected,
                "{}: a dynamic run lowers another number of listings than it counts",
                function.symbol
            );
        }
    }

    /// At a feature set whose written select mask costs an operation of its own, and
    /// that has a model to say whether the borrowing pays, every network stands
    /// twice: first the listing of the run that leaves [`SHARE_SELECT_MASKS`] off,
    /// then the listing of the run that sets it. Elsewhere every network stands once,
    /// and no candidate shares (design decision D22).
    #[test]
    fn a_modelled_feature_set_with_mask_registers_offers_both_answers_of_the_option() {
        let timed = select::TimedWinners::new();
        for function in fixtures::sorts() {
            for (feature_set, candidates) in function
                .feature_sets()
                .iter()
                .copied()
                .zip(function.candidates())
            {
                let list = candidates_to_lower(
                    function,
                    feature_set,
                    candidates,
                    Selection::Static,
                    &timed,
                );
                let networks = if feature_set.mca.is_some() {
                    candidates.len()
                } else {
                    1
                };
                let each = 1 + usize::from(feature_set.shares_masks());
                assert_eq!(
                    list.len(),
                    networks * each,
                    "{} at {} lowers another number of listings",
                    function.symbol,
                    feature_set.name
                );
                for pair in list.chunks(each) {
                    assert!(!pair[0].shares, "the plain listing stands first");
                    assert!(
                        pair.iter().skip(1).all(|candidate| candidate.shares),
                        "the sharing listing follows the plain one of its own network"
                    );
                    assert!(
                        pair.iter()
                            .all(|candidate| std::ptr::eq(candidate.variant, pair[0].variant)),
                        "one network stands behind the pair"
                    );
                }
            }
        }
    }

    /// A candidate that shares select masks and gives the code of the plain candidate
    /// of its own network in every form is a second copy of that listing, so it leaves
    /// the list: the model of design decision D22, the table it writes into
    /// `generated/selection.md`, and the timing of `cargo xtask gen --dynamic-select`
    /// then see one listing where the pass answered the sharing option with the same
    /// code. A listing that differs in any form keeps both candidates, because
    /// something has to choose between them.
    #[test]
    fn the_sharing_candidate_that_copies_its_plain_candidate_leaves_the_list() {
        let function = two();
        let variant = &function.candidates()[0][0];
        let candidates = [
            Candidate {
                variant,
                shares: false,
            },
            Candidate {
                variant,
                shares: true,
            },
        ];
        let plain = plain_of(&candidates);
        let other = "sortnet_lower_two_u32_asc:\n\tvpminud\tzmm0, zmm0, zmm1\n\tret\n";
        let same = vec![
            Built::fake(variant, TWO_LISTING, None, false),
            Built::fake(variant, TWO_LISTING, None, true),
        ];
        let differs = vec![
            Built::fake(variant, TWO_LISTING, None, false),
            Built::fake(variant, other, None, true),
        ];
        let none: Vec<Built> = Vec::new();
        assert_eq!(
            drops_shared(&candidates, &plain, &[&same, &none, &none]),
            [false, true],
            "the run writes the plain listing of every form alone"
        );
        assert_eq!(
            drops_shared(&candidates, &plain, &[&differs, &none, &none]),
            [false, false],
            "the model has two listings of the sort to choose between"
        );
        assert_eq!(
            drops_shared(&candidates, &plain, &[&same, &none, &differs]),
            [false, false],
            "the multi listings differ, so both candidates stay although the sort \
             listings are alike"
        );
    }

    /// At equal modelled cycles the listing with the fewer instructions is kept, and
    /// at those the listing that shares no select mask: a borrowed mask has to earn
    /// its keep in the model, because LLVM may answer a new mask constant with other
    /// shuffles of its own.
    #[test]
    fn a_tie_of_cycles_keeps_the_fewer_instructions_and_then_the_plain_mask() {
        let function = two();
        let variant = &function.candidates()[0][0];
        let avx512 = FeatureSet::row(AVX512_SET);
        let fewer = "sortnet_lower_two_u32_asc:\n\tvpminud\tzmm0, zmm0, zmm1\n\tret\n";
        let more =
            "sortnet_lower_two_u32_asc:\n\tvpminud\tzmm0, zmm0, zmm1\n\tkmovd\tk1, eax\n\tret\n";
        assert_eq!(
            FeatureSetBuild::of_shared_pair(avx512, variant, (more, 10.0), (fewer, 10.0))
                .static_choice(),
            1,
            "the shared listing saves the mask write"
        );
        assert_eq!(
            FeatureSetBuild::of_shared_pair(avx512, variant, (fewer, 10.0), (more, 10.0))
                .static_choice(),
            0,
            "the plain listing already holds the fewer instructions"
        );
        assert_eq!(
            FeatureSetBuild::of_shared_pair(avx512, variant, (more, 10.0), (more, 10.0))
                .static_choice(),
            0,
            "the model saw no gain, so the listing keeps the plain masks"
        );
        assert_eq!(
            FeatureSetBuild::of_shared_pair(avx512, variant, (fewer, 9.0), (more, 10.0))
                .static_choice(),
            0,
            "the cycles decide before the instructions do"
        );
        assert_eq!(
            FeatureSetBuild::of_shared_pair(avx512, variant, (more, 11.0), (fewer, 10.0))
                .static_choice(),
            1,
            "the model paid for the borrowing"
        );
    }

    /// A function the model measured nowhere keeps the first candidate: the network
    /// of the rule of design decision D1 with the plain select masks, which is the
    /// listing of the run that leaves [`SHARE_SELECT_MASKS`] off.
    #[test]
    fn a_function_without_modelled_cycles_keeps_the_plain_select_masks() {
        let function = two();
        let variant = &function.candidates()[0][0];
        let avx512 = FeatureSet::row(AVX512_SET);
        let build = FeatureSetBuild::of_modelled_listings(
            avx512,
            variant,
            &["sortnet_lower_two_u32_asc:\n\tret\n", "same:\n\tret\n"],
            None,
        );
        assert_eq!(build.static_choice(), 0);
        assert!(
            !build.listing(0, Form::Aligned).expect("the first").shares,
            "a function with no cycles keeps the plain masks"
        );
    }

    /// The two candidates of one network differ by the option answer alone: the
    /// sharing string is the pass string of the feature set with
    /// [`SHARE_SELECT_MASKS`] on it, so the run that leaves the option off lowers
    /// exactly the code of [`pass_flags`].
    #[test]
    fn the_sharing_candidate_adds_the_option_to_the_pass_of_its_feature_set() {
        let avx512 = FeatureSet::row(AVX512_SET);
        assert!(avx512.shares_masks());
        assert_eq!(
            avx512.pass_with_shared_masks(),
            format!("{} {SHARE_SELECT_MASKS}", pass_flags(avx512))
        );
        for feature_set in FEATURE_SETS
            .iter()
            .filter(|feature_set| !feature_set.shares_masks())
        {
            assert!(
                !pass_flags(feature_set).contains(SHARE_SELECT_MASKS),
                "{} asks for the sharing in its pass string",
                feature_set.name
            );
        }
    }

    /// Every row of [`FEATURE_SETS`] lowers with the pass string of its own register
    /// width and of the LLVM workarounds its row asks for, and with no other option.
    /// [`pass_flags`] builds the string from the row, so the `sortnet-opt` run that
    /// writes a listing and the `llvm-mca` run that models it (design decision D22)
    /// name one width: cycles cannot rank a lowering at another width than the one
    /// the run used.
    #[test]
    fn the_pass_string_of_every_feature_set_names_its_width_and_its_switches() {
        let expected = [
            (
                "avx512",
                "--sortnet-to-vector=avx512-permute=true avx512-hide-mask=true \
                 register-bits=512",
            ),
            (
                "avx512fp16",
                "--sortnet-to-vector=avx512-permute=true avx512-hide-mask=true \
                 register-bits=512",
            ),
            (
                "avx102",
                "--sortnet-to-vector=avx512-permute=true avx512-hide-mask=true \
                 register-bits=512",
            ),
            ("avx2", "--sortnet-to-vector=register-bits=256"),
            ("sse42", "--sortnet-to-vector=register-bits=128"),
            ("neon", "--sortnet-to-vector=register-bits=128"),
            ("sve2", "--sortnet-to-vector=register-bits=128"),
        ];
        for feature_set in &FEATURE_SETS {
            let (_, want) = expected
                .iter()
                .find(|(name, _)| *name == feature_set.name)
                .unwrap_or_else(|| {
                    panic!(
                        "{} holds no expected pass string, so its row is checked against \
                         nothing",
                        feature_set.name
                    )
                });
            assert_eq!(
                &pass_flags(feature_set),
                want,
                "{} lowers with another pass string",
                feature_set.name
            );
        }
        assert_eq!(
            expected.len(),
            FEATURE_SETS.len(),
            "the expected pass strings name another set of feature sets than FEATURE_SETS \
             holds"
        );
    }

    /// `units_of` returns the listings `function` makes, counting each candidate
    /// that `lowered` names at its feature set in each of its forms: the sort itself,
    /// the pointer form at the feature set that has a mask for it, and the multi form
    /// (design decisions D21 and D17). The count follows those decisions for a value
    /// sort, which is the family [`fixtures::sorts`] holds, and does not read
    /// [`catalog::Function::forms`], so the two answer independently.
    fn units_of(
        function: &catalog::Function,
        lowered: impl Fn(&FeatureSet, &[catalog::Variant]) -> usize,
    ) -> usize {
        assert_eq!(
            function.family(),
            catalog::Kind::Sort,
            "{}: the counter of the progress line reads the value sorts alone",
            function.symbol
        );
        function
            .feature_sets()
            .iter()
            .copied()
            .zip(function.candidates())
            .map(|(feature_set, candidates)| {
                assert!(
                    !candidates.is_empty(),
                    "{} has no candidate at {}",
                    function.symbol,
                    feature_set.name
                );
                let pointer = usize::from(function.extra_forms && feature_set.masked_move);
                let multi = usize::from(function.extra_forms);
                lowered(feature_set, candidates) * (1 + pointer + multi)
            })
            .sum()
    }

    /// Versions that semver treats as compatible give the same link name, and
    /// incompatible ones give different names.
    #[test]
    fn the_link_name_holds_the_part_of_the_version_semver_compares() {
        assert_eq!(compatible_version("0.0.3"), "0_0_3");
        assert_eq!(compatible_version("0.1.0"), "0_1");
        assert_eq!(compatible_version("0.1.7"), "0_1");
        assert_eq!(compatible_version("0.2.0-rc.1"), "0_2");
        assert_eq!(compatible_version("1.4.2"), "1");
        assert_eq!(compatible_version("2.0.0+build"), "2");
    }

    /// Every feature the `llc` flags of an x86 feature set turn on reaches one of the
    /// two lists its capability token proves it with: a check `cargo xtask gen` writes
    /// from [`token_features`], or a read of `CPUID` that [`FeatureSet::token_reads`]
    /// names. A feature that reaches neither lets a listing hold an instruction no check
    /// of the token covers, and a CPU too old for the code would pass `detect` and fault.
    /// The call of [`token_features`] also holds that the `-mcpu=` of every row names a
    /// level [`X86_64_LEVELS`] knows, since a baseline the table leaves out stands for
    /// features no check asks the processor about.
    #[test]
    fn every_feature_the_llc_flags_turn_on_reaches_a_check_of_the_token() {
        for feature_set in FEATURE_SETS.iter().filter(|set| set.arch == Arch::X86) {
            let checked = token_features(feature_set);
            let added = added_feature_names(feature_set);
            for name in &added {
                assert!(
                    checked.contains(name) || feature_set.token_reads.contains(name),
                    "{}: its llc flags turn on {name}, which reaches neither a check that \
                     gen writes for its token nor the CPUID reads that list names",
                    feature_set.name
                );
            }
            for name in feature_set.token_reads {
                assert!(
                    added.contains(name),
                    "{}: its token reads {name} from CPUID, which no flag of its row \
                     turns on",
                    feature_set.name
                );
            }
            let mut once = checked.clone();
            once.sort_unstable();
            once.dedup();
            assert_eq!(
                once.len(),
                checked.len(),
                "{}: the levels and the -mattr= flags name one feature twice, so its token \
                 would ask about it twice",
                feature_set.name
            );
        }
    }

    /// The three feature sets with 512-bit registers keep `-prefer-256-bit`, because the
    /// tuning of their CPU can otherwise split a 512-bit vector into two 256-bit halves.
    /// A listing of two halves moves the same values with twice the instructions.
    #[test]
    fn the_512_bit_feature_sets_keep_the_512_bit_vectors_whole() {
        for feature_set in FEATURE_SETS.iter().filter(|set| set.register_bits == 512) {
            assert!(
                feature_set
                    .llc
                    .iter()
                    .any(|flag| flag.contains("-prefer-256-bit")),
                "{} leaves -prefer-256-bit out, so tuning may split every \
                 512-bit vector into halves",
                feature_set.name
            );
        }
    }

    /// `added_feature_names` returns the names that a `-mattr=+name` entry of the `llc`
    /// flags of `feature_set` turns on, in the order of the flags. An entry that turns a
    /// feature off names a tuning choice, such as `-prefer-256-bit`, and turns on nothing.
    fn added_feature_names(feature_set: &FeatureSet) -> Vec<&'static str> {
        feature_set
            .mattr_entries()
            .filter_map(|entry| entry.strip_prefix('+'))
            .collect()
    }

    /// `arm_feature_set` returns the AArch64 feature set named `name`.
    fn arm_feature_set(name: &str) -> &'static FeatureSet {
        FeatureSet::named(name)
            .filter(|feature_set| feature_set.arch == Arch::Arm)
            .unwrap_or_else(|| panic!("FEATURE_SETS holds no {name} feature set"))
    }

    /// Both Arm feature sets lower the 128-bit networks of the SSE4.2 feature set, which is
    /// the code design decision D23 measured, and with the same pass.
    #[test]
    fn the_arm_feature_sets_lower_the_networks_of_the_128_bit_feature_set() {
        let sse42 = FeatureSet::row("sse42");
        for name in ["neon", "sve2"] {
            let feature_set = arm_feature_set(name);
            assert_eq!(
                feature_set.register_bits, 128,
                "{name} has a 128-bit register"
            );
            assert_eq!(
                feature_set.register_bits, sse42.register_bits,
                "{name} lanes"
            );
            assert_eq!(
                pass_flags(feature_set),
                pass_flags(sse42),
                "{name} lowers with the same pass"
            );
        }
    }

    /// The NEON feature set builds for the baseline of AArch64, so its code runs on
    /// every 64-bit Arm CPU: its `llc` flags name the baseline CPU and no
    /// extension, because NEON is always there.
    #[test]
    fn the_neon_llc_flags_name_no_extension() {
        let feature_set = arm_feature_set("neon");
        let cpu = feature_set
            .llc
            .iter()
            .find(|flag| flag.starts_with("-mcpu="))
            .copied();
        assert_eq!(
            cpu,
            Some("-mcpu=generic"),
            "the NEON feature set names no CPU"
        );
        assert!(
            !feature_set
                .llc
                .iter()
                .any(|flag| flag.starts_with("-mattr=")),
            "the NEON feature set names an extension, so a listing could use an \
             instruction the baseline CPU does not have"
        );
    }

    /// The SVE2 feature set turns on SVE2 and no other feature, as the AVX-512 feature set
    /// names exactly the set `Avx512::detect` tests: the run-time check of the
    /// feature set tests SVE2 alone, so a listing can hold no instruction that check
    /// leaves unproven.
    #[test]
    fn the_sve2_llc_flags_enable_only_the_feature_the_token_will_test() {
        let feature_set = arm_feature_set("sve2");
        let features: Vec<&str> = feature_set
            .llc
            .iter()
            .filter_map(|flag| flag.strip_prefix("-mattr="))
            .flat_map(|attr| attr.split(','))
            .collect();
        assert_eq!(
            features,
            ["+sve2"],
            "the SVE2 feature set names another feature"
        );
        assert!(
            !feature_set
                .llc
                .iter()
                .any(|flag| flag.starts_with("-mcpu=")),
            "-mcpu= would name the features of one CPU, which no token proves"
        );
    }

    /// Every feature set names the target of its own instruction set, in the `llc` run
    /// that writes the listing and in the `llvm-mca` run that models it, so a
    /// listing is never written for one target and modelled as another.
    #[test]
    fn a_feature_set_names_one_target_for_its_listing_and_its_model() {
        for feature_set in &FEATURE_SETS {
            let llc = llc_flags(feature_set);
            let triples: Vec<&str> = llc
                .iter()
                .filter(|flag| flag.starts_with("-mtriple="))
                .copied()
                .collect();
            assert_eq!(
                triples,
                [feature_set.arch.triple()],
                "{} lowered for two targets",
                feature_set.name
            );
            if let Some(model) = feature_set.mca {
                assert_eq!(
                    mca_flags(feature_set, model).first().copied(),
                    Some(feature_set.arch.triple()),
                    "{} modelled for another target",
                    feature_set.name
                );
            }
        }
    }

    /// `--filter` matches a symbol with a case-insensitive regular expression,
    /// matches anywhere in it, and rejects an invalid one before lowering. A
    /// symbol reads `sortnet_sort_u32_16_asc`, so an anchored pattern names that
    /// prefix.
    #[test]
    fn the_filter_is_a_case_insensitive_regular_expression() {
        let u32_16 = Filter::new("u32_16").expect("a plain symbol is a valid regex");
        assert!(u32_16.selects("sortnet_sort_u32_16_asc"));
        assert!(u32_16.selects("sortnet_Sort_U32_16_desc"));
        assert!(!u32_16.selects("sortnet_sort_u64_16_asc"));

        let anchored =
            Filter::new(r"^sortnet_sort_u\d+_16_asc$").expect("an anchored regex is valid");
        assert!(anchored.selects("sortnet_sort_u32_16_asc"));
        assert!(!anchored.selects("sortnet_sort_u32_16_desc"));

        assert!(Filter::new("(u32").is_err());
    }

    /// The listing of the function of the Arm tests, which both Arm feature sets share
    /// verbatim, as `llc` writes it: the same code at both feature sets is the same
    /// text, because the name of the feature set reaches the file name only later.
    const TWO_LISTING: &str = "sortnet_lower_two_u32_asc:\n\tret\n";

    /// `two` is the function of the Arm tests: two `u32` values, ascending.
    fn two() -> catalog::Function {
        catalog::two(catalog::Order::Ascending)
    }

    /// `arm_feature_sets` returns the two Arm feature sets of `two()`, one candidate each,
    /// with the given listing and the given cycles per call.
    fn arm_feature_sets<'a>(
        function: &'a catalog::Function,
        neon: &str,
        neon_cycles: Option<f64>,
        sve2: &str,
        sve2_cycles: Option<f64>,
    ) -> Vec<FeatureSetBuild<'a>> {
        let build = |name: &'static str, listing: &str, cycles| {
            // The feature set and its candidate list come from the function, so the two
            // cannot drift apart when a feature set builds only some element types.
            let (index, feature_set) = function
                .feature_sets()
                .iter()
                .enumerate()
                .find(|(_, feature_set)| feature_set.name == name)
                .unwrap_or_else(|| panic!("the function is not built at {name}"));
            FeatureSetBuild::of_modelled_listings(
                feature_set,
                &function.candidates()[index][0],
                &[listing],
                cycles,
            )
        };
        vec![
            build(NEON_SET, neon, neon_cycles),
            build(SVE2_SET, sve2, sve2_cycles),
        ]
    }

    /// `writes` tells whether `lowered` holds a listing of `symbol` at `feature_set`.
    fn writes(lowered: &Lowered, feature_set: &str, symbol: &str) -> bool {
        let path = Path::new(ASM_DIR)
            .join(feature_set)
            .join(format!("{symbol}_{feature_set}.s"));
        lowered.outputs.iter().any(|output| output.path == path)
    }

    /// `listing_of` returns the text of the listing `lowered` writes for
    /// `symbol` at `feature_set`, or `None` when it writes no such listing.
    fn listing_of<'a>(lowered: &'a Lowered, feature_set: &str, symbol: &str) -> Option<&'a str> {
        let path = Path::new(ASM_DIR)
            .join(feature_set)
            .join(format!("{symbol}_{feature_set}.s"));
        lowered
            .outputs
            .iter()
            .find(|output| output.path == path)
            .map(|output| output.text.as_str())
    }

    /// The plain listing of the `u32` function of the width tests at the
    /// AVX-512 feature set, and at the AVX2 feature set. The codes differ in one way: one
    /// register of sixteen lanes, or two registers of eight.
    const OWN_512: &str = "sortnet_lower_two_u32_asc:\n\tvpminud\tzmm0, zmm0, zmm1\n\tret\n";
    const PLAIN_256: &str = "sortnet_lower_two_u32_asc:\n\tvpminud\tymm0, ymm0, ymm1\n\tret\n";

    /// `x86_feature_sets` returns the AVX-512 and the AVX2 feature set of `function`, one
    /// candidate each, with the given listings and modelled costs. `own_multi`
    /// and `plain_multi` add the multi form at their feature set.
    fn x86_feature_sets<'a>(
        function: &'a catalog::Function,
        own: &str,
        own_cycles: Option<f64>,
        own_multi: Option<&str>,
        plain: &str,
        plain_cycles: Option<f64>,
        plain_multi: Option<&str>,
    ) -> Vec<FeatureSetBuild<'a>> {
        let build = |name: &str, listing: &str, cycles: Option<f64>, multi: Option<&str>| {
            let (index, feature_set) = function
                .feature_sets()
                .iter()
                .enumerate()
                .find(|(_, feature_set)| feature_set.name == name)
                .unwrap_or_else(|| panic!("the function is not built at {name}"));
            let variant = &function.candidates()[index][0];
            let mut build =
                FeatureSetBuild::of_modelled_listings(feature_set, variant, &[listing], cycles);
            build.multi = multi
                .iter()
                .map(|raw| Built::fake(variant, raw, cycles, false))
                .collect();
            build
        };
        vec![
            build(AVX512_SET, own, own_cycles, own_multi),
            build(AVX2_SET, plain, plain_cycles, plain_multi),
        ]
    }

    /// The name of a listing names its CPU feature set once. A symbol that already
    /// ends with that name keeps it as it is: the symbol of the top-k family names
    /// the feature set it sits at, because the family exists at that one feature
    /// set (design decision D24).
    #[test]
    fn the_name_of_a_listing_names_its_feature_set_once() {
        let avx512 = FeatureSet::row("avx512");
        assert_eq!(
            listing_name("sortnet_sort_u32_32_asc", avx512),
            "sortnet_sort_u32_32_asc_avx512"
        );
        assert_eq!(
            listing_name("sortnet_topk_u32_32_k8_avx512", avx512),
            "sortnet_topk_u32_32_k8_avx512"
        );
        assert_eq!(
            link_name("sortnet_topk_u32_32_k8_avx512", avx512),
            "sortnet_topk_u32_32_k8_avx512_v0_1"
        );
    }

    /// The AVX-512 feature set sorts with the AVX2 listing when the model makes it
    /// clearly the cheaper of the two: the listing of the feature set is the 256-bit
    /// code under the AVX-512 name, its counts row says `AVX2 used`, and
    /// `generated/selection.md` records the choice (design decision D27).
    #[test]
    fn the_avx512_feature_set_borrows_a_clearly_faster_avx2_listing() {
        let function = two();
        let lowered = emit(
            &function,
            &x86_feature_sets(
                &function,
                OWN_512,
                Some(100.0),
                None,
                PLAIN_256,
                Some(60.0),
                None,
            ),
            &select::TimedWinners::new(),
        );
        let listing = listing_of(&lowered, "avx512", &function.symbol)
            .expect("the AVX-512 feature set writes a listing");
        assert!(
            listing.contains("ymm"),
            "the listing is the 256-bit code:\n{listing}"
        );
        assert!(
            !listing.contains("zmm"),
            "no 512-bit register remains:\n{listing}"
        );
        assert!(
            listing.contains(&format!(
                "{}:",
                link_name(&function.symbol, FeatureSet::row("avx512"))
            )),
            "the listing answers to the AVX-512 name:\n{listing}"
        );
        let row = lowered
            .counts
            .iter()
            .find(|counts| counts.function == function.symbol && counts.feature_set == "AVX-512")
            .expect("the plain form has a counts row");
        let table = counts::rows_table(std::slice::from_ref(row));
        assert!(
            table.contains("AVX2 used"),
            "the row says the AVX2 listing stands:\n{table}"
        );
        let choice = lowered
            .choices
            .iter()
            .find(|choice| choice.feature_set == X86_SETS_TITLE)
            .expect("the pair of listings gets a row");
        assert_eq!(
            choice.kept, 1,
            "the AVX2 listing stands at the AVX-512 feature set"
        );
    }

    /// The multi form follows the plain form: a borrowed plain listing is
    /// matched by the AVX2 multi listing, so that one call of the function
    /// runs one width through both codes (design decision D27).
    #[test]
    fn the_multi_form_follows_a_borrowed_plain_listing() {
        let function = two();
        let lowered = emit(
            &function,
            &x86_feature_sets(
                &function,
                OWN_512,
                Some(100.0),
                Some("sortnet_lower_two_u32_asc_multi:\n\tvpminud\tzmm0, zmm0, zmm1\n\tret\n"),
                PLAIN_256,
                Some(60.0),
                Some("sortnet_lower_two_u32_asc_multi:\n\tvpminud\tymm0, ymm0, ymm1\n\tret\n"),
            ),
            &select::TimedWinners::new(),
        );
        let multi = listing_of(&lowered, "avx512", &function.multi_symbol())
            .expect("the multi form is written at the AVX-512 feature set");
        assert!(
            multi.contains("ymm"),
            "the multi listing follows the plain form:\n{multi}"
        );
        assert!(
            !multi.contains("zmm"),
            "no 512-bit register remains:\n{multi}"
        );
    }

    /// The drop-in form keeps the 512-bit code even when the plain form is
    /// borrowed: the dispatcher of the drop-in sort needs the masked moves of
    /// AVX-512 to read a slice (design decision D21).
    #[test]
    fn a_borrowed_plain_form_leaves_the_drop_in_form_alone() {
        let function = two();
        let mut feature_sets = x86_feature_sets(
            &function,
            OWN_512,
            Some(100.0),
            None,
            PLAIN_256,
            Some(60.0),
            None,
        );
        let masked = Built {
            instructions: 2,
            ..Built::fake(
                feature_sets[0].built[0].variant,
                "sortnet_lower_two_u32_asc_ptr:\n\tvmovdqu32\tzmm0{k1}{z}, [rcx]\n\tvpminud\tzmm0, zmm0, zmm1\n\tret\n",
                Some(110.0),
                false,
            )
        };
        feature_sets[0].masked = vec![masked];
        let lowered = emit(&function, &feature_sets, &select::TimedWinners::new());
        let drop_in = listing_of(&lowered, "avx512", &function.drop_in_symbol())
            .expect("the drop-in form is written at the AVX-512 feature set");
        assert!(
            drop_in.contains("zmm") && drop_in.contains("vmovdqu32"),
            "the drop-in form keeps its masked 512-bit code:\n{drop_in}"
        );
    }

    /// `masked_listing` returns the listing one padding test reads: no code, the given
    /// count of instructions, and the cycles the model gives one call.
    fn masked_listing(instructions: usize, cycles: f64) -> Built<'static> {
        Built {
            instructions,
            ..Built::fake(
                &fixtures::sorts()[0].candidates()[0][0],
                "",
                Some(cycles),
                false,
            )
        }
    }

    /// The padded listing is taken where it holds clearly fewer instructions than the
    /// straddling one, which is what the permutes over both sources cost: the model
    /// measures the straddling listing of 40 values of a 16-bit type the cheaper of the
    /// two and the processor disagrees, so the instructions of the two listings have
    /// the last word.
    #[test]
    fn a_padded_listing_that_holds_fewer_instructions_is_the_one_taken() {
        let straddling = masked_listing(180, 90.0);
        let padded = masked_listing(145, 99.0);
        assert!(
            worth_the_padding(&straddling, &padded),
            "a listing that takes back a fifth of its instructions pads, modelled cost aside"
        );
        assert!(
            !worth_the_padding(&padded, &straddling),
            "the listing that adds the instructions is never the one padding asks for"
        );
    }

    /// A padded listing of the same size is taken only where the model makes it the
    /// cheaper of the two, and never where it adds an instruction: lanes beyond the
    /// slice that bring a instruction of their own are a loss the straddle did not have.
    #[test]
    fn a_padded_listing_of_the_same_size_leaves_the_answer_to_the_model() {
        assert!(worth_the_padding(
            &masked_listing(180, 100.0),
            &masked_listing(180, 90.0)
        ));
        assert!(!worth_the_padding(
            &masked_listing(180, 90.0),
            &masked_listing(180, 100.0)
        ));
        assert!(
            !worth_the_padding(&masked_listing(180, 100.0), &masked_listing(181, 90.0)),
            "a modelled saving does not pay for an instruction the padding adds"
        );
    }

    /// A modelled saving smaller than what the model is known to get wrong
    /// keeps the 512-bit listing: the margin decides, and the row says the
    /// AVX-512 listing stands (design decision D27).
    #[test]
    fn a_small_modelled_saving_keeps_the_avx512_listing() {
        let function = two();
        let lowered = emit(
            &function,
            &x86_feature_sets(
                &function,
                OWN_512,
                Some(100.0),
                None,
                PLAIN_256,
                Some(98.0),
                None,
            ),
            &select::TimedWinners::new(),
        );
        let listing = listing_of(&lowered, "avx512", &function.symbol)
            .expect("the AVX-512 feature set writes a listing");
        assert!(
            listing.contains("zmm"),
            "the feature set keeps its own code:\n{listing}"
        );
        let choice = lowered
            .choices
            .iter()
            .find(|choice| choice.feature_set == X86_SETS_TITLE)
            .expect("the pair of listings gets a row");
        assert_eq!(choice.kept, 0);
    }

    /// The 16-lane sorts have one code at both feature sets. A listing that is the
    /// same text at both feature sets is never called a borrow, whatever the model
    /// says about it: no row claims a choice that did not happen.
    #[test]
    fn the_same_listing_at_both_feature_sets_is_not_called_a_borrow() {
        let function = two();
        let lowered = emit(
            &function,
            &x86_feature_sets(
                &function,
                OWN_512,
                Some(100.0),
                None,
                OWN_512,
                Some(60.0),
                None,
            ),
            &select::TimedWinners::new(),
        );
        assert!(
            !lowered
                .choices
                .iter()
                .any(|choice| choice.feature_set == X86_SETS_TITLE),
            "identical code gets no row"
        );
        let listing = listing_of(&lowered, "avx512", &function.symbol)
            .expect("the AVX-512 feature set writes a listing");
        assert!(
            listing.contains("zmm"),
            "the feature set keeps its own code:\n{listing}"
        );
    }

    /// The width choice needs both modelled costs: without the cost of its own
    /// listing the feature set cannot know that the 256-bit code is cheaper, so it
    /// keeps the listing it lowered.
    #[test]
    fn a_width_choice_needs_both_modelled_costs() {
        let function = two();
        let lowered = emit(
            &function,
            &x86_feature_sets(&function, OWN_512, None, None, PLAIN_256, Some(60.0), None),
            &select::TimedWinners::new(),
        );
        assert!(
            !lowered
                .choices
                .iter()
                .any(|choice| choice.feature_set == X86_SETS_TITLE),
            "no modelled cost, no row"
        );
        let listing = listing_of(&lowered, "avx512", &function.symbol)
            .expect("the AVX-512 feature set writes a listing");
        assert!(
            listing.contains("zmm"),
            "the feature set keeps its own code:\n{listing}"
        );
    }

    /// A function whose two Arm listings are the same code ships one listing and
    /// not two: the model measures one listing once, the `Sve2` token runs the
    /// NEON code on any SVE2 CPU, and the package keeps its room for the
    /// listings that do differ (design decision D23).
    #[test]
    fn a_function_whose_two_arm_listings_are_the_same_code_gets_no_sve2_listing() {
        let function = two();
        let lowered = emit(
            &function,
            &arm_feature_sets(&function, TWO_LISTING, Some(10.0), TWO_LISTING, Some(10.0)),
            &select::TimedWinners::new(),
        );
        assert!(
            writes(&lowered, "neon", &function.symbol),
            "the NEON listing is the one the crate builds"
        );
        assert!(
            !writes(&lowered, "sve2", &function.symbol),
            "the package holds the same code twice"
        );
        assert_eq!(lowered.counts.len(), 2, "both rows keep their counts");
    }

    /// An SVE2 listing the model does not make cheaper than the NEON listing of
    /// the same function goes unshipped too, even when the two are different
    /// code: the choice is by cycles per call, not by a difference in text.
    #[test]
    fn an_sve2_listing_the_model_does_not_make_faster_gets_no_listing() {
        let function = two();
        let lowered = emit(
            &function,
            &arm_feature_sets(
                &function,
                TWO_LISTING,
                Some(10.0),
                "sortnet_lower_two_u32_asc:\n\text\tv0.16b, v1.16b, v2.16b, #8\n\tret\n",
                Some(10.4),
            ),
            &select::TimedWinners::new(),
        );
        assert!(!writes(&lowered, "sve2", &function.symbol));
        assert_eq!(lowered.choices.last().expect("the pair gets a row").kept, 0);
    }

    /// An SVE2 listing the model makes cheaper than the NEON listing keeps its own
    /// listing, and the selection table names it as the kept one (design decision
    /// D23).
    #[test]
    fn an_sve2_listing_the_model_makes_faster_keeps_its_own_listing() {
        let function = two();
        let lowered = emit(
            &function,
            &arm_feature_sets(
                &function,
                TWO_LISTING,
                Some(10.4),
                "sortnet_lower_two_u32_asc:\n\text\tv0.16b, v1.16b, v2.16b, #8\n\tret\n",
                Some(10.0),
            ),
            &select::TimedWinners::new(),
        );
        assert!(writes(&lowered, "sve2", &function.symbol));
        assert!(writes(&lowered, "neon", &function.symbol));
        let choice = lowered.choices.last().expect("the pair gets a row");
        assert_eq!(choice.feature_set, ARM_SETS_TITLE);
        assert_eq!(choice.kept, 1);
    }

    /// The multi form is chosen by its own cycles: a function whose plain form
    /// ships an SVE2 listing still ships the NEON multi listing when the model
    /// makes the SVE2 multi form the slower of that pair (design decision D23).
    #[test]
    fn the_multi_form_is_chosen_by_its_own_cycles() {
        let mut function = two();
        function.extra_forms = true;
        let ext = "sortnet_lower_two_u32_asc:\n\text\tv0.16b, v1.16b, v2.16b, #8\n\tret\n";
        let neon_multi =
            "sortnet_lower_two_u32_asc_multi:\n\tzip1\tv0.16b, v1.16b, v2.16b\n\tret\n";
        let sve2_multi = "sortnet_lower_two_u32_asc_multi:\n\tzip1\tv0.16b, v1.16b, v2.16b\n\tret\n\tadd\tx0, x0, #1\n";
        let mut feature_sets = arm_feature_sets(&function, TWO_LISTING, Some(10.0), ext, Some(9.0));
        for (index, build) in feature_sets.iter_mut().enumerate() {
            let (raw, cycles) = match index {
                0 => (neon_multi, Some(20.0)),
                _ => (sve2_multi, Some(30.0)),
            };
            build.multi = vec![Built::fake(
                &function.candidates()[index][0],
                raw,
                cycles,
                false,
            )];
        }
        let lowered = emit(&function, &feature_sets, &select::TimedWinners::new());
        assert!(writes(&lowered, "sve2", &function.symbol), "plain");
        assert!(
            !writes(&lowered, "sve2", &function.multi_symbol()),
            "the model makes the SVE2 multi form the slower of the pair"
        );
        assert!(writes(&lowered, "neon", &function.multi_symbol()));
    }

    /// The LLVM dialect and the LLVM IR of a lowering reach only a lowering that
    /// asks for the same stage 1 at the same pass and the same form: the passes
    /// that made them are the pass of the feature set and those of the form, so
    /// the form cannot be left out of what decides the reuse.
    #[test]
    fn the_ir_of_a_lowering_is_reused_only_at_the_form_that_made_it() {
        const PASS: &str = "--sortnet-lower-cpu";
        let cache: IrCache = vec![(
            "stage 1".to_string(),
            Form::Aligned,
            PASS.to_string(),
            "llvm dialect".to_string(),
            "llvm ir".to_string(),
        )];
        assert_eq!(
            reused(&cache, "stage 1", Form::Aligned, PASS),
            Some(("llvm dialect", "llvm ir")),
            "the lowering that made the pair reads it back",
        );
        assert_eq!(
            reused(&cache, "stage 1", Form::Multi, PASS),
            None,
            "the other form lowers the same stage 1 by other passes"
        );
        assert_eq!(
            reused(&cache, "stage 1", Form::Pointer, PASS),
            None,
            "the pointer form lowers a stage 1 of its own, so no other form reads \
             back what the aligned form made"
        );
        assert_eq!(
            reused(&cache, "another stage 1", Form::Aligned, PASS),
            None,
            "another stage 1"
        );
        assert_eq!(
            reused(&cache, "stage 1", Form::Aligned, "--another-pass"),
            None,
            "another pass"
        );
    }
}
