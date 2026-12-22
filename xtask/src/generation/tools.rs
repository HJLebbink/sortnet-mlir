//! The programs the lowering runs, and the cache that keeps a run from asking one
//! program twice.
//!
//! A CPU listing is made by four programs (design decision D7). `sortnet-opt` lowers
//! the stage-1 MLIR of a candidate through the pass pipeline of the dialect,
//! `mlir-translate` writes the LLVM IR of that dialect, `llc` writes the listing, and
//! `llvm-mca` models the cycles one call of the listing costs. What a program wrote
//! for one input under one set of flags, an earlier run left in the folder of
//! [`crate::cache`], and a warm run reads that text instead of starting the program
//! again. The formatter of the generated Rust is a fifth program of the route, and a
//! cache entry of it holds the release of the formatter and the configuration file the
//! formatter reads.
//!
//! The flags of a program live here alone (design decision D8, `docs/design-rules.md`
//! rule 8). The run of the pipeline names no pass: the dialect owns the order of the
//! passes and the options they carry (design decision D14), and [`pipeline_run`] hands
//! `sortnet-opt` the feature set, the form, the ordering answer and the two answers of
//! the candidate.

use std::collections::BTreeMap;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use crate::cache::{Cache, Holder, Stage, cached, cached_many};
use crate::catalog::Form;
use crate::progress::Progress;
use crate::toolchain::{RUSTFMT, RUSTFMT_FLAGS, Toolchain, run_command};
use crate::{catalog, counts, mca, select, toolchain};

use crate::generation::batch::{self, Input};
use crate::generation::{
    Arch, Built, Candidate, Coverage, FeatureSet, FeatureSetBuild, ForcedLowering, Listing,
    Lowered, Method, NEON_SET, Output, SVE2_SET, Timings, candidates_to_lower, drops_shared,
    earlier_of_network, emit,
};

/// `keeps` tells whether a run that named the feature sets of `only` lowers listings
/// at `feature_set`. An empty `only` keeps every feature set of a function.
/// [`work_of`] filters with `keeps`, and both the lowering and [`listing_units`]
/// read [`work_of`], so the progress line cannot count work the run does not do.
pub(crate) fn keeps(feature_set: &FeatureSet, only: &[&'static FeatureSet]) -> bool {
    only.is_empty() || only.iter().any(|kept| kept.name == feature_set.name)
}

/// The pass pipeline of design decision D14, which the dialect registers under this
/// argument of `sortnet-opt`. A run names the CPU feature set, the form of the
/// listing and who orders the operations, beside the two answers a candidate gives,
/// so the order of the passes and the options they carry live in the dialect, and
/// `sortnet-opt` lowers a function without the generator. The `llc` flags stay in
/// this file ([`llc_flags`], [`llc_flags_for`]): they belong to the run of `llc` and
/// not to the lowering of a network (design decision D8).
pub(crate) const PIPELINE: &str = "--sortnet-lower-cpu";

/// Who puts the operations of a listing in their order, which is the answer a run
/// gives to the `ordering` option of [`PIPELINE`] (design decision D5).
pub(crate) enum Ordering {
    /// No order pass: the machine scheduler of `llc` puts the operations in an order
    /// of its own, which takes no account of the memory trips.
    Machine,
    /// The order pass of the dialect, whose search keeps the order with the fewest
    /// memory trips.
    Trips,
    /// The order pass with the `overlap` answer of its own tie break: two independent
    /// chains of compares take turns while the registers hold a value.
    Overlap,
}

impl Ordering {
    /// `word` is the answer this ordering gives to the `ordering` option of
    /// [`PIPELINE`].
    fn word(self) -> &'static str {
        match self {
            Ordering::Machine => "machine",
            Ordering::Trips => "trips",
            Ordering::Overlap => "overlap",
        }
    }

    /// `of_method` returns the ordering that the listing of `method` asks for.
    /// [`Method::Pinned`] asks for the order pass of [`Method::Ordered`] and holds the
    /// machine scheduler of `llc` off by an `llc` flag of its own ([`KEEP_ORDER`]), so
    /// the two methods share one run of the pipeline.
    fn of_method(method: Method) -> Self {
        match method {
            Method::Plain => Ordering::Machine,
            Method::Ordered | Method::Pinned => Ordering::Trips,
            Method::Overlap => Ordering::Overlap,
        }
    }
}

/// The `llc` flags of every feature set, of every instruction set. The target flags
/// come from [`Arch`] and from the feature set.
pub(crate) const LLC_COMMON: [&str; 1] = ["-O3"];

/// `llc_flags` returns the flags of the `llc` run that lowers `feature_set`: the
/// common flags, the target flags of its family, and the feature set's own.
pub(crate) fn llc_flags(feature_set: &FeatureSet) -> Vec<&'static str> {
    let mut flags = LLC_COMMON.to_vec();
    flags.push(feature_set.arch.triple());
    flags.extend_from_slice(feature_set.arch.common());
    flags.extend_from_slice(feature_set.llc);
    flags
}

/// `pipeline_run` returns the run of [`PIPELINE`] that lowers one listing of
/// `feature_set` to the LLVM dialect. The run names the feature set, whose row in the
/// table of the dialect holds the register width, the register counts and the LLVM
/// workarounds of the lowering; who orders the operations; and the two answers that the
/// candidate whose listing it is gives. The pass reads the loop of the multi form off the
/// module, so the run names no form.
/// The run holds no pass name and no register count of its own, so the order of the
/// passes and their options live in the dialect (design decision D14), and the
/// `sortnet-opt` run that writes a listing and the `llvm-mca` run that models it
/// (design decision D22) cannot name two different widths for one listing.
pub(crate) fn pipeline_run(
    feature_set: &FeatureSet,
    ordering: Ordering,
    shares: bool,
    forcing: Option<ForcedLowering>,
) -> String {
    let mut options = vec![
        format!("feature-set={}", feature_set.name),
        format!("ordering={}", ordering.word()),
    ];
    if shares {
        options.push(SHARE_SELECT_MASKS.to_string());
    }
    if let Some(forcing) = forcing {
        options.push(forcing.flag().to_string());
    }
    format!("{PIPELINE}={}", options.join(" "))
}

/// `pipeline_flags` returns the run of [`PIPELINE`] that lowers the listing of
/// `candidate`, which is [`pipeline_run`] with the two answers of `candidate` and the
/// ordering that `method` asks for.
pub(crate) fn pipeline_flags(
    feature_set: &FeatureSet,
    method: Method,
    candidate: &Candidate,
) -> String {
    pipeline_run(
        feature_set,
        Ordering::of_method(method),
        candidate.shares,
        candidate.forcing,
    )
}

/// The `llc` flag that keeps the order of the operations that the order pass chose:
/// without the flag, the machine scheduler of `llc` puts the operations in an order of
/// its own, which takes no account of the memory trips.
pub(crate) const KEEP_ORDER: &str = "-enable-misched=false";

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

/// The `-iterations=` flag of `llvm-mca`: the calls one run models.
const MCA_ITERATIONS: &str = "-iterations=100";

/// The pipeline option that lets a layer take the bits no pair of its layer decides
/// from a select mask the run already writes, with the value a run that tries the
/// sharing gives it. [`pipeline_flags`] joins it to the run of a feature set that has
/// mask registers, where a written mask costs an operation of its own. The pipeline
/// hands the option to the lowering pass, which is off without it.
pub(crate) const SHARE_SELECT_MASKS: &str = "share-select-masks=shared";

/// `mca_flags` returns the flags of the `llvm-mca` run that models a feature set: the
/// `-mtriple=` of its instruction set, the `-iterations=` of one call batch, and
/// the model flags [`FeatureSet::mca`], so that the model is of the CPU whose
/// scheduling model the cycles column promises.
pub(crate) fn mca_flags(feature_set: &FeatureSet, model: &[&'static str]) -> Vec<&'static str> {
    let mut flags = vec![feature_set.arch.triple(), MCA_ITERATIONS];
    flags.extend(model);
    flags
}

/// The threads the run formats its Rust files on. Each of them holds a file of two
/// to five megabytes in the memory of the formatter, so the step stays well under
/// the count of the cores.
const FORMATTERS: usize = 8;

/// `workers` returns the threads one parallel step of the run uses, which is the
/// cores of the machine or `cap`, whichever is fewer.
pub(crate) fn workers(cap: usize) -> usize {
    std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(cap)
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

/// What a running lowering tells the reader: the counter of the listings it
/// finished, the name of every function as its lowering starts, and the table of
/// `--timings`. The three are read only by [`lower_all`], which is where the
/// threads reach them.
pub(crate) struct Report<'a> {
    pub(crate) progress: &'a Progress,
    pub(crate) verbose: bool,
    pub(crate) timings: Option<&'a Timings>,
}

/// The most cost that the functions of one block hold together, in the measure of
/// [`lower_all`]: the length of a function times the networks the function lowers. A
/// larger block gives the tools of the MLIR phase longer batches, and a smaller block
/// gives the threads of the run more blocks to share. The longest function of the
/// catalog costs 2560, so two such functions never share a block, and the memory of a
/// thread stays near the memory of one long function.
const BLOCK_COST: usize = 4096;

/// The most functions of one block. The cost measure counts networks and not feature
/// sets, forms or tool time, so many functions of a small cost can take one thread far
/// longer than a block of a few long functions: the count keeps such a block short,
/// and the threads end near one another.
const BLOCK_FUNCTIONS: usize = 16;

/// `blocks_of` cuts the functions of a run into blocks. `costs` holds the cost of each
/// function in the order the run lowers the functions, and each block is a range of
/// that order of [`BLOCK_FUNCTIONS`] functions at most, whose costs sum to
/// [`BLOCK_COST`] at most. A function that costs more stands alone in a block. The
/// blocks depend on the costs alone, so two runs over one catalog cut equal blocks
/// (`docs/design-rules.md` rule 8).
fn blocks_of(costs: &[usize]) -> Vec<Range<usize>> {
    let mut blocks = Vec::new();
    let (mut from, mut cost) = (0, 0);
    for (at, &own) in costs.iter().enumerate() {
        let full = cost + own > BLOCK_COST || at - from == BLOCK_FUNCTIONS;
        if at > from && full {
            blocks.push(from..at);
            (from, cost) = (at, 0);
        }
        cost += own;
    }
    if from < costs.len() {
        blocks.push(from..costs.len());
    }
    blocks
}

/// `block_name` returns the name the table of `--timings` gives a block: the symbol of
/// the first function, and the count of the other functions of the block.
fn block_name(functions: &[&catalog::Function]) -> String {
    match functions {
        [] => String::new(),
        [only] => only.symbol.clone(),
        [first, others @ ..] => format!("{} and {} more", first.symbol, others.len()),
    }
}

/// `lower_all` lowers every function with [`lower_block`] on several threads and returns
/// what `keep` makes of the candidates of each function, in the order of `functions`.
/// `keep` runs on the thread that lowered the function, so the texts that `keep` drops
/// need no memory of the run after that thread is done with the block. The threads pull
/// the blocks of [`blocks_of`] off one shared queue, so the names that `report` prints
/// arrive as the threads reach the blocks and not in the order of the catalog, and each
/// thread reports every listing the thread finishes to the counter of the run. `only` is
/// the feature sets of `--feature-set`, empty for every feature set of a function.
/// `coverage` is the candidates of [`candidates_to_lower`] that the run lowers.
pub(crate) fn lower_all<'a, T: Send>(
    tools: &Tools<'_>,
    functions: &'a [catalog::Function],
    timed: &select::TimedWinners,
    coverage: Coverage,
    only: &[&'static FeatureSet],
    report: &Report<'_>,
    keep: impl Fn(&'a catalog::Function, Vec<FeatureSetBuild<'a>>) -> Result<T, String> + Sync,
) -> Result<Vec<T>, String> {
    // The blocks are independent, so the blocks lower in parallel. The threads pull
    // the next block from one shared counter, the most expensive functions first, so
    // no thread is left alone with the big functions at the end. Each result keeps
    // the index of its function, so the outputs do not depend on the order in
    // which the threads finish (docs/design-rules.md rule 8).
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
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
    let costs: Vec<usize> = order.iter().map(|&i| cost(&functions[i])).collect();
    let blocks = blocks_of(&costs);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut results: Vec<(usize, Result<T, String>)> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                let (order, blocks, next, keep) = (&order, &blocks, &next, &keep);
                let (progress, verbose, timings) =
                    (Some(report.progress), report.verbose, report.timings);
                scope.spawn(move || {
                    let mut done = Vec::new();
                    loop {
                        let at = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(block) = blocks.get(at) else { break };
                        let places = &order[block.clone()];
                        let members: Vec<&'a catalog::Function> =
                            places.iter().map(|&i| &functions[i]).collect();
                        // The toolchain runs on every candidate at every
                        // feature set, so a block is the work that takes
                        // seconds: the lines go out before the block, which is
                        // what tells a waiting reader how far the run has
                        // come and what it is busy with.
                        if verbose {
                            for function in &members {
                                println!("lowering {}", function.symbol)
                            }
                        }
                        let began = Instant::now();
                        let finish = |place: usize, feature_sets: Result<_, String>| {
                            let made = feature_sets.and_then(|builds| keep(members[place], builds));
                            done.push((places[place], made));
                        };
                        lower_block(tools, &members, timed, coverage, progress, only, finish);
                        if let Some(timings) = timings {
                            timings.lowered(&block_name(&members), began);
                        }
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
    results.into_iter().map(|(_, made)| made).collect()
}

/// `lower_candidates` lowers every candidate of every function of `functions` at the
/// feature sets of `only` and returns the candidates of each function in the order of
/// `functions`. `cargo xtask search` calls this to get the listings whose fingerprint its
/// search file must carry, and the listings that the timing program assembles. No search
/// reads the texts of the stages before `llc`, so the candidates come back without those
/// texts. `timed` is the timings the search files hold, and `quiet` holds the progress line.
pub(crate) fn lower_candidates<'a>(
    tools: &Tools<'_>,
    functions: &'a [catalog::Function],
    timed: &select::TimedWinners,
    only: &[&'static FeatureSet],
    quiet: bool,
) -> Result<Vec<Vec<FeatureSetBuild<'a>>>, String> {
    let units = functions
        .iter()
        .map(|function| listing_units(function, Coverage::All, timed, only))
        .sum();
    let progress = Progress::new("candidate", units, quiet);
    let report = Report {
        progress: &progress,
        verbose: false,
        timings: None,
    };
    let builds = lower_all(
        tools,
        functions,
        timed,
        Coverage::All,
        only,
        &report,
        |_, mut feature_sets| {
            feature_sets
                .iter_mut()
                .for_each(FeatureSetBuild::drop_stages);
            Ok(feature_sets)
        },
    );
    progress.finish();
    builds
}

/// `lower` lowers `function` and makes its generated files, for the one function
/// a caller names, which reads no search file. `only` is the feature sets whose
/// listings the caller reads, filtered with [`keeps`]; empty lowers every feature
/// set of the function. `cache` is the cache of the run, so a stage a later run
/// repeats costs a read instead of a tool call; `None` stands for a lowering whose
/// text no later run would look for.
pub(crate) fn lower(
    toolchain: &Toolchain,
    sortnet_opt: &Path,
    function: &catalog::Function,
    cache: &Cache,
    only: &[&'static FeatureSet],
) -> Result<Lowered, String> {
    let timed = select::TimedWinners::new();
    let tools = Tools {
        toolchain,
        sortnet_opt,
        cache,
    };
    // One experiment function is one screen of work, so it has no progress line.
    let mut made = None;
    lower_block(
        &tools,
        &[function],
        &timed,
        Coverage::Compared,
        None,
        only,
        |_, feature_sets| made = Some(feature_sets),
    );
    let feature_sets = made.expect("a block of one function finishes one function")?;
    Ok(emit(function, &feature_sets, &timed))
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
    pub(crate) cache: &'a Cache,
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
        cached(self.cache, stage, &inputs, || {
            self.start(stage, args, stdin)
        })
    }

    /// `run_many` returns the text that the tool of `stage` writes under `args` for
    /// each input of `inputs`, in the order of `inputs`. The answer for an input is
    /// the answer of [`Tools::run`] for the text of the input, and
    /// [`cached_many`] keeps the answer in the entry that [`Tools::run`] reads. The
    /// inputs that the cache does not hold go to the tool in the batches of
    /// [`batch::run`], so many inputs cost a few starts of the tool. Only
    /// `sortnet-opt` and `mlir-translate` read a batch, so `stage` is
    /// [`Stage::Opt`] or [`Stage::Translate`].
    pub(crate) fn run_many(
        &self,
        stage: Stage,
        args: &[&str],
        inputs: &[Input<'_>],
    ) -> Vec<Result<String, String>> {
        let texts: Vec<&str> = inputs.iter().map(|input| input.text).collect();
        cached_many(self.cache, stage, args, &texts, |missing| {
            let wanted: Vec<Input<'_>> = missing.iter().map(|&at| inputs[at]).collect();
            let batch_args: Vec<&str> = args.iter().copied().chain(batch::FLAGS).collect();
            batch::run(
                &wanted,
                |text| self.start(stage, &batch_args, text),
                |text| self.start(stage, args, text),
            )
        })
    }

    /// `start` runs the tool of `stage` once over `stdin` under `args` and returns
    /// what the tool writes.
    fn start(&self, stage: Stage, args: &[&str], stdin: &str) -> Result<String, String> {
        match stage.holder() {
            Holder::SortnetOpt => run_command(self.sortnet_opt, args, stdin.as_bytes(), None),
            Holder::Toolchain => self.toolchain.run(stage.program(), args, stdin.as_bytes()),
            Holder::Cuda => unreachable!(
                "the stage of a CUDA tool runs in the GPU route's own measure step, over a \
                 cubin file rather than over a text"
            ),
        }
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
pub(crate) fn rustfmt_stamp(root: &Path) -> Option<String> {
    let version = run_command(Path::new(RUSTFMT), &["--version"], b"", Some(root))
        .ok()
        .map(|text| text.trim().to_string())
        .filter(|text| !text.is_empty())?;
    let config = std::fs::read_to_string(root.join(RUSTFMT_CONFIG)).unwrap_or_default();
    Some(format!("{version}\n{config}"))
}

/// The formatter of the Rust the run writes: the program, the folder it runs in,
/// and the cache the run keeps of what it wrote.
pub(crate) struct Rustfmt<'a> {
    /// The results an earlier run left, or `None` for a run that caches nothing.
    cache: &'a Cache,
    /// The repository, which holds the configuration file the program reads.
    root: &'a Path,
}

impl<'a> Rustfmt<'a> {
    /// `of` returns the formatter of a run over `root`, reading and writing entries
    /// of `cache` when the run has one.
    pub(crate) fn of(root: &'a Path, cache: &'a Cache) -> Rustfmt<'a> {
        Rustfmt { cache, root }
    }

    /// `all` returns every file of `files` as the formatter writes it, in the order
    /// of `files`. The files are independent, so the threads pull them off one
    /// shared counter; only a few run at a time, because each of them holds a file
    /// of several megabytes in the memory of the program.
    pub(crate) fn all(&self, files: &[(PathBuf, String)]) -> Result<Vec<Output>, String> {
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
        if let Some(formatted) = self.cache.formatted(&inputs) {
            return Ok(formatted);
        }
        let began = Instant::now();
        let formatted = toolchain::rustfmt(self.root, text)?;
        self.cache.ran_formatted(began.elapsed().as_secs_f64());
        self.cache.put_formatted(&inputs, &formatted);
        Ok(formatted)
    }
}

/// `formatted` returns `text` as the formatter of the generated Rust writes it, the way
/// [`Rustfmt::text`] does, for a caller that holds the cache of a run and one text of its
/// own.
pub(crate) fn formatted(root: &Path, cache: &Cache, text: &str) -> Result<String, String> {
    Rustfmt::of(root, cache).text(text)
}

/// `format_package_files` formats the Rust text of every `(path, text)` of `files` and
/// writes the answer at that path. The answer an earlier run kept for the same text is
/// read back, so a package whose bindings nothing changed needs no formatter at all, and
/// the files of one package go out on the threads of [`FORMATTERS`].
pub(crate) fn format_package_files(root: &Path, files: &[(PathBuf, String)]) -> Result<(), String> {
    let cache = Cache::formatter_only(rustfmt_stamp(root).as_deref());
    for output in Rustfmt::of(root, &cache).all(files)? {
        crate::files::write_file(&output.text, &output.path)?;
    }
    Ok(())
}

/// `Work` is the listings a run makes of one function at one CPU feature set: one
/// listing per candidate of `candidates` in each form of `forms`.
struct Work<'a> {
    feature_set: &'static FeatureSet,
    /// The candidates of [`candidates_to_lower`].
    candidates: Vec<Candidate<'a>>,
    /// The aligned form, then the forms of [`catalog::Function::forms`], in the order
    /// of [`Form::ALL`].
    forms: Vec<Form>,
}

impl Work<'_> {
    /// `units` returns the count of the listings of the work.
    fn units(&self) -> usize {
        self.candidates.len() * self.forms.len()
    }
}

/// `work_of` returns the listings a run makes of `function`, per CPU feature set that
/// the run lowers. Two feature sets have two stage-1 texts, because the network
/// depends on how many values one register holds (design decision D1).
/// [`candidates_to_lower`] says which candidates stand at a feature set, and
/// [`catalog::Function::forms`] which forms. The lowering and the count of
/// [`listing_units`] both read the answer, so the progress line counts exactly the
/// work the run does. `only` is the feature sets of `--feature-set`: the run lowers
/// the function at the feature sets of the catalog that [`keeps`] keeps.
fn work_of<'a>(
    function: &'a catalog::Function,
    coverage: Coverage,
    timed: &select::TimedWinners,
    only: &[&'static FeatureSet],
) -> Vec<Work<'a>> {
    function
        .feature_sets()
        .iter()
        .copied()
        .zip(function.candidates())
        .filter(|(feature_set, _)| keeps(feature_set, only))
        .map(|(feature_set, candidates)| {
            let forms = function.forms(feature_set);
            Work {
                feature_set,
                candidates: candidates_to_lower(function, feature_set, candidates, coverage, timed),
                forms: Form::ALL
                    .into_iter()
                    .filter(|form| *form == Form::Aligned || forms.contains(form))
                    .collect(),
            }
        })
        .collect()
}

/// `listing_units` returns the work a run has for `function`: one unit per listing
/// the run lowers through the toolchain, which is the sum over [`work_of`]. The
/// progress line counts the units.
///
/// The number is the lowering alone. The two Arm multi models of
/// [`model_arm_multi`] and the writing of the files follow the last listing, so
/// the line can stand at the total for a short while before the run ends.
pub(crate) fn listing_units(
    function: &catalog::Function,
    coverage: Coverage,
    timed: &select::TimedWinners,
    only: &[&'static FeatureSet],
) -> usize {
    work_of(function, coverage, timed, only)
        .iter()
        .map(Work::units)
        .sum()
}

/// `Unit` is one listing of a block of functions: where the listing belongs, and the
/// stage 1 the tools read. The units of a block stand in the order function, feature
/// set, form, candidate, so the candidates of one form of one feature set follow one
/// another.
struct Unit<'a> {
    /// The place of the function in the block.
    function: usize,
    /// The place of the feature set in the work of the function.
    work: usize,
    feature_set: &'static FeatureSet,
    /// The name that starts the message of a failure of the listing.
    symbol: String,
    source: Source<'a>,
}

/// `units_of` returns the units of `function`, which stands at `place` in a block, in
/// the order of `work`: the answer of [`work_of`] for the function. The key-value
/// family names the function differently at every feature set (design decision D18),
/// so each unit carries the name of the function beside the stage 1.
fn units_of<'a>(place: usize, function: &'a catalog::Function, work: &[Work<'a>]) -> Vec<Unit<'a>> {
    let mut units = Vec::new();
    for (at, work) in work.iter().enumerate() {
        for &form in &work.forms {
            for &candidate in &work.candidates {
                let (symbol, name, stage1) = match form {
                    Form::Aligned => {
                        let name = function.name_at(work.feature_set);
                        let stage1 = function.stage1(candidate.variant, &name);
                        (function.symbol.clone(), name, stage1)
                    }
                    Form::Pointer => {
                        let name = function.drop_in_symbol();
                        let stage1 = function.stage1_masked(candidate.variant);
                        (name.clone(), name, stage1)
                    }
                    Form::Multi => {
                        let name = function.multi_symbol();
                        let stage1 = function.stage1_multi(candidate.variant);
                        (name.clone(), name, stage1)
                    }
                    Form::Parts => {
                        let name = function.form_symbol(Form::Parts);
                        let stage1 = function.stage1_parts(candidate.variant);
                        (name.clone(), name, stage1)
                    }
                };
                units.push(Unit {
                    function: place,
                    work: at,
                    feature_set: work.feature_set,
                    symbol,
                    source: Source {
                        candidate,
                        name,
                        stage1,
                        form,
                    },
                });
            }
        }
    }
    units
}

/// `lower_block` lowers the functions of one block through every stage of design
/// decision D7 and hands the candidates of each function to `finish`, with the place
/// of the function in `functions`, in the order of `functions`. The block runs in two
/// phases. The MLIR phase, [`codes`], hands the stage 1 of every unit of the block to
/// `sortnet-opt` and `mlir-translate` in batches, because the start of a process of
/// either tool costs more than the lowering of a short network. The listing phase,
/// [`listed`], runs `llc` and `llvm-mca` for one function after another, and
/// `finish` gets a function as soon as the listings of the function stand, so the
/// block keeps the listings of one function at a time. A failure fails the function
/// of the unit alone. `progress` counts each finished listing, when the caller has
/// a counter.
fn lower_block<'a>(
    tools: &Tools<'_>,
    functions: &[&'a catalog::Function],
    timed: &select::TimedWinners,
    coverage: Coverage,
    progress: Option<&Progress>,
    only: &[&'static FeatureSet],
    mut finish: impl FnMut(usize, Result<Vec<FeatureSetBuild<'a>>, String>),
) {
    let work: Vec<Vec<Work<'a>>> = functions
        .iter()
        .map(|function| work_of(function, coverage, timed, only))
        .collect();
    let units: Vec<Unit<'a>> = functions
        .iter()
        .zip(&work)
        .enumerate()
        .flat_map(|(place, (function, work))| units_of(place, function, work))
        .collect();
    let codes = codes(tools, &units);
    let mut coded = units.into_iter().zip(codes).peekable();
    for (place, work) in work.into_iter().enumerate() {
        let own: Vec<(Unit<'a>, Result<Code, String>)> =
            std::iter::from_fn(|| coded.next_if(|(unit, _)| unit.function == place)).collect();
        let made = listed(tools, work, own, progress).and_then(|mut feature_sets| {
            model_arm_multi(tools, &mut feature_sets)?;
            Ok(feature_sets)
        });
        finish(place, made);
    }
}

/// `listed` runs the listing phase of one function: `coded` holds the units of the
/// function with the code of each unit, in the order of [`units_of`], and `work` is
/// the answer of [`work_of`] for the function. The answer holds the candidates of
/// each feature set that [`drops_shared`] keeps. The first unit that failed, in
/// either phase, fails the function, and the message names the listing.
///
/// A listing through `llc` is the unit the progress line counts: one listing is one
/// step, reported to `progress`.
fn listed<'a>(
    tools: &Tools<'_>,
    work: Vec<Work<'a>>,
    coded: Vec<(Unit<'a>, Result<Code, String>)>,
    progress: Option<&Progress>,
) -> Result<Vec<FeatureSetBuild<'a>>, String> {
    let mut coded = coded.into_iter().peekable();
    let mut feature_sets = Vec::with_capacity(work.len());
    for (place, work) in work.into_iter().enumerate() {
        // The candidates of each form, in the order of `Form::ALL`. The candidates of
        // one network stand next to each other, and the candidate that asks nothing of
        // the two options stands first, so the listing of an earlier candidate of the
        // network is there when a later candidate of that form repeats the code.
        let mut lists: [Vec<Built<'a>>; 4] = Default::default();
        while let Some((unit, code)) = coded.next_if(|(unit, _)| unit.work == place) {
            let Unit {
                feature_set,
                symbol,
                source,
                ..
            } = unit;
            let form = Form::ALL
                .iter()
                .position(|form| *form == source.form)
                .expect("the order of the forms holds every form");
            let made = code
                .and_then(|code| built(tools, feature_set, source, code, &lists[form]))
                .map_err(|e| format!("{symbol}_{}: {e}", feature_set.name))?;
            lists[form].push(made);
            if let Some(progress) = progress {
                progress.tick();
            }
        }
        let earlier = earlier_of_network(&work.candidates);
        let [built, masked, multi, parts] = lists;
        let drops = drops_shared(
            &work.candidates,
            &earlier,
            &[&built, &masked, &multi, &parts],
        );
        let kept = |list: Vec<Built<'a>>| -> Vec<Built<'a>> {
            list.into_iter()
                .enumerate()
                .filter(|(index, _)| !drops[*index])
                .map(|(_, built)| built)
                .collect()
        };
        feature_sets.push(FeatureSetBuild {
            feature_set: work.feature_set,
            built: kept(built),
            masked: kept(masked),
            multi: kept(multi),
            parts: kept(parts),
        });
    }
    Ok(feature_sets)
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
        if neon_built.same_code(sve2_built) && sve2_built.covered_by(neon_built) {
            continue;
        }
        for (built, feature_set) in [
            (neon_built, neon_feature_set),
            (sve2_built, sve2_feature_set),
        ] {
            let Some(model) = feature_set.mca else {
                continue;
            };
            for listing in &mut built.listings {
                listing.cycles = Some(model_cycles(
                    tools,
                    &mca_flags(feature_set, model),
                    &listing.raw,
                )?);
            }
        }
    }
    Ok(())
}

/// The stage 1 of one form of one candidate of a function, with the name its
/// function carries: the input of the lowering. The key-value family names the
/// function differently at every feature set (design decision D18), so the name
/// travels with the text rather than being read back out of it.
pub(crate) struct Source<'a> {
    candidate: Candidate<'a>,
    name: String,
    stage1: String,
    form: Form,
}

/// The flag of `mlir-translate` that writes the LLVM IR of a module of the LLVM
/// dialect.
pub(crate) const TO_LLVM_IR: &str = "--mlir-to-llvmir";

/// `PassOutput` is the code of one listing before `llc`: the LLVM dialect that the passes
/// write, and the LLVM IR that `mlir-translate` makes of the dialect. The listings that
/// come from equal code share one `PassOutput`.
#[derive(Default, PartialEq)]
pub(crate) struct PassOutput {
    pub(crate) llvm_mlir: String,
    pub(crate) ll: String,
}

/// `Code` is the code of one unit before `llc`: the code that the pipeline writes
/// without the order pass, and what the two ordering answers of the pipeline give.
struct Code {
    unordered: Arc<PassOutput>,
    orders: Orders,
}

/// What the order pass gives for the code of one unit.
enum Orders {
    /// The unordered code equals the unordered code of an earlier candidate of the
    /// network. The number is the place of that candidate among the candidates of
    /// the feature set.
    /// The order step of the pipeline is a function of the code that the lowering
    /// step writes, so the unit gets the listings of that candidate, and the tools
    /// after the pipeline have nothing left to decide.
    Repeats(usize),
    /// The code under the order pass, and the code under the tie break of the order
    /// pass.
    Own {
        ordered: Arc<PassOutput>,
        overlapped: Arc<PassOutput>,
    },
}

/// `codes` runs the MLIR phase of a block: the answer holds the code of each unit of
/// `units`, in the order of `units`. The candidate of a unit answers
/// [`SHARE_SELECT_MASKS`] and the `lowering` option of the pipeline, and the two
/// answers beside the feature set and the form pick the run of [`PIPELINE`], which is
/// what makes several listings out of one network. The run holds every pass of the
/// lowering, so `codes` names no pass (design decision D14).
///
/// Every unit gets the unordered code first. A unit whose unordered code no earlier
/// candidate of the network gave ([`repeats_of`]) gets the two ordered codes after
/// that. The tie break of the order step answers differently only where two
/// independent chains of compares can take turns, so the run asks for the tie break
/// where the trips ordering has code of the unit, and nowhere else.
fn codes(tools: &Tools<'_>, units: &[Unit<'_>]) -> Vec<Result<Code, String>> {
    let every: Vec<usize> = (0..units.len()).collect();
    let unordered = lowered_many(tools, units, &every, Method::Plain);
    let repeats = repeats_of(units, &unordered);
    let fresh: Vec<usize> = every
        .into_iter()
        .filter(|&at| unordered[at].is_ok() && repeats[at].is_none())
        .collect();
    let mut ordered = lowered_many(tools, units, &fresh, Method::Ordered).into_iter();
    let mut overlapped = lowered_many(tools, units, &fresh, Method::Overlap).into_iter();
    unordered
        .into_iter()
        .zip(repeats)
        .map(|(unordered, repeats)| {
            let unordered = Arc::new(unordered?);
            let orders = match repeats {
                Some(earlier) => Orders::Repeats(earlier),
                None => {
                    let ordered = ordered
                        .next()
                        .expect("every fresh unit has an ordered code");
                    let overlapped = overlapped
                        .next()
                        .expect("every fresh unit has an overlapped code");
                    // Where the order pass has nothing to move, the three codes are equal
                    // text, and one copy serves the listings of all of them.
                    let ordered = shared(ordered?, &[&unordered]);
                    let overlapped = shared(overlapped?, &[&unordered, &ordered]);
                    Orders::Own {
                        ordered,
                        overlapped,
                    }
                }
            };
            Ok(Code { unordered, orders })
        })
        .collect()
}

/// `shared` returns the code of `earlier` that equals `code`, or `code` where none does.
fn shared(code: PassOutput, earlier: &[&Arc<PassOutput>]) -> Arc<PassOutput> {
    earlier
        .iter()
        .find(|other| other.as_ref() == &code)
        .map_or_else(|| Arc::new(code), |other| Arc::clone(other))
}

/// `repeats_of` answers, for each unit of `units`, which earlier candidate of the
/// network of the unit gave the unordered code of the unit: the place of that
/// candidate among the candidates of the feature set, and `None` for a unit whose
/// code no earlier candidate gave. `unordered` holds the unordered code of each unit.
/// The candidates of a network ask the pipeline one question with two answers each,
/// so where the pipeline answers with one module, the earliest candidate that gave
/// the module stands for the others. [`earlier_of_network`] names the earlier
/// candidates of a network.
fn repeats_of(units: &[Unit<'_>], unordered: &[Result<PassOutput, String>]) -> Vec<Option<usize>> {
    let mut repeats = vec![None; units.len()];
    let mut from = 0;
    while let Some(first) = units.get(from) {
        // The candidates of one form of one feature set of one function.
        let count = units[from..]
            .iter()
            .take_while(|unit| {
                unit.function == first.function
                    && unit.work == first.work
                    && unit.source.form == first.source.form
            })
            .count();
        let candidates: Vec<Candidate<'_>> = units[from..from + count]
            .iter()
            .map(|unit| unit.source.candidate)
            .collect();
        for (index, earlier) in earlier_of_network(&candidates).into_iter().enumerate() {
            let Ok(code) = &unordered[from + index] else {
                continue;
            };
            repeats[from + index] = earlier.into_iter().find(|&at| {
                unordered[from + at]
                    .as_ref()
                    .is_ok_and(|other| other.llvm_mlir == code.llvm_mlir)
            });
        }
        from += count;
    }
    repeats
}

/// `lowered_many` runs [`PIPELINE`] with the ordering of `method` on the stage 1 of
/// each unit that `wanted` names by the place in `units`, and translates each result
/// to LLVM IR. The answer holds one code per place, in the order of `wanted`. One run
/// of a tool takes one set of flags, so the units that ask for one run of the pipeline
/// share the batches of [`Tools::run_many`], and one call translates the results of
/// every run.
fn lowered_many(
    tools: &Tools<'_>,
    units: &[Unit<'_>],
    wanted: &[usize],
    method: Method,
) -> Vec<Result<PassOutput, String>> {
    let mut runs: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (at, &unit) in wanted.iter().enumerate() {
        let unit = &units[unit];
        let pipeline = pipeline_flags(unit.feature_set, method, &unit.source.candidate);
        runs.entry(pipeline).or_default().push(at);
    }
    let mut llvm_mlir: Vec<Option<Result<String, String>>> = vec![None; wanted.len()];
    for (pipeline, members) in &runs {
        let inputs: Vec<Input<'_>> = members
            .iter()
            .map(|&at| {
                let source = &units[wanted[at]].source;
                Input {
                    text: &source.stage1,
                    symbol: &source.name,
                }
            })
            .collect();
        let made = tools.run_many(Stage::Opt, &[pipeline.as_str()], &inputs);
        for (&at, made) in members.iter().zip(made) {
            llvm_mlir[at] = Some(made);
        }
    }
    let llvm_mlir: Vec<Result<String, String>> = llvm_mlir
        .into_iter()
        .map(|made| made.expect("every wanted unit stands in one run of the pipeline"))
        .collect();
    let ll = {
        let inputs: Vec<Input<'_>> = llvm_mlir
            .iter()
            .zip(wanted)
            .filter_map(|(made, &unit)| {
                made.as_ref().ok().map(|text| Input {
                    text,
                    symbol: &units[unit].source.name,
                })
            })
            .collect();
        tools.run_many(Stage::Translate, &[TO_LLVM_IR], &inputs)
    };
    let mut ll = ll.into_iter();
    llvm_mlir
        .into_iter()
        .map(|llvm_mlir| {
            let llvm_mlir = llvm_mlir?;
            let ll = ll.next().expect("every lowered unit has a translation")?;
            Ok(PassOutput { llvm_mlir, ll })
        })
        .collect()
}

/// `built` makes the listings of one unit out of `code`, the code of the unit, at
/// `feature_set`. `own_form` holds the candidates of the form of the unit at
/// `feature_set` that stand before the unit, in the order of the candidates. A unit
/// that repeats the code of an earlier candidate takes the listings of that
/// candidate, and every other unit goes through `llc` once per ordering method
/// ([`listings_of`]).
fn built<'a>(
    tools: &Tools<'_>,
    feature_set: &FeatureSet,
    source: Source<'a>,
    code: Code,
    own_form: &[Built<'a>],
) -> Result<Built<'a>, String> {
    let Source {
        candidate,
        name,
        stage1,
        form,
    } = source;
    let Candidate {
        variant,
        shares,
        forcing,
    } = candidate;
    let Code { unordered, orders } = code;
    let listings = match orders {
        Orders::Repeats(earlier) => own_form[earlier].listings.clone(),
        Orders::Own {
            ordered,
            overlapped,
        } => listings_of(tools, feature_set, form, &unordered, &ordered, &overlapped)?,
    };
    Ok(Built {
        variant,
        name,
        stage1,
        listings,
        shares,
        forcing,
    })
}

/// `listings_of` lowers the code of one candidate network of one form with `llc`, once
/// per ordering method of [`Method::ALL`] (design decision D5), and returns one entry
/// per code that a method gave of its own, in the order of that list. Two methods that
/// write the same text share the entry of the earlier one, because the tools after
/// `llc` have nothing left to tell them apart: the same text through the same flags
/// gives the same listing, the same modelled cycles and the same timed nanoseconds.
///
/// No method wins every listing. The machine scheduler ignores the memory trips, LLVM's
/// choice of instructions follows the order of the code even under the scheduler, the
/// scheduler off pins an order the pass chose without seeing every register LLVM fills,
/// and the pass with `overlap` trades a tie of the trips for a shorter wait. The plain
/// method stands first, so no listing makes more trips than the listing of that method.
fn listings_of(
    tools: &Tools<'_>,
    feature_set: &FeatureSet,
    form: Form,
    unordered: &Arc<PassOutput>,
    ordered: &Arc<PassOutput>,
    overlapped: &Arc<PassOutput>,
) -> Result<Vec<Listing>, String> {
    let code = |method: Method| -> &Arc<PassOutput> {
        match method {
            Method::Plain => unordered,
            Method::Ordered | Method::Pinned => ordered,
            Method::Overlap => overlapped,
        }
    };
    // The model reads the raw listing, not the cleaned one: `clean` removes
    // the `.intel_syntax noprefix` line that `llvm-mca` needs.
    let model = |listing: &str| match (form.modelled(), feature_set.mca) {
        (true, Some(model)) => {
            model_cycles(tools, &mca_flags(feature_set, model), listing).map(Some)
        }
        (false, _) | (true, None) => Ok(None),
    };
    let mut listings: Vec<Listing> = Vec::with_capacity(Method::ALL.len());
    let mut lowered: Vec<(&Arc<PassOutput>, Vec<&str>)> = Vec::with_capacity(Method::ALL.len());
    for method in Method::ALL {
        let ir = code(method);
        let flags = llc_flags_for(feature_set, method);
        // Equal code under equal flags gives the listing that `listings` holds already.
        if lowered
            .iter()
            .any(|(other, others)| Arc::ptr_eq(other, ir) && *others == flags)
        {
            continue;
        }
        let raw = tools.run(Stage::Llc, &flags, &ir.ll)?;
        lowered.push((ir, flags));
        if listings.iter().any(|kept| kept.raw == raw) {
            continue;
        }
        listings.push(Listing {
            method,
            cycles: model(&raw)?,
            trips: counts::trips(&raw),
            instructions: counts::instructions(&raw),
            code: Arc::clone(ir),
            raw,
        });
    }
    Ok(listings)
}

/// `llc_flags_for` returns the flags of the `llc` run of `feature_set` that lowers a
/// listing whose operations [`Method`] ordered: [`llc_flags`] beside
/// [`KEEP_ORDER`] for the method that pins the order the pass chose.
fn llc_flags_for(feature_set: &FeatureSet, method: Method) -> Vec<&'static str> {
    let mut flags = llc_flags(feature_set);
    if method == Method::Pinned {
        flags.push(KEEP_ORDER);
    }
    flags
}

/// `model_cycles` returns the cycles that one call of `listing` costs in the
/// `llvm-mca` model that `args` names, which is the number the choice among the
/// candidates of a function reads (design decision D22). The flags hold the CPU
/// and the model, and the listing is the raw `llc` output, so the two of them
/// decide the number, and an earlier run that modelled the same listing under
/// the same flags left the number where this run can read it back.
fn model_cycles(tools: &Tools, args: &[&str], listing: &str) -> Result<f64, String> {
    let inputs: Vec<&str> = args.iter().copied().chain([listing]).collect();
    let text = cached(tools.cache, Stage::Mca, &inputs, || {
        mca::cycles_per_call(tools.toolchain, args, listing).map(|cycles| cycles.to_string())
    })?;
    text.parse()
        .map_err(|_| format!("the cache holds {text:?} as the cycles of a listing"))
}
