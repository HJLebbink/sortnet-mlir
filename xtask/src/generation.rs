//! `cargo xtask gen` (design decision D7) builds every generated file in memory,
//! writes them, and deletes the files it no longer makes.
//!
//! Every generated file lies in the folder `generated/`, and nothing else
//! does (design decision D16). Any file there that `gen` does not make is stale.
//!
//! A run lowers one candidate of each function at every feature set where nothing
//! compares the candidates, and every candidate where the model of the feature set or
//! a timing of `cargo xtask search` compares them, and then keeps one candidate of
//! each and makes the files (design decision D22). The run times nothing itself: the
//! timings it reads stand in the search files of [`crate::select`].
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

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;

use crate::cache::Cache;
use crate::catalog::{Element, Form};
use crate::progress::Progress;
use crate::toolchain::Cuda;
use crate::{catalog, gpu, ktop, select};

/// The CPU feature sets: the rows, the delegation between two rows, and the facts of a
/// row.
mod feature_sets;

/// The tools of the lowering: `sortnet-opt`, `mlir-translate`, `llc` and
/// `llvm-mca`, each of them run through the cache of [`crate::cache`].
mod tools;

/// Many inputs in one run of `sortnet-opt` or of `mlir-translate`, and the checks
/// that keep a wrong output of such a run out of the cache. `cargo xtask test-mlir`
/// runs a batch through the module too, so the module is open to the crate.
pub(crate) mod batch;

/// The candidates of a function and the choice among them: the candidate list of a
/// feature set, the one ranking of [`crate::cost`], the kept listing of every form,
/// and the timed winners of `cargo xtask search`.
mod candidates;

/// The generated files: the files of one listing, the files that name the whole
/// catalog, and the removal of the files a run no longer makes.
mod files;

// Every item of the four modules stays reachable as `crate::generation::item`, so
// a command that reads the generator names the generator and not the module that
// holds one item of it.
pub(crate) use crate::generation::candidates::*;
pub(crate) use crate::generation::feature_sets::*;
pub(crate) use crate::generation::files::*;
pub(crate) use crate::generation::tools::*;

/// The options of `cargo xtask gen`. `--filter` limits the run to a subset of the
/// functions. The two of `--verbose` and `--quiet` set how much the run tells:
/// `--verbose` names each function as the lowering of it starts and each file as it
/// writes it, and `--quiet` prints nothing of the work itself.
#[derive(clap::Args, Default)]
pub(crate) struct Args {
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
    #[arg(short = 'f', long, value_name = "REGEX")]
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
        value_parser = feature_set_of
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

/// The version the run stamps its files with, and the version every build script
/// of the family compares its own against: xtask and the crates of the sort
/// family share one workspace version.
pub(crate) const VERSION: &str = env!("CARGO_PKG_VERSION");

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
/// The run times nothing: it reads the timings that `cargo xtask search` wrote into
/// the search files of this machine and the other machines, and lowers every
/// candidate of a function only where a model or such a timing compares them
/// ([`Coverage`]).
///
/// A run without a filter and without `--feature-set` also writes the listings of
/// the selection networks that the benchmark program `ktop` assembles (see
/// [`ktop`]).
pub(crate) fn write(root: &Path, args: &Args) -> Result<(), String> {
    let full = args.covers_all();
    let verbose = args.verbose;
    let quiet = args.quiet;
    let timings = Timings::new(args.timings);
    let mut functions = timings.step("catalog", || {
        Ok::<Vec<catalog::Function>, String>(catalog::sorted_by_symbol(catalog_functions(root)?))
    })?;
    if let Some(text) = &args.filter {
        let filter = sortnet_cli::Filter::new(text).map_err(|problem| problem.to_string())?;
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
        cache: &cache,
    };
    let timed = select::read_timed(root)?;
    // The lowering of the listings is the work that takes the minutes of a run, so
    // it is what the progress line counts. [`listing_units`] and the lowering read
    // one list of the listings of a function, so the line cannot count something
    // other than the work.
    let units = functions
        .iter()
        .map(|function| listing_units(function, Coverage::Compared, &timed, only))
        .sum();
    let progress = Progress::new("listing", units, quiet);
    let report = Report {
        progress: &progress,
        verbose,
        timings: Some(&timings),
    };
    // The study and the GPU kernel family of design decision D11 ride with the CPU
    // families of a run that covers the catalog: the study and the kernels take the tools
    // of one toolchain, and the aggregate files of each name the whole family, so a
    // narrowed run writes no such file. Neither step reads a listing of the lowering, so
    // each step runs on a thread beside the lowering, and the cores that the last
    // functions of the lowering leave idle work on the two steps.
    let (lowering, research, gpu) = std::thread::scope(|scope| {
        let research = scope.spawn(|| {
            if full {
                timings.step("study", || {
                    ktop::outputs(root, &toolchain, &sortnet_opt, &cache)
                })
            } else {
                Ok(Vec::new())
            }
        });
        let gpu = scope.spawn(|| {
            if full {
                timings.step("kernels", || {
                    gpu::outputs(root, &toolchain, &sortnet_opt, &cache, cuda.as_ref())
                })
            } else {
                Ok(gpu::Written::default())
            }
        });
        let lowering = timings.step("lowering", || {
            crate::files::make_dir(&root.join(MLIR_DIR))?;
            lower_all(
                &tools,
                &functions,
                &timed,
                Coverage::Compared,
                only,
                &report,
                |function, builds| write_stages(root, function, emit(function, &builds, &timed)),
            )
        });
        /// `joined` waits for the thread of `handle` and passes a panic of the thread on.
        fn joined<T>(handle: std::thread::ScopedJoinHandle<'_, T>) -> T {
            handle
                .join()
                .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
        }
        (lowering, joined(research), joined(gpu))
    });
    // The line the counter left open must close before the next message, and also
    // when the lowering failed halfway through it.
    progress.finish();
    let lowered = lowering?;
    let research = research?;
    let gpu = gpu?;
    if let Some(warning) = &gpu.warning {
        // A warning about what the machine lacks, so it survives --quiet.
        anstream::eprintln!("warning: {warning}");
    }
    let mut made = aggregate(root, &tools, &functions, lowered.into_iter(), full)?;
    made.outputs.extend(research);
    made.outputs.extend_from_slice(&gpu.outputs);
    timings.step("writing", || {
        write_outputs(root, &made, full, verbose, quiet)
    })?;
    if made.stale > 0 {
        // A warning, so it goes to standard error and survives --quiet: the
        // reader has a run of `cargo xtask search` to decide on.
        anstream::eprintln!(
            "warning: {} timed winners no longer match their listings. The run kept the timed \
             network where the networks are the same, and the model chose for the rest. Run \
             cargo xtask search to time them again.",
            made.stale
        );
    }
    if full {
        crate::archive::warn_when_unpublished(root)?;
    }
    if !quiet {
        println!("{}", cache.summary());
        if timings.on {
            println!("{}", timings.table());
        }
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

/// The wall time of the lowering of one block of functions.
struct Span {
    /// The symbol of the first function of the block, as the catalog spells the
    /// symbol, and the count of the other functions of the block.
    symbol: String,
    /// When the lowering of the block started, and when the last listing of the
    /// block was written.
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

    /// `lowered` records that the block of functions named `symbol` ran from `began`
    /// until now.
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
    /// of the run, the wall time of the whole lowering, the ten blocks of functions
    /// that took the most of the lowering, and the seconds at the end during which
    /// the threads had nothing left to pull off the queue.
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
        // The first block starts after the catalog and the tools have run, which
        // the steps above count, so the lowering is timed from that start.
        let first = spans
            .iter()
            .map(|span| span.from)
            .fold(f64::INFINITY, f64::min);
        let last = spans.iter().map(|span| span.to).fold(0.0, f64::max);
        let wall = if spans.is_empty() { 0.0 } else { last - first };
        let total: f64 = spans.iter().map(|span| span.to - span.from).sum();
        lines.push(format!(
            "  the lowering of {} blocks of functions took {wall:.1} s on {} threads; the \
             wall times of the blocks sum to {total:.1} s",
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
        // The queue leaves the threads with nothing to do at one moment, so the
        // seconds between the end of the last block and the end of the block before
        // are the time one thread worked alone at the end.
        let mut ends: Vec<f64> = spans.iter().map(|span| span.to).collect();
        ends.sort_by(|a, b| b.total_cmp(a));
        let alone = |after: usize| -> f64 {
            ends.get(after).map_or(0.0, |&earlier| {
                ends.first().map_or(0.0, |&last| last - earlier)
            })
        };
        lines.push(format!(
            "  the last block ran alone for the final {:.1} s, and the last two for the \
             final {:.1} s",
            alone(1),
            alone(2),
        ));
        lines.join("\n")
    }
}

#[cfg(test)]
mod tests;
