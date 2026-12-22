//! `cargo xtask search` times the candidate listings of every form that the library
//! calls, and writes the winners into the search file of the processor,
//! `search/<processor>.csv` (design decision D22). `cargo xtask gen` reads those
//! files and times nothing itself, so the two commands split the work between the
//! machine that models the candidates and the machine that times them.
//!
//! A candidate of the search is a candidate network times an ordering method
//! ([`crate::generation::Method`]), and the run times one row per function, per CPU
//! feature set and per form, because each form — aligned, pointer, multi and parts —
//! keeps a winner of its own.
//!
//! The run is incremental. A row is timed when the file holds no timing of it or a
//! timing of other listings, and is left alone otherwise, so a run after a change to
//! one function times that function again and keeps the rows of every other.
//! [`--all`](Args::all) times every row again, and [`--filter`](Args::filter) narrows
//! the run to the functions whose symbol hold a substring.
//!
//! The run times in batches. One run of the timing program times the rows of one
//! [`Batch`], and the search file is written when a batch ends, so a run of the whole
//! catalog holds many programs of a few hundred rows each instead of one program that
//! outlives the time a program may take, and a stopped run keeps the rows it timed.
//! [`--dry-run`](Args::dry_run) builds the timing program around the candidates of a
//! batch and prints the rows the batch would time without timing them.
//!
//! The lowering of the candidates is the one that `cargo xtask gen` runs, with its
//! tools, its flags and its cache: the fingerprint in the file has to be the
//! fingerprint of the listings that `gen` writes, or the file would promise a timing
//! of listings that no run ever made.
//!
//! The run times the families that the drop-in sorters of design decision D21 call:
//! the value sorts of design decision D6 and the key-value sorts of design decision D18.
//! A listing of another family takes arrays of a caller besides the values it sorts, such
//! as the answer array of a top-k sort, and no harness of the timing program calls such
//! a listing.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::bench;
use crate::cache::Cache;
use crate::generation::{CANDIDATES_RS, CANDIDATES_S, FEATURE_SETS, FeatureSet, TimingRow, Tools};
use crate::{catalog, dynamic, generation, select};

/// The options of `cargo xtask search`.
#[derive(clap::Args, Default)]
pub(crate) struct Args {
    /// Time every candidate of every function again, also where the search file holds
    /// a timing whose fingerprint still matches the candidate listings.
    #[arg(long)]
    all: bool,
    /// Time only the functions whose symbol hold the substring SUBSTRING, such as
    /// `u32_16`. The rows of every other function keep their bytes in the file.
    #[arg(long, value_name = "SUBSTRING")]
    filter: Option<String>,
    /// Print nothing of the work itself: no progress line and no summary of the
    /// timing. Warnings and errors still print, because they ask something of the
    /// reader.
    #[arg(long, short)]
    quiet: bool,
    /// Lower every candidate through the tools again, instead of reading back the
    /// result an earlier run kept for the same tool, the same flags and the same
    /// input text.
    #[arg(long)]
    no_cache: bool,
    /// Keep the toolchain results of the run in FOLDER instead of in the
    /// `gen-cache` folder beside the dialect build folder. The folder is taken as
    /// it stands, and it holds nothing the repository needs.
    #[arg(long, value_name = "FOLDER")]
    gen_cache: Option<PathBuf>,
    /// Run the timing program on the logical processor CORE, instead of on the core
    /// that the benchmark pins to. A machine that runs several benchmarks at once
    /// keeps two of them off one processor that way.
    #[arg(long, value_name = "CORE")]
    core: Option<u32>,
    /// Print the rows every batch would time and time none of them. The run lowers the
    /// candidates, writes the candidate listings beside the pair that `cargo xtask gen`
    /// keeps empty, and builds the timing program around them, so the answer says whether
    /// the candidates of the run assemble. The search file keeps its bytes.
    #[arg(long)]
    dry_run: bool,
    /// The folder of the LLVM and MLIR toolchain, shared with every command that
    /// runs a tool of it.
    #[command(flatten)]
    llvm: crate::cli::LlvmRoot,
}

/// The listings that one run of the timing program times. A timed listing costs about
/// 1.4 s on the processor of `search/xeon-w5-2455x.csv`, so 400 of them fill about
/// 9 min: a quarter of the 30 min after which [`crate::bench::run_pinned`] stops a
/// program that has not finished. The count is of listings rather than of rows of
/// candidates, because a listing of an ordering method at one start is one function of
/// the assembly, and the three starts of one listing are three of them
/// ([`crate::listing::Align`]). A run of the whole catalog ends its timing program
/// many times over instead of once, and the rows timed so far stand in the search file
/// when a later batch runs too long.
const ROWS_PER_BATCH: usize = 400;

/// The rows of candidates that one run of the timing program times: the rows of whole
/// functions, because the timing program reads every listing of a function in one build.
struct Batch<'a> {
    /// The symbols of the functions of the batch, in the order of the catalog.
    symbols: Vec<&'a str>,
    /// The rows the run hands the timing program, in the order of the catalog.
    rows: Vec<TimingRow<'a>>,
    /// The listings the timing program assembles for those rows: the three asks of every
    /// listing of every candidate of every form of the batch, which is what the limit of
    /// [`ROWS_PER_BATCH`] counts, because a listing of an ask is one function of the
    /// assembly the program builds.
    asked: usize,
}

/// `batches` groups `to_time` into the batches the run times. The rows of one function stand
/// together in the list, because [`crate::generation::lower_candidates`] answers in the
/// order of the functions, and a batch takes a whole function while it has room: the timing
/// program reads every listing of one function, feature set and form in one answer
/// ([`crate::dynamic::parse`]), and the progress line of the run names the functions a batch
/// holds. A function wider than `limit` has a batch of its own. The room of a batch counts
/// the listings the timing program assembles, which are the three asks of every listing of
/// every candidate of every form of a row ([`FeatureSetBuild::timed_rows`]), not the rows
/// themselves.
fn batches<'a>(to_time: &[TimingRow<'a>], limit: usize) -> Vec<Batch<'a>> {
    let mut plan: Vec<Batch<'a>> = Vec::new();
    let mut next = 0;
    while next < to_time.len() {
        let symbol = to_time[next].0.symbol.as_str();
        let width = to_time[next..]
            .iter()
            .take_while(|(function, _, _)| function.symbol == symbol)
            .count();
        let run = &to_time[next..next + width];
        next += width;
        let asked = run
            .iter()
            .map(|(_, build, form)| build.timed_rows(*form).len())
            .sum();
        match plan.last_mut() {
            Some(batch) if batch.asked + asked <= limit => {
                batch.rows.extend_from_slice(run);
                batch.asked += asked;
                if !batch.symbols.contains(&symbol) {
                    batch.symbols.push(symbol);
                }
            }
            _ => plan.push(Batch {
                symbols: vec![symbol],
                rows: run.to_vec(),
                asked,
            }),
        }
    }
    plan
}

/// `candidate_rows` returns one row per function, feature set and form of `builds`, without
/// the forms that hold a single candidate: such a form has no winner to choose, so the run
/// that times it would decide nothing, and `cargo xtask gen` keeps the choice of the model
/// for it (design decision D22).
fn candidate_rows<'a>(
    functions: &'a [catalog::Function],
    builds: &'a [Vec<generation::FeatureSetBuild<'a>>],
) -> Vec<TimingRow<'a>> {
    functions
        .iter()
        .zip(builds.iter().map(Vec::as_slice))
        .flat_map(|(function, builds)| {
            builds.iter().flat_map(move |build| {
                catalog::Form::ALL
                    .into_iter()
                    .map(move |form| (function, build, form))
            })
        })
        .filter(|(_, build, form)| build.form(*form).len() > 1)
        .collect()
}

/// `timed_family` tells whether the search times the candidates of `family`, which is the
/// question whether a drop-in sorter of design decision D21 calls a listing of it. The
/// value sorts reach `sort` and `sort_unstable`, and the key-value sorts reach `sort_kv`
/// and `sort_kv_unstable` (`crates/sort-functions/sortnet-mlir/src`). No library code calls
/// a listing of the stable key-value family, the top-k families or the merge family: only
/// a test calls those, so a timing of them would decide nothing that the library ships.
fn timed_family(family: catalog::Kind) -> bool {
    match family {
        catalog::Kind::Sort | catalog::Kind::KeyValue => true,
        catalog::Kind::TopK
        | catalog::Kind::TopKKeyValue
        | catalog::Kind::StableKeyValue
        | catalog::Kind::Merge
        | catalog::Kind::GpuSort => false,
    }
}

/// `run` lowers the candidates of every value sort and every key-value sort of the
/// catalog, or of the functions that `--filter` names, and times those of them that the
/// search file of this processor does not already hold for the listings of today. The
/// rows that the run does not time keep their bytes, and the rows it times take the
/// winner of the timing, which [`select::timed_choice`] picks against the choice of the
/// model. The run times one [`Batch`] of functions per run of the timing program and
/// writes the search file when a batch ends.
pub(crate) fn run(root: &Path, args: &Args) -> Result<(), String> {
    let mut functions = catalog::sorted_by_symbol(generation::catalog_functions(root)?);
    if let Some(substring) = &args.filter {
        functions.retain(|function| function.symbol.contains(substring));
        if functions.is_empty() {
            return Err(format!(
                "no function of the catalog holds {substring} in its symbol"
            ));
        }
    }
    // The listings of a family whose code this processor cannot run stay out of the
    // lowering, and so does every family whose listing no harness of the timing program
    // calls.
    let only: Vec<&'static FeatureSet> = FEATURE_SETS
        .iter()
        .filter(|feature_set| feature_set.arch.timed_here())
        .collect();
    if only.is_empty() {
        // The timing program assembles the candidates with `global_asm!`, so a machine of
        // another processor builds the program with no candidate in it. A warning goes to
        // standard error and survives --quiet: a reader who asked for a timing has to
        // learn that this machine cannot make one.
        anstream::eprintln!(
            "warning: the timing program of crates/tools/sortnet-select runs the listings of \
             this processor alone, and none of the candidate listings of the run is code of \
             it, so nothing was timed and no search file was written"
        );
        return Ok(());
    }
    functions.retain(|function| {
        timed_family(function.family())
            && function
                .feature_sets()
                .iter()
                .any(|feature_set| feature_set.arch.timed_here())
    });
    if functions.is_empty() {
        return Err("the catalog holds no function with a candidate to time".to_string());
    }
    let relative = select::search_file(&bench::cpu_name()?);
    let (toolchain, sortnet_opt) = generation::tools(root, args.llvm.llvm_root.as_deref())?;
    // The GPU stages run nowhere here, so the CUDA toolkit is no part of the keys of
    // this run's cache, as the run that writes them leaves them to `cargo xtask gen`.
    let cache = if args.no_cache {
        Cache::off(&toolchain, &sortnet_opt, None)
    } else {
        Cache::open(
            &toolchain,
            &sortnet_opt,
            None,
            None,
            args.gen_cache.as_deref(),
        )
    };
    let tools = Tools {
        toolchain: &toolchain,
        sortnet_opt: &sortnet_opt,
        cache: &cache,
    };
    let timed = select::read_timed(root)?;
    let builds = generation::lower_candidates(&tools, &functions, &timed, &only, args.quiet)?;
    let rows = candidate_rows(&functions, &builds);
    let to_time: Vec<TimingRow> = rows
        .iter()
        .copied()
        .filter(|(function, build, form)| {
            args.all
                || select::needs_timing(
                    &timed,
                    &function.symbol,
                    build.feature_set.name,
                    form.name(),
                    &build.fingerprint(*form),
                    build.timed_rows(*form).len(),
                )
        })
        .collect();
    if to_time.is_empty() {
        if !args.quiet {
            println!(
                "nothing to time: every one of the {} rows of candidates holds a timing \
                 whose fingerprint matches its listings",
                rows.len()
            );
        }
        return Ok(());
    }
    let plan = batches(&to_time, ROWS_PER_BATCH);
    let total = plan.len();
    let text = crate::files::read_file_if_there(&root.join(&relative))?.unwrap_or_default();
    let mut fresh = select::TimedWinners::new();
    let mut changed = 0;
    for (number, batch) in plan.iter().enumerate() {
        if !args.quiet {
            println!("{}", batch_line(number, total, batch));
        }
        if args.dry_run {
            if !args.quiet {
                for &(function, build, form) in &batch.rows {
                    println!(
                        "    {} at {} in the {} form: {} candidates, {} listings of the \
                         three asks",
                        function.symbol,
                        build.feature_set.name,
                        form.name(),
                        build.form(form).len(),
                        build.timed_rows(form).len(),
                    );
                }
            }
            build_program(root, &batch.rows)?;
            continue;
        }
        let times = time(root, &batch.rows, args.core)?;
        changed += keep_rows(batch, times, &mut fresh);
        // The file is written when a batch ends, so a run that a reader stops or that
        // the limit of a run stops keeps every row it timed.
        let merged = select::merge_timings(&text, &fresh)?;
        crate::files::write_file(&merged, &root.join(&relative))?;
    }
    if args.dry_run {
        return Ok(());
    }
    if fresh.is_empty() {
        if !args.quiet {
            println!(
                "the timing program timed none of the {} rows of candidates, because this \
                 processor has none of their feature sets",
                to_time.len()
            );
        }
        return Ok(());
    }
    if !args.quiet {
        println!(
            "timed {} of the {} rows of candidates of {} functions in {total} batches; the \
             timing keeps another listing than the model for {changed} of them; wrote \
             {relative}",
            fresh.len(),
            to_time.len(),
            functions.len(),
        );
    }
    Ok(())
}

/// `batch_line` returns the sentence a run prints before it times a batch: which batch of
/// how many the run times, the functions of the batch, the rows of candidates the batch
/// hands the timing program, and the listings of those rows that the program assembles and
/// times.
fn batch_line(number: usize, of: usize, batch: &Batch<'_>) -> String {
    let first = batch.symbols.first().copied().unwrap_or_default();
    let functions = match batch.symbols.len() {
        1 => first.to_string(),
        2 => format!("{first} and one other function"),
        count => format!("{first} and {} other functions", count - 1),
    };
    format!(
        "batch {} of {of}: {functions}, {} rows of candidates, {} listings timed",
        number + 1,
        batch.rows.len(),
        batch.asked,
    )
}

/// `keep_rows` adds the timed rows of `batch` to `fresh` and returns how many of them keep
/// another listing than the one the counts of [`crate::cost`] pick for the row.
fn keep_rows(
    batch: &Batch<'_>,
    times: BTreeMap<usize, Vec<f64>>,
    fresh: &mut select::TimedWinners,
) -> usize {
    let mut changed = 0;
    for (index, times) in times {
        let (function, build, form) = batch.rows[index];
        let timing = build.timed(form, times);
        let static_rule = build.static_kept(function, form);
        let winner = build
            .form(form)
            .get(timing.rows[timing.kept].candidate)
            .expect("a timed row names a candidate of the form");
        let kept = crate::generation::Kept {
            candidate: timing.rows[timing.kept].candidate,
            listing: winner.listing_of(timing.rows[timing.kept].method),
            align: timing.rows[timing.kept].align,
        };
        changed += usize::from(kept != static_rule);
        fresh.insert(
            (
                function.symbol.clone(),
                build.feature_set.name.to_string(),
                form.name().to_string(),
            ),
            timing,
        );
    }
    changed
}

/// `time` writes the candidate listings of `rows` beside the empty pair that
/// `cargo xtask gen` keeps there, runs the timing program around them, and empties
/// the two files again. The files stand empty outside a run that times, so a build
/// of the timing program for its own tests never assembles listings that a finished
/// search left behind.
fn time(
    root: &Path,
    rows: &[TimingRow],
    core: Option<u32>,
) -> Result<BTreeMap<usize, Vec<f64>>, String> {
    with_candidates(root, rows, || dynamic::time(root, rows, core))
}

/// `build_program` writes the candidate listings of `rows`, builds the timing program
/// around them, and empties the two files again without running the program. A
/// `--dry-run` uses it to answer whether the candidates of a batch assemble.
fn build_program(root: &Path, rows: &[TimingRow]) -> Result<(), String> {
    with_candidates(root, rows, || dynamic::build(root))
}

/// `with_candidates` writes the candidate listings of `rows` beside the empty pair that
/// `cargo xtask gen` keeps there, hands the run to `then`, and empties the two files
/// again, whatever `then` answers.
fn with_candidates<T>(
    root: &Path,
    rows: &[TimingRow],
    then: impl FnOnce() -> Result<T, String>,
) -> Result<T, String> {
    let (listings, list) = dynamic::files(rows);
    crate::files::write_file(&listings, &root.join(CANDIDATES_S))?;
    crate::files::write_file(&list, &root.join(CANDIDATES_RS))?;
    let answer = then();
    let (nothing, empty) = dynamic::files(&[]);
    crate::files::write_file(&nothing, &root.join(CANDIDATES_S))?;
    crate::files::write_file(&empty, &root.join(CANDIDATES_RS))?;
    answer
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::Form;
    use crate::generation::FeatureSetBuild;

    /// The lists a search run hands along with `functions`: `each` lists of two candidates
    /// of the aligned form per function, which is the smallest list [`candidate_rows`] keeps
    /// because a form with a single candidate decides nothing.
    fn builds(
        functions: &'static [catalog::Function],
        each: usize,
    ) -> Vec<Vec<FeatureSetBuild<'static>>> {
        functions
            .iter()
            .map(|function| {
                (0..each)
                    .map(|at| {
                        let at = at % function.feature_sets().len();
                        let feature_set = function.feature_sets()[at];
                        let variants = &function.candidates()[at];
                        FeatureSetBuild::of_listings(feature_set, &variants[0], &["a", "b"])
                    })
                    .collect()
            })
            .collect()
    }

    /// `keys` returns what identifies a row to the timing program and to the search file:
    /// the symbol, the feature set and the form. Two lists of rows answer the same rows when
    /// the two lists of keys answer the same words.
    fn keys<'a>(rows: &[TimingRow<'a>]) -> Vec<(&'a str, &'a str, &'a str)> {
        rows.iter()
            .map(|(function, build, form)| {
                (
                    function.symbol.as_str(),
                    build.feature_set.name,
                    form.name(),
                )
            })
            .collect()
    }

    /// `asked` returns the listings the timing program assembles for `rows`: the three asks
    /// of every listing of every candidate of every row, which is what the room of a batch
    /// counts.
    fn asked(rows: &[TimingRow]) -> usize {
        rows.iter()
            .map(|(_, build, form)| build.timed_rows(*form).len())
            .sum()
    }

    /// A batch is timed by one run of the timing program, so every function of a batch
    /// stands in that batch alone: none of its rows moves to another program, no row is
    /// lost or repeated, and the rows keep the order of the catalog.
    #[test]
    fn every_function_of_a_batch_is_timed_by_one_program() {
        let family = crate::fixtures::sorts();
        let functions = &family[..5];
        let built = builds(functions, 2);
        let rows = candidate_rows(functions, &built);
        assert_eq!(
            rows.len(),
            2 * functions.len(),
            "one row of every list of every function reaches the timer"
        );
        let one = asked(&rows[..1]);
        assert_eq!(
            one,
            crate::listing::Align::ALL.len() * 2,
            "the program assembles the three asks of each of the two listings of a row"
        );
        let room = 2 * one;
        let plan = batches(&rows, room);
        let timed: Vec<TimingRow> = plan
            .iter()
            .flat_map(|batch| batch.rows.iter().copied())
            .collect();
        assert_eq!(
            keys(&timed),
            keys(&rows),
            "the plan times every row once, in the order of the catalog"
        );
        for function in functions {
            let symbol = function.symbol.as_str();
            let holders: Vec<&Batch> = plan
                .iter()
                .filter(|batch| batch.symbols.contains(&symbol))
                .collect();
            assert_eq!(
                holders.len(),
                1,
                "{symbol} stands in {} batches, and one run of the timing program times \
                 the listings of one function",
                holders.len()
            );
            let held = holders[0]
                .rows
                .iter()
                .filter(|(row, _, _)| row.symbol == symbol)
                .count();
            assert_eq!(
                held, 2,
                "the batch of {symbol} holds every row of that function"
            );
        }
        for batch in &plan {
            assert!(
                batch.asked <= room,
                "a batch of {} timed listings outlives the room of a program",
                batch.asked
            );
            let mut named: Vec<&str> = Vec::new();
            for (function, _, _) in &batch.rows {
                let symbol = function.symbol.as_str();
                if !named.contains(&symbol) {
                    named.push(symbol);
                }
            }
            assert_eq!(
                batch.symbols,
                named,
                "{symbol}: the progress line names the functions of the batch once each",
                symbol = batch.symbols.first().copied().unwrap_or_default()
            );
        }
    }

    /// The timing program reads every listing of one function, feature set and form in one
    /// answer, so a function with more listings than a batch may hold has a batch of its own
    /// rather than listings spread over two programs.
    #[test]
    fn a_function_wider_than_a_batch_has_a_batch_of_its_own() {
        let wide = crate::fixtures::sorts()
            .iter()
            .max_by_key(|function| function.feature_sets().len())
            .expect("the sort family holds a function");
        let built = builds(std::slice::from_ref(wide), wide.feature_sets().len());
        let rows = candidate_rows(std::slice::from_ref(wide), built.as_slice());
        assert!(
            rows.len() > 2,
            "{} holds enough rows to outgrow a small batch",
            wide.symbol
        );
        let asked = asked(&rows);
        let plan = batches(&rows, asked - 1);
        assert_eq!(
            plan.len(),
            1,
            "{} of {} timed listings does not fit a batch of {}, and its listings stay in \
             one program",
            wide.symbol,
            asked,
            asked - 1,
        );
        assert_eq!(
            plan[0].symbols.len(),
            1,
            "the batch of an oversized function holds that function alone"
        );
    }

    /// A drop-in sorter of design decision D21 calls the listings of the key-value family of
    /// design decision D18, so the search times that family: a key-value function of the
    /// catalog answers a row of candidates at every feature set it stands at, which is what
    /// the timing program assembles and times.
    #[test]
    fn a_key_value_function_yields_candidates() {
        let function = crate::fixtures::key_values()
            .iter()
            .find(|function| function.symbol == "sortnet_kv_i32_u32_32_asc")
            .expect("the family holds the key-value function of 32 keys of i32 and values of u32");
        assert!(
            timed_family(function.family()),
            "the search leaves out the family of {}, which a drop-in sorter calls",
            function.symbol
        );
        let built = builds(
            std::slice::from_ref(function),
            function.feature_sets().len(),
        );
        let rows = candidate_rows(std::slice::from_ref(function), built.as_slice());
        assert!(
            !rows.is_empty(),
            "the search hands no candidate of {} to the timing program",
            function.symbol
        );
        assert!(
            rows.iter().all(|(_, _, form)| *form == Form::Aligned),
            "{}: the aligned form is the one that every feature set of the family writes",
            function.symbol
        );
        let timed: Vec<&str> = rows
            .iter()
            .map(|(_, build, _)| build.feature_set.name)
            .collect();
        for feature_set in function.feature_sets() {
            assert!(
                timed.contains(&feature_set.name),
                "{}: the search times no candidate at the {} feature set",
                function.symbol,
                feature_set.name,
            );
        }
    }
}
