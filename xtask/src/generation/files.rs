//! The files a run of `cargo xtask gen` writes (design decision D7).
//!
//! One listing of one function at one CPU feature set is four files: the stage-1 MLIR,
//! the LLVM dialect, the LLVM IR and the assembly, each opening with the banner that
//! tells a reader that `cargo xtask gen` owns the text. Beside them a run writes the
//! files that name the whole catalog: the Rust bindings of the listings, the
//! instruction counts, the table of the choices among candidates, the candidate
//! listings that `cargo xtask search` fills, and the tables that `README.md` shows.
//!
//! Every path under `generated/` that a run did not write is stale, and only a run that
//! covers every function of the catalog may remove one (design decisions D7 and D16).
//! A file whose bytes already stand where they belong keeps its time stamp, so the
//! crate that reads it is built again only when its text really changed.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::release::Scope;
use crate::{bindings, build_script, catalog, counts, dynamic, listing, select, trips};

use crate::generation::{
    Built, FeatureSet, Listing, Rustfmt, StandsIn, Tools, VERSION, calling_row, with_own_listings,
    workers,
};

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

/// One entry per element type and size of the drop-in sort of a CPU feature set without a
/// masked move, included by `crates/sort-functions/sortnet-mlir/src/padded.rs` (design
/// decision D21).
const PADDED_SORTS_RS: &str = "generated/rust/padded_sorts.rs";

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
/// assembles, and the list of them. `cargo xtask gen` writes the two empty; a run of
/// `cargo xtask search` fills them with the candidates it times (design decision
/// D22).
pub(crate) const CANDIDATES_S: &str = "generated/select/candidates.s";

/// The Rust list of the candidates whose listings [`CANDIDATES_S`] holds, which
/// [`crate::search`] writes beside that file around a run that times, and empties
/// again (design decision D22).
pub(crate) const CANDIDATES_RS: &str = "generated/select/candidates.rs";

/// `feature_set_bindings_rs` returns the path of the bindings file of one CPU feature set:
/// the declarations of its listings and the methods of its token, which the crate
/// of that feature set copies with its build script (design decision D20).
fn feature_set_bindings_rs(feature_set: &FeatureSet) -> PathBuf {
    Path::new(RUST_DIR).join(format!("{}.rs", feature_set.name))
}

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
pub(crate) fn compatible_version(version: &str) -> String {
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

/// `write_outputs` writes the files of `made` that the lowering did not write, and names
/// every file of `made` when `verbose`. With
/// `full` it also deletes the generated files that are not among them. A quiet
/// run names nothing: it writes the files and says no word about them.
pub(crate) fn write_outputs(
    root: &Path,
    made: &Made,
    full: bool,
    verbose: bool,
    quiet: bool,
) -> Result<(), String> {
    let outputs = made.outputs.as_slice();
    // The folders are made here, one time each, before the threads start: two
    // threads that ask for the same folder at once race its creation.
    for dir in folders_of(outputs) {
        let path = root.join(dir);
        crate::files::make_dir(&path)?;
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
    // The threads finish the files in no order, so the run reports the failure of
    // the earliest file of `outputs` whichever thread met it, and counts the rest.
    let more = failures.len().saturating_sub(1);
    if let Some((_, error)) = failures.into_iter().min_by_key(|(at, _)| *at) {
        return Err(match more {
            0 => error,
            more => format!("{error}\n{more} more files failed to write."),
        });
    }
    if verbose {
        for path in made.paths() {
            println!("{}", crate::shown(path));
        }
    }
    // A filtered run writes only part of the catalog, so a file it left out is
    // not stale. Only a run that covers every function may prune.
    if full {
        for stale in stale_files(root, made)? {
            crate::files::remove_file(&root.join(&stale))?;
            if !quiet {
                println!("deleted {}", crate::shown(&stale));
            }
        }
    }
    if quiet {
        return Ok(());
    }
    if full {
        println!("wrote {} files to {GENERATED}/", made.paths().count());
    } else {
        println!(
            "wrote {} files to {GENERATED}/ for the matched functions; a run without --filter \
             also refreshes the aggregate files and prunes stale ones",
            made.paths().count()
        );
    }
    Ok(())
}

/// The threads the run compares and writes its files on. The step waits for the
/// file system, so it runs on as many threads as the machine has cores, up to this
/// count.
const WRITERS: usize = 16;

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
    crate::files::write_file(text, &path)
}

/// The generated files of one run, and how many timed winners no longer
/// match their candidates.
pub(crate) struct Made {
    pub(crate) outputs: Vec<Output>,
    /// The files that [`write_stages`] wrote during the lowering.
    pub(crate) written: Vec<PathBuf>,
    pub(crate) stale: usize,
}

impl Made {
    /// `paths` returns the path of every file of the run.
    fn paths(&self) -> impl Iterator<Item = &Path> {
        let outputs = self.outputs.iter().map(|output| output.path.as_path());
        outputs.chain(self.written.iter().map(PathBuf::as_path))
    }
}

/// `write_stages` writes the stage files of `function`, the files of `lowered` below
/// [`MLIR_DIR`], and keeps only the paths of the files. The stage files hold most of the
/// bytes of a run and no later step reads the text of one, so a run that writes the files
/// on the thread of the lowering never holds the texts of the whole catalog. The stage
/// files of a masked listing stay in `lowered`, because [`aggregate`] decides which of the
/// masked listings the run writes ([`uncalled_masked_sort`]).
pub(crate) fn write_stages(
    root: &Path,
    function: &catalog::Function,
    mut lowered: Lowered,
) -> Result<Lowered, String> {
    let masked = catalog::ListingId::of_function(
        function,
        catalog::Form::Pointer,
        bindings::drop_in_feature_set(),
    )
    .map(|listing| listing.stem());
    let (stages, outputs): (Vec<Output>, Vec<Output>) =
        lowered.outputs.into_iter().partition(|output| {
            output.path.starts_with(MLIR_DIR) && listing_stem(&output.path) != masked.as_deref()
        });
    lowered.outputs = outputs;
    for stage in stages {
        write_one(root, &stage)?;
        lowered.written.push(stage.path);
    }
    Ok(lowered)
}

/// `aggregate` makes the generated files that describe every function: the Rust
/// bindings, the instruction counts, the table of the choices among candidates, and
/// the empty candidate listings that the timing program of `cargo xtask search` fills
/// when it times. `lowered` holds what [`emit`] made of every function, in the order
/// of `functions`. These files name the whole catalog, so `aggregate` makes them only
/// when `full` and returns the files of the functions alone otherwise.
pub(crate) fn aggregate(
    root: &Path,
    tools: &Tools<'_>,
    functions: &[catalog::Function],
    lowered: impl Iterator<Item = Lowered>,
    full: bool,
) -> Result<Made, String> {
    let mut outputs = Vec::new();
    let mut written = Vec::new();
    let mut counts = Vec::new();
    let mut trip_rows = Vec::new();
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
        written.extend(lowered.written);
        counts.extend(lowered.counts);
        trip_rows.extend(lowered.trips);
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
        return Ok(Made {
            outputs,
            written,
            stale,
        });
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
    // The catalog itself stays borrowed by the timing rows that `cargo xtask search`
    // hands the timing program, so the answer goes on a copy of it that the bindings
    // of the listings walk.
    let written: Vec<PathBuf> = calling_row().map_or(Vec::new(), |caller| {
        let dir = Path::new(ASM_DIR).join(caller.name);
        outputs
            .iter()
            .filter(|output| output.path.starts_with(&dir))
            .map(|output| output.path.clone())
            .collect()
    });
    let listed = with_own_listings(functions, &written);
    let scope = Scope::All(&plan);
    let dispatch = bindings::dispatch_rs(functions, scope);
    let mut rust_files: Vec<(PathBuf, String)> = bindings::bound_feature_sets()
        .map(|feature_set| {
            (
                feature_set_bindings_rs(feature_set),
                bindings::feature_set_rs(&listed, feature_set, scope),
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
                    bindings::dispatch_stub_rs(functions, scope),
                ),
                (PADDED_SORTS_RS, bindings::padded_sorts_rs(functions)),
                (
                    DROP_IN_CALLS_RS,
                    bindings::drop_in_calls_rs(functions, &plan),
                ),
                (KV_DISPATCH_RS, bindings::kv_dispatch_rs(functions, scope)),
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
    // A run of `gen` times nothing, so it hands the timing program the empty list of
    // candidates. `cargo xtask search` writes the list of the candidates it times
    // beside these two paths, and the next run of `gen` empties them again.
    let (candidate_listings, candidate_list) = dynamic::files(&[]);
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
    // The memory trips of the plain ascending sorts beside the trips of the listings
    // that the order pass of design decision D5 left alone.
    outputs.push(Output {
        path: PathBuf::from(trips::MEMORY_TRIPS_MD),
        text: trips::table(&trip_rows),
    });
    Ok(Made {
        outputs,
        written,
        stale,
    })
}

/// `modelled_cycles_of_last_run` returns the cycles of the run that wrote the
/// listings in `generated/`, which the package of those listings reads so that its
/// dispatchers choose the same sizes as the dispatchers of that run
/// (design decision D21).
pub(crate) fn modelled_cycles_of_last_run() -> Result<counts::ModelledCycles, String> {
    let path = crate::repository_root().join(COUNTS_MD);
    let table = crate::files::read_file(&path)?;
    Ok(counts::ModelledCycles::of_table(
        &table,
        bindings::drop_in_feature_set().title,
    ))
}

/// The generated files, the instruction counts and the choices among
/// candidate networks of one function, and how many of its timed winners no
/// longer match their candidates. A run that times the candidates of every function
/// keeps none of these files and holds the default of them.
#[derive(Default)]
pub(crate) struct Lowered {
    pub(crate) outputs: Vec<Output>,
    /// The files of the function that [`write_stages`] wrote already.
    pub(crate) written: Vec<PathBuf>,
    pub(crate) counts: Vec<counts::Counts>,
    /// The kept network of each [`FeatureSetBuild`] of the function, in the order
    /// of those, in the one-line form [`catalog::Variant::spec`] writes. Only the
    /// list of the key-value family reads them, to carry a value beside every key
    /// of the same network (design decision D18).
    pub(crate) networks: Vec<String>,
    /// The memory trips of the plain ascending aligned sorts of the run, which
    /// [`crate::trips`] writes to a table (design decision D5).
    pub(crate) trips: Vec<trips::Row>,
    pub(crate) choices: Vec<select::Choice>,
    pub(crate) stale: usize,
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

/// `form_files` returns the generated files of the listing `kept` of the lowered form
/// `built` of `listing`, every stage of design decision D7, and the instruction counts
/// of that listing. The name of every file and the symbol the listing defines come from
/// the listing itself (design decision D25). The listing opens at the start that `align`
/// asks for, which is the start that the winner of design decision D22 was fastest at.
/// With `ship` false the run writes no file of the listing: its counts keep their row,
/// marked with the listing that stands in for it, because the bindings of that feature
/// set call the NEON listing (design decision D23).
pub(crate) fn form_files(
    listing: &catalog::ListingId,
    name: &str,
    built: &Built,
    kept: &Listing,
    align: listing::Align,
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
    let asm = listing::clean_for(
        &kept.raw,
        from,
        &listing.link_name(),
        feature_set.arch,
        align,
    );
    let mut row = counts::Counts::of(name, feature_set.title, &asm, feature_set.arch);
    if let Some(cycles) = kept.cycles {
        row = row.with_mca_cycles(cycles);
    }
    if !ship {
        return (Vec::new(), row.standing_in(StandsIn::Call));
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
                + &kept.code.llvm_mlir,
        },
        Output {
            path: Path::new(MLIR_DIR).join(format!("{file}.ll")),
            text: banner(Comment::Line(";"), Some(Origin::MadeFrom(&stage1_origin)))
                + &kept.code.ll,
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

/// `stale_files` returns the files under `generated/` that `gen` does not
/// make, relative to `root`.
fn stale_files(root: &Path, made: &Made) -> Result<Vec<PathBuf>, String> {
    let made: std::collections::BTreeSet<&Path> = made.paths().collect();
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
