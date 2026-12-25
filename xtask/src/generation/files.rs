//! The files a run of `cargo xtask gen` writes (design decision D7).
//!
//! One listing of one function at one CPU feature set is four files: the stage-1 MLIR,
//! the LLVM dialect, the LLVM IR and the assembly, each opening with the banner that
//! tells a reader that `cargo xtask gen` owns the text. Beside the four files, a run
//! writes the files that name the whole catalog: the Rust bindings of the listings, the
//! instruction counts, the table of the choices among candidates, the candidate
//! listings that `cargo xtask search` fills, and the tables that `README.md` shows.
//!
//! Every path under `generated/` that a run did not write is stale, and only a run that
//! covers every function of the catalog may remove one (design decisions D7 and D16).
//! A file whose bytes already stand where the bytes belong keeps the time stamp, so
//! the crate that reads the file is built again only when the text of the file really
//! changed.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::catalog::{Form, Order};
use crate::release::Scope;
use crate::{
    bindings, build_script, catalog, counts, dynamic, files, listing, select, threads, trips,
};

use crate::generation::{
    Built, FEATURE_SETS, FeatureSet, Listing, StandsIn, Tools, VERSION, calling_row,
    formatted_files, with_own_listings,
};

/// The one folder that holds every generated file.
pub(crate) const GENERATED: &str = "generated";

/// Stages 1, 3 and 4 of D7.
pub(crate) const MLIR_DIR: &str = "generated/mlir";

/// The listings, one folder per CPU feature set.
pub(crate) const ASM_DIR: &str = "generated/asm";

/// The folder of the generated Rust files.
pub(crate) const RUST_DIR: &str = "generated/rust";

/// The version that wrote the generated files, on one line. Every build script
/// that copies a generated file compares that line with the crate version of the
/// build script.
pub(crate) const VERSION_TXT: &str = "generated/rust/version.txt";

const COUNTS_MD: &str = "generated/instruction-counts.md";

/// The candidate networks of each function and the one kept (design decision
/// D22).
const SELECTION_MD: &str = "generated/selection.md";

/// The candidate listings that the timing program of `crates/tools/sortnet-select`
/// assembles, and the list of the listings. `cargo xtask gen` writes the two files
/// empty; a run of `cargo xtask search` fills the two files with the candidates the
/// run times (design decision D22).
pub(crate) const CANDIDATES_S: &str = "generated/select/candidates.s";

/// The Rust list of the candidates whose listings [`CANDIDATES_S`] holds, which
/// [`crate::search`] writes beside that file around a run that times, and empties
/// again (design decision D22).
pub(crate) const CANDIDATES_RS: &str = "generated/select/candidates.rs";

/// `version_file` returns the text of [`VERSION_TXT`]: the version of the run on
/// one line and nothing else. A build script that copies a generated file reads
/// that line and compares the line with the crate version of the build script, so
/// the rule that turns a version into the tag of a symbol name stays here alone,
/// and the build script compares a string instead of working the tag out again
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
/// `feature_set`: the symbol with the name of the feature set after the symbol, such
/// as `sortnet_sort_u32_16_asc_avx512`. A symbol that already ends with the name of
/// the feature set keeps the name once. The symbol of a top-k function names the
/// feature set where the function sits, because the family exists at the one feature
/// set whose instructions compare the values (design decision D24), and a name has no
/// reason to say the feature set twice.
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
/// and minor numbers below 1.0.0, and all three below 0.1.0.
pub(crate) fn compatible_version(version: &str) -> String {
    let parts: Vec<&str> = version.split(['.', '-', '+']).take(3).collect();
    let kept = match parts.as_slice() {
        ["0", "0", _] => 3,
        ["0", ..] => 2,
        _ => 1,
    };
    parts[..kept.min(parts.len())].join("_")
}

/// One generated file: the path of the file relative to the repository root, and the
/// text of the file.
#[derive(Clone)]
pub(crate) struct Output {
    pub(crate) path: PathBuf,
    pub(crate) text: String,
}

impl Output {
    /// `made_from` returns the file `path` with the text `body` under the banner that names
    /// `source`, which the file was made from.
    pub(crate) fn made_from(
        path: impl Into<PathBuf>,
        comment: Comment,
        source: &str,
        body: &str,
    ) -> Output {
        Output {
            path: path.into(),
            text: banner(comment, Some(Origin::MadeFrom(source))) + body,
        }
    }
}

/// `write_outputs` writes the files of `made` that the lowering did not write, and
/// names every file of `made` when `verbose`. With `full`, `write_outputs` also
/// deletes the generated files that are not among the files of `made`. A quiet run
/// names nothing: the run writes the files and says no word about the files.
pub(crate) fn write_outputs(
    root: &Path,
    made: &Made,
    full: bool,
    verbose: bool,
    quiet: bool,
) -> Result<(), String> {
    let outputs = made.outputs.as_slice();
    // The folders are made here, one time each, before the threads start: two
    // threads that ask for the same folder at once race the creation of the folder.
    for dir in folders_of(outputs) {
        let path = root.join(dir);
        crate::files::make_dir(&path)?;
    }
    let written = threads::in_order(threads::at_most(WRITERS), outputs.len(), |at| {
        write_one(root, &outputs[at])
    });
    // The run reports the failure of the earliest file and counts the rest.
    let mut failures = written.into_iter().filter_map(Result::err);
    let first = failures.next();
    let more = failures.count();
    if let Some(error) = first {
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
    // A filtered run writes only part of the catalog, so a file the run left out is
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

/// The threads the run compares and writes the files on. The step waits for the
/// file system, so the step runs on as many threads as the machine has cores, up to
/// the count of [`WRITERS`].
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

/// `write_one` writes the text of `output` to the place of the file under `root`. A
/// file that already holds the bytes of the file is left alone, so the file keeps the
/// time stamp that tells cargo whether the crate that reads the file has to be built
/// again. The length decides before the bytes are read, and the bytes are read as the
/// bytes stand, because a text that differs in length cannot be the text the run holds.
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

/// `rust_file` returns the path of the generated Rust file `name` beside the text of the file.
fn rust_file((name, text): (&'static str, String)) -> (PathBuf, String) {
    (Path::new(RUST_DIR).join(format!("{name}.rs")), text)
}

/// `crate_files` returns the generated Rust files that the sort crates compile, before
/// rustfmt: the bindings of each feature set of `feature_sets`, the two dispatchers of the
/// drop-in sort with the two element lists, and the sizes of the padded drop-in sorts. The
/// module [`crate::bindings`] describes each file. The files declare the listings that `scope`
/// holds, so a package declares exactly the listings that the package carries (design decision
/// D25).
pub(crate) fn crate_files(
    functions: &[catalog::Function],
    feature_sets: impl Iterator<Item = &'static FeatureSet>,
    scope: Scope,
) -> Vec<(PathBuf, String)> {
    let plan = scope.plan();
    feature_sets
        .map(|set| (set.name, bindings::feature_set_rs(functions, set, scope)))
        .chain([
            ("dispatch", bindings::dispatch_rs(functions, plan)),
            ("dispatch_stub", bindings::dispatch_stub_rs(functions)),
            ("kv_dispatch", bindings::kv_dispatch_rs(functions)),
            ("kv_dispatch_stub", bindings::kv_dispatch_stub_rs()),
            ("padded_sorts", bindings::padded_sorts_rs(functions)),
        ])
        .map(rust_file)
        .collect()
}

/// `aggregate` makes the generated files that describe every function: the Rust bindings, the
/// instruction counts, the table of the choices among candidates, and the empty candidate
/// listings, which a run of `cargo xtask search` fills. `lowered` holds what
/// [`crate::generation::emit`] made of every function, in the order of `functions`. The files
/// name the whole catalog, so `aggregate` makes the files only when `full` and returns the
/// files of the functions alone otherwise.
pub(crate) fn aggregate(
    root: &Path,
    tools: &Tools<'_>,
    functions: &[catalog::Function],
    lowered: impl Iterator<Item = Lowered>,
    full: bool,
) -> Result<Made, String> {
    let mut all = Lowered::default();
    let mut kv_networks: BTreeMap<(String, &'static str), String> = BTreeMap::new();
    for (function, lowered) in functions.iter().zip(lowered) {
        if function.family() == catalog::Kind::KeyValue
            || function.family() == catalog::Kind::TopKKeyValue
        {
            // The execution checks of both families rebuild the network to carry a value beside
            // every key, so the list names the network each kept listing applies. A function of the
            // key-value family stands at several feature sets, and the model of each feature set
            // picks a candidate of the feature set, so the network travels with the feature set
            // that kept the network (design decisions D18 and D22).
            for (feature_set, network) in function.feature_sets().iter().zip(&lowered.networks) {
                kv_networks.insert((function.symbol.clone(), feature_set.name), network.clone());
            }
        }
        all.outputs.extend(lowered.outputs);
        all.written.extend(lowered.written);
        all.counts.extend(lowered.counts);
        all.trips.extend(lowered.trips);
        all.choices.extend(lowered.choices);
        all.stale += lowered.stale;
    }
    let (mut outputs, written, stale) = (all.outputs, all.written, all.stale);
    // The name of every listing file is the name of one listing of the catalog, which
    // [`catalog::listing_map`] holds by that name. A file that no listing answers to
    // means that a second route worded the name of the file, and the run says so with
    // the file.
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
    // The table of the run, whose cycles column is what the picker of the drop-in
    // sort compares when the picker chooses the size a slice goes to (design decision
    // D21).
    let counts_table = counts::table(&all.counts);
    let modelled =
        counts::ModelledCycles::of_table(&counts_table, bindings::drop_in_feature_set().title);
    // The answer of the picker, read once from the costs of the run and passed to the dispatcher
    // that calls a size and to the release rule that keeps the listing of the size, so the two
    // cannot drift apart (design decisions D21 and D25).
    let plan = bindings::DropInPlan::of(functions, &modelled)?;
    // The masked listing of a plain sort of a size the plan leaves out stands behind no length of
    // no caller, so the run writes none of the files of the listing and [`stale_files`] removes
    // what an earlier run left behind. The run lowered and priced every listing above: the modelled
    // cycles of the listings are what the picker compared, and the row of the table keeps the
    // cycles (design decision D25).
    outputs.retain(|output| !uncalled_masked_sort(&output.path, &listings, &plan));
    // The bindings name the listing each call runs, which is the answer of the run
    // about the files the run wrote, and a function carries the answer (design
    // decision D23). The catalog stays borrowed by the timing rows that
    // `cargo xtask search` hands the timing program, so the answer goes on a copy of
    // the catalog that the bindings of the listings walk.
    let dir = Path::new(ASM_DIR).join(calling_row().name);
    let of_caller: Vec<PathBuf> = outputs
        .iter()
        .map(|output| output.path.clone())
        .filter(|path| path.starts_with(&dir))
        .collect();
    let listed = with_own_listings(functions, &of_caller);
    let topk = |name, order| (name, bindings::topk_list(functions, name, order));
    let topk_form = |name, form| (name, bindings::topk_form_list(functions, name, form));
    let kv = |name, float| (name, bindings::kv_list(&listed, &kv_networks, name, float));
    let topk_kv = |name, order| {
        let list = bindings::topk_kv_list(functions, &kv_networks, name, order);
        (name, list)
    };
    let lists = [
        ("sort_functions", bindings::sort_functions_rs(functions)),
        ("multi_functions", bindings::multi_functions_rs(functions)),
        (
            "drop_in_functions",
            bindings::drop_in_functions_rs(functions),
        ),
        topk("topk_functions", Order::Ascending),
        topk("topk_smallest_functions", Order::Descending),
        topk_form("topk_pointer_functions", Form::Pointer),
        topk_form("topk_multi_functions", Form::Multi),
        kv("kv_functions", false),
        kv("kv_float_functions", true),
        ("kvs_functions", bindings::kvs_functions_rs(functions)),
        (
            "kv_form_functions",
            bindings::kv_form_functions_rs(functions),
        ),
        topk_kv("topk_kv_functions", Order::Ascending),
        topk_kv("topk_kv_smallest_functions", Order::Descending),
        ("merge_functions", bindings::merge_functions_rs(functions)),
        (
            "drop_in_calls",
            bindings::drop_in_calls_rs(functions, &plan),
        ),
        ("feature_set_names", bindings::feature_set_names_rs()),
        ("offer_table", bindings::offer_table_rs()),
    ];
    let mut rust_files = crate_files(&listed, FEATURE_SETS.iter(), Scope::All(&plan));
    rust_files.extend(lists.map(rust_file));
    // The build script of each feature set crate is one program written from the row
    // of the crate. The package carries the build script of `sortnet-mlir` beside the
    // sources of the package.
    rust_files.extend(build_script::scripts());
    outputs.extend(formatted_files(root, tools.cache, &rust_files)?);
    // A run of `gen` times nothing, so the run hands the timing program the empty list
    // of candidates. `cargo xtask search` writes the candidates that the search times to
    // the two paths, and the next run of `gen` empties the two files again.
    let (candidate_listings, candidate_list) = dynamic::files(&[]);
    let texts = [
        // The stamp of the run, which every build script that copies a generated file
        // compares with the crate version of the build script. The stamp holds no
        // Rust, so the stamp joins the files after the pass that formats the files.
        (VERSION_TXT, version_file()),
        (COUNTS_MD, counts_table),
        (SELECTION_MD, select::table(&all.choices)),
        (CANDIDATES_S, candidate_listings),
        (CANDIDATES_RS, candidate_list),
        // The memory trips of the plain ascending sorts beside the trips of the listings
        // that the order pass of design decision D5 left alone.
        (trips::MEMORY_TRIPS_MD, trips::table(&all.trips)),
    ];
    outputs.extend(texts.map(|(path, text)| Output {
        path: path.into(),
        text,
    }));
    Ok(Made {
        outputs,
        written,
        stale,
    })
}

/// `modelled_cycles_of_last_run` returns the cycles of the run that wrote the
/// listings in `generated/`, which the package of the listings reads so that the
/// dispatchers of the package choose the same sizes as the dispatchers of the run
/// (design decision D21).
pub(crate) fn modelled_cycles_of_last_run() -> Result<counts::ModelledCycles, String> {
    let path = crate::repository_root().join(COUNTS_MD);
    let table = crate::files::read_file(&path)?;
    Ok(counts::ModelledCycles::of_table(
        &table,
        bindings::drop_in_feature_set().title,
    ))
}

/// The generated files, the instruction counts and the choices among candidate networks of one
/// function, and how many of the timed winners of the function no longer match a candidate. A run
/// that times the candidates of every function keeps none of the files and holds the default of
/// every field.
#[derive(Default)]
pub(crate) struct Lowered {
    pub(crate) outputs: Vec<Output>,
    /// The files of the function that [`write_stages`] wrote already.
    pub(crate) written: Vec<PathBuf>,
    pub(crate) counts: Vec<counts::Counts>,
    /// The kept network of each [`crate::generation::FeatureSetBuild`] of the function,
    /// in the order of the builds, in the one-line form [`catalog::Variant::spec`] writes.
    /// Only the list of the key-value family reads the networks, to carry a value beside
    /// every key of the same network (design decision D18).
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
    /// A comment that runs to the end of the line of the comment and opens with
    /// `marker`, as the assembly of each family, MLIR, LLVM IR and Rust write the
    /// comment.
    Line(&'static str),
    /// The comment of HTML, which the markdown tables of the run carry.
    Html,
}

impl Comment {
    /// `marker` is the text that opens the comment, which the reader of a listing
    /// needs too: the marker is what tells a comment from an instruction.
    pub(crate) fn marker(self) -> &'static str {
        match self {
            Comment::Line(marker) => marker,
            Comment::Html => "<!--",
        }
    }

    /// `closing` is the text that closes the comment on the line that opened the
    /// comment, and nothing for a comment that ends with the line of the comment.
    fn closing(self) -> &'static str {
        match self {
            Comment::Line(_) => "",
            Comment::Html => " -->",
        }
    }
}

/// What the banner line of a generated file names about the text of the file.
pub(crate) enum Origin<'a> {
    /// The file or folder the text was made from.
    MadeFrom(&'a str),
    /// The package the file is written for, which the build script of the package
    /// reads.
    WrittenFor(&'a str),
}

/// The comment style of the banner of a listing. The banner takes the marker `#` at every CPU
/// family, while `llc` writes the comments of the code with the marker of the family
/// ([`crate::generation::Arch::comment`]).
const ASM_BANNER: Comment = Comment::Line("#");

/// `banner` returns the line that opens a generated file and says where the file
/// comes from, so that nobody edits by hand a file that `cargo xtask gen` owns
/// (`docs/code-style.md` section 3). `comment` is the comment style of the file's
/// language, and `origin` names what the file was generated from, or `None`
/// where the file has no single source that the name of the file does not already
/// tell.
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
/// the network the listing was built from. A family names the file behind the
/// network, or the construction that built the network where no file of `data/`
/// stands behind the network. The top-k family of design decision D24 that answers
/// with the kept values alone names the construction instead, because the comment of
/// the listing names the network that way, and the caller of a top-k listing reads
/// nothing of the network but the values that the construction keeps.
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
/// of the listing. The name of every file and the symbol the listing defines come from
/// the listing (design decision D25). The listing opens at the start that `align`
/// asks for, which is the start that the winner of design decision D22 was fastest at.
/// With `ship` false the run writes no file of the listing: the counts of the listing
/// keep the row of the listing, marked with the listing that stands in, because the
/// bindings of the feature set call the NEON listing (design decision D23).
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
    let stage1_path = format!("{MLIR_DIR}/{file}.sortnet.mlir");
    // The name the listing carries is the one that renames: a listing borrowed from
    // another feature set (design decision D27) carries the name of the other feature
    // set. A candidate the tests hand over names no function, and then the symbol is
    // the name the `llc` output of the candidate would have carried.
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
    let mlir = Comment::Line("//");
    let network = made_from(listing, built.variant);
    let files = vec![
        Output::made_from(&stage1_path, mlir, &network, &built.stage1),
        Output::made_from(
            format!("{MLIR_DIR}/{file}.llvm.mlir"),
            mlir,
            &stage1_path,
            &kept.code.llvm_mlir,
        ),
        Output::made_from(
            format!("{MLIR_DIR}/{file}.ll"),
            Comment::Line(";"),
            &stage1_path,
            &kept.code.ll,
        ),
        Output::made_from(
            format!("{ASM_DIR}/{}/{file}.s", feature_set.name),
            ASM_BANNER,
            &stage1_path,
            &asm,
        ),
    ];
    (files, row)
}

/// `stale_files` returns the files under `generated/` that `gen` does not
/// make, relative to `root`.
fn stale_files(root: &Path, made: &Made) -> Result<Vec<PathBuf>, String> {
    let made: std::collections::BTreeSet<&Path> = made.paths().collect();
    let folder = root.join(GENERATED);
    if !folder.is_dir() {
        return Ok(Vec::new());
    }
    Ok(files::names_below(&folder)?
        .into_iter()
        .map(|name| Path::new(GENERATED).join(name))
        .filter(|path| !made.contains(path.as_path()))
        .collect())
}

/// `uncalled_masked_sort` tells whether `path` is one of the files of the masked listing of
/// a plain sort of a size no arm of a drop-in dispatcher calls. The listings of an
/// uncalled size are the only files that [`bindings::DropInPlan::writes`] leaves out
/// of a run (design decisions D21 and D25).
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
/// `path` is one of the four files of the listing, and `None` when `path` names no
/// listing (design decision D7). The files of a listing share the name of the listing
/// and differ in the suffix of the file.
fn listing_stem(path: &Path) -> Option<&str> {
    let name = path.file_name()?.to_str()?;
    [".s", ".sortnet.mlir", ".llvm.mlir", ".ll"]
        .into_iter()
        .find_map(|suffix| name.strip_suffix(suffix))
}
