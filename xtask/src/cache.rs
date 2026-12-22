//! Keeps the toolchain results of one run of `cargo xtask gen` for the next one.
//!
//! A run lowers every function of the catalog through `sortnet-opt`,
//! `mlir-translate`, `llc` and `llvm-mca`, and nearly all of that work repeats
//! itself: between two runs the stage 1 text, the flags and the tools usually
//! differ for a handful of functions only. Each result a tool writes is
//! therefore kept under a folder outside the repository, and read back when
//! nothing that decides that result has changed.
//!
//! The folder is a shortcut and never a source. It holds nothing the repository
//! needs, and no entry of it can make a run fail or change what a run writes:
//! an entry that is missing, unreadable, not text, or not the text its own hash
//! promises, reads as no entry at all, and costs one tool call.
//!
//! The entries of a tool lie in a folder named by the stamp of the tool, the
//! hash of the bytes of the tool. A rebuilt tool therefore writes into a new folder, and the
//! first run that touches a tool deletes every other stamp folder of the tool
//! that no run wrote to for [`STALE_AFTER`]. Several worktrees can share one
//! cache, so a stamp folder that a worktree still writes to stays.

use crate::toolchain::{Cuda, Toolchain};
use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// The token that opens the first line of every entry, with the version of the
/// format, so that an entry of an older layout reads as no entry at all.
const ENTRY: &str = "sortnet-gen-cache-v1";

/// The name of the cache folder under the folder of the build folders.
const FOLDER: &str = "gen-cache";

/// How long a stamp folder of a tool stays after the last entry a run wrote into
/// the folder. A stamp folder older than the limit belongs to a tool that no
/// worktree has run for that long.
const STALE_AFTER: Duration = Duration::from_secs(14 * 24 * 60 * 60);

/// The stages a run of the toolchain has, the ones whose result this module
/// keeps. Every stage runs one tool on the text of the stage before it. The four
/// first belong to every run; the GPU stages run where their tool is there,
/// because a machine without a CUDA toolkit still generates every CPU listing.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Stage {
    /// `sortnet-opt` turns the stage 1 into the LLVM dialect.
    Opt,
    /// `mlir-translate` turns the LLVM dialect into LLVM IR.
    Translate,
    /// `llc` turns LLVM IR into a listing.
    Llc,
    /// `llvm-mca` models the cycles that one call of a listing costs.
    Mca,
    /// `sortnet-opt --sortnet-to-gpu` turns the multi stage 1 into a kernel.
    Gpu,
    /// `mlir-opt` turns the `gpu` kernel into NVVM and the LLVM dialect.
    Nvvm,
    /// `ptxas` turns PTX into a cubin and reports what the kernel uses.
    Ptxas,
    /// `cuobjdump` disassembles the cubin back to SASS.
    Sass,
}

/// Whose program a [`Stage`] runs. The answer decides both the tool a route starts
/// and the stamp that keys the entries of the stage, so every stage says whose tool
/// it runs in the one `match` of [`Stage::holder`].
pub(crate) enum Holder {
    /// The `mlir-opt` built with the dialect, whose path only the caller has.
    SortnetOpt,
    /// A tool of the installed LLVM release.
    Toolchain,
    /// A tool of the CUDA toolkit, which a machine that holds none cannot run.
    Cuda,
}

/// Every stage, in the order of the lowering.
const STAGES: [Stage; 8] = [
    Stage::Opt,
    Stage::Translate,
    Stage::Llc,
    Stage::Mca,
    Stage::Gpu,
    Stage::Nvvm,
    Stage::Ptxas,
    Stage::Sass,
];

/// The name of the entries of the formatter of the generated Rust, which is not a
/// [`Stage`]: the formatter reads the Rust the run wrote for itself, not a text of
/// a listing, and the route of a listing has no reason to ask for it. Its entries
/// are kept the same way as those of a stage, under the bytes of the program and
/// the flags that ran it, so it has a folder, a tally and a line of its own.
pub(crate) const FORMATTER: &str = "rustfmt";

/// The stages whose tools every run must be able to see, because every run
/// lowers the CPU listings with them. The cache stays open without the CUDA
/// toolkit: only the stages of the GPU route read as no entry then.
const CORE_STAGES: [Stage; 4] = [Stage::Opt, Stage::Translate, Stage::Llc, Stage::Mca];

impl Stage {
    /// `name` is the name of the stage, in its folder of the cache and in the
    /// line the run prints for it.
    fn name(self) -> &'static str {
        match self {
            Stage::Opt => "opt",
            Stage::Translate => "translate",
            Stage::Llc => "llc",
            Stage::Mca => "mca",
            Stage::Gpu => "gpu",
            Stage::Nvvm => "nvvm",
            Stage::Ptxas => "ptxas",
            Stage::Sass => "sass",
        }
    }

    /// `program` is the name the tool the stage runs goes by on the command line.
    /// [`Stage::holder`] says whose tool that is: the `sortnet-opt` that
    /// [`crate::dialect::build`] built and whose path only the caller has, a tool of
    /// the installed LLVM release, or a tool of the CUDA toolkit that only [`Cuda`]
    /// has.
    pub(crate) fn program(self) -> &'static str {
        match self {
            Stage::Opt | Stage::Gpu => "sortnet-opt",
            Stage::Translate => "mlir-translate",
            Stage::Llc => "llc",
            Stage::Mca => "llvm-mca",
            Stage::Nvvm => "mlir-opt",
            Stage::Ptxas => "ptxas",
            Stage::Sass => "cuobjdump",
        }
    }

    /// `holder` is whose program the stage runs, which is what both the tool a
    /// route starts and the stamp of the stage ask about it.
    pub(crate) fn holder(self) -> Holder {
        match self {
            Stage::Opt | Stage::Gpu => Holder::SortnetOpt,
            Stage::Translate | Stage::Llc | Stage::Mca | Stage::Nvvm => Holder::Toolchain,
            Stage::Ptxas | Stage::Sass => Holder::Cuda,
        }
    }
}

/// What one stage did in a run.
#[derive(Default)]
struct Tally {
    hits: AtomicUsize,
    misses: AtomicUsize,
    /// The entries that were there and could not be trusted.
    damaged: AtomicUsize,
    /// The microseconds the tool of the stage ran, which is the work the cache
    /// did not save.
    micros: AtomicU64,
}

/// What a run of `cargo xtask gen` knows about the tool of one stage: the program
/// it runs, and the hash of its bytes, which is the part of every key of that stage
/// that says what the tool looked like on this machine.
///
/// The hash is read the first time a lowering asks about the stage, by the thread
/// that asks first. Two stages of one program share one hash, and the threads of a
/// run therefore read the bytes of the tools they need in parallel, and never the
/// bytes of a tool that no lowering of the run asks for.
struct Tool {
    /// The program of the stage, or `None` for a tool of a machine that holds none.
    path: Option<PathBuf>,
    /// The hash of the bytes of that program, read once. `None` is a tool the run
    /// cannot read, which keys no entry.
    stamp: OnceLock<Option<String>>,
}

impl Tool {
    /// `at` returns the tool of the program `path`, whose bytes the run has not
    /// read yet.
    fn at(path: PathBuf) -> Tool {
        Tool {
            path: Some(path),
            stamp: OnceLock::new(),
        }
    }

    /// `known` returns the tool of a stamp the run already holds: the tool a test
    /// names for itself, and the tool of a stage whose program this machine does
    /// not hold (`None`).
    fn known(stamp: Option<&str>) -> Tool {
        let read = OnceLock::new();
        read.set(stamp.map(str::to_string))
            .expect("a tool the run already knows is read once");
        Tool {
            path: None,
            stamp: read,
        }
    }

    /// `stamp` returns the hash of the bytes of the program, reading them the first
    /// time it is asked for.
    fn stamp(&self) -> Option<&str> {
        self.stamp
            .get_or_init(|| self.path.as_deref().and_then(stamp))
            .as_deref()
    }

    /// `keyable` tells whether an entry of this stage can be keyed on this tool. A
    /// tool the machine does not hold, or one whose bytes the run could not read,
    /// keys nothing.
    fn keyable(&self) -> bool {
        self.stamp().is_some_and(|stamp| !stamp.is_empty())
    }
}

/// The options of a command that lowers functions through the cached stages.
#[derive(clap::Args, Default)]
pub(crate) struct CacheOptions {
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
}

impl CacheOptions {
    /// `open` returns the cache the options ask for: [`Cache::off`] for `--no-cache`, and
    /// [`Cache::open`] otherwise.
    pub(crate) fn open(
        &self,
        toolchain: &Toolchain,
        sortnet_opt: &Path,
        cuda: Option<&Cuda>,
        rustfmt: Option<&str>,
    ) -> Cache {
        if self.no_cache {
            Cache::off(toolchain, sortnet_opt, cuda)
        } else {
            Cache::open(
                toolchain,
                sortnet_opt,
                cuda,
                rustfmt,
                self.gen_cache.as_deref(),
            )
        }
    }
}

/// The results of the earlier runs that a run of `cargo xtask gen` may reuse.
pub(crate) struct Cache {
    /// The folder of the entries.
    root: PathBuf,
    /// Whether this run reads and writes entries, which a run of `--no-cache` does
    /// not. A run whose tools of the CPU lowering it cannot read keys no entry
    /// either, which [`Cache::folder`] decides where it is asked.
    on: bool,
    /// What each stage's tool looks like on this machine, which is part of every
    /// key of that stage. Two stages of one program share one [`Tool`], so the run
    /// reads the bytes of that program once.
    tools: BTreeMap<Stage, Arc<Tool>>,
    /// What the formatter of the generated Rust is on this machine: its version
    /// line and the configuration file it reads. `None` is a run that cannot
    /// describe the formatter, which holds no entry of it.
    formatter: Option<String>,
    tallies: Vec<Tally>,
    /// What the run did with the entries of the formatter, beside the stages.
    fmt: Tally,
    /// Counts the temporary entry files of the run, so that two threads writing
    /// the same entry never share one file.
    writes: AtomicUsize,
    /// The labels whose stale stamp folders the run has deleted, so that each
    /// label is cleaned once per run.
    pruned: Mutex<BTreeSet<&'static str>>,
}

impl Cache {
    /// `open` returns the cache of a run that caches. The folder is what [`folder`]
    /// makes of the `--gen-cache` option and the dialect build folder, and the key
    /// of a stage holds what [`stamp`] says about that stage's tool, so a rebuilt
    /// `sortnet-opt` rebuilds the entries of its own stage. The bytes
    /// of a tool are read when a lowering first asks about its stage, so a run
    /// reads each program once, on the threads that need it, and reads none of a
    /// tool no lowering of the run asks for. A folder that cannot hold the entries,
    /// or a tool of the CPU stages that cannot be read, leaves the cache off: the
    /// run must not fail over its cache, and must not key an entry on a tool it
    /// cannot see. A run with no CUDA toolkit keeps its cache and holds no entry
    /// for the two stages of the CUDA tools, which [`Cache::get`] and [`Cache::put`]
    /// read as no entry. `rustfmt` is what the run knows about the formatter of its
    /// Rust: the version line it prints for itself and the configuration file it
    /// reads, which is part of every key of an entry of [`FORMATTER`]; a run that
    /// knows nothing about it holds no such entry.
    pub(crate) fn open(
        toolchain: &Toolchain,
        sortnet_opt: &Path,
        cuda: Option<&Cuda>,
        rustfmt: Option<&str>,
        gen_cache: Option<&Path>,
    ) -> Cache {
        Cache::armed(
            folder(gen_cache),
            stamps(toolchain, sortnet_opt, cuda),
            rustfmt.map(str::to_string),
            true,
        )
    }

    /// `formatter_only` returns the cache of a run that asks nothing but the entries of
    /// the formatter of the generated Rust: no lowering of the run reads a stage, so no
    /// tool of one is read either, and the entries of the stages stay unread and unwritten.
    /// See [`Cache::open`] for what `rustfmt` holds.
    pub(crate) fn formatter_only(rustfmt: Option<&str>) -> Cache {
        Cache::armed(
            folder(None),
            BTreeMap::new(),
            rustfmt.map(str::to_string),
            true,
        )
    }

    /// `off` returns the cache of a `--no-cache` run: nothing is read and
    /// nothing is written, so every stage runs its tool. The seconds each tool
    /// ran are still counted, because the run that caches nothing is the one a
    /// cached run is compared with. A run that writes no entry creates no folder
    /// either, and reads no tool.
    pub(crate) fn off(toolchain: &Toolchain, sortnet_opt: &Path, cuda: Option<&Cuda>) -> Cache {
        Cache::armed(
            folder(None),
            stamps(toolchain, sortnet_opt, cuda),
            None,
            false,
        )
    }

    /// `armed` returns a cache over `root` whose keys hold `tools`, what each
    /// stage's tool looks like on this machine, and `formatter`, what the formatter
    /// of the generated Rust looks like on it. `caching` says whether this run
    /// reads and writes entries. A stage with no tool of its own holds one whose
    /// bytes answer nothing, which [`Cache::keyed`] reads as no entry for that
    /// stage. This touches no folder: the entries of a run appear under its first
    /// entry, and a run that caches nothing therefore leaves no folder behind.
    fn armed(
        root: PathBuf,
        tools: BTreeMap<Stage, Arc<Tool>>,
        formatter: Option<String>,
        caching: bool,
    ) -> Cache {
        Cache {
            root,
            on: caching,
            tools,
            formatter,
            tallies: STAGES.iter().map(|_| Tally::default()).collect(),
            fmt: Tally::default(),
            writes: AtomicUsize::new(0),
            pruned: Mutex::new(BTreeSet::new()),
        }
    }

    /// `keyed` tells whether `stage` has a tool this run can key an entry on,
    /// reading the bytes of that tool the first time it is asked. A stage whose
    /// tool the machine does not hold, or whose tool the run could not read, has
    /// none, and no entry of it is ever read or written.
    fn keyed(&self, stage: Stage) -> bool {
        self.tools.get(&stage).is_some_and(|tool| tool.keyable())
    }

    /// `stamp_of` returns what the tool of `stage` looks like on this machine, which
    /// every key of that stage holds. A stage that is [`Cache::keyed`] has a tool
    /// whose bytes the run has read, so this names nothing only for a stage that
    /// keys no entry at all.
    fn stamp_of(&self, stage: Stage) -> &str {
        self.tools
            .get(&stage)
            .and_then(|tool| tool.stamp())
            .unwrap_or("")
    }

    /// `name_of` returns the name of the entry of `stage` for `inputs`, which are
    /// the flags of the stage and the text the tool reads. `None` is a stage this
    /// run holds no entry for, or a run that caches nothing.
    fn name_of(&self, stage: Stage, inputs: &[&str]) -> Option<String> {
        if self.stage_folder().is_none() || !self.keyed(stage) {
            return None;
        }
        Some(key(stage.name(), self.stamp_of(stage), inputs))
    }

    /// `held` returns the text an earlier run kept in the entry `name` of `stage`.
    fn held(&self, stage: Stage, name: &str) -> Option<String> {
        self.read(stage.name(), self.stamp_of(stage), name, self.tally(stage))
    }

    /// `keep` stores `text` in the entry `name` of `stage`. Pass the name
    /// [`Cache::name_of`] made for the very inputs whose answer `text` is.
    fn keep(&self, stage: Stage, name: &str, text: &str) {
        self.write_entry(stage.name(), self.stamp_of(stage), name, text);
    }

    /// `get` returns the text that the tool of `stage` wrote for `inputs`. `None`
    /// means that the run has no entry to trust and has to run the tool.
    pub(crate) fn get(&self, stage: Stage, inputs: &[&str]) -> Option<String> {
        let name = self.name_of(stage, inputs)?;
        self.held(stage, &name)
    }

    /// `formatted` returns the text the formatter of the generated Rust wrote for
    /// `inputs`: the flags it ran with and the text it read. `None` means that the
    /// run has no entry to trust and has to run the formatter.
    pub(crate) fn formatted(&self, inputs: &[&str]) -> Option<String> {
        let name = self.formatter_name(inputs)?;
        self.read(FORMATTER, &self.formatter_stamp(), &name, &self.fmt)
    }

    /// `put_formatted` stores `text` as what the formatter of the generated Rust
    /// writes for `inputs`: the flags it ran with and the text it read.
    pub(crate) fn put_formatted(&self, inputs: &[&str], text: &str) {
        let Some(name) = self.formatter_name(inputs) else {
            return;
        };
        self.write_entry(FORMATTER, &self.formatter_stamp(), &name, text);
    }

    /// `formatter_stamp` returns the name of the stamp folder of the formatter:
    /// the hash of what the run knows about the formatter.
    fn formatter_stamp(&self) -> String {
        digest(self.formatter.as_deref().unwrap_or(""))
    }

    /// `formatter_name` returns the name of the entry of the formatter of the
    /// generated Rust for `inputs`, and `None` for a run that cannot describe the
    /// program it ran.
    fn formatter_name(&self, inputs: &[&str]) -> Option<String> {
        let tool = self.formatter.as_deref().filter(|tool| !tool.is_empty())?;
        self.folder()?;
        Some(key(FORMATTER, tool, inputs))
    }

    /// `put` stores `text` as what the tool of `stage` writes for `inputs`. A
    /// write that fails stays unreported: the run holds the text already, and a
    /// later run misses and runs the tool again.
    pub(crate) fn put(&self, stage: Stage, inputs: &[&str], text: &str) {
        let Some(name) = self.name_of(stage, inputs) else {
            return;
        };
        self.keep(stage, &name, text);
    }

    /// `entries_of` returns the folder of the entries of `label` under the tool
    /// `stamp`. The first call of a run for `label` deletes what [`prune`] finds
    /// stale beside that folder.
    fn entries_of(&self, label: &'static str, stamp: &str) -> Option<PathBuf> {
        let tool_dir = self.folder()?.join(label);
        let first = self
            .pruned
            .lock()
            .map(|mut pruned| pruned.insert(label))
            .unwrap_or(false);
        if first {
            prune(&tool_dir, stamp, STALE_AFTER);
        }
        Some(tool_dir.join(stamp))
    }

    /// `read` returns the text an earlier run kept in the entry `name` among the
    /// entries of `label` under the tool `stamp`, and counts the outcome in
    /// `tally`.
    fn read(&self, label: &'static str, stamp: &str, name: &str, tally: &Tally) -> Option<String> {
        let path = self.entries_of(label, stamp)?.join(format!("{name}.txt"));
        let bytes = match std::fs::read(&path) {
            Ok(bytes) => bytes,
            Err(_) => {
                tally.misses.fetch_add(1, Ordering::Relaxed);
                return None;
            }
        };
        match entry_text(&bytes, name) {
            Some(text) => {
                tally.hits.fetch_add(1, Ordering::Relaxed);
                Some(text)
            }
            None => {
                tally.damaged.fetch_add(1, Ordering::Relaxed);
                tally.misses.fetch_add(1, Ordering::Relaxed);
                None
            }
        }
    }

    /// `write_entry` stores `text` as the entry `name` among the entries of `label`
    /// under the tool `stamp`, in the folder of the entries.
    fn write_entry(&self, label: &'static str, stamp: &str, name: &str, text: &str) {
        let Some(dir) = self.entries_of(label, stamp) else {
            return;
        };
        if std::fs::create_dir_all(&dir).is_err() {
            return;
        }
        let body = format!("{ENTRY} {name} {}\n{text}", digest(text));
        // The entry goes into a file of its own first and is moved into place
        // whole, so a run that stops halfway leaves nothing that reads as an
        // entry. Two threads that lower the same text share one entry name but
        // never one file.
        let temp = dir.join(staged_file(
            name,
            std::process::id(),
            self.writes.fetch_add(1, Ordering::Relaxed),
        ));
        let entry = dir.join(format!("{name}.txt"));
        let staged = std::fs::write(&temp, body).and_then(|()| std::fs::rename(&temp, entry));
        if staged.is_err() {
            let _ = std::fs::remove_file(&temp);
        }
    }

    /// `ran` adds the seconds that one call of the tool of `stage` took. Call it
    /// after the tool ran, so the total says what the run spent on the work the
    /// cache did not save it.
    pub(crate) fn ran(&self, stage: Stage, secs: f64) {
        self.add_secs(self.tally(stage), secs);
    }

    /// `ran_formatted` adds the seconds that one call of the formatter of the
    /// generated Rust took.
    pub(crate) fn ran_formatted(&self, secs: f64) {
        self.add_secs(&self.fmt, secs);
    }

    /// `add_secs` adds the seconds one tool ran to the work `tally` counts.
    fn add_secs(&self, tally: &Tally, secs: f64) {
        let micros = (secs * 1_000_000.0).round().max(0.0) as u64;
        tally.micros.fetch_add(micros, Ordering::Relaxed);
    }

    /// `summary` returns the lines that tell what the cache did in the run: the
    /// entries it read back, the entries it missed, and the seconds its tools
    /// ran. A run of `--no-cache` prints that it cached nothing.
    pub(crate) fn summary(&self) -> String {
        let mut lines = Vec::with_capacity(STAGES.len() + 2);
        match self.stage_folder() {
            Some(folder) => lines.push(format!("cache {}", crate::shown(folder))),
            None => lines.push("cache: off".to_string()),
        }
        let mut counted: Vec<(&str, &Tally)> = STAGES
            .iter()
            .map(|stage| (stage.name(), self.tally(*stage)))
            .collect();
        counted.push((FORMATTER, &self.fmt));
        for (label, tally) in counted {
            let (hits, misses, damaged) = (
                tally.hits.load(Ordering::Relaxed),
                tally.misses.load(Ordering::Relaxed),
                tally.damaged.load(Ordering::Relaxed),
            );
            lines.push(format!(
                "  {:<10} {:>7} hits, {:>7} misses, {:>6} damaged, {:>8.1} s of tools",
                label,
                hits,
                misses,
                damaged,
                tally.micros.load(Ordering::Relaxed) as f64 / 1_000_000.0,
            ));
        }
        lines.join("\n")
    }

    /// `folder` returns the folder of the entries, or `None` for a run that caches
    /// nothing.
    fn folder(&self) -> Option<&Path> {
        self.on.then_some(self.root.as_path())
    }

    /// `stage_folder` returns the folder of the entries for a lowering. A run that cannot
    /// read a tool of the CPU lowering keeps no stage, because no entry may be keyed on a
    /// tool that the run cannot see. The entries of [`FORMATTER`] need none of those tools.
    fn stage_folder(&self) -> Option<&Path> {
        self.folder()
            .filter(|_| CORE_STAGES.iter().all(|stage| self.keyed(*stage)))
    }

    /// `tally` returns what the run did for `stage`.
    fn tally(&self, stage: Stage) -> &Tally {
        &self.tallies[STAGES.iter().position(|&s| s == stage).unwrap_or(0)]
    }
}

/// `cached` returns the text that the tool of `stage` writes for `inputs`: the text
/// an earlier run kept for those very inputs, and the answer of `tool` when the run
/// has no cache or holds no entry to trust. What `tool` spends is counted as the time
/// the cache did not save, and what it answers is kept for the next run. Every route
/// of a run lowers a text with a tool of the toolchain, so these three steps of an
/// entry, read, run and record, live here alone. The name of the entry is hashed from
/// the inputs once: a run that misses writes, under the name it just looked for, the
/// answer it had to make.
pub(crate) fn cached<F>(
    cache: &Cache,
    stage: Stage,
    inputs: &[&str],
    tool: F,
) -> Result<String, String>
where
    F: FnOnce() -> Result<String, String>,
{
    let name = cache.name_of(stage, inputs);
    if let Some(text) = name.as_deref().and_then(|name| cache.held(stage, name)) {
        return Ok(text);
    }
    let began = Instant::now();
    let text = tool()?;
    cache.ran(stage, began.elapsed().as_secs_f64());
    if let Some(name) = &name {
        cache.keep(stage, name, &text);
    }
    Ok(text)
}

/// `cached_many` returns the text that the tool of `stage` writes under `flags` for
/// each text of `texts`, in the order of `texts`. The entry of a text is the entry
/// that [`cached`] reads and writes for one run of the tool over that text, so a text
/// lowered here is a hit for a later single run, and the other way round.
///
/// `tool` gets the places in `texts` of the texts that the run holds no entry for,
/// each distinct text once, and returns one answer per place, in the order of the
/// places. The seconds of that one call count as the time the cache did not save,
/// and every text `tool` answers is kept for the next run. A text that stands twice
/// in `texts` is looked up once and answered once.
pub(crate) fn cached_many<F>(
    cache: &Cache,
    stage: Stage,
    flags: &[&str],
    texts: &[&str],
    tool: F,
) -> Vec<Result<String, String>>
where
    F: FnOnce(&[usize]) -> Vec<Result<String, String>>,
{
    // The place of the first text equal to each text: the place that is looked up.
    let mut seen: BTreeMap<&str, usize> = BTreeMap::new();
    let first: Vec<usize> = texts
        .iter()
        .enumerate()
        .map(|(at, text)| *seen.entry(text).or_insert(at))
        .collect();
    let mut names: Vec<Option<String>> = vec![None; texts.len()];
    let mut answers: Vec<Option<Result<String, String>>> = vec![None; texts.len()];
    let mut missing = Vec::new();
    for (at, text) in texts.iter().enumerate() {
        if first[at] != at {
            continue;
        }
        let inputs: Vec<&str> = flags.iter().copied().chain([*text]).collect();
        names[at] = cache.name_of(stage, &inputs);
        let held = names[at]
            .as_deref()
            .and_then(|name| cache.held(stage, name));
        match held {
            Some(text) => answers[at] = Some(Ok(text)),
            None => missing.push(at),
        }
    }
    if !missing.is_empty() {
        let began = Instant::now();
        let made = tool(&missing);
        assert_eq!(
            made.len(),
            missing.len(),
            "the tool answers every text the cache does not hold"
        );
        cache.ran(stage, began.elapsed().as_secs_f64());
        for (&at, answer) in missing.iter().zip(made) {
            if let (Some(name), Ok(text)) = (&names[at], &answer) {
                cache.keep(stage, name, text);
            }
            answers[at] = Some(answer);
        }
    }
    // A text that stands once keeps the answer without a copy. A later place of an
    // equal text copies the answer of the first place, which stands earlier.
    let mut made: Vec<Result<String, String>> = Vec::with_capacity(texts.len());
    for (at, &from) in first.iter().enumerate() {
        let answer = if from == at {
            answers[at]
                .take()
                .expect("every distinct text has an entry or an answer of the tool")
        } else {
            made[from].clone()
        };
        made.push(answer);
    }
    made
}

/// `key` returns the name of the entry of `label` for `inputs`, where `tool` is
/// what the tool that wrote the entry looks like on this machine: a hash of the
/// label, of the tool, of the flags, and of the text the tool reads. Each of those
/// is a part of its own, and every part names its own length before its bytes, so
/// no two of them can paste into one another, not even one that holds a NUL
/// character. A change to any of them names another entry, which is what makes a
/// stale entry impossible to read back. The bytes are hashed where they stand.
fn key(label: &str, tool: &str, inputs: &[&str]) -> String {
    let mut hash = Hash::new();
    hash.part(label);
    hash.part(tool);
    for part in inputs {
        hash.part(part);
    }
    hash.finish()
}

/// `digest` returns the hash of `text` alone. The header of an entry holds it, so
/// that a run can tell a damaged entry from the answer that entry names.
fn digest(text: &str) -> String {
    let mut hash = Hash::new();
    hash.bytes(text.as_bytes());
    hash.finish()
}

/// `prune` deletes what no run can read any more from `tool_dir`, the folder of
/// the entries of one label: every file of the layout without stamp folders, and
/// every stamp folder other than `keep` that no run wrote to within `older_than`.
/// A link is never followed or deleted, and a failed delete stays unreported,
/// because the cache is a shortcut and never a source.
fn prune(tool_dir: &Path, keep: &str, older_than: Duration) {
    let Ok(found) = std::fs::read_dir(tool_dir) else {
        return;
    };
    for entry in found.filter_map(Result::ok) {
        let Ok(kind) = entry.file_type() else {
            continue;
        };
        if kind.is_file() {
            let _ = std::fs::remove_file(entry.path());
        } else if kind.is_dir() && entry.file_name() != keep {
            let stale = entry
                .metadata()
                .and_then(|meta| meta.modified())
                .ok()
                .and_then(|modified| modified.elapsed().ok())
                .is_some_and(|age| age >= older_than);
            if stale {
                let _ = std::fs::remove_dir_all(entry.path());
            }
        }
    }
}

/// `staged_file` returns the name of the file that holds the entry `name` while a
/// run writes it: file number `n` of the process `pid`.
fn staged_file(name: &str, pid: u32, n: usize) -> String {
    format!("{name}.{pid}.{n}.part")
}

/// The seeds of the hash of the cache. The words of one text are folded in with
/// these in turn, so the same word at two positions of a text is two answers.
const SECRETS: [u64; 4] = [
    0xa076_1d64_78bd_642f,
    0xe703_7ed1_a0b4_28db,
    0x8ebc_6af0_9c88_c6e3,
    0x5899_65cc_7537_4cc3,
];

/// The hash the cache is keyed by: 64 bits built eight bytes at a time, which is
/// what the tools of a run are known by and what the entries of a run are named by.
/// A run hashes the whole text a tool reads for every entry it looks for, so the
/// hash reads a word of the text per round and takes the bytes where they stand:
/// hashing an input never copies it.
struct Hash {
    /// The value built from the bytes read so far.
    acc: u64,
    /// How many words have been folded in, which chooses the seed of the next.
    words: usize,
}

impl Hash {
    /// `new` returns the hash of nothing read yet.
    fn new() -> Hash {
        Hash {
            acc: SECRETS[3],
            words: 0,
        }
    }

    /// `bytes` folds `bytes` into the hash, eight bytes at a time. The last word,
    /// of one to seven bytes, is padded and names its own length, so bytes beside
    /// the end of a text cannot pass for bytes within it. Bytes that have already
    /// been folded in are never read again, and a text of eight bytes costs one
    /// round.
    fn bytes(&mut self, bytes: &[u8]) {
        let (words, last) = bytes.as_chunks::<8>();
        for word in words {
            self.fold(u64::from_le_bytes(*word));
        }
        if !last.is_empty() {
            let mut tail = [0_u8; 8];
            tail[..last.len()].copy_from_slice(last);
            let len = u64::try_from(last.len()).expect("a remainder below eight bytes");
            self.fold(u64::from_le_bytes(tail) ^ len);
        }
    }

    /// `part` folds one part of a key into the hash: the length of `part` first, so
    /// that no two parts can paste into one another, then its bytes where they
    /// stand.
    fn part(&mut self, part: &str) {
        self.fold(u64::try_from(part.len()).unwrap_or(u64::MAX));
        self.bytes(part.as_bytes());
    }

    /// `finish` returns the hash as 16 hexadecimal digits, after an avalanche that
    /// spreads the last word over all of them.
    fn finish(self) -> String {
        let mut acc = self.acc ^ u64::try_from(self.words).unwrap_or(u64::MAX);
        acc ^= acc >> 33;
        acc = acc.wrapping_mul(SECRETS[1]);
        acc ^= acc >> 29;
        acc = acc.wrapping_mul(SECRETS[2]);
        acc ^= acc >> 32;
        format!("{acc:016x}")
    }

    /// `fold` mixes one word into the hash. Both halves of the product of the two
    /// 64-bit values enter the answer, which is what lets a round take eight bytes.
    fn fold(&mut self, word: u64) {
        let secret = SECRETS[self.words % SECRETS.len()];
        self.words += 1;
        let product = u128::from(self.acc ^ secret) * u128::from(word ^ secret.rotate_left(31));
        self.acc = (product as u64) ^ (product >> 64) as u64;
    }
}

/// `folder` returns the folder the entries live in: the one that the `--gen-cache`
/// option names, else the [`FOLDER`] folder beside the dialect build folder of this
/// worktree.
fn folder(gen_cache: Option<&Path>) -> PathBuf {
    folder_in(
        gen_cache,
        &crate::dialect::build_dir(&crate::repository_root()),
    )
}

/// `folder_in` returns the folder the entries live in, given the folder that the
/// `--gen-cache` option names and the dialect build folder `build_dir`. It is the
/// one that `--gen-cache` names, taken as it stands, else the [`FOLDER`] folder
/// beside `build_dir`.
fn folder_in(cache: Option<&Path>, build_dir: &Path) -> PathBuf {
    if let Some(folder) = cache {
        return folder.to_path_buf();
    }
    // The build folder is one folder below the cargo target folder, so the parent of
    // the build folder is the target folder that the entries share with the build.
    build_dir.parent().unwrap_or(build_dir).join(FOLDER)
}

/// `stamps` returns what each stage's tool is on this machine, which is part of
/// every key of that stage. Every [`Holder`] answers for its own stages: the built
/// `sortnet-opt`, the tools of [`Cuda`], which a machine without CUDA has not, or the
/// tools of the installed toolchain. No bytes are read here: a stage is answered with
/// the program it runs, and the hash of that program is taken when a lowering first
/// asks about the stage. Two stages of one program are answered with one [`Tool`], so
/// the bytes of `sortnet-opt`, which the two stages of the dialect share, are read
/// once. The stages of a tool this machine does not hold are answered with a tool that
/// keys no entry.
fn stamps(
    toolchain: &Toolchain,
    sortnet_opt: &Path,
    cuda: Option<&Cuda>,
) -> BTreeMap<Stage, Arc<Tool>> {
    let mut programs: Vec<(PathBuf, Arc<Tool>)> = Vec::new();
    STAGES
        .iter()
        .map(|stage| {
            let tool = match stage.holder() {
                Holder::SortnetOpt => shared(&mut programs, sortnet_opt),
                Holder::Cuda => match cuda {
                    Some(cuda) => shared(&mut programs, &cuda.path(stage.program())),
                    None => Arc::new(Tool::known(None)),
                },
                Holder::Toolchain => shared(&mut programs, &toolchain.path(stage.program())),
            };
            (*stage, tool)
        })
        .collect()
}

/// `shared` returns the tool of the program `path`, and makes it only when no
/// earlier stage asked for that program, so that the stages of one program share
/// one hash of its bytes.
fn shared(programs: &mut Vec<(PathBuf, Arc<Tool>)>, path: &Path) -> Arc<Tool> {
    if let Some((_, tool)) = programs.iter().find(|(made, _)| made == path) {
        return tool.clone();
    }
    let tool = Arc::new(Tool::at(path.to_path_buf()));
    programs.push((path.to_path_buf(), tool.clone()));
    tool
}

/// `stamp` returns what decides the result of a stage about its tool: a hash of
/// the bytes of its file and its length. The bytes decide, not the metadata of
/// the file, because a restore or a copy that keeps the last-write time can put
/// another program of the same length in the place of the tool. A rebuilt tool
/// has other bytes, so a change to a dialect or to the toolchain rebuilds the
/// entries of the stages that use it. A tool that cannot be read has no stamp,
/// which turns the cache off for the run.
fn stamp(program: &Path) -> Option<String> {
    let mut file = std::fs::File::open(program).ok()?;
    // The bytes are hashed a block at a time, in a buffer of the heap: the tools of
    // a run together are hundreds of megabytes, a thread that hashes one of them
    // should not hold a copy of the whole program in its memory while the rest of
    // the run waits, and the block does not belong on a stack either, because a
    // route that stamps a tool can be the main thread of the run.
    let mut hash = Hash::new();
    let mut length = 0_usize;
    let mut block = vec![0_u8; STAMP_BLOCK];
    loop {
        // A read can return fewer bytes than the block holds before the end of the
        // file. The block is filled first, so that the hash of a program never
        // depends on where a read happened to stop.
        let mut filled = 0;
        while filled < block.len() {
            match file.read(&mut block[filled..]) {
                Ok(0) => break,
                Ok(read) => filled += read,
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
                Err(_) => return None,
            }
        }
        if filled == 0 {
            break;
        }
        length += filled;
        hash.bytes(&block[..filled]);
    }
    Some(format!("{}-{length}", hash.finish()))
}

/// The bytes of a tool that [`stamp`] reads at a time. A multiple of eight keeps
/// every block whole, so the hash of a program does not depend on where a block
/// ended.
const STAMP_BLOCK: usize = 1 << 20;

/// `entry_text` returns the tool output an entry holds, or `None` when the entry
/// does not name `key`, or when its bytes are not the text that the hash in the
/// entry promises. A run reads that as no entry, so a damaged entry costs one
/// more run of the tool.
fn entry_text(bytes: &[u8], key: &str) -> Option<String> {
    let text = std::str::from_utf8(bytes).ok()?;
    let (head, body) = text.split_once('\n')?;
    let mut fields = head.split(' ');
    if fields.next() != Some(ENTRY) {
        return None;
    }
    if fields.next() != Some(key) {
        return None;
    }
    if fields.next() != Some(digest(body).as_str()) {
        return None;
    }
    Some(body.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures::temp_folder;

    /// The flags and the input text of the entry every test below writes.
    const INPUTS: [&str; 2] = ["-O3", "define void @sortnet_sort_u32_16_asc() {}"];

    /// The listing that `llc` writes for [`INPUTS`].
    const OUTPUT: &str = "sortnet_sort_u32_16_asc:\n vmovdqa64 (%rcx), %zmm0\n";

    /// The start of the name of the temporary folder of each test below.
    const TEST_FOLDER: &str = "sortnet-gen-cache-test";

    /// `tools_of` returns the stamp of every stage as `tool`, which is what a run
    /// that caches holds about its tools. An empty `tool` is a tool the run could
    /// not read.
    fn tools_of(tool: &str) -> BTreeMap<Stage, Arc<Tool>> {
        STAGES
            .iter()
            .map(|stage| (*stage, Arc::new(Tool::known(Some(tool)))))
            .collect()
    }

    /// `cache_in` returns a cache that reads and writes `folder` and holds every
    /// tool of the run as `tool`, for tests, which need no LLVM to key an entry.
    fn cache_in(folder: &Path, tool: &str) -> Cache {
        Cache::armed(
            folder.to_path_buf(),
            tools_of(tool),
            Some(tool.to_string()),
            true,
        )
    }

    /// `off_in` returns the cache of a run over `folder` that caches nothing, as
    /// [`Cache::off`] builds it, with no tool that needs reading.
    fn off_in(folder: &Path, tool: &str) -> Cache {
        Cache::armed(
            folder.to_path_buf(),
            tools_of(tool),
            Some(tool.to_string()),
            false,
        )
    }

    /// The entry file of `inputs` at `stage`, where [`Cache::put`] wrote it.
    fn entry_of(cache: &Cache, stage: Stage, inputs: &[&str]) -> PathBuf {
        let tool = cache.stamp_of(stage);
        cache
            .folder()
            .expect("the test cache is on")
            .join(stage.name())
            .join(tool)
            .join(format!("{}.txt", key(stage.name(), tool, inputs)))
    }

    /// A rebuilt tool writes into the stamp folder of the new stamp. The first run that
    /// touches the tool deletes the files of the layout without stamp folders and
    /// every other stale stamp folder, and keeps the folder of the run's own tool.
    #[test]
    fn a_run_deletes_the_stale_stamp_folders_of_its_tools() {
        let folder = temp_folder(TEST_FOLDER, "pruned");
        let tool_dir = folder.join(Stage::Llc.name());
        let old_stamp = tool_dir.join("0-50");
        std::fs::create_dir_all(&old_stamp).unwrap();
        std::fs::write(old_stamp.join("x.txt"), "old").unwrap();
        std::fs::write(tool_dir.join("flat.txt"), "old").unwrap();
        prune(&tool_dir, "1-100", Duration::from_secs(3600));
        assert!(
            old_stamp.is_dir(),
            "a stamp folder written within the limit stays"
        );
        assert!(
            !tool_dir.join("flat.txt").exists(),
            "a file of the old layout goes"
        );

        let cache = cache_in(&folder, "1-100");
        cache.put(Stage::Llc, &INPUTS, OUTPUT);
        prune(&tool_dir, "1-100", Duration::ZERO);
        assert!(!old_stamp.exists(), "a stale stamp folder goes");
        assert_eq!(
            cache.get(Stage::Llc, &INPUTS).as_deref(),
            Some(OUTPUT),
            "the stamp folder of the run's own tool stays",
        );
        let _ = std::fs::remove_dir_all(&folder);
    }

    /// `leftovers_of` returns the names that `dir` holds besides its entry files,
    /// which is what a write or a move that failed leaves standing.
    fn leftovers_of(dir: &Path) -> Vec<String> {
        std::fs::read_dir(dir)
            .unwrap()
            .filter_map(|found| found.ok())
            .map(|found| found.file_name().to_string_lossy().into_owned())
            .filter(|name| !name.ends_with(".txt"))
            .collect()
    }

    /// Every fact that decides what a tool writes is part of the name of its
    /// entry, so changing one of them reads as no entry rather than as the old
    /// answer.
    #[test]
    fn an_entry_is_read_back_only_by_the_inputs_that_decided_it() {
        let folder = temp_folder(TEST_FOLDER, "key");
        let cache = cache_in(&folder, "1-100");
        cache.put(Stage::Llc, &INPUTS, OUTPUT);
        assert_eq!(cache.get(Stage::Llc, &INPUTS).as_deref(), Some(OUTPUT));

        let other_flag = ["-O0", INPUTS[1]];
        let other_input = [INPUTS[0], "define void @other() {}"];
        assert_eq!(
            cache.get(Stage::Llc, &other_flag),
            None,
            "the flags changed"
        );
        assert_eq!(
            cache.get(Stage::Llc, &other_input),
            None,
            "the input changed"
        );
        assert_eq!(cache.get(Stage::Mca, &INPUTS), None, "another stage");
        let other_tool = cache_in(&folder, "2-100");
        assert_eq!(
            other_tool.get(Stage::Llc, &INPUTS),
            None,
            "the tool was rebuilt, so its time changed",
        );
        let _ = std::fs::remove_dir_all(&folder);
    }

    /// The bytes of a tool are read when a lowering first asks about its stage, so
    /// the run that lowers the CPU listings never reads the bytes of a tool of the
    /// GPU route, and the run that lowers those kernels does.
    #[test]
    fn a_tool_is_read_only_when_a_lowering_asks_for_its_stage() {
        let folder = temp_folder(TEST_FOLDER, "lazy");
        std::fs::create_dir_all(&folder).expect("the test folder can be made");
        let tool = |name: &str| {
            let path = folder.join(format!("{name}.exe"));
            std::fs::write(&path, b"the bytes of one tool").expect("the tool can be written");
            Arc::new(Tool::at(path))
        };
        let tools: BTreeMap<Stage, Arc<Tool>> = STAGES
            .iter()
            .map(|stage| (*stage, tool(stage.name())))
            .collect();
        let cache = Cache::armed(folder.clone(), tools, Some("1-100".to_string()), true);
        assert_eq!(
            cache.get(Stage::Llc, &INPUTS),
            None,
            "the run holds no entry of the listing yet",
        );
        for stage in CORE_STAGES {
            assert!(
                cache.tools[&stage].stamp.get().is_some(),
                "the lowering of a listing read the bytes of {}",
                stage.name(),
            );
        }
        for stage in [Stage::Gpu, Stage::Nvvm, Stage::Ptxas, Stage::Sass] {
            assert!(
                cache.tools[&stage].stamp.get().is_none(),
                "no lowering of a CPU listing asked for {}",
                stage.name(),
            );
        }
        cache.put(Stage::Llc, &INPUTS, OUTPUT);
        assert_eq!(
            cache.get(Stage::Llc, &INPUTS).as_deref(),
            Some(OUTPUT),
            "the entry the run wrote reads back",
        );
        assert_eq!(
            cache.get(Stage::Gpu, &INPUTS),
            None,
            "the run holds no kernel of this text yet",
        );
        assert!(
            cache.tools[&Stage::Gpu].stamp.get().is_some(),
            "the route that lowered a kernel read the bytes of its tool",
        );
        let _ = std::fs::remove_dir_all(&folder);
    }

    /// One byte of an input names another entry, because the hash of the key reads
    /// every byte of the text the tool reads: no two inputs that differ, however
    /// little, can ask for the same entry.
    #[test]
    fn one_byte_of_an_input_names_another_entry() {
        let text = "define void @sortnet_sort_u32_16_asc() {\n".repeat(64);
        let base = key(Stage::Llc.name(), "1-100", &[text.as_str()]);
        for at in 0..text.len() {
            let mut bytes = text.clone().into_bytes();
            bytes[at] ^= 1;
            let changed = String::from_utf8(bytes).expect("the text stays text");
            assert_ne!(
                key(Stage::Llc.name(), "1-100", &[changed.as_str()]),
                base,
                "one byte at {at} of the text the tool reads",
            );
        }
        assert_ne!(
            key(Stage::Llc.name(), "1-100", &["aaaaaaaa"]),
            key(Stage::Llc.name(), "1-100", &["aaaaaaa"]),
            "a text of eight values and one of seven",
        );
        assert_ne!(
            key(Stage::Llc.name(), "1-100", &["ab", "c"]),
            key(Stage::Llc.name(), "1-100", &["a", "bc"]),
            "the same bytes with the border of two inputs one byte further along",
        );
        assert_ne!(
            key(Stage::Llc.name(), "1-100", &[text.as_str()]),
            key(Stage::Mca.name(), "1-100", &[text.as_str()]),
            "another stage names another entry",
        );
    }

    /// The formatter of the generated Rust is keyed the same way as a stage, and
    /// its entries stand apart from those of every stage: the flags it ran with,
    /// the text it read, and what the program itself is on this machine each decide
    /// another entry, and a run that cannot describe the program holds none.
    #[test]
    fn the_formatted_rust_is_read_back_only_by_the_inputs_that_decided_it() {
        let folder = temp_folder(TEST_FOLDER, "formatter");
        let cache = cache_in(&folder, "1-100");
        let code = ["--edition", "2024", "fn main() {}"];
        let styled = "fn main() {}\n";
        cache.put_formatted(&code, styled);
        assert_eq!(cache.formatted(&code).as_deref(), Some(styled));
        assert_eq!(
            cache.formatted(&["--edition", "2021", code[2]]),
            None,
            "the flags changed"
        );
        assert_eq!(
            cache.formatted(&["--edition", "2024", "fn other() {}"]),
            None,
            "the text changed"
        );
        assert_eq!(
            cache.get(Stage::Llc, &code),
            None,
            "the entry of the formatter is not the entry of a stage",
        );
        cache.put(Stage::Llc, &code, styled);
        assert_eq!(
            cache.get(Stage::Llc, &code).as_deref(),
            Some(styled),
            "the same text and flags at a stage of their own, which the formatter never reads",
        );
        let rebuilt = Cache::armed(
            folder.clone(),
            tools_of("1-100"),
            Some("2-100".to_string()),
            true,
        );
        assert_eq!(
            rebuilt.formatted(&code),
            None,
            "the formatter was rebuilt, so its bytes changed",
        );
        let blind = Cache::armed(folder.clone(), tools_of("1-100"), None, true);
        assert_eq!(
            blind.formatted(&code),
            None,
            "the run knows nothing about the formatter",
        );
        let formatter_alone = Cache::armed(
            folder.clone(),
            BTreeMap::new(),
            Some("1-100".to_string()),
            true,
        );
        assert_eq!(
            formatter_alone.formatted(&code).as_deref(),
            Some(styled),
            "a package run reads no tool of the lowering and still reads the entry",
        );
        let _ = std::fs::remove_dir_all(&folder);
    }

    /// A machine that holds no CUDA toolkit still caches every stage of the CPU
    /// lowering, and holds no entry for the two stages of the CUDA tools: a stage
    /// with no tool reads as no entry and writes none, so the run that generates
    /// the CPU listings on such a machine keeps its speed.
    #[test]
    fn the_gpu_stages_hold_no_entry_where_the_machine_holds_no_cuda() {
        let folder = temp_folder(TEST_FOLDER, "cuda-less");
        let cache = Cache::armed(
            folder.clone(),
            STAGES
                .iter()
                .map(|stage| {
                    let stamp = match stage {
                        Stage::Ptxas | Stage::Sass => None,
                        Stage::Opt
                        | Stage::Translate
                        | Stage::Llc
                        | Stage::Mca
                        | Stage::Gpu
                        | Stage::Nvvm => Some("1-100"),
                    };
                    (*stage, Arc::new(Tool::known(stamp)))
                })
                .collect(),
            Some("1-100".to_string()),
            true,
        );
        cache.put(Stage::Llc, &INPUTS, OUTPUT);
        cache.put(Stage::Ptxas, &INPUTS, OUTPUT);
        cache.put(Stage::Sass, &INPUTS, OUTPUT);
        assert_eq!(
            cache.get(Stage::Llc, &INPUTS).as_deref(),
            Some(OUTPUT),
            "the CPU stages keep their cache without a CUDA toolkit",
        );
        assert_eq!(
            cache.get(Stage::Ptxas, &INPUTS),
            None,
            "the stage of a tool the machine does not hold answers nothing",
        );
        assert_eq!(cache.get(Stage::Sass, &INPUTS), None);
        assert!(
            !folder.join(Stage::Ptxas.name()).exists(),
            "a stage with no tool writes no entry file",
        );
        let _ = std::fs::remove_dir_all(&folder);
    }

    /// An entry that is not the text its own hash promises is a miss and not an
    /// error, because the cache is a shortcut and never a source.
    #[test]
    fn a_damaged_entry_is_a_miss_and_never_an_error() {
        let folder = temp_folder(TEST_FOLDER, "damaged");
        let cache = cache_in(&folder, "1-100");
        cache.put(Stage::Llc, &INPUTS, OUTPUT);
        let entry = entry_of(&cache, Stage::Llc, &INPUTS);
        assert!(entry.is_file(), "the entry the run wrote is there");

        std::fs::write(&entry, "not an entry at all").expect("the entry can be rewritten");
        assert_eq!(cache.get(Stage::Llc, &INPUTS), None, "a line of rubbish");

        cache.put(Stage::Llc, &INPUTS, OUTPUT);
        let bytes = std::fs::read(&entry).expect("the entry was written again");
        std::fs::write(&entry, &bytes[..bytes.len() / 2]).expect("the entry can be cut short");
        assert_eq!(cache.get(Stage::Llc, &INPUTS), None, "an entry cut short");

        std::fs::remove_file(&entry).expect("the entry can be removed");
        assert_eq!(cache.get(Stage::Llc, &INPUTS), None, "no entry at all");

        let tally = cache.tally(Stage::Llc);
        assert_eq!(tally.damaged.load(Ordering::Relaxed), 2);
        assert_eq!(tally.misses.load(Ordering::Relaxed), 3);
        let _ = std::fs::remove_dir_all(&folder);
    }

    /// A run of `--no-cache` neither reads an entry nor leaves one behind, so it
    /// lowers everything through the tools and disturbs nobody's cache.
    #[test]
    fn a_run_that_caches_neither_reads_nor_writes_an_entry() {
        let folder = temp_folder(TEST_FOLDER, "off");
        let cache = cache_in(&folder, "1-100");
        cache.put(Stage::Llc, &INPUTS, OUTPUT);
        let off = off_in(&folder, "1-100");
        assert_eq!(off.get(Stage::Llc, &INPUTS), None);
        off.put(Stage::Llc, &["-O3", "nothing here"], OUTPUT);
        assert_eq!(cache.get(Stage::Llc, &INPUTS).as_deref(), Some(OUTPUT));
        let _ = std::fs::remove_dir_all(&folder);
    }

    /// Two tool files of the same length and the same last-write time are two
    /// tools when their bytes differ: the stamp follows the bytes.
    #[test]
    fn a_tool_is_known_by_its_bytes_not_by_its_length_and_time() {
        let folder = temp_folder(TEST_FOLDER, "stamp");
        std::fs::create_dir_all(&folder).unwrap();
        let (a, b) = (folder.join("a.exe"), folder.join("b.exe"));
        std::fs::write(&a, b"program one").unwrap();
        std::fs::write(&b, b"program two").unwrap();
        let time = std::fs::metadata(&a).unwrap().modified().unwrap();
        std::fs::File::options()
            .write(true)
            .open(&b)
            .unwrap()
            .set_modified(time)
            .unwrap();
        assert_eq!(
            std::fs::metadata(&a).unwrap().len(),
            std::fs::metadata(&b).unwrap().len()
        );
        assert_ne!(stamp(&a), stamp(&b));
        assert_eq!(stamp(&a), stamp(&a));
        assert_eq!(stamp(&folder.join("missing.exe")), None);
        let _ = std::fs::remove_dir_all(&folder);
    }

    /// Only a run that caches owns a folder of entries, so a run that caches
    /// nothing leaves no folder behind where a later run would look for entries,
    /// and neither does a run whose tool it could not read.
    #[test]
    fn a_run_that_caches_nothing_leaves_no_cache_folder_behind() {
        let off_folder = temp_folder(TEST_FOLDER, "no-create");
        let off = off_in(&off_folder, "1-100");
        assert_eq!(off.get(Stage::Llc, &INPUTS), None);
        off.put(Stage::Llc, &INPUTS, OUTPUT);

        let unreadable_folder = temp_folder(TEST_FOLDER, "no-stamp");
        let unreadable_tool = cache_in(&unreadable_folder, "");
        assert_eq!(unreadable_tool.get(Stage::Llc, &INPUTS), None);
        unreadable_tool.put(Stage::Llc, &INPUTS, OUTPUT);

        for folder in [&off_folder, &unreadable_folder] {
            assert!(
                !folder.exists(),
                "a run that caches nothing created {}",
                folder.display()
            );
        }

        let folder = temp_folder(TEST_FOLDER, "create");
        let on = cache_in(&folder, "1-100");
        on.put(Stage::Llc, &INPUTS, OUTPUT);
        assert!(
            on.get(Stage::Llc, &INPUTS).is_some(),
            "a run that caches makes the folder and its entry"
        );
        let _ = std::fs::remove_dir_all(&folder);
    }

    /// An entry whose move into place fails leaves no part file in the entry folder,
    /// where nothing would read it again.
    #[test]
    fn an_entry_that_cannot_be_moved_into_place_leaves_no_part_file() {
        let folder = temp_folder(TEST_FOLDER, "moved");
        let cache = cache_in(&folder, "1-100");
        let dir = folder.join(Stage::Llc.name()).join("1-100");
        std::fs::create_dir_all(&dir).unwrap();
        // A folder standing where the entry file belongs takes the move, so the
        // write of the entry succeeds and its move does not.
        std::fs::create_dir(entry_of(&cache, Stage::Llc, &INPUTS)).unwrap();
        cache.put(Stage::Llc, &INPUTS, OUTPUT);
        let left = leftovers_of(&dir);
        assert!(
            left.is_empty(),
            "{} holds {left:?} besides its entries",
            dir.display(),
        );
        let _ = std::fs::remove_dir_all(&folder);
    }

    /// An entry whose write fails leaves no part file behind either. A link to a
    /// folder is a file that no write can open, so the failed write leaves its own
    /// file in the entry folder unless the run removes it.
    #[cfg(unix)]
    #[test]
    fn an_entry_whose_write_fails_leaves_no_part_file() {
        let folder = temp_folder(TEST_FOLDER, "written");
        let cache = cache_in(&folder, "1-100");
        let dir = folder.join(Stage::Llc.name()).join("1-100");
        std::fs::create_dir_all(&dir).unwrap();
        let blocker = folder.join("a-folder");
        std::fs::create_dir(&blocker).unwrap();
        let name = cache
            .name_of(Stage::Llc, &INPUTS)
            .expect("the test cache is on");
        let part = dir.join(staged_file(&name, std::process::id(), 0));
        std::os::unix::fs::symlink(&blocker, &part).unwrap();
        cache.put(Stage::Llc, &INPUTS, OUTPUT);
        let left = leftovers_of(&dir);
        assert!(
            left.is_empty(),
            "{} holds {left:?} after a write that could not open its file",
            dir.display(),
        );
        assert!(
            cache.get(Stage::Llc, &INPUTS).is_none(),
            "a write that failed left an entry behind",
        );
        let _ = std::fs::remove_dir_all(&folder);
    }

    /// A part of a key that holds a NUL character cannot move its border into the
    /// next part, because every part carries its own length: two such lists of
    /// inputs name two entries.
    #[test]
    fn a_key_part_that_holds_a_nul_cannot_paste_into_its_neighbour() {
        let folder = temp_folder(TEST_FOLDER, "framed");
        let cache = cache_in(&folder, "1-100");
        let pasted: [&str; 2] = ["a\0", "b"];
        let shifted: [&str; 2] = ["a", "\0b"];
        let tool = cache.stamp_of(Stage::Llc);
        assert_ne!(
            key(Stage::Llc.name(), tool, &pasted),
            key(Stage::Llc.name(), tool, &shifted),
            "the same bytes with the NUL one part further along",
        );

        cache.put(Stage::Llc, &pasted, OUTPUT);
        assert_eq!(
            cache.get(Stage::Llc, &shifted),
            None,
            "an entry of one part split reads back as no entry",
        );
        assert_eq!(
            cache.get(Stage::Llc, &pasted).as_deref(),
            Some(OUTPUT),
            "the entry its own inputs wrote",
        );
        let _ = std::fs::remove_dir_all(&folder);
    }

    /// The entries sit in the folder that `--gen-cache` names, and elsewhere beside
    /// the dialect build folder in the cargo target folder.
    #[test]
    fn the_cache_folder_is_the_named_one_or_the_one_beside_the_build_folder() {
        let target = Path::new("/work/sortnet-mlir/target");
        let build_dir = target.join("dialect-sortnet-mlir");
        let named = Path::new("/elsewhere").join("entries");
        assert_eq!(
            folder_in(Some(&named), &build_dir),
            named,
            "--gen-cache names the folder as it stands",
        );
        assert_eq!(
            folder_in(None, &build_dir),
            target.join(FOLDER),
            "the entries sit beside the build folder of the worktree",
        );
    }
}
