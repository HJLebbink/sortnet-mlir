//! Keeps the toolchain results of one run of `cargo xtask gen` for the next one.
//!
//! A run lowers every function of the catalog through `sortnet-opt`,
//! `mlir-translate`, `llc` and `llvm-mca`, and nearly all of that work repeats
//! itself: between two runs the stage 1 text, the flags and the tools usually
//! differ for a handful of functions only. Each result a tool writes is
//! therefore kept under a folder outside the repository, and read back when
//! nothing that decides that result has changed.
//!
//! The folder is a shortcut and never a source. The folder holds nothing the
//! repository needs, and no entry of the folder can make a run fail or change
//! what a run writes: an entry that is missing, unreadable, not text, or not the
//! text that the hash of the entry promises, reads as no entry at all, and costs
//! one tool call.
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

/// The stages of a run whose results the module keeps. Every stage of a lowering runs one
/// tool on the text of the stage before. The first four stages belong to every run. The GPU
/// stages run where the machine holds the tool, because a machine without a CUDA toolkit
/// still generates every CPU listing.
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
    /// `rustfmt` formats the Rust that the run writes. The stage reads no text of a lowering,
    /// so the entries of the stage need none of the tools of a lowering.
    Format,
}

/// Whose program a [`Stage`] runs. The answer decides both the tool a route starts
/// and the stamp that keys the entries of the stage.
pub(crate) enum Holder {
    /// The `mlir-opt` built with the dialect, whose path only the caller has.
    SortnetOpt,
    /// A tool of the installed LLVM release.
    Toolchain,
    /// A tool of the CUDA toolkit, which a machine that holds none cannot run.
    Cuda,
    /// The formatter of the Rust release.
    Rustfmt,
}

/// Every stage, in the order of the enum, which is the order of [`Cache::tallies`].
const STAGES: [Stage; 9] = [
    Stage::Opt,
    Stage::Translate,
    Stage::Llc,
    Stage::Mca,
    Stage::Gpu,
    Stage::Nvvm,
    Stage::Ptxas,
    Stage::Sass,
    Stage::Format,
];

/// The stages whose tools every lowering must be able to see, because the CPU
/// listings of every run need the four stages. The cache stays open without the
/// CUDA toolkit, where only the stages of the GPU route read as no entry.
const CORE_STAGES: [Stage; 4] = [Stage::Opt, Stage::Translate, Stage::Llc, Stage::Mca];

impl Stage {
    /// `facts` returns the name of the stage, the program that the stage runs, and whose
    /// program that is.
    fn facts(self) -> (&'static str, &'static str, Holder) {
        match self {
            Stage::Opt => ("opt", "sortnet-opt", Holder::SortnetOpt),
            Stage::Translate => ("translate", "mlir-translate", Holder::Toolchain),
            Stage::Llc => ("llc", "llc", Holder::Toolchain),
            Stage::Mca => ("mca", "llvm-mca", Holder::Toolchain),
            Stage::Gpu => ("gpu", "sortnet-opt", Holder::SortnetOpt),
            Stage::Nvvm => ("nvvm", "mlir-opt", Holder::Toolchain),
            Stage::Ptxas => ("ptxas", "ptxas", Holder::Cuda),
            Stage::Sass => ("sass", "cuobjdump", Holder::Cuda),
            Stage::Format => ("rustfmt", "rustfmt", Holder::Rustfmt),
        }
    }

    /// `name` is the name of the stage, in the folder of the cache and in the line the run
    /// prints for the stage.
    fn name(self) -> &'static str {
        self.facts().0
    }

    /// `program` is the name of the tool of the stage on the command line.
    pub(crate) fn program(self) -> &'static str {
        self.facts().1
    }

    /// `holder` is whose program the stage runs.
    pub(crate) fn holder(self) -> Holder {
        self.facts().2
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
/// the stage runs, and the hash of the bytes of the program, which is the part of
/// every key of the stage that says what the tool looked like on the machine.
///
/// The hash is read the first time a lowering asks about the stage, by the thread
/// that asks first. Two stages of one program share one hash, and the threads of a
/// run therefore read the bytes of the needed tools in parallel, and never the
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

    /// `known` returns the tool of a stamp the run already holds: the formatter, the tool a
    /// test names, and the tool of a stage whose program the machine does not hold (`None`).
    fn known(stamp: Option<String>) -> Tool {
        Tool {
            path: None,
            stamp: OnceLock::from(stamp),
        }
    }

    /// `stamp` returns the hash of the bytes of the program, reading the bytes the first
    /// time a caller asks. A tool the machine does not hold, or whose bytes the run could not
    /// read, has none and keys no entry.
    fn stamp(&self) -> Option<&str> {
        self.stamp
            .get_or_init(|| self.path.as_deref().and_then(stamp))
            .as_deref()
            .filter(|stamp| !stamp.is_empty())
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
    /// Keep the toolchain results of the run in FOLDER instead of in the `gen-cache` folder beside
    /// the dialect build folder. The folder is used as given and holds nothing the repository
    /// needs: deleting the folder costs a run the speed of the entries and nothing else.
    #[arg(long, value_name = "FOLDER")]
    gen_cache: Option<PathBuf>,
}

impl CacheOptions {
    /// The options of `--no-cache`: the run reads and writes no entry, creates no folder and
    /// reads no tool. The run still counts the seconds of each tool, because a cached run is
    /// compared with a run that caches nothing.
    pub(crate) const OFF: CacheOptions = CacheOptions {
        no_cache: true,
        gen_cache: None,
    };

    /// `open` returns the cache the options ask for. The key of a stage holds what [`stamp`]
    /// says about the tool of the stage, so a rebuilt `sortnet-opt` rebuilds the entries of
    /// the stage. A tool of the CPU stages that cannot be read leaves the stages of a
    /// lowering without entries, because a run must not key an entry on a tool that the run
    /// cannot see. `cuda` is `None` on a machine without a CUDA toolkit, and the two stages
    /// of the CUDA tools then hold no entry. `rustfmt` is what the run knows about the
    /// formatter: the version line of the program and the text of the configuration file.
    pub(crate) fn open(
        &self,
        toolchain: &Toolchain,
        sortnet_opt: &Path,
        cuda: Option<&Cuda>,
        rustfmt: Option<&str>,
    ) -> Cache {
        Cache::armed(
            folder(self.gen_cache.as_deref()),
            stamps(toolchain, sortnet_opt, cuda, rustfmt),
            !self.no_cache,
        )
    }
}

/// The results of the earlier runs that a run of `cargo xtask gen` may reuse.
pub(crate) struct Cache {
    /// The folder of the entries.
    root: PathBuf,
    /// Whether the run reads and writes entries, which a run of `--no-cache` does not.
    on: bool,
    /// What the tool of each stage looks like on the machine, which is part of
    /// every key of the stage. Two stages of one program share one [`Tool`], so
    /// the run reads the bytes of the program once.
    tools: BTreeMap<Stage, Arc<Tool>>,
    tallies: [Tally; STAGES.len()],
    /// Counts the temporary entry files of the run, so that two threads writing
    /// the same entry never share one file.
    writes: AtomicUsize,
    /// The stages whose stale stamp folders the run has deleted, so that each
    /// stage is cleaned once per run.
    pruned: Mutex<BTreeSet<Stage>>,
}

impl Cache {
    /// `formatter_only` returns the cache of a run that formats Rust and lowers nothing. See
    /// [`CacheOptions::open`] for what `rustfmt` holds.
    pub(crate) fn formatter_only(rustfmt: Option<&str>) -> Cache {
        let tool = Arc::new(Tool::known(rustfmt.map(digest)));
        Cache::armed(folder(None), BTreeMap::from([(Stage::Format, tool)]), true)
    }

    /// `armed` returns a cache over `root` whose keys hold `tools`, what the tool of each
    /// stage looks like on the machine. `caching` says whether the run reads and writes
    /// entries. The call touches no folder: the first entry of a run creates the folder.
    fn armed(root: PathBuf, tools: BTreeMap<Stage, Arc<Tool>>, caching: bool) -> Cache {
        Cache {
            root,
            on: caching,
            tools,
            tallies: Default::default(),
            writes: AtomicUsize::new(0),
            pruned: Mutex::new(BTreeSet::new()),
        }
    }

    /// `stamp_of` returns what the tool of `stage` looks like on the machine, which every key
    /// of the stage holds. The first call for a stage reads the bytes of the tool. `None` is a
    /// stage without a tool that the run can read, and no entry of such a stage is read or
    /// written.
    fn stamp_of(&self, stage: Stage) -> Option<&str> {
        self.tools.get(&stage)?.stamp()
    }

    /// `name_of` returns the name of the entry of `stage` for `inputs`, which are
    /// the flags of the stage and the text the tool reads. `None` is a stage the
    /// run holds no entry for, or a run that caches nothing.
    fn name_of(&self, stage: Stage, inputs: &[&str]) -> Option<String> {
        if stage == Stage::Format {
            self.folder()?;
        } else {
            self.stage_folder()?;
        }
        Some(key(stage.name(), self.stamp_of(stage)?, inputs))
    }

    /// `held` returns the text an earlier run kept in the entry `name` of `stage`, and counts
    /// the outcome.
    fn held(&self, stage: Stage, name: &str) -> Option<String> {
        let read = std::fs::read(self.entries_of(stage)?.join(format!("{name}.txt")));
        let text = read.as_ref().ok().and_then(|read| entry_text(read, name));
        let tally = self.tally(stage);
        if text.is_some() {
            tally.hits.fetch_add(1, Ordering::Relaxed);
        } else {
            tally.misses.fetch_add(1, Ordering::Relaxed);
            tally
                .damaged
                .fetch_add(usize::from(read.is_ok()), Ordering::Relaxed);
        }
        text
    }

    /// `keep` stores `text` in the entry `name` of `stage`. Pass the name
    /// [`Cache::name_of`] made for the very inputs whose answer `text` is. A write that fails
    /// stays unreported: the run holds the text already, and a later run runs the tool again.
    fn keep(&self, stage: Stage, name: &str, text: &str) {
        let Some(dir) = self.entries_of(stage) else {
            return;
        };
        if std::fs::create_dir_all(&dir).is_err() {
            return;
        }
        // The entry goes into a separate file first and is moved into place
        // whole, so a run that stops halfway leaves nothing that reads as an
        // entry. Two threads that lower the same text share one entry name but
        // never one file.
        let write = self.writes.fetch_add(1, Ordering::Relaxed);
        let temp = dir.join(staged_file(name, std::process::id(), write));
        let entry = dir.join(format!("{name}.txt"));
        let staged = std::fs::write(&temp, format!("{}\n{text}", entry_head(name, text)))
            .and_then(|()| std::fs::rename(&temp, entry));
        if staged.is_err() {
            let _ = std::fs::remove_file(&temp);
        }
    }

    /// `get` returns the text that the tool of `stage` wrote for `inputs`. `None`
    /// means that the run has no entry to trust and has to run the tool.
    pub(crate) fn get(&self, stage: Stage, inputs: &[&str]) -> Option<String> {
        let name = self.name_of(stage, inputs)?;
        self.held(stage, &name)
    }

    /// `put` stores `text` as what the tool of `stage` writes for `inputs`.
    pub(crate) fn put(&self, stage: Stage, inputs: &[&str], text: &str) {
        if let Some(name) = self.name_of(stage, inputs) {
            self.keep(stage, &name, text);
        }
    }

    /// `entries_of` returns the folder of the entries of `stage` under the stamp of the tool.
    /// The first call of a run for `stage` deletes what [`prune`] finds stale beside that
    /// folder.
    fn entries_of(&self, stage: Stage) -> Option<PathBuf> {
        let tool_dir = self.folder()?.join(stage.name());
        let stamp = self.stamp_of(stage)?;
        if self.pruned.lock().is_ok_and(|mut done| done.insert(stage)) {
            prune(&tool_dir, stamp, STALE_AFTER);
        }
        Some(tool_dir.join(stamp))
    }

    /// `ran` adds the seconds that one call of the tool of `stage` took. Call
    /// `ran` after the tool ran, so the total says what the run spent on the work
    /// that the cache did not save.
    pub(crate) fn ran(&self, stage: Stage, secs: f64) {
        let micros = (secs * 1_000_000.0).round().max(0.0) as u64;
        self.tally(stage)
            .micros
            .fetch_add(micros, Ordering::Relaxed);
    }

    /// `summary` returns the lines that tell what the cache did in the run: the entries the run
    /// read back, the entries the run missed, and the seconds the tools ran. A run of `--no-cache`
    /// prints that the run cached nothing.
    pub(crate) fn summary(&self) -> String {
        let mut lines = vec![match self.stage_folder() {
            Some(folder) => format!("cache {}", crate::shown(folder)),
            None => "cache: off".to_string(),
        }];
        for (stage, tally) in STAGES.iter().zip(&self.tallies) {
            lines.push(format!(
                "  {:<10} {:>7} hits, {:>7} misses, {:>6} damaged, {:>8.1} s of tools",
                stage.name(),
                tally.hits.load(Ordering::Relaxed),
                tally.misses.load(Ordering::Relaxed),
                tally.damaged.load(Ordering::Relaxed),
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
    /// read a tool of the CPU lowering keeps no stage of a lowering, because no entry may be
    /// keyed on a tool that the run cannot see.
    fn stage_folder(&self) -> Option<&Path> {
        self.folder().filter(|_| {
            CORE_STAGES
                .iter()
                .all(|stage| self.stamp_of(*stage).is_some())
        })
    }

    /// `tally` returns what the run did for `stage`.
    fn tally(&self, stage: Stage) -> &Tally {
        &self.tallies[stage as usize]
    }
}

/// `cached` returns the text that the tool of `stage` writes for `inputs`: the text
/// an earlier run kept for the very same inputs, and the answer of `tool` when the
/// run has no cache or holds no entry to trust. What `tool` spends is counted as the
/// time the cache did not save, and the answer of `tool` is kept for the next run.
/// Every route of a run lowers a text with a tool of the toolchain, so the three
/// steps of an entry, read, run and record, live here alone. The name of the entry
/// is hashed from the inputs once: a run that misses writes, under the name the run
/// just looked for, the answer the tool had to make.
pub(crate) fn cached(
    cache: &Cache,
    stage: Stage,
    inputs: &[&str],
    tool: impl FnOnce() -> Result<String, String>,
) -> Result<String, String> {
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
pub(crate) fn cached_many(
    cache: &Cache,
    stage: Stage,
    flags: &[&str],
    texts: &[&str],
    tool: impl FnOnce(&[usize]) -> Vec<Result<String, String>>,
) -> Vec<Result<String, String>> {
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
    for at in seen.into_values() {
        let inputs = [flags, &[texts[at]]].concat();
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
        missing.sort_unstable();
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
        made.push(if from == at {
            answers[at]
                .take()
                .expect("every distinct text has an entry or an answer of the tool")
        } else {
            made[from].clone()
        });
    }
    made
}

/// `key` returns the name of the entry of `label` for `inputs`, where `tool` is what the tool that
/// wrote the entry looks like on the machine: a hash of the label, of the tool, of the flags, and
/// of the text the tool reads. Each input is one part, and the length of a part goes into the hash
/// before the bytes of the part, so no two parts can paste into one another, not even a part that
/// holds a NUL character. A change to any part names another entry, which is what makes a stale
/// entry impossible to read back. The hash reads the bytes in place, without a copy.
fn key(label: &str, tool: &str, inputs: &[&str]) -> String {
    let mut hash = Hash::new();
    hash.part(label);
    hash.part(tool);
    for part in inputs {
        hash.part(part);
    }
    hash.finish()
}

/// `digest` returns the hash of `text` alone. The header of an entry holds the
/// hash, so that a run can tell a damaged entry from the answer the entry names.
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
/// run writes the entry: file number `n` of the process `pid`.
fn staged_file(name: &str, pid: u32, n: usize) -> String {
    format!("{name}.{pid}.{n}.part")
}

/// The seeds of the hash of the cache. The words of one text are folded in with
/// each seed in turn, so the same word at two positions of a text is two answers.
const SECRETS: [u64; 4] = [
    0xa076_1d64_78bd_642f,
    0xe703_7ed1_a0b4_28db,
    0x8ebc_6af0_9c88_c6e3,
    0x5899_65cc_7537_4cc3,
];

/// The hash the cache is keyed by: 64 bits built eight bytes at a time, which is
/// what the tools of a run are known by and what the entries of a run are named by.
/// A run hashes the whole text a tool reads for every entry the run looks for, so
/// the hash reads a word of the text per round and takes the bytes where the bytes
/// stand: hashing an input never copies the input.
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
    /// of one to seven bytes, is padded and names the length of the last word, so
    /// bytes beside the end of a text cannot pass for bytes inside the text.
    /// Bytes that have already been folded in are never read again, and a text of
    /// eight bytes costs one round.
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
    /// that no two parts can paste into one another, then the bytes of the part
    /// where the bytes stand.
    fn part(&mut self, part: &str) {
        self.fold(u64::try_from(part.len()).unwrap_or(u64::MAX));
        self.bytes(part.as_bytes());
    }

    /// `finish` returns the hash as 16 hexadecimal digits, after an avalanche that
    /// spreads the last word over all 16 digits.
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

/// `folder` returns the folder the entries live in: the folder that the
/// `--gen-cache` option names, else the [`FOLDER`] folder beside the dialect build
/// folder of the worktree.
fn folder(gen_cache: Option<&Path>) -> PathBuf {
    folder_in(
        gen_cache,
        &crate::dialect::build_dir(&crate::repository_root()),
    )
}

/// `folder_in` returns the folder the entries live in, given the folder that the `--gen-cache`
/// option names and the dialect build folder `build_dir`. The result is the folder that
/// `--gen-cache` names, used as given, else the [`FOLDER`] folder beside `build_dir`.
fn folder_in(cache: Option<&Path>, build_dir: &Path) -> PathBuf {
    if let Some(folder) = cache {
        return folder.to_path_buf();
    }
    // The build folder is one folder below the cargo target folder, so the parent of
    // the build folder is the target folder that the entries share with the build.
    build_dir.parent().unwrap_or(build_dir).join(FOLDER)
}

/// `stamps` returns what the tool of each stage is on the machine, which is part of
/// every key of the stage. Every [`Holder`] answers for a set of stages. No bytes are
/// read here: a stage is answered with the program of the stage, and the hash of the
/// program is taken when a lowering first asks about the stage. Two stages of one
/// program are answered with one [`Tool`], so the bytes of `sortnet-opt`, which the
/// two stages of the dialect share, are read once. The stages of a tool the machine
/// does not hold are answered with a tool that keys no entry.
fn stamps(
    toolchain: &Toolchain,
    sortnet_opt: &Path,
    cuda: Option<&Cuda>,
    rustfmt: Option<&str>,
) -> BTreeMap<Stage, Arc<Tool>> {
    let mut programs: BTreeMap<PathBuf, Arc<Tool>> = BTreeMap::new();
    let mut tool_at = |path: PathBuf| {
        let tool = programs.entry(path.clone());
        tool.or_insert_with(|| Arc::new(Tool::at(path))).clone()
    };
    STAGES
        .iter()
        .map(|stage| {
            let tool = match (stage.holder(), cuda) {
                (Holder::SortnetOpt, _) => tool_at(sortnet_opt.to_path_buf()),
                (Holder::Toolchain, _) => tool_at(toolchain.path(stage.program())),
                (Holder::Cuda, Some(cuda)) => tool_at(cuda.path(stage.program())),
                (Holder::Cuda, None) => Arc::new(Tool::known(None)),
                (Holder::Rustfmt, _) => Arc::new(Tool::known(rustfmt.map(digest))),
            };
            (*stage, tool)
        })
        .collect()
}

/// `stamp` returns what decides the result of a stage about the tool of the stage:
/// a hash of the bytes of the program and the length of the program. The bytes
/// decide, not the metadata of the file, because a restore or a copy that keeps the
/// last-write time can put another program of the same length in the place of the
/// tool. A rebuilt tool has other bytes, so a change to a dialect or to the
/// toolchain rebuilds the entries of the stages that use the tool. A tool that
/// cannot be read has no stamp, which turns the cache off for the run.
fn stamp(program: &Path) -> Option<String> {
    let mut file = std::fs::File::open(program).ok()?;
    // The bytes are hashed a block at a time: the tools of a run together are hundreds of
    // megabytes, and a thread that hashes one tool should not hold a copy of the whole
    // program while the rest of the run waits.
    let mut hash = Hash::new();
    let mut length = 0;
    let mut block = Vec::with_capacity(STAMP_BLOCK as usize);
    while file
        .by_ref()
        .take(STAMP_BLOCK)
        .read_to_end(&mut block)
        .ok()?
        > 0
    {
        length += block.len();
        hash.bytes(&block);
        block.clear();
    }
    Some(format!("{}-{length}", hash.finish()))
}

/// The bytes of a tool that [`stamp`] reads at a time. A multiple of eight keeps
/// every block whole, so the hash of a program does not depend on where a block
/// ended.
const STAMP_BLOCK: u64 = 1 << 20;

/// `entry_head` returns the first line of the entry `name` that holds `text`.
fn entry_head(name: &str, text: &str) -> String {
    format!("{ENTRY} {name} {}", digest(text))
}

/// `entry_text` returns the tool output an entry holds, or `None` when the entry
/// does not name `key`, or when the bytes of the entry are not the text that the
/// hash in the entry promises. A run reads such an entry as no entry, so a
/// damaged entry costs one more run of the tool.
fn entry_text(bytes: &[u8], key: &str) -> Option<String> {
    let (head, body) = std::str::from_utf8(bytes).ok()?.split_once('\n')?;
    (head == entry_head(key, body)).then(|| body.to_string())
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

    /// `tools_of` returns the tools of a run, where `stamp` names the stamp of the tool of each
    /// stage. An empty stamp is a tool the run could not read, and `None` a missing tool.
    fn tools_of<'a>(stamp: impl Fn(Stage) -> Option<&'a str>) -> BTreeMap<Stage, Arc<Tool>> {
        let tool = |stage| Arc::new(Tool::known(stamp(stage).map(str::to_string)));
        STAGES.map(|stage| (stage, tool(stage))).into()
    }

    /// `cache_in` returns a cache that reads and writes `folder` and holds every
    /// tool of the run as `tool`, for tests, which need no LLVM to key an entry.
    fn cache_in(folder: &Path, tool: &str) -> Cache {
        Cache::armed(folder.to_path_buf(), tools_of(|_| Some(tool)), true)
    }

    /// `off_in` returns the cache of a run over `folder` that caches nothing, as
    /// [`CacheOptions::OFF`] opens the cache.
    fn off_in(folder: &Path, tool: &str) -> Cache {
        Cache::armed(folder.to_path_buf(), tools_of(|_| Some(tool)), false)
    }

    /// The entry file of `inputs` at `stage`, where [`Cache::put`] wrote the file.
    fn entry_of(cache: &Cache, stage: Stage, inputs: &[&str]) -> PathBuf {
        let tool = cache
            .stamp_of(stage)
            .expect("the test cache holds the tool");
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

    /// `leftovers_of` returns the names that `dir` holds besides the entry files
    /// of `dir`, which is what a write or a move that failed leaves standing.
    fn leftovers_of(dir: &Path) -> Vec<String> {
        std::fs::read_dir(dir)
            .unwrap()
            .filter_map(|found| found.ok())
            .map(|found| found.file_name().to_string_lossy().into_owned())
            .filter(|name| !name.ends_with(".txt"))
            .collect()
    }

    /// Every fact that decides what a tool writes is part of the name of the
    /// entry, so changing one fact reads as no entry rather than as the old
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

    /// The bytes of a tool are read when a lowering first asks about the stage of
    /// the tool, so the run that lowers the CPU listings never reads the bytes of
    /// a tool of the GPU route, and the run that lowers kernels does.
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
        let cache = Cache::armed(folder.clone(), tools, true);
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

    /// The entries of the formatter need no tool of a lowering, and the stamp of the formatter
    /// decides which entries a run reads.
    #[test]
    fn the_formatted_rust_is_read_back_without_a_tool_of_the_lowering() {
        let folder = temp_folder(TEST_FOLDER, "formatter");
        let cache = cache_in(&folder, "1-100");
        cache.put(Stage::Format, &INPUTS, OUTPUT);
        assert_eq!(
            cache.get(Stage::Llc, &INPUTS),
            None,
            "the entry of the formatter is not the entry of another stage",
        );
        let with_formatter = |stamp: Option<&'static str>| {
            let tools = tools_of(|stage| stamp.filter(|_| stage == Stage::Format));
            Cache::armed(folder.clone(), tools, true)
        };
        assert_eq!(
            with_formatter(Some("1-100"))
                .get(Stage::Format, &INPUTS)
                .as_deref(),
            Some(OUTPUT),
            "a package run reads no tool of the lowering and still reads the entry",
        );
        assert_eq!(
            with_formatter(Some("2-100")).get(Stage::Format, &INPUTS),
            None,
            "the formatter was rebuilt, so the stamp changed",
        );
        assert_eq!(
            with_formatter(None).get(Stage::Format, &INPUTS),
            None,
            "the run knows nothing about the formatter",
        );
        let _ = std::fs::remove_dir_all(&folder);
    }

    /// A machine that holds no CUDA toolkit still caches every stage of the CPU
    /// lowering, and holds no entry for the two stages of the CUDA tools: a stage
    /// with no tool reads as no entry and writes none, so the run that generates
    /// the CPU listings on such a machine keeps the speed of the cache.
    #[test]
    fn the_gpu_stages_hold_no_entry_where_the_machine_holds_no_cuda() {
        let folder = temp_folder(TEST_FOLDER, "cuda-less");
        let tools =
            tools_of(|stage| (!matches!(stage, Stage::Ptxas | Stage::Sass)).then_some("1-100"));
        let cache = Cache::armed(folder.clone(), tools, true);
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

    /// An entry that is not the text that the hash of the entry promises is a miss
    /// and not an error, because the cache is a shortcut and never a source.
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

    /// A run of `--no-cache` neither reads an entry nor leaves one behind, so the
    /// run lowers everything through the tools and disturbs nobody's cache.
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
    /// and neither does a run that could not read the bytes of a tool.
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

    /// An entry whose move into place fails leaves no part file in the entry
    /// folder, where nothing would read the part file again.
    #[test]
    fn an_entry_that_cannot_be_moved_into_place_leaves_no_part_file() {
        let folder = temp_folder(TEST_FOLDER, "moved");
        let cache = cache_in(&folder, "1-100");
        let dir = folder.join(Stage::Llc.name()).join("1-100");
        std::fs::create_dir_all(&dir).unwrap();
        // A folder standing where the entry file belongs takes the move, so the
        // write of the entry succeeds and the move of the entry does not.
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
    /// folder is a file that no write can open, so the failed write leaves the
    /// part file in the entry folder unless the run removes the part file.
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

    /// A part of a key that holds a NUL character cannot move the border of the
    /// part into the next part, because every part carries the length of the part:
    /// two lists of inputs that differ in where the NUL stands name two entries.
    #[test]
    fn a_key_part_that_holds_a_nul_cannot_paste_into_its_neighbour() {
        let folder = temp_folder(TEST_FOLDER, "framed");
        let cache = cache_in(&folder, "1-100");
        let pasted: [&str; 2] = ["a\0", "b"];
        let shifted: [&str; 2] = ["a", "\0b"];
        let tool = cache.stamp_of(Stage::Llc).expect("a tool of the test");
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
