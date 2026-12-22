//! `cargo xtask bench` runs the benchmarks of design decision D9:
//!
//! - `cargo xtask bench [-f REGEX] [-r N]` builds the benchmark program
//!   (`crates/tools/sortnet-bench`) in release mode in several layouts, runs the builds in
//!   turns, each process pinned to one CPU core (module [`layouts`]), stores the rows of
//!   the run in `bench/results/<cpu>.csv`, writes the table of the focus set into
//!   `README.md`, and prints an ascending table of the run. `-r` defaults to
//!   [`REPETITIONS`] batches in each process. A run that measured the key-value family of
//!   design decision D18 alone stores the rows of the run in
//!   `bench/results/<cpu>-kv.csv` and leaves the table in `README.md` alone, because the
//!   table counts the plain sorts.
//! - `cargo xtask bench -c` runs nothing. The command compares the results file of the
//!   processor with the version in the last commit.
//! - `cargo xtask bench -m` runs nothing. The command writes the tables in `README.md`
//!   from the results files of the processors.
//! - `cargo xtask bench -d [-r N]` times the drop-in sort beside Rust's sort and the
//!   vector library of the processor, on the rows of the tables of the drop-in sort in
//!   `README.md`. The command stores the rows in `bench/results/<cpu>-dropin.csv` and
//!   writes the tables (module [`dropin`]).
//! - `cargo xtask bench -a FOLDER` compares the drop-in sort of the repository with the
//!   drop-in sort of the checkout in FOLDER, stores nothing, and prints how much more time
//!   the other version takes. The folder of the repository gives the noise of the machine.
//!
//! The options have one-letter forms. The two that run nothing, `-c` and
//! `-m`, take no filter or repetition count.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use sortnet_testkit::columns::{self, Column};
use sortnet_testkit::timing::{PINNED_CORE, REPETITIONS, Report};

use crate::generation;
use crate::toolchain::{Toolchain, cargo, run_command};

mod dropin;
mod layouts;

pub(crate) use layouts::{Layouts, in_turns};
use layouts::{PROCESSES, Turn};

/// The options of `cargo xtask bench`. The benchmark options go to the
/// benchmark program; `-c` and `-m` run nothing and work from the results file
/// instead. Each option has a one-letter form, and no form is `-h` or `-V`, the
/// two forms that clap reserves for help and version.
#[derive(clap::Args)]
pub(crate) struct Args {
    /// Measure only the functions whose name matches the case-insensitive
    /// regular expression REGEX, such as `u32_16` or `^sort_u.*_asc$`.
    #[arg(short = 'f', long, value_name = "REGEX")]
    filter: Option<String>,
    /// Time each function N independent repetitions in each process. The fastest
    /// repetition is the time of the process, and the times of the processes give
    /// the row.
    #[arg(short = 'r', long, value_name = "N", default_value_t = default_repetitions())]
    repetitions: u32,
    /// Print the measurements that changed against the last commit, and run
    /// nothing.
    #[arg(short = 'c', long, conflicts_with_all = ["readme", "filter", "repetitions"])]
    compare: bool,
    /// Write the table in README.md from the results file, and run nothing.
    #[arg(short = 'm', long, conflicts_with_all = ["compare", "filter", "repetitions"])]
    readme: bool,
    /// Time the drop-in sort, Rust's sort and the vector library of the processor on the
    /// rows of the tables of the drop-in sort in README.md, store the rows in
    /// `bench/results/<cpu>-dropin.csv`, and write the tables.
    #[arg(short = 'd', long, conflicts_with_all = ["compare", "readme", "filter"])]
    dropin: bool,
    /// Compare the drop-in sort of the repository with the drop-in sort of the checkout in
    /// FOLDER, and store nothing. The folder of the repository gives the noise of the
    /// machine.
    #[arg(short = 'a', long, value_name = "FOLDER",
          conflicts_with_all = ["compare", "readme", "filter", "dropin", "commit"])]
    against: Option<PathBuf>,
    /// Write ID in the `commit` column of the results instead of the git commit of
    /// the tree. A copy of the tree that holds no git metadata, timed on another
    /// machine, then still says in the rows of the run which code the run timed.
    #[arg(long, value_name = "ID")]
    commit: Option<String>,
    /// The folder of the LLVM and MLIR toolchain, shared with every command that
    /// runs a tool of the toolchain.
    #[command(flatten)]
    llvm: crate::cli::LlvmRoot,
}

impl Args {
    /// `benchmark_options` returns the benchmark options to pass on to the
    /// benchmark program, in the form that the benchmark program expects.
    fn benchmark_options(&self) -> Vec<String> {
        let mut options = Vec::new();
        if let Some(filter) = &self.filter {
            options.push("--filter".to_string());
            options.push(filter.clone());
        }
        options.push("--repetitions".to_string());
        options.push(self.repetitions.to_string());
        options
    }
}

pub(crate) const RESULTS_DIR: &str = "bench/results";
const README: &str = "README.md";

/// `default_repetitions` returns the repetitions of a row when `cargo xtask bench` runs
/// without `-r`: [`REPETITIONS`], which the benchmark program takes as the default of
/// the program. The rule of design decision D9 asks for that count for a time that a
/// choice rests on.
fn default_repetitions() -> u32 {
    u32::try_from(REPETITIONS).expect("the default count of repetitions fits a u32")
}

/// The two lines in `README.md` that enclose the table that the module writes. The
/// command replaces the text between the two lines on every run and leaves the text
/// outside the two lines unchanged.
const README_START: &str =
    "<!-- cargo xtask bench writes the text from here to the end marker. Do not edit it. -->";
const README_END: &str = "<!-- End of the text that cargo xtask bench writes. -->";

/// The focus set that the `README.md` table shows: the element types and sizes below,
/// ascending, at AVX-512.
const FOCUS_ELEMENTS: [&str; 3] = ["u32", "u64", "f32"];
const FOCUS_SIZES: [u32; 3] = [16, 64, 128];

/// `stored` returns the field of a row of a results file that holds `column`, which
/// `parse_results` keeps to one field for every column of [`columns::STORED`].
///
/// The columns of a results file, of the line the benchmark program prints, and of the
/// four that describe a run all come from [`sortnet_testkit::columns`]. The benchmark
/// program prints the header from the list that the module also reads a row by, and the
/// two programs cannot share the list any other way, because `cargo xtask bench` builds
/// the benchmark program, and the build of the program needs the lists that `cargo
/// xtask gen` wrote. A row is read by the [`Column`] of the row, so the heading of a
/// column of the printed table cannot come to stand over the times of another column
/// (rule 9 of `docs/design-rules.md`). `bench/README.md` explains what each column
/// holds.
fn stored(row: &[String], column: Column) -> &str {
    columns::field(row, &columns::STORED, column)
        .expect("parse_results keeps a row only with one field per stored column")
}

/// The field of a row the benchmark program printed that holds `column`.
/// `printed_rows` reads the printed line against [`columns::MEASURED`] and hands on the
/// fields in that order.
fn printed(row: &[String], column: Column) -> &str {
    columns::field(row, &columns::MEASURED, column)
        .expect("printed_rows returns one field per column of the program")
}

/// The `implementation` column of a row that timed the listing of the CPU feature set
/// named `name`, which is how the benchmark program names such a row. The name must
/// stand in [`generation::FEATURE_SETS`]: a column of the printed table whose feature set
/// the catalog lost would hold nothing but dashes, and a run that lost a feature set is
/// better reported than printed as an empty column.
fn listing(name: &str) -> String {
    columns::listing_implementation(generation::FeatureSet::row(name).name)
}

/// The `implementation` column of the three baselines the printed table shows beside the
/// listings of the project: Rust's own sort, Intel's library, and the Arm baseline of
/// design decision D23 that the library of Google Highway gives. None of the three is a
/// listing of a CPU feature set of the catalog, so none takes the name that [`listing`]
/// gives.
const RUST_SORT: &str = "rust-sort_unstable";
const XSS_SORT: &str = "x86-simd-sort";
const VQSORT: &str = "highway-vqsort";

/// `affinity_mask` returns the affinity mask of a run pinned to logical processor
/// `core` as the text that `[System.Diagnostics.Process]::ProcessorAffinity` takes: the
/// bit of `core` and no other bit.
fn affinity_mask(core: u32) -> String {
    (1usize << core).to_string()
}

/// The implementer code of Arm's own core designs, the top byte of `midr_el1`.
const ARM_IMPLEMENTER: u64 = 0x41;

/// The Arm core types of design decision D23, by the part number in bits 4 to 15
/// of `midr_el1`. The NVIDIA GB10 holds the first two kinds, five cores of each kind, so
/// the part number tells a big core from a small core there.
const ARM_CORES: [(u64, &str); 3] = [
    (0xd85, "Cortex-X925"),
    (0xd87, "Cortex-A725"),
    (0xd4f, "Neoverse V2"),
];

/// The most that a pinned program may run before `run_pinned` stops the program. One process
/// of a full run of the benchmark at the default number of repetitions takes about a minute, so
/// the limit is never a limit for a run that works. The limit stands for a run that
/// cannot finish, such as a program that waits on a resource that the program should
/// not wait on, and that xtask would wait for.
const RUN_LIMIT: Duration = Duration::from_secs(30 * 60);

/// A change that `--compare` weighs below the fraction of `NOISE` counts as noise.
const NOISE: f64 = 0.03;

/// The order of the element types in the printed table: the widest type first.
const TABLE_ELEMENTS: [&str; 10] = [
    "u64", "i64", "f64", "u32", "i32", "f32", "u16", "i16", "u8", "i8",
];

/// The columns that identify a measurement: the element type, the size, the
/// order, the implementation and the mode. The size is a number, so that the
/// rows sort by size.
type Key = (String, u32, String, String, String);

/// The rows of a results file, by key, each with every column.
type Results = BTreeMap<Key, Vec<String>>;

pub(crate) fn run(root: &Path, args: &Args) -> Result<(), String> {
    if args.compare {
        return compare(root);
    }
    if args.readme {
        return update_readme(root);
    }
    if args.dropin {
        let facts = dropin::Facts {
            commit: commit(root, args.commit.as_deref()),
            llvm: llvm_version(args.llvm.llvm_root.as_deref()),
            cpu: cpu_name()?,
        };
        let relative = dropin::run(root, args.repetitions, &facts)?;
        println!("wrote the rows of the drop-in sort to {relative}");
        return update_readme(root);
    }
    if let Some(folder) = &args.against {
        return against(root, folder, args.repetitions);
    }
    let target = crate::target_dir(root);
    let layouts = Layouts::build(root, &target, "sortnet-bench", "sortnet-bench", &[])?;
    let options = args.benchmark_options();
    let processes = in_turns(layouts.programs(), |program, turn| {
        let mut options = options.clone();
        options.extend(["--seed".to_string(), turn.seed.to_string()]);
        columns::printed_rows(
            &run_pinned(root, program, &options, None)?,
            &columns::names(&columns::MEASURED),
        )
    })?;
    let mut measured = Vec::new();
    for (mut row, report) in over_processes(&processes)? {
        if let Some(report) = report {
            if report.unsteady() {
                anstream::eprintln!(
                    "warn: {} moved so much between the processes that the machine was busy. \
                     Time the row again",
                    row[..columns::KEY.len()].join(" ")
                );
            }
            row.splice(columns::KEY.len().., columns::times(&report));
        }
        measured.push(row);
    }
    // The facts stand in the order of [`columns::RUN_FACTS`], which a results file holds
    // after the fields of [`columns::MEASURED`].
    let facts: [String; columns::RUN_FACTS.len()] = [
        commit(root, args.commit.as_deref()),
        llvm_version(args.llvm.llvm_root.as_deref()),
        cpu_name()?,
        today(),
        PROCESSES.to_string(),
    ];
    let relative = results_file_for(&facts[2], &measured);
    let mut rows = measured.clone();
    for row in &mut rows {
        row.extend(facts.iter().cloned());
    }
    store(
        root,
        &relative,
        &columns::names(&columns::STORED),
        key,
        rows,
    )?;
    print!("{}", table(&measured, Cell::Middle));
    print!("{}", table(&measured, Cell::Mean));
    println!("wrote {} rows to {relative}", measured.len());
    // The tables in `README.md` count the plain sorts of the focus set of
    // `docs/design.md`, which a key-value run does not measure. The run stores the rows
    // of the run and leaves the tables to a run that measured the plain sorts.
    if key_value_run(&measured) {
        return Ok(());
    }
    update_readme(root)
}

/// One row that the timing program printed: the columns of the row, and the report over the
/// processes when every process timed the row.
type Reported = (Vec<String>, Option<Report>);

/// `over_processes` returns the rows of the first process of `processes`, each with the
/// report of the times that the processes give the row. The time of a process is the
/// fastest repetition, the column behind the columns that name a row. A row without a time,
/// such as a type that a library does not sort, has no report. All processes print equal
/// rows in one order, and another row stops the run.
fn over_processes(processes: &[Vec<Vec<String>>]) -> Result<Vec<Reported>, String> {
    const NAME: usize = columns::KEY.len();
    let Some(first) = processes.first() else {
        return Ok(Vec::new());
    };
    if let Some(other) = processes.iter().find(|rows| rows.len() != first.len()) {
        return Err(format!(
            "one process printed {} rows and another process {}",
            first.len(),
            other.len()
        ));
    }
    let report = |(place, row): (usize, &Vec<String>)| {
        let mut times = Vec::with_capacity(processes.len());
        for process in processes {
            let other = &process[place];
            if other[..NAME] != row[..NAME] {
                return Err(format!(
                    "one process printed {} where another process printed {}",
                    row[..NAME].join(" "),
                    other[..NAME].join(" ")
                ));
            }
            times.extend(other[NAME].parse::<f64>());
        }
        let complete = times.len() == processes.len();
        Ok((row.clone(), complete.then(|| Report::of(&mut times))))
    };
    first.iter().enumerate().map(report).collect()
}

/// `against` compares the drop-in sort of the checkout `root` with the drop-in sort of the
/// checkout in `folder`, and prints the tables of the program `noise`. Both checkouts build
/// with the compiler of the run. A `folder` that is `root` gives one version of the code, and
/// the tables then show the noise of the machine.
fn against(root: &Path, folder: &Path, repetitions: u32) -> Result<(), String> {
    let absolute = |path: &Path| {
        std::path::absolute(path).map_err(|e| format!("{} is no path: {e}", path.display()))
    };
    let real =
        |path: &Path| std::fs::canonicalize(path).map_err(|e| format!("{}: {e}", path.display()));
    let target = absolute(&crate::target_dir(root))?;
    let build = |root: &Path, target: &Path| {
        let light = ["--no-default-features"];
        Layouts::build(root, target, "sortnet-bench", "longsort", &light)
    };
    let first = build(root, &target)?;
    let csv = target.join("layouts").join("against.csv");
    let mut options = vec![
        "--first".to_string(),
        first.folder().display().to_string(),
        "--csv".to_string(),
        csv.display().to_string(),
        "--repetitions".to_string(),
        repetitions.to_string(),
    ];
    if real(folder)? != real(root)? {
        // `CARGO_TARGET_DIR` names one folder for every checkout, and in one folder the
        // builds of the two checkouts would replace each other.
        let folder = absolute(folder)?;
        let other = folder.join("target");
        if other == target {
            return Err(format!(
                "the two checkouts share the target folder {}. Unset CARGO_TARGET_DIR",
                target.display()
            ));
        }
        let second = build(&folder, &other)?;
        options.push("--second".to_string());
        options.push(second.folder().display().to_string());
    }
    build_release(
        root,
        "sortnet-bench",
        &["--no-default-features", "--bin", "noise"],
    )?;
    let noise = target
        .join("release")
        .join(format!("noise{}", std::env::consts::EXE_SUFFIX));
    print!("{}", run_pinned(root, &noise, &options, None)?);
    println!("wrote every timing to {}", csv.display());
    Ok(())
}

/// `results_file` returns the path of the results file of processor `cpu`,
/// relative to the repository root, such as
/// `bench/results/xeon-w5-2455x.csv`. The file of the plain sorts takes the name of
/// the core type that ran the timing, because the two kinds of core of a big.LITTLE
/// machine keep two files.
fn results_file(cpu: &str) -> String {
    format!("{RESULTS_DIR}/{}.csv", file_name(cpu))
}

/// The front of the `implementation` column of a row of the key-value family of design
/// decision D18. A row of the family carries a second array beside the keys of the row,
/// so the row measures another job from a plain sort and keeps a file of the family.
const KV_IMPLEMENTATION: &str = "sortnet-kv-";

/// The word that tells the results file of the key-value family from the results file
/// of the plain sorts of that processor.
const KV_SUFFIX: &str = "-kv";

/// `in_key_value_family` tells whether a row with the given `implementation` belongs to
/// the key-value family of design decision D18: a row of the family, a baseline
/// of the family (Rust's comparison sort of pairs and the two key-value programs of
/// x86-simd-sort), or the control of the family, which is a plain sort.
fn in_key_value_family(implementation: &str) -> bool {
    implementation.starts_with(KV_IMPLEMENTATION)
        || implementation.starts_with("x86-simd-sort-")
        || implementation.starts_with("rust-sort_unstable_by_key")
        || implementation == "sortnet-avx512-control"
}

/// `key_value_run` tells whether `measured` holds the key-value family alone, which is
/// what a run of `--filter kv` measures. A run that also measured a plain sort, such
/// as a run with no filter, is not a key-value run: the rows of such a run keep going to
/// the file of the plain sorts.
fn key_value_run(measured: &[Vec<String>]) -> bool {
    let implementations = || {
        measured
            .iter()
            .map(|row| printed(row, Column::Implementation))
    };
    implementations().any(|implementation| implementation.starts_with(KV_IMPLEMENTATION))
        && implementations().all(in_key_value_family)
}

/// `results_file_for` returns the results file of a run that measured `measured`, the
/// one rule on either architecture: the file of the key-value family when the run
/// measured the family alone, and the file of the plain sorts of the processor
/// otherwise. A row of the family is not a row of the plain sorts of the element type
/// and size of the row, so the two families keep two files and do not overwrite one
/// another.
fn results_file_for(cpu: &str, measured: &[Vec<String>]) -> String {
    if key_value_run(measured) {
        return format!("{RESULTS_DIR}/{}{KV_SUFFIX}.csv", file_name(cpu));
    }
    results_file(cpu)
}

/// `build_release` builds `package` in release mode. `options` goes to cargo, for example
/// the name of one program of the package.
pub(crate) fn build_release(root: &Path, package: &str, options: &[&str]) -> Result<(), String> {
    let status = Command::new(cargo())
        .args(["build", "--release", "--package", package])
        .args(options)
        .current_dir(root)
        .status()
        .map_err(|e| format!("cargo does not start: {e}"))?;
    if !status.success() {
        return Err(format!("the program {package} does not build"));
    }
    Ok(())
}

/// `run_pinned` runs `program` on one logical processor, at high priority, and returns
/// what the program printed to stdout. The progress of the program on stderr goes straight
/// to the terminal. `core` names the logical processor, and without `core` the run takes
/// the core of [`pin`]. A machine shared between several runs keeps two runs off one
/// processor that way. `run_pinned` fails when the program fails, and stops the program
/// when the program runs past [`RUN_LIMIT`].
pub(crate) fn run_pinned(
    root: &Path,
    program: &Path,
    args: &[String],
    core: Option<u32>,
) -> Result<String, String> {
    let name = program.file_stem().unwrap_or_default().to_string_lossy();
    if args.iter().any(|arg| arg.contains([' ', '\'', '"'])) {
        return Err("a benchmark argument must not hold spaces or quotes".to_string());
    }
    // The program writes the rows to the file on both systems. A pipe would fill the
    // buffer of the pipe on a long run and leave the child blocked with no way for the
    // wait to notice.
    let file = program.with_file_name(format!("{name}-output.csv"));
    let limit = RUN_LIMIT.as_secs();
    let stopped =
        || format!("{name} ran for {limit} s without finishing, so xtask stopped the program");
    let (status, output) = if cfg!(windows) {
        // A process inherits the affinity of the process that starts the process, so
        // PowerShell pins the PowerShell process first. Start-Process reports the exit
        // code, which `cmd /C start /WAIT` does not pass on, but Start-Process writes
        // stdout only to a file. The wait polls `HasExited` rather than calling
        // `WaitForExit` with a time out: on a process that `Start-Process` returned,
        // that method comes back true while the program is still running, and the exit
        // code that `Start-Process` then reports is not yet there.
        let arguments = if args.is_empty() {
            String::new()
        } else {
            format!("-ArgumentList '{}'", args.join(" "))
        };
        let mask = affinity_mask(core.unwrap_or(PINNED_CORE as u32));
        let script = format!(
            "$ErrorActionPreference = 'Stop'\n\
             [System.Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity = [IntPtr]{mask}\n\
             $p = Start-Process -FilePath '{program}' {arguments} -NoNewWindow -PassThru -RedirectStandardOutput '{file}'\n\
             $null = $p.Handle\n\
             $p.PriorityClass = 'High'\n\
             $end = (Get-Date).AddMilliseconds({limit_ms})\n\
             while (-not $p.HasExited -and (Get-Date) -lt $end) {{ Start-Sleep -Milliseconds 50 }}\n\
             if (-not $p.HasExited) {{ try {{ $null = $p.Kill() }} catch {{ }}; exit 124 }}\n\
             $p.WaitForExit()\n\
             exit $p.ExitCode\n",
            program = program.display(),
            file = file.display(),
            limit_ms = RUN_LIMIT.as_millis(),
        );
        let status = Command::new("powershell")
            .args(["-NoProfile", "-NonInteractive", "-Command", &script])
            .current_dir(root)
            .status()
            .map_err(|e| format!("powershell does not start: {e}"))?;
        let output = std::fs::read(&file).unwrap_or_default();
        (status, output)
    } else {
        let pin = pin()?;
        let core = core.unwrap_or(pin.core).to_string();
        let log = std::fs::File::create(&file).map_err(|e| format!("{}: {e}", file.display()))?;
        let mut child = Command::new("taskset")
            .args(["--cpu-list", &core])
            .arg(program)
            .args(args)
            .current_dir(root)
            .stdout(Stdio::from(log))
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|e| format!("taskset does not start: {e}"))?;
        let deadline = Instant::now() + RUN_LIMIT;
        loop {
            match child
                .try_wait()
                .map_err(|e| format!("cannot wait for {}: {e}", program.display()))?
            {
                Some(status) => break (status, std::fs::read(&file).unwrap_or_default()),
                None if Instant::now() >= deadline => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(stopped());
                }
                None => std::thread::sleep(Duration::from_millis(5)),
            }
        }
    };
    if status.code() == Some(124) {
        return Err(stopped());
    }
    if !status.success() {
        return Err(format!("{} failed: {status}", program.display()));
    }
    String::from_utf8(output)
        .map(|text| text.replace("\r\n", "\n"))
        .map_err(|_| "the benchmark program wrote non-UTF-8".to_string())
}

/// `key` returns the columns of `row` that identify the measurement of the row, which
/// are the columns of [`columns::KEY`].
fn key(row: &[String]) -> Result<Key, String> {
    let size = stored(row, Column::Size)
        .parse()
        .map_err(|_| format!("the size {} is not a number", stored(row, Column::Size)))?;
    Ok((
        stored(row, Column::Element).to_string(),
        size,
        stored(row, Column::Order).to_string(),
        stored(row, Column::Implementation).to_string(),
        stored(row, Column::Mode).to_string(),
    ))
}

/// `parse_results` reads a results file. The first line of the file must hold exactly
/// [`columns::STORED`].
fn parse_results(text: &str) -> Result<Results, String> {
    by_key(
        columns::stored_rows(text, &columns::names(&columns::STORED))?,
        key,
    )
}

/// `by_key` returns `rows` by the measurement that `key` reads off a row. A later row of a
/// measurement takes the place of an earlier row.
fn by_key<K: Ord>(
    rows: Vec<Vec<String>>,
    key: impl Fn(&[String]) -> Result<K, String>,
) -> Result<BTreeMap<K, Vec<String>>, String> {
    rows.into_iter().map(|row| Ok((key(&row)?, row))).collect()
}

/// `store` writes `measured` into the results file `relative` of the repository `root`,
/// whose header line names `columns`. A row that measures what a row of the file measures,
/// as `key` tells, takes the place of that row, and every other row of the file stays.
fn store<K: Ord>(
    root: &Path,
    relative: &str,
    columns: &[&str],
    key: impl Fn(&[String]) -> Result<K, String>,
    measured: Vec<Vec<String>>,
) -> Result<(), String> {
    let path = root.join(relative);
    let mut rows = match crate::files::read_file_if_there(&path)? {
        Some(text) => {
            columns::stored_rows(&text, columns).map_err(|e| format!("{relative}: {e}"))?
        }
        None => Vec::new(),
    };
    rows.extend(measured);
    let rows = by_key(rows, key).map_err(|e| format!("{relative}: {e}"))?;
    crate::files::write_file(columns::stored_text(columns, rows.values()), &path)
}

/// The 95% half width of a mean, in units of the standard deviation of the samples:
/// Student's t for the two-sided 95% interval and 15 degrees of freedom, which is the
/// number of processes less one.
const STUDENT_T: f64 = 2.131;
const _: () = assert!(PROCESSES == 16, "STUDENT_T belongs to 16 processes");

/// Which time of a row a printed table puts in the cells of the table.
#[derive(Clone, Copy)]
enum Cell {
    /// The middle of the processes, the number that repeats best from run to run.
    Middle,
    /// The mean of the processes, with the half width of the 95% interval of the
    /// mean. The width shows the spread of the processes, so a comparison of two rows
    /// can say whether the difference of the rows is bigger than the noise.
    Mean,
}

/// `table` lays out the ascending rows of `measured`, each timed in [`PROCESSES`] processes,
/// as a fixed-width table.
fn table(measured: &[Vec<String>], cell: Cell) -> String {
    let mut times: BTreeMap<(&str, u32, &str, &str), String> = BTreeMap::new();
    let mut shapes = Vec::new();
    for row in measured
        .iter()
        .filter(|row| printed(row, Column::Order) == "ascending")
    {
        let element = printed(row, Column::Element);
        let implementation = printed(row, Column::Implementation);
        let mode = printed(row, Column::Mode);
        let Ok(size) = printed(row, Column::Size).parse::<u32>() else {
            continue;
        };
        let time = match cell {
            Cell::Middle => printed(row, Column::MedianNs).to_string(),
            Cell::Mean => interval(printed(row, Column::MeanNs), printed(row, Column::SdNs)),
        };
        times.insert((element, size, implementation, mode), time);
        if !shapes.contains(&(element, size)) {
            shapes.push((element, size));
        }
    }
    shapes.sort_by_key(|&(element, size)| {
        (
            TABLE_ELEMENTS
                .iter()
                .position(|&e| e == element)
                .unwrap_or(TABLE_ELEMENTS.len()),
            element,
            size,
        )
    });
    // The code names the two baselines of the architecture: Rust's own sort and Intel's
    // library. A column of the listings of the project takes the name of the CPU feature
    // set whose listing the column shows, by the rule that the benchmark program also
    // uses to name the row that timed a listing.
    let mut columns: Vec<(String, String, &str)> = vec![
        ("sort".to_string(), RUST_SORT.to_string(), "throughput"),
        ("avx512".to_string(), listing("avx512"), "throughput"),
        ("xss".to_string(), XSS_SORT.to_string(), "throughput"),
        ("avx512 lat".to_string(), listing("avx512"), "latency"),
        ("xss lat".to_string(), XSS_SORT.to_string(), "latency"),
        ("avx2".to_string(), listing("avx2"), "throughput"),
        ("sse4.2".to_string(), listing("sse42"), "throughput"),
    ];
    // The Arm rows of design decision D23 join the table in the run that measured the
    // Arm feature sets, because a column of dashes would say nothing on the other
    // architecture: the two feature sets and Google Highway's VQSort, the baseline
    // that the library gives. The columns above stay in place.
    let mut timed = vec![
        ("neon", listing("neon")),
        ("sve2", listing("sve2")),
        ("vqsort", VQSORT.to_string()),
    ];
    timed.retain(|(_, implementation)| {
        measured
            .iter()
            .any(|row| printed(row, Column::Implementation) == implementation.as_str())
    });
    for (title, implementation) in timed {
        columns.push((title.to_string(), implementation.clone(), "throughput"));
        columns.push((format!("{title} lat"), implementation, "latency"));
    }
    let mut width = 11;
    for time in times.values() {
        width = width.max(time.len());
    }
    let head = match cell {
        Cell::Middle => format!(
            "\nNanoseconds per ascending sort, the middle of {PROCESSES} processes. \
             \"lat\" is the latency mode,\nthe other columns the throughput mode. xss is \
             Intel's x86-simd-sort, vqsort Google Highway's VQSort.\n\n"
        ),
        Cell::Mean => format!(
            "\nThe rows of the first table again, with the mean of the {PROCESSES} processes with \
             the half width of its\n95% interval, so \"80.9 ±3.2\". A difference between two \
             rows means something only when the\ndifference is larger than both widths. A few \
             slow processes move the mean and not the middle,\nso the middle is the better \
             cell for a row with a large width.\n\n"
        ),
    };
    let mut text = String::from(&head);
    text.push_str(&format!("{:<8}{:>5}", "element", "size"));
    for (title, _, _) in &columns {
        text.push_str(&format!("{title:>width$}"));
    }
    text.push('\n');
    let mut previous = "";
    for (element, size) in shapes {
        if !previous.is_empty() && previous != element {
            text.push('\n');
        }
        previous = element;
        text.push_str(&format!("{element:<8}{size:>5}"));
        for (_, implementation, mode) in &columns {
            let time = times
                .get(&(element, size, implementation.as_str(), mode))
                .map_or("-", String::as_str);
            text.push_str(&format!("{time:>width$}"));
        }
        text.push('\n');
    }
    text
}

/// `interval` returns the mean of `mean` with the half width of the 95% interval of the
/// mean, from the standard deviation `sd` of [`PROCESSES`] times: [`STUDENT_T`] times the
/// standard deviation over the square root of the count.
fn interval(mean: &str, sd: &str) -> String {
    let (Ok(mean), Ok(sd)) = (mean.parse::<f64>(), sd.parse::<f64>()) else {
        return String::from("-");
    };
    let width = STUDENT_T * sd / (PROCESSES as f64).sqrt();
    format!("{mean:.1} ±{width:.1}")
}

/// `update_readme` writes the tables of the focus set, made from the results files
/// below `root` that [`README_TABLES`] names, between the two marker lines of
/// `README.md`. `update_readme` reads the files as the files stand, so a run that has
/// stored the rows of the run shows the rows, and a run on a processor of no table
/// changes nothing.
fn update_readme(root: &Path) -> Result<(), String> {
    let path = root.join(README);
    let text = crate::files::read_file(&path)?;
    let updated = replace_between_markers(&text, &readme_tables(root)?)
        .map_err(|e| format!("{README}: {e}"))?;
    if updated == text {
        println!("the tables in {README} are up to date");
    } else {
        crate::files::write_file(updated, &path)?;
        println!("updated the tables in {README}");
    }
    Ok(())
}

/// `replace_between_markers` returns `readme` with the text between [`README_START`] and
/// [`README_END`] replaced by `table`. Each marker must stand exactly once in `readme`,
/// the start before the end, so a run never writes into the wrong part of the file. The
/// table goes in with LF line ends, which `.gitattributes` gives `README.md` on every
/// checkout, so a run that changes no value writes byte-identical text again.
fn replace_between_markers(readme: &str, table: &str) -> Result<String, String> {
    for marker in [README_START, README_END] {
        let count = readme.matches(marker).count();
        if count != 1 {
            return Err(format!(
                "the line {marker:?} stands {count} times, not once"
            ));
        }
    }
    readme
        .split_once(README_START)
        .and_then(|(head, rest)| Some((head, rest.split_once(README_END)?.1)))
        .map(|(head, tail)| format!("{head}{README_START}\n\n{table}\n{README_END}{tail}"))
        .ok_or_else(|| format!("the line {README_END:?} stands before the start line"))
}

/// The side of the column that a cell of the `README.md` table sits against.
#[derive(Clone, Copy)]
enum Alignment {
    /// The cell starts at the left of the column: the name of an element type.
    Left,
    /// The cell ends at the right of the column: every number, so that the digits
    /// of a column stand under one another.
    Right,
}

/// The fewest characters of a column of the `README.md` table. Three dashes are the
/// shortest cell that makes the separator row a table to Markdown, so a column stays
/// three characters wide even when no cell of the column is longer.
const MIN_COLUMN_WIDTH: usize = 3;

/// One column of the table while the table is laid out: the alignment of the cells of
/// the column, and the width to which the layout pads the cells.
struct TableColumn {
    alignment: Alignment,
    width: usize,
}

impl TableColumn {
    /// `cell` returns `value` inside the width of the column.
    fn cell(&self, value: &str) -> String {
        let width = self.width;
        match self.alignment {
            Alignment::Left => format!("{value:<width$}"),
            Alignment::Right => format!("{value:>width$}"),
        }
    }

    /// `separator` returns the cell that the separator row of Markdown puts in the
    /// column: the dashes that make the row a table, with the colon at the side the
    /// cells sit against.
    fn separator(&self) -> String {
        match self.alignment {
            Alignment::Left => "-".repeat(self.width),
            Alignment::Right => format!("{}:", "-".repeat(self.width - 1)),
        }
    }
}

/// `markdown_table` returns the Markdown source of a table: the heading row, the
/// separator row below the heading row, and one row per entry of `rows`. Every cell is
/// padded to the width of the column of the cell, which is the widest of the heading,
/// the cells, and [`MIN_COLUMN_WIDTH`], so that the columns line up in the plain text
/// and a run that changes no number writes byte-identical text again.
fn markdown_table(columns: &[(&str, Alignment)], rows: &[Vec<String>]) -> String {
    let mut layout: Vec<TableColumn> = columns
        .iter()
        .map(|(heading, alignment)| TableColumn {
            alignment: *alignment,
            width: heading.chars().count().max(MIN_COLUMN_WIDTH),
        })
        .collect();
    for row in rows {
        assert_eq!(row.len(), layout.len(), "a row needs one cell per column");
        for (column, cell) in layout.iter_mut().zip(row) {
            column.width = column.width.max(cell.chars().count());
        }
    }
    let headings: Vec<&str> = columns.iter().map(|(heading, _)| *heading).collect();
    let separators: Vec<String> = layout.iter().map(TableColumn::separator).collect();
    let mut text = table_line(headings.iter().copied(), &layout);
    text.push('\n');
    text.push_str(&table_line(separators.iter().map(String::as_str), &layout));
    text.push('\n');
    for row in rows {
        text.push_str(&table_line(row.iter().map(String::as_str), &layout));
        text.push('\n');
    }
    text
}

/// `table_line` returns one row of a Markdown table: every cell padded to the width
/// of the column of the cell, with a pipe on both sides of the row.
fn table_line<'a>(cells: impl Iterator<Item = &'a str>, layout: &[TableColumn]) -> String {
    let mut line = String::from("|");
    for (cell, column) in cells.zip(layout) {
        line.push(' ');
        line.push_str(&column.cell(cell));
        line.push_str(" |");
    }
    line
}

/// `mean_with_deviation` returns the cell of the `README.md` table for a row whose
/// repetitions have the mean `mean` and the sample standard deviation `sd`, as in
/// `6.09 ± 0.03`. `mean_with_deviation` returns `None` for a row that holds no pair of
/// mean and standard deviation.
fn mean_with_deviation(mean: &str, sd: &str) -> Option<String> {
    let (Ok(mean), Ok(sd)) = (mean.parse::<f64>(), sd.parse::<f64>()) else {
        return None;
    };
    Some(sortnet_testkit::timing::mean_and_sd(mean, sd))
}

/// One comparison that the section "Speed" of `README.md` shows: the listings of one
/// CPU feature set of the project against the library sort that is the baseline of the
/// architecture.
struct Comparison {
    /// The name the feature set carries in a folder of `generated/asm/`.
    feature_set: &'static str,
    /// The name of the feature set as a reader knows the feature set.
    feature_set_title: &'static str,
    /// The `implementation` column of the rows of the baseline.
    baseline: &'static str,
    /// The name of the baseline as a reader knows the baseline.
    baseline_title: &'static str,
}

/// The tables of the section "Speed" of `README.md`, in order: the name of the results
/// file of the processor that a table times, and the comparison that the table shows.
/// The section shows the processors that the project times, whatever machine writes the
/// section. A run on another processor therefore stores the rows of the run and leaves
/// the section alone.
const README_TABLES: [(&str, Comparison); 2] = [
    (
        "xeon-w5-2455x",
        Comparison {
            feature_set: "avx512",
            feature_set_title: "AVX-512",
            baseline: XSS_SORT,
            baseline_title: "x86-simd-sort",
        },
    ),
    (
        "cortex-x925",
        Comparison {
            feature_set: "sve2",
            feature_set_title: "SVE2",
            baseline: VQSORT,
            baseline_title: "Highway VQSort",
        },
    ),
];

/// `readme_tables` returns the text for `README.md`: one table for every entry of
/// [`README_TABLES`] whose results file stands below `root` and holds a time of the
/// focus set, in that order. A results file that does not exist adds no table.
fn readme_tables(root: &Path) -> Result<String, String> {
    let mut tables = dropin::readme_tables(root)?;
    for (name, comparison) in &README_TABLES {
        let source = format!("{RESULTS_DIR}/{name}.csv");
        let Ok(text) = std::fs::read_to_string(root.join(&source)) else {
            continue;
        };
        let results = parse_results(&text).map_err(|e| format!("{source}: {e}"))?;
        tables.extend(readme_table(&results, &source, comparison));
    }
    Ok(tables.join("\n"))
}

/// `readme_table` returns the text of one table of `README.md`: a heading that names
/// the comparison, the processor, the commit of the code that the run timed, the
/// results file, and a table of the focus set. A commit tells a reader which code a
/// time belongs to, which a date does not. The commit stands as the results file
/// holds the commit, so a run on a tree with uncommitted changes shows the `+dirty`
/// mark of the run. The table gives the mean of the repetitions of the code of the
/// project and of the baseline in the throughput mode, each with the standard
/// deviation of the repetitions. The deviation lets a reader judge whether two times
/// differ by more than the noise of the run. The latency mode stays in the results
/// file, and the text beside the table names the cells where the latency mode changes
/// which of the two sorts takes less time. Every fact comes from `results`, so the
/// text changes only when the results file does. A measurement that `results` lacks
/// shows as `-`, and a file that holds no time of the comparison gives no table at all.
fn readme_table(results: &Results, source: &str, comparison: &Comparison) -> Option<String> {
    let mut cpus = BTreeSet::new();
    let mut commits = BTreeSet::new();
    let mut time = |element: &str, size: u32, implementation: &str, mode: &str| {
        let key = (
            element.to_string(),
            size,
            "ascending".to_string(),
            implementation.to_string(),
            mode.to_string(),
        );
        let row = results.get(&key)?;
        let cell = mean_with_deviation(stored(row, Column::MeanNs), stored(row, Column::SdNs))?;
        cpus.insert(stored(row, Column::Cpu).to_string());
        commits.insert(format!("`{}`", stored(row, Column::Commit)));
        Some(cell)
    };
    let mut rows: Vec<Vec<String>> = Vec::new();
    let ours = listing(comparison.feature_set);
    for element in FOCUS_ELEMENTS {
        for size in FOCUS_SIZES {
            let mut cells = vec![format!("`{element}`"), size.to_string()];
            for implementation in [ours.as_str(), comparison.baseline] {
                cells.push(
                    time(element, size, implementation, "throughput").unwrap_or("-".to_string()),
                );
            }
            rows.push(cells);
        }
    }
    let Comparison {
        feature_set_title,
        baseline_title,
        ..
    } = comparison;
    let columns = [
        ("Type", Alignment::Left),
        ("Size", Alignment::Right),
        ("sortnet-mlir", Alignment::Right),
        (*baseline_title, Alignment::Right),
    ];
    let title = format!("{feature_set_title} against {baseline_title}");
    let table = markdown_table(&columns, &rows);
    measured_table(&title, &cpus, &commits, source, &table)
}

/// `measured_table` returns the text of one table of the section "Speed" of `README.md`:
/// the heading `title`, the processors and the commits of the times, the results file
/// `source`, and `table`. A file that holds no time of the table names no commit and gives
/// no table at all.
fn measured_table(
    title: &str,
    cpus: &BTreeSet<String>,
    commits: &BTreeSet<String>,
    source: &str,
    table: &str,
) -> Option<String> {
    if commits.is_empty() {
        return None;
    }
    let joined = |names: &BTreeSet<String>| {
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        names.join(" and ")
    };
    let (processor, commit) = (joined(cpus), joined(commits));
    Some(format!(
        "**{title}**\n\
         \n\
         - Processor: {processor}\n\
         - Measured at commit: {commit}\n\
         - All measurements: [`{source}`]({source})\n\
         \n\
         {table}"
    ))
}

/// `settled` returns the column that holds the time of a stored `row`. The middle of
/// several processes repeats best. A row of one process holds repetitions, and the fastest
/// repetition is the least disturbed one.
fn settled(row: &[String]) -> Column {
    if stored(row, Column::Processes) == "1" {
        Column::MinNs
    } else {
        Column::MedianNs
    }
}

/// `compare` prints every measurement whose time, the column of [`settled`], changed by
/// more than [`NOISE`] against the results file in the last commit.
fn compare(root: &Path) -> Result<(), String> {
    let relative = results_file(&cpu_name()?);
    let path = root.join(&relative);
    let text = crate::files::read_file(&path)?;
    let new = parse_results(&text).map_err(|e| format!("{relative}: {e}"))?;
    let committed = run_command(
        Path::new("git"),
        &["show", &format!("HEAD:{relative}")],
        b"",
        Some(root),
    )
    .map_err(|_| format!("the last commit holds no {relative} to compare with"))?;
    let old =
        parse_results(&committed).map_err(|e| format!("{relative} in the last commit: {e}"))?;
    let mut changes = Vec::new();
    for (key, row) in &new {
        let Some(before) = old.get(key) else { continue };
        let (Ok(now), Ok(then)) = (
            stored(row, settled(row)).parse::<f64>(),
            stored(before, settled(before)).parse::<f64>(),
        ) else {
            continue;
        };
        changes.push((now / then - 1.0, key, then, now));
    }
    let compared = changes.len();
    changes.retain(|change| change.0.abs() >= NOISE);
    changes.sort_by(|a, b| a.0.total_cmp(&b.0));
    println!(
        "{:<8}{:>5} {:<11}{:<20}{:<11}{:>10}{:>10}{:>9}",
        "element", "size", "order", "implementation", "mode", "before", "now", "change"
    );
    for (change, (element, size, order, implementation, mode), then, now) in &changes {
        println!(
            "{element:<8}{size:>5} {order:<11}{implementation:<20}{mode:<11}{then:>10.3}{now:>10.3}{:>8.1}%",
            change * 100.0
        );
    }
    println!(
        "{} of {compared} measurements changed by {:.0}% or more against the last commit",
        changes.len(),
        NOISE * 100.0
    );
    Ok(())
}

/// `commit` returns the short hash of the last commit, with `+dirty` when a tracked
/// file has changes. The `--commit` option names the commit of the run, given here as
/// `named`, and wins over git: a copy of the tree timed on another machine can hold
/// no git metadata, and the results file then still says which code the run timed. An
/// empty value names no commit, so git decides.
fn commit(root: &Path, named: Option<&str>) -> String {
    if let Some(commit) = named.filter(|commit| !commit.is_empty()) {
        return commit.to_string();
    }
    let git = Path::new("git");
    let Ok(hash) = run_command(git, &["rev-parse", "--short=12", "HEAD"], b"", Some(root)) else {
        return "none".to_string();
    };
    let dirty = run_command(
        git,
        &["status", "--porcelain", "--untracked-files=no"],
        b"",
        Some(root),
    )
    .is_ok_and(|status| !status.trim().is_empty());
    format!("{}{}", hash.trim(), if dirty { "+dirty" } else { "" })
}

/// `llvm_version` returns the version of the LLVM toolchain that the
/// `--llvm-root` option of the run names, or `unknown` when the toolchain is
/// missing.
fn llvm_version(llvm_root: Option<&Path>) -> String {
    Toolchain::find(llvm_root)
        .and_then(|toolchain| toolchain.run("llvm-config", &["--version"], b""))
        .map(|text| text.trim().to_string())
        .unwrap_or_else(|_| "unknown".to_string())
}

/// `cpu_name` returns the name of the core type that a timed run of the machine
/// runs on, such as `Intel(R) Xeon(R) w5-2455X` or `Cortex-X925`, without commas.
pub(crate) fn cpu_name() -> Result<String, String> {
    Ok(pin()?.name.replace(',', " "))
}

/// The core one timed run runs on, and the name of the core type of the core.
struct Pin {
    /// The core number `taskset --cpu-list` takes.
    core: u32,
    /// The name of the core type, which a results file keeps in the `cpu` column.
    name: String,
}

/// `pin` returns the core `run_pinned` pins the timed program to, with the name
/// of the core type that then runs the timed program.
///
/// An x86 machine has cores of one kind, so the run takes [`PINNED_CORE`]. A
/// big.LITTLE Arm machine has two kinds of core, and a row of nanoseconds means
/// nothing until the reader knows which kind produced the row, so the Arm path reads
/// the cores from sysfs, keeps the fastest core, and names the fastest core.
fn pin() -> Result<Pin, String> {
    if !cfg!(windows) && cfg!(target_arch = "aarch64") {
        let core = fastest_core()?;
        return Ok(Pin {
            core,
            name: arm_core_name(core)?,
        });
    }
    let name = if cfg!(windows) {
        windows_name()?
    } else {
        linux_name()?
    };
    Ok(Pin {
        core: PINNED_CORE as u32,
        name,
    })
}

/// `windows_name` returns the processor name that the registry holds, such as
/// `Intel(R) Xeon(R) w5-2455X`.
fn windows_name() -> Result<String, String> {
    let key = r"HKLM\HARDWARE\DESCRIPTION\System\CentralProcessor\0";
    let text = run_command(
        Path::new("reg"),
        &["query", key, "/v", "ProcessorNameString"],
        b"",
        None,
    )?;
    text.lines()
        .find_map(|line| {
            line.split_once("REG_SZ")
                .map(|(_, name)| name.trim().to_string())
        })
        .ok_or_else(|| "the processor name is unknown".to_string())
}

/// `linux_name` returns the `model name` line of `/proc/cpuinfo`, which an x86
/// kernel writes and an Arm kernel does not. The Arm path names the core by the part
/// number instead ([`arm_core_name`]).
fn linux_name() -> Result<String, String> {
    let read = std::fs::read_to_string("/proc/cpuinfo").ok();
    read.as_deref()
        .and_then(|text| {
            text.lines()
                .find_map(|line| {
                    line.strip_prefix("model name")
                        .and_then(|rest| rest.split_once(':'))
                })
                .map(|(_, name)| name.trim().to_string())
        })
        .ok_or_else(|| "the processor name is unknown".to_string())
}

/// `fastest_core` returns the online core that boosts to the highest frequency,
/// which on a big.LITTLE machine is a core of the big type: the NVIDIA GB10 runs the
/// Cortex-X925 cores to 3.9 GHz and the Cortex-A725 cores to 2.8 GHz. `fastest_core`
/// fails when no core reports a frequency, because a row timed on a small core must
/// not read like a row timed on a big core.
fn fastest_core() -> Result<u32, String> {
    const ONLINE: &str = "/sys/devices/system/cpu/online";
    let list = crate::files::read_file(Path::new(ONLINE))?;
    let mut fastest: Option<(u64, u32)> = None;
    for core in cpu_list(list.trim())? {
        let path = format!("/sys/devices/system/cpu/cpu{core}/cpufreq/cpuinfo_max_freq");
        let Ok(text) = std::fs::read_to_string(&path) else {
            continue;
        };
        let Ok(kilohertz) = text.trim().parse::<u64>() else {
            continue;
        };
        // The comparison stays strict, so the lowest core number wins a tie and
        // the choice does not depend on the order of the list.
        if fastest.is_none_or(|(top, _)| kilohertz > top) {
            fastest = Some((kilohertz, core));
        }
    }
    fastest
        .map(|(_, core)| core)
        .ok_or_else(|| "no core reports a maximum frequency".to_string())
}

/// `cpu_list` returns the core numbers of a Linux core list, such as the `0-3,8`
/// that `/sys/devices/system/cpu/online` holds.
fn cpu_list(list: &str) -> Result<Vec<u32>, String> {
    let mut cores = Vec::new();
    for part in list.split(',') {
        let (first, last) = part.split_once('-').unwrap_or((part, part));
        let (Ok(first), Ok(last)) = (first.trim().parse::<u32>(), last.trim().parse::<u32>())
        else {
            return Err(format!("{part} is not a core or a range of cores"));
        };
        if first > last {
            return Err(format!("{part} counts down"));
        }
        cores.extend(first..=last);
    }
    Ok(cores)
}

/// `arm_core_name` returns the name of the core type of core `core`, read from
/// the `midr_el1` register value that the kernel reports for the core.
fn arm_core_name(core: u32) -> Result<String, String> {
    let path = format!("/sys/devices/system/cpu/cpu{core}/regs/identification/midr_el1");
    let text = crate::files::read_file(Path::new(&path))?;
    let digits = text.trim().trim_start_matches("0x");
    u64::from_str_radix(digits, 16)
        .map(core_name)
        .map_err(|e| format!("{path} holds {text:?}, which is not a number: {e}"))
}

/// `core_name` names the core type that a `midr_el1` value describes. Bits 4 to
/// 15 hold the part number and the top byte the implementer. A part that the project
/// does not know, or a core of another implementer, gets the number of the part as the
/// name, rather than a borrowed name.
fn core_name(midr: u64) -> String {
    let part = (midr >> 4) & 0xfff;
    let known = ARM_CORES
        .iter()
        .find(|(number, _)| *number == part)
        .map(|&(_, name)| name);
    match known {
        Some(name) if (midr >> 24) & 0xff == ARM_IMPLEMENTER => name.to_string(),
        _ => format!("arm-part-{part:03x}"),
    }
}

/// `file_name` turns a processor name into the name of the results file of the
/// processor: `Intel(R) Xeon(R) w5-2455X` becomes `xeon-w5-2455x`.
pub(crate) fn file_name(cpu: &str) -> String {
    let lower = cpu.to_lowercase().replace("(r)", " ").replace("(tm)", " ");
    let words: Vec<String> = lower
        .split_whitespace()
        .take_while(|word| !word.starts_with('@'))
        .filter(|word| !matches!(*word, "intel" | "amd" | "cpu" | "processor"))
        .map(|word| {
            word.chars()
                .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
                .collect()
        })
        .collect();
    words.join("-")
}

/// `today` returns the date in UTC, as `YYYY-MM-DD`.
fn today() -> String {
    let seconds = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |since| since.as_secs());
    let (year, month, day) = civil_date((seconds / 86_400) as i64);
    format!("{year:04}-{month:02}-{day:02}")
}

/// `civil_date` turns a count of days since 1970-01-01 into a year, a month
/// and a day of the Gregorian calendar (Howard Hinnant's `civil_from_days`).
fn civil_date(days: i64) -> (i64, i64, i64) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let day_of_era = z.rem_euclid(146_097);
    let year_of_era =
        (day_of_era - day_of_era / 1460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let shifted_month = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * shifted_month + 2) / 5 + 1;
    let month = if shifted_month < 10 {
        shifted_month + 3
    } else {
        shifted_month - 9
    };
    let year = year_of_era + era * 400 + i64::from(month <= 2);
    (year, month, day)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The header line of a results file is a format that `--compare` and
    /// spreadsheets read (`docs/design-rules.md` rule 9).
    #[test]
    fn results_header_is_fixed() {
        assert_eq!(
            columns::header(&columns::STORED),
            "element,size,order,implementation,mode,min_ns,median_ns,mean_ns,sd_ns,\
             commit,llvm,cpu,date,processes"
        );
    }

    /// Writing a results file and reading the file back gives the rows again unchanged.
    /// A row may leave the mean and the standard deviation empty, and the round trip
    /// keeps the two fields empty.
    #[test]
    fn results_round_trip() {
        let text = format!(
            "{}\nu32,16,ascending,sortnet-avx512,throughput,2.100,2.300,2.250,0.080,abc,23.1.3,Intel Xeon,2026-11-13,16\n\
             u32,8,ascending,sortnet-avx512,latency,1.000,1.100,,,abc,23.1.3,Intel Xeon,2026-11-13,1\n",
            columns::header(&columns::STORED)
        );
        let results = parse_results(&text).unwrap();
        let written = columns::stored_text(&columns::names(&columns::STORED), results.values());
        // The rows sort by size as a number, so size 8 comes before size 16.
        let mut lines = written.lines().skip(1);
        assert!(lines.next().unwrap().starts_with("u32,8,"));
        assert_eq!(parse_results(&written).unwrap(), results);
    }

    /// The columns of the benchmark program are found by name, in any order, and a row
    /// comes back in the order that the results file keeps the columns in.
    #[test]
    fn measured_columns_found_by_name() {
        let text = "size,element,order,implementation,mode,sd_ns,median_ns,min_ns,mean_ns\n\
                    16,u32,ascending,x,latency,0.4,2.0,1.0,1.6\n";
        let rows = columns::printed_rows(text, &columns::names(&columns::MEASURED)).unwrap();
        assert_eq!(
            rows,
            vec![vec![
                "u32",
                "16",
                "ascending",
                "x",
                "latency",
                "1.0",
                "2.0",
                "1.6",
                "0.4"
            ]]
        );
    }

    /// The printed table keeps the seven x86 columns of the table and gains the two Arm
    /// feature sets of design decision D23 only in a run that measured the Arm rows, so
    /// one command reads well on both architectures.
    #[test]
    fn the_table_shows_the_arm_feature_sets_only_when_the_run_measured_them() {
        let x86 = table_header(&measured_rows(&["sortnet-avx512"]));
        for title in [
            "sort",
            "avx512",
            "xss",
            "avx512 lat",
            "xss lat",
            "avx2",
            "sse4.2",
        ] {
            assert!(x86.contains(title), "the column {title} is missing");
        }
        assert!(!x86.contains("neon") && !x86.contains("sve2"));

        let arm = table_header(&measured_rows(&["sortnet-neon", "sortnet-sve2"]));
        assert!(arm.contains("neon") && arm.contains("sve2 lat"));
    }

    /// The column of Google Highway's VQSort joins the table only in the run that timed
    /// the VQSort rows, so an x86 run keeps the columns of the x86 table and an Arm run
    /// shows the baseline beside the Arm rows.
    #[test]
    fn the_table_shows_the_vqsort_column_only_when_the_run_measured_it() {
        let x86 = table_header(&measured_rows(&["sortnet-avx512", "x86-simd-sort"]));
        assert!(!x86.contains("vqsort"), "the column is missing: {x86}");

        let arm = table_header(&measured_rows(&["sortnet-neon", "highway-vqsort"]));
        assert!(arm.contains("vqsort") && arm.contains("vqsort lat"));
    }

    /// `measured_rows` returns one ascending throughput row per implementation,
    /// in the shape [`columns::printed_rows`] returns.
    fn measured_rows(implementations: &[&str]) -> Vec<Vec<String>> {
        implementations
            .iter()
            .map(|&implementation| {
                [
                    "u32",
                    "16",
                    "ascending",
                    implementation,
                    "throughput",
                    "6.000",
                    "6.100",
                    "6.050",
                    "0.100",
                ]
                .map(str::to_string)
                .to_vec()
            })
            .collect()
    }

    /// `table_header` returns the title line of the printed table.
    fn table_header(measured: &[Vec<String>]) -> String {
        table(measured, Cell::Middle)
            .lines()
            .find(|line| line.starts_with("element"))
            .unwrap_or_default()
            .to_string()
    }

    /// A row over several processes holds the report of the fastest repetitions, one from
    /// each process, and a row that a library does not sort stays as printed.
    #[test]
    fn a_row_holds_one_time_of_every_process() {
        let process = |ns: &str| {
            let mut rows = measured_rows(&["sortnet-avx512", "x86-simd-sort"]);
            rows[0][columns::KEY.len()] = ns.to_string();
            rows[1][columns::KEY.len()].clear();
            rows
        };
        let processes = [process("4.0"), process("9.0"), process("5.0")];
        let rows = over_processes(&processes).expect("the processes print equal rows");
        let (name, report) = &rows[0];
        let report = report.expect("every process timed the row");
        assert_eq!(printed(name, Column::Implementation), "sortnet-avx512");
        assert_eq!(
            (report.fastest, report.middle, report.mean),
            (4.0, 5.0, 6.0)
        );
        assert_eq!(rows[1].0, processes[0][1]);
        assert!(rows[1].1.is_none(), "a row without a time has no report");
        assert!(over_processes(&[]).expect("no process, no row").is_empty());
    }

    /// Two processes that print other rows have no time in common, so the run stops instead
    /// of mixing the times of two rows.
    #[test]
    fn processes_that_print_other_rows_stop_the_run() {
        let one = measured_rows(&["sortnet-avx512", "x86-simd-sort"]);
        let other = measured_rows(&["x86-simd-sort", "sortnet-avx512"]);
        assert!(over_processes(&[one.clone(), other]).is_err());
        assert!(over_processes(&[one.clone(), one[..1].to_vec()]).is_err());
    }

    /// The time of a row of one process is the fastest repetition, and the time of a row of
    /// several processes is the middle process.
    #[test]
    fn the_processes_of_a_row_decide_which_column_holds_the_time() {
        let (_, mut row) = ascending_row("u32", 16, "sortnet-avx512", "throughput", "4.6", "0.1");
        assert_eq!(settled(&row), Column::MedianNs);
        let place = columns::position(&columns::STORED, Column::Processes)
            .expect("a results file holds the processes of a row");
        row[place] = "1".to_string();
        assert_eq!(settled(&row), Column::MinNs);
    }

    /// The mean of a row carries the width of the 95% interval of the mean over
    /// [`PROCESSES`] times: 2.131 times the standard deviation over the square root of 16.
    #[test]
    fn a_mean_carries_the_width_of_its_samples() {
        assert_eq!(interval("80.9", "4.0"), "80.9 ±2.1");
        assert_eq!(interval("80.9", "0.0"), "80.9 ±0.0");
        assert_eq!(interval("not a number", "4.0"), "-");
    }

    /// One row of a results file for an ascending sort, measured at commit `abc`,
    /// whose repetitions have the mean `mean_ns` and the standard deviation `sd_ns`.
    fn ascending_row(
        element: &str,
        size: u32,
        implementation: &str,
        mode: &str,
        mean_ns: &str,
        sd_ns: &str,
    ) -> (Key, Vec<String>) {
        let row: Vec<String> = [
            element,
            &size.to_string(),
            "ascending",
            implementation,
            mode,
            mean_ns,
            mean_ns,
            mean_ns,
            sd_ns,
            "abc",
            "23.1.3",
            "Intel Xeon",
            "2026-11-13",
            "16",
        ]
        .map(str::to_string)
        .to_vec();
        (key(&row).unwrap(), row)
    }

    /// `at_commit` returns `row` with the commit of the run of the row set to `commit`.
    fn at_commit((key, mut row): (Key, Vec<String>), commit: &str) -> (Key, Vec<String>) {
        row[columns::position(&columns::STORED, Column::Commit)
            .expect("a results file holds the commit of its run")] = commit.to_string();
        (key, row)
    }

    /// The README table gives the mean of both implementations in the throughput mode,
    /// each with the standard deviation of the repetitions of the measurement, and `-`
    /// for a measurement that the file lacks. A row of the latency mode adds no cell. A
    /// row that holds no mean shows as `-` too, and adds neither the processor of the row
    /// nor the commit of the row to the lines above the table.
    #[test]
    fn readme_table_compares_with_x86_simd_sort() {
        let mut results: Results = [
            ascending_row("u32", 16, "sortnet-avx512", "throughput", "4.620", "0.031"),
            ascending_row("u32", 16, "x86-simd-sort", "throughput", "20.000", "0.250"),
            ascending_row("u32", 16, "sortnet-avx512", "latency", "13.354", "0.004"),
            at_commit(
                ascending_row("u32", 64, "sortnet-avx512", "throughput", "", ""),
                "old",
            ),
        ]
        .into_iter()
        .collect();
        let (_, avx512) = &README_TABLES[0];
        let text = readme_table(&results, "bench/results/x.csv", avx512)
            .expect("the file holds times of the comparison");
        assert!(text.starts_with("**AVX-512 against x86-simd-sort**\n\n"));
        let rows = table_lines(&text);
        assert_eq!(
            table_row(rows[2]),
            ["`u32`", "16", "4.62 ± 0.03", "20.00 ± 0.25"]
        );
        assert_eq!(table_row(rows[3]), ["`u32`", "64", "-", "-"]);
        assert_eq!(table_row(rows[10]), ["`f32`", "128", "-", "-"]);
        assert!(text.contains("- Processor: Intel Xeon\n- Measured at commit: `abc`\n"));

        // Rows of two runs name both commits, and a tree with uncommitted changes
        // keeps the `+dirty` mark of the tree.
        results.extend([at_commit(
            ascending_row("u64", 64, "x86-simd-sort", "throughput", "80.000", "0.400"),
            "def+dirty",
        )]);
        let text = readme_table(&results, "bench/results/x.csv", avx512)
            .expect("the file holds times of the comparison");
        assert!(text.contains("- Measured at commit: `abc` and `def+dirty`\n"));
    }

    /// Each table names the feature set of the table and the baseline of the table in
    /// the heading and in the columns of the table, and a results file gives a table
    /// only for a comparison that the file holds a time of. The Arm table therefore
    /// stays out of `README.md` until a run on the Arm processor has stored the mean of
    /// a row.
    #[test]
    fn a_table_shows_the_comparison_its_file_holds_times_of() {
        let (_, avx512) = &README_TABLES[0];
        let (_, sve2) = &README_TABLES[1];
        let arm: Results = [
            ascending_row("u64", 64, "sortnet-sve2", "throughput", "44.312", "0.120"),
            ascending_row(
                "u64",
                64,
                "highway-vqsort",
                "throughput",
                "326.438",
                "1.500",
            ),
            ascending_row("u64", 64, "sortnet-neon", "throughput", "86.953", "0.200"),
        ]
        .into_iter()
        .collect();
        let text = readme_table(&arm, "bench/results/y.csv", sve2)
            .expect("the file holds times of the comparison");
        assert!(text.starts_with("**SVE2 against Highway VQSort**\n\n"));
        let rows = table_lines(&text);
        assert_eq!(
            table_row(rows[0]),
            ["Type", "Size", "sortnet-mlir", "Highway VQSort"]
        );
        assert_eq!(
            table_row(rows[6]),
            ["`u64`", "64", "44.31 ± 0.12", "326.44 ± 1.50"]
        );
        assert!(readme_table(&arm, "bench/results/y.csv", avx512).is_none());

        let without_means: Results = [ascending_row(
            "u64",
            64,
            "sortnet-sve2",
            "throughput",
            "",
            "",
        )]
        .into_iter()
        .collect();
        assert!(readme_table(&without_means, "bench/results/y.csv", sve2).is_none());
    }

    /// Every column of the README table is as wide as the widest of the heading of the
    /// column and the cells of the column. The numbers of a column sit at the right of
    /// the column, and the type names sit at the left.
    #[test]
    fn the_readme_table_pads_its_columns_to_the_widest_cell_of_each() {
        let results: Results = [
            ascending_row("u32", 16, "sortnet-avx512", "throughput", "6.100", "0.020"),
            ascending_row("u32", 16, "x86-simd-sort", "throughput", "40.200", "0.300"),
        ]
        .into_iter()
        .collect();
        let (_, avx512) = &README_TABLES[0];
        let text = readme_table(&results, "bench/results/x.csv", avx512)
            .expect("the file holds times of the comparison");
        let written = table_lines(&text);
        assert_eq!(
            written.len(),
            2 + FOCUS_ELEMENTS.len() * FOCUS_SIZES.len(),
            "the table lost a row of the focus set"
        );

        // Lining up means every row is as long as the heading, and sitting at the
        // right of a column means spaces stand between the pipe of the column and a
        // number that is shorter than the column.
        let width = written[0].chars().count();
        for line in &written {
            assert_eq!(line.chars().count(), width, "the row is not padded: {line}");
        }
        assert!(
            written[2].starts_with("| `u32` |   16 |  6.10 ± 0.02 |"),
            "the numbers do not end at the right of their column: {}",
            written[2]
        );
    }

    /// The table of the AVX-512 focus set that a run writes from the committed results
    /// file is the table that `README.md` holds, character for character, so a run that
    /// changes no time changes no byte of `README.md`.
    #[test]
    fn the_committed_readme_table_is_the_table_of_the_committed_results() {
        let source = format!("{RESULTS_DIR}/xeon-w5-2455x.csv");
        let text = crate::files::read_file(&crate::fixtures::root().join(&source))
            .unwrap_or_else(|e| panic!("{e}"));
        let results = parse_results(&text).unwrap_or_else(|e| panic!("{source}: {e}"));
        let (_, avx512) = &README_TABLES[0];
        let table = readme_table(&results, &source, avx512)
            .expect("the committed results file holds times of the focus set");
        assert_eq!(
            table_lines(&table),
            committed_table(),
            "a run writes a table that differs from the table in README.md"
        );
    }

    /// `table_lines` returns the lines of `text` that a table row is.
    fn table_lines(text: &str) -> Vec<&str> {
        text.lines().filter(|line| line.starts_with("| ")).collect()
    }

    /// `table_row` returns the cells of a table row without the padding that fills
    /// each column out: the values a reader compares.
    fn table_row(line: &str) -> Vec<String> {
        line.trim()
            .trim_matches('|')
            .split('|')
            .map(|cell| cell.trim().to_string())
            .collect()
    }

    /// `committed_table` returns the rows of the table of the AVX-512 focus set that
    /// `README.md` holds between the two marker lines of the file, the form that every
    /// run of the writer has to write again.
    fn committed_table() -> Vec<String> {
        let readme = crate::files::read_file(&crate::fixtures::root().join(README))
            .unwrap_or_else(|e| panic!("{e}"));
        let (_, rest) = readme
            .split_once(README_START)
            .expect("README.md holds its start marker");
        let (body, _) = rest
            .split_once(README_END)
            .expect("README.md holds its end marker");
        let heading = "**AVX-512 against x86-simd-sort**";
        let (_, table) = body
            .split_once(heading)
            .unwrap_or_else(|| panic!("README.md holds the table {heading}"));
        table
            .lines()
            .skip_while(|line| !line.starts_with("| "))
            .take_while(|line| line.starts_with("| "))
            .map(str::to_string)
            .collect()
    }

    /// A run replaces only the text between the markers, and a second run
    /// with equal results changes nothing.
    #[test]
    fn readme_text_outside_the_markers_stays() {
        let readme = format!("intro\n{README_START}\nold\n{README_END}\noutro\n");
        let updated = replace_between_markers(&readme, "new\n").unwrap();
        assert_eq!(
            updated,
            format!("intro\n{README_START}\n\nnew\n\n{README_END}\noutro\n")
        );
        assert_eq!(replace_between_markers(&updated, "new\n").unwrap(), updated);
    }

    /// Without exactly one start and one end marker, in that order, the
    /// README is left alone.
    #[test]
    fn readme_needs_each_marker_once_in_order() {
        assert!(replace_between_markers("no markers\n", "x").is_err());
        let twice = format!("{README_START}\n{README_START}\n{README_END}\n");
        assert!(replace_between_markers(&twice, "x").is_err());
        let reversed = format!("{README_END}\n{README_START}\n");
        assert!(replace_between_markers(&reversed, "x").is_err());
    }

    /// `README.md` holds the two markers that `cargo xtask bench` writes
    /// between (`docs/design-rules.md` rule 9).
    #[test]
    fn readme_holds_the_markers() {
        let readme = crate::files::read_file(&crate::fixtures::root().join(README))
            .unwrap_or_else(|e| panic!("{e}"));
        assert!(replace_between_markers(&readme, "").is_ok());
    }

    #[test]
    fn file_name_drops_brand_words() {
        assert_eq!(file_name("Intel(R) Xeon(R) w5-2455X"), "xeon-w5-2455x");
        assert_eq!(
            file_name("Intel(R) Core(TM) i9-9900K CPU @ 3.60GHz"),
            "core-i9-9900k"
        );
    }

    /// The results file of the Arm feature sets is named for the core type that ran the
    /// timing, so the two kinds of core of a big.LITTLE machine keep two files.
    #[test]
    fn the_arm_results_file_names_the_core_type() {
        assert_eq!(file_name("Cortex-X925"), "cortex-x925");
        assert_eq!(results_file("Cortex-X925"), "bench/results/cortex-x925.csv");
        assert_eq!(results_file("Cortex-A725"), "bench/results/cortex-a725.csv");
    }

    /// The rows of the key-value family of design decision D18 keep a results file of
    /// the family beside the plain sorts of that core type, by one rule that holds on
    /// either architecture, when a run measured the family alone. A run of the plain
    /// sorts keeps the file of the plain sorts, and so does a run that measured both
    /// kinds of row, such as a run with no filter.
    #[test]
    fn the_key_value_run_writes_a_results_file_of_its_own() {
        let plain = measured_rows(&["sortnet-neon", "sortnet-sve2", "rust-sort_unstable"]);
        assert_eq!(
            results_file_for("Cortex-X925", &plain),
            "bench/results/cortex-x925.csv"
        );
        let family = measured_rows(&["sortnet-kv-u32-neon", "rust-sort_unstable_by_key"]);
        assert_eq!(
            results_file_for("Cortex-X925", &family),
            "bench/results/cortex-x925-kv.csv"
        );
        let x86 = measured_rows(&["sortnet-avx512-control", "sortnet-kv-u8-avx512"]);
        assert_eq!(
            results_file_for("Intel(R) Xeon(R) w5-2455X", &x86),
            "bench/results/xeon-w5-2455x-kv.csv"
        );
        let baselines = measured_rows(&["sortnet-avx512-control", "rust-sort_unstable_by_key-u32"]);
        assert_eq!(
            results_file_for("Intel(R) Xeon(R) w5-2455X", &baselines),
            "bench/results/xeon-w5-2455x.csv"
        );
        let whole_family = measured_rows(&[
            "sortnet-avx512-control",
            "sortnet-kv-u32-avx512",
            "rust-sort_unstable_by_key-u32",
            "x86-simd-sort-keyvalue",
            "x86-simd-sort-argsort",
        ]);
        assert_eq!(
            results_file_for("Intel(R) Xeon(R) w5-2455X", &whole_family),
            "bench/results/xeon-w5-2455x-kv.csv"
        );
        let everything = measured_rows(&[
            "sortnet-avx512",
            "x86-simd-sort",
            "rust-sort_unstable",
            "sortnet-kv-u32-avx512",
            "x86-simd-sort-keyvalue",
        ]);
        assert_eq!(
            results_file_for("Intel(R) Xeon(R) w5-2455X", &everything),
            "bench/results/xeon-w5-2455x.csv"
        );
    }

    /// The part number of `midr_el1` names the core type, and a part that the project
    /// does not know gets the number of the part as the name, rather than a borrowed
    /// name. The two values come from the cores of the NVIDIA GB10.
    #[test]
    fn the_part_number_of_midr_names_the_arm_core_type() {
        assert_eq!(core_name(0x0000_0000_410f_d851), "Cortex-X925");
        assert_eq!(core_name(0x0000_0000_410f_d871), "Cortex-A725");
        assert_eq!(core_name(0x0000_0000_410f_d4f0), "Neoverse V2");
        assert_eq!(core_name(0x0000_0000_410f_d0d0), "arm-part-d0d");
        // A part number that stands under another implementer is not the core type
        // of the first implementer.
        assert_eq!(core_name(0x0000_0000_c05f_d851), "arm-part-d85");
    }

    /// A Linux core list holds single cores and ranges of cores, and a list that
    /// means neither is an error rather than a silent empty choice.
    #[test]
    fn a_core_list_names_cores_and_ranges() {
        assert_eq!(cpu_list("0-3,8,12-13").unwrap(), [0, 1, 2, 3, 8, 12, 13]);
        assert_eq!(cpu_list("5").unwrap(), [5]);
        assert_eq!(cpu_list(" 0 - 2 ").unwrap(), [0, 1, 2]);
        assert!(cpu_list("3-1").is_err());
        assert!(cpu_list("0-").is_err());
        assert!(cpu_list("").is_err());
    }

    /// The mask of a pinned run is the text that PowerShell casts to
    /// `ProcessorAffinity`, and the single set bit of the mask is the bit of
    /// [`PINNED_CORE`], the number that `taskset --cpu-list` takes. A mask written down
    /// by hand could name another core
    /// than that number, and only the run on one of the two systems would be the wrong
    /// one (rule 9 of `docs/design-rules.md`).
    #[test]
    fn the_affinity_mask_holds_the_single_bit_of_the_pinned_core() {
        let pinned = PINNED_CORE as u32;
        let mask: u64 = affinity_mask(pinned)
            .parse()
            .expect("the mask is the decimal text of a number, which PowerShell casts");
        assert_eq!(mask, 1u64 << PINNED_CORE);
        assert_eq!(
            mask.count_ones(),
            1,
            "{} pins more than one core",
            affinity_mask(pinned)
        );
    }

    #[test]
    fn civil_date_matches_known_days() {
        assert_eq!(civil_date(0), (1970, 1, 1));
        assert_eq!(civil_date(19_723), (2024, 1, 1));
        assert_eq!(civil_date(19_782), (2024, 2, 29));
    }

    /// Every bench option answers to the short form of the long option, with the
    /// effect of the long form. `-m` stands for `--readme` because `-r` is the
    /// repetitions.
    #[test]
    fn the_short_flags_mean_the_same_as_the_long_ones() {
        let short = bench_from(&["-f", "u32_16", "-r", "5"]);
        assert_eq!(short.filter.as_deref(), Some("u32_16"));
        assert_eq!(short.repetitions, 5);

        let long = bench_from(&["--filter", "u32_16", "--repetitions", "5"]);
        assert_eq!(long.filter, short.filter);
        assert_eq!(long.repetitions, short.repetitions);

        assert!(bench_from(&["-c"]).compare);
        assert!(bench_from(&["-m"]).readme);

        let plain = bench_from(&[]);
        assert_eq!(plain.repetitions, default_repetitions());
        assert!(!plain.compare);
        assert!(!plain.readme);

        // A run that measures and a run that only prints do not mix, in either
        // form of the flag.
        assert!(rejects(&["-c", "-f", "u32"]));
        assert!(rejects(&["-c", "--filter", "u32"]));
    }

    /// The `--commit` option reaches the `commit` column of the run and decides the
    /// column alone, whatever the git metadata of the tree says.
    #[test]
    fn the_commit_option_names_the_commit_that_a_run_writes() {
        let args = bench_from(&["--commit", "abc123"]);
        assert_eq!(args.commit.as_deref(), Some("abc123"));
        assert_eq!(
            commit(&crate::repository_root(), Some("abc123")),
            "abc123",
            "the option must win over git"
        );
    }

    /// An empty `--commit` value names no commit, so the git metadata of the tree
    /// still answers for the column.
    #[test]
    fn an_empty_commit_option_value_names_no_commit() {
        let root = crate::repository_root();
        assert_eq!(
            commit(&root, Some("")),
            commit(&root, None),
            "an empty value of the option changed what git answers"
        );
    }

    /// `bench_from` parses the flags of `cargo xtask bench` as the real command line
    /// would, and returns what the parser made of the flags.
    fn bench_from(flags: &[&str]) -> Args {
        use clap::Parser;
        let argv = bench_argv(flags);
        let parsed = crate::cli::Cli::try_parse_from(argv).expect("`bench` with valid flags");
        let crate::cli::Command::Bench(args) = parsed.command else {
            panic!("the parser chose another command");
        };
        args
    }

    /// `rejects` says whether the real parser refuses the given bench flags. A run
    /// that measures and a run that only prints cannot be combined.
    fn rejects(flags: &[&str]) -> bool {
        use clap::Parser;
        crate::cli::Cli::try_parse_from(bench_argv(flags)).is_err()
    }

    /// `bench_argv` is `cargo xtask bench` with the given flags, in the form clap
    /// parses: the command name first, then one argument per flag and value.
    fn bench_argv(flags: &[&str]) -> Vec<String> {
        let mut argv = vec!["cargo-xtask".to_string(), "bench".to_string()];
        argv.extend(flags.iter().map(|flag| flag.to_string()));
        argv
    }
}
