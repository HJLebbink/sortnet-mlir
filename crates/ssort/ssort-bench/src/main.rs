//! `ssort-bench` times `ssort` against the `sort` of uutils on the same inputs, and
//! checks every output against the output of uutils (design decision D30).
//!
//! ```text
//! cargo run --release -p ssort-bench
//! cargo run --release -p ssort-bench -- --filter numeric --threads 1 --csv out.csv
//! ```
//!
//! A row is one workload at one locale and one thread count. Each program sorts
//! `--seeds` inputs, `--rounds` times each, and the programs take turns. The time of a
//! row is the fastest round of each input, averaged over the inputs. A workload that
//! names a line count of its own reads inputs of that count, and a workload that names
//! a run count of its own takes the mean of that many rounds instead. It is the time of
//! the whole process, from its start to its end.
//!
//! The run ends with a failure when `ssort` takes more than `--par` percent above the
//! time of uutils on a row, writes another output or does not run. Without `ssort` it
//! times uutils only.
//!
//! Take times on Linux.

mod program;
mod report;
mod workload;

use std::fs::{self, File, OpenOptions};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::Parser;
use sortnet_cli::{ERROR, Filter, HEADING};
use sortnet_testkit::Rng;
use sortnet_testkit::timing::{SEED, seed_of};

use crate::program::{Program, Role};
use crate::report::{Measurement, Settings, Standing, Verdict};
use crate::workload::{Layout, PARTS, WORKLOADS, Workload};

/// Time ssort against uutils sort, and check its output
#[derive(Parser, Debug)]
#[command(name = "ssort-bench", version, styles = sortnet_cli::styles())]
struct Cli {
    /// The sort of uutils [default: `sort`, `uu-sort` or `uusort`, whichever says it is uutils]
    #[arg(long, value_name = "FILE")]
    uutils: Option<PathBuf>,
    /// The ssort to time [default: target/release/ssort, when it exists]
    #[arg(long, value_name = "FILE")]
    ssort: Option<PathBuf>,
    /// Run the workloads whose name matches this regular expression
    #[arg(short, long, value_name = "REGEX", value_parser = Filter::new)]
    filter: Option<Filter>,
    /// Lines of each input, except of a workload that names a count of its own
    #[arg(short = 'n', long, value_name = "N", default_value_t = 1_000_000)]
    lines: usize,
    /// Inputs each row sorts, each from a seed of its own
    #[arg(long, value_name = "N", default_value_t = 3, value_parser = clap::value_parser!(u32).range(1..))]
    seeds: u32,
    /// Timed runs of each program on each input, except of a workload that names a
    /// count of its own
    #[arg(short, long, value_name = "N", default_value_t = 5, value_parser = clap::value_parser!(u32).range(1..))]
    rounds: u32,
    /// The first seed, decimal or 0x hexadecimal
    #[arg(long, value_name = "N", default_value_t = SEED, value_parser = seed)]
    seed: u64,
    /// Values of --parallel, `default` for a run without the option
    #[arg(short, long, value_name = "N", value_delimiter = ',', default_value = "1,default", value_parser = threads)]
    threads: Vec<String>,
    /// Locales, each set as LC_ALL
    #[arg(
        short,
        long,
        value_name = "NAME",
        value_delimiter = ',',
        default_value = "C"
    )]
    locale: Vec<String>,
    /// Folder for inputs and outputs [default: target/ssort-bench]
    #[arg(long, value_name = "FOLDER")]
    dir: Option<PathBuf>,
    /// A time of ssort at most this many percent above the time of uutils is at par
    #[arg(long, value_name = "PERCENT", default_value_t = 5)]
    par: u32,
    /// Also write the rows to this CSV file
    #[arg(long, value_name = "FILE")]
    csv: Option<PathBuf>,
    /// List the workloads and their options, then stop
    #[arg(long)]
    list: bool,
}

/// `seed` reads the value of `--seed`.
fn seed(text: &str) -> Result<u64, String> {
    seed_of("--seed", text)
}

/// `threads` reads one value of `--threads`.
fn threads(text: &str) -> Result<String, String> {
    if text == "default" || text.parse::<u32>().is_ok_and(|count| count > 0) {
        Ok(text.to_string())
    } else {
        Err("a count above zero, or `default`".to_string())
    }
}

/// `target` returns the build folder of the repository.
fn target() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../target")
}

/// `programs` returns the programs of the run, uutils first.
fn programs(cli: &Cli) -> Result<Vec<Program>, String> {
    let uutils = match &cli.uutils {
        Some(path) => Program::at(Role::Uutils, path)?,
        None => Program::find(Role::Uutils)
            .ok_or("no uutils sort found: name one with --uutils <FILE>")?,
    };
    let built = target().join(format!("release/ssort{}", std::env::consts::EXE_SUFFIX));
    let ssort = match &cli.ssort {
        Some(path) => Some(Program::at(Role::Ssort, path)?),
        None if built.is_file() => Some(Program::at(Role::Ssort, &built)?),
        None => None,
    };
    Ok([Some(uutils), ssort].into_iter().flatten().collect())
}

/// The files and the command line of one input of a workload.
struct Prepared {
    folder: PathBuf,
    arguments: Vec<String>,
    stdout: PathBuf,
    /// The file that holds the result: `stdout`, or the file of `-o`.
    result: PathBuf,
}

/// `failed` turns a file error into the words of the run.
fn failed(path: &Path) -> impl Fn(std::io::Error) -> String {
    move |problem| format!("{}: {problem}", path.display())
}

/// `prepare` writes the input files of `workload` for one seed into `folder`.
fn prepare(
    workload: &Workload,
    folder: PathBuf,
    lines: usize,
    seed: u64,
    locale: &str,
    reference: &Program,
) -> Result<Prepared, String> {
    let temporary = folder.join("tmp");
    fs::create_dir_all(&temporary).map_err(failed(&temporary))?;
    let (random, out, list) = (
        folder.join("random"),
        folder.join("out"),
        folder.join("list"),
    );
    let mut rng = Rng::new(seed);
    let write = |path: &Path, bytes: &[u8]| fs::write(path, bytes).map_err(failed(path));
    let bytes: Vec<u8> = (0..8192)
        .flat_map(|_| rng.next_u64().to_le_bytes())
        .collect();
    write(&random, &bytes)?;

    let text = |path: &Path| path.to_string_lossy().into_owned();
    let mut arguments: Vec<String> = workload
        .options
        .iter()
        .map(|option| {
            option
                .replace("{random}", &text(&random))
                .replace("{tmp}", &text(&temporary))
                .replace("{out}", &text(&out))
                .replace("{list}", &text(&list))
        })
        .collect();

    // `sorted` writes a file of drawn lines in the order uutils gives it.
    let sorted = |path: &Path, count: usize, rng: &mut Rng| -> Result<(), String> {
        let raw = folder.join("raw");
        write(&raw, &workload.input.lines(count, rng))?;
        let mut sort = Vec::new();
        if workload.input.terminator() == 0 {
            sort.push("-z".to_string());
        }
        sort.push(text(&raw));
        let call = reference.call(&sort, locale, path)?;
        if call.status != Some(0) {
            return Err(format!(
                "uutils sort cannot prepare an input: {}",
                call.message
            ));
        }
        Ok(())
    };

    let part = |index: usize| folder.join(format!("part{index}"));
    match workload.layout {
        Layout::Whole => {
            let input = folder.join("input");
            write(&input, &workload.input.lines(lines, &mut rng))?;
            arguments.push(text(&input));
        }
        Layout::Sorted => {
            let input = folder.join("input");
            sorted(&input, lines, &mut rng)?;
            arguments.push(text(&input));
        }
        Layout::NearlySorted => {
            let input = folder.join("input");
            sorted(&input, lines.saturating_sub(1), &mut rng)?;
            OpenOptions::new()
                .append(true)
                .open(&input)
                .and_then(|mut file| file.write_all(&workload.input.lines(1, &mut rng)))
                .map_err(|error| format!("cannot extend {}: {error}", text(&input)))?;
            arguments.push(text(&input));
        }
        Layout::SortedParts => {
            for index in 0..PARTS {
                sorted(&part(index), lines / PARTS, &mut rng)?;
                arguments.push(text(&part(index)));
            }
        }
        Layout::ListedParts => {
            let mut names = Vec::new();
            for index in 0..PARTS {
                write(&part(index), &workload.input.lines(lines / PARTS, &mut rng))?;
                names.extend(text(&part(index)).into_bytes());
                names.push(0);
            }
            write(&list, &names)?;
        }
    }

    let stdout = folder.join("stdout");
    let result = if workload.options.contains(&"{out}") {
        out
    } else {
        stdout.clone()
    };
    Ok(Prepared {
        folder,
        arguments,
        stdout,
        result,
    })
}

/// The times and verdicts of one row, summed over the inputs timed so far.
struct Sum {
    seconds: f64,
    verdict: Verdict,
}

/// The programs of a run, the folder its inputs stand in, and what every row of the
/// run needs to know about the timing.
struct Run {
    programs: Vec<Program>,
    base: PathBuf,
    settings: Settings,
    /// The seed of the first input: input `index` of a row sorts `first + index`.
    first: u64,
    par: u32,
}

impl Run {
    /// `sums` returns what every program starts a row with.
    fn sums(&self) -> Vec<Sum> {
        self.programs
            .iter()
            .map(|program| Sum {
                seconds: 0.0,
                verdict: match program.role {
                    Role::Uutils => Verdict::Reference,
                    Role::Ssort => Verdict::Same,
                },
            })
            .collect()
    }

    /// `timed_inputs` prepares and times every input of one row, adding the time of
    /// each program on each input to `sums`. The folder of an input is gone once its
    /// timing is done.
    fn timed_inputs(
        &self,
        workload: &Workload,
        locale: &str,
        threads: &str,
        sums: &mut [Sum],
    ) -> Result<(), String> {
        let lines = workload.line_count(self.settings.lines);
        let runs = workload.timing.runs(self.settings.rounds);
        for index in 0..self.settings.seeds {
            let folder = self.base.join(format!("{}-{index}", workload.name));
            let prepared = prepare(
                workload,
                folder,
                lines,
                self.first.wrapping_add(u64::from(index)),
                locale,
                &self.programs[0],
            )?;
            let mut arguments = prepared.arguments.clone();
            if threads != "default" {
                arguments.insert(0, format!("--parallel={threads}"));
            }
            let timed = time_input(
                workload,
                &prepared,
                &arguments,
                locale,
                runs,
                &self.programs,
                sums,
            );
            let _ = fs::remove_dir_all(&prepared.folder);
            timed?;
        }
        Ok(())
    }

    /// `measured` returns the time and the verdict of every program of a row, with no
    /// time for a program that failed.
    fn measured(&self, sums: &[Sum]) -> Vec<Measurement> {
        self.programs
            .iter()
            .zip(sums)
            .map(|(program, sum)| Measurement {
                role: program.role,
                seconds: (sum.verdict != Verdict::Failed)
                    .then(|| sum.seconds / f64::from(self.settings.seeds)),
                verdict: sum.verdict,
            })
            .collect()
    }

    /// `count` adds a row of the run to `tally`.
    fn count(&self, measurements: &[Measurement], tally: &mut Tally) {
        tally.rows += 1;
        let Some(ours) = measurements.iter().find(|m| m.role == Role::Ssort) else {
            return;
        };
        match (ours.seconds, report::seconds_of(Role::Uutils, measurements)) {
            (None, _) => tally.missing += 1,
            _ if !ours.right() => tally.differing += 1,
            (Some(seconds), Some(other))
                if report::standing(seconds, other, self.par) == Standing::Slower =>
            {
                tally.slower += 1;
            }
            (Some(_), _) => {}
        }
    }
}

/// The counts of the rows of a run.
#[derive(Default)]
struct Tally {
    rows: usize,
    slower: usize,
    differing: usize,
    missing: usize,
    skipped: usize,
}

/// `time_input` times every program on one input and adds the time their workload
/// asks for to `sums`, which holds one entry per program in the order of `programs`.
/// The two programs take turns inside the timing, so that a load that comes and goes
/// passes over both of them the same way.
fn time_input(
    workload: &Workload,
    prepared: &Prepared,
    arguments: &[String],
    locale: &str,
    runs: u32,
    programs: &[Program],
    sums: &mut [Sum],
) -> Result<(), String> {
    let mut times: Vec<Vec<f64>> = programs
        .iter()
        .map(|_| Vec::with_capacity(usize::try_from(runs).unwrap_or_default()))
        .collect();
    let mut expected: Option<(Option<i32>, Vec<u8>)> = None;
    // Round 0 fills the file cache, checks the outputs and is not timed.
    for round in 0..=runs as usize {
        for turn in 0..programs.len() {
            // uutils goes first in round 0, because ssort is checked against it.
            let index = if round == 0 {
                turn
            } else {
                (round + turn) % programs.len()
            };
            let program = &programs[index];
            if sums[index].verdict == Verdict::Failed {
                continue;
            }
            if round == 0 {
                // A program that writes no result must not pass on the result of another.
                let _ = fs::remove_file(&prepared.result);
            }
            let call = program.call(arguments, locale, &prepared.stdout)?;
            if round > 0 {
                times[index].push(call.elapsed.as_secs_f64());
                continue;
            }
            let output = fs::read(&prepared.result).unwrap_or_default();
            match &expected {
                None => {
                    if call.status != Some(0) {
                        return Err(format!("uutils sort fails: {}", call.message));
                    }
                    expected = Some((call.status, output));
                }
                Some((status, reference)) => {
                    if call.status != *status {
                        sums[index].verdict = Verdict::Failed;
                        let name = program.role.name();
                        anstream::eprintln!("{ERROR}{name} fails{ERROR:#}: {}", call.message);
                    } else if !workload.check.holds(reference, &output) {
                        sums[index].verdict = Verdict::Differs;
                    }
                }
            }
        }
    }
    for (sum, runs) in sums.iter_mut().zip(times) {
        sum.seconds += workload.timing.total(&runs);
    }
    Ok(())
}

/// `run` times every selected row and tells whether the run passed.
fn run(cli: &Cli) -> Result<bool, String> {
    let programs = programs(cli)?;
    let roles: Vec<Role> = programs.iter().map(|program| program.role).collect();
    for program in &programs {
        anstream::println!("{:8}{}", program.role.name(), program.version);
    }
    if !roles.contains(&Role::Ssort) {
        anstream::println!("ssort is not built, so this run times uutils only.");
    }
    anstream::println!(
        "{} lines per input, {} inputs per row, {} rounds, first seed {:#x}\n",
        cli.lines,
        cli.seeds,
        cli.rounds,
        cli.seed
    );
    let mut csv = match &cli.csv {
        Some(path) => {
            let mut file = File::create(path).map_err(failed(path))?;
            writeln!(file, "{}", report::CSV_HEADER).map_err(failed(path))?;
            Some((file, path))
        }
        None => None,
    };
    let run = Run {
        base: cli
            .dir
            .clone()
            .unwrap_or_else(|| target().join("ssort-bench")),
        first: cli.seed,
        par: cli.par,
        programs,
        settings: Settings {
            lines: cli.lines,
            seeds: cli.seeds,
            rounds: cli.rounds,
        },
    };
    anstream::println!("{}", report::heading(&roles));

    let mut tally = Tally::default();
    let selected = WORKLOADS.iter().filter(|workload| {
        cli.filter
            .as_ref()
            .is_none_or(|filter| filter.selects(workload.name))
    });
    for workload in selected {
        let settings = Settings {
            lines: workload.line_count(run.settings.lines),
            seeds: run.settings.seeds,
            rounds: workload.timing.runs(run.settings.rounds),
        };
        for locale in &cli.locale {
            for threads in &cli.threads {
                let mut sums = run.sums();
                if let Err(words) = run.timed_inputs(workload, locale, threads, &mut sums) {
                    tally.skipped += 1;
                    anstream::eprintln!("{ERROR}{} skipped{ERROR:#}: {words}", workload.name);
                    continue;
                }
                let measurements = run.measured(&sums);
                anstream::println!(
                    "{}",
                    report::row(workload.name, locale, threads, &measurements, run.par)
                );
                if let Some((file, path)) = &mut csv {
                    for (program, &measurement) in run.programs.iter().zip(&measurements) {
                        let line = report::csv_row(
                            workload.name,
                            &workload.options.join(" "),
                            locale,
                            threads,
                            settings,
                            measurement,
                            &program.version,
                        );
                        writeln!(file, "{line}").map_err(failed(path))?;
                    }
                }
                run.count(&measurements, &mut tally);
            }
        }
    }

    if roles.contains(&Role::Ssort) {
        anstream::println!(
            "\n{HEADING}{rows} rows:{HEADING:#} ssort takes more than {} % above the time of uutils on \
             {slower}, writes a wrong output on {differing} and does not run on {missing}. \
             {skipped} skipped.",
            cli.par,
            rows = tally.rows,
            slower = tally.slower,
            differing = tally.differing,
            missing = tally.missing,
            skipped = tally.skipped,
        );
    } else {
        anstream::println!(
            "\n{HEADING}{rows} rows timed.{HEADING:#} {skipped} skipped.",
            rows = tally.rows,
            skipped = tally.skipped,
        );
    }
    Ok(tally.slower == 0 && tally.differing == 0 && tally.missing == 0 && tally.skipped == 0)
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    if cli.list {
        for workload in WORKLOADS {
            anstream::println!("{:22}{}", workload.name, workload.options.join(" "));
        }
        return ExitCode::SUCCESS;
    }
    match run(&cli) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(words) => {
            anstream::eprintln!("{ERROR}error:{ERROR:#} {words}");
            ExitCode::from(2)
        }
    }
}
