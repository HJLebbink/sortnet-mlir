//! Measures how much the time of unchanged code moves with the circumstances of a run.
//!
//! The program starts `longsort` once per timing and changes one circumstance at a time:
//! the process alone, the seed of the arrays, the place of the stack, or the order in which
//! the linker lays out the functions. The timed code stays the same, so a difference between
//! two timings is noise.
//!
//! Each circumstance takes a few fixed levels, for example eight seeds, and every level is
//! timed equally often. The table shows how far the middle time of the slowest level lies
//! above the middle time of the fastest level. The process alone has nothing to change, so
//! the column of the process shows the distance that chance gives.
//!
//! One round starts one process for each [`Circumstance`], in an order drawn for the round.
//! A slow phase of the machine then slows every circumstance alike. Two processes of a round
//! form a pair: both take a seed and a place of the stack drawn for the round, and each takes
//! a link order of its own, as two versions of the code would. The middle of the paired
//! differences has to stay close to zero, because the pair times one code. With `--second`
//! the second process runs another version of the code, and the middle of the paired
//! differences says how much more time the other version takes.
//!
//! The program reads middle values and no means. A few processes of a run take far more time
//! than the rest, and the slow processes move a mean.
//!
//! `cargo xtask bench --against` builds the programs, one for each link order, and starts
//! `noise` on one processor, which the timed processes inherit. The builds stay in the
//! target folder, so a run by hand can time other rows:
//!
//! ```text
//! taskset --cpu-list 2 noise --first target/layouts/longsort --csv rows.csv --sizes 16
//! ```

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use clap::Parser;
use clap::builder::RangedU64ValueParser;

use sortnet_testkit::Rng;
use sortnet_testkit::columns::printed_rows;
use sortnet_testkit::timing::{self, SEED, seed_of};

/// Measures how much the time of unchanged code moves with the circumstances of a run.
#[derive(Parser)]
struct Settings {
    /// The folder of the builds of `longsort`, `longsort-0` and up.
    #[arg(long, value_name = "FOLDER")]
    first: PathBuf,
    /// The file that receives every timing of the run.
    #[arg(long, value_name = "FILE")]
    csv: PathBuf,
    /// The folder of the builds of another version of the code. The second process of the
    /// pair then runs the other version, and the pair shows how much more time the other
    /// version takes. Without the option both processes run one version.
    #[arg(long, value_name = "FOLDER")]
    second: Option<PathBuf>,
    /// The processes of each level of a circumstance. A circumstance has as many levels as
    /// the first folder has builds, so the pair is timed `repeats` times that count.
    #[arg(long, default_value_t = 15, value_parser = RangedU64ValueParser::<usize>::new().range(6..))]
    repeats: usize,
    /// The element types, as `longsort` takes the option.
    #[arg(long, default_value = "u32,u64")]
    types: String,
    /// The sizes of the arrays, as `longsort` takes the option.
    #[arg(long, default_value = "3,12,24,32,128,640")]
    sizes: String,
    /// The shapes of the arrays, as `longsort` takes the option.
    #[arg(long, default_value = "random,nearly-sorted")]
    shapes: String,
    /// The timed blocks of one row in one process.
    #[arg(long, default_value_t = 5, value_parser = RangedU64ValueParser::<usize>::new().range(1..))]
    repetitions: usize,
    /// The seed of the run, in decimal or in hexadecimal behind `0x`. The seeds of the
    /// arrays, the places of the stack and the link orders follow from the seed.
    #[arg(long, default_value_t = SEED, value_parser = |text: &str| seed_of("--seed", text))]
    seed: u64,
}

/// `NoiseError` names why a run stopped.
#[derive(Debug, thiserror::Error)]
enum NoiseError {
    /// The system refused a file, a folder or a program.
    #[error("{what}: {source}")]
    System {
        what: String,
        source: std::io::Error,
    },
    /// A started program failed.
    #[error("{program} failed with {status}:\n{stderr}")]
    Failed {
        program: String,
        status: std::process::ExitStatus,
        stderr: String,
    },
    /// No program stands in the folder of the builds.
    #[error("{0} holds no build of longsort. `cargo xtask bench --against` makes the builds")]
    NoBuilds(String),
    /// `longsort` printed something else than a table of times.
    #[error("the output of longsort is unreadable: {0}")]
    Unreadable(String),
}

/// `system` names the file, the folder or the program `what` in an error of the system.
fn system(what: impl std::fmt::Display) -> impl FnOnce(std::io::Error) -> NoiseError {
    move |source| NoiseError::System {
        what: what.to_string(),
        source,
    }
}

/// What changes between two processes of one column of the table.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Circumstance {
    /// Nothing but the process.
    Process,
    /// The seed of the timed arrays.
    Seed,
    /// The place of the stack.
    Stack,
    /// The order of the functions in the program.
    Link,
    /// The seed, the stack and the link order together: the first process of the pair.
    First,
    /// The seed and the stack of [`Circumstance::First`] in the same round, with a link order
    /// drawn apart: the second process of the pair.
    Second,
}

/// The circumstances of a round.
const CIRCUMSTANCES: [Circumstance; 6] = [
    Circumstance::Process,
    Circumstance::Seed,
    Circumstance::Stack,
    Circumstance::Link,
    Circumstance::First,
    Circumstance::Second,
];

/// The circumstances with levels, each a column of the table.
const COLUMNS: [Circumstance; 4] = [
    Circumstance::Process,
    Circumstance::Seed,
    Circumstance::Stack,
    Circumstance::Link,
];

impl Circumstance {
    /// `word` is the name of the circumstance in the table and in the file of the timings.
    fn word(self) -> &'static str {
        match self {
            Circumstance::Process => "process",
            Circumstance::Seed => "seed",
            Circumstance::Stack => "stack",
            Circumstance::Link => "link",
            Circumstance::First => "first",
            Circumstance::Second => "second",
        }
    }

    /// `place` returns where the process of the circumstance runs in `round`. A circumstance
    /// that stays unchanged keeps the value of the base level.
    fn place(self, round: &Round) -> Place {
        let Round {
            base,
            level,
            drawn,
            other,
        } = *round;
        match self {
            Circumstance::Process => base,
            Circumstance::Seed => Place {
                seed: level.seed,
                ..base
            },
            Circumstance::Stack => Place {
                stack: level.stack,
                ..base
            },
            Circumstance::Link => Place {
                link: level.link,
                ..base
            },
            Circumstance::First => drawn,
            Circumstance::Second => Place {
                link: other,
                ..drawn
            },
        }
    }

    /// `version` returns the version of the code that the process of the circumstance runs:
    /// `second` for the second process of the pair, and `first` for every other process.
    fn version<T>(self, first: T, second: T) -> T {
        match self {
            Circumstance::Process
            | Circumstance::Seed
            | Circumstance::Stack
            | Circumstance::Link
            | Circumstance::First => first,
            Circumstance::Second => second,
        }
    }
}

/// The circumstances of one process.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Place {
    /// The seed of the timed arrays.
    seed: u64,
    /// The bytes the stack moves down.
    stack: usize,
    /// The number of the build of `longsort`.
    link: usize,
}

/// What one round hands to the circumstances.
#[derive(Clone, Copy)]
struct Round {
    /// The first level of the run.
    base: Place,
    /// The level of the round. Each circumstance with a column takes one part of the level.
    level: Place,
    /// The place of the pair, drawn for the round.
    drawn: Place,
    /// The link order of the second process of the pair.
    other: usize,
}

/// `levels` returns `count` levels. The first level is the seed `seed`, the unmoved stack and
/// build 0. The seeds of the other levels come from `rng`, and the places of the stack lie at
/// equal distances over one page, each moved by up to that distance.
fn levels(count: usize, seed: u64, rng: &mut Rng) -> Vec<Place> {
    let distance = PAGE / count;
    let mut levels = vec![Place {
        seed,
        stack: 0,
        link: 0,
    }];
    levels.extend((1..count).map(|link| Place {
        seed: rng.next_u64(),
        stack: link * distance + rng.below(distance.max(1)),
        link,
    }));
    levels
}

/// The bytes of one memory page. A sort meets every effect of the place of the stack within
/// one page, because loads and stores compare the low twelve bits of an address.
const PAGE: usize = 4096;

/// The time of one row in one process, one value for each [`Statistic`], in nanoseconds.
type Times = [f64; 3];

/// Which of the repetitions of a process stands for the process.
#[derive(Clone, Copy)]
enum Statistic {
    /// The fastest repetition.
    Fastest,
    /// The middle repetition.
    Middle,
    /// The mean of the repetitions.
    Mean,
}

/// The statistics of the summary, in the order of [`Times`].
const STATISTICS: [Statistic; 3] = [Statistic::Fastest, Statistic::Middle, Statistic::Mean];

impl Statistic {
    /// `word` is the name of the statistic in the summary.
    fn word(self) -> &'static str {
        match self {
            Statistic::Fastest => "fastest",
            Statistic::Middle => "middle",
            Statistic::Mean => "mean",
        }
    }

    /// `of` returns the time of the statistic.
    fn of(self, times: Times) -> f64 {
        let [fastest, middle, mean] = times;
        match self {
            Statistic::Fastest => fastest,
            Statistic::Middle => middle,
            Statistic::Mean => mean,
        }
    }
}

/// The timings of one row by circumstance, each list in the order of the rounds.
type Samples = BTreeMap<Circumstance, Vec<Times>>;

/// One row that `longsort` printed: the name of the row and the times.
#[derive(Debug, PartialEq)]
struct Printed {
    name: String,
    times: Times,
    busy: bool,
}

/// The columns of the file of the timings.
const HEADER: &str = "round,circumstance,seed,stack,link,row,fastest_ns,middle_ns,mean_ns,note";

/// `parse` reads the table that `longsort` prints.
fn parse(text: &str) -> Result<Vec<Printed>, NoiseError> {
    let wanted = [
        "element",
        "size",
        "shape",
        "min_ns",
        "median_ns",
        "mean_ns",
        "note",
    ];
    let time = |field: &String| {
        field
            .parse::<f64>()
            .map_err(|_| NoiseError::Unreadable("time".to_string()))
    };
    printed_rows(text, &wanted)
        .map_err(NoiseError::Unreadable)?
        .iter()
        .map(|row| {
            Ok(Printed {
                name: row[..3].join(" "),
                times: [time(&row[3])?, time(&row[4])?, time(&row[5])?],
                busy: !row[6].is_empty(),
            })
        })
        .collect()
}

/// `run` starts `command`, waits for the end, and returns the standard output. Windows starts
/// the child of a program at normal priority even when the program runs at high priority, so
/// `run` asks for the high priority of a pinned run again.
fn run(command: &mut Command) -> Result<String, NoiseError> {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const HIGH_PRIORITY_CLASS: u32 = 0x80;
        command.creation_flags(HIGH_PRIORITY_CLASS);
    }
    let program = command.get_program().to_string_lossy().into_owned();
    let output = command.output().map_err(system(&program))?;
    if !output.status.success() {
        return Err(NoiseError::Failed {
            program,
            status: output.status,
            stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
        });
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

/// The folder that holds the builds of `longsort` of one version of the code, one program for
/// each link order.
#[derive(Clone, Copy)]
struct Builds<'a>(&'a Path);

impl Builds<'_> {
    /// `count` returns how many builds stand in the folder, counted from build 0.
    fn count(self) -> Result<usize, NoiseError> {
        match (0..)
            .take_while(|&number| self.program(number).is_file())
            .count()
        {
            0 => Err(NoiseError::NoBuilds(self.0.display().to_string())),
            count => Ok(count),
        }
    }

    /// `program` returns the path of build `number`.
    fn program(self, number: usize) -> PathBuf {
        let name = format!("longsort-{number}{}", std::env::consts::EXE_SUFFIX);
        self.0.join(name)
    }
}

/// `middle` returns the middle of `values`, which stand in any order.
fn middle(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    timing::middle(&values)
}

/// `distance` returns how far the middle time of the slowest level lies above the middle time
/// of the fastest level, in percent. `times` holds the times in the order of the rounds, and
/// round `n` timed level `n` modulo `levels`.
fn distance(times: &[f64], levels: usize) -> f64 {
    let middles = (0..levels)
        .map(|level| middle(times.iter().copied().skip(level).step_by(levels).collect()));
    let (fastest, slowest) = middles.fold((f64::INFINITY, 0.0), |(low, high), time| {
        (f64::min(low, time), f64::max(high, time))
    });
    100.0 * (slowest - fastest) / fastest
}

/// The difference that a run reports between two versions of the code, in percent of the time
/// of the first version.
#[derive(Clone, Copy, Debug)]
struct Difference {
    /// The middle of the paired differences.
    middle: f64,
    /// The lower end of the 95 % interval of the middle.
    low: f64,
    /// The upper end of the 95 % interval of the middle.
    high: f64,
}

impl Difference {
    /// `between` compares the times of two versions, paired by round. The interval runs from
    /// one of the sorted differences to another. The count of differences below the true
    /// middle follows the binomial distribution with even chances, whose standard deviation is
    /// half the square root of the count, so the interval needs no assumption about the shape
    /// of the noise.
    fn between(first: &[f64], second: &[f64]) -> Difference {
        let mut differences: Vec<f64> = first
            .iter()
            .zip(second)
            .map(|(one, two)| 100.0 * (two - one) / one)
            .collect();
        differences.sort_by(f64::total_cmp);
        let count = differences.len() as f64;
        let below = ((count - 1.96 * count.sqrt()) / 2.0).floor().max(1.0) as usize;
        Difference {
            low: differences[below - 1],
            high: differences[differences.len() - below],
            middle: middle(differences),
        }
    }

    /// `decided` tells whether the interval lies on one side of zero.
    fn decided(self) -> bool {
        self.low > 0.0 || self.high < 0.0
    }

    /// `error` returns half the width of the interval.
    fn error(self) -> f64 {
        (self.high - self.low) / 2.0
    }
}

/// What the table says about one row at one statistic.
struct Line {
    /// The [`distance`] of each circumstance of [`COLUMNS`], in percent.
    noise: Vec<f64>,
    /// The difference between the two processes of the pair.
    pair: Difference,
}

/// `line` computes the table line of `samples` at `statistic`, for a run of `levels` levels.
fn line(samples: &Samples, statistic: Statistic, levels: usize) -> Line {
    let times = |circumstance: Circumstance| -> Vec<f64> {
        samples[&circumstance]
            .iter()
            .map(|times| statistic.of(*times))
            .collect()
    };
    Line {
        noise: COLUMNS
            .iter()
            .map(|&column| distance(&times(column), levels))
            .collect(),
        pair: Difference::between(&times(Circumstance::First), &times(Circumstance::Second)),
    }
}

/// `summary` returns the two tables of a run of `levels` levels: the noise of each row at the
/// fastest repetition, and the middle and the largest noise over the rows at each statistic.
fn summary(rows: &BTreeMap<String, Samples>, levels: usize) -> String {
    let mut text = String::from("| Row | Time (ns) |");
    let mut rule = String::from("| --- | ---: |");
    for column in COLUMNS {
        let _ = write!(text, " {} (%) |", column.word());
        rule.push_str(" ---: |");
    }
    let _ = writeln!(text, " Pair (%) | 95 % interval |\n{rule} ---: | ---: |");
    for (name, samples) in rows {
        let line = line(samples, Statistic::Fastest, levels);
        let times = samples[&Circumstance::First]
            .iter()
            .map(|times| Statistic::Fastest.of(*times))
            .collect();
        let _ = write!(text, "| {name} | {:.2} |", middle(times));
        for value in line.noise {
            let _ = write!(text, " {value:.2} |");
        }
        let Difference { middle, low, high } = line.pair;
        let _ = writeln!(text, " {middle:+.2} | {low:+.2} to {high:+.2} |");
    }
    let _ = write!(text, "\n| Statistic | Rows |");
    let mut rule = String::from("| --- | --- |");
    for column in COLUMNS {
        let _ = write!(text, " {} (%) |", column.word());
        rule.push_str(" ---: |");
    }
    let _ = writeln!(text, " Half interval of the pair (%) |\n{rule} ---: |");
    let mut decided = String::new();
    for statistic in STATISTICS {
        let lines: Vec<Line> = rows
            .values()
            .map(|row| line(row, statistic, levels))
            .collect();
        let columns: Vec<Vec<f64>> = (0..COLUMNS.len())
            .map(|column| lines.iter().map(|line| line.noise[column]).collect())
            .chain([lines.iter().map(|line| line.pair.error()).collect()])
            .collect();
        let largest = |values: Vec<f64>| values.into_iter().fold(0.0, f64::max);
        for (name, of) in [
            ("middle", middle as fn(Vec<f64>) -> f64),
            ("largest", largest),
        ] {
            let _ = write!(text, "| {} | {name} |", statistic.word());
            for values in &columns {
                let _ = write!(text, " {:.2} |", of(values.clone()));
            }
            text.push('\n');
        }
        let _ = writeln!(
            decided,
            "The pair differs in {} of {} rows at the {} repetition.",
            lines.iter().filter(|line| line.pair.decided()).count(),
            lines.len(),
            statistic.word(),
        );
    }
    text + "\n" + &decided
}

/// `writable` fails when the file at `path` cannot be written. The run writes the timings after
/// the last round, so a path that takes no file has to stop the run before the first round. A
/// file that stands at `path` keeps the content until the run writes the new timings.
fn writable(path: &Path) -> Result<(), NoiseError> {
    std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map(|_| ())
        .map_err(system(path.display()))
}

/// `measure` runs the rounds of `settings` on the builds that `--first` names and returns the
/// summary. The second process of the pair runs the builds that `--second` names, or else
/// the first builds too.
fn measure(settings: &Settings) -> Result<String, NoiseError> {
    let builds = Builds(&settings.first);
    let count = builds.count()?;
    let second = settings.second.as_deref().map_or(builds, Builds);
    let others = second.count()?;
    let mut rng = Rng::new(settings.seed);
    let levels = levels(count, settings.seed, &mut rng);
    let rounds = settings.repeats * count;
    writable(&settings.csv)?;
    let mut rows: BTreeMap<String, Samples> = BTreeMap::new();
    let mut file = String::from(HEADER) + "\n";
    let mut busy = 0;
    for number in 0..rounds {
        let round = Round {
            base: levels[0],
            level: levels[number % count],
            drawn: Place {
                seed: rng.next_u64(),
                stack: rng.below(PAGE),
                link: rng.below(count),
            },
            other: rng.below(others),
        };
        let mut order = CIRCUMSTANCES;
        rng.shuffle(&mut order);
        for circumstance in order {
            let place = circumstance.place(&round);
            let version = circumstance.version(builds, second);
            let printed = run(Command::new(version.program(place.link))
                .args(["--rows", "dropin", "--orders", "ascending"])
                .args(["--types", &settings.types])
                .args(["--sizes", &settings.sizes])
                .args(["--shapes", &settings.shapes])
                .args(["--repetitions", &settings.repetitions.to_string()])
                .args(["--seed", &place.seed.to_string()])
                .args(["--stack-offset", &place.stack.to_string()]))?;
            for row in parse(&printed)? {
                let [fastest, middle, mean] = row.times;
                let note = if row.busy { "not measured" } else { "" };
                busy += usize::from(row.busy);
                let _ = writeln!(
                    file,
                    "{number},{},{},{},{},{},{fastest},{middle},{mean},{note}",
                    circumstance.word(),
                    place.seed,
                    place.stack,
                    place.link,
                    row.name,
                );
                rows.entry(row.name)
                    .or_default()
                    .entry(circumstance)
                    .or_default()
                    .push(row.times);
            }
        }
    }
    std::fs::write(&settings.csv, &file).map_err(system(settings.csv.display()))?;
    let timings = rounds * CIRCUMSTANCES.len() * rows.len();
    Ok(format!(
        "{}{busy} of {timings} timings come from a busy machine: the slowest repetition took \
         over a quarter more time than the fastest.\n",
        summary(&rows, count)
    ))
}

fn main() -> ExitCode {
    match measure(&Settings::parse()) {
        Ok(text) => {
            print!("{text}");
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("noise: {error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE: Place = Place {
        seed: 1,
        stack: 0,
        link: 0,
    };
    const LEVEL: Place = Place {
        seed: 2,
        stack: 64,
        link: 3,
    };
    const DRAWN: Place = Place {
        seed: 9,
        stack: 128,
        link: 4,
    };

    /// Each circumstance changes what the name says and keeps the rest, because a column of
    /// noise answers for one circumstance. The two processes of a pair differ in the link
    /// order alone.
    #[test]
    fn a_circumstance_changes_one_part_of_the_place() {
        let round = Round {
            base: BASE,
            level: LEVEL,
            drawn: DRAWN,
            other: 5,
        };
        let place = |circumstance: Circumstance| circumstance.place(&round);
        assert_eq!(place(Circumstance::Process), BASE);
        assert_eq!(place(Circumstance::Seed), Place { seed: 2, ..BASE });
        assert_eq!(place(Circumstance::Stack), Place { stack: 64, ..BASE });
        assert_eq!(place(Circumstance::Link), Place { link: 3, ..BASE });
        assert_eq!(place(Circumstance::First), DRAWN);
        assert_eq!(place(Circumstance::Second), Place { link: 5, ..DRAWN });
    }

    /// Only the second process of the pair runs the second version, because the columns
    /// describe the first version and the pair compares the first with the second.
    #[test]
    fn only_the_second_process_of_the_pair_runs_the_second_version() {
        for circumstance in CIRCUMSTANCES {
            let second = circumstance.version(false, true);
            assert_eq!(
                second,
                circumstance == Circumstance::Second,
                "{circumstance:?}"
            );
        }
    }

    /// The levels start at the base, name every build once, and spread the stack over one
    /// page without a repeat.
    #[test]
    fn the_levels_name_every_build_and_spread_the_stack_over_one_page() {
        for count in [1, 3, 8] {
            let levels = levels(count, 1, &mut Rng::new(SEED));
            assert_eq!(levels[0], BASE);
            let links: Vec<usize> = levels.iter().map(|level| level.link).collect();
            assert_eq!(links, (0..count).collect::<Vec<_>>());
            assert!(
                levels.windows(2).all(|two| two[0].stack < two[1].stack),
                "seed {SEED:#X}: {levels:?}"
            );
            assert!(levels.iter().all(|level| level.stack < PAGE));
        }
    }

    /// The reader finds the columns of `longsort` by name and keeps the note of a busy
    /// machine.
    #[test]
    fn the_reader_finds_the_columns_by_name() {
        let printed = parse(
            "note,element,size,shape,mean_ns,median_ns,min_ns\n\
             ,u32,3,random,3.5,3.25,3\n\
             not measured,u64,12,sorted,9,8,7\n",
        )
        .unwrap();
        let row = |name: &str, times, busy| Printed {
            name: name.to_string(),
            times,
            busy,
        };
        assert_eq!(
            printed,
            [
                row("u32 3 random", [3.0, 3.25, 3.5], false),
                row("u64 12 sorted", [7.0, 8.0, 9.0], true),
            ]
        );
        assert!(parse("element,size\nu32,3\n").is_err());
    }

    /// A pair that differs by a fixed share is decided, whatever one slow process says. A pair
    /// that differs as often up as down is not decided.
    #[test]
    fn a_difference_is_decided_when_the_interval_leaves_out_zero() {
        let first = [100.0; 30];
        let mut second = [110.0; 30];
        second[7] = 900.0;
        let slower = Difference::between(&first, &second);
        assert!((slower.middle - 10.0).abs() < 1e-9, "{slower:?}");
        assert!(slower.error() < 1e-9, "{slower:?}");
        assert!(slower.decided(), "{slower:?}");
        let even: Vec<f64> = (0..30).map(|n| 90.0 + 20.0 * f64::from(n % 2)).collect();
        let even = Difference::between(&first, &even);
        assert!(!even.decided(), "{even:?}");
    }

    /// The distance compares the middle times of the levels, and round `n` belongs to level
    /// `n` modulo the count of levels. One slow process moves no middle time.
    #[test]
    fn the_distance_compares_the_middle_times_of_the_levels() {
        let times = [100.0, 110.0, 101.0, 111.0, 900.0, 109.0];
        assert!((distance(&times, 2) - 100.0 * 9.0 / 101.0).abs() < 1e-9);
        assert_eq!(distance(&[100.0; 6], 3), 0.0);
    }

    /// A folder that does not exist takes no file, and a file from an earlier run keeps the
    /// content of the file.
    #[test]
    fn a_path_that_takes_no_file_fails_before_the_rounds() {
        let folder = std::env::temp_dir().join(format!("noise-{}", std::process::id()));
        let file = folder.join("rows.csv");
        assert!(matches!(writable(&file), Err(NoiseError::System { .. })));
        std::fs::create_dir(&folder).expect("the folder can be made");
        std::fs::write(&file, "kept").expect("the file can be written");
        let answer = writable(&file).map(|()| std::fs::read_to_string(&file));
        std::fs::remove_file(&file).expect("the file can be removed");
        std::fs::remove_dir(&folder).expect("the folder can be removed");
        assert_eq!(answer.unwrap().unwrap(), "kept");
    }

    /// A spreadsheet reads the file of the timings by the names of the columns.
    #[test]
    fn the_header_line_names_the_columns_of_a_timing() {
        assert_eq!(
            HEADER,
            "round,circumstance,seed,stack,link,row,fastest_ns,middle_ns,mean_ns,note"
        );
    }
}
