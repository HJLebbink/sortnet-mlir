//! The workloads of the benchmark: for each, the options `sort` runs with and the
//! input it reads.
//!
//! Every option of uutils `sort` that changes what a run does is part of a workload,
//! because design decision D30 gives every option the same standing. `--parallel` is
//! a setting of the run (`--threads`), `--sort=WORD` is another name of an order,
//! and `--help` and `--version` sort nothing.

use std::collections::BTreeSet;

use sortnet_testkit::Rng;

/// The count of files a workload of several inputs holds.
pub(crate) const PARTS: usize = 8;

/// Lines of the input of `tiny`, `tiny-numeric` and `tiny-fields`. A script that sorts
/// the output of another command sorts about this many lines.
const TINY_LINES: usize = 16;

/// Runs whose mean is the time of a row of `tiny`, `tiny-numeric` and `tiny-fields`.
const TINY_RUNS: u32 = 200;

/// Lines of the input of `small`.
const SMALL_LINES: usize = 2_000;

/// Runs whose mean is the time of a row of `small`. The input is long enough that
/// fewer runs already tell one row from the next.
const SMALL_RUNS: u32 = 50;

/// What the lines of an input look like.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Input {
    /// Lower case letters, digits and blanks.
    Text,
    /// Paths that share a long prefix.
    Paths,
    /// A thousand words, each many times.
    Words,
    /// Whole and decimal numbers of both signs.
    Numbers,
    /// Numbers with an exponent.
    Floats,
    /// Numbers with a size suffix, such as `3.5G`.
    Sizes,
    /// A month name, then text.
    Months,
    /// Package names with version numbers.
    Versions,
    /// Text of upper and lower case letters.
    MixedCase,
    /// Letters between punctuation marks.
    Punctuation,
    /// Text that holds control bytes.
    Controls,
    /// Text after blanks and tabs.
    Blanks,
    /// Three fields with a comma between them: a name, a number and text.
    Records,
    /// Three fields with runs of blanks between them.
    Columns,
    /// Text whose lines end with a zero byte.
    ZeroText,
}

/// How the input reaches `sort`.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Layout {
    /// One file in the order it was drawn.
    Whole,
    /// One file that uutils sorted first.
    Sorted,
    /// A file as of [`Layout::Sorted`] with one line behind it that is not in order.
    NearlySorted,
    /// [`PARTS`] files that uutils sorted first, all named on the command line.
    SortedParts,
    /// [`PARTS`] files whose names stand in the list file of `{list}`.
    ListedParts,
}

/// What an output has to hold to be as good as the output of uutils.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Check {
    /// The same bytes.
    SameBytes,
    /// The same lines with equal lines together, in any order of the groups.
    SameGroups,
}

/// How the runs of one program on one input give the time that input adds to its row.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Timing {
    /// The fastest of the `--rounds` timed runs counts.
    Fastest,
    /// The mean of `runs` timed runs counts. A process that lives for a millisecond
    /// ends before one clock reading of it says anything, so such a row takes many
    /// runs and lets their mean speak.
    Mean(u32),
}

impl Timing {
    /// `runs` returns the count of timed runs each program makes on one input, where
    /// `rounds` is the count `--rounds` gives.
    pub(crate) fn runs(self, rounds: u32) -> u32 {
        match self {
            Timing::Fastest => rounds,
            Timing::Mean(runs) => runs,
        }
    }

    /// `total` returns the time one program adds for one input, from the times of the
    /// runs it made.
    pub(crate) fn total(self, runs: &[f64]) -> f64 {
        match self {
            Timing::Fastest => runs.iter().copied().fold(f64::INFINITY, f64::min),
            Timing::Mean(count) => runs.iter().copied().sum::<f64>() / f64::from(count),
        }
    }
}

/// One workload. The words `{random}`, `{tmp}`, `{out}` and `{list}` in `options`
/// stand for the random source file, the folder for temporary files, the output
/// file and the list of input files of a run.
#[derive(Debug)]
pub(crate) struct Workload {
    pub(crate) name: &'static str,
    pub(crate) options: &'static [&'static str],
    pub(crate) input: Input,
    pub(crate) layout: Layout,
    pub(crate) check: Check,
    /// The lines of one input, or None for the count `--lines` gives.
    pub(crate) lines: Option<usize>,
    /// How the runs of a program give the time of a row.
    pub(crate) timing: Timing,
}

/// `whole` returns the workload that reads one unsorted file and has to write the
/// bytes of uutils.
const fn whole(name: &'static str, options: &'static [&'static str], input: Input) -> Workload {
    Workload {
        name,
        options,
        input,
        layout: Layout::Whole,
        check: Check::SameBytes,
        lines: None,
        timing: Timing::Fastest,
    }
}

/// `laid_out` is [`whole`] for a workload whose input has another [`Layout`].
const fn laid_out(
    name: &'static str,
    options: &'static [&'static str],
    input: Input,
    layout: Layout,
) -> Workload {
    Workload {
        name,
        options,
        input,
        layout,
        check: Check::SameBytes,
        lines: None,
        timing: Timing::Fastest,
    }
}

/// `few_lines` is [`whole`] for a workload of a short input, whose time is the mean of
/// `runs` runs each program makes on an input of `lines` lines.
const fn few_lines(
    name: &'static str,
    options: &'static [&'static str],
    input: Input,
    lines: usize,
    runs: u32,
) -> Workload {
    Workload {
        name,
        options,
        input,
        layout: Layout::Whole,
        check: Check::SameBytes,
        lines: Some(lines),
        timing: Timing::Mean(runs),
    }
}

impl Workload {
    /// `line_count` returns the lines of one input of this workload: its own count, or
    /// `asked`, the count `--lines` gives the run.
    pub(crate) fn line_count(&self, asked: usize) -> usize {
        self.lines.unwrap_or(asked)
    }
}

/// The workloads, in the order a run times them.
pub(crate) const WORKLOADS: &[Workload] = &[
    whole("plain", &[], Input::Text),
    whole("reverse", &["-r"], Input::Text),
    whole("paths", &[], Input::Paths),
    laid_out("sorted", &[], Input::Text, Layout::Sorted),
    laid_out("nearly-sorted", &[], Input::Text, Layout::NearlySorted),
    whole("unique", &["-u"], Input::Words),
    whole("numeric", &["-n"], Input::Numbers),
    whole("general-numeric", &["-g"], Input::Floats),
    whole("human-numeric", &["-h"], Input::Sizes),
    whole("month", &["-M"], Input::Months),
    whole("version", &["-V"], Input::Versions),
    Workload {
        name: "random",
        options: &["-R", "--random-source={random}"],
        input: Input::Words,
        layout: Layout::Whole,
        check: Check::SameGroups,
        lines: None,
        timing: Timing::Fastest,
    },
    whole("ignore-case", &["-f"], Input::MixedCase),
    whole("dictionary", &["-d"], Input::Punctuation),
    whole("ignore-nonprinting", &["-i"], Input::Controls),
    whole("leading-blanks", &["-b"], Input::Blanks),
    whole(
        "fields",
        &["-t", ",", "-k", "2,2n", "-k", "1,1"],
        Input::Records,
    ),
    whole("blank-fields", &["-k", "2"], Input::Columns),
    whole("stable", &["-s", "-t", ",", "-k", "1,1"], Input::Records),
    whole("zero-terminated", &["-z"], Input::ZeroText),
    laid_out("merge", &["-m"], Input::Text, Layout::SortedParts),
    laid_out("check", &["-c"], Input::Text, Layout::Sorted),
    laid_out("check-quiet", &["-C"], Input::Text, Layout::Sorted),
    whole("debug", &["--debug", "-n"], Input::Numbers),
    laid_out(
        "files0-from",
        &["--files0-from={list}"],
        Input::Text,
        Layout::ListedParts,
    ),
    whole("output", &["-o", "{out}"], Input::Text),
    whole("external", &["-S", "1M", "-T", "{tmp}"], Input::Text),
    whole(
        "external-batch",
        &["-S", "1M", "--batch-size=4", "-T", "{tmp}"],
        Input::Text,
    ),
    whole(
        "external-compressed",
        &["-S", "1M", "--compress-program=gzip", "-T", "{tmp}"],
        Input::Text,
    ),
    // The short inputs of a script. A run here spends most of its life before it reads
    // a line, so these rows weigh what a run costs before the sort begins. Each keeps
    // the input of the workload whose order it takes, so that its option has the work
    // to do that the option of that workload has.
    few_lines("tiny", &[], Input::Text, TINY_LINES, TINY_RUNS),
    few_lines("small", &[], Input::Text, SMALL_LINES, SMALL_RUNS),
    few_lines(
        "tiny-numeric",
        &["-n"],
        Input::Numbers,
        TINY_LINES,
        TINY_RUNS,
    ),
    few_lines(
        "tiny-fields",
        &["-t", ",", "-k", "2,2"],
        Input::Records,
        TINY_LINES,
        TINY_RUNS,
    ),
];

impl Input {
    /// `terminator` returns the byte that ends a line of this input.
    pub(crate) fn terminator(self) -> u8 {
        match self {
            Input::ZeroText => 0,
            Input::Text
            | Input::Paths
            | Input::Words
            | Input::Numbers
            | Input::Floats
            | Input::Sizes
            | Input::Months
            | Input::Versions
            | Input::MixedCase
            | Input::Punctuation
            | Input::Controls
            | Input::Blanks
            | Input::Records
            | Input::Columns => b'\n',
        }
    }

    /// `lines` returns `count` lines of this input, drawn from `rng`.
    pub(crate) fn lines(self, count: usize, rng: &mut Rng) -> Vec<u8> {
        const SMALL: &[u8] = b"abcdefghijklmnopqrstuvwxyz0123456789";
        const BOTH: &[u8] = b"aAbBcCdDeEfFgGhHiIjJkKlLmM";
        const MARKS: &[u8] = b"ab.,;:!?-_()[]{}'\"*&%$#@cd";
        const CONTROLS: &[u8] = b"abcdefgh\x01\x02\x03\x04\x05\x06\x1b\x7f";
        const MONTHS: [&str; 12] = [
            "Jan", "FEB", "mar", "Apr", "MAY", "jun", "Jul", "AUG", "sep", "Oct", "NOV", "dec",
        ];
        const SUFFIXES: [&str; 5] = ["", "K", "M", "G", "T"];

        let vocabulary: Vec<Vec<u8>> = (0..1000).map(|_| word(rng, SMALL, 3, 12)).collect();
        let mut out = Vec::with_capacity(count * 32);
        for _ in 0..count {
            match self {
                Input::Text | Input::ZeroText => {
                    out.extend(word(rng, SMALL, 1, 12));
                    out.push(b' ');
                    out.extend(word(rng, SMALL, 0, 24));
                }
                Input::Paths => {
                    let shard = below(rng, 8);
                    out.extend(format!("/var/lib/project/data/2026/shard-{shard}/").bytes());
                    out.extend(word(rng, SMALL, 8, 16));
                }
                Input::Words => out.extend(&vocabulary[below(rng, vocabulary.len())]),
                Input::Numbers => {
                    let sign = if below(rng, 4) == 0 { "-" } else { "" };
                    let whole = below(rng, 1_000_000_000);
                    out.extend(format!("{sign}{whole}").bytes());
                    if below(rng, 3) == 0 {
                        out.extend(format!(".{:02}", below(rng, 100)).bytes());
                    }
                }
                Input::Floats => {
                    let sign = if below(rng, 4) == 0 { "-" } else { "" };
                    let (whole, part) = (below(rng, 10), below(rng, 1_000_000));
                    let exponent = below(rng, 61) as i64 - 30;
                    out.extend(format!("{sign}{whole}.{part:06}e{exponent}").bytes());
                }
                Input::Sizes => {
                    let (whole, tenth) = (1 + below(rng, 999), below(rng, 10));
                    let suffix = SUFFIXES[below(rng, SUFFIXES.len())];
                    out.extend(format!("{whole}.{tenth}{suffix}").bytes());
                }
                Input::Months => {
                    out.extend(MONTHS[below(rng, MONTHS.len())].bytes());
                    out.push(b' ');
                    out.extend(word(rng, SMALL, 1, 16));
                }
                Input::Versions => {
                    let (package, major) = (below(rng, 20), below(rng, 10));
                    let (minor, patch) = (below(rng, 100), below(rng, 1000));
                    out.extend(format!("pkg{package}-{major}.{minor}.{patch}").bytes());
                    if below(rng, 2) == 0 {
                        out.extend(b".tar.gz");
                    }
                }
                Input::MixedCase => out.extend(word(rng, BOTH, 1, 32)),
                Input::Punctuation => out.extend(word(rng, MARKS, 1, 32)),
                Input::Controls => out.extend(word(rng, CONTROLS, 1, 32)),
                Input::Blanks => {
                    out.extend(word(rng, b" \t", 0, 8));
                    out.extend(word(rng, SMALL, 1, 24));
                }
                Input::Records => {
                    let (name, number) = (below(rng, 200), below(rng, 100_000));
                    out.extend(format!("name{name},{number},").bytes());
                    out.extend(word(rng, SMALL, 1, 16));
                }
                Input::Columns => {
                    out.extend(&vocabulary[below(rng, vocabulary.len())]);
                    out.extend(word(rng, b" ", 1, 4));
                    out.extend(word(rng, SMALL, 1, 12));
                    out.extend(word(rng, b" ", 1, 4));
                    out.extend(word(rng, SMALL, 1, 12));
                }
            }
            out.push(self.terminator());
        }
        out
    }
}

/// `below` returns a number of `0..limit`.
fn below(rng: &mut Rng, limit: usize) -> usize {
    (rng.next_u64() % limit as u64) as usize
}

/// `word` returns `shortest` to `longest` bytes of `alphabet`.
fn word(rng: &mut Rng, alphabet: &[u8], shortest: usize, longest: usize) -> Vec<u8> {
    let length = shortest + below(rng, longest - shortest + 1);
    (0..length)
        .map(|_| alphabet[below(rng, alphabet.len())])
        .collect()
}

impl Check {
    /// `holds` tells whether `output` is as good as `reference`, the output of uutils
    /// for the same run.
    pub(crate) fn holds(self, reference: &[u8], output: &[u8]) -> bool {
        match self {
            Check::SameBytes => reference == output,
            Check::SameGroups => {
                let lines = |bytes: &[u8]| -> Vec<Vec<u8>> {
                    bytes
                        .split(|&byte| byte == b'\n')
                        .map(<[u8]>::to_vec)
                        .collect()
                };
                let (mut expected, found) = (lines(reference), lines(output));
                let mut closed = BTreeSet::new();
                for pair in found.windows(2) {
                    if pair[0] != pair[1] && !closed.insert(pair[0].clone()) {
                        return false;
                    }
                }
                if found.len() > 1 && closed.contains(&found[found.len() - 1]) {
                    return false;
                }
                let mut sorted = found;
                expected.sort_unstable();
                sorted.sort_unstable();
                expected == sorted
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sortnet_testkit::timing::SEED;

    /// The options of uutils `sort` that change what a run does.
    const OPTIONS: [&str; 27] = [
        "-b",
        "-d",
        "-f",
        "-g",
        "-i",
        "-M",
        "-h",
        "-n",
        "-R",
        "--random-source",
        "-r",
        "-V",
        "--batch-size",
        "-c",
        "-C",
        "--compress-program",
        "--debug",
        "--files0-from",
        "-k",
        "-m",
        "-o",
        "-s",
        "-S",
        "-t",
        "-T",
        "-u",
        "-z",
    ];

    #[test]
    fn every_option_is_part_of_a_workload() {
        for option in OPTIONS {
            let named = |word: &&str| {
                *word == option
                    || word
                        .strip_prefix(option)
                        .is_some_and(|rest| rest.starts_with('='))
            };
            assert!(
                WORKLOADS
                    .iter()
                    .any(|workload| workload.options.iter().any(named)),
                "no workload runs {option}"
            );
        }
    }

    #[test]
    fn every_workload_has_a_name_of_its_own() {
        let names: BTreeSet<&str> = WORKLOADS.iter().map(|workload| workload.name).collect();
        assert_eq!(names.len(), WORKLOADS.len());
    }

    /// The four short workloads, by the name `--list` prints.
    const SHORT: [&str; 4] = ["tiny", "small", "tiny-numeric", "tiny-fields"];

    /// `short` returns the workload `name`.
    fn short(name: &str) -> &'static Workload {
        WORKLOADS
            .iter()
            .find(|workload| workload.name == name)
            .unwrap_or_else(|| panic!("no workload named {name}"))
    }

    #[test]
    fn the_short_workloads_read_the_input_of_the_workload_whose_order_they_take() {
        for name in SHORT {
            let workload = short(name);
            assert!(
                matches!(workload.layout, Layout::Whole),
                "{name} reads another layout than `plain`"
            );
            assert_eq!(workload.check, Check::SameBytes, "{name} checks");
        }
        for name in ["tiny", "small"] {
            assert!(
                matches!(short(name).input, Input::Text),
                "{name} reads another input than `plain`"
            );
        }
        assert!(matches!(short("tiny-numeric").input, Input::Numbers));
        assert!(matches!(short("tiny-fields").input, Input::Records));
        let options = |name: &str| short(name).options;
        assert!(options("tiny").is_empty());
        assert!(options("small").is_empty());
        assert_eq!(options("tiny-numeric"), &["-n"]);
        assert_eq!(options("tiny-fields"), &["-t", ",", "-k", "2,2"]);
    }

    #[test]
    fn a_short_input_holds_the_lines_and_the_runs_of_its_own_kind() {
        let short = |name: &str| {
            WORKLOADS
                .iter()
                .find(|workload| workload.name == name)
                .unwrap()
        };
        for name in ["tiny", "tiny-numeric", "tiny-fields"] {
            let workload = short(name);
            assert_eq!(workload.line_count(1_000_000), TINY_LINES, "{name}");
            assert_eq!(workload.timing, Timing::Mean(TINY_RUNS), "{name}");
        }
        let small = short("small");
        assert_eq!(small.line_count(1_000_000), SMALL_LINES);
        assert_eq!(small.timing, Timing::Mean(SMALL_RUNS));
        let runs = |name: &str| short(name).timing.runs(0);
        assert!(
            runs("tiny") > runs("small") && runs("small") > 1,
            "the shorter the input, the more runs its row needs"
        );
    }

    #[test]
    fn a_workload_that_names_no_counts_takes_the_ones_the_run_asks_for() {
        let plain = WORKLOADS
            .iter()
            .find(|workload| workload.name == "plain")
            .unwrap();
        assert_eq!(plain.line_count(4096), 4096);
        assert_eq!(plain.timing.runs(5), 5);
        assert_eq!(short("tiny").timing.runs(5), TINY_RUNS);
    }

    #[test]
    fn a_fastest_row_takes_the_least_run_and_a_mean_row_the_mean() {
        let runs = [4.0, 1.0, 3.0];
        assert_eq!(Timing::Fastest.total(&runs), 1.0);
        assert_eq!(Timing::Mean(3).total(&runs), 8.0 / 3.0);
        assert_eq!(Timing::Fastest.total(&[]), f64::INFINITY);
        assert_eq!(Timing::Mean(4).total(&[1.0, 1.0]), 0.5);
    }

    #[test]
    fn one_seed_draws_one_input() {
        for workload in WORKLOADS {
            let draw = || workload.input.lines(100, &mut Rng::new(SEED));
            let lines = draw();
            assert_eq!(lines, draw(), "seed {SEED:#x}");
            let ends = lines
                .iter()
                .filter(|&&byte| byte == workload.input.terminator())
                .count();
            assert_eq!(ends, 100, "{}, seed {SEED:#x}", workload.name);
        }
    }

    #[test]
    fn groups_may_stand_in_any_order_but_not_apart() {
        let reference = b"a\na\nb\n";
        assert!(Check::SameGroups.holds(reference, b"b\na\na\n"));
        assert!(!Check::SameGroups.holds(reference, b"a\nb\na\n"));
        assert!(!Check::SameGroups.holds(reference, b"a\nb\nb\n"));
    }
}
