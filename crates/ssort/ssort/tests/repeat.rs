//! The same command line run over again on the same input, where every run of `ssort` has
//! to answer with the same bytes.
//!
//! `ssort` sorts on threads. A thread that reads or writes bytes another thread of the same
//! run still holds shows up as one run whose result differs from another run of the very same
//! command line on the very same input. Each case draws a command line and an input, runs
//! `ssort` on them many times, half of those runs while every core of the machine is busy
//! with other work, and compares the bytes of every run with those of the first run and with
//! the result of the `sort` of uutils.
//!
//! A stable order has one answer, and an order that design decision D30 leaves open has many.
//! `ssort` promises one result of one run, so an open order too has to give the same bytes in
//! every run of itself: only the run against the reference is read as a set of lines there.
//!
//! Every choice comes from `Rng` of `sortnet-testkit`, the one seeded generator of the project
//! (`docs/design-rules.md` rule 12). Case `index` is a pure function of the seed of the run
//! and of the index, whatever the count of cases or of runs, so a reported case stands where it
//! was first drawn. A report names the seed, the index, the smallest command line and the
//! smallest input that still differ, and the first line where two runs answer differently.

#![cfg(target_os = "linux")]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::fs::File;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Child, ExitStatus, Output, Stdio};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use sortnet_testkit::Rng;

#[allow(dead_code, unreachable_pub)]
mod common;

use common::{
    Folder, Program, command, drain_pipe,
    draw::{below, chance, pick},
    folder, key_letters, shown, ssort, uutils, words,
};

/// The seed of the run that `cargo test` starts.
const SEED: u64 = 0x5265_7065_6174_4142;

/// The seed of the large run that `--ignored` starts.
const SEED_WIDE: u64 = 0x5265_7065_6174_4344;

/// The count of command lines the default run draws.
const QUICK_CASES: usize = 30;

/// The count of command lines the ignored run draws.
const CASES: usize = 300;

/// The runs of one command line of the default run.
const QUICK_RUNS: usize = 5;

/// The runs of one command line of the ignored run.
const RUNS: usize = 20;

/// The fewest lines one input of a case ever holds.
const LEAST_LINES: usize = 10_000;

/// How big a run draws the inputs of its cases. The default run keeps to the smallest input
/// that still sends a sort to more than one thread: `sortnet_strsort` splits a text on threads
/// from 256 KiB and sorts positions on threads from 16,384 lines.
#[derive(Clone, Copy)]
struct Scope {
    /// The fewest and the most lines of one input.
    least_lines: usize,
    most_lines: usize,
    /// The count of bytes one line of a case aims at on average, at both ends of the draw.
    least_average: usize,
    most_average: usize,
    /// The most bytes the inputs of one case hold together.
    most_bytes: usize,
    /// The bytes of the long line of one [`Shape::LongLine`] input.
    long_line: usize,
    /// The runs of one command line that run while every core is busy.
    loaded: usize,
}

/// The scope of the run that `cargo test` starts. Its inputs straddle the size from which
/// `sortnet_strsort` splits a text on threads, the 256 KiB of `PARALLEL_FROM` in `lines.rs`, so
/// that a case of the default run covers both a shared split and a reading of one thread. The
/// ignored run draws the whole range.
const QUICK: Scope = Scope {
    least_lines: 10_240,
    most_lines: 12_288,
    least_average: 15,
    most_average: 21,
    most_bytes: 2 * 1024 * 1024,
    long_line: 24 * 1024,
    // One run of five. Twenty busy loops more than double the time of a run of the test binary
    // on this machine, and the bound of the default run is the ten seconds of its report.
    loaded: 1,
};

/// The scope of the run that `--ignored` starts.
const WIDE: Scope = Scope {
    least_lines: LEAST_LINES,
    most_lines: 3_000_000,
    least_average: 6,
    most_average: 44,
    most_bytes: 6 * 1024 * 1024,
    // Above the 256 KiB a piece of `lines.rs` gathers, so that the long line spans pieces.
    long_line: 600 * 1024,
    loaded: RUNS / 2,
};

/// The tokens one line of the pool draw may hold, which ends its growth where the pools hold
/// nothing left to add.
const MOST_LINE_TOKENS: usize = 40;

/// The most time one program run may take. A run that needs longer is reported as timed out
/// rather than ending the comparison.
const RUN_TIMEOUT: Duration = Duration::from_secs(180);

/// The findings one run prints whole, while it counts all of them.
const MAX_PRINT: usize = 40;

/// The count of command lines between two reports of how far a run has come.
const PROGRESS: u64 = 25;

/// The runs one shrink compares before it calls a difference still there.
const SHRINK_RUNS: usize = 6;

/// The most command lines and inputs one shrink asks about.
const SHRINK_ASKS: usize = 26;

/// The sizes of `-S`, from one that spills to one that holds a whole input. `50%` asks for
/// half of the memory of the machine, which no input of a case comes near.
const BUFFER_SIZES: &[&str] = &["512K", "1M", "2M", "4M", "16M", "64M", "50%"];

/// The values of `--parallel`, every one of them drawn in turn over the cases.
const PARALLELS: &[&str] = &["1", "2", "3", "8", "64", "256"];

/// The values of `--batch-size`, the count of inputs one pass of a merge holds open.
const BATCH_SIZES: &[&str] = &["2", "3", "4", "6", "8"];

/// The folders of `-T` that a case makes, so that every one of them is there.
const TEMP_DIRS: &[&str] = &[".", "./fz-temp", "fz-temp", "fz-temp/deep"];

/// The separators of `-t` that both programs read as one separator.
const SEPARATORS: &[&str] = &[":", ",", "|", "\t", " ", "x", ";"];

/// The names of the input files of a case.
const IN_NAMES: &[&str] = &["rp-a.txt", "rp-b.txt", "rp-c.txt"];

/// The name of the file that feeds the standard input of a case.
const STDIN_NAME: &str = "rp-stdin.txt";

/// The names of the file of `-o`. None of them names an input of a case.
const OUT_NAMES: &[&str] = &["rp-out.txt", "rp-result.dat", "rp-second.txt"];

/// The orders of the whole line that every six cases walk through, one to a case.
const FORCED_ORDERS: &[&str] = &["", "-n", "-g", "-h", "-V", "-M"];

/// The orders of the free part of the draw, where the byte order stands three times as often
/// as any other.
const ORDERS: &[&str] = &["", "", "", "-n", "-g", "-h", "-V", "-M"];

/// The ways of checking an input, of which the first two ask for the report of the line out
/// of order and the rest only for the status.
const CHECKS: &[&str] = &["-c", "-c", "-C", "--check=quiet", "--check=silent"];

/// The ordering options a key of a case may carry. The letter `V` and the letter `R` stand
/// aside, each naming an order that no bytes answer for.
const KEY_LETTERS: &[u8] = b"bdMfnh";

/// The options that take a value of their own, which a shrink drops together with the option.
const TAKES_VALUE: &[&str] = &[
    "-t",
    "-k",
    "--key",
    "-S",
    "-T",
    "-o",
    "--output",
    "--batch-size",
    "--parallel",
    "--compress-program",
    "--check",
    "--sort",
];

/// The bytes the lines of [`Shape::LastByte`] differ in.
const LAST_BYTES: &[u8] = b"aAbB1_";

/// The scripts of `--compress-program`, each with the body it is written with.
const SCRIPTS: &[(&str, &[u8])] = &[
    ("rp-cat.sh", b"#!/bin/sh\nexec cat\n"),
    (
        "rp-gzip.sh",
        b"#!/bin/sh\nif [ \"$1\" = -d ]; then exec gzip -dc; else exec gzip -nc; fi\n",
    ),
];

/// A pool of line pieces with the partner it mixes with.
type PoolPair = (&'static [&'static [u8]], &'static [&'static [u8]]);

const DIGITS: &[&[u8]] = &[
    b"0",
    b"7",
    b"42",
    b"-7",
    b"+3",
    b"007",
    b"10",
    b"100",
    b"-0",
    b"99999999999999999999",
];
const SIGNS: &[&[u8]] = &[b"-", b"+", b"", b" -1", b"+ 2", b"NaN", b"inf", b"1e3"];
const DECIMALS: &[&[u8]] = &[
    b"1.5", b"-2.25", b".5", b"0.0", b"1e3", b"1E-2", b"5.", b"1,000.5", b"12,34",
];
const HUMAN: &[&[u8]] = &[
    b"1K", b"1k", b"2G", b"1M", b"1Mi", b"1023", b"0K", b"-1K", b"1 PiB", b"3T", b"1024k",
];
const MONTHS: &[&[u8]] = &[
    b"Jan",
    b"jan",
    b"FEB",
    b"February",
    b"mar",
    b"APR",
    b"May",
    b"jun",
    b"JUL",
    b"aug",
    b"Sep",
    b"oct",
    b"nov",
    b"December",
    b"Sept",
    b"AUGUST",
];
const VERSIONS: &[&[u8]] = &[
    b"1.2",
    b"1.10",
    b"1.12.2",
    b"1.1.2",
    b"v2.0",
    b"2.0.0-alpha",
    b"1_2",
    b"0",
    b"00",
    b"1.2a",
    b"a1",
    b"patch9",
    b"1.9",
    b"10.0",
    b"1.2.3.4.5",
];
const WORDS: &[&[u8]] = &[
    b"apple",
    b"Apple",
    b"ape",
    b"banana",
    b"BANANA",
    b"\xc3\xa9clair",
    b"\xc3\xbcber",
    b"uber",
    b"zoo",
    b"a b",
    b"a  b",
    b"x\ty",
    b"A",
    b"z",
];
const BLANKS: &[&[u8]] = &[b"", b" ", b"  ", b"\t", b" \t ", b"\r", b" \r"];
const HIGH_BYTES: &[&[u8]] = &[
    b"\xff",
    b"\x80a",
    b"a\xff\xfe",
    b"\x01\x02",
    b"\x7f",
    b"\x1b[0m",
    b"\xc2\xa0",
];

/// Every pool with a partner it mixes with.
const POOLS: &[PoolPair] = &[
    (DIGITS, SIGNS),
    (DECIMALS, SIGNS),
    (WORDS, BLANKS),
    (BLANKS, HIGH_BYTES),
    (HIGH_BYTES, WORDS),
    (MONTHS, BLANKS),
    (VERSIONS, WORDS),
    (HUMAN, DECIMALS),
];

/// The pools of an order that reads a number.
const NUMBER_POOLS: &[PoolPair] = &[(DIGITS, SIGNS), (DECIMALS, SIGNS), (SIGNS, DIGITS)];

/// The alphabet of the long line of [`Shape::LongLine`].
const LONG_ALPHABET: &[u8] = b"ab \t-.0123456789\xc3,";

/// The shape of the lines of one input of a case. Every one of them is an input a real sort is
/// asked for, and each puts the sharing between threads in another place: a run of equal lines
/// puts every thread behind the same bytes, and one line bigger than a buffer asks where a
/// piece of the result ends.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Shape {
    /// Lines of the pools.
    Pools,
    /// Lines that are all one line.
    Equal,
    /// Lines out of two distinct lines only.
    TwoDistinct,
    /// Lines that differ in their last byte alone.
    LastByte,
    /// Lines that already stand in the order of their bytes.
    Sorted,
    /// Lines that stand in the order of their bytes, last first.
    ReverseSorted,
    /// Lines of the pools beside one very long line, of the bytes the scope asks for.
    LongLine,
    /// Lines that share a prefix longer than the count of bytes one thread reads at once.
    SharedPrefix,
}

impl Shape {
    /// `word` returns the name a run reports this shape by.
    fn word(self) -> &'static str {
        match self {
            Shape::Pools => "pools",
            Shape::Equal => "equal-lines",
            Shape::TwoDistinct => "two-lines",
            Shape::LastByte => "last-byte-lines",
            Shape::Sorted => "already-sorted",
            Shape::ReverseSorted => "reverse-sorted",
            Shape::LongLine => "long-line",
            Shape::SharedPrefix => "shared-prefix",
        }
    }
}

/// The shapes of one input, each standing as often as it should come up.
const SHAPES: &[Shape] = &[
    Shape::Pools,
    Shape::Pools,
    Shape::Pools,
    Shape::Equal,
    Shape::TwoDistinct,
    Shape::LastByte,
    Shape::Sorted,
    Shape::ReverseSorted,
    Shape::LongLine,
    Shape::SharedPrefix,
];

/// How the result of one case is read against the reference.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Reading {
    /// The bytes of the result are the answer, and the reference owes the same bytes.
    Bytes,
    /// Design decision D30 leaves the order open, so the reference owes the same lines and
    /// nothing more. Under `-u` of such an order even the set is the order's own, which
    /// line of a group of equal keys standing being its choice: a result that holds other
    /// lines then still stands where every line of it is a line of the inputs. Every run
    /// of `ssort` still owes the same bytes as its fellow runs.
    Lines,
    /// The command line asks whether the input already stands in the order, so the answer is
    /// the status and the class of its message.
    Verdict,
}

/// What one program wrote on one run.
struct Outcome {
    status: ExitStatus,
    stdout: Vec<u8>,
    words: String,
    /// The files of `-o` that the run left behind their names.
    written: Vec<(String, Vec<u8>)>,
    timed_out: bool,
}

/// One drawn command line with its inputs, its outputs, and how its result is read.
#[derive(Clone)]
struct Case {
    /// The options, in the order the run takes them.
    options: Vec<String>,
    /// The operands, which name the files the case wrote into its folder.
    operands: Vec<String>,
    /// The content of every file of the folder, by name.
    files: Vec<(String, Arc<[u8]>)>,
    /// The bytes fed on the standard input, where the case feeds any.
    stdin: Option<Arc<[u8]>>,
    /// The names of the files of `-o`, cleared before every run and read after it.
    outputs: Vec<String>,
    /// The byte a record ends at.
    terminator: u8,
    reading: Reading,
    /// Whether the command line gave `-u`, which keeps one line of every group of equal
    /// keys and leaves the choice of that line to the order. The result of such a case may
    /// stand of the input in place of answering the reference line for line.
    unique: bool,
    /// The arguments that sort a merge input, where the merge reads files that already follow
    /// the order it compares.
    merge_sort: Option<Vec<String>>,
    /// The count of lines of one input, which a report names beside the command line.
    lines: usize,
    shapes: Vec<&'static str>,
}

impl Case {
    /// `arguments` returns the whole command line of this case.
    fn arguments(&self) -> Vec<&str> {
        self.options
            .iter()
            .chain(&self.operands)
            .map(String::as_str)
            .collect()
    }

    /// `text` returns the command line as one text, for a report.
    fn text(&self) -> String {
        self.arguments()
            .into_iter()
            .map(|arg| format!("{arg:?}"))
            .collect::<Vec<_>>()
            .join(" ")
    }
}

/// `pools_for` returns the pools whose pieces an order reads, so that the lines of a case hold
/// what its order looks for.
fn pools_for(numeric: bool, human: bool, month: bool, version: bool) -> &'static [PoolPair] {
    if human {
        &[(HUMAN, DECIMALS), (DECIMALS, SIGNS)]
    } else if month {
        &[(MONTHS, BLANKS), (MONTHS, SIGNS)]
    } else if version {
        &[(VERSIONS, WORDS), (VERSIONS, BLANKS)]
    } else if numeric {
        NUMBER_POOLS
    } else {
        POOLS
    }
}

/// `case_or_reverse_letters` says whether the ordering options of a key hold letters of `f` and
/// `r` only, with at least one of them and no other option among them. The whole line case
/// insensitive fast way of the reference needs the `f`; the draw gives up the key even when its
/// options are the `r` alone, which costs a little coverage and keeps the case clear of that way.
fn case_or_reverse_letters(letters: &str) -> bool {
    !letters.is_empty() && letters.chars().all(|letter| letter == 'f' || letter == 'r')
}

/// `draw_key` returns one key definition: a field, a field range, or either with the ordering
/// options of [`KEY_LETTERS`] behind it.
fn draw_key(rng: &mut Rng) -> String {
    let first = 1 + below(rng, 3);
    let last = if chance(rng, 40) {
        format!(",{}", first + below(rng, 3))
    } else {
        String::new()
    };
    let letters: String = (0..below(rng, 3))
        .map(|_| char::from(KEY_LETTERS[below(rng, KEY_LETTERS.len())]))
        .collect();
    format!("{first}{last}{letters}")
}

/// `draw` returns case `index` of `seed`: a command line, the files it reads, and how its
/// result is read. `scope` says how big the inputs of the case may be, which is what keeps the
/// default run small.
fn draw(index: u64, seed: u64, scope: Scope) -> Case {
    let mut rng = Rng::new(seed ^ index.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let mut chunks: Vec<Vec<String>> = Vec::new();
    let mut files: Vec<(String, Arc<[u8]>)> = Vec::new();

    // The order of the whole line. Every six cases walk through the six whole-line orders,
    // one to a case, whatever else the draw chooses beside them.
    let order = if index % 6 == 5 {
        *pick(&mut rng, FORCED_ORDERS)
    } else {
        *pick(&mut rng, ORDERS)
    };
    let numeric = order == "-n";
    let human = order == "-h";
    let month = order == "-M";
    let version = order == "-V";
    if !order.is_empty() {
        chunks.push(vec![order.to_string()]);
    }

    // The modifiers that stand on their own.
    let dictionary = chance(&mut rng, 15);
    let ignore_case = chance(&mut rng, 20);
    let reverse = chance(&mut rng, 22);
    let stable = chance(&mut rng, 18);
    let unique = chance(&mut rng, 18);
    let zero_terminated = index % 7 == 2 || chance(&mut rng, 8);
    for (given, letter) in [
        (dictionary, 'd'),
        (ignore_case, 'f'),
        (reverse, 'r'),
        (stable, 's'),
        (unique, 'u'),
        (zero_terminated, 'z'),
    ] {
        if given {
            chunks.push(vec![format!("-{letter}")]);
        }
    }

    // The separator of the fields and the keys. A key that reads a number out of a field is
    // the pair design decision D30 leaves open between a number of the whole line and a number of
    // the field, so such a case is read as a set of lines.
    let separator = if index % 5 == 1 || chance(&mut rng, 25) {
        Some(*pick(&mut rng, SEPARATORS))
    } else {
        None
    };
    if let Some(separator) = separator {
        chunks.push(vec!["-t".to_string(), separator.to_string()]);
    }
    let mut keys: Vec<String> = Vec::new();
    if index % 5 == 1 || chance(&mut rng, 28) {
        let count = 1 + usize::from(chance(&mut rng, 25));
        for _ in 0..count {
            keys.push(draw_key(&mut rng));
        }
        // One key whose own options are the letter `f` alone, beside a global `-r`, is where
        // the reference takes the direction from its fast path over the whole line rather than
        // from the key. Such a key gives up its letters here, so the case stays on the rule that
        // both programs share.
        if ignore_case && keys.len() == 1 {
            let letters = key_letters(&keys[0]);
            if (reverse || letters.contains('r')) && case_or_reverse_letters(letters) {
                let end = keys[0].len() - letters.len();
                keys[0].truncate(end);
            }
        }
        for key in &keys {
            chunks.push(vec!["-k".to_string(), key.clone()]);
        }
    }
    let key_numeric = keys
        .iter()
        .any(|key| key_letters(key).chars().any(|letter| letter == 'n'));

    // The modes of their own. A merge only joins, and a check of `-c` sorts nothing.
    let merge = index % 9 == 4 || chance(&mut rng, 8);
    let check = if merge || index % 11 != 3 {
        ""
    } else {
        *pick(&mut rng, CHECKS)
    };
    if merge {
        chunks.push(vec!["-m".to_string()]);
    }
    if !check.is_empty() {
        chunks.push(vec![check.to_string()]);
    }

    // The run: the bytes one part of the input is sorted in, the count of sorts that run at
    // once, the count of inputs one pass holds open, the folder of the temporary files, and the
    // program that compresses a run.
    if chance(&mut rng, 75) {
        let size = *pick(&mut rng, BUFFER_SIZES);
        chunks.push(vec!["-S".to_string(), size.to_string()]);
    }
    if !chance(&mut rng, 8) {
        let threads = PARALLELS[(index / 2) as usize % PARALLELS.len()];
        chunks.push(vec!["--parallel".to_string(), threads.to_string()]);
    }
    if merge || chance(&mut rng, 30) {
        let batch = *pick(&mut rng, BATCH_SIZES);
        chunks.push(vec!["--batch-size".to_string(), batch.to_string()]);
    }
    if chance(&mut rng, 20) {
        let dir = *pick(&mut rng, TEMP_DIRS);
        if dir.contains("fz-temp") {
            files.push((format!("{dir}/.keep"), Arc::from(&b""[..])));
        }
        chunks.push(vec!["-T".to_string(), dir.to_string()]);
    }

    // The inputs. A check reads one file, a merge reads two to four that already follow the
    // order it compares, and a sort reads one to three, of which the last may come from the
    // standard input instead of from a name.
    let from_stdin = !merge && check.is_empty() && chance(&mut rng, 25);
    let inputs = if from_stdin {
        1
    } else if merge {
        2 + below(&mut rng, 3)
    } else if check.is_empty() {
        1 + below(&mut rng, 3)
    } else {
        1
    };
    let average = scope.least_average + below(&mut rng, scope.most_average - scope.least_average);
    let cap = scope
        .most_lines
        .min(scope.most_bytes / inputs.max(1) / average.max(1));
    let lines = scope.least_lines
        + below(
            &mut rng,
            cap.max(scope.least_lines).saturating_sub(scope.least_lines) + 1,
        );
    let pools = pools_for(
        numeric || human || month || version || key_numeric,
        human,
        month,
        version,
    );
    let (first_pool, second_pool) = *pick(&mut rng, pools);
    let mut operands: Vec<String> = Vec::new();
    let mut shapes: Vec<&'static str> = Vec::new();
    let mut stdin: Option<Arc<[u8]>> = None;
    for (number, plain_name) in (0..inputs).zip(IN_NAMES.iter().cycle()) {
        let shape = *pick(&mut rng, SHAPES);
        let text = draw_text(
            &mut rng,
            shape,
            lines,
            average,
            scope.long_line,
            first_pool,
            second_pool,
            zero_terminated,
        );
        if from_stdin {
            stdin = Some(Arc::from(text));
            if chance(&mut rng, 40) {
                operands.push("-".to_string());
            }
            shapes.push("standard-input");
        } else {
            let name = if merge {
                format!("rp-raw{number}.txt")
            } else {
                plain_name.to_string()
            };
            files.push((name.clone(), Arc::from(text)));
            operands.push(name);
            shapes.push(shape.word());
        }
    }
    if merge {
        shapes.push("merge");
    }

    // The file of `-o`. A check writes nothing, so it never asks for one, and no name of it
    // names an input, which would ask both programs to read a file while they replace it.
    let mut outputs: Vec<String> = Vec::new();
    if check.is_empty() && chance(&mut rng, 22) {
        let name = (*pick(&mut rng, OUT_NAMES)).to_string();
        chunks.push(vec!["-o".to_string(), name.clone()]);
        outputs.push(name);
    }
    if (merge || inputs > 1) && chance(&mut rng, 15) {
        let (script, body) = *pick(&mut rng, SCRIPTS);
        files.push((script.to_string(), Arc::from(body)));
        chunks.push(vec![
            "--compress-program".to_string(),
            format!("./{script}"),
        ]);
    }

    // The options follow one another, unless a shuffle spreads them over the command line.
    if chance(&mut rng, 30) {
        for end in (1..chunks.len()).rev() {
            let at = below(&mut rng, end + 1);
            chunks.swap(end, at);
        }
    }
    let options: Vec<String> = chunks.into_iter().flatten().collect();

    // A merge reads files that already follow the order it compares, or that stand as they are.
    // The sorted ones come from the reference, which `stage` asks once per file.
    let sorted_inputs = merge && chance(&mut rng, 50);
    let merge_sort =
        sorted_inputs.then(|| sort_args(order, reverse, stable, unique, zero_terminated, &keys));

    let open = (version && (stable || unique)) || (numeric && !keys.is_empty());
    let reading = if !check.is_empty() {
        Reading::Verdict
    } else if open {
        Reading::Lines
    } else {
        Reading::Bytes
    };
    Case {
        options,
        operands,
        files,
        stdin,
        outputs,
        terminator: if zero_terminated { 0 } else { b'\n' },
        reading,
        unique,
        merge_sort,
        lines,
        shapes,
    }
}

/// `sort_args` returns the command line that puts the lines of a file in the order a case
/// compares them by, which is the order a merge input already follows.
fn sort_args(
    order: &str,
    reverse: bool,
    stable: bool,
    unique: bool,
    zero_terminated: bool,
    keys: &[String],
) -> Vec<String> {
    let mut args: Vec<String> = Vec::new();
    if !order.is_empty() {
        args.push(order.to_string());
    }
    for (given, letter) in [
        (reverse, 'r'),
        (stable, 's'),
        (unique, 'u'),
        (zero_terminated, 'z'),
    ] {
        if given {
            args.push(format!("-{letter}"));
        }
    }
    for key in keys {
        args.push("-k".to_string());
        args.push(key.clone());
    }
    args
}

/// `draw_text` returns the lines of one input of the shape `shape`, of `average` bytes on
/// average, drawn out of `first` and `second`, with the long line of `long_line` bytes, and
/// ended as `zero_terminated` says.
#[allow(
    clippy::too_many_arguments,
    reason = "one input is drawn from its shape, its size, its pools and its end"
)]
fn draw_text(
    rng: &mut Rng,
    shape: Shape,
    lines: usize,
    average: usize,
    long_line: usize,
    first: &'static [&'static [u8]],
    second: &'static [&'static [u8]],
    zero_terminated: bool,
) -> Vec<u8> {
    let terminator = if zero_terminated { 0 } else { b'\n' };
    let lines = match shape {
        Shape::Pools
        | Shape::Equal
        | Shape::TwoDistinct
        | Shape::LastByte
        | Shape::Sorted
        | Shape::ReverseSorted
        | Shape::SharedPrefix => lines,
        Shape::LongLine => lines / 4 + 1,
    };
    let mut body: Vec<Vec<u8>> = match shape {
        Shape::Equal => {
            let one = draw_line(rng, average, first, second);
            vec![one; lines]
        }
        Shape::TwoDistinct => {
            let one = draw_line(rng, average, first, second);
            let mut other = draw_line(rng, average, first, second);
            while other == one {
                other = draw_line(rng, average, first, second);
            }
            (0..lines)
                .map(|number| {
                    if number % 2 == 0 {
                        one.clone()
                    } else {
                        other.clone()
                    }
                })
                .collect()
        }
        Shape::LastByte => {
            let base: Vec<u8> = (0..average.max(2))
                .map(|_| LONG_ALPHABET[below(rng, LONG_ALPHABET.len())])
                .collect();
            (0..lines)
                .map(|number| {
                    let mut line = base.clone();
                    let last = LAST_BYTES[number % LAST_BYTES.len()];
                    let end = line.len() - 1;
                    line[end] = last;
                    line
                })
                .collect()
        }
        Shape::Pools | Shape::Sorted | Shape::ReverseSorted | Shape::LongLine => (0..lines)
            .map(|_| draw_line(rng, average, first, second))
            .collect(),
        Shape::SharedPrefix => (0..lines)
            .map(|_| {
                let mut line = vec![b'p'; 40];
                line.extend(draw_line(rng, average, first, second));
                line
            })
            .collect(),
    };
    if shape == Shape::LongLine {
        let long: Vec<u8> = (0..long_line)
            .map(|_| LONG_ALPHABET[below(rng, LONG_ALPHABET.len())])
            .collect();
        let at = below(rng, body.len() + 1);
        body.insert(at, long);
    }
    if shape == Shape::Sorted || shape == Shape::ReverseSorted {
        body.sort();
        if shape == Shape::ReverseSorted {
            body.reverse();
        }
    }
    let mut text: Vec<u8> = Vec::new();
    for line in &body {
        text.extend_from_slice(line);
        text.push(terminator);
    }
    // A last line that ends at no terminator is an input of its own, where both programs count
    // the bytes behind the last terminator as one more line.
    if !text.is_empty() && chance(rng, 15) {
        text.truncate(text.len() - 1);
    }
    text
}

/// `draw_line` returns one line of about `average` bytes, made of tokens of the two pools.
fn draw_line(
    rng: &mut Rng,
    average: usize,
    first: &'static [&'static [u8]],
    second: &'static [&'static [u8]],
) -> Vec<u8> {
    let lead: &[&[u8]] = &[b" ", b"  ", b"\t", b" \t "];
    let join: &[&[u8]] = &[b" ", b" ", b"  ", b"\t", b""];
    let mut line: Vec<u8> = Vec::new();
    if chance(rng, 12) {
        line.extend_from_slice(pick(rng, lead));
    }
    let mut tokens = 0;
    while line.len() < average && tokens < MOST_LINE_TOKENS {
        tokens += 1;
        if !line.is_empty() {
            line.extend_from_slice(pick(rng, join));
        }
        let pool = if chance(rng, 30) { second } else { first };
        line.extend_from_slice(pick(rng, pool));
    }
    if chance(rng, 6) {
        let at = below(rng, line.len() + 1);
        line.insert(at, 0);
    }
    line
}

/// The processes that keep every core of the machine busy while a run of `ssort` goes on.
struct Load {
    spinners: Vec<Child>,
}

/// `load` starts one process per core, each busy with nothing but a loop of its own shell. The
/// loops run at the lowest priority, so a run under load still takes the CPU the moment a core
/// is free. The processes are dropped when the guard goes out of scope.
fn load() -> Load {
    let cores = thread::available_parallelism().map_or(4, |count| count.get());
    let spinners = (0..cores)
        .filter_map(|_| {
            std::process::Command::new("nice")
                .args(["-n", "19", "/bin/sh", "-c", "while :; do :; done"])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .ok()
        })
        .collect();
    Load { spinners }
}

impl Drop for Load {
    fn drop(&mut self) {
        for spinner in &mut self.spinners {
            let _ = spinner.kill();
            let _ = spinner.wait();
        }
    }
}

/// `run_program` runs `program` on `args` in `folder`, feeding `stdin` on its standard input,
/// and reads back the files of `outputs`. A run that needs more than [`RUN_TIMEOUT`] is
/// reported as timed out.
fn run_program(
    program: &Program,
    args: &[&str],
    folder: &Path,
    stdin: Option<&Path>,
    outputs: &[String],
) -> Outcome {
    let mut started = command(program, args, folder);
    started
        .stdin(match stdin {
            Some(path) => Stdio::from(
                File::open(path).expect("the case wrote the file of its standard input"),
            ),
            None => Stdio::null(),
        })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = started
        .spawn()
        .unwrap_or_else(|error| panic!("{program} {args:?}: {error}"));
    let out = drain_pipe(
        child
            .stdout
            .take()
            .expect("the run pipes its standard output"),
    );
    let err = drain_pipe(
        child
            .stderr
            .take()
            .expect("the run pipes its standard error"),
    );
    let start = Instant::now();
    let mut timed_out = false;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {
                if start.elapsed() >= RUN_TIMEOUT {
                    let _ = child.kill();
                    timed_out = true;
                    break child
                        .wait()
                        .unwrap_or_else(|error| panic!("{program} {args:?}: {error}"));
                }
                thread::sleep(Duration::from_millis(2));
            }
            Err(error) => panic!("{program} {args:?}: {error}"),
        }
    };
    let output = Output {
        status,
        stdout: out.join().expect("the standard output was read"),
        stderr: err.join().expect("the standard error was read"),
    };
    let written = outputs
        .iter()
        .map(|name| {
            (
                name.clone(),
                fs::read(folder.join(name)).unwrap_or_default(),
            )
        })
        .collect();
    let spoken = words(&output);
    Outcome {
        status: output.status,
        stdout: output.stdout,
        words: spoken,
        written,
        timed_out,
    }
}

/// The folder a case is staged in, ready for a run.
struct Held {
    folder: Folder,
    /// The file that feeds the standard input, where the case feeds one.
    stdin: Option<PathBuf>,
}

/// `stage` writes every file of `case` into a folder of its own and returns it. A merge input
/// that has to follow the order the merge compares is handed to the reference first, and the
/// script of `--compress-program` is made to run.
fn stage(case: &Case) -> Held {
    let held = folder("repeat", "case");
    let mut files = case.files.clone();
    if let Some(sort) = &case.merge_sort {
        for name in &case.operands {
            let text = files
                .iter()
                .find(|(held, _)| held == name)
                .map(|(_, text)| Vec::from(text.as_ref()))
                .unwrap_or_default();
            let raw = format!("rp-src-{name}");
            held.write(raw.as_bytes(), &text);
            let args: Vec<&str> = sort
                .iter()
                .map(String::as_str)
                .chain(std::iter::once(raw.as_str()))
                .collect();
            let made = run_program(&uutils(), &args, held.path(), None, &[]);
            let sorted = if made.timed_out || !made.status.success() {
                text
            } else {
                made.stdout
            };
            for every in &mut files {
                if every.0 == *name {
                    every.1 = Arc::from(sorted.as_slice());
                }
            }
        }
    }
    for (name, content) in &files {
        held.write(name.as_bytes(), content);
        if name.ends_with(".sh") {
            let path = held.path().join(name);
            let bits = fs::metadata(&path)
                .expect("the case wrote its script")
                .permissions()
                .mode()
                | 0o111;
            fs::set_permissions(&path, PermissionsExt::from_mode(bits))
                .expect("the case made its script run");
        }
    }
    let stdin = case.stdin.as_ref().map(|content| {
        held.write(STDIN_NAME.as_bytes(), content);
        held.path().join(STDIN_NAME)
    });
    Held {
        folder: held,
        stdin,
    }
}

/// `run_in` clears the files of `-o` and runs `program` on `case` in `held`.
fn run_in(held: &Held, case: &Case, program: &Program) -> Outcome {
    for name in &case.outputs {
        let path = held.folder.path().join(name);
        if path.exists() {
            fs::remove_file(&path).expect("the case may empty the file of -o");
        }
    }
    run_program(
        program,
        &case.arguments(),
        held.folder.path(),
        held.stdin.as_deref(),
        &case.outputs,
    )
}

/// One difference between runs, or between a run and the reference, with what it means.
struct Finding {
    /// `runs` where two runs of `ssort` differ, `reference` where a run differs from uutils.
    side: &'static str,
    reason: &'static str,
    report: String,
    /// The words both programs wrote on a failure, which each of them words for its own
    /// program.
    soft: bool,
}

/// `outcome_of` returns how two runs of one program differ, or None where they answer alike on
/// the status, the bytes, the files of `-o`, and the message.
fn outcome_of(wanted: &Outcome, ours: &Outcome, program: &str) -> Option<Finding> {
    let reason = if ours.timed_out {
        "timed out"
    } else if ours.status != wanted.status {
        "status"
    } else if ours.stdout != wanted.stdout || ours.written != wanted.written {
        "bytes"
    } else if ours.words != wanted.words {
        "words"
    } else {
        return None;
    };
    Some(Finding {
        side: "runs",
        reason,
        report: pair(program, wanted, ours),
        soft: false,
    })
}

/// `against_reference` returns how `ours` differs from the answer of the reference, read as
/// `reading` says. An open order owes the same lines and no order among them, and where it is
/// unique even the set is the order's own choice, which line of a group of equal keys standing
/// with it: such a result still stands where every line of it is a line of the inputs, as the
/// shared comparator accepts it. A check of `-c` owes the status and the class of its message.
fn against_reference(
    reading: Reading,
    ours: &Outcome,
    reference: &Outcome,
    terminator: u8,
    input: &[u8],
    unique: bool,
) -> Option<Finding> {
    if reference.timed_out {
        return None;
    }
    let hard = |reason: &'static str| Finding {
        side: "reference",
        reason,
        report: pair("uutils", reference, ours),
        soft: false,
    };
    if ours.status != reference.status {
        return Some(hard("status"));
    }
    match reading {
        Reading::Bytes => {
            if ours.stdout != reference.stdout || ours.written != reference.written {
                return Some(hard("bytes"));
            }
        }
        Reading::Lines => {
            let ours_text = result(ours);
            let their_text = result(reference);
            let ours_lines = split_lines(&ours_text, terminator);
            let their_lines = split_lines(&their_text, terminator);
            if ours_lines != their_lines
                && !(unique && stands_of_the_input(&ours_lines, input, terminator))
            {
                return Some(hard("lines"));
            }
        }
        Reading::Verdict => {}
    }
    if ours.words.is_empty() != reference.words.is_empty() {
        return Some(hard("words"));
    }
    if ours.words != reference.words {
        return Some(Finding {
            side: "reference",
            reason: "words of a failure",
            report: pair("uutils", reference, ours),
            soft: true,
        });
    }
    None
}

/// `pair` returns two results one under the other, the first of them named by `program`.
fn pair(program: &str, wanted: &Outcome, ours: &Outcome) -> String {
    format!("  {program}: {}\n  ssort: {}", show(wanted), show(ours))
}

/// `result` returns the lines a run wrote: its standard output, or the files of `-o` where the
/// output holds nothing.
fn result(outcome: &Outcome) -> Vec<u8> {
    if !outcome.stdout.is_empty() {
        return outcome.stdout.clone();
    }
    let mut text = Vec::new();
    for (_, content) in &outcome.written {
        text.extend_from_slice(content);
    }
    text
}

/// `split_lines` returns the lines of `text` in rising order, which is how a set of lines is
/// compared. The empty piece that a text ending in its terminator leaves behind stands for that
/// terminator, so two texts that end another way still answer alike where their lines do.
fn split_lines(text: &[u8], terminator: u8) -> Vec<&[u8]> {
    let mut lines: Vec<&[u8]> = text.split(|&byte| byte == terminator).collect();
    lines.sort_unstable();
    lines
}

/// `stands_of_the_input` says whether `lines`, the result of a case whose order is the program's
/// own and which kept one line of every group of equal keys, holds a line of the input at every
/// line of it and wrote any line at all where the input held one. Such a result stands where the
/// reference answers another set, because which line of a group of equal keys stands is the
/// order's own choice: this is the reading the shared comparator accepts for the shape.
fn stands_of_the_input(lines: &[&[u8]], input: &[u8], terminator: u8) -> bool {
    let wrote_any = lines.iter().any(|line| !line.is_empty());
    let input_any = input.iter().any(|byte| !byte.is_ascii_whitespace());
    wrote_any == input_any && every_line_is_a_line_of(lines, input, terminator)
}

/// `every_line_is_a_line_of` says whether every line of `lines` appears as one whole line of
/// `haystack`.
fn every_line_is_a_line_of(lines: &[&[u8]], haystack: &[u8], terminator: u8) -> bool {
    let pool: BTreeSet<&[u8]> = haystack.split(|&byte| byte == terminator).collect();
    lines.iter().all(|line| pool.contains(line))
}

/// `show` returns the words that name one result in a report.
fn show(outcome: &Outcome) -> String {
    format!(
        "status {:?}, stdout {}, stderr {:?}, files {:?}",
        outcome.status.code(),
        shown(&outcome.stdout),
        outcome.words,
        outcome
            .written
            .iter()
            .map(|(name, bytes)| (name.clone(), shown(bytes)))
            .collect::<Vec<_>>(),
    )
}

/// `first_difference` names the first line where two results answer differently.
fn first_difference(one: &[u8], other: &[u8], terminator: u8) -> String {
    let left: Vec<&[u8]> = one.split(|&byte| byte == terminator).collect();
    let right: Vec<&[u8]> = other.split(|&byte| byte == terminator).collect();
    for number in 0..left.len().min(right.len()) {
        if left[number] != right[number] {
            return format!(
                "line {}: `{}` against `{}`",
                number + 1,
                shown(left[number]),
                shown(right[number])
            );
        }
    }
    if left.len() != right.len() {
        return format!(
            "the shorter result ends after {} lines, the other holds {}",
            left.len().min(right.len()),
            left.len().max(right.len())
        );
    }
    "the lines stand alike, only their count of bytes differs".to_string()
}

/// `repeat` runs `case` `count` times on `ssort`, the runs from `busy_from` on while every core
/// is busy, and once on the reference. It returns the findings and the count of runs of `ssort`
/// that differ from the first of them.
fn repeat(case: &Case, count: usize, busy_from: usize) -> (Vec<Finding>, usize) {
    let held = stage(case);
    let mut ours: Vec<Outcome> = Vec::with_capacity(count);
    let mut busy: Option<Load> = None;
    for number in 0..count {
        if number == busy_from {
            busy = Some(load());
        }
        ours.push(run_in(&held, case, &ssort()));
    }
    drop(busy);
    let reference = run_in(&held, case, &uutils());
    let mut findings: Vec<Finding> = Vec::new();
    let mut differing = 0;
    for (number, outcome) in ours.iter().enumerate().skip(1) {
        if let Some(mut finding) = outcome_of(&ours[0], outcome, "ssort") {
            differing += 1;
            finding.report = format!(
                "run {} against run 1: {}\n{}",
                number + 1,
                first_difference(&result(&ours[0]), &result(outcome), case.terminator),
                finding.report
            );
            findings.push(finding);
        }
    }
    let mut input = Vec::new();
    for (_, text) in &case.files {
        input.extend_from_slice(text);
    }
    if let Some(stdin) = &case.stdin {
        input.extend_from_slice(stdin);
    }
    if let Some(finding) = against_reference(
        case.reading,
        &ours[0],
        &reference,
        case.terminator,
        &input,
        case.unique,
    ) {
        findings.push(finding);
    }
    findings.shrink_to_fit();
    (findings, differing)
}

/// The differences one run of the draw collected.
struct Tally {
    reasons: BTreeMap<(&'static str, &'static str), usize>,
    prints: Vec<String>,
    /// The findings of two runs of `ssort` that differ, and the cases and runs of them.
    runs: usize,
    run_cases: usize,
    differing_runs: usize,
    /// The findings against the reference, hard and soft apart.
    reference: usize,
    soft: usize,
    hard: usize,
}

impl Tally {
    /// `count` records one finding of case `index` of `seed`, with its report.
    fn count(&mut self, index: u64, seed: u64, case: &Case, finding: &Finding, shown_run: bool) {
        *self
            .reasons
            .entry((finding.side, finding.reason))
            .or_insert(0) += 1;
        if finding.side == "runs" {
            self.runs += 1;
            if shown_run {
                self.run_cases += 1;
            }
        } else if finding.soft {
            self.soft += 1;
        } else {
            self.reference += 1;
        }
        if finding.soft {
            return;
        }
        self.hard += 1;
        if self.hard <= MAX_PRINT {
            self.prints.push(format!(
                "RP|{}|{index}|seed {seed:#x}|{}: {}\n{}",
                finding.side,
                finding.reason,
                case.text(),
                finding.report,
            ));
        }
    }
}

/// The smallest case that still answers with two runs differing from one another.
struct Shrunk {
    case: Case,
    index: u64,
}

/// `group_end` returns the position behind the option at `at` and the value it takes, if any.
fn group_end(options: &[String], at: usize) -> usize {
    let word = options[at].as_str();
    let value = usize::from(TAKES_VALUE.contains(&word));
    (at + 1 + value).min(options.len())
}

/// `shorten` returns the first `lines` records of `text`, which holds `from` of them.
fn shorten(text: &Arc<[u8]>, from: usize, lines: usize, terminator: u8) -> Arc<[u8]> {
    if lines >= from {
        return Arc::clone(text);
    }
    let bytes: &[u8] = text;
    let mut end = bytes.len();
    if let Some((at, _)) = bytes
        .iter()
        .enumerate()
        .filter(|(_, byte)| **byte == terminator)
        .nth(lines.saturating_sub(1))
    {
        end = at + 1;
    }
    Arc::from(&bytes[..end])
}

/// `shrink` returns the smallest command line and input of `case` that still answer with two
/// runs differing from one another. It drops one option at a time and halves the inputs, and it
/// keeps a change only where the difference is still there after [`SHRINK_RUNS`] runs.
fn shrink(index: u64, case: &Case) -> Shrunk {
    let mut best = case.clone();
    let mut asks = SHRINK_ASKS;
    let mut at = 0;
    while at < best.options.len() && asks > 0 {
        asks -= 1;
        let end = group_end(&best.options, at);
        let mut trial = best.clone();
        trial.options.drain(at..end);
        if still_differs(&trial) {
            best = trial;
        } else {
            at = end;
        }
    }
    while asks > 0 && best.lines > LEAST_LINES {
        asks -= 1;
        let lines = LEAST_LINES.max(best.lines / 2);
        let mut trial = best.clone();
        trial.lines = lines;
        for (_, text) in &mut trial.files {
            *text = shorten(text, best.lines, lines, case.terminator);
        }
        if let Some(stdin) = &trial.stdin {
            trial.stdin = Some(shorten(stdin, best.lines, lines, case.terminator));
        }
        if still_differs(&trial) {
            best = trial;
        } else {
            break;
        }
    }
    Shrunk { case: best, index }
}

/// `still_differs` says whether [`SHRINK_RUNS`] runs of `case` answer with two of them
/// differing from one another.
fn still_differs(case: &Case) -> bool {
    let (findings, differing) = repeat(case, SHRINK_RUNS, SHRINK_RUNS / 2);
    differing > 0 || findings.iter().any(|finding| finding.side == "runs")
}

/// `compare_repeats` draws the command lines of a run, runs each of them `runs` times over its
/// own inputs, prints what differs, and asks that no run of `ssort` answer another bytes than
/// another run of the same command line, and that every result answer the reference.
fn compare_repeats(test: &str, seed: u64, cases: usize, runs: usize, scope: Scope) {
    let busy_from = runs - scope.loaded;
    let loaded = scope.loaded;
    let mut tally = Tally {
        reasons: BTreeMap::new(),
        prints: Vec::new(),
        runs: 0,
        run_cases: 0,
        differing_runs: 0,
        reference: 0,
        soft: 0,
        hard: 0,
    };
    let mut shrunk: Option<Shrunk> = None;
    let mut shapes: BTreeMap<&'static str, usize> = BTreeMap::new();
    let mut threads: BTreeMap<String, usize> = BTreeMap::new();
    for index in 0..cases as u64 {
        let case = draw(index, seed, scope);
        for shape in &case.shapes {
            *shapes.entry(shape).or_insert(0) += 1;
        }
        let parallel = case
            .options
            .iter()
            .position(|arg| arg == "--parallel")
            .and_then(|at| case.options.get(at + 1))
            .cloned()
            .unwrap_or_else(|| "default".to_string());
        *threads.entry(parallel).or_insert(0) += 1;
        let (findings, differing) = repeat(&case, runs, busy_from);
        tally.differing_runs += differing;
        for (number, finding) in findings.iter().enumerate() {
            tally.count(index, seed, &case, finding, number == 0);
        }
        if differing > 0 && shrunk.is_none() {
            shrunk = Some(shrink(index, &case));
        }
        // The counts of a long run are worth having even where the run is ended before its
        // last case, so every `PROGRESS` cases reports what was found until then.
        if index > 0 && (index + 1) % PROGRESS == 0 {
            println!(
                "{test}: {} of {cases} command lines drawn, {} runs of {} differed so far",
                index + 1,
                tally.differing_runs,
                (index as usize + 1) * runs,
            );
        }
    }
    println!(
        "{test}: {cases} command lines of {runs} runs each, {loaded} of them while every core \
         is busy, seed {seed:#x}"
    );
    for (shape, count) in &shapes {
        println!("{test}: {count} inputs of shape {shape}");
    }
    for (count, name) in threads.iter().map(|(name, count)| (*count, name)) {
        println!("{test}: {count} command lines of --parallel {name}");
    }
    println!(
        "{test}: {} runs of {} differed from the first run of the same command line, over {} \
         findings on {} cases",
        tally.differing_runs,
        cases * runs,
        tally.runs,
        tally.run_cases,
    );
    println!(
        "{test}: {} findings against the reference, {} of them only the words of a failure",
        tally.reference, tally.soft
    );
    for ((side, reason), count) in &tally.reasons {
        println!("{test}: {count} findings of {side} about {reason}");
    }
    for line in &tally.prints {
        println!("{line}");
    }
    if let Some(kept) = &shrunk {
        println!(
            "{test}: the smallest case that still differs, index {}: {}",
            kept.index,
            kept.case.text()
        );
        println!(
            "{test}: its inputs hold {} lines each, of shape {:?}",
            kept.case.lines, kept.case.shapes
        );
        let (findings, differing) = repeat(&kept.case, runs, loaded);
        println!(
            "{test}: {} of its {runs} runs differ from the first of them",
            differing
        );
        for finding in findings.iter().take(4) {
            println!("{test}: {}", finding.report);
        }
    }
    assert_eq!(
        tally.hard, 0,
        "{test}: {} findings of two runs of ssort and {} against the reference, {} of them only \
         the words of a failure; see the RP lines above (seed {seed:#x})",
        tally.runs, tally.reference, tally.soft,
    );
}

#[test]
fn the_same_command_line_on_one_input_gives_the_same_bytes_in_every_run() {
    compare_repeats(
        "the_same_command_line_on_one_input_gives_the_same_bytes_in_every_run",
        SEED,
        QUICK_CASES,
        QUICK_RUNS,
        QUICK,
    );
}

#[test]
#[ignore = "every command line over its inputs again and again, run with --ignored when a \
            machine may spend an hour"]
fn many_repeats_of_one_command_line_never_answer_another_bytes() {
    compare_repeats(
        "many_repeats_of_one_command_line_never_answer_another_bytes",
        SEED_WIDE,
        CASES,
        RUNS,
        WIDE,
    );
}
