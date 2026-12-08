//! Inputs drawn at the size limits of `ssort`, compared with the `sort` of uutils 0.10.0.
//!
//! Every size that decides what a run does is a constant of `ssort` or of a crate it uses: a
//! buffer, a run, a split, a read chunk, a key cache, a thread share, a spill threshold, or a
//! count of lines or bytes that switches a code path. `LIMITS` names each of them with its
//! file, its value, the unit a case counts, and the count of those units that first reaches
//! it. A case takes one constant and one count around it (`reach - 1`, `reach`, `reach + 1`,
//! the double of `reach` for a share of bytes, lines or threads, and the value itself plus or
//! minus one where the reaching count differs from it), builds an input of exactly that size,
//! and draws a command line over the orders the option set offers. Both programs run the case
//! in the C locale and in `en_US.UTF-8`, and their status, their bytes and the class of their
//! words are compared.
//!
//! A limit that no input reaches on this machine, such as a 32-bit line position, stands in
//! the table with the unit `Unit::Unreachable`. Its row tells the reader that the sweep knows
//! the constant and draws nothing for it.
//!
//! A merge only joins what its files already hold, so the bytes of its result are fixed once
//! those files stand in the order the run compares. A case that merges therefore has the
//! reference put every one of its files into that order before either program runs, and its
//! result is compared by the bytes. Where the order is the order of the program itself, as `-R`
//! leaves it, no order drawn from the reference is the one that merge compares: such a case keeps
//! its files in the byte order and asks only that its status be that of the reference and that
//! every line of a result be a line of the input.
//!
//! Every choice comes from `Rng` of `sortnet-testkit`, the one seeded generator of the project
//! (`docs/design-rules.md` rule 12). The case with index `i` is a pure function of the seed of
//! its run and `i`, so a reported case repeats when it is drawn again, whatever the count of
//! cases and of workers of the run.
//!
//! A reported line starts with `SZ|kind|index|locale|limit|probe`, so that a run of many cases
//! can be counted by kind and by limit, and every count of findings names its locale.

#![cfg(target_os = "linux")]

use std::collections::BTreeMap;
use std::io::{Read as _, Write as _};
use std::process::Stdio;
use std::thread;
use std::time::{Duration, Instant};

use sortnet_testkit::Rng;

#[allow(dead_code, unreachable_pub)]
mod common;

use common::{
    Case, Expect, Kind, args_of, clipped,
    draw::{below, chance, pick},
    drift, locale_ready, words_shape,
};

/// The seed the default run draws from. A case mixes the seed with its index.
const SEED: u64 = 0x5369_7A65_7341_4243;

/// The seed of the second large run.
const SEED_B: u64 = 0x4C69_6D69_7473_4244;

/// The seed of the third large run.
const SEED_C: u64 = 0x426F_756E_6473_4345;

/// The count of command lines of the run that `cargo test` starts, each in the two locales of
/// every run. The count is high enough that every row of the table is drawn several times.
const QUICK: usize = 110;

/// The count of command lines of a run that `--ignored` starts, each in the two locales.
const MANY: usize = 3_000;

/// The workers one run spreads the cases over. A case writes an input of up to
/// [`WIDE_BYTES`] bytes twice, once per program, so this run takes fewer threads than the draw
/// of a few lines takes.
const WORKERS: usize = 6;

/// The reports one run prints for the hard kinds, while it counts all of them.
const MAX_PRINT: usize = 60;

/// The count of soft reports one run prints, while it counts all of them.
const MAX_SOFT_PRINT: usize = 8;

/// The count of cases between two lines that say how far a run has come.
const PROGRESS: usize = 250;

/// The locale every run uses first.
const LOCALE_C: &str = "C";

/// The other locale every run uses.
const LOCALE_UTF8: &str = "en_US.UTF-8";

/// The most bytes of one input that the run `cargo test` starts writes.
const QUICK_BYTES: usize = 700 * 1024;

/// The most bytes of one input that an ignored run writes.
const WIDE_BYTES: usize = 4 * 1024 * 1024;

/// The most input files of a merge that a case writes.
const MOST_FILES: usize = 260;

/// The bytes of every file of a merge, held down so that a merge of many inputs stays cheap.
const MERGE_FILE_BYTES: usize = 600;

/// The most bytes of one input of a case whose order the two programs may choose among. The
/// shared comparison of such a case looks every line of a result up in the lines before it, so
/// the count of lines, not the count of bytes, is what that comparison costs.
const OPEN_BYTES: usize = 32 * 1024;

/// The bytes of every file of a merge whose order the two programs may choose among.
const OPEN_FILE_BYTES: usize = 120;

/// The bytes of the input of a case that reaches a limit of a command line value rather than
/// a limit of the text.
const SIDE_BYTES: usize = 200 * 1024;

/// The count of bytes a report keeps of one input, result or message.
const REPORT_BYTES: usize = 900;

/// The unit a case counts when it builds the input that reaches a limit.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Unit {
    /// Bytes of the whole input text.
    Bytes,
    /// Bytes of one line body, among other lines.
    Line,
    /// Lines of the input.
    Count,
    /// The bytes that `-S` names.
    Buffer,
    /// The count of threads that `--parallel` names.
    Threads,
    /// The count of files that `--batch-size` names.
    Batch,
    /// Input files of a merge.
    Inputs,
    /// Bytes of the file that `--random-source` names.
    Source,
    /// Bytes of the unordered end of a text whose rest follows itself.
    Tail,
    /// Lines that all hold the very same bytes.
    Equal,
    /// Runs of the part that `-V` keeps of one line.
    Runs,
    /// Digits of one run of digits of a `-V` line.
    Digits,
    /// The exponent of the number that leads a line.
    Exponent,
    /// Digits of that exponent.
    ExponentDigits,
    /// The version that `_POSIX2_VERSION` names.
    Posix,
    /// A limit no input reaches on this machine. The row is in the table for the reader, and
    /// the draw never picks it.
    Unreachable,
}

/// What a case adds to its command line so that the constant is reached at all.
#[derive(Clone, Copy)]
struct Shape {
    /// The order of the whole line, or the empty word for one drawn from the pool.
    order: &'static str,
    /// `-m`, so that the merge of `sortnet-extsort` reads the input.
    merge: bool,
    /// `--debug`, so that the result goes through the buffer of `output`.
    debug: bool,
    /// `-S` of 64 KiB, so that the input needs more than one run.
    spill: bool,
    /// `--parallel` above one, so that a path of several threads is taken.
    threads: bool,
    /// `-k` of one field, so that a key is built for every line.
    keys: bool,
}

/// The shape of a case that draws everything itself.
const ANY: Shape = Shape {
    order: "",
    merge: false,
    debug: false,
    spill: false,
    threads: false,
    keys: false,
};

/// One size limit, and how a case reaches it.
#[derive(Clone, Copy)]
struct Limit {
    /// The name of the constant.
    name: &'static str,
    /// The file it stands in, from the crate folder of `crates/ssort` on.
    file: &'static str,
    /// Its value. A `u128`, because one constant, the cap of an exponent of `-g`, stands above
    /// the largest number a 64-bit address can hold.
    value: u128,
    /// The unit a case counts.
    unit: Unit,
    /// The count of those units that reaches the constant for the first time.
    reach: usize,
    /// Whether the double of the reaching count is drawn too, which is the case for a share of
    /// bytes, lines or threads.
    shares: bool,
    /// What the command line has to hold for the constant to matter.
    shape: Shape,
}

/// Every size limit of `crates/ssort/**`, `sortnet-textorder`, `sortnet-extsort` and
/// `sortnet-strsort`, with the count of units that first reaches it.
const LIMITS: &[Limit] = &[
    // ssort/src/main.rs
    Limit {
        name: "BYTES_PER_THREAD",
        file: "ssort/src/main.rs",
        value: 8192,
        unit: Unit::Bytes,
        reach: 16384,
        shares: true,
        shape: ANY,
    },
    Limit {
        name: "DEFAULT_THREADS",
        file: "ssort/src/main.rs",
        value: 8,
        unit: Unit::Bytes,
        reach: 65536,
        shares: true,
        shape: ANY,
    },
    Limit {
        name: "MOST_THREADS",
        file: "ssort/src/main.rs",
        value: 256,
        unit: Unit::Threads,
        reach: 256,
        shares: false,
        shape: ANY,
    },
    Limit {
        name: "SHORT_END",
        file: "ssort/src/main.rs",
        value: 64,
        unit: Unit::Tail,
        reach: 2048,
        shares: false,
        shape: ANY,
    },
    Limit {
        name: "RANDOM_SOURCE_MAX",
        file: "ssort/src/main.rs",
        value: 1024 * 1024,
        unit: Unit::Source,
        reach: 1024 * 1024,
        shares: false,
        shape: Shape { order: "-R", ..ANY },
    },
    Limit {
        name: "RANDOM_READ",
        file: "ssort/src/main.rs",
        value: 8192,
        unit: Unit::Source,
        reach: 8192,
        shares: false,
        shape: Shape { order: "-R", ..ANY },
    },
    // ssort/src/sizes.rs
    Limit {
        name: "FALLBACK",
        file: "ssort/src/sizes.rs",
        value: 32 * 1024 * 1024,
        unit: Unit::Buffer,
        reach: 32 * 1024 * 1024,
        shares: false,
        shape: ANY,
    },
    Limit {
        name: "LEAST of the automatic size",
        file: "ssort/src/sizes.rs",
        value: 512 * 1024,
        unit: Unit::Buffer,
        reach: 512 * 1024,
        shares: false,
        shape: ANY,
    },
    Limit {
        name: "MOST of the automatic size",
        file: "ssort/src/sizes.rs",
        value: 1 << 30,
        unit: Unit::Buffer,
        reach: 1 << 30,
        shares: false,
        shape: ANY,
    },
    // ssort/src/keyed.rs
    Limit {
        name: "ENTRIES_PER_THREAD",
        file: "ssort/src/keyed.rs",
        value: 4096,
        unit: Unit::Count,
        reach: 4096,
        shares: true,
        shape: Shape {
            order: "-V",
            threads: true,
            ..ANY
        },
    },
    Limit {
        name: "RUNS_CAPACITY",
        file: "ssort/src/keyed.rs",
        value: 26,
        unit: Unit::Runs,
        reach: 26,
        shares: false,
        shape: Shape { order: "-V", ..ANY },
    },
    Limit {
        name: "MOST_DIGITS",
        file: "ssort/src/keyed.rs",
        value: 254,
        unit: Unit::Digits,
        reach: 254,
        shares: false,
        shape: Shape { order: "-V", ..ANY },
    },
    Limit {
        name: "the u32 place of a -V entry",
        file: "ssort/src/keyed.rs",
        value: u32::MAX as u128,
        unit: Unit::Unreachable,
        reach: 0,
        shares: false,
        shape: ANY,
    },
    // ssort/src/output.rs
    Limit {
        name: "WRITE_BUFFER",
        file: "ssort/src/output.rs",
        value: 1 << 16,
        unit: Unit::Bytes,
        reach: 1 << 16,
        shares: false,
        shape: Shape { debug: true, ..ANY },
    },
    // ssort/src/external.rs
    Limit {
        name: "FIRST of the merge compare",
        file: "ssort/src/external.rs",
        value: 8,
        unit: Unit::Line,
        reach: 8,
        shares: false,
        shape: Shape { merge: true, ..ANY },
    },
    // ssort/src/spill.rs
    Limit {
        name: "START of the reference read",
        file: "ssort/src/spill.rs",
        value: 8 * 1024,
        unit: Unit::Buffer,
        reach: 8 * 1024,
        shares: true,
        shape: Shape { spill: true, ..ANY },
    },
    Limit {
        name: "GROW of the reference read",
        file: "ssort/src/spill.rs",
        value: 64 * 1024,
        unit: Unit::Buffer,
        reach: 64 * 1024,
        shares: true,
        shape: Shape { spill: true, ..ANY },
    },
    Limit {
        name: "MOST of the reference read",
        file: "ssort/src/spill.rs",
        value: 512 * 1024 * 1024,
        unit: Unit::Buffer,
        reach: 512 * 1024 * 1024,
        shares: true,
        shape: Shape { spill: true, ..ANY },
    },
    Limit {
        name: "FLOOR of a run without -S",
        file: "ssort/src/spill.rs",
        value: 8 * 1024 * 1024,
        unit: Unit::Unreachable,
        reach: 0,
        shares: false,
        shape: ANY,
    },
    // sortnet-extsort/src/lib.rs
    Limit {
        name: "Budget::MAX",
        file: "sortnet-extsort/src/lib.rs",
        value: 1 << 30,
        unit: Unit::Buffer,
        reach: 1 << 30,
        shares: false,
        shape: ANY,
    },
    Limit {
        name: "Batch::MIN",
        file: "sortnet-extsort/src/lib.rs",
        value: 2,
        unit: Unit::Batch,
        reach: 2,
        shares: false,
        shape: Shape { merge: true, ..ANY },
    },
    Limit {
        name: "the highest default batch",
        file: "sortnet-extsort/src/lib.rs",
        value: 256,
        unit: Unit::Batch,
        reach: 256,
        shares: false,
        shape: Shape { merge: true, ..ANY },
    },
    Limit {
        name: "the lowest default batch",
        file: "sortnet-extsort/src/lib.rs",
        value: 32,
        unit: Unit::Batch,
        reach: 32,
        shares: false,
        shape: Shape { merge: true, ..ANY },
    },
    // sortnet-extsort/src/feeder.rs
    Limit {
        name: "READ",
        file: "sortnet-extsort/src/feeder.rs",
        value: 64 * 1024,
        unit: Unit::Bytes,
        reach: 64 * 1024,
        shares: true,
        shape: Shape { merge: true, ..ANY },
    },
    Limit {
        name: "AHEAD",
        file: "sortnet-extsort/src/feeder.rs",
        value: 2,
        unit: Unit::Bytes,
        reach: 2 * 64 * 1024,
        shares: true,
        shape: Shape { merge: true, ..ANY },
    },
    Limit {
        name: "OVERALL",
        file: "sortnet-extsort/src/feeder.rs",
        value: 16 * 64 * 1024,
        unit: Unit::Inputs,
        reach: 16,
        shares: false,
        shape: Shape { merge: true, ..ANY },
    },
    Limit {
        name: "LEAST of a merge buffer",
        file: "sortnet-extsort/src/feeder.rs",
        value: 8 * 1024,
        unit: Unit::Inputs,
        reach: 129,
        shares: false,
        shape: Shape { merge: true, ..ANY },
    },
    Limit {
        name: "GROW",
        file: "sortnet-extsort/src/feeder.rs",
        value: 64 * 1024,
        unit: Unit::Bytes,
        reach: 64 * 1024,
        shares: true,
        shape: Shape { spill: true, ..ANY },
    },
    Limit {
        name: "INDEXABLE",
        file: "sortnet-extsort/src/feeder.rs",
        value: u32::MAX as u128,
        unit: Unit::Unreachable,
        reach: 0,
        shares: false,
        shape: ANY,
    },
    // sortnet-extsort/src/merge.rs
    Limit {
        name: "WRITABLE",
        file: "sortnet-extsort/src/merge.rs",
        value: 256 * 1024,
        unit: Unit::Bytes,
        reach: 256 * 1024,
        shares: true,
        shape: Shape { merge: true, ..ANY },
    },
    // sortnet-extsort/src/run.rs
    Limit {
        name: "WRITING",
        file: "sortnet-extsort/src/run.rs",
        value: 1,
        unit: Unit::Bytes,
        reach: 2 * 64 * 1024,
        shares: true,
        shape: Shape { spill: true, ..ANY },
    },
    // sortnet-strsort/src/lib.rs
    Limit {
        name: "NUMBER_BYTES",
        file: "sortnet-strsort/src/lib.rs",
        value: 8,
        unit: Unit::Line,
        reach: 8,
        shares: false,
        shape: ANY,
    },
    Limit {
        name: "COMPARE_AT_MOST",
        file: "sortnet-strsort/src/lib.rs",
        value: 32,
        unit: Unit::Equal,
        reach: 32,
        shares: false,
        shape: ANY,
    },
    Limit {
        name: "PARALLEL_FROM of the string sort",
        file: "sortnet-strsort/src/lib.rs",
        value: 1 << 14,
        unit: Unit::Count,
        reach: 1 << 14,
        shares: true,
        shape: Shape {
            threads: true,
            ..ANY
        },
    },
    Limit {
        name: "COMPARE_ON_THREADS_FROM",
        file: "sortnet-strsort/src/lib.rs",
        value: 1 << 14,
        unit: Unit::Count,
        reach: 1 << 14,
        shares: true,
        shape: Shape {
            order: "-V",
            threads: true,
            ..ANY
        },
    },
    Limit {
        name: "BUCKETS_PER_THREAD",
        file: "sortnet-strsort/src/lib.rs",
        value: 8,
        unit: Unit::Count,
        reach: 64,
        shares: true,
        shape: Shape {
            threads: true,
            ..ANY
        },
    },
    Limit {
        name: "SAMPLES_PER_BUCKET",
        file: "sortnet-strsort/src/lib.rs",
        value: 16,
        unit: Unit::Count,
        reach: 1024,
        shares: true,
        shape: Shape {
            threads: true,
            ..ANY
        },
    },
    Limit {
        name: "MERGE_BLOCK",
        file: "sortnet-strsort/src/lib.rs",
        value: 1 << 12,
        unit: Unit::Count,
        reach: 1 << 14,
        shares: true,
        shape: Shape {
            threads: true,
            ..ANY
        },
    },
    Limit {
        name: "MERGE_ON_THREADS_FROM",
        file: "sortnet-strsort/src/lib.rs",
        value: 4 * (1 << 12),
        unit: Unit::Count,
        reach: 4 * (1 << 12),
        shares: true,
        shape: Shape {
            threads: true,
            ..ANY
        },
    },
    // sortnet-strsort/src/lines.rs
    Limit {
        name: "PARALLEL_FROM of a text",
        file: "sortnet-strsort/src/lines.rs",
        value: 1 << 18,
        unit: Unit::Bytes,
        reach: 1 << 18,
        shares: true,
        shape: ANY,
    },
    Limit {
        name: "CHECK_READ",
        file: "sortnet-strsort/src/lines.rs",
        value: 1 << 16,
        unit: Unit::Line,
        reach: 1 << 16,
        shares: false,
        shape: ANY,
    },
    Limit {
        name: "PIECE_BYTES",
        file: "sortnet-strsort/src/lines.rs",
        value: 1 << 18,
        unit: Unit::Bytes,
        reach: 1 << 18,
        shares: true,
        shape: Shape {
            threads: true,
            ..ANY
        },
    },
    Limit {
        name: "SCAN_PART",
        file: "sortnet-strsort/src/lines.rs",
        value: 1 << 13,
        unit: Unit::Count,
        reach: 1 << 13,
        shares: false,
        shape: Shape {
            threads: true,
            ..ANY
        },
    },
    Limit {
        name: "SCANS_AHEAD_PER_WORKER",
        file: "sortnet-strsort/src/lines.rs",
        value: 2,
        unit: Unit::Count,
        reach: 4 * (1 << 13),
        shares: true,
        shape: Shape {
            threads: true,
            ..ANY
        },
    },
    Limit {
        name: "WRITE_CHUNK",
        file: "sortnet-strsort/src/lines.rs",
        value: 1 << 16,
        unit: Unit::Bytes,
        reach: 1 << 16,
        shares: false,
        shape: ANY,
    },
    Limit {
        name: "WRITE_ON_THREADS_FROM",
        file: "sortnet-strsort/src/lines.rs",
        value: (1 << 18) / 32,
        unit: Unit::Count,
        reach: (1 << 18) / 32,
        shares: true,
        shape: Shape {
            threads: true,
            ..ANY
        },
    },
    // sortnet-textorder
    Limit {
        name: "WORD of the collation key",
        file: "sortnet-textorder/src/collate.rs",
        value: 8,
        unit: Unit::Line,
        reach: 8,
        shares: false,
        shape: Shape { keys: true, ..ANY },
    },
    Limit {
        name: "SALT_LEN",
        file: "sortnet-textorder/src/lib.rs",
        value: 16,
        unit: Unit::Source,
        reach: 16,
        shares: false,
        shape: Shape { order: "-R", ..ANY },
    },
    Limit {
        name: "EXPONENT_CAP",
        file: "sortnet-textorder/src/general.rs",
        value: 1u128 << 70,
        unit: Unit::ExponentDigits,
        reach: 22,
        shares: false,
        shape: Shape { order: "-g", ..ANY },
    },
    Limit {
        name: "the one byte of an exponent",
        file: "sortnet-textorder/src/number.rs",
        value: 126,
        unit: Unit::Exponent,
        reach: 126,
        shares: false,
        shape: ANY,
    },
    Limit {
        name: "TRADITIONAL of _POSIX2_VERSION",
        file: "sortnet-textorder/src/fields.rs",
        value: 200_112,
        unit: Unit::Posix,
        reach: 200_112,
        shares: false,
        shape: ANY,
    },
    Limit {
        name: "MODERN of _POSIX2_VERSION",
        file: "sortnet-textorder/src/fields.rs",
        value: 200_809,
        unit: Unit::Posix,
        reach: 200_809,
        shares: false,
        shape: ANY,
    },
];

/// The orders of the whole line that a case may draw. The empty word asks for none.
const ORDERS: &[&str] = &[
    "", "", "", "-n", "-g", "-h", "-V", "-M", "-f", "-d", "-i", "-n", "-V", "-g",
];

/// The letters of a key definition, without the `V` and the `R` whose orders leave the result
/// of the run open.
const KEY_LETTERS: &[&str] = &["", "", "b", "n", "f", "b", "n"];

/// The keys a case may ask for. The letter `r` stands on no key of the whole line: `docs/design.md`
/// lets `ssort` reverse on it while the reference ignores it, and a key that runs to the end of
/// the line is such a key.
const KEYS: &[&str] = &["1", "2", "1,2", "2,3", "1.2-1.4", "3", "1b", "2n"];

/// The separators of fields that `-t` names.
const SEPARATORS: &[&str] = &[",", ":", "|", "#", ".", " "];

/// The words a line is made of. The pools hold what every drawn order has to compare: plain
/// words, numbers of `-n` and `-g`, sizes of `-h`, month names of `-M`, version numbers of
/// `-V`, blanks for `-b`, letters of another case for `-f`, letters that `-d` and `-i` leave
/// out, and the letters beyond ASCII that only a collation orders.
const POOL: &[&[u8]] = &[
    b"alpha",
    b"beta",
    b"gamma",
    b"delta",
    b"epsilon",
    b"zeta",
    b"eta",
    b"theta",
    b"kappa",
    b"lam",
    b"1",
    b"2",
    b"10",
    b"9",
    b"-3",
    b"+4",
    b"1.5",
    b"2.25",
    b"0.5",
    b".5",
    b"1e3",
    b"1e-3",
    b"1E7",
    b"007",
    b"0012",
    b"1,5",
    b"NaN",
    b"inf",
    b"-inf",
    b"Jan",
    b"Feb",
    b"MAR",
    b"apr",
    b"DEC",
    b"may",
    b"november",
    b"v1",
    b"1.2",
    b"1.10",
    b"1.2.10",
    b"2.0",
    b"10-2",
    b"v2.3.4",
    b"a-1",
    b"1K",
    b"2M",
    b"1G",
    b"512",
    b"1k",
    b"1KiB",
    b"3T",
    b"",
    b" ",
    b"  ",
    b"\t",
    b"a b",
    b"A",
    b"Z",
    b"z",
    b"_",
    b"~",
    b"-",
    b"=",
    b"!",
    b"#",
    b"caf\xc3\xa9",
    b"\xc3\x84hn",
    b"\xc3\x9fstra\xc3\x9f",
    b"a\x01b",
    b"a b",
];

/// `word` returns one drawn member of [`POOL`].
fn word(rng: &mut Rng) -> &'static [u8] {
    pick(rng, POOL)
}

/// `one_line` returns one drawn line of ordinary text, without its terminator.
fn one_line(rng: &mut Rng) -> Vec<u8> {
    let parts = 1 + below(rng, 3);
    let mut line = Vec::new();
    for part in 0..parts {
        if part != 0 {
            line.push(*pick(rng, b"  \t"));
        }
        line.extend_from_slice(word(rng));
    }
    line
}

/// `lines` returns `count` drawn lines, each ended by `terminator`.
fn lines(rng: &mut Rng, count: usize, terminator: u8) -> Vec<u8> {
    let mut text = Vec::new();
    for _ in 0..count {
        text.extend_from_slice(&one_line(rng));
        text.push(terminator);
    }
    text
}

/// `filled` returns drawn text of exactly `bytes` bytes. The last line ends where the count of
/// bytes ends, with or without its terminator.
fn filled(rng: &mut Rng, bytes: usize, terminator: u8) -> Vec<u8> {
    let mut text = lines(rng, bytes / 9 + 2, terminator);
    while text.len() < bytes {
        text.extend_from_slice(&one_line(rng));
        text.push(terminator);
    }
    text.truncate(bytes);
    text
}

/// `one_long_line` returns text that holds one line of `longest` bytes among `others` drawn
/// lines, so that the long line is neither the first nor the last of the text.
fn one_long_line(rng: &mut Rng, longest: usize, others: usize, terminator: u8) -> Vec<u8> {
    let mut text = lines(rng, others / 2, terminator);
    text.extend(std::iter::repeat_n(b'x', longest));
    text.push(terminator);
    text.extend_from_slice(&lines(rng, others - others / 2, terminator));
    text
}

/// `equal_group` returns text that holds `group` lines of the very same bytes among drawn
/// lines. The group stands together, or is scattered through the text, as the draw decides.
fn equal_group(rng: &mut Rng, group: usize, terminator: u8, together: bool) -> Vec<u8> {
    let same = one_line(rng);
    let others = lines(rng, 60, terminator);
    let mut text = Vec::new();
    if together {
        for _ in 0..group {
            text.extend_from_slice(&same);
            text.push(terminator);
        }
        text.extend_from_slice(&others);
        return text;
    }
    let all = {
        let mut all = others
            .split(|&byte| byte == terminator)
            .filter(|line| !line.is_empty())
            .collect::<Vec<&[u8]>>();
        for _ in 0..group {
            let at = below(rng, all.len() + 1);
            all.insert(at, &same);
        }
        all
    };
    for line in all {
        text.extend_from_slice(line);
        text.push(terminator);
    }
    text
}

/// `runs_of` returns text whose first line holds `runs` runs of the part that `-V` keeps: runs
/// of digits and runs of letters, side by side.
fn runs_of(rng: &mut Rng, runs: usize, terminator: u8) -> Vec<u8> {
    let mut line = Vec::new();
    for run in 0..runs {
        let length = 1 + below(rng, 3);
        if run % 2 == 0 {
            line.extend(std::iter::repeat_n(b'7' + (run % 3) as u8, length));
        } else {
            line.extend(std::iter::repeat_n(b'p' + (run % 4) as u8, length));
        }
    }
    let mut text = Vec::new();
    text.extend_from_slice(&line);
    text.push(terminator);
    text.extend_from_slice(&lines(rng, 40, terminator));
    text
}

/// `digits_of` returns text whose first line holds one run of `digits` digits.
fn digits_of(rng: &mut Rng, digits: usize, terminator: u8) -> Vec<u8> {
    let mut line = b"v".to_vec();
    line.extend(std::iter::repeat_n(b'3', digits));
    line.extend_from_slice(b".1z");
    let mut text = Vec::new();
    text.extend_from_slice(&line);
    text.push(terminator);
    text.extend_from_slice(&lines(rng, 40, terminator));
    text
}

/// `exponent_of` returns text whose first lines hold numbers whose exponent is `value` and the
/// counts around it, so that the byte of `append_exponent` that names the usual range is
/// crossed within one input.
fn exponent_of(rng: &mut Rng, value: usize, terminator: u8) -> Vec<u8> {
    let mut text = Vec::new();
    for step in 0..5i64 {
        let exponent = (value as i64 - 2 + step).max(0) as usize;
        text.extend_from_slice(b"1e");
        text.extend_from_slice(exponent.to_string().as_bytes());
        text.push(b' ');
        text.extend_from_slice(word(rng));
        text.push(terminator);
    }
    text.extend_from_slice(&lines(rng, 30, terminator));
    text
}

/// `exponent_digits` returns text whose first lines hold numbers whose exponent has `digits`
/// digits, every one of them a nine, which is the largest exponent of that count of digits.
fn exponent_digits(rng: &mut Rng, digits: usize, terminator: u8) -> Vec<u8> {
    let mut text = Vec::new();
    for offset in [0usize, 1, 2] {
        text.extend_from_slice(b"1e");
        text.extend(std::iter::repeat_n(b'9', digits + offset));
        text.push(terminator);
    }
    for offset in [0usize, 1, 2] {
        text.extend_from_slice(b"-1e");
        text.extend(std::iter::repeat_n(b'9', digits + offset));
        text.push(terminator);
    }
    text.extend_from_slice(&lines(rng, 30, terminator));
    text
}

/// `nearly_sorted` returns text that follows itself until its last `tail` bytes, which do not.
/// The ordered start holds 63 bytes of every 64 of the text, which is where the fast path of
/// `SHORT_END` starts and stops to hold. The unordered end begins below the last line of the
/// ordered start and falls as it goes.
fn nearly_sorted(rng: &mut Rng, tail: usize, terminator: u8) -> Vec<u8> {
    let mut head: Vec<Vec<u8>> = (0..tail / 8 + 16)
        .map(|_| one_line(rng))
        .filter(|line| !line.is_empty())
        .collect();
    head.sort();
    let mut text = Vec::new();
    while text.len() < 63 * tail {
        for line in &head {
            text.extend_from_slice(line);
            text.push(terminator);
        }
    }
    text.truncate(63 * tail);
    let mut end: Vec<Vec<u8>> = (0..tail / 8 + 16)
        .map(|_| one_line(rng))
        .filter(|line| !line.is_empty())
        .collect();
    end.sort();
    end.reverse();
    if let (Some(first), Some(last)) = (end.first_mut(), head.last()) {
        first.insert(0, last[0].saturating_sub(1));
    }
    while text.len() < 64 * tail {
        for line in &end {
            text.extend_from_slice(line);
            text.push(terminator);
        }
    }
    text.truncate(64 * tail);
    text
}

/// `merge_files` returns `count` files of `bytes` bytes each of drawn text.
fn merge_files(
    rng: &mut Rng,
    count: usize,
    bytes: usize,
    terminator: u8,
) -> Vec<(String, Vec<u8>)> {
    (0..count)
        .map(|number| {
            let text = filled(rng, bytes, terminator);
            (format!("sz-{number:03}.txt"), text)
        })
        .collect()
}

/// `split_files` returns `parts` files that hold `total` bytes together, which is what a merge
/// of a text of `total` bytes reads.
fn split_files(
    rng: &mut Rng,
    total: usize,
    parts: usize,
    terminator: u8,
) -> Vec<(String, Vec<u8>)> {
    let parts = parts.clamp(1, 5).min(total.max(1));
    let shares = split_of(rng, total, parts);
    shares
        .into_iter()
        .enumerate()
        .map(|(number, bytes)| {
            let text = filled(rng, bytes, terminator);
            (format!("sz-{number:03}.txt"), text)
        })
        .collect()
}

/// `split_of` returns `parts` counts of bytes that add up to `total`.
fn split_of(rng: &mut Rng, total: usize, parts: usize) -> Vec<usize> {
    let mut bounds: Vec<usize> = (0..parts.saturating_sub(1))
        .map(|_| below(rng, total + 1))
        .collect();
    bounds.sort_unstable();
    bounds.push(total);
    let mut behind = 0;
    bounds
        .into_iter()
        .map(|at| {
            let count = at - behind;
            behind = at;
            count
        })
        .collect()
}

/// `sort_records` puts the records of `text` into the byte order, each of them ended by
/// `terminator` as it is.
fn sort_records(text: &mut Vec<u8>, terminator: u8) {
    let mut records = sorted_records(text, terminator);
    records.sort_unstable();
    text.clear();
    for record in records {
        text.extend_from_slice(&record);
        text.push(terminator);
    }
}

/// `sorted_records` returns the records of `text`, without their terminators. A last record
/// without its terminator is a record.
fn sorted_records(text: &[u8], terminator: u8) -> Vec<Vec<u8>> {
    let mut records = Vec::new();
    let mut start = 0;
    for (at, &byte) in text.iter().enumerate() {
        if byte == terminator {
            records.push(text[start..at].to_vec());
            start = at + 1;
        }
    }
    if start < text.len() {
        records.push(text[start..].to_vec());
    }
    records
}

/// The bytes one read of the file of `--random-source` may hold.
const SOURCE_BYTES: &[u8] = b"0123456789abcdefgHIJKLMNOPQRSTUVWXYZ \t,";

/// The most time the reference may take to put one merge input into the order of a run. A file
/// it makes nothing of stays as the draw wrote it, and its row falls back to the reading of an
/// order the run chooses for itself.
const REFERENCE_WAIT: Duration = Duration::from_secs(20);

/// `source_of` returns `bytes` bytes of a random source that both programs hash the same way.
fn source_of(rng: &mut Rng, bytes: usize) -> Vec<u8> {
    (0..bytes)
        .map(|_| SOURCE_BYTES[below(rng, SOURCE_BYTES.len())])
        .collect()
}

/// `order_args` returns the part of a command line that decides the order of its lines: the
/// order of the whole line, `-r`, `-s`, `-z`, the separator and the keys, each with its value,
/// and the two operands of the obsolete key form. The name of a file the run reads is no order
/// and is left out with every other argument.
fn order_args(args: &[String]) -> Vec<String> {
    const TAKES_VALUE: [&str; 2] = ["-t", "-k"];
    const PLAIN: [&str; 5] = ["-r", "-s", "-z", "+1", "-2"];
    let mut kept: Vec<String> = Vec::new();
    let mut index = 0;
    while index < args.len() {
        let arg = args[index].as_str();
        if TAKES_VALUE.contains(&arg) {
            kept.push(arg.to_string());
            if let Some(value) = args.get(index + 1) {
                kept.push(value.clone());
            }
            index += 2;
            continue;
        }
        if PLAIN.contains(&arg) || (!arg.is_empty() && ORDERS.contains(&arg)) {
            kept.push(arg.to_string());
        }
        index += 1;
    }
    kept
}

/// `ordered_by_reference` returns the bytes that the reference writes for `text` under the
/// command line `words`, the environment `variables` and the locale `locale`. It returns nothing
/// where the reference does not end well, on an argument it will not read as well as on a run of
/// its own, or where the run does not end within [`REFERENCE_WAIT`].
fn ordered_by_reference(
    words: &[String],
    text: &[u8],
    variables: &[(String, String)],
    locale: &str,
) -> Option<Vec<u8>> {
    let arguments: Vec<&str> = words.iter().map(String::as_str).collect();
    let mut command = common::command(&common::uutils(), &arguments, &std::env::temp_dir());
    command
        .env("LC_ALL", locale)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    for (name, value) in variables {
        command.env(name, value);
    }
    let mut child = command.spawn().ok()?;
    // Each stream goes to a thread of its own, because a text longer than a pipe would else leave
    // the reference and this run waiting on each other, each writing what the other never reads.
    let input = child.stdin.take()?;
    let output = child.stdout.take()?;
    let text = text.to_vec();
    let writer = thread::spawn(move || {
        let mut input = input;
        input.write_all(&text).is_ok() && input.flush().is_ok()
    });
    let reader = thread::spawn(move || {
        let mut output = output;
        let mut bytes = Vec::new();
        output.read_to_end(&mut bytes).is_ok().then_some(bytes)
    });
    let start = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {
                if start.elapsed() >= REFERENCE_WAIT {
                    let _ = child.kill();
                    let _ = child.wait();
                    return None;
                }
                thread::sleep(Duration::from_millis(1));
            }
            Err(_) => return None,
        }
    };
    if !status.success() || !writer.join().unwrap_or(false) {
        return None;
    }
    reader.join().unwrap_or(None)
}

/// One drawn case: the command line, the input, and how the two results are compared.
struct Plan {
    /// The command line, without the name of the program.
    args: Vec<String>,
    /// The bytes the case writes on the standard input.
    stdin: Vec<u8>,
    /// The files the case writes in the folder of the run, with their names.
    files: Vec<(String, Vec<u8>)>,
    /// The text of every input of a merge, by the name the merge reads it under.
    merge_inputs: Vec<(String, Vec<u8>)>,
    /// The command line that puts one merge input into the order the run compares, and nothing
    /// where the order of the run is the order of the program itself.
    merge_order: Option<Vec<String>>,
    /// The environment beyond what the comparison sets.
    variables: Vec<(String, String)>,
    /// How the two results are compared.
    expect: Expect,
    /// The limit the case reaches.
    limit: &'static Limit,
    /// The count of units the input holds.
    probe: usize,
    /// Whether the case drew an open order, whose own result only has to hold the lines of the
    /// input.
    open: bool,
}

impl Plan {
    /// `case` returns the harness case of this plan, run in `locale`.
    ///
    /// A merge only joins what its files already hold, so the files of a merge row are written
    /// as the reference writes them for the order of the row. Where the reference makes nothing
    /// of a file, that file keeps the bytes it was drawn with, and the row falls back to the
    /// reading of an order the run chooses for itself: no result of such a merge is fixed by
    /// its inputs, because the runs stand in no order either program compares them in.
    fn case(&mut self, locale: &str) -> Case {
        let words: Vec<&str> = self.args.iter().map(String::as_str).collect();
        let mut case = Case::bytes(&words, &self.stdin);
        for (name, content) in &self.files {
            case = case.file(name.as_bytes(), content);
        }
        let mut fell_back = false;
        for (name, text) in &self.merge_inputs {
            let ordered = match &self.merge_order {
                Some(words) => {
                    let made = ordered_by_reference(words, text, &self.variables, locale);
                    fell_back |= made.is_none();
                    made
                }
                None => None,
            };
            let content = ordered.as_deref().unwrap_or(text.as_slice());
            case = case.file(name.as_bytes(), content);
        }
        if fell_back {
            self.expect = Expect::Members;
        }
        for (name, value) in &self.variables {
            case = case.var(name, value);
        }
        case = case.clip_report(REPORT_BYTES);
        if locale != LOCALE_C {
            case = case.var("LC_ALL", locale);
        }
        case.expect(self.expect)
    }
}

/// `draw` returns the case of `index`, a pure function of `seed` and the index. `bytes` caps
/// one input, which is how the default run keeps its inputs small.
fn draw(index: u64, seed: u64, bytes: usize) -> Plan {
    let mut rng = Rng::new(seed ^ index.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let limit = loop {
        let limit = pick(&mut rng, LIMITS);
        if limit.unit != Unit::Unreachable {
            break limit;
        }
    };
    let probe = probe_of(&mut rng, limit);
    let terminator = if chance(&mut rng, 12) { 0 } else { b'\n' };
    let mut args: Vec<String> = Vec::new();
    let mut files: Vec<(String, Vec<u8>)> = Vec::new();
    let mut variables: Vec<(String, String)> = Vec::new();

    // The order of the whole line, and the modifiers that stand on their own. A key with an
    // order of its own is one of the points where `docs/design.md` lets `ssort` answer otherwise
    // on purpose, so the two are not drawn together. A row that needs a key keeps its key and
    // loses the order.
    let drawn = if limit.shape.order.is_empty() {
        *pick(&mut rng, ORDERS)
    } else {
        limit.shape.order
    };
    let numeric = matches!(drawn, "-n" | "-g" | "-h" | "-V" | "-M");
    let order = if limit.shape.keys && numeric {
        ""
    } else {
        drawn
    };
    let keys = limit.shape.keys || (!numeric && chance(&mut rng, 25));
    if !order.is_empty() {
        args.push(order.to_string());
    }
    let merge = limit.shape.merge || chance(&mut rng, 10);
    let check = !merge && chance(&mut rng, 12);
    // `--debug` marks every line it writes, and the marking of an order that design decision
    // D30 leaves open is no longer comparable with the marking of the other program.
    let debug = limit.shape.debug || (chance(&mut rng, 6) && limit.shape.order != "-R");
    let reverse = chance(&mut rng, 18);
    let stable = chance(&mut rng, 15);
    let unique = chance(&mut rng, 15) && order != "-R";
    let separator = chance(&mut rng, 20);

    if merge {
        args.push("-m".to_string());
    }
    if check {
        let word = *pick(
            &mut rng,
            &["-c", "-c", "--check=quiet", "--check=diagnose-first", "-C"],
        );
        args.push(word.to_string());
    }
    if debug && !merge {
        args.push("--debug".to_string());
    }
    if reverse {
        args.push("-r".to_string());
    }
    if stable {
        args.push("-s".to_string());
    }
    if unique {
        args.push("-u".to_string());
    }
    if terminator == 0 {
        args.push("-z".to_string());
    }
    if separator {
        args.push("-t".to_string());
        args.push((*pick(&mut rng, SEPARATORS)).to_string());
    }

    // The keys. A key of the whole line with the letter `r` of its own is left out: both
    // programs read that one, and `docs/design.md` leaves the answer of the reference open.
    if keys {
        let count = 1 + usize::from(chance(&mut rng, 25));
        for _ in 0..count {
            let field = *pick(&mut rng, KEYS);
            let letters = *pick(&mut rng, KEY_LETTERS);
            if field.contains(letters) && !letters.is_empty() {
                args.push("-k".to_string());
                args.push(field.to_string());
                continue;
            }
            args.push("-k".to_string());
            args.push(format!("{field}{letters}"));
        }
    }

    // The buffer, the threads, the batch, the folder of temporary files and the file of the
    // random source, as the limit under test asks for them or as the draw adds them.
    let mut open = order == "-R";
    match limit.unit {
        Unit::Buffer => {
            args.push("-S".to_string());
            args.push(format!("{probe}b"));
        }
        Unit::Threads => {
            args.push("--parallel".to_string());
            args.push(probe.to_string());
        }
        Unit::Batch => {
            args.push("--batch-size".to_string());
            args.push(probe.to_string());
        }
        Unit::Inputs => {
            for number in 0..probe.min(MOST_FILES) {
                args.push(format!("sz-{number:03}.txt"));
            }
        }
        Unit::Source => {
            files.push((
                "sz-source.bin".to_string(),
                source_of(&mut rng, probe.max(1)),
            ));
            if order != "-R" {
                args.push("-R".to_string());
            }
            args.push("--random-source=sz-source.bin".to_string());
            open = true;
        }
        Unit::Posix => {
            variables.push(("_POSIX2_VERSION".to_string(), probe.to_string()));
            args.push("+1".to_string());
            args.push("-2".to_string());
        }
        Unit::Bytes
        | Unit::Line
        | Unit::Count
        | Unit::Tail
        | Unit::Equal
        | Unit::Runs
        | Unit::Digits
        | Unit::Exponent
        | Unit::ExponentDigits
        | Unit::Unreachable => {}
    }
    if limit.shape.spill {
        args.push("-S".to_string());
        args.push("65536b".to_string());
    }
    if limit.shape.threads {
        args.push("--parallel".to_string());
        args.push((2 + below(&mut rng, 7)).to_string());
    }
    if chance(&mut rng, 25) {
        args.push("-T".to_string());
        args.push(".".to_string());
    }
    if chance(&mut rng, 20) && !check {
        args.push("-o".to_string());
        args.push("sz-out.txt".to_string());
    }

    // A merge only joins what its files already hold. The result of a merge is fixed by its
    // files once those stand in the order the run compares, and the bytes of such a result are
    // what the row asks for: both programs take the least head of their runs and let the earlier
    // input win a compare that says equal. Where no such order stands, the case keeps its files
    // in the byte order the draw gives them and asks only that every line of a result be a line
    // of the input, because no result of such a merge is fixed by its inputs. `docs/design.md`
    // names the orders that give no single order at all: an order that weighs a number beside
    // the places of a key, which the operands of a case of obsolete positions are, and the order
    // of `-R`, which every program draws for itself.
    let obscure = limit.unit == Unit::Posix && numeric;
    // `-V` weighs a run of digits against the letters beside it, so two lines can be equal to a
    // third and not to one another. `-s` and `-u` leave the compare there, where a plain `-V`
    // ends in the bytes of the line and makes the order a whole one.
    let version_free = merge && order == "-V" && (stable || unique);
    let free = open || (obscure && !order.is_empty()) || version_free;
    // The files of a merge row stand in the order the run compares, which the reference knows and
    // this draw does not. A row that leaves the order to the program itself has no such order to
    // ask the reference for: its files keep the byte order of the draw, and no result of such a
    // merge is fixed by its inputs, so only its status and the lines it may name are asked of it.
    let merge_order = if merge && !free {
        Some(order_args(&args))
    } else {
        None
    };
    let expect = if !free {
        Expect::Equal
    } else if merge {
        Expect::Members
    } else {
        Expect::Grouped
    };
    let room = if expect == Expect::Equal {
        bytes
    } else {
        OPEN_BYTES
    };
    let file_bytes = if expect == Expect::Equal {
        MERGE_FILE_BYTES
    } else {
        OPEN_FILE_BYTES
    };

    // The input. A merge reads files, so there the text of the run stands in files and the
    // standard input stays empty. Elsewhere the text stands on the standard input alone, which
    // keeps the count of bytes under test exact.
    let mut merge_inputs: Vec<(String, Vec<u8>)> = Vec::new();
    let mut stdin = match limit.unit {
        Unit::Buffer => filled(&mut rng, (probe + probe / 2).min(room), terminator),
        Unit::Bytes | Unit::Threads | Unit::Batch => filled(&mut rng, probe.min(room), terminator),
        Unit::Line => one_long_line(&mut rng, probe.min(room), 60, terminator),
        Unit::Count => lines(&mut rng, probe, terminator),
        Unit::Equal => {
            let together = chance(&mut rng, 50);
            equal_group(&mut rng, probe, terminator, together)
        }
        Unit::Runs => runs_of(&mut rng, probe, terminator),
        Unit::Digits => digits_of(&mut rng, probe, terminator),
        Unit::Exponent => exponent_of(&mut rng, probe, terminator),
        Unit::ExponentDigits => exponent_digits(&mut rng, probe, terminator),
        Unit::Tail => nearly_sorted(&mut rng, probe, terminator),
        Unit::Inputs => Vec::new(),
        Unit::Source | Unit::Posix => {
            if limit.unit == Unit::Posix {
                lines(&mut rng, 20, terminator)
            } else {
                filled(&mut rng, SIDE_BYTES.min(room), terminator)
            }
        }
        Unit::Unreachable => Vec::new(),
    };
    if merge {
        merge_inputs = if limit.unit == Unit::Inputs {
            merge_files(&mut rng, probe.min(MOST_FILES), file_bytes, terminator)
        } else {
            let parts = 1 + below(&mut rng, 4);
            let parts = split_files(&mut rng, probe.min(room), parts, terminator);
            args.extend(parts.iter().map(|(name, _)| name.clone()));
            parts
        };
        // A row that leaves the order to the program itself keeps the byte order of the draw in
        // its files, because the reference could only order them by an order the run then does
        // not compare. Every other merge row has them ordered where it runs them.
        if merge_order.is_none() {
            for (_, text) in &mut merge_inputs {
                sort_records(text, terminator);
            }
        }
        stdin = Vec::new();
    }
    Plan {
        args,
        stdin,
        files,
        merge_inputs,
        merge_order,
        variables,
        expect,
        limit,
        probe,
        open,
    }
}

/// `probe_of` returns the count of units the case of `limit` builds: the reaching count with
/// its neighbours, the double of it for a share, and the value of the constant itself where
/// that differs from the reaching count. A count far above the reaching one belongs to another
/// limit, and the row drops it: only counts up to four times the reaching one are drawn.
fn probe_of(rng: &mut Rng, limit: &Limit) -> usize {
    let most = limit.reach.saturating_mul(4).max(64);
    let mut probes: Vec<usize> = vec![
        limit.reach.saturating_sub(1).max(1),
        limit.reach,
        limit.reach + 1,
    ];
    if limit.shares {
        probes.push(limit.reach * 2);
    }
    if limit.value > 1 && limit.value <= most as u128 {
        let value = limit.value as usize;
        probes.extend([value - 1, value, value + 1]);
    }
    probes.retain(|probe| (1..=most).contains(probe));
    *pick(rng, &probes)
}

/// The counts of a run.
#[derive(Clone, Copy, Default)]
struct Counts {
    hard: usize,
    soft: usize,
}

/// What one run found.
struct Tally {
    kinds: BTreeMap<&'static str, usize>,
    limits: BTreeMap<String, usize>,
    locales: BTreeMap<String, Counts>,
    prints: Vec<String>,
    soft_prints: Vec<String>,
    /// The wordings of the soft findings, with how often each one stands. Every soft finding is
    /// counted here, whatever `MAX_SOFT_PRINT` prints.
    soft_shapes: BTreeMap<String, usize>,
    /// The arguments of the first case of every soft wording, so that a wording of a run that
    /// printed no report of its own can still be read back to a command line.
    soft_first: BTreeMap<String, String>,
    hard: usize,
    soft: usize,
}

impl Tally {
    /// `count` adds one difference of `kind`, found in `locale` on `limit`.
    fn count(&mut self, locale: &str, kind: &'static str, hard: bool, limit: &str, line: &str) {
        *self.kinds.entry(kind).or_default() += 1;
        if hard {
            self.hard += 1;
            self.locales.entry(locale.to_string()).or_default().hard += 1;
            *self.limits.entry(limit.to_string()).or_default() += 1;
            if self.prints.len() < MAX_PRINT {
                self.prints.push(line.to_string());
            }
        } else {
            self.soft += 1;
            self.locales.entry(locale.to_string()).or_default().soft += 1;
            let shape = words_shape(line);
            *self.soft_shapes.entry(shape.clone()).or_default() += 1;
            self.soft_first
                .entry(shape)
                .or_insert_with(|| args_of(line));
            if self.soft_prints.len() < MAX_SOFT_PRINT {
                self.soft_prints.push(line.to_string());
            }
        }
    }
}

/// One difference one locale of one case showed: the locale, the kind, whether the kind is
/// hard, the limit the case was drawn to reach, and the line the run prints.
type Report = (&'static str, Kind, bool, String, String);

/// `run_case` compares both programs on case `index` of `seed` in every locale, and returns one
/// report per difference, each with the locale it came from.
fn run_case(index: usize, seed: u64, bytes: usize) -> Vec<Report> {
    let mut plan = draw(index as u64, seed, bytes);
    let mut found = Vec::new();
    for &locale in locales() {
        let case = plan.case(locale);
        if let Some(drift) = drift("size_limits", &case) {
            let kind = match (plan.open, drift.kind) {
                (true, Kind::WordsText) => Kind::Refused,
                (_, kind) => kind,
            };
            let limit = format!("{} of {}", plan.limit.name, plan.limit.file);
            // A hard difference is read from the case itself, so the run keeps it: the files,
            // both outputs and both statuses stand in the folder the report names.
            let kept = drift
                .hard()
                .then(|| common::dump("size_limits", index, seed, locale, &case, &drift));
            found.push((
                locale,
                kind,
                drift.hard(),
                limit,
                format!(
                    "SZ|{}|{index}|{locale}|case={}|{}|probe={}|args={:?}|stdin={:?}|files={}|{}: {}",
                    kind.name(),
                    kept.map_or_else(
                        || "-".to_string(),
                        |folder| folder.display().to_string()
                    ),
                    plan.limit.name,
                    plan.probe,
                    plan.args,
                    clipped(&String::from_utf8_lossy(&plan.stdin), Some(REPORT_BYTES)),
                    plan.files.len(),
                    plan.expect.name(),
                    drift.report,
                ),
            ));
        }
    }
    found
}

/// `locales` returns the locales of every run, with the names the system holds.
fn locales() -> &'static [&'static str] {
    static LOCALES: std::sync::OnceLock<Vec<&'static str>> = std::sync::OnceLock::new();
    LOCALES.get_or_init(|| {
        let mut ran = vec![LOCALE_C];
        if locale_ready(LOCALE_UTF8) {
            ran.push(LOCALE_UTF8);
        }
        ran
    })
}

/// `compare_sizes` draws `cases` command lines of `seed`, runs each on both programs in every
/// locale, prints what differs, and asks that no hard difference stands.
fn compare_sizes(test: &str, seed: u64, cases: usize, bytes: usize) {
    common::forget_missing_folder_runs();
    let held = locales();
    let workers = WORKERS.min(cases.max(1));
    let chunk = cases.div_ceil(workers);
    let parts: Vec<Vec<Report>> = thread::scope(|scope| {
        let joins: Vec<_> = (0..workers)
            .map(|worker| {
                let from = (worker * chunk).min(cases);
                let to = (from + chunk).min(cases);
                scope.spawn(move || {
                    (from..to)
                        .flat_map(|index| {
                            if index % PROGRESS == 0 {
                                println!("{test}: case {index} of {cases}");
                            }
                            run_case(index, seed, bytes)
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        joins.into_iter().map(|join| join.join().unwrap()).collect()
    });
    let mut tally = Tally {
        kinds: BTreeMap::new(),
        limits: BTreeMap::new(),
        locales: BTreeMap::new(),
        prints: Vec::new(),
        soft_prints: Vec::new(),
        soft_shapes: BTreeMap::new(),
        soft_first: BTreeMap::new(),
        hard: 0,
        soft: 0,
    };
    for part in parts {
        for (locale, kind, hard, limit, line) in part {
            tally.count(locale, kind.name(), hard, &limit, &line);
        }
    }
    println!(
        "{test}: {cases} command lines in the locales {held:?}, seed {seed:#x}, inputs to \
         {bytes} bytes, {} limits of the table drawn on",
        LIMITS
            .iter()
            .filter(|limit| limit.unit != Unit::Unreachable)
            .count()
    );
    for locale in held {
        let counts = tally.locales.get(*locale).copied().unwrap_or_default();
        println!(
            "{test}: {locale}: {} hard and {} soft differences",
            counts.hard, counts.soft
        );
    }
    for (kind, count) in &tally.kinds {
        println!("{test}: {count} differences of kind {kind}");
    }
    for (limit, count) in &tally.limits {
        println!("{test}: {count} hard differences at {limit}");
    }
    println!(
        "{test}: {} runs were accepted where the reference dies on a signal after the words \
         about the folder of `-T`",
        common::missing_folder_runs()
    );
    for line in &tally.prints {
        println!("{line}");
    }
    for line in &tally.soft_prints {
        println!("{line}");
    }
    for (shape, count) in &tally.soft_shapes {
        println!("{test}: {count} soft findings of one wording: {shape}");
        if let Some(args) = tally.soft_first.get(shape) {
            println!("{test}: first case of that wording: {args}");
        }
    }
    assert_eq!(
        tally.hard, 0,
        "{test}: {} soft findings on the words of failures are accepted; see the SZ lines above \
         for the {} hard differences (the seed is {seed:#x})",
        tally.soft, tally.hard
    );
}

#[test]
fn inputs_at_the_size_limits_answer_like_uutils_in_the_two_locales() {
    compare_sizes(
        "inputs_at_the_size_limits_answer_like_uutils_in_the_two_locales",
        SEED,
        QUICK,
        QUICK_BYTES,
    );
}

#[test]
#[ignore = "3000 command lines at the size limits, run with --ignored when the machine may \
            spend an hour"]
fn many_inputs_at_the_size_limits_answer_like_uutils_in_the_two_locales() {
    compare_sizes(
        "many_inputs_at_the_size_limits_answer_like_uutils_in_the_two_locales",
        SEED,
        MANY,
        WIDE_BYTES,
    );
}

#[test]
#[ignore = "3000 command lines at the size limits of another seed, run with --ignored when the \
            machine may spend an hour"]
fn many_inputs_at_the_size_limits_of_the_second_seed_answer_like_uutils_in_the_two_locales() {
    compare_sizes(
        "many_inputs_at_the_size_limits_of_the_second_seed_answer_like_uutils_in_the_two_locales",
        SEED_B,
        MANY,
        WIDE_BYTES,
    );
}

#[test]
#[ignore = "3000 command lines at the size limits of another seed, run with --ignored when the \
            machine may spend an hour"]
fn many_inputs_at_the_size_limits_of_the_third_seed_answer_like_uutils_in_the_two_locales() {
    compare_sizes(
        "many_inputs_at_the_size_limits_of_the_third_seed_answer_like_uutils_in_the_two_locales",
        SEED_C,
        MANY,
        WIDE_BYTES,
    );
}

#[test]
fn the_table_names_every_limit_of_the_four_crates_and_reaches_it_with_one_unit() {
    let mut named: Vec<(&str, &str)> = LIMITS
        .iter()
        .map(|limit| (limit.name, limit.file))
        .collect();
    let before = named.len();
    named.sort();
    named.dedup();
    assert_eq!(named.len(), before, "two rows name the same constant");
    for limit in LIMITS {
        if limit.unit == Unit::Unreachable {
            assert_eq!(
                limit.reach, 0,
                "{} of {}: an unreachable limit draws no case",
                limit.name, limit.file
            );
            continue;
        }
        assert!(limit.reach > 1, "{} of {}", limit.name, limit.file);
        assert!(
            limit.value > 0,
            "{} of {}: a limit holds a count",
            limit.name,
            limit.file
        );
        // Every probe of a row builds an input, so the row has to name a unit that an input,
        // a command line value or the environment can hold.
        let drawn = (0..40)
            .map(|index| probe_of(&mut Rng::new(0x5349_5A45_5300_0000 + index), limit))
            .collect::<Vec<_>>();
        let row = format!("{} of {}", limit.name, limit.file);
        assert!(
            drawn.iter().any(|probe| *probe != limit.reach),
            "{row}: the row draws one count only, so it tests no boundary"
        );
        for probe in drawn {
            assert!(
                probe + 1 >= limit.reach || probe as u128 <= limit.value + 1,
                "{row}: probe {probe} stands at no boundary of the row"
            );
        }
    }
}

#[test]
fn the_order_arguments_of_a_row_keep_what_decides_the_order_of_its_lines() {
    let row = [
        "-V",
        "-m",
        "--check=quiet",
        "-r",
        "-s",
        "-u",
        "-z",
        "-t",
        ",",
        "-k",
        "2,2n",
        "-S",
        "65536b",
        "--parallel",
        "4",
        "--batch-size",
        "32",
        "-T",
        ".",
        "-o",
        "sz-out.txt",
        "sz-000.txt",
        "sz-001.txt",
    ]
    .into_iter()
    .map(String::from)
    .collect::<Vec<String>>();
    let wanted = ["-V", "-r", "-s", "-z", "-t", ",", "-k", "2,2n"]
        .into_iter()
        .map(String::from)
        .collect::<Vec<String>>();
    assert_eq!(
        order_args(&row),
        wanted,
        "the order the reference is asked for is not the order of the row"
    );
    // The two operands of the obsolete key form name an order too, while the count of a
    // command line value is no argument of one.
    let obsolete = ["+1".to_string(), "-2".to_string(), "2".to_string()];
    assert_eq!(
        order_args(&obsolete),
        ["+1".to_string(), "-2".to_string()],
        "an operand of the obsolete key form is no order"
    );
}

#[test]
fn every_merge_row_that_asks_for_a_shared_order_has_its_files_ordered_by_the_reference() {
    for seed in [SEED, SEED_B, SEED_C] {
        for index in 0..300u64 {
            let plan = draw(index, seed, QUICK_BYTES);
            if !plan.args.iter().any(|arg| arg == "-m") {
                continue;
            }
            let row = format!(
                "seed {seed:#x}, case {index}: {:?}, compared by {}",
                plan.args,
                plan.expect.name()
            );
            let asked = plan.merge_order.is_some();
            let same = asked == (plan.expect == Expect::Equal);
            assert!(
                same,
                "{row}: a merge row that asks for the order of the reference must be compared by \
                 the bytes it answers, and one left to the program itself by its lines only"
            );
        }
    }
}
