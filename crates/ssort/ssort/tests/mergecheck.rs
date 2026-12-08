//! Merges and checks drawn over a folder of files, compared with the `sort` of uutils.
//!
//! The draw of `random_lines.rs` takes the whole option set over a few words of line text.
//! This file draws the two jobs of `-m`, `-c` and `-C` only, and takes each further than that
//! draw reaches: `-m` over one to twenty files and over the marks of `--debug`, `-c` and `-C`
//! over lines that already follow themselves, over lines that do not, over lines that are all one
//! line, and of one lone operand that names a file that is not there, the folder of the case, or
//! the standard input, and the file of `-o` that names an input, a folder, a folder that is not
//! there, or `/dev/full`. Every case
//! compares the status, the bytes of the standard output and of the file of `-o`, and the class
//! of the message on standard error, the way `tests/common` compares them.
//!
//! The orders whose result the design decision D30 leaves open, the own order of `-R` and the
//! difference of a decimal-comma locale are left to the files that hold them, so that a hard
//! finding of this run is always a status, a byte or a class of message that the two programs
//! should answer alike.
//!
//! Every choice comes from `Rng` of `sortnet-testkit`, the one seeded generator of the project
//! (`docs/design-rules.md` rule 12). The case with index `i` is a pure function of the seed of
//! its run and `i`, so a reported case repeats when the run draws it again, whatever the count
//! of cases and the count of workers of a run.
//!
//! A reported line starts with `MC|kind|index|locale`, so that a run of many cases can be
//! counted and sorted by its kind, and every count of findings names its locale.

#![cfg(target_os = "linux")]

use std::collections::BTreeMap;
use std::thread;

use sortnet_testkit::Rng;

#[allow(dead_code, unreachable_pub)]
mod common;

use common::{
    Case, Expect, Kind, args_of,
    draw::{below, chance, pick},
    drift,
};

/// The seed every case of the default run draws from. A case mixes the seed with its index.
const SEED: u64 = 0x4D65_7267_6543_686B;

/// The seed of the ignored run, so that the two runs never report the same case.
const SEED_WIDE: u64 = 0x4368_6563_6B57_6964;

/// The count of command lines the default run compares, each in the two locales of the file.
const CASES: usize = 150;

/// The count of command lines the ignored run compares, each in the two locales too.
const WIDE: usize = 2_500;

/// The count of cases the reach check draws, enough of them that every word of a table stands
/// somewhere. A case of this check is never run, so the draw costs no program run.
const REACH: usize = 4_000;

/// The workers one run spreads the cases over.
const WORKERS: usize = 8;

/// The reports one run prints for the hard kinds, while it counts all of them.
const MAX_PRINT: usize = 120;

/// The locale every run uses first.
const LOCALE_C: &str = "C";

/// The other locale every run uses.
const LOCALE_UTF8: &str = "en_US.UTF-8";

/// The folder of the temporary files a case may name, made by the case itself.
const TEMP_FOLDER: &str = "mc-tmp";

/// The name of a file that is not there, for an operand that cannot be opened.
const ABSENT: &str = "mc-nope.txt";

/// The folder that is no file, for a name of `-o` that cannot take the result.
const FOLDER: &str = "mc-dir";

/// The folder of `-o` that is not there, so that the file of the result cannot be made.
const NO_FOLDER: &str = "mc-nofolder";

/// The name of the file of `-o` that names no input of the case.
const OUT: &str = "mc-out.txt";

/// The name of a file that takes no byte, for a file of `-o` whose write fails.
const DEV_FULL: &str = "/dev/full";

/// The bytes the file of `-o` holds before a run of [`Destination::Standing`], so that a result
/// of no byte and a result that empties the file answer otherwise.
const STANDING: &[u8] = b"the bytes that stood in the file before the run\n";

/// The count of bytes of the long line of [`Filling::Long`]. It stands above the 8 KiB that one
/// input of a merge is read in and below the 100 KiB one chunk of a check is read in.
const LONG_LINE: usize = 20 * 1024;

/// The count of bytes of the long line of [`Filling::Enormous`], which passes the count of bytes
/// a check holds in one chunk.
const ENORMOUS_LINE: usize = 200 * 1024;

/// The count of lines of [`Filling::Many`].
const MANY_LINES: usize = 400;

/// The alphabet of a long line.
const LONG_ALPHABET: &[u8] = b"ab \t-.0123456789\xc3,";

/// The words of a line. Part of the pool holds letters that a locale of the run orders by more
/// than their bytes, so that the two locales of one case read one file differently.
const WORDS: &[&[u8]] = &[
    b"apple",
    b"Apple",
    b"ape",
    b"banana",
    b"BANANA",
    b"\xc3\xa9clair", // eclair, with the acute
    b"\xc3\x89clair",
    b"\xc3\xbcber", // ueber, with the diaeresis
    b"uber",
    b"zoo",
    b"a b",
    b"a  b",
    b"x\ty",
    b"A",
    b"z",
    b"\xd0\xb0", // the Cyrillic a
    b"\xd0\xb1",
    b"\xe3\x81\x82", // the first kana of the hiragana order
    b"\xe3\x82\xa2",
    b"",
];

/// The words of a line of a run that reads numbers.
const NUMBERS: &[&[u8]] = &[
    b"0",
    b"7",
    b"42",
    b"-7",
    b"+3",
    b"007",
    b"10",
    b"100",
    b"-0",
    b"1.5",
    b"99999999999999999999",
    b"3 ",
    b" 4",
];

/// The words that stand between two tokens of a line, and the empty line of a file.
const BLANKS: &[&[u8]] = &[b"", b" ", b"  ", b"\t", b" \t ", b"\r", b"\x0b", b"\x0c"];

/// The sizes of `-S` that a case may name. The least and the greatest stand beside the middle,
/// so that a check reads its input in many chunks or in one.
const BUFFER_SIZES: &[&str] = &["1", "64", "1K", "64K", "1M"];

/// The counts of `--parallel` of a case: one thread, and eight threads.
const PARALLELS: &[&str] = &["1", "8"];

/// The counts of `--batch-size` of a merge with more inputs than one pass takes.
const BATCH_SIZES: &[&str] = &["2", "3", "5"];

/// The counts of files a merge is drawn with, the small counts standing as often as the big
/// ones, so that a run of a few cases still reaches both.
const FILE_COUNTS: &[usize] = &[1, 1, 2, 2, 2, 3, 3, 3, 4, 5, 6, 8, 10, 12, 16, 20];

/// The separator of `-t`, every one a single byte that both programs read as a separator.
const SEPARATORS: &[&str] = &[":", ",", "|", "\t", " ", "x"];

/// The words of a check. The short letters stand as often as the long words, and the prefixes
/// probe the answer of a value that names one word by its front: the reference takes a value
/// that is the front of exactly one of `silent`, `quiet` and `diagnose-first`.
const CHECK_WORDS: &[&str] = &[
    "-c",
    "-c",
    "-c",
    "-C",
    "-C",
    "--check=quiet",
    "--check=silent",
    "--check=diagnose-first",
    "--check=s",
    "--check=q",
    "--check=d",
    "--check=si",
    "--check=qu",
    "--check=di",
];

/// The ways of naming the file of `-o`.
const OUT_FLAGS: &[&str] = &["-o", "-o", "--output"];

/// The orders of the whole line, as the options name them. The empty word asks for none. The
/// orders of `-R` and `-V` are left out, their result being open in the design decision.
const ORDERS: &[&str] = &["", "", "", "", "", "", "-n", "-n", "-g", "-h", "-M"];

/// The ordering options that a key may carry. `V` and `R` are left out with the reason the
/// whole-line orders are left out, and `g`, `h` and `M` with the reason that a key of a size or
/// of a month reads more than the lines of this file hold.
const KEY_LETTERS: &[u8] = b"bdfnr";

/// The words of one check option, as a report names it.
fn check_shape(word: &str) -> &'static str {
    match word {
        "-c" => "check-c",
        "-C" => "check-C",
        _ => "check-word",
    }
}

/// The job one case asks of the two programs.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Job {
    /// `-m` over the files of the folder.
    Merge,
    /// `-c`, `-C` or `--check=WORD` over the input of the run.
    Check,
    /// A plain sort, which is what the file of `-o` of a run that sorts is drawn with.
    Sort,
}

impl Job {
    /// `word` returns the name a run reports this job by.
    fn word(self) -> &'static str {
        match self {
            Job::Merge => "merge",
            Job::Check => "check",
            Job::Sort => "sort",
        }
    }
}

/// The jobs of a case, each standing as often as it should come up.
const JOBS: &[Job] = &[
    Job::Merge,
    Job::Merge,
    Job::Merge,
    Job::Merge,
    Job::Merge,
    Job::Check,
    Job::Check,
    Job::Check,
    Job::Check,
    Job::Sort,
    Job::Sort,
];

/// How the lines of one file of a case stand.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Filling {
    /// No byte at all, which is the empty file among the files that hold lines.
    Nothing,
    /// One line.
    One,
    /// Two to nine lines.
    Few,
    /// Up to [`MANY_LINES`] lines, which is more than one chunk of a check holds.
    Many,
    /// Lines of the pools beside one line of [`LONG_LINE`] bytes.
    Long,
    /// Lines of the pools beside one line of [`ENORMOUS_LINE`] bytes.
    Enormous,
    /// Lines that are all one line, the case a check of `-u` answers first.
    Equal,
}

impl Filling {
    /// `word` returns the name a run reports this filling by.
    fn word(self) -> &'static str {
        match self {
            Filling::Nothing => "nothing",
            Filling::One => "one-line",
            Filling::Few => "few-lines",
            Filling::Many => "many-lines",
            Filling::Long => "long-line",
            Filling::Enormous => "enormous-line",
            Filling::Equal => "equal-lines",
        }
    }

    /// `count` returns the count of lines this filling draws.
    fn count(self, rng: &mut Rng) -> usize {
        match self {
            Filling::Nothing => 0,
            Filling::One => 1,
            Filling::Few => 2 + below(rng, 8),
            Filling::Many => 40 + below(rng, MANY_LINES - 39),
            Filling::Long | Filling::Enormous => 3 + below(rng, 6),
            Filling::Equal => 2 + below(rng, 9),
        }
    }

    /// `long` returns the count of bytes of the one long line this filling holds, or None for a
    /// filling that holds none.
    fn long(self) -> Option<usize> {
        match self {
            Filling::Long => Some(LONG_LINE),
            Filling::Enormous => Some(ENORMOUS_LINE),
            Filling::Nothing | Filling::One | Filling::Few | Filling::Many | Filling::Equal => None,
        }
    }
}

/// The fillings of one file, each standing as often as it should come up.
const FILINGS: &[Filling] = &[
    Filling::Nothing,
    Filling::Nothing,
    Filling::One,
    Filling::One,
    Filling::One,
    Filling::Few,
    Filling::Few,
    Filling::Few,
    Filling::Few,
    Filling::Many,
    Filling::Many,
    Filling::Long,
    Filling::Equal,
    Filling::Enormous,
];

/// How the operands of a case name the files of its folder.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Naming {
    /// Every file of the case stands once among the operands.
    Once,
    /// One file stands twice, so that a run reads the same bytes for two inputs.
    Twice,
    /// The name `-` stands twice among the operands, so that one standard input is read as two
    /// inputs of a merge.
    StdinTwice,
    /// The name of a file that is not there stands among the operands.
    Absent,
    /// The name `-` stands beside the names of the files.
    Stdin,
    /// The name of the folder of the case stands after the names of the files, so that a run reads
    /// a file and reaches a name that is no file.
    Folder,
    /// A check of one operand: the name of a file that is not there, alone.
    LoneAbsent,
    /// A check of one operand: the name of the folder of the case, alone.
    LoneFolder,
    /// A check of one operand: the name `-`, alone.
    LoneStdin,
}

impl Naming {
    /// `word` returns the name a run reports this naming by.
    fn word(self) -> &'static str {
        match self {
            Naming::Once => "named-once",
            Naming::Twice => "named-twice",
            Naming::StdinTwice => "stdin-twice",
            Naming::Absent => "named-absent",
            Naming::Stdin => "named-standard-input",
            Naming::Folder => "named-folder",
            Naming::LoneAbsent => "one-name-absent",
            Naming::LoneFolder => "one-name-folder",
            Naming::LoneStdin => "one-name-standard-input",
        }
    }

    /// `lone` returns the single operand of this naming, for the namings that ask for a run with
    /// one name and no file of the case among the operands.
    fn lone(self) -> Option<&'static str> {
        match self {
            Naming::LoneAbsent => Some(ABSENT),
            Naming::LoneFolder => Some(FOLDER),
            Naming::LoneStdin => Some("-"),
            Naming::Once
            | Naming::Twice
            | Naming::StdinTwice
            | Naming::Absent
            | Naming::Stdin
            | Naming::Folder => None,
        }
    }
}

/// The namings of the operands of a case, each standing as often as it should come up.
const NAMINGS: &[Naming] = &[
    Naming::Once,
    Naming::Once,
    Naming::Once,
    Naming::Twice,
    Naming::StdinTwice,
    Naming::Absent,
    Naming::Stdin,
    Naming::Folder,
];

/// The namings a check draws, the three of one lone name standing beside the rest so that the
/// read of that name is the only read the run does.
const CHECK_NAMINGS: &[Naming] = &[
    Naming::Once,
    Naming::Once,
    Naming::Twice,
    Naming::StdinTwice,
    Naming::Absent,
    Naming::Stdin,
    Naming::Folder,
    Naming::LoneAbsent,
    Naming::LoneFolder,
    Naming::LoneStdin,
];

/// Where the file of `-o` of a case goes.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Destination {
    /// A file that no operand of the case names.
    Fresh,
    /// A file that no operand names, which already holds bytes before the run.
    Standing,
    /// One of the operands of the case, so that the result goes into a file the run reads.
    Input,
    /// A name under the folder `NO_FOLDER`, which is not there.
    MissingFolder,
    /// The folder `FOLDER` itself, which is no file.
    Folder,
    /// `/dev/full`, which takes no byte at all.
    DevFull,
}

impl Destination {
    /// `word` returns the name a run reports this destination by.
    fn word(self) -> &'static str {
        match self {
            Destination::Fresh => "out-fresh",
            Destination::Standing => "out-standing",
            Destination::Input => "out-is-input",
            Destination::MissingFolder => "out-missing-folder",
            Destination::Folder => "out-is-folder",
            Destination::DevFull => "out-is-dev-full",
        }
    }
}

/// The destinations of the file of `-o`, each standing as often as it should come up.
const DESTINATIONS: &[Destination] = &[
    Destination::Fresh,
    Destination::Fresh,
    Destination::Standing,
    Destination::Standing,
    Destination::Input,
    Destination::Input,
    Destination::MissingFolder,
    Destination::Folder,
    Destination::DevFull,
];

/// One drawn command line with the files its folder needs.
struct Plan {
    args: Vec<String>,
    files: Vec<(Vec<u8>, Vec<u8>)>,
    folders: Vec<String>,
    stdin: Vec<u8>,
    expect: Expect,
    /// What the case draws besides its options: the job, the filling of every file and the
    /// naming of its operands. A report names these words, so that a finding can be found again
    /// without its bytes.
    shapes: Vec<&'static str>,
    /// The difference that the README table of the program already holds for a command line such
    /// as this one, or None for a command line the table says nothing about. A finding of a case
    /// with such a word counts as soft, and the run prints it as a known difference.
    known: Option<&'static str>,
}

impl Plan {
    /// `case` returns the harness case of this plan, run in `locale`.
    fn case(&self, locale: &str) -> Case {
        let words: Vec<&str> = self.args.iter().map(String::as_str).collect();
        let mut case = Case::bytes(&words, &self.stdin);
        for (name, content) in &self.files {
            case = case.file(name, content);
        }
        for name in &self.folders {
            case = case.folder(name.as_bytes());
        }
        if locale != LOCALE_C {
            case = case.var("LC_ALL", locale);
        }
        case.expect(self.expect)
    }
}

/// `name_of` returns the name of the file of the folder that holds input number `number`.
fn name_of(number: usize) -> String {
    format!("mc-{number}.txt")
}

/// `draw_line` returns one line of a file: one to three tokens of `pool`, a blank between two
/// of them.
fn draw_line(rng: &mut Rng, pool: &'static [&'static [u8]]) -> Vec<u8> {
    let tokens = 1 + below(rng, 3);
    let mut line: Vec<u8> = Vec::new();
    for token in 0..tokens {
        if token > 0 {
            line.extend_from_slice(pick(rng, BLANKS));
        }
        line.extend_from_slice(pick(rng, pool));
    }
    line
}

/// `draw_long` returns a line of `bytes` bytes out of [`LONG_ALPHABET`], which is longer than
/// the buffer one input of a merge is read in.
fn draw_long(rng: &mut Rng, bytes: usize) -> Vec<u8> {
    (0..bytes)
        .map(|_| LONG_ALPHABET[below(rng, LONG_ALPHABET.len())])
        .collect()
}

/// `draw_file` returns the bytes of one file of a case: the lines of `filling`, joined by
/// `terminator`, in the order the run compares where `ordered` says so, with one line moved out
/// of that order where `broken` says so. The last line ends at no terminator on a quarter of the
/// draws, which is the shape of a file whose writer stopped at its end.
fn draw_file(
    rng: &mut Rng,
    filling: Filling,
    pool: &'static [&'static [u8]],
    terminator: u8,
    ordered: bool,
    reverse: bool,
    broken: bool,
) -> Vec<u8> {
    let count = filling.count(rng);
    let mut lines: Vec<Vec<u8>> = if filling == Filling::Equal {
        let one = draw_line(rng, pool);
        (0..count).map(|_| one.clone()).collect()
    } else {
        (0..count).map(|_| draw_line(rng, pool)).collect()
    };
    if let Some(bytes) = filling.long()
        && !lines.is_empty()
    {
        let at = below(rng, lines.len());
        lines[at] = draw_long(rng, bytes);
    }
    // Lines that are one line stand beside each other and apart, so that `-u` of a merge and a
    // check of `-u` both find a group of equal keys to answer for.
    if !lines.is_empty() && chance(rng, 45) {
        for _ in 0..1 + below(rng, 3) {
            let at = below(rng, lines.len());
            let copy = lines[at].clone();
            let into = below(rng, lines.len() + 1);
            lines.insert(into, copy);
        }
    }
    if ordered {
        lines.sort();
        if reverse {
            lines.reverse();
        }
        if broken && lines.len() > 2 {
            let from = below(rng, lines.len());
            let into = below(rng, lines.len());
            let moved = lines.remove(from);
            lines.insert(into, moved);
        }
    } else {
        // An unordered file is a shuffled one, so that a merge of it takes its lines from the
        // fronts of its files in an order no program may guess before it reads them.
        for at in (1..lines.len()).rev() {
            let swap = below(rng, at + 1);
            lines.swap(at, swap);
        }
    }
    let mut text: Vec<u8> = Vec::new();
    for line in &lines {
        text.extend_from_slice(line);
        text.push(terminator);
    }
    if !text.is_empty() && chance(rng, 25) {
        text.truncate(text.len() - 1);
    }
    text
}

/// `draw_side` returns `FIELD` or `FIELD.CHAR`, the field past the last of every drawn line
/// standing among the fields of a line.
fn draw_side(rng: &mut Rng) -> String {
    let field = if chance(rng, 10) {
        5 + below(rng, 3)
    } else if chance(rng, 90) {
        1 + below(rng, 4)
    } else {
        below(rng, 5)
    };
    if chance(rng, 40) {
        format!("{field}.{}", 1 + below(rng, 6))
    } else {
        field.to_string()
    }
}

/// `draw_key` returns one `-k` argument of the reference grammar: a start, an optional end, and
/// the ordering options drawn from [`KEY_LETTERS`]. Half of the keys name an end, so that the
/// other half span the whole line, which is where the direction letter of the key meets the
/// direction of the command.
fn draw_key(rng: &mut Rng) -> String {
    let start = draw_side(rng);
    let mut options = String::new();
    if chance(rng, 55) {
        for _ in 0..1 + usize::from(chance(rng, 30)) {
            let letter = char::from(*pick(rng, KEY_LETTERS));
            if !options.contains(letter) {
                options.push(letter);
            }
        }
    }
    if chance(rng, 50) {
        format!("{start},{}{options}", 1 + below(rng, 4))
    } else {
        format!("{start}{options}")
    }
}

/// `draw` returns the case of index `index`, a pure function of `seed` and the index.
fn draw(index: u64, seed: u64) -> Plan {
    let mut rng = Rng::new(seed ^ index.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let job = *pick(&mut rng, JOBS);
    let mut shapes: Vec<&'static str> = vec![job.word()];
    let mut chunks: Vec<Vec<String>> = Vec::new();

    // The order of the whole line, then the switches that stand on their own.
    let order = *pick(&mut rng, ORDERS);
    let numeric = order == "-n";
    let reverse = chance(&mut rng, 25);
    let stable = chance(&mut rng, 25);
    let unique = chance(&mut rng, 30);
    let zero_terminated = chance(&mut rng, 25);
    let dictionary = chance(&mut rng, 12);
    let ignore_case = chance(&mut rng, 18);
    let leading_blanks = chance(&mut rng, 18);
    let nonprinting = chance(&mut rng, 8);
    if !order.is_empty() {
        chunks.push(vec![order.to_string()]);
    }
    for (given, letter) in [
        (dictionary, 'd'),
        (ignore_case, 'f'),
        (leading_blanks, 'b'),
        (nonprinting, 'i'),
        (reverse, 'r'),
        (stable, 's'),
        (unique, 'u'),
        (zero_terminated, 'z'),
    ] {
        if given {
            chunks.push(vec![format!("-{letter}")]);
        }
    }
    let separator = chance(&mut rng, 25).then(|| *pick(&mut rng, SEPARATORS));
    if let Some(separator) = separator {
        chunks.push(vec!["-t".to_string(), separator.to_string()]);
    }
    // The keys. A key of `f` that spans the whole line under a global `-r` is drawn here like
    // any other key: the reference takes the direction of such a key from the command, and so
    // does this program.
    let mut keys: Vec<String> = Vec::new();
    if chance(&mut rng, 35) {
        for _ in 0..1 + usize::from(chance(&mut rng, 40)) {
            keys.push(draw_key(&mut rng));
        }
        for key in &keys {
            chunks.push(vec!["-k".to_string(), key.clone()]);
        }
    }
    // The check of the run: the letter `-c`, the letter `-C` or a word of `--check`. A merge of
    // `-m` is drawn with the job alone, because `-m` of a check answers before the check does.
    let check_word = if job == Job::Check {
        Some(*pick(&mut rng, CHECK_WORDS))
    } else {
        None
    };
    if let Some(word) = check_word {
        chunks.push(vec![word.to_string()]);
        shapes.push(check_shape(word));
    }
    // A merge of `--debug` writes the marks of a line behind the line it takes off the heap, and
    // behind the lines of every batch it writes to a temporary file on the way. A sort of the
    // same run marks the lines of the merge of its runs the same way, which the reference does
    // too, because its marking is the writer of that merge and not a step after the sort.
    let debug = job == Job::Merge && chance(&mut rng, 20);
    if debug {
        chunks.push(vec!["--debug".to_string()]);
        shapes.push("merge-debug");
    }

    // The operands and the files behind them.
    let terminator = if zero_terminated { 0 } else { b'\n' };
    let pool = if numeric || order == "-g" || order == "-h" {
        NUMBERS
    } else {
        WORDS
    };
    let naming = if job == Job::Check {
        *pick(&mut rng, CHECK_NAMINGS)
    } else {
        *pick(&mut rng, NAMINGS)
    };
    let lone = naming.lone();
    let count = match job {
        Job::Merge => *pick(&mut rng, FILE_COUNTS),
        Job::Check => {
            if lone.is_some() {
                1
            } else {
                1 + usize::from(naming == Naming::Twice || chance(&mut rng, 20))
            }
        }
        Job::Sort => 1 + below(&mut rng, 4),
    };
    // A merge reads files that follow themselves, or files that stand as they are: the draw
    // covers both, and neither program has to sort what a merge only joins. A check asks
    // whether the input already follows itself, and both answers are drawn.
    let ordered = job != Job::Sort && chance(&mut rng, 60);
    let broken = ordered && chance(&mut rng, 35);
    let mut files: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
    let mut operands: Vec<String> = Vec::new();
    for number in 0..count {
        let chosen = *pick(&mut rng, FILINGS);
        // A file that does not follow itself is never filled with the lines of one line only:
        // the order of those lines is the order of the run whatever their bytes are.
        let filling = if chosen == Filling::Equal && !ordered {
            Filling::Few
        } else {
            chosen
        };
        shapes.push(filling.word());
        let text = draw_file(
            &mut rng, filling, pool, terminator, ordered, reverse, broken,
        );
        let name = name_of(number);
        files.push((name.as_bytes().to_vec(), text));
        operands.push(name);
    }
    // The run of one lone name keeps the file it drew for its standard input and names nothing
    // else, so that the read of that one name is the only read the run does.
    if let Some(name) = lone {
        operands.clear();
        operands.push(name.to_string());
    }
    let stdin = files
        .first()
        .map_or_else(Vec::new, |(_, text)| text.clone());
    if naming == Naming::Twice && count > 0 {
        let again = operands[0].clone();
        operands.push(again);
    }
    if naming == Naming::StdinTwice {
        operands.push("-".to_string());
        operands.push("-".to_string());
    }
    if naming == Naming::Stdin && chance(&mut rng, 70) {
        operands.push("-".to_string());
    }
    if naming == Naming::Absent {
        operands.push(ABSENT.to_string());
    }
    // A folder stands after the files, never before them, so that the run reads a file and only
    // then reaches a name that is no file: the shape that decides what a run writes before the
    // read that cannot be done.
    let folder_operand = naming == Naming::Folder && count > 0;
    if folder_operand {
        operands.push(FOLDER.to_string());
    }
    shapes.push(naming.word());

    // The file of `-o`. A check and `-o` answer as incompatible in both programs, so the pair is
    // drawn like any other. The names that stand outside the folder of the case, the folder of the
    // case and `/dev/full` are not read back after the run, because only the files the case wrote
    // itself have bytes to compare.
    if chance(&mut rng, 45) {
        let destination = *pick(&mut rng, DESTINATIONS);
        let flag = *pick(&mut rng, OUT_FLAGS);
        let name = match destination {
            Destination::Fresh | Destination::Standing => OUT.to_string(),
            Destination::Input => operands
                .first()
                .map_or_else(|| OUT.to_string(), String::clone),
            Destination::MissingFolder => format!("{NO_FOLDER}/out.txt"),
            Destination::Folder => FOLDER.to_string(),
            Destination::DevFull => DEV_FULL.to_string(),
        };
        if destination == Destination::Standing {
            files.push((OUT.as_bytes().to_vec(), STANDING.to_vec()));
        }
        chunks.push(vec![flag.to_string(), name]);
        shapes.push(destination.word());
    }

    // The run: the counts of threads, the batch of a merge over more files than one pass
    // takes, the folder of the temporaries, and the size of one read.
    if chance(&mut rng, 80) {
        let threads = *pick(&mut rng, PARALLELS);
        chunks.push(vec!["--parallel".to_string(), threads.to_string()]);
    }
    if job == Job::Merge && count > 4 && chance(&mut rng, 50) {
        let batch = *pick(&mut rng, BATCH_SIZES);
        chunks.push(vec!["--batch-size".to_string(), batch.to_string()]);
    }
    if chance(&mut rng, 25) {
        chunks.push(vec!["-T".to_string(), TEMP_FOLDER.to_string()]);
    }
    if chance(&mut rng, 20) {
        let size = *pick(&mut rng, BUFFER_SIZES);
        chunks.push(vec!["-S".to_string(), size.to_string()]);
    }

    // The options may stand among themselves in any order; the operands follow them.
    for end in (1..chunks.len()).rev() {
        if chance(&mut rng, 25) {
            let at = below(&mut rng, end + 1);
            chunks.swap(end, at);
        }
    }
    let mut args: Vec<String> = chunks.into_iter().flatten().collect();
    args.extend(operands);

    Plan {
        args,
        files,
        folders: vec![FOLDER.to_string(), TEMP_FOLDER.to_string()],
        stdin,
        expect: expectation(numeric, !keys.is_empty(), check_word, debug),
        shapes,
        known: known_difference(numeric, !keys.is_empty(), debug),
    }
}

/// `expectation` returns how a case compares its result. The whole result is compared, except
/// where the design decision D30 leaves the order open: `-n` with a key reads a number off the
/// whole line first, which gives no single order of the lines. A check of such a command line
/// asks a question of that order itself, so only the class of its message is compared. With
/// `--debug` the marking is compared instead: a line stands with its marking lines as one record
/// of a set, so the order of a group stays uncompared while every byte of a line and of its
/// marks is compared. `tests/orders.rs` compares its open orders the same way.
fn expectation(numeric: bool, has_keys: bool, check_word: Option<&str>, debug: bool) -> Expect {
    if numeric && has_keys {
        if check_word.is_some() {
            Expect::Verdict
        } else if debug {
            Expect::Marked
        } else {
            Expect::Loosened
        }
    } else {
        Expect::Equal
    }
}

/// `known_difference` returns the difference of the README table that a command line such as
/// this one stands in, or None for a command line the table says nothing about. The table below
/// holds one row per pair of options whose answer the program of `ssort` gives on purpose, and a
/// case that draws such a pair counts its findings as soft, because the difference is written
/// down in the README.
///
/// `--debug` of such a command line owes no row: its result is compared as records of lines with
/// their marks, where the open order the row names is left alone. What is still compared there is
/// the marking, and a difference in the marking belongs to no row of the table.
fn known_difference(numeric: bool, has_keys: bool, debug: bool) -> Option<&'static str> {
    // The number of `-n` among the keys of `-k` has no single order: the reference weighs the
    // number it reads off the whole line before the keys, the README says.
    if numeric && has_keys && !debug {
        return Some("the number of -n with a key has no single order");
    }
    None
}

/// The counts of one locale.
#[derive(Default, Clone, Copy)]
struct Counts {
    hard: usize,
    soft: usize,
}

/// The differences one run collected.
struct Tally {
    kinds: BTreeMap<&'static str, usize>,
    /// The findings of each locale the run compared, so that every locale of every seed reports
    /// a count of its own.
    locales: BTreeMap<&'static str, Counts>,
    prints: Vec<String>,
    /// The kinds of the soft findings, with how often each one stands.
    soft_shapes: BTreeMap<String, usize>,
    /// The arguments of the first case of every soft kind.
    soft_first: BTreeMap<String, String>,
    hard: usize,
    soft: usize,
}

impl Tally {
    /// `count` records one reported case of `locale`: the kinds, the totals and the prints. The
    /// words of a refused command line come from `clap`, and the words of a difference the README
    /// table holds are written down already, so neither is a hard finding.
    fn count(&mut self, locale: &'static str, kind: &'static str, report: String, known: bool) {
        *self.kinds.entry(kind).or_insert(0) += 1;
        let soft = known || kind == "WordsText" || kind == "Refused";
        if soft {
            self.soft += 1;
            self.locales.entry(locale).or_default().soft += 1;
            let shape = format!("{}{kind}", if known { "known: " } else { "words: " });
            if self.soft <= MAX_PRINT {
                let arguments = args_of(&report);
                self.soft_first.entry(shape.clone()).or_insert(arguments);
                self.prints.push(report);
            }
            *self.soft_shapes.entry(shape).or_insert(0) += 1;
        } else {
            self.hard += 1;
            self.locales.entry(locale).or_default().hard += 1;
            let printed = self
                .prints
                .iter()
                .filter(|line| line.starts_with("MC|"))
                .count();
            if printed <= MAX_PRINT {
                self.prints.push(report);
            }
        }
    }
}

/// `compare_drawn` draws the command lines `0..count` of `seed`, runs each on both programs in
/// both locales, prints what differs, and asks that no hard difference stands.
fn compare_drawn(test: &str, seed: u64, count: usize) {
    common::forget_missing_folder_runs();
    let workers = WORKERS.min(count.max(1));
    let chunk = count.div_ceil(workers);
    let parts: Vec<Vec<(&'static str, Kind, String, bool)>> = thread::scope(|scope| {
        let joins: Vec<_> = (0..workers)
            .map(|worker| {
                let from = (worker * chunk).min(count);
                let to = (from + chunk).min(count);
                scope.spawn(move || {
                    (from..to)
                        .flat_map(|index| run_case(index, seed))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        joins.into_iter().map(|join| join.join().unwrap()).collect()
    });
    let mut tally = Tally {
        kinds: BTreeMap::new(),
        locales: BTreeMap::new(),
        prints: Vec::new(),
        soft_shapes: BTreeMap::new(),
        soft_first: BTreeMap::new(),
        hard: 0,
        soft: 0,
    };
    for part in parts {
        for (locale, kind, line, known) in part {
            tally.count(locale, kind.name(), line, known);
        }
    }
    println!(
        "{test}: {count} command lines in the locales {LOCALE_C} and {LOCALE_UTF8}, seed {seed:#x}"
    );
    for locale in [LOCALE_C, LOCALE_UTF8] {
        let counts = tally.locales.get(locale).copied().unwrap_or_default();
        println!(
            "{test}: {locale}: {} hard and {} soft differences",
            counts.hard, counts.soft
        );
    }
    for (kind, count) in &tally.kinds {
        println!("{test}: {count} differences of kind {kind}");
    }
    println!(
        "{test}: {} runs were accepted where the reference dies on a signal after the words about \
         the folder of `-T`",
        common::missing_folder_runs()
    );
    for line in &tally.prints {
        println!("{line}");
    }
    for (shape, count) in &tally.soft_shapes {
        println!("{test}: {count} soft findings of one kind: {shape}");
        if let Some(args) = tally.soft_first.get(shape) {
            println!("{test}: first case of that kind: {args}");
        }
    }
    assert_eq!(
        tally.hard, 0,
        "{test}: {} soft findings on the words of a failure or on a difference the README holds \
         are accepted; see the MC lines above for the {} hard differences (the seed is {seed:#x})",
        tally.soft, tally.hard
    );
}

/// `run_case` compares both programs on case `index` of `seed` in both locales, and returns one
/// report per difference found, each with the locale it came from.
fn run_case(index: usize, seed: u64) -> Vec<(&'static str, Kind, String, bool)> {
    let plan = draw(index as u64, seed);
    let mut found = Vec::new();
    for &locale in [LOCALE_C, LOCALE_UTF8].iter() {
        let case = plan.case(locale);
        if let Some(drift) = drift("mergecheck", &case) {
            found.push((
                locale,
                drift.kind,
                format!(
                    "MC|{}|{index}|{locale}|args={:?}|stdin={:?}|files={:?}|shapes={:?}|known={}\n{}",
                    drift.kind.name(),
                    plan.args,
                    common::report_bytes(&plan.stdin, None),
                    plan.files
                        .iter()
                        .map(|(name, bytes)| (
                            String::from_utf8_lossy(name).into_owned(),
                            common::report_bytes(bytes, None)
                        ))
                        .collect::<Vec<_>>(),
                    plan.shapes,
                    plan.known.unwrap_or("none"),
                    drift.report,
                ),
                plan.known.is_some(),
            ));
        }
    }
    found
}

#[test]
fn merged_and_checked_command_lines_answer_like_uusort_in_the_two_locales() {
    compare_drawn(
        "merged_and_checked_command_lines_answer_like_uusort_in_the_two_locales",
        SEED,
        CASES,
    );
}

#[test]
#[ignore = "a large count of another seed, run with --ignored when a machine may spend hours"]
fn many_merged_and_checked_command_lines_answer_like_uusort_in_the_two_locales() {
    compare_drawn(
        "many_merged_and_checked_command_lines_answer_like_uusort_in_the_two_locales",
        SEED_WIDE,
        WIDE,
    );
}

/// `reach` returns every word of a shape table that stood in one of the `count` cases of `seed`.
fn reach(seed: u64, count: usize) -> BTreeMap<&'static str, usize> {
    let mut seen: BTreeMap<&'static str, usize> = BTreeMap::new();
    for index in 0..count as u64 {
        for shape in draw(index, seed).shapes {
            *seen.entry(shape).or_insert(0) += 1;
        }
    }
    seen
}

#[test]
fn the_draw_reaches_every_job_filling_naming_and_destination_it_draws() {
    let seen = reach(SEED, REACH);
    for job in [Job::Merge, Job::Check, Job::Sort] {
        assert!(seen.contains_key(job.word()), "no case of {}", job.word());
    }
    for filling in [
        Filling::Nothing,
        Filling::One,
        Filling::Few,
        Filling::Many,
        Filling::Long,
        Filling::Enormous,
        Filling::Equal,
    ] {
        assert!(
            seen.contains_key(filling.word()),
            "no file of {}",
            filling.word()
        );
    }
    for naming in [
        Naming::Once,
        Naming::Twice,
        Naming::StdinTwice,
        Naming::Absent,
        Naming::Stdin,
        Naming::Folder,
        Naming::LoneAbsent,
        Naming::LoneFolder,
        Naming::LoneStdin,
    ] {
        assert!(
            seen.contains_key(naming.word()),
            "no operands of {}",
            naming.word()
        );
    }
    for destination in [
        Destination::Fresh,
        Destination::Standing,
        Destination::Input,
        Destination::MissingFolder,
        Destination::Folder,
        Destination::DevFull,
    ] {
        assert!(
            seen.contains_key(destination.word()),
            "no file of -o that is {}",
            destination.word()
        );
    }
    assert!(seen.contains_key("merge-debug"), "no merge of --debug");
    assert!(seen.contains_key("check-C"), "no case of -C");
    assert!(
        seen.contains_key("check-word"),
        "no case of a word of --check"
    );
}

#[test]
fn a_case_of_one_seed_and_index_is_the_case_of_the_next_run() {
    let one = draw(7, SEED);
    let again = draw(7, SEED);
    assert_eq!(one.args, again.args);
    assert_eq!(one.files, again.files);
    assert_eq!(one.stdin, again.stdin);
    assert_eq!(one.shapes, again.shapes);
}
