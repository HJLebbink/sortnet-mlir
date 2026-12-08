//! Wrong command lines drawn from families, run on the `sort` of uutils and on `ssort`.
//!
//! The ported tests of `uutils_sort.rs` cover the wrong command lines that uutils tests,
//! and the draw of `random_lines.rs` runs right command lines on random inputs. This file
//! covers the wrong lines of the option set that no other run walks: key definitions with
//! no field, a field of zero or a reversed range, separators of two characters, sizes no
//! parser reads, the word of `--sort` that is no word, long options written in part,
//! options that exclude each other and options given twice. Every case draws one command
//! line, runs it on both programs in the locales `C` and `en_US.UTF-8`, and compares the
//! status, the bytes of the standard output and of the file of `-o`, and the words of the
//! standard error. A crash, a hang, a timeout, or a success where the reference fails is
//! hard, and the run asks that no hard difference stands.
//!
//! The words of a refusal decide how one difference is read. A refusal that the argument
//! parser of each program words on its own cannot agree between the two programs, so the
//! two sentences of such a refusal are one accepted difference that stands in no count. A
//! refusal that the program words itself, from the words of the reference, has to agree
//! byte for byte: the key of `invalid field specification`, the separator of `separator
//! must be exactly one character long`, the sizes, the batch, and the options that say
//! they are incompatible. A case that has no piece the parser refuses compares its words
//! of a failure as soft, which the report prints whole so that a difference of these
//! ported words is never hidden.
//!
//! Every choice comes from `Rng` of `sortnet-testkit`, the one seeded generator of the
//! project (`docs/design-rules.md` rule 12). The case with index `i` is a pure function of
//! the seed of its run and `i`, so a reported case repeats when it is drawn again,
//! whatever the count of cases and the count of workers of a run.
//!
//! A reported line starts with `WL|kind|index|locale`, so that a run of many cases can be
//! counted and sorted by its kind, and every count of findings names its locale.

#![cfg(target_os = "linux")]

use std::collections::BTreeMap;
use std::thread;

use sortnet_testkit::Rng;

#[allow(dead_code, unreachable_pub)]
mod common;

use common::{
    Case, Expect, Kind,
    draw::{below, chance, pick},
    drift,
};

/// The seed every case draws from. A case mixes the seed with its index.
const SEED: u64 = 0x4261_644C_696E_6573;

/// The count of command lines of the default run, each in the two locales. The run stays
/// under five seconds on this machine, which is what a default test may cost.
const QUICK: usize = 150;

/// The count of command lines of the ignored run, each in the two locales.
const MANY: usize = 3_000;

/// The workers one run spreads the cases over.
const WORKERS: usize = 10;

/// The reports one run prints for the hard kinds, while it counts all of them.
const MAX_PRINT: usize = 150;

/// The soft reports one run prints, while it counts all of them.
const MAX_SOFT_PRINT: usize = 20;

/// The locale every run uses first.
const LOCALE_C: &str = "C";

/// The other locale every run uses.
const LOCALE_UTF8: &str = "en_US.UTF-8";

/// The percent of the cases that draw a second wrong piece beside the first.
const SECOND_CHANCE: u64 = 35;

/// The name of the main input, and of the second one an option that takes two operands
/// reads. Every operand of a drawn line names one of these two files.
const IN_NAME: &str = "wl-in.txt";
const IN_B_NAME: &str = "wl-b.txt";

/// The content of `wl-in.txt`: lines with a blank between the word and the rest and a
/// colon between the last two words, so that a key of a field, of a character position
/// and of a separator reads something real, and so that an unsorted input, a month order
/// and a number order all have work to do. No line stands twice: the set comparison of
/// `Expect::Grouped` also asks that a line equal to another one stands next to it, and a
/// line given twice at a distance is scattered through the result by every order that
/// calls the lines equal, even when both programs answer with the very same bytes.
const IN_TEXT: &[u8] = b"beta 2:x\nAlpha 10:x\n  gamma 3:y\nDELTA 1:z\n\n";

/// The content of `wl-b.txt`, the file of the second operand.
const IN_B_TEXT: &[u8] = b"1:9:one\n22:8:two\n";

/// Where a drawn piece of a command line meets its answer, which decides what the
/// comparison asks of the words of a failure.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
    /// The argument parser of each program refuses the piece and words its own sentence,
    /// so the two sentences cannot agree and their difference stands in no count.
    Parser,
    /// A refusal of the piece, when one comes, is a message the program words itself from
    /// the words of the reference, so the two runs have to write the same bytes.
    Own,
    /// Both programs read the piece.
    Read,
}

/// One drawn piece of a command line: the arguments it contributes, the stage where a
/// refusal of it is worded, and whether reading it can leave the order of equal lines to
/// the program's own choice.
#[derive(Clone, Copy)]
struct Piece {
    /// The arguments of the piece, as the case puts them on the command line.
    args: &'static [&'static str],
    stage: Stage,
    /// The piece asks for a reading of the lines that can call two unlike lines equal, so
    /// the result of a case that holds it compares as a set of lines.
    opens_order: bool,
    /// The piece is one of the two that print a text of the program's own and end with
    /// the status 0, so only the status of its case is compared. The text itself is the
    /// subject of `uutils_sort.rs`.
    status_only: bool,
}

/// `piece` returns a piece that is not one of the two printing texts.
const fn piece(args: &'static [&'static str], stage: Stage, opens_order: bool) -> Piece {
    Piece {
        args,
        stage,
        opens_order,
        status_only: false,
    }
}

/// `printing` returns a piece for `--help` or `--version`, whose own text no comparison
/// with the reference can decide.
const fn printing(args: &'static [&'static str]) -> Piece {
    Piece {
        args,
        stage: Stage::Read,
        opens_order: false,
        status_only: true,
    }
}

/// The family a wrong piece was drawn from, named as the report names it.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum Family {
    Keys,
    Separator,
    Buffer,
    Parallel,
    Batch,
    SortWord,
    Check,
    LongOption,
    HelpVersion,
    Exclusion,
    Repeated,
}

impl Family {
    /// `word` returns the name a run reports this family by.
    fn word(self) -> &'static str {
        match self {
            Family::Keys => "keys",
            Family::Separator => "separator",
            Family::Buffer => "buffer",
            Family::Parallel => "parallel",
            Family::Batch => "batch",
            Family::SortWord => "sort-word",
            Family::Check => "check",
            Family::LongOption => "long-option",
            Family::HelpVersion => "help-version",
            Family::Exclusion => "exclusion",
            Family::Repeated => "repeated",
        }
    }
}

/// The key definitions: fields that are not there, a field of zero, a character position
/// of zero, a reversed range, letters that are no option letter, an option letter given
/// twice, counts over the last `u64`, signs and spaces, and the empty key. A key the
/// reference reads answers its own message; the two-token forms that the parser of each
/// program answers for itself stand in the parser stage.
const KEYS: &[Piece] = &[
    // The keys both programs read.
    piece(&["-k", "1"], Stage::Read, true),
    piece(&["-k", "2"], Stage::Read, true),
    piece(&["-k", "1,2"], Stage::Read, true),
    piece(&["-k", "2,1"], Stage::Read, true),
    piece(&["-k", "1.2"], Stage::Read, true),
    piece(&["-k", "1,2.0"], Stage::Read, true),
    piece(&["-k", "1,1.0"], Stage::Read, true),
    piece(&["-k", "1.3,1.1"], Stage::Read, true),
    piece(&["-k", "1n"], Stage::Read, true),
    piece(&["-k", "1r"], Stage::Read, true),
    piece(&["-k", "1rb"], Stage::Read, true),
    piece(&["-k", "1rr"], Stage::Read, true),
    piece(&["-k", "1b"], Stage::Read, true),
    piece(&["-k", "1f"], Stage::Read, true),
    piece(&["-k", "1d"], Stage::Read, true),
    piece(&["-k", "1M"], Stage::Read, true),
    piece(&["-k", "1V"], Stage::Read, true),
    piece(&["-k", "1g"], Stage::Read, true),
    piece(&["-k", "1h"], Stage::Read, true),
    piece(&["-k", "9"], Stage::Read, true),
    piece(&["-k", "99999999999999999999999999999"], Stage::Read, true),
    piece(&["-k", "18446744073709551616"], Stage::Read, true),
    piece(&["-k", "18446744073709551615"], Stage::Read, true),
    piece(&["-k", "1,99999999999999999999999"], Stage::Read, true),
    piece(&["-k1"], Stage::Read, true),
    piece(&["--key=1,2"], Stage::Read, true),
    piece(&["--key", "2"], Stage::Read, true),
    // The keys the reference itself refuses.
    piece(&["-k", ""], Stage::Own, false),
    piece(&["-k", "0"], Stage::Own, false),
    piece(&["-k", "0,2"], Stage::Own, false),
    piece(&["-k", "1,0"], Stage::Own, false),
    piece(&["-k", "1.0"], Stage::Own, false),
    piece(&["-k", ","], Stage::Own, false),
    piece(&["-k", ",2"], Stage::Own, false),
    piece(&["-k", "2,"], Stage::Own, false),
    piece(&["-k", "."], Stage::Own, false),
    piece(&["-k", "1."], Stage::Own, false),
    piece(&["-k", "1x"], Stage::Own, false),
    piece(&["-k", "x"], Stage::Own, false),
    piece(&["-k", "1,2q"], Stage::Own, false),
    piece(&["-k", "1e2"], Stage::Own, false),
    piece(&["-k", "1..2"], Stage::Own, false),
    piece(&["-k", "1.2.3"], Stage::Own, false),
    piece(&["-k", "1,2,3"], Stage::Own, false),
    piece(&["-k", "1 2"], Stage::Own, false),
    piece(&["-k", " 1"], Stage::Own, false),
    piece(&["-k", "1 "], Stage::Own, false),
    piece(&["-k-1"], Stage::Own, false),
    piece(&["-k+1"], Stage::Own, false),
    piece(&["-k", "1n2x"], Stage::Own, false),
    piece(&["-k", "1,2r,"], Stage::Own, false),
    piece(&["-k", "1.2,"], Stage::Own, false),
    piece(&["-k", "2,,1"], Stage::Own, false),
    piece(&["-k", "1,-1"], Stage::Own, false),
    piece(&["-k", "0x10"], Stage::Own, false),
    piece(&["-k", "99999999999999999999999999999x"], Stage::Own, false),
    piece(&["-k", "1n,2q"], Stage::Own, false),
    piece(&["-k0"], Stage::Own, false),
    piece(&["-k1x"], Stage::Own, false),
    piece(&["--key=0"], Stage::Own, false),
    piece(&["--key="], Stage::Own, false),
    // The letters two orders claim at once, which the reference refuses with the words it
    // words for options that exclude each other.
    piece(&["-k", "1ng"], Stage::Own, false),
    piece(&["-k", "1nh"], Stage::Own, false),
    piece(&["-k", "1Mn"], Stage::Own, false),
    piece(&["-k", "1Vn"], Stage::Own, false),
    piece(&["-k", "1dn"], Stage::Own, false),
    piece(&["-k", "1in"], Stage::Own, false),
    // The forms the parser of each program answers for itself. The two-token signs of a
    // legacy key stand here too: `-k` misses its value in the parser of each program,
    // which words that sentence and names its own placeholder behind `--key`, so the
    // two sentences cannot agree.
    piece(&["-k"], Stage::Parser, false),
    piece(&["--key"], Stage::Parser, false),
    piece(&["-k", "-1"], Stage::Parser, false),
    piece(&["-k", "-1n"], Stage::Parser, false),
    piece(&["-k", "+1"], Stage::Parser, false),
];

/// The separators of `-t`: two characters, nothing, a character of more than one byte,
/// the two characters that name the zero byte, and a backslash.
const SEPARATORS: &[Piece] = &[
    piece(&["-t", ":"], Stage::Read, false),
    piece(&["-t", ","], Stage::Read, false),
    piece(&["-t", "\t"], Stage::Read, false),
    piece(&["-t", " "], Stage::Read, false),
    piece(&["-t", "x"], Stage::Read, false),
    piece(&["-t", "\\"], Stage::Read, false),
    piece(&["-t", "\\0"], Stage::Read, false),
    piece(&["-t", "-"], Stage::Read, false),
    piece(&["--field-separator", "."], Stage::Read, false),
    piece(&["--field-separator=,"], Stage::Read, false),
    piece(&["-t", "ab"], Stage::Own, false),
    piece(&["-t", ""], Stage::Own, false),
    piece(&["-t", "\u{e9}"], Stage::Own, false),
    piece(&["-t", "\u{20ac}"], Stage::Own, false),
    piece(&["-t", "\\n"], Stage::Own, false),
    piece(&["-t", "\\t"], Stage::Own, false),
    piece(&["--field-separator=ab"], Stage::Own, false),
    piece(&["-t", "0"], Stage::Own, false),
    piece(&["-t"], Stage::Parser, false),
    piece(&["--field-separator"], Stage::Parser, false),
    piece(&["-t", "-x"], Stage::Parser, false),
];

/// The sizes of `-S` and `--buffer-size`: no number, zero, a negative number, a number no
/// address holds, suffixes that are none, a suffix in the other case, `%`, and a decimal
/// point.
const BUFFER_SIZES: &[Piece] = &[
    piece(&["-S", "0"], Stage::Read, false),
    piece(&["-S", "1"], Stage::Read, false),
    piece(&["-S", "32"], Stage::Read, false),
    piece(&["-S", "1K"], Stage::Read, false),
    piece(&["-S", "64K"], Stage::Read, false),
    piece(&["-S", "1M"], Stage::Read, false),
    piece(&["-S", "1b"], Stage::Read, false),
    piece(&["-S", "50%"], Stage::Read, false),
    piece(&["-S", "0%"], Stage::Read, false),
    piece(&["-S", "1k"], Stage::Read, false),
    piece(&["-S", "1m"], Stage::Read, false),
    piece(&["-S", "1P"], Stage::Read, false),
    piece(&["-S", "1R"], Stage::Read, false),
    piece(&["-S", "1Q"], Stage::Read, false),
    piece(&["-S", "007"], Stage::Read, false),
    piece(&["--buffer-size=2K"], Stage::Read, false),
    piece(&["-S", "x"], Stage::Own, false),
    piece(&["-S", "1x"], Stage::Own, false),
    piece(&["-S", "1p"], Stage::Own, false),
    piece(&["-S", "1B"], Stage::Own, false),
    piece(&["-S", "b"], Stage::Own, false),
    piece(&["-S", "1e"], Stage::Own, false),
    piece(&["-S", "%"], Stage::Own, false),
    piece(&["-S", "1.5K"], Stage::Own, false),
    piece(&["-S", "1.5"], Stage::Own, false),
    piece(&["-S", ".5"], Stage::Own, false),
    piece(&["-S", "100f"], Stage::Own, false),
    piece(&["-S", "0x123%"], Stage::Own, false),
    piece(&["-S", "99999999999999999999999"], Stage::Own, false),
    piece(&["-S", "18446744073709551616"], Stage::Own, false),
    piece(&["-S", "0,5"], Stage::Own, false),
    piece(&["-S", " "], Stage::Own, false),
    piece(&["-S", "50%%"], Stage::Own, false),
    piece(&["--buffer-size=-1"], Stage::Own, false),
    piece(&["--buffer-size=1x"], Stage::Own, false),
    piece(&["-S"], Stage::Parser, false),
    piece(&["--buffer-size"], Stage::Parser, false),
    piece(&["-S", "-1"], Stage::Parser, false),
];

/// The counts of `--parallel`, which the parser of each program reads as a number of its
/// own.
const PARALLELS: &[Piece] = &[
    piece(&["--parallel", "1"], Stage::Read, false),
    piece(&["--parallel", "2"], Stage::Read, false),
    piece(&["--parallel=8"], Stage::Read, false),
    piece(&["--parallel", "256"], Stage::Read, false),
    piece(&["--parallel", "4096"], Stage::Read, false),
    piece(&["--parallel"], Stage::Parser, false),
    piece(&["--parallel", "0"], Stage::Parser, false),
    piece(&["--parallel=0"], Stage::Parser, false),
    piece(&["--parallel", "x"], Stage::Parser, false),
    piece(&["--parallel=-1"], Stage::Parser, false),
    piece(&["--parallel", "-1"], Stage::Parser, false),
    piece(&["--parallel", "1.5"], Stage::Parser, false),
    piece(&["--parallel", "0x2"], Stage::Parser, false),
    piece(
        &["--parallel", "99999999999999999999999999999"],
        Stage::Parser,
        false,
    ),
    piece(
        &["--parallel", "18446744073709551616"],
        Stage::Parser,
        false,
    ),
];

/// The counts of `--batch-size`, which the program reads itself, with the lines it words
/// for a count below the least and for one no address holds.
const BATCH_SIZES: &[Piece] = &[
    piece(&["--batch-size", "2"], Stage::Read, false),
    piece(&["--batch-size=3"], Stage::Read, false),
    piece(&["--batch-size", "1000000"], Stage::Read, false),
    piece(&["--batch-size", "0"], Stage::Own, false),
    piece(&["--batch-size", "1"], Stage::Own, false),
    piece(&["--batch-size=-1"], Stage::Own, false),
    piece(&["--batch-size", "x"], Stage::Own, false),
    piece(&["--batch-size", "1.5"], Stage::Own, false),
    piece(&["--batch-size", "2,5"], Stage::Own, false),
    piece(&["--batch-size", " "], Stage::Own, false),
    piece(&["--batch-size", "0x2"], Stage::Own, false),
    piece(&["--batch-size", "2K"], Stage::Own, false),
    piece(
        &["--batch-size", "99999999999999999999999999999999"],
        Stage::Own,
        false,
    ),
    piece(&["--batch-size", "18446744073709551616"], Stage::Own, false),
    piece(&["--batch-size"], Stage::Parser, false),
    piece(&["--batch-size", "-2"], Stage::Parser, false),
];

/// The words of `--sort`: every word of the reference, some starts of them, and near
/// misses that are no word. The two-token form of a word stands nowhere: the reference
/// reads it, but a case of it compares like its `=` form, and the `=` form is the one
/// that names the whole order in one argument, as the word list of both programs holds
/// it. A start no word begins with is refused by the parser of each program, which words
/// that sentence around its own value list.
const SORT_WORDS: &[Piece] = &[
    piece(&["--sort=numeric"], Stage::Read, true),
    piece(&["--sort=general-numeric"], Stage::Read, true),
    piece(&["--sort=human-numeric"], Stage::Read, true),
    piece(&["--sort=month"], Stage::Read, true),
    piece(&["--sort=version"], Stage::Read, true),
    piece(&["--sort=random"], Stage::Read, true),
    piece(&["--sort=numeri"], Stage::Read, true),
    piece(&["--sort=vers"], Stage::Read, true),
    piece(&["--sort=gener"], Stage::Read, true),
    piece(&["--sort=h"], Stage::Read, true),
    piece(&["--sort=m"], Stage::Read, true),
    piece(&["--sort=n"], Stage::Read, true),
    piece(&["--sort=g"], Stage::Read, true),
    piece(&["--sort=gener-"], Stage::Parser, false),
    piece(&["--sort="], Stage::Parser, false),
    piece(&["--sort=default"], Stage::Parser, false),
    piece(&["--sort=Bogus"], Stage::Parser, false),
    piece(&["--sort=NUMERIC"], Stage::Parser, false),
    piece(&["--sort=version-version"], Stage::Parser, false),
    piece(&["--sort=month,"], Stage::Parser, false),
    piece(&["--sort"], Stage::Parser, false),
    piece(&["--sort=--numeric"], Stage::Parser, false),
    piece(&["--sort= numeric"], Stage::Parser, false),
];

/// The words of `--check`, which names the check of an input, and the `-c` that takes the
/// word with an `=`.
const CHECKS: &[Piece] = &[
    piece(&["--check=silent"], Stage::Read, false),
    piece(&["--check=quiet"], Stage::Read, false),
    piece(&["--check=diagnose-first"], Stage::Read, false),
    piece(&["--check=q"], Stage::Read, false),
    piece(&["--check=s"], Stage::Read, false),
    piece(&["--check=d"], Stage::Read, false),
    piece(&["--check=diag"], Stage::Read, false),
    piece(&["-c"], Stage::Read, false),
    // The word of `-c=x` is refused by the parser of each program, which words its own
    // sentence for an unknown value of `--check`, so the two sentences join the accepted
    // refusals. The status and the possible values behind the sentence are still compared.
    piece(&["-c=x"], Stage::Parser, false),
    piece(&["--check=x"], Stage::Parser, false),
    piece(&["--check="], Stage::Parser, false),
    piece(&["--check=bad"], Stage::Parser, false),
    piece(&["--check"], Stage::Parser, false),
];

/// The long options written in part, as `--rev` stands for `--reverse`, and the long
/// options and short letters that are none of the program's.
const LONG_OPTIONS: &[Piece] = &[
    piece(&["--rev"], Stage::Read, false),
    piece(&["--rever"], Stage::Read, false),
    piece(&["--stabl"], Stage::Read, false),
    piece(&["--uniqu"], Stage::Read, false),
    piece(&["--numeri"], Stage::Read, true),
    piece(&["--zero"], Stage::Read, false),
    piece(&["--debu"], Stage::Read, true),
    piece(&["--color"], Stage::Parser, false),
    piece(&["--color=auto"], Stage::Parser, false),
    piece(&["--colour"], Stage::Parser, false),
    piece(&["--unknown-option"], Stage::Parser, false),
    piece(&["--nope"], Stage::Parser, false),
    piece(&["-y"], Stage::Parser, false),
    piece(&["-Z"], Stage::Parser, false),
    piece(&["--h"], Stage::Parser, false),
    piece(&["--v"], Stage::Parser, false),
    piece(&["----"], Stage::Parser, false),
    piece(&["--debug=x"], Stage::Parser, false),
    piece(&["--rev=x"], Stage::Parser, false),
];

/// The two options that print a text of the program and end, drawn beside the other
/// options the case holds. `-h` and `-V` name orders, so the letters join the fillers and
/// only the long forms stand here.
const HELP_VERSION: &[Piece] = &[
    printing(&["--help"]),
    printing(&["--version"]),
    printing(&["--hel"]),
    printing(&["--vers"]),
    printing(&["--verbose"]),
];

/// The valid options a case stands beside its wrong pieces, which is how the draw reads
/// an option next to other options.
const FILLERS: &[Piece] = &[
    piece(&["-n"], Stage::Read, true),
    piece(&["-r"], Stage::Read, false),
    piece(&["-s"], Stage::Read, false),
    piece(&["-u"], Stage::Read, false),
    piece(&["-b"], Stage::Read, true),
    piece(&["-f"], Stage::Read, true),
    piece(&["-d"], Stage::Read, true),
    piece(&["-i"], Stage::Read, true),
    piece(&["-V"], Stage::Read, true),
    piece(&["-h"], Stage::Read, true),
    piece(&["-M"], Stage::Read, true),
    piece(&["-z"], Stage::Read, false),
    piece(&["--debug"], Stage::Read, true),
    piece(&["-t", ":"], Stage::Read, false),
    piece(&["-t", ","], Stage::Read, false),
    piece(&["--reverse"], Stage::Read, false),
    piece(&["--stable"], Stage::Read, false),
    piece(&["--sort=numeric"], Stage::Read, true),
    piece(&["--parallel", "2"], Stage::Read, false),
    piece(&["-s", "-u"], Stage::Read, false),
];

/// The pairs that exclude each other, as the reference words them, and the same option
/// given twice. A piece here carries its own operands where the case needs a second file.
const EXCLUSIONS: &[Piece] = &[
    piece(&["-n", "-g"], Stage::Own, false),
    piece(&["-g", "-n"], Stage::Own, false),
    piece(&["-n", "-M"], Stage::Own, false),
    piece(&["-h", "-g"], Stage::Own, false),
    piece(&["-n", "-V"], Stage::Own, false),
    piece(&["-M", "-g"], Stage::Own, false),
    piece(&["-d", "-n"], Stage::Own, false),
    piece(&["-i", "-n"], Stage::Own, false),
    piece(&["-R", "-n"], Stage::Own, false),
    piece(&["-R", "-g"], Stage::Own, false),
    piece(&["-R", "-M"], Stage::Own, false),
    piece(&["-V", "-R"], Stage::Read, true),
    piece(&["-c", "-C"], Stage::Own, false),
    piece(&["--check=quiet", "-C"], Stage::Own, false),
    piece(&["--check=silent", "-C"], Stage::Own, false),
    piece(&["-c", "-o", "wl-out.txt"], Stage::Own, false),
    piece(&["-C", "-o", "wl-out.txt"], Stage::Own, false),
    piece(&["--check", "--output", "wl-out.txt"], Stage::Own, false),
    piece(&["-c", "wl-b.txt"], Stage::Own, false),
    piece(&["-C", "wl-b.txt"], Stage::Own, false),
    piece(&["-m", "-c"], Stage::Read, false),
    piece(&["-m", "-C"], Stage::Read, false),
    piece(&["-m", "-c", "-o", "wl-out.txt"], Stage::Own, false),
];

/// The same option given twice: the last of the pairs that take the override wins in both
/// programs, and two names of `-o` refuse each other.
const REPEATED: &[Piece] = &[
    piece(&["-n", "-n"], Stage::Read, true),
    piece(&["-r", "-r"], Stage::Read, false),
    piece(&["-s", "-s"], Stage::Read, false),
    piece(&["-t", ":", "-t", ","], Stage::Read, false),
    piece(&["-S", "1K", "-S", "2K"], Stage::Read, false),
    piece(&["--sort=n", "--sort=g"], Stage::Read, true),
    piece(&["-k", "1", "-k", "2"], Stage::Read, true),
    piece(
        &["-o", "wl-out.txt", "-o", "wl-out.txt"],
        Stage::Read,
        false,
    ),
    piece(&["-c", "-c"], Stage::Read, false),
    piece(&["-C", "-C"], Stage::Read, false),
    piece(
        &["-o", "wl-out.txt", "-o", "wl-other.dat"],
        Stage::Own,
        false,
    ),
    piece(&["-k", "1", "-k", "1x"], Stage::Own, false),
    piece(
        &["--batch-size", "3", "--batch-size", "x"],
        Stage::Own,
        false,
    ),
    piece(&["-t", "x", "-t", "ab"], Stage::Own, false),
    piece(&["-S", "1K", "-S", "x"], Stage::Own, false),
    piece(&["-n", "-n", "-g"], Stage::Own, false),
    piece(&["--sort=month", "--sort=bad"], Stage::Parser, false),
];

/// Every family with the pool the draw takes its wrong pieces from. The case with index
/// `i` takes its first piece from the family at `i` modulo this table, so a run reaches
/// every family whatever the pools hold.
const FAMILY_POOLS: &[(Family, &[Piece])] = &[
    (Family::Keys, KEYS),
    (Family::Separator, SEPARATORS),
    (Family::Buffer, BUFFER_SIZES),
    (Family::Parallel, PARALLELS),
    (Family::Batch, BATCH_SIZES),
    (Family::SortWord, SORT_WORDS),
    (Family::Check, CHECKS),
    (Family::LongOption, LONG_OPTIONS),
    (Family::HelpVersion, HELP_VERSION),
    (Family::Exclusion, EXCLUSIONS),
    (Family::Repeated, REPEATED),
];

/// The command lines the two programs are known to answer differently, with the
/// difference and the program that is wrong. A line of the draw that matches one of these
/// counts as known, and the test `the_known_wrong_lines_still_answer_another_way` asks
/// that each line here still answers the other way, so a fixed difference is reported and
/// the entry comes off. A line whose refusal the parsers word themselves joins the table
/// with its two sentences accepted.
const KNOWN: &[(&[&str], &str)] = &[(
    &["--parallel", "20000", "wl-in.txt"],
    "the reference builds a thread pool of the count it is given and does not end on \
         one of 20 000 threads (it ends on 4 096), while `ssort` holds its threads within \
         256 and sorts: the reference is wrong",
)];

/// One drawn wrong command line, with the way its case compares.
struct Plan {
    args: Vec<String>,
    family: Family,
    /// The count of wrong pieces the case drew, the first of them from the family.
    wrongs: usize,
    /// The command line holds a piece the argument parser of each program refuses, so the
    /// words of a failure are the sentences of the two parsers and cannot agree.
    refused: bool,
    expect: Expect,
}

impl Plan {
    /// `case` returns the harness case of this plan, run in `locale`.
    fn case(&self, locale: &str) -> Case {
        let mut case = Case::owned(&self.args)
            .file(IN_NAME.as_bytes(), IN_TEXT)
            .file(IN_B_NAME.as_bytes(), IN_B_TEXT)
            .expect(self.expect);
        if locale != LOCALE_C {
            case = case.var("LC_ALL", locale);
        }
        case
    }

    /// `answers` returns the arguments of the plan as the reference words them, for the
    /// table [`KNOWN`].
    fn answers(&self, args: &[&str]) -> bool {
        self.args.len() == args.len()
            && self
                .args
                .iter()
                .zip(args)
                .all(|(mine, theirs)| mine == theirs)
    }
}

/// `known` returns the note of the [`KNOWN`] line one plan matches.
fn known(plan: &Plan) -> Option<&'static str> {
    KNOWN
        .iter()
        .find(|(args, _)| plan.answers(args))
        .map(|(_, note)| *note)
}

/// `draw` returns the case of index `index`, a pure function of `seed` and the index. The
/// first piece comes from the family the index names, so every family of the table stands
/// in every run; a second wrong piece joins it on part of the draws, and a valid option
/// always joins it, which is how the draw reads an option next to other options.
fn draw(index: u64, seed: u64) -> Plan {
    let mut rng = Rng::new(seed ^ index.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let (family, pool) = FAMILY_POOLS[(index as usize) % FAMILY_POOLS.len()];
    let mut pieces: Vec<Piece> = vec![*pick(&mut rng, pool)];
    let mut wrongs = 1;
    if chance(&mut rng, SECOND_CHANCE) {
        let other = 1 + below(&mut rng, FAMILY_POOLS.len() - 1);
        let at = ((index as usize) + other) % FAMILY_POOLS.len();
        pieces.push(*pick(&mut rng, FAMILY_POOLS[at].1));
        wrongs += 1;
    }
    pieces.push(*pick(&mut rng, FILLERS));
    let mut args: Vec<String> = Vec::new();
    for piece in &pieces {
        args.extend(piece.args.iter().map(|arg| (*arg).to_string()));
    }
    args.push(IN_NAME.to_string());
    let parser = pieces.iter().any(|piece| piece.stage == Stage::Parser);
    let own = pieces.iter().any(|piece| piece.stage == Stage::Own);
    let open = pieces.iter().any(|piece| piece.opens_order);
    let printing = pieces.iter().any(|piece| piece.status_only);
    let debug = pieces
        .iter()
        .any(|piece| piece.args.contains(&"--debug") || piece.args.contains(&"--debu"));
    let expect = if printing {
        Expect::Status
    } else if open && !parser && !own {
        if debug {
            Expect::Marked
        } else {
            Expect::Grouped
        }
    } else {
        Expect::Equal
    };
    Plan {
        args,
        family,
        wrongs,
        refused: parser,
        expect,
    }
}

/// How one drift of a run counts.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Class {
    /// `ssort` has to answer for the difference.
    Hard,
    /// The difference is accepted: the two sentences of one refusal of the parser, which
    /// every program words for itself.
    Accepted,
    /// The difference is a line of [`KNOWN`], the program that is wrong named there.
    Known,
    /// The two failures hold another words, and the case holds no piece the parser
    /// refuses. The report prints every one of these whole, and the default run asks that
    /// none stands.
    Soft,
}

/// One reported difference of a case.
struct Finding {
    class: Class,
    kind: &'static str,
    note: Option<&'static str>,
    line: String,
}

/// `classify` says how the drift of one case counts.
fn classify(plan: &Plan, kind: Kind) -> (Class, &'static str, Option<&'static str>) {
    let word = kind.name();
    if kind == Kind::WordsText && plan.refused {
        return (Class::Accepted, "Refused", None);
    }
    let soft = kind == Kind::WordsText;
    let note = known(plan);
    if let Some(note) = note {
        return (Class::Known, word, Some(note));
    }
    if soft {
        return (Class::Soft, word, None);
    }
    (Class::Hard, word, None)
}

/// `run_case` compares both programs on case `index` of `seed` in every locale, and
/// returns one finding per difference, each with the locale it came from.
fn run_case(index: usize, seed: u64, locales: &[&'static str]) -> Vec<(&'static str, Finding)> {
    let plan = draw(index as u64, seed);
    let mut found = Vec::new();
    for &locale in locales {
        let case = plan.case(locale);
        if let Some(drift) = drift("bad_lines", &case) {
            let (class, kind, note) = classify(&plan, drift.kind);
            found.push((
                locale,
                Finding {
                    class,
                    kind,
                    note,
                    line: format!(
                        "WL|{kind}|{index}|{locale}|{}|wrongs={}|args={:?}|expect={}|{}",
                        plan.family.word(),
                        plan.wrongs,
                        plan.args,
                        plan.expect.name(),
                        drift.report,
                    ),
                },
            ));
        }
    }
    found
}

/// The differences one run collected.
#[derive(Default)]
struct Tally {
    kinds: BTreeMap<&'static str, usize>,
    /// The findings of each locale the run compared, the accepted ones included in neither
    /// total, so that every locale of every seed reports a count of its own.
    locales: BTreeMap<&'static str, Counts>,
    prints: Vec<String>,
    soft_prints: usize,
    known_prints: BTreeMap<&'static str, usize>,
    hard: usize,
    soft: usize,
    accepted: usize,
    knowns: usize,
}

/// The hard and soft counts of one locale.
#[derive(Clone, Copy, Default)]
struct Counts {
    hard: usize,
    soft: usize,
}

impl Tally {
    /// `count` records one reported case of `locale`.
    fn count(&mut self, locale: &'static str, finding: &Finding) {
        *self.kinds.entry(finding.kind).or_insert(0) += 1;
        match finding.class {
            Class::Accepted => {
                self.accepted += 1;
            }
            Class::Soft => {
                self.soft += 1;
                self.locales.entry(locale).or_default().soft += 1;
                if self.soft_prints < MAX_SOFT_PRINT {
                    self.soft_prints += 1;
                    self.prints.push(finding.line.clone());
                }
            }
            Class::Known => {
                self.knowns += 1;
                if let Some(note) = finding.note {
                    *self.known_prints.entry(note).or_insert(0) += 1;
                }
            }
            Class::Hard => {
                self.hard += 1;
                self.locales.entry(locale).or_default().hard += 1;
                if self
                    .prints
                    .iter()
                    .filter(|line| line.starts_with("WL|"))
                    .count()
                    < MAX_PRINT
                {
                    self.prints.push(finding.line.clone());
                }
            }
        }
    }
}

/// `locales_held` returns the locales of the run, with the names the system does not hold.
fn locales_held() -> (Vec<&'static str>, Vec<&'static str>) {
    let mut ran = vec![LOCALE_C];
    let mut skipped = Vec::new();
    if common::locale_ready(LOCALE_UTF8) {
        ran.push(LOCALE_UTF8);
    } else {
        skipped.push(LOCALE_UTF8);
    }
    (ran, skipped)
}

/// `compare_drawn` draws the `cases` command lines of `seed`, runs each on both programs
/// in every locale of the run, prints what differs, and asks that no hard difference
/// stands. The default run asks the soft kinds too, so that the ported words of a failure
/// hold no drift the large run would meet for the first time.
fn compare_drawn(test: &str, seed: u64, cases: usize, ask_soft: bool) {
    let (locales, skipped) = locales_held();
    let workers = WORKERS.min(cases.max(1));
    let chunk = cases.div_ceil(workers);
    let parts: Vec<Vec<(&'static str, Finding)>> = thread::scope(|scope| {
        let joins: Vec<_> = (0..workers)
            .map(|worker| {
                let from = (worker * chunk).min(cases);
                let to = (from + chunk).min(cases);
                let locales = locales.clone();
                scope.spawn(move || {
                    (from..to)
                        .flat_map(|index| run_case(index, seed, &locales))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        joins.into_iter().map(|join| join.join().unwrap()).collect()
    });
    let mut tally = Tally::default();
    for part in parts {
        for (locale, finding) in part {
            tally.count(locale, &finding);
        }
    }
    println!("{test}: {cases} wrong command lines in the locales {locales:?}, seed {seed:#x}");
    if !skipped.is_empty() {
        println!("{test}: skipped {skipped:?}: the system holds no such locale");
    }
    for locale in &locales {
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
        "{test}: {} cases answered with the accepted two sentences of a parser refusal, and \
         {} with a difference of the known table",
        tally.accepted, tally.knowns
    );
    for line in &tally.prints {
        println!("{line}");
    }
    for (note, count) in &tally.known_prints {
        println!("{test}: {count} known differences: {note}");
    }
    println!(
        "{test}: totals: hard {}, soft {}, accepted {}, known {}",
        tally.hard, tally.soft, tally.accepted, tally.knowns
    );
    assert_eq!(
        tally.hard, 0,
        "{test}: see the WL lines above for the {} hard differences (the seed is {seed:#x})",
        tally.hard
    );
    if ask_soft {
        assert_eq!(
            tally.soft, 0,
            "{test}: the ported words of a failure differ; see the WL lines above for the {} \
             soft differences (the seed is {seed:#x})",
            tally.soft
        );
    }
}

#[test]
fn drawn_wrong_command_lines_answer_like_uusort_in_the_two_locales() {
    compare_drawn(
        "drawn_wrong_command_lines_answer_like_uusort_in_the_two_locales",
        SEED,
        QUICK,
        true,
    );
}

/// Three thousand wrong command lines, each in the two locales the run holds, answer with
/// the status, the bytes and the words of the reference.
#[test]
#[ignore = "3 000 wrong command lines in the two locales, run with --ignored when a machine \
            may spend the time"]
fn many_drawn_wrong_command_lines_answer_like_uusort_in_the_two_locales() {
    compare_drawn(
        "many_drawn_wrong_command_lines_answer_like_uusort_in_the_two_locales",
        SEED,
        MANY,
        false,
    );
}

/// The draw reaches every family of the table, gives some of its cases two wrong pieces,
/// and holds every family of wrong lines the file compares: a key of no field, of field
/// zero and reversed, a separator of two characters and of nothing and of one character
/// over one byte, sizes with no number and out of range, the words of `--sort` and near
/// misses, long options written in part, the two that print, the checks, the pairs that
/// exclude each other and the options given twice.
#[test]
fn the_wrong_line_draw_reaches_every_family_of_the_wrong_lines() {
    let mut seen: BTreeMap<&'static str, usize> = BTreeMap::new();
    let mut twos = 0;
    for index in 0..MANY as u64 {
        let plan = draw(index, SEED);
        *seen.entry(plan.family.word()).or_insert(0) += 1;
        if plan.wrongs > 1 {
            twos += 1;
        }
        let words: Vec<&str> = plan.args.iter().map(String::as_str).collect();
        let holds = |wanted: &[&str]| words.iter().any(|arg| wanted.contains(arg));
        if holds(&["--help", "--version", "--hel", "--vers", "--verbose"]) {
            // A printing option has to stand beside other options, as the file reads it.
            assert!(plan.args.len() > 2, "case {index} prints alone: {plan:?}");
        }
    }
    for (family, _) in FAMILY_POOLS {
        assert!(
            seen.contains_key(family.word()),
            "the draw never reaches the family {}",
            family.word()
        );
    }
    assert!(
        twos > MANY / 10,
        "the draw gave {twos} cases a second piece"
    );
}

impl std::fmt::Debug for Plan {
    fn fmt(&self, form: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        form.debug_struct("Plan")
            .field("args", &self.args)
            .field("family", &self.family)
            .finish()
    }
}

/// Every line of the known table still answers another way than the reference, which is
/// the promise the table makes. A line that stops differing has been fixed, and the run
/// asks for its entry. The check is ignored, not default: the reference does not end on
/// the thread pool of `--parallel 20000`, so one locale of one line already waits out the
/// whole timeout window of the harness, and no default test may hold the suite that long.
#[test]
#[ignore = "the reference has to be waited out on a thread pool it does not end on, which \
            no default test may cost; run with --ignored when a machine may spend the time"]
fn the_known_wrong_lines_still_answer_another_way() {
    let (locales, _) = locales_held();
    for (args, note) in KNOWN {
        let mut differed = false;
        for &locale in &locales {
            let plan = Plan {
                args: args.iter().map(|arg| (*arg).to_string()).collect(),
                family: Family::Keys,
                wrongs: 1,
                refused: false,
                expect: Expect::Equal,
            };
            if drift("bad_lines_known", &plan.case(locale)).is_some() {
                differed = true;
            }
        }
        assert!(
            differed,
            "the known difference {args:?} ({note}) answered like the reference in every \
             locale: take it off the known table"
        );
    }
}
