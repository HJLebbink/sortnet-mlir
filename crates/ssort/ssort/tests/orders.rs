//! The ordering modes drawn against the `sort` of uutils 0.10.0.
//!
//! `random_lines.rs` draws its command lines from the whole option set and its lines from
//! pools of plain words. This file draws the same pair of programs over the orders that
//! read a value out of a line: `-g`, `-h`, `-M`, `-V` and `-n`, and the filters `-d`, `-i`
//! and `-f`. Every token of an input is a case its order has to answer for: the special
//! values and the hexadecimal floats of `-g`, the unit letters of `-h`, the month names of
//! `-M`, the digit runs and the tildes of `-V`, and the separators and the long digit runs
//! of `-n`.
//!
//! Each case is drawn as a pure function of the seed of its run and its index, from `Rng`
//! of `sortnet-testkit`, the one seeded generator of the project (`docs/design-rules.md`
//! rule 12). A reported case repeats when the run draws it again, whatever the count of
//! cases or of workers of that run.
//!
//! Every case runs in the locales `C` and `en_US.UTF-8`, once with `--parallel=1` and once
//! with `--parallel=8`, so that a difference in the order the threads leave the lines in
//! and a difference in the order of the values both show up. The input of a case holds no
//! line, one line, a few lines or many, with duplicates, blank lines, a last line without
//! its newline, the letters of other alphabets, and one long line.
//!
//! A report starts with `OF|kind|index|locale`, so that a run of many cases can be counted
//! and sorted by its kind. A difference in the words two failures wrote is soft: a wrong
//! command line is worded by `clap`, and a disorder note of `-c` names the line as the
//! bytes or the number that program read out of it. Every other difference is hard.

#![cfg(target_os = "linux")]

use std::collections::BTreeMap;
use std::thread;

use sortnet_testkit::Rng;

#[allow(dead_code, unreachable_pub)]
mod common;

use common::{
    Case, Drift, Expect, Kind, args_of,
    draw::{below, chance, pick},
    drift, key_letters, locale_ready, orders_the_line_by_case, words_shape,
};

/// The seed every case of a run draws from. A case mixes the seed with its index.
const SEED: u64 = 0x4F72_6465_7275_7052;

/// The count of command lines the run that `cargo test` starts draws, each in both locales.
const CASES: usize = 120;

/// The count of command lines the run that `--ignored` starts draws, each in both locales.
const WIDE: usize = 2_000;

/// The workers one run spreads the cases over.
const WORKERS: usize = 6;

/// The reports one run prints for the hard kinds, while it counts all of them.
const MAX_PRINT: usize = 60;

/// The soft reports one run prints, while it counts all of them.
const MAX_SOFT_PRINT: usize = 10;

/// The locale that compares bytes.
const LOCALE_C: &str = "C";

/// The locale that compares through a collation, reads the point as the decimal sign and
/// groups the thousands with a comma.
const LOCALE_UTF8: &str = "en_US.UTF-8";

/// The name of the first file a case writes its input into.
const IN_NAME: &str = "od-in.txt";

/// The letters one drawn key may carry. The reference reads these after a key position, and
/// the letter `R` is left out, its own order being the order of the program that reads it.
const KEY_LETTERS: &[u8] = b"MbdfhnV";

/// The orders one case draws. The empty order asks for none of them, which is where `-d`,
/// `-i` and `-f` work alone.
const ORDERS: &[&str] = &[
    "-g",
    "-g",
    "--sort=general-numeric",
    "-h",
    "-h",
    "--sort=human-numeric",
    "-M",
    "--sort=month",
    "-V",
    "-V",
    "--sort=version",
    "-n",
    "-n",
    "--sort=numeric",
    "",
    "",
    "",
];

/// The line pieces of `-g`: the special values, the exponents that overflow or underflow,
/// the hexadecimal floats, the signs, the blanks and the text that holds no number at all.
const GENERAL: &[&[u8]] = &[
    b"nan",
    b"NaN",
    b"NAN",
    b"nan(1234)",
    b"-nan",
    b"+nan",
    b"inf",
    b"INF",
    b"+inf",
    b"-inf",
    b"-INF",
    b"infinity",
    b"-infinity",
    b"infin",
    b"0",
    b"-0",
    b"+0",
    b"000",
    b"1",
    b"-1",
    b"+1",
    b"10",
    b"42",
    b"1.5",
    b"-1.5",
    b".5",
    b"5.",
    b"0.000",
    b"1.23456789012345678901234567890",
    b"1e999",
    b"-1e999",
    b"1e-999",
    b"1E5",
    b"1e+5",
    b"1e",
    b"1e+",
    b"1e5x",
    b"1.5e-3",
    b"0e0",
    b"1e000000000000000000009",
    b"1e1000000000000",
    b"0x1p3",
    b"0x1P3",
    b"-0x1p-1074",
    b"0x1.8p1",
    b"0x1.0000000000000001",
    b"0x",
    b"0X1p0",
    b"0xg",
    b"0xfp-2",
    b"0x.8p1",
    b" 1",
    b"1 ",
    b" 1 ",
    b"\t2",
    b"a",
    b"a1",
    b"1a1",
    b"--1",
    b"1-1",
    b"",
    b" ",
    b"1,5",
    b".",
];

/// The line pieces of `-h`: every unit letter in both spellings, the counts with no digit,
/// the large counts, the blanks around a unit and the point inside a counted number.
const HUMAN: &[&[u8]] = &[
    b"1K",
    b"1k",
    b"1M",
    b"1m",
    b"1G",
    b"1g",
    b"1T",
    b"1t",
    b"1P",
    b"1p",
    b"1E",
    b"1e",
    b"1Z",
    b"1Y",
    b"1R",
    b"1Q",
    b"1q",
    b"1Ki",
    b"1Mi",
    b"1KB",
    b"1kb",
    b"1 B",
    b"0K",
    b"0",
    b"-1K",
    b"+1K",
    b"-1k",
    b"1.5K",
    b".5M",
    b"1.M",
    b"K",
    b"M",
    b"Q",
    b"",
    b"abc",
    b"99999999999999999999K",
    b"1000000000000000000000000000000000K",
    b"1e3K",
    b"1024K",
    b"1000K",
    b"999K",
    b"2Q",
    b"8R",
    b" 1K",
    b"1K ",
    b"1 KK",
    b"1,5K",
    b"1.5.7K",
];

/// The line pieces of `-M`: the full names and the abbreviations of every month, the wrong
/// cases, the blanks around a name, the words that only begin like a month, and the letters
/// no month name holds.
const MONTH: &[&[u8]] = &[
    b"Jan",
    b"JAN",
    b"jan",
    b"January",
    b"january",
    b"FEB",
    b"Feb",
    b"february",
    b"MAR",
    b"March",
    b"apr",
    b"APR",
    b"April",
    b"May",
    b"may",
    b"MAY",
    b"jun",
    b"JUN",
    b"June",
    b"jul",
    b"July",
    b"aug",
    b"AUG",
    b"August",
    b"sep",
    b"SEP",
    b"September",
    b"oct",
    b"Oct",
    b"October",
    b"nov",
    b"Nov",
    b"November",
    b"dec",
    b"DEC",
    b"December",
    b"JANUARY",
    b"janet",
    b"Janx",
    b" Dec",
    b"Dec ",
    b"Dec\tx",
    b"J an",
    b"\xc3\xa9",
    b"\xc3\x9cr",
    b"1",
    b"",
    b"  ",
    b"\t",
];

/// The line pieces of `-V`: runs of many parts, the leading zeros, the tildes, the letters
/// between the digits, and the empty runs a doubled separator leaves.
const VERSION: &[&[u8]] = &[
    b"1.2",
    b"1.10",
    b"1.9",
    b"01",
    b"001",
    b"0",
    b"~",
    b"~~",
    b"~1",
    b"1~",
    b"1~~",
    b"a",
    b"a~",
    b"1.2.3.4.5.6.7.8.9.10",
    b"v2.0.1",
    b"v0.9",
    b"1.04",
    b"1.4",
    b"1_2",
    b"1-2",
    b"1.2rc1",
    b"rc1",
    b"10",
    b"9",
    b"0.0.1",
    b"1..2",
    b"1...2",
    b"2.0.0",
    b"2.0.0-1",
    b"~beta",
    b"zz",
    b"\xc3\xa91.2",
    b"1.\xc3\xa92",
    b"",
    b" ",
];

/// The line pieces of `-n`: the signs, the leading zeros, the thousands marks of both
/// locales, the numbers of 40 digits and the digits no number reads.
const NUMERIC: &[&[u8]] = &[
    b"+1",
    b"-1",
    b"1",
    b"007",
    b"0009",
    b"0",
    b"-0",
    b"00",
    b"1,000",
    b"1.000",
    b"1,000.5",
    b"1.000,5",
    b"1234567890123456789012345678901234567890",
    b"-1234567890123456789012345678901234567890",
    b"1.5",
    b".5",
    b"5.",
    b"1e3",
    b"  3",
    b"3 ",
    b"1,5",
    b"1,,5",
    b"1..5",
    b"--1",
    b"+-1",
    b"0.00000000000000000000000000000000000001",
    b"99999999999999999999999999999999999999999",
    b"",
    b" ",
];

/// The line pieces of an order that compares bytes: the case pairs `-f` folds, the
/// punctuation `-d` drops, the control bytes `-i` drops, and the letters of other
/// alphabets.
const TEXT: &[&[u8]] = &[
    b"apple",
    b"Apple",
    b"APPLE",
    b"ape",
    b"a pple",
    b"banana",
    b"BANANA",
    b"ban ana",
    b"zoo",
    b"Zoo",
    b"1",
    b"10",
    b"9",
    b"a1",
    b"!x",
    b"#y",
    b"~z",
    b"\xc3\xa9clair",
    b"\xc3\x89clair",
    b"\xc3\xbcber",
    b"uber",
    b"\xc3\x84pfel",
    b"\xe3\x81\x82",
    b"\xe6\x97\xa5",
    b"\x01\x02",
    b"\x7f",
    b"a\x80",
    b"\xff",
    b"\t",
    b" ",
    b"",
    b"  x",
    b"x  ",
];

/// The pieces that stand before or behind a value, so that a line of a value order holds
/// something that order reads as no value too.
const JUNK: &[&[u8]] = &[
    b"",
    b" ",
    b"  ",
    b"\t",
    b"x",
    b"\xc3\xa9",
    b"\xff",
    b"\x01",
    b"0x",
    b"-",
    b"+",
    b".",
    b",",
];

/// The joins between two pieces of one line.
const JOINS: &[&[u8]] = &[b"", b" ", b"\t", b",", b"."];

/// The alphabet of a long line. It holds the bytes every order reads, so that a long line
/// is a real input of its order and not one long run of a single letter.
const LONG_ALPHABET: &[u8] = b"abAB \t-.0123456789eExXpP+~,_\xc3";

/// The count of bytes of the long line of the run that `cargo test` starts.
const LONG_LINE: usize = 8 * 1024;

/// The count of bytes of the long line of the run that `--ignored` starts.
const LONG_LINE_WIDE: usize = 300 * 1024;

/// The count of lines of [`Size::Many`] for the run that `cargo test` starts.
const MANY_LINES: usize = 200;

/// The count of lines of [`Size::Many`] for the run that `--ignored` starts.
const MANY_LINES_WIDE: usize = 2_000;

/// The count of bytes of an input a report may name whole.
const CLIP_FROM: usize = 4 * 1024;

/// The count of characters a report keeps of a bigger input.
const CLIP_TO: usize = 160;

/// The name of the finding of a case whose only difference is the way an unstable sort walks
/// the version order, which is not a total order.
const KNOWN_VERSION: &str = "known-version-order-is-not-a-total-order";

/// How many lines one case reads.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Size {
    /// No line at all.
    None,
    /// One line.
    One,
    /// Two to twelve lines.
    Few,
    /// The count of lines of the run, which is many.
    Many,
}

impl Size {
    /// `word` returns the word a report names this count of lines by.
    fn word(self) -> &'static str {
        match self {
            Size::None => "none",
            Size::One => "one",
            Size::Few => "few",
            Size::Many => "many",
        }
    }
}

/// One drawn command line, with the bytes and the files it reads.
#[derive(Clone)]
struct Plan {
    args: Vec<String>,
    files: Vec<(Vec<u8>, Vec<u8>)>,
    stdin: Vec<u8>,
    expect: Expect,
    /// The command line holds an option no program accepts, so both answer with the sentence
    /// that `clap` words for its own program.
    refused: bool,
    /// The count of characters a report keeps of one input, result or message.
    clip: Option<usize>,
    /// The order the case draws, spelled as the option names it.
    order: &'static str,
    /// What the case drew, in the words a report names and the reach test counts.
    marks: Vec<&'static str>,
}

impl Plan {
    /// `case` returns the harness case of this plan, run in `locale`.
    fn case(&self, locale: &'static str) -> Case {
        let words: Vec<&str> = self.args.iter().map(String::as_str).collect();
        let mut case = Case::bytes(&words, &self.stdin);
        for (name, content) in &self.files {
            case = case.file(name, content);
        }
        if locale != LOCALE_C {
            case = case.var("LC_ALL", locale);
        }
        if let Some(kept) = self.clip {
            case = case.clip_report(kept);
        }
        case.expect(self.expect)
    }

    /// `stands_in_version_order` tells whether the case asks for the order of `-V`, which is
    /// the one order `ssort` holds with a compare function instead of a key.
    fn stands_in_version_order(&self) -> bool {
        self.order == "-V"
    }

    /// `report` returns the line that names one difference of this case.
    fn report(&self, index: usize, locale: &str, kind: Kind, drift: &str) -> String {
        format!(
            "OF|{}|{index}|{locale}|order={}|args={:?}|stdin={}|files={:?}|marks={:?}|{}|{}",
            kind.name(),
            self.order,
            self.args,
            common::report_bytes(&self.stdin, self.clip),
            self.files
                .iter()
                .map(|(name, bytes)| (
                    String::from_utf8_lossy(name).into_owned(),
                    common::report_bytes(bytes, self.clip)
                ))
                .collect::<Vec<_>>(),
            self.marks,
            self.expect.name(),
            drift,
        )
    }

    /// `dump` keeps the case as it ran, in a folder of the temporary files that the report of
    /// the difference names.
    fn dump(
        &self,
        index: usize,
        seed: u64,
        locale: &'static str,
        drift: &Drift,
    ) -> std::path::PathBuf {
        common::dump("orders", index, seed, locale, &self.case(locale), drift)
    }
}

/// `draw` returns the case of index `index` of `seed`, a pure function of the two and of
/// `wide`, the run that draws the larger inputs.
fn draw(index: u64, seed: u64, wide: bool) -> Plan {
    let mut rng = Rng::new(seed ^ index.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let mut chunks: Vec<Vec<String>> = Vec::new();
    let mut marks: Vec<&'static str> = Vec::new();

    // The order of the whole line, and the pool of line pieces that order reads.
    let order = *pick(&mut rng, ORDERS);
    let general = order == "-g" || order == "--sort=general-numeric";
    let human = order == "-h" || order == "--sort=human-numeric";
    let month = order == "-M" || order == "--sort=month";
    let version = order == "-V" || order == "--sort=version";
    let numeric = order == "-n" || order == "--sort=numeric";
    let pool = if general {
        GENERAL
    } else if human {
        HUMAN
    } else if month {
        MONTH
    } else if version {
        VERSION
    } else if numeric {
        NUMERIC
    } else {
        TEXT
    };
    if !order.is_empty() {
        chunks.push(vec![order.to_string()]);
    }
    marks.push(order_word(order));

    // The filters and the modifiers. Both programs refuse `-d` and `-i` beside an order that
    // reads a number, so those two stand beside a version or beside no order at all, unless
    // the case draws the refusal itself.
    let filters_open = version || order.is_empty();
    let forces_a_refusal = chance(&mut rng, 4);
    let dictionary = forces_a_refusal || (filters_open && chance(&mut rng, 35));
    let ignore_case = chance(&mut rng, 35);
    let nonprinting = forces_a_refusal || (filters_open && chance(&mut rng, 20));
    let leading_blanks = chance(&mut rng, 25);
    let reverse = chance(&mut rng, 30);
    let stable = chance(&mut rng, 20);
    let unique = chance(&mut rng, 20);
    let zero_terminated = chance(&mut rng, 15);
    let mut refused = forces_a_refusal && !filters_open;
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
    if dictionary {
        marks.push("dictionary");
    }
    if ignore_case {
        marks.push("ignore-case");
    }
    if nonprinting {
        marks.push("nonprinting");
    }

    // The keys. A key of the whole line whose only ordering letters are `f` and `r` stands
    // where the reference may take its fast way over a whole line, which follows the global
    // `-r` and not the key. Those letters are dropped here, and the pair has its own test.
    let mut keys: Vec<String> = Vec::new();
    let mut key_version = false;
    if chance(&mut rng, 18) {
        for _ in 0..1 + usize::from(chance(&mut rng, 30)) {
            let letters = draw_key_letters(&mut rng);
            key_version |= letters.contains('V');
            let field = 1 + below(&mut rng, 4);
            keys.push(if chance(&mut rng, 50) {
                format!("{field},{field}{letters}")
            } else {
                format!("{field}{letters}")
            });
        }
        if ignore_case && keys.len() == 1 && reverse {
            let letters = key_letters(&keys[0]).to_string();
            if orders_the_line_by_case(&letters) {
                let keep = keys[0].len() - letters.len();
                keys[0].truncate(keep);
            }
        }
        if chance(&mut rng, 30) {
            chunks.push(vec![
                "-t".to_string(),
                pick(&mut rng, &[":", ",", "|", " "]).to_string(),
            ]);
        }
        for key in &keys {
            chunks.push(vec!["-k".to_string(), key.clone()]);
        }
        marks.push("keys");
    }
    let has_keys = !keys.is_empty();

    // A check reads the same compare as a sort and answers whether the input already stands
    // in the order, and `--debug` marks the part of every line the order read.
    let check = if chance(&mut rng, 12) {
        *pick(
            &mut rng,
            &[
                "-c",
                "-c",
                "-C",
                "--check=quiet",
                "--check=silent",
                "--check=diagnose-first",
            ],
        )
    } else {
        ""
    };
    if !check.is_empty() {
        chunks.push(vec![check.to_string()]);
        marks.push("check");
    }
    let debug = chance(&mut rng, 10);
    if debug {
        chunks.push(vec!["--debug".to_string()]);
        marks.push("debug");
    }

    // The input: the lines their order has to answer for, in one text.
    let size = match below(&mut rng, 10) {
        0 => Size::None,
        1 => Size::One,
        2..=5 => Size::Few,
        _ => Size::Many,
    };
    let long = chance(&mut rng, if wide { 12 } else { 8 });
    let ends = chance(&mut rng, 30);
    let lines = draw_lines(&mut rng, pool, size, long, wide);
    let text = join_lines(&lines, if zero_terminated { b'\0' } else { b'\n' }, !ends);
    marks.push(size.word());
    if size != Size::None && !ends {
        marks.push("no-last-newline");
    }
    if long && size != Size::None {
        marks.push("long-line");
    }

    // The operands: the standard input, or files that hold the text, whole or in parts.
    let mut files: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
    let mut operands: Vec<String> = Vec::new();
    let mut stdin = Vec::new();
    if chance(&mut rng, 40) {
        for number in 0..1 + usize::from(chance(&mut rng, 25)) {
            let part = split_text(&mut rng, &text, number);
            let name = if number == 0 {
                IN_NAME.to_string()
            } else {
                format!("od-{number}.txt")
            };
            files.push((name.as_bytes().to_vec(), part));
            operands.push(name);
        }
        marks.push("files");
    } else {
        stdin = text.clone();
        if chance(&mut rng, 10) {
            operands.push("-".to_string());
        }
        marks.push("stdin");
    }

    // The file of `-o`, the buffer of one run, and the count of threads the run asks for.
    // An empty input keeps its file of `-o` out of the draw: what stays in that file is a
    // point where `ssort` answers otherwise on purpose.
    if !text.is_empty() && chance(&mut rng, 15) {
        let flag = *pick(&mut rng, &["-o", "-o", "--output"]);
        chunks.push(vec![flag.to_string(), "od-out.txt".to_string()]);
        marks.push("output-file");
    }
    if chance(&mut rng, 12) {
        let size = *pick(&mut rng, &["512", "1K", "64K", "1M"]);
        chunks.push(vec!["-S".to_string(), size.to_string()]);
        marks.push("small-buffer");
    }
    let threads = if index.is_multiple_of(2) { "1" } else { "8" };
    chunks.push(vec!["--parallel".to_string(), threads.to_string()]);
    if chance(&mut rng, 4) {
        let wrong = *pick(&mut rng, &["-y", "--nope", "--sort=xyz", "--check=xyz"]);
        chunks.push(vec![wrong.to_string()]);
        refused = true;
        marks.push("wrong-option");
    }

    let args: Vec<String> = chunks.into_iter().flatten().chain(operands).collect();

    // The version order is not transitive, and the number a whole line begins with is not
    // the number a key reads, so those cases leave the order of the lines open. `--debug`
    // marks every line it writes, and a check asks its question of the order itself.
    let open = (version && (stable || unique)) || key_version || (numeric && has_keys);
    let expect = if open && !check.is_empty() {
        Expect::Verdict
    } else if open && debug {
        Expect::Marked
    } else if open {
        Expect::Loosened
    } else {
        Expect::Equal
    };

    let clip = (stdin.len() > CLIP_FROM || files.iter().any(|(_, part)| part.len() > CLIP_FROM))
        .then_some(CLIP_TO);

    Plan {
        args,
        files,
        stdin,
        expect,
        refused,
        clip,
        order,
        marks,
    }
}

/// `draw_key_letters` returns the ordering letters one drawn key carries.
fn draw_key_letters(rng: &mut Rng) -> String {
    let mut letters = String::new();
    if chance(rng, 60) {
        let count = 1 + usize::from(chance(rng, 25));
        for _ in 0..count {
            let letter = KEY_LETTERS[below(rng, KEY_LETTERS.len())] as char;
            if !letters.contains(letter) {
                letters.push(letter);
            }
        }
    }
    letters
}

/// `draw_lines` returns the lines of one input: `size` lines drawn out of `pool`, with
/// duplicates, blank lines and, where `long` asks for one, a line of the long count of
/// bytes of the run.
fn draw_lines(
    rng: &mut Rng,
    pool: &'static [&'static [u8]],
    size: Size,
    long: bool,
    wide: bool,
) -> Vec<Vec<u8>> {
    let count = match size {
        Size::None => 0,
        Size::One => 1,
        Size::Few => 2 + below(rng, 11),
        Size::Many => {
            if wide {
                MANY_LINES_WIDE
            } else {
                MANY_LINES
            }
        }
    };
    // A window of the pool keeps the lines of a large input inside a few groups of lines the
    // order calls equal, which is where a compare that is not transitive shows itself.
    let window = 1 + below(rng, pool.len());
    let first = below(rng, pool.len());
    let mut lines: Vec<Vec<u8>> = (0..count)
        .map(|_| {
            let parts = 1 + below(rng, 3);
            let mut line = Vec::new();
            for part in 0..parts {
                if part > 0 {
                    line.extend_from_slice(pick(rng, JOINS));
                }
                let source: &[&[u8]] = if chance(rng, 20) { JUNK } else { pool };
                line.extend_from_slice(source[(first + below(rng, window)) % source.len()]);
            }
            line
        })
        .collect();
    if long && !lines.is_empty() {
        let at = below(rng, lines.len());
        let bytes = if wide { LONG_LINE_WIDE } else { LONG_LINE };
        lines[at] = (0..bytes)
            .map(|_| LONG_ALPHABET[below(rng, LONG_ALPHABET.len())])
            .collect();
    }
    lines
}

/// `join_lines` ends every line with `terminator`, or leaves the last one unterminated when
/// `every` says that no line ends without one.
fn join_lines(lines: &[Vec<u8>], terminator: u8, every: bool) -> Vec<u8> {
    let mut text = Vec::new();
    for (number, line) in lines.iter().enumerate() {
        if number > 0 {
            text.push(terminator);
        }
        text.extend_from_slice(line);
    }
    if every && !text.is_empty() {
        text.push(terminator);
    }
    text
}

/// `split_text` returns the part of `text` one file of the case holds: the whole of it, or,
/// for a later file, the part behind a byte of the front half.
fn split_text(rng: &mut Rng, text: &[u8], number: usize) -> Vec<u8> {
    if text.is_empty() || number == 0 || !chance(rng, 40) {
        return text.to_vec();
    }
    let at = 1 + below(rng, text.len() / 2);
    text[at..].to_vec()
}

/// `order_word` returns the word a report names one drawn order by.
fn order_word(order: &str) -> &'static str {
    match order {
        "-g" | "--sort=general-numeric" => "general-numeric",
        "-h" | "--sort=human-numeric" => "human-numeric",
        "-M" | "--sort=month" => "month",
        "-V" | "--sort=version" => "version",
        "-n" | "--sort=numeric" => "numeric",
        _ => "plain",
    }
}

/// The two counts one locale of one run ended with.
#[derive(Clone, Copy, Default)]
struct Counts {
    hard: usize,
    soft: usize,
}

/// The differences one run collected.
#[derive(Default)]
struct Tally {
    kinds: BTreeMap<&'static str, usize>,
    /// The findings of each locale the run compared, so that every locale reports a count of
    /// its own.
    locales: BTreeMap<&'static str, Counts>,
    prints: Vec<String>,
    /// The wordings of the soft findings, with how often each one stands. Every soft finding
    /// is counted here, whatever [`MAX_SOFT_PRINT`] prints.
    soft_shapes: BTreeMap<String, usize>,
    /// The arguments of the first case of every soft wording, so that a wording still points
    /// at a command line when its own report was not printed.
    soft_first: BTreeMap<String, String>,
    hard: usize,
    soft: usize,
}

impl Tally {
    /// `count` records one reported case of `locale`: the kinds, the totals and the prints.
    /// The two sentences of one refusal stand in no total: both programs refused the same
    /// option, and only the sentence that names the program differs.
    fn count(&mut self, locale: &'static str, kind: &'static str, report: String) {
        *self.kinds.entry(kind).or_insert(0) += 1;
        if kind == "Refused" {
            return;
        }
        if kind == "WordsText" || kind == KNOWN_VERSION {
            self.soft += 1;
            self.locales.entry(locale).or_default().soft += 1;
            let shape = if kind == "WordsText" {
                words_shape(&report)
            } else {
                String::from(kind)
            };
            *self.soft_shapes.entry(shape.clone()).or_insert(0) += 1;
            self.soft_first
                .entry(shape)
                .or_insert_with(|| args_of(&report));
            if self.soft <= MAX_SOFT_PRINT {
                self.prints.push(report);
            }
        } else {
            self.hard += 1;
            self.locales.entry(locale).or_default().hard += 1;
            if self
                .prints
                .iter()
                .filter(|line| line.starts_with("OF|"))
                .count()
                < MAX_PRINT
            {
                self.prints.push(report);
            }
        }
    }
}

/// `compare_drawn` draws the command lines of `seed`, runs each on both programs in both
/// locales, prints what differs, and asks that no hard difference stands.
fn compare_drawn(test: &str, cases: usize, seed: u64, wide: bool) {
    let held: Vec<&'static str> = [LOCALE_C, LOCALE_UTF8]
        .into_iter()
        .filter(|name| *name == LOCALE_C || locale_ready(name))
        .collect();
    let skipped: Vec<&'static str> = [LOCALE_C, LOCALE_UTF8]
        .into_iter()
        .filter(|name| !held.contains(name))
        .collect();
    let workers = WORKERS.min(cases.max(1));
    let chunk = cases.div_ceil(workers);
    let parts: Vec<Vec<(&'static str, &'static str, String)>> = thread::scope(|scope| {
        let joins: Vec<_> = (0..workers)
            .map(|worker| {
                let from = (worker * chunk).min(cases);
                let to = (from + chunk).min(cases);
                let locales = held.clone();
                scope.spawn(move || {
                    (from..to)
                        .flat_map(|index| run_case(index, seed, wide, &locales))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        joins.into_iter().map(|join| join.join().unwrap()).collect()
    });
    let mut tally = Tally::default();
    for part in parts {
        for (locale, kind, line) in part {
            tally.count(locale, kind, line);
        }
    }
    println!("{test}: {cases} command lines in the locales {held:?}, seed {seed:#x}");
    if !skipped.is_empty() {
        println!("{test}: skipped {skipped:?}: the system holds no such locale");
    }
    for locale in &held {
        let counts = tally.locales.get(locale).copied().unwrap_or_default();
        println!(
            "{test}: {locale}: {} hard and {} soft differences",
            counts.hard, counts.soft
        );
    }
    println!(
        "{test}: total: {} hard and {} soft differences",
        tally.hard, tally.soft
    );
    for (kind, count) in &tally.kinds {
        println!("{test}: {count} differences of kind {kind}");
    }
    for line in &tally.prints {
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
        "{test}: {} soft findings on the words of a failure or on a stated difference are \
         accepted; see the OF lines above for the {} hard differences (the seed is \
         {seed:#x})",
        tally.soft, tally.hard
    );
}

/// `run_case` compares both programs on case `index` of `seed` in every locale of `locales`,
/// and returns one report per difference, each with the locale and the kind name it came from.
fn run_case(
    index: usize,
    seed: u64,
    wide: bool,
    locales: &[&'static str],
) -> Vec<(&'static str, &'static str, String)> {
    let plan = draw(index as u64, seed, wide);
    let mut found = Vec::new();
    for &locale in locales {
        if let Some(drift) = drift("orders", &plan.case(locale)) {
            // Two sentences of one refusal of an option make one accepted difference: both
            // programs refused the same value, and `clap` words each program on its own.
            let kind = match (plan.refused, drift.kind) {
                (true, Kind::WordsText) => Kind::Refused,
                (_, kind) => kind,
            };
            let folder = plan.dump(index, seed, locale, &drift);
            let report = format!("case {}|{}", folder.display(), drift.report);
            let line = plan.report(index, locale, kind, &report);
            let label = if kind == Kind::Bytes {
                known_of(&plan, locale).unwrap_or_else(|| kind.name())
            } else {
                kind.name()
            };
            found.push((locale, label, line));
        }
    }
    found
}

/// `known_of` returns the name of the difference the README states that accounts for a
/// difference of the answer bytes of `plan`, run in `locale`. A stated difference is held
/// against the case it names and no further: the case is run again with the part that
/// difference reaches taken away, and only a difference that stays is a defect of `ssort`.
fn known_of(plan: &Plan, locale: &'static str) -> Option<&'static str> {
    if plan.expect != Expect::Equal {
        return None;
    }
    if plan.stands_in_version_order() {
        // The version order is not a total order, so which of three lines that stand no
        // order to one another comes first depends on the walk the sort makes. The same
        // lines have to be there, and the stable sort of both programs has to agree.
        let loose = Plan {
            expect: Expect::Loosened,
            ..plan.clone()
        };
        return drift("orders", &loose.case(locale))
            .is_none()
            .then_some(KNOWN_VERSION);
    }
    None
}

#[test]
fn the_ordering_modes_answer_like_uusort_on_drawn_inputs_in_both_locales() {
    compare_drawn("orders", CASES, SEED, false);
}

#[test]
#[ignore]
fn many_drawn_ordering_modes_answer_like_uusort_in_both_locales() {
    compare_drawn("orders-wide", WIDE, SEED, true);
}

/// 2 to the 400, the exact decimal that stands beside the rounded `0x1p400`.
const TWO_TO_400: &str = concat!(
    "258224987808690858965591917200301187432970579282922",
    "351283065935654064762201684119462964535328013783143",
    "5903171972747493376",
);

/// 2 to the 332, the last power of two the reference reads whole: the number has 100
/// digits, which is the precision its crates keep.
const TWO_TO_332: &str = concat!(
    "874900289913204769749000890847048546141267772357284",
    "9745703082425639811996797503692894052708092215296",
);

/// 2 to the 333, the first power of two the reference rounds.
const TWO_TO_333: &str = concat!(
    "174980057982640953949800178169409709228253554471456",
    "99491406164851279623993595007385788105416184430592",
);

/// 2 to the 334, one digit beyond the precision the crates keep.
const TWO_TO_334: &str = concat!(
    "349960115965281907899600356338819418456507108942913",
    "98982812329702559247987190014771576210832368861184",
);

/// The groups of far `-g` values one case reads. Every group holds lines on both sides of
/// one, of both bases, and a plain number or two, so that a far value is always read
/// against a near one. A hexadecimal float and a decimal one of the same decade stand in one
/// group, because the reading of a hexadecimal number passes through the crates of the
/// reference and the reading of a decimal one does not. Two spellings of one value stand
/// together as well: the reference rounds each factor of a hexadecimal number on its own, so
/// `0x1p40000` and `0x2p39999` can be apart.
const FAR_GENERAL: &[&[&str]] = &[
    // The rounded `0x1p400` stands below the exact 2 to the 400 it is read against.
    &["0x1p400", TWO_TO_400, "0", "1", "-1"],
    // Of two hexadecimal floats the further one stands further from zero, and both stand
    // below the infinity the line spells.
    &["0x1p40000", "0x1p200000", "inf", "0", "1", "-1"],
    // Two spellings of one value, each factor of which the reference rounds on its own.
    &["0x1p40000", "0x2p39999", "0x1.8p39999", "0", "1", "-1"],
    &[
        "0x1p30000",
        "0x1p40000",
        "-0x1p40000",
        "0x1.8p40000",
        "0",
        "1",
        "-1",
    ],
    &[
        "0x1p-40000",
        "0x1p-30000",
        "-0x1p-40000",
        "0x1.8p-40000",
        "0",
        "1",
        "-1",
    ],
    // The bits behind the first significant bit decide between these.
    &[
        "0x1.0000000000000001p16385",
        "0x1p16385",
        "0x1.0000000000000002p16385",
        "0x1.fffffffffffffp16385",
        "0x1.8p16385",
        "-0x1.8p16385",
    ],
    &[
        "0x1.0000000000000001p-16385",
        "0x1p-16385",
        "0x1.0000000000000002p-16385",
        "0x1.8p-16385",
        "0",
        "1",
    ],
    &[
        "0x1.00000000000000000001p200000",
        "0x1.00000000000000000002p200000",
        "-0x1.00000000000000000001p200000",
        "0x1p200000",
        "0",
    ],
    // The whole numbers of the digits of a decimal number decide between these.
    &[
        "1e4931",
        "1e4932",
        "1e4933",
        "-1e4932",
        "9.9e4932",
        "1.7976931348623157e4931",
        "0",
        "1",
    ],
    &[
        "1e-4931",
        "1e-4932",
        "1e-4933",
        "-1e-4932",
        "9.9e-4932",
        "0.000001e4926",
        "0",
        "1",
    ],
    // A hexadecimal and a decimal number of one decade, on both sides of one.
    &["0x1p1000000", "1e301030", "1e301031", "0", "1", "-0"],
    &[
        "-0x1p1000000",
        "-1e301030",
        "0x1p-1000000",
        "1e-301030",
        "0",
        "inf",
        "-inf",
        "nan",
    ],
    &[
        "1.23456789012345678901e301030",
        "1.23456789012345678902e301030",
        "1e301030",
        "9e301029",
        "0",
    ],
    &[
        "1.23456789012345678901e-301030",
        "1.23456789012345678902e-301030",
        "1e-301030",
        "9e-301031",
        "0",
    ],
    // The two sides of the count of digits the crates keep.
    &[
        "0x1p165",
        "46768052394588893382517914646921056628989841375232",
        "0x1p166",
        "93536104789177786765035829293842113257979682750464",
        "0x1p167",
        "187072209578355573530071658587684226515959365500928",
        "0",
        "1",
    ],
    &[
        "0x1p332", TWO_TO_332, "0x1p333", TWO_TO_333, "0x1p334", TWO_TO_334, "0", "-1",
    ],
    &[
        "0x1p-110",
        "77037197775489434122239117703397092741524065928615527809597551822662353515625e-110",
        "0x1p-111",
        "385185988877447170611195588516985463707620329643077639047987759113311767578125e-111",
        "0",
        "1",
    ],
    &[
        "0x1p-144",
        "448415508583941462695593466652773162009683821400485046962261850844733146459475\
39247572422027587890625e-144",
        "0x1p-145",
        "224207754291970731347796733326386581004841910700242523481130925422366573229737\
696237862110137939453125e-145",
        "0",
        "1",
    ],
    &[
        "0x1p16383",
        "0x1p16384",
        "0x1p16385",
        "0x1p-16383",
        "0x1p-16384",
        "0x1p-16385",
        "1",
        "-1",
    ],
    &[
        "1e4930", "1e4931", "1e4932", "1e-4930", "1e-4931", "1e-4932", "0x1p1", "0",
    ],
    // The bounds of the reference itself: a decimal exponent beyond an `i32` answers as an
    // infinity or as a zero.
    &[
        "1e2147483647",
        "1e2147483648",
        "1e-2147483647",
        "1e-2147483648",
        "0x1p1",
        "0",
    ],
];

/// The group of the two `i64` bounds of a hexadecimal exponent, kept apart from
/// [`FAR_GENERAL`] by the profile its own run needs. See
/// [`the_extreme_exponents_of_g_answer_like_uusort_in_the_release_profile`].
const FAR_GENERAL_EXPONENT_BOUNDS: &[&str] = &[
    "0x1p9223372036854775807",
    "0x1p9223372036854775808",
    "0x1p-9223372036854775808",
    "0x1p-9223372036854775809",
    "1",
    "-1",
    "0",
];

/// `far_general_groups` returns the groups one case of the far `-g` values reads: every
/// group of [`FAR_GENERAL`], the run of points whose last digit the rounding of a fraction
/// still keeps or drops, and one hexadecimal integer of 5000 digits.
fn far_general_groups() -> Vec<Vec<String>> {
    let mut groups: Vec<Vec<String>> = FAR_GENERAL
        .iter()
        .map(|group| group.iter().map(|line| (*line).to_string()).collect())
        .collect();
    // Eighty-one zeros keep the last `1` of the fraction apart from `0x1`; eighty-two let
    // the rounding of the reference drop it, and every count behind them does the same.
    for zeros in 80..=86 {
        groups.push(vec![
            format!("0x1.{}1", "0".repeat(zeros)),
            "0x1".to_string(),
            "1".to_string(),
            "0".to_string(),
        ]);
    }
    // Sixteen to the 5000 without its last unit, between the two decimal numbers of its own
    // count of digits that stand closest to it.
    groups.push(vec![
        format!("0x{}", "f".repeat(5_000)),
        format!("3{}", "0".repeat(6_020)),
        format!("4{}", "0".repeat(6_020)),
        "1".to_string(),
        "0".to_string(),
        "-1".to_string(),
    ]);
    groups
}

/// `compare_far_group` compares both programs on the lines of `group` under each of the four
/// command lines of a far `-g` case, in both locales.
fn compare_far_group(group: &[String]) {
    for flags in [
        vec!["-g".to_string()],
        vec!["-g".to_string(), "-r".to_string()],
        vec!["-g".to_string(), "-u".to_string()],
        vec!["-g".to_string(), "-s".to_string(), "-r".to_string()],
    ] {
        for locale in [LOCALE_C, LOCALE_UTF8] {
            if locale != LOCALE_C && !locale_ready(locale) {
                continue;
            }
            let plan = Plan {
                args: flags.clone(),
                files: Vec::new(),
                stdin: group.join("\n").into_bytes(),
                expect: Expect::Equal,
                refused: false,
                clip: None,
                order: "-g",
                marks: Vec::new(),
            };
            if let Some(drift) = drift("orders", &plan.case(locale)) {
                panic!("{locale} of {}: {}", flags.join(" "), drift.report);
            }
        }
    }
}

/// `the_far_values_of_g_answer_like_uusort_in_both_locales` compares both programs on every
/// group of [`far_general_groups`], under `-g`, `-g -r`, `-g -u` and `-g -s -r`, in both
/// locales. The four command lines take the lines that one value names apart again: `-u`
/// keeps the first of each run of them, and `-r` walks the comparisons backwards.
#[test]
fn the_far_values_of_g_answer_like_uusort_in_both_locales() {
    for group in far_general_groups() {
        compare_far_group(&group);
    }
}

/// `the_extreme_exponents_of_g_answer_like_uusort_in_the_release_profile` compares both
/// programs on [`FAR_GENERAL_EXPONENT_BOUNDS`], the two `i64` bounds of a hexadecimal
/// exponent, under the four command lines and in both locales of a far `-g` case.
///
/// The ordinary run of `cargo test` leaves the case out because it needs the release
/// profile, the one the reference binary is built in. `BigDecimal::powi` of the crate the
/// reference reads a hexadecimal number with builds 2 to the exponent by squaring, adding
/// the scale of every product as it goes, and an exponent of minus 2 to the 63 takes that
/// sum past an `i64`. A release build wraps the sum and answers as the reference does; a
/// debug build stops on it before either program can answer.
#[test]
#[ignore = "needs the release profile, the one the reference binary is built in"]
fn the_extreme_exponents_of_g_answer_like_uusort_in_the_release_profile() {
    compare_far_group(
        &FAR_GENERAL_EXPONENT_BOUNDS
            .iter()
            .map(|line| (*line).to_string())
            .collect::<Vec<_>>(),
    );
}

#[test]
fn the_order_draw_reaches_every_order_line_size_and_filter_it_draws() {
    // The draw runs without a program here, so the test asks only that no part of the list
    // below is out of reach of the generator. A pool no draw ever reaches would quiet every
    // case of one order without a word about it.
    const COUNT: usize = 4_000;
    let mut reached: BTreeMap<&'static str, usize> = BTreeMap::new();
    for index in 0..COUNT as u64 {
        let plan = draw(index, SEED, true);
        for mark in &plan.marks {
            *reached.entry(mark).or_insert(0) += 1;
        }
        if plan.refused {
            *reached.entry("refused").or_insert(0) += 1;
        }
    }
    let wanted = [
        "general-numeric",
        "human-numeric",
        "month",
        "version",
        "numeric",
        "plain",
        "none",
        "one",
        "few",
        "many",
        "dictionary",
        "ignore-case",
        "nonprinting",
        "keys",
        "check",
        "debug",
        "no-last-newline",
        "long-line",
        "output-file",
        "small-buffer",
        "files",
        "stdin",
        "wrong-option",
        "refused",
    ];
    for word in wanted {
        assert!(
            reached.get(word).is_some_and(|count| *count > 0),
            "the draw of {COUNT} cases never reaches {word}: {reached:?}"
        );
    }
}
