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

use sortnet_testkit::Rng;

#[allow(dead_code, unreachable_pub)]
mod common;

use common::{
    Case, Drift, Expect, Kind, LOCALE_C, LOCALE_UTF8,
    draw::{below, case_rng, chance, pick},
    drift, key_letters, locale_ready, orders_the_line_by_case,
    report::{Budget, Report, Tally, Verdict, on_workers},
    words_shape,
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

/// The name of the finding of a case whose only difference is the way a sort walks the order of
/// a `-n` of the whole line under a locale whose decimal separator is a comma, which is not a
/// total order either.
const KNOWN_WHOLE_LINE_WEIGHT: &str = "known-whole-line-weight-order-is-not-a-total-order";

/// The locale a case of a weighed `-n` runs in beside the locales of [`common::held_locales`].
/// Its decimal separator is a comma and its group separator a `.`, the one pair of bytes that
/// lets the weight of the whole line answer a pair before the number of the line does.
const LOCALE_COMMA: &str = "de_DE.UTF-8";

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

    /// `weighs_the_whole_line` tells whether the case asks for the order of `-n` of the whole
    /// line, the order whose reference keeps the number of the C language of every line beside
    /// the line itself and answers a pair of two weighed lines before any key, any number of
    /// the line and any byte of the line. A `-k` of such a run keeps the weight, so the case
    /// counts here too; a `-n` that stands only in a key of `-k` does not.
    fn weighs_the_whole_line(&self) -> bool {
        self.order == "-n"
            || self.order == "--sort=numeric"
            || self
                .args
                .iter()
                .any(|word| word == "-n" || word == "--sort=numeric")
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
    let mut rng = case_rng(seed, index);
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
    // A text of the order of `-V` often comes out of the circle pools instead of the pool
    // above, because the pairs that a compare with no key answers for a text of circles decide
    // where the lines of that text stand.
    let circles = version && !long && size != Size::None && chance(&mut rng, 3);
    let lines = if circles {
        marks.push("version-circle");
        let count = count_of(&mut rng, size, wide);
        draw_version_circles(&mut rng, count)
    } else {
        draw_lines(&mut rng, pool, size, long, wide)
    };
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
    // The bytes that one buffer of `-S` holds. Without `-S` the reference reads with a buffer
    // of at least 8 MiB (`ext_sort/threaded.rs:120` of the reference), which is more than any
    // text of the draw holds.
    let mut buffer: Option<usize> = None;
    if chance(&mut rng, 12) {
        let (size, bytes) = *pick(
            &mut rng,
            &[
                ("512", 512usize),
                ("1K", 1024),
                ("64K", 64 * 1024),
                ("1M", 1024 * 1024),
            ],
        );
        chunks.push(vec!["-S".to_string(), size.to_string()]);
        marks.push("small-buffer");
        buffer = Some(bytes);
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

    // The bytes that the run reads: the whole of a standard input text, or the parts that the
    // files of the case hold, which a split may have cut off the front of.
    let bytes_read: usize = if files.is_empty() {
        text.len()
    } else {
        files.iter().map(|(_, part)| part.len()).sum()
    };

    // The order of `-V` is not transitive, so where a sort leaves a line depends on the pairs
    // that the sort asks. `ssort` asks the pairs of the reference for such an order, both the
    // pairs of the unstable sort and the pairs of the stable merge sort of the reference, so a
    // case of `-V` is compared in full while one buffer holds the text of the case. A case whose
    // text stands in more than one buffer of `-S` stays open: the reference sorts one buffer at
    // a time and merges the sorted buffers, and `ssort` sorts the whole text at once. A run that
    // weighs the whole line of `-n` keeps the sort of `sortnet_strsort`, and the number that a
    // whole line begins with is not the number that a key reads, so the cases of such a run
    // leave the order of the lines open too. `--debug` marks every line that the run writes,
    // and a check of `-c` or `-C` asks the open order whether the input stands in order.
    let asks_a_walk = (version && !has_keys) || (key_version && !numeric);
    let one_buffer = buffer.is_none_or(|bytes| bytes_read <= bytes);
    let open = (asks_a_walk && !one_buffer) || (numeric && has_keys);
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
    let count = count_of(rng, size, wide);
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

/// The tails that put a circle into the order of `-V`: the file endings that `-V` cuts off the
/// end of a line, and the tildes that `-V` puts below every other byte. Two lines that differ
/// only by one of the tails below answer one way as a pair and another way beside a third
/// line, so no place of three such lines follows from the pairs among the three.
const CIRCLE_TAILS: &[&[u8]] = &[
    b"", b"~", b"~~", b".~~", b".tar", b".gz", b".txt", b".0", b".00", b".0~",
];

/// The digits of a circle line. No two of the digits below answer equal under `-V` once the
/// leading zeros are gone, and the leading zeros of some lines make two lines that `-V` calls
/// equal stand apart by bytes, which is what opens a circle.
const CIRCLE_NUMBERS: &[&[u8]] = &[
    b"1", b"01", b"2", b"10", b"010", b"0010", b"20", b"100", b"0100", b"001", b"11", b"011", b"3",
    b"0003",
];

/// `draw_version_circles` returns `count` lines that hold circles of the version order: leading
/// blanks, an optional dot, leading zeros, digits, an optional dot with more digits, and one
/// tail of [`CIRCLE_TAILS`]. The two pools are small on purpose, so many lines of one text
/// answer equal under `-V` while their bytes stand apart, which is where a compare that is not
/// transitive shows itself.
fn draw_version_circles(rng: &mut Rng, count: usize) -> Vec<Vec<u8>> {
    (0..count)
        .map(|_| {
            let mut line = vec![b' '; below(rng, 4)];
            if chance(rng, 2) {
                line.push(b'.');
            }
            line.resize(line.len() + below(rng, 4), b'0');
            line.extend_from_slice(pick(rng, CIRCLE_NUMBERS));
            if chance(rng, 2) {
                line.push(b'.');
                line.extend_from_slice(pick(rng, CIRCLE_NUMBERS));
            }
            line.extend_from_slice(pick(rng, CIRCLE_TAILS));
            if chance(rng, 4) {
                line.extend_from_slice(pick(rng, CIRCLE_TAILS));
            }
            line
        })
        .collect()
}

/// `count_of` returns the count of lines that `size` names for one input of a `wide` run.
fn count_of(rng: &mut Rng, size: Size, wide: bool) -> usize {
    match size {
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
    }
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

/// The count of reports one run prints of each way a difference counts.
const BUDGET: Budget = Budget {
    hard: MAX_PRINT,
    soft: MAX_SOFT_PRINT,
    known: 0,
};

/// `compare_drawn` draws the command lines of `seed`, runs each on both programs in both
/// locales, prints what differs, and asks that no hard difference stands.
fn compare_drawn(test: &str, cases: usize, seed: u64, wide: bool) {
    let (held, skipped) = common::held_locales();
    let found = on_workers(cases, WORKERS, |index| run_case(index, seed, wide, &held));
    let mut tally = Tally::new(BUDGET);
    for finding in found {
        tally.count(finding);
    }
    println!("{test}: {cases} command lines in the locales {held:?}, seed {seed:#x}");
    if common::locale_ready(LOCALE_COMMA) {
        println!(
            "{test}: a case that weighs the whole line of `-n` runs in {LOCALE_COMMA} too, where \
             the two bytes of a number differ from the bytes of a number of the C language"
        );
    }
    if !skipped.is_empty() {
        println!("{test}: skipped {skipped:?}: the system holds no such locale");
    }
    tally.print_locales(test, &held);
    println!(
        "{test}: total: {} hard and {} soft differences",
        tally.hard(),
        tally.soft()
    );
    tally.print_kinds(test);
    tally.print_reports();
    tally.print_soft_shapes(test, "wording");
    assert_eq!(
        tally.hard(),
        0,
        "{test}: {} soft findings on the words of a failure or on a stated difference are \
         accepted; see the OF lines above for the {} hard differences (the seed is \
         {seed:#x})",
        tally.soft(),
        tally.hard()
    );
}

/// `run_case` compares both programs on case `index` of `seed` in every locale of `locales`,
/// and returns one report per difference, each with the locale and the kind name it came from.
fn run_case(index: usize, seed: u64, wide: bool, locales: &[&'static str]) -> Vec<Report> {
    let plan = draw(index as u64, seed, wide);
    let mut locales: Vec<&'static str> = locales.to_vec();
    // A weighed `-n` runs in the comma locale too: under C and under en_US.UTF-8 the two bytes
    // of a number are the bytes of a number of the C language, so the weight of the whole line
    // and the number of the line answer every pair alike and no case can tell them apart.
    if plan.weighs_the_whole_line() && common::locale_ready(LOCALE_COMMA) {
        locales.push(LOCALE_COMMA);
    }
    let mut found = Vec::new();
    for &locale in &locales {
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
            let soft = kind == Kind::WordsText || label == KNOWN_WHOLE_LINE_WEIGHT;
            found.push(Report {
                locale,
                kind: label,
                verdict: if kind == Kind::Refused {
                    Verdict::Accepted
                } else if soft {
                    Verdict::Soft
                } else {
                    Verdict::Hard
                },
                shape: soft.then(|| {
                    if kind == Kind::WordsText {
                        words_shape(&line)
                    } else {
                        label.to_string()
                    }
                }),
                note: None,
                line,
            });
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
    if plan.weighs_the_whole_line() && locale == LOCALE_COMMA && reads_two_numbers(plan) {
        // The weight of the whole line reads a number of the C language, where the number of
        // the line reads the two bytes of the locale. The two readings answer one order for a
        // pair of lines and no order for a file: the four lines `1e3`, `10`, `1K` and `2` stand
        // in four different orders behind four first lines of the reference's own answer. Which
        // way a pair of two weighed lines went therefore depends on the walk of the sort, as
        // for `-V`, so the lines and the status are held and the order of the lines is not. The
        // marking of `--debug` stands under every line, so the pairs of line and marking are held
        // as a set instead of the lines alone.
        let loose = Plan {
            expect: if plan.marks.contains(&"debug") {
                Expect::Marked
            } else {
                Expect::Loosened
            },
            ..plan.clone()
        };
        return drift("orders", &loose.case(locale))
            .is_none()
            .then_some(KNOWN_WHOLE_LINE_WEIGHT);
    }
    None
}

/// `reads_two_numbers` tells whether the bytes a case reads hold both a `,` and a `.`, the
/// pair of bytes that lets the weight of the whole line and the number of the line name two
/// different numbers for one line. A case that reads only one of the two bytes answers every
/// pair with one reading, and a difference of the order of such a case is no walk of a free
/// order but a defect of the compare.
fn reads_two_numbers(plan: &Plan) -> bool {
    let bytes: Vec<&[u8]> = std::iter::once(plan.stdin.as_slice())
        .chain(plan.files.iter().map(|(_, content)| content.as_slice()))
        .collect();
    bytes.iter().any(|one| one.contains(&b',')) && bytes.iter().any(|one| one.contains(&b'.'))
}

/// `drawn_orders` expands the test that draws the ordering modes of one seed, so that the name of
/// the test, the name the report prints, and the count, seed and shape of the run stand in one
/// place. The report of the wide run names itself apart from the test, because the two runs print
/// a line of their own per kind.
macro_rules! drawn_orders {
    ( $(#[$attribute:meta])* $name:ident, $tag:expr, $cases:expr, $seed:expr, $wide:expr ) => {
        #[test]
        $(#[$attribute])*
        fn $name() {
            compare_drawn($tag, $cases, $seed, $wide);
        }
    };
}

drawn_orders!(
    the_ordering_modes_answer_like_uusort_on_drawn_inputs_in_both_locales,
    "orders",
    CASES,
    SEED,
    false
);
drawn_orders!(
    #[ignore]
    many_drawn_ordering_modes_answer_like_uusort_in_both_locales,
    "orders-wide",
    WIDE,
    SEED,
    true
);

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

/// The lines of the number table of the comma locale, one entry per input file: the lines that
/// hold a `.` of the C language, the lines that hold a `,`, the lines whose two readings answer
/// equal, the lines of every shape a number of either locale takes, and the lines that hold the
/// group separator of `de_DE.UTF-8` in every place a line can hold a byte.
const NUMBER_TABLE_LINES: &[&[&str]] = &[
    &["1.5", "1.25"],
    &["1,5", "1,25"],
    &["1.5", "1.50", "1,5", "1,50", "1,"],
    &[
        "1,5", "1.5", "1,25", "1.25", "2", "1", "1.000", "1.000,5", "1,000.5", "-3,5", "-3.5",
        "0,5", ".5", ",5", "1e3", "1,5e1", "10", "1K", "1,5K", "1.5K",
    ],
    &[
        "1.000",
        "1.000.000",
        "10.00",
        "1..5",
        ".",
        "1.",
        "1",
        "10",
        "1,000",
        "1,000,000",
        "10,00",
        "1,,5",
        ",",
        "1,",
        "0.5",
        "0,5",
        ".5",
        ",5",
        "1.2.3",
        "1,2,3",
        "-1.5",
        "-1,5",
    ],
];

/// The command lines of the number table, each of which every input file is read under.
const NUMBER_TABLE_ARGS: &[&[&str]] = &[
    &["-n"],
    &["-n", "-u"],
    &["-n", "-s"],
    &["-n", "-r"],
    &["-g"],
    &["-h"],
    &["-k1,1n"],
    &["-n", "-c"],
    &["-n", "-b"],
    &["-n", "-f"],
    &["-n", "-z"],
    &["-n", "-k1,1"],
    &["-n", "-t,", "-k2,2"],
    &["--sort=numeric"],
    &["-n", "-m"],
];

/// The locale settings of the number table, as the pair of the names both programs read: the
/// name of `LC_ALL`, empty where the variable stands removed, and the name of `LC_NUMERIC`,
/// empty where that variable stands removed too. A `LC_ALL` of no byte at all answers the C
/// locale, so the removed name is what lets `LC_NUMERIC` alone name a comma.
const NUMBER_TABLE_SETTINGS: &[(&str, &str)] = &[
    ("C", ""),
    ("de_DE.UTF-8", ""),
    ("", "de_DE.UTF-8"),
    ("en_US.UTF-8", ""),
    ("fr_FR.UTF-8", ""),
    ("C", "de_DE.UTF-8"),
];

/// `names_a_number_of_one_locale` tells whether the command line asks for the number of the
/// line as `-n` names it, the order whose reference weighs a whole line before any key, any
/// number of the line and any byte of the line.
fn names_a_number_of_one_locale(args: &[&str]) -> bool {
    args.iter()
        .any(|word| *word == "-n" || *word == "--sort=numeric")
}

/// `number_table_case` returns the run of one row of the table: `args` over the lines of
/// `lines`, read under `setting`. The `-m` of a merge row reads the two halves of the lines as
/// two files, which are the shape a merge is asked about; the rows of every other command line
/// read the lines on standard input.
fn number_table_case(
    args: &[&'static str],
    lines: &[&str],
    setting: &(&str, &str),
) -> (Case, bool) {
    let (lc_all, lc_numeric) = setting;
    let weighed = names_a_number_of_one_locale(args);
    let mut case = if args.contains(&"-m") {
        let middle = lines.len() / 2;
        Case::line(&["-n", "-m", "left", "right"])
            .file(
                b"left",
                format!("{}\n", lines[..middle].join("\n")).as_bytes(),
            )
            .file(
                b"right",
                format!("{}\n", lines[middle..].join("\n")).as_bytes(),
            )
    } else {
        Case::bytes(args, format!("{}\n", lines.join("\n")).as_bytes())
    };
    if lc_all.is_empty() {
        case = case.unset("LC_ALL");
    } else {
        case = case.var("LC_ALL", lc_all);
    }
    if !lc_numeric.is_empty() {
        case = case.var("LC_NUMERIC", lc_numeric);
    }
    (case.expect(Expect::Equal), weighed)
}

/// `every_row_of_the_comma_locale_number_table_answers_the_reference_in_bytes_or_in_the_same_lines`
/// compares both programs on every row of the number table: each input file of
/// [`NUMBER_TABLE_LINES`] under each command line of [`NUMBER_TABLE_ARGS`] and each setting of
/// [`NUMBER_TABLE_SETTINGS`], the status, the bytes and the words compared byte for byte.
///
/// A row of the `-n` of a comma locale whose lines the order of the reference cannot walk in one
/// order is the one part that is not held to the bytes: the reference answers the same lines in
/// an order of the walk of the own sort, four orders for the four lines `1e3`, `10`, `1K` and
/// `2` of the C locale under `-n -t, -k2,2`, so such a row is held to the lines it names and to
/// the status. Every other row answers in bytes.
#[test]
fn every_row_of_the_comma_locale_number_table_answers_the_reference_in_bytes_or_in_the_same_lines()
{
    let mut rows = 0;
    let mut walked = 0;
    for lines in NUMBER_TABLE_LINES {
        for args in NUMBER_TABLE_ARGS {
            for setting in NUMBER_TABLE_SETTINGS {
                let (case, weighed) = number_table_case(args, lines, setting);
                rows += 1;
                let Some(found) = drift("orders", &case) else {
                    continue;
                };
                let (loosened, _) = number_table_case(args, lines, setting);
                if weighed && drift("orders", &loosened.expect(Expect::Loosened)).is_none() {
                    walked += 1;
                    continue;
                }
                panic!(
                    "row {:?} of {:?} under LC_ALL={:?} LC_NUMERIC={:?}: {}",
                    lines, args, setting.0, setting.1, found.report
                );
            }
        }
    }
    println!(
        "orders: {rows} rows of the comma locale number table, {walked} answered in the \
              lines of an order of the own walk"
    );
    assert_eq!(rows, 450);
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
        "version-circle",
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

/// Three lines that the order of `-V` gives no place among: the two programs agree on every
/// pair of the three lines, and the walk of the comparisons decides where each line stands.
const CIRCLE_LINES: &[&str] = &[" .001", "  .01", "  .001.~~"];

/// Five lines for a `-V` key among the keys of `-k`, two of which hold equal bytes.
const VERSION_KEY_LINES: &[&str] = &["v1.2", "v1.10", "v0.9", "v1.10", "v2"];

/// The command lines of `-V` on whole lines that [`CIRCLE_LINES`] is compared under. The last
/// four command lines ask the stable merge sort of the reference, the sort that runs with `-s`
/// or with `-u`, where the order of `-V` answers no order for a pair of the three lines and the
/// walk of the comparisons decides where each line stands.
const WHOLE_LINE_WALKS: &[&[&str]] = &[
    &["-V"],
    &["-V", "-b"],
    &["-V", "-r"],
    &["-V", "-b", "-r"],
    &["-V", "-b", "-s"],
    &["-V", "-b", "-u"],
    &["-V", "-b", "-s", "-r"],
    &["-V", "-b", "-u", "-r"],
];

/// The command lines of a `-V` key among the keys of [`VERSION_KEY_LINES`] that the case
/// compares under. The last six ask the stable merge sort of the reference: with `-s` or with
/// `-u`, no key orders the two lines that hold equal bytes, so the walk of the comparisons
/// decides which of the two lines the run keeps.
const VERSION_KEY_WALKS: &[&[&str]] = &[
    &["-b", "-k", "1,1V"],
    &["-b", "-k", "1,1V", "-r"],
    &["-b", "-k", "1,1V", "-s"],
    &["-b", "-k", "1,1V", "-u"],
    &["-b", "-k", "1,1V", "-s", "-r"],
    &["-b", "-k", "1,1V", "-u", "-r"],
    &["-k", "1,1V"],
    &["-k", "1,1V", "-s"],
    &["-k", "1,1V", "-u"],
    &["-k", "1,1V", "-s", "-r"],
    &["-k", "1,1V", "-u", "-r"],
];

/// `compare_circles` compares both programs on the bytes of `lines` under each command line of
/// `walks`, in both locales, byte for byte. No difference is allowed here: the reference gives
/// one answer for every case, so `ssort` owes the bytes of the reference.
fn compare_circles(lines: &[&str], walks: &[&[&str]], order: &'static str, marks: &[&'static str]) {
    let stdin = lines.join("\n").into_bytes();
    for flags in walks {
        for locale in [LOCALE_C, LOCALE_UTF8] {
            if locale != LOCALE_C && !locale_ready(locale) {
                continue;
            }
            let plan = Plan {
                args: flags.iter().map(|word| (*word).to_string()).collect(),
                files: Vec::new(),
                stdin: stdin.clone(),
                expect: Expect::Equal,
                refused: false,
                clip: None,
                order,
                marks: marks.to_vec(),
            };
            if let Some(drift) = drift("orders", &plan.case(locale)) {
                panic!("{locale} of {}: {}", flags.join(" "), drift.report);
            }
        }
    }
}

/// `the_walk_of_the_version_order_writes_the_bytes_of_the_reference_on_two_short_texts` compares
/// both programs on [`CIRCLE_LINES`] and on [`VERSION_KEY_LINES`], under every command line of
/// [`WHOLE_LINE_WALKS`] and of [`VERSION_KEY_WALKS`], in both locales.
#[test]
fn the_walk_of_the_version_order_writes_the_bytes_of_the_reference_on_two_short_texts() {
    compare_circles(CIRCLE_LINES, WHOLE_LINE_WALKS, "-V", &["version-circle"]);
    compare_circles(
        VERSION_KEY_LINES,
        VERSION_KEY_WALKS,
        "",
        &["keys", "version-circle"],
    );
}

/// The command line of the unstable sort of the reference that a drawn text of circles is
/// compared under.
const UNSTABLE_WALK: &[&str] = &["-V", "-b"];

/// The command lines of the stable merge sort of the reference that a drawn text of circles is
/// compared under: each of `-s` and `-u`, each with `-r` and without `-r`.
const STABLE_WALKS: &[&[&str]] = &[
    &["-V", "-b", "-s"],
    &["-V", "-b", "-u"],
    &["-V", "-b", "-s", "-r"],
    &["-V", "-b", "-u", "-r"],
];

/// The counts of lines of a drawn text that stand on both sides of every constant of the stable
/// merge sort of the reference: 10 is the shortest batch the merge sort accepts for one streak,
/// 20 ends the insertion sort of a short slice, 2000 is the width of one chunk, and 5000 is the
/// count of items below which a merge of two runs walks the two sides one item at a time.
const MERGE_SORT_COUNTS: &[usize] = &[
    9, 10, 11, 19, 20, 21, 1_999, 2_000, 2_001, 4_999, 5_000, 5_001,
];

/// `drawn_circle_plan` returns the byte-for-byte case of the command line `flags` over `count`
/// lines of circles, drawn from `seed`.
fn drawn_circle_plan(seed: u64, count: usize, flags: &[&str]) -> Plan {
    let mut rng = case_rng(seed, count as u64);
    let drawn = draw_version_circles(&mut rng, count);
    Plan {
        args: flags.iter().map(|word| (*word).to_string()).collect(),
        files: Vec::new(),
        stdin: join_lines(&drawn, b'\n', true),
        expect: Expect::Equal,
        refused: false,
        clip: None,
        order: "-V",
        marks: vec!["version-circle"],
    }
}

/// `the_walk_of_the_version_order_writes_the_bytes_of_the_reference_on_drawn_circles` compares
/// both programs on drawn texts of circles, at the counts of lines where the walk of the
/// comparisons matters: twenty lines end the insertion sort of the reference, fifty begin the
/// shifting of an out-of-order pair, and two thousand is the count where both halves of one
/// partition go to two calls of their own.
#[test]
fn the_walk_of_the_version_order_writes_the_bytes_of_the_reference_on_drawn_circles() {
    for count in [3usize, 5, 21, 64, 256, 1000, 2001, 4096] {
        for seed in [1u64, 2] {
            let plan = drawn_circle_plan(seed, count, UNSTABLE_WALK);
            if let Some(drift) = drift("orders", &plan.case(LOCALE_C)) {
                panic!("{count} lines of seed {seed}: {}", drift.report);
            }
        }
    }
}

/// `the_walk_of_the_stable_order_writes_the_bytes_of_the_reference_at_the_merge_sort_constants`
/// compares both programs on drawn texts of circles under every command line of
/// [`STABLE_WALKS`], at every count of lines of [`MERGE_SORT_COUNTS`], which is the count on both
/// sides of each constant that the stable merge sort of the reference holds.
#[test]
fn the_walk_of_the_stable_order_writes_the_bytes_of_the_reference_at_the_merge_sort_constants() {
    for flags in STABLE_WALKS {
        for count in MERGE_SORT_COUNTS {
            for seed in [1u64, 2] {
                let plan = drawn_circle_plan(seed, *count, flags);
                if let Some(drift) = drift("orders", &plan.case(LOCALE_C)) {
                    panic!(
                        "{count} lines of seed {seed} under {}: {}",
                        flags.join(" "),
                        drift.report
                    );
                }
            }
        }
    }
}

/// `the_walk_of_the_version_order_writes_the_bytes_of_the_reference_on_long_drawn_circles`
/// compares both programs on texts of 50 000 to 200 000 lines of circles, under the command line
/// of the unstable sort of the reference and under each command line of [`STABLE_WALKS`], which
/// is where the two walks of the comparisons part company the widest.
///
/// The ordinary run of `cargo test` leaves the case out because of the size of the four texts,
/// which the wide run of the suite in the release profile reads.
#[test]
#[ignore = "reads texts of 50 000 lines and more, which belong to the wide run"]
fn the_walk_of_the_version_order_writes_the_bytes_of_the_reference_on_long_drawn_circles() {
    for flags in std::iter::once(UNSTABLE_WALK).chain(STABLE_WALKS.iter().copied()) {
        for count in [50_000usize, 100_000, 200_000] {
            for seed in [1u64, 2] {
                let plan = drawn_circle_plan(seed, count, flags);
                if let Some(drift) = drift("orders", &plan.case(LOCALE_C)) {
                    panic!(
                        "{count} lines of seed {seed} under {}: {}",
                        flags.join(" "),
                        drift.report
                    );
                }
            }
        }
    }
}
