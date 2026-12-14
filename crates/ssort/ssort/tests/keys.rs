//! Key specifications drawn at random, run on the `sort` of uutils and on `ssort`.
//!
//! The ported tests name the key forms that the reference tests. This draw covers the rest of
//! the grammar of `-k`, of the old `+POS1 [-POS2]` pair and of `-t`. Every case draws one
//! command line: one to three keys over the fields 1 to 6 and the characters 0 to 9, the
//! ordering letters `b` `d` `f` `g` `h` `i` `M` `n` `r` `V` alone and mixed, key definitions
//! that no program reads, the separator of `-t`, and the options `-s`, `-u`, `-r` and `-z`
//! beside a key. Each case writes an input of none, one, a few or many lines, with duplicates,
//! blank lines, a last line that ends at no terminator, text beyond ASCII, and a line longer
//! than a field, and runs both programs on it in the locales `C` and `en_US.UTF-8`, on one
//! thread or on eight. The run compares the status, the bytes of the standard output and the
//! words on standard error.
//!
//! Every choice comes from `Rng` of `sortnet-testkit`, the one seeded generator of the project
//! (`docs/design-rules.md` rule 12). The case with index `i` is a pure function of the seed of
//! its run and `i`, so a reported case repeats when it is drawn again, whatever the count of
//! cases and the count of workers of a run.
//!
//! A reported line starts with `KY|kind|index|locale`, so that a run of many cases can be
//! counted and sorted by its kind, and every count of findings names its locale. A difference
//! on the words both programs wrote on a failure is soft: a wrong command line is worded by
//! `clap`, and one sentence names the program that wrote it. Every other difference is hard.
//!
//! Some shapes of command line give no single order, and the difference table of `README.md`
//! names them. A run of `-n` beside a key compares the number it reads off the whole line
//! before any key, and a key of `-R` or `-V` gives no single order of the lines at all. Such a
//! case compares the lines as a set, or as far as the openness reaches, the way
//! `tests/random_lines.rs` does for the same shapes.
//!
//! The reference has a quick way for one key of the whole line, which reads no field and takes
//! the direction of the sort from `-r` of the whole command rather than from the `r` of the
//! key. `ssort` answers that way too, and a slice of the draw walks it on purpose.

#![cfg(target_os = "linux")]

use std::collections::BTreeMap;

use sortnet_testkit::Rng;

#[allow(dead_code, unreachable_pub)]
mod common;

use common::{
    Case, Expect, Kind, LOCALE_C, LONG_ALPHABET,
    draw::{below, case_rng, chance, pick},
    drift,
    report::{Budget, Report, Tally, Verdict, on_workers},
};

/// The seed every case of the default run draws from. A case mixes the seed with its index.
const SEED: u64 = 0x004B_6579_7341_4243;

/// The seed of the ignored run.
const SEED_B: u64 = 0x004B_6579_734C_4D4E;

/// The count of command lines of the default run, each in the two locales of every run.
const CASES: usize = 240;

/// The count of command lines the ignored run draws.
const WIDE: usize = 12_000;

/// The workers one run spreads the cases over.
const WORKERS: usize = 8;

/// The reports one run prints for the hard kinds, while it counts all of them.
const MAX_PRINT: usize = 150;

/// The soft reports one run prints, while it counts all of them.
const MAX_SOFT_PRINT: usize = 20;

/// The name of the file a case writes its first input into.
const MAIN: &str = "ky-a.txt";

/// The name of the file a case writes its second input into.
const SECOND: &str = "ky-b.txt";

/// The name of the file that holds the bytes of `--random-source`.
const SOURCE: &str = "ky-seed";

/// The ordering options that a key of the reference may carry: `b d f g h i M n r V`.
const KEY_LETTERS: &[u8] = b"MbdfghinrV";

/// The letters that no ordering option reads, which a key may still hold behind a position.
const STRAY_LETTERS: &[u8] = b"xzjkqyN";

/// The fields a well formed key names, each of them the field of a case in turn.
const FIELDS: &[u64] = &[1, 2, 3, 4, 5, 6];

/// The characters a well formed key names, each of them the character of a case in turn.
const CHARACTERS: &[u64] = &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9];

/// The key definitions that no program reads: field zero, a character past the line, a
/// missing number, a letter that is no ordering option, and a count past the last number.
const BAD_KEYS: &[&str] = &[
    "0",
    "0.1",
    "0n",
    "1,0",
    "1.0",
    "1,1.0",
    "1.",
    "1,",
    "1,2.",
    ",2",
    ".2",
    "",
    "1x",
    "x1",
    "n1",
    "1.1x",
    "1,1x",
    "b1",
    "1n2",
    "1nV",
    "1dn",
    "1Mn",
    "1hg",
    "1gM",
    "1Rn",
    "1,-1",
    "1 1",
    "1..2",
    "18446744073709551616",
    "99999999999999999999999,1",
    "7.7",
    "12,3",
];

/// The values of `-t`: one byte, a blank, nothing at all, the two characters that name the zero
/// byte, text that is no one byte, and bytes that are no UTF-8.
const SEPARATORS: &[&str] = &[
    ":",
    ",",
    "|",
    "\t",
    " ",
    "x",
    "-",
    "0",
    ";",
    "\\0",
    "\\n",
    "\\",
    ".",
    "ab",
    "::",
    "",
    "é",
    "€",
    "\u{65e5}",
    "\u{1f600}",
    "\u{ff}",
    "\u{e9}\u{e9}",
];

/// The separators that hold one byte, and so may stand between the fields of an input. The `.` is
/// the byte that stands between the whole part and the fraction of the numbers of `PIECES`, so a
/// case with that separator cuts the fields of the line through the middle of a number.
const PLAIN_SEPARATORS: &[u8] = b":,| x-0;\t.";

/// The values of `_POSIX2_VERSION`: the two ends of the range that holds the old pair back, a
/// version inside and outside it, and the words that name no version at all.
const POSIX2_VERSIONS: &[&str] = &[
    "200112", "200809", "200500", "199209", "202001", "0", "-1", "+200112", "abc", "",
];

/// The orders that the whole command line may name, the empty word asking for none.
const ORDERS: &[&str] = &[
    "",
    "",
    "",
    "-n",
    "-n",
    "-g",
    "-h",
    "-M",
    "-V",
    "-R",
    "--sort=numeric",
    "--sort=general-numeric",
    "--sort=human-numeric",
    "--sort=month",
    "--sort=version",
    "--sort=random",
];

/// The line pieces of an input: words, numbers, sizes, months, versions, and nothing at all.
const PIECES: &[&[u8]] = &[
    b"a",
    b"A",
    b"b",
    b"x",
    b"X",
    b"ab",
    b"ba",
    b"abc",
    b"",
    b" ",
    b"  ",
    b"\t",
    b"0",
    b"1",
    b"7",
    b"42",
    b"-7",
    b"+3",
    b"007",
    b"10",
    b"100",
    b"1.5",
    b".5",
    b"-2.25",
    b"1e3",
    b"1,5",
    b"Jan",
    b"jan",
    b"FEB",
    b"march",
    b"2K",
    b"1M",
    b"0K",
    b"1.2.10",
    b"1.10.2",
    b"a1",
    b"zz",
    b"z",
    b"\xc3\xa9",
    b"\xc3\x89",
    b"clair",
    b"\xc3\xbcber",
    b"uber",
    b"ni\xc3\xb1o",
    b"nino",
];

/// The pieces that a collation reads as one word while the byte order reads them as two: the
/// composed and the decomposed accent, a ligature, a digit in a circled form, and a letter of
/// another script beside the Latin letter that stands for the same sound.
const TWINS: &[&[u8]] = &[
    b"\xc3\xa9",           // é
    b"e\xcc\x81",          // e and a combining acute
    b"\xc3\xa9t\xc3\xa9",  // été
    b"e\xcc\x81t\xc3\xa9", // été, one of the two letters open
    b"\xef\xac\x81",       // the fi ligature
    b"fi",                 // the same two letters
    b"\xc2\xb9",           // the superscript one
    b"1",
    b"\xef\xbc\xa1", // a full width A
    b"A",
    b"\xd0\xb0", // the Cyrillic a
    b"a",
    b"\xe3\x81\x82", // a kana
    b"\xc3\xbc",     // u with an umlaut
    b"u",
    b"\xc5\x93", // oe with a ligature
];

/// The pieces of a line that is nothing but blanks, the empty one standing for a blank line.
const BLANKS_ONLY: &[&[u8]] = &[b"", b" ", b"  ", b"\t", b"\t\t", b" \t ", b"\x0b", b"\x0c"];

/// The blanks in front of a line.
const BLANK_LEAD: &[&[u8]] = &[b" ", b"  ", b"\t", b" \t", b"   "];

/// The count of bytes of the long line a case may hold.
const LONG_LINE: usize = 4_000;

/// `number` returns a draw less than `bound`, for the field and the character of a key, which
/// both programs read as a number of their own rather than as a count of positions.
fn number(rng: &mut Rng, bound: u64) -> u64 {
    rng.below(bound as usize) as u64
}

/// The order that the whole command line names, which a key of no letter of its own takes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Order {
    /// No order: the bytes of the key.
    Bytes,
    /// `-n`: a whole or decimal number.
    Numeric,
    /// `-g`: a number with a sign and an exponent.
    GeneralNumeric,
    /// `-h`: a size with a suffix.
    HumanNumeric,
    /// `-M`: a month name.
    Month,
    /// `-V`: a version number.
    Version,
    /// `-R`: the own order of the program.
    Random,
}

impl Order {
    /// `of_word` returns the order that the option word `word` names, the empty word and any
    /// other word asking for the byte order.
    fn of_word(word: &str) -> Order {
        match word {
            "-n" | "--sort=numeric" => Order::Numeric,
            "-g" | "--sort=general-numeric" => Order::GeneralNumeric,
            "-h" | "--sort=human-numeric" => Order::HumanNumeric,
            "-M" | "--sort=month" => Order::Month,
            "-V" | "--sort=version" => Order::Version,
            "-R" | "--sort=random" => Order::Random,
            _ => Order::Bytes,
        }
    }

    /// `of_letters` returns the order that the ordering letters of one key name. Two number
    /// letters, or one of them beside `V`, `R`, `d` or `i`, make a definition that no program
    /// reads, so at most one order stands here. The exception is `V` beside `R`, which the
    /// reference answers by its random order, `to_mode` of `sort.rs` naming random before version.
    fn of_letters(letters: &str) -> Order {
        if letters.contains('R') {
            Order::Random
        } else if letters.contains('V') {
            Order::Version
        } else if letters.contains('M') {
            Order::Month
        } else if letters.contains('h') {
            Order::HumanNumeric
        } else if letters.contains('g') {
            Order::GeneralNumeric
        } else if letters.contains('n') {
            Order::Numeric
        } else {
            Order::Bytes
        }
    }
}

/// The options of the whole command that reach a key of no letter of its own.
#[derive(Clone, Copy)]
struct Global {
    /// The order of the whole command line.
    order: Order,
    /// `-r`.
    reverse: bool,
    /// `-s`.
    stable: bool,
    /// `-u`.
    unique: bool,
    /// `-f`.
    ignore_case: bool,
    /// `-d`.
    dictionary: bool,
    /// `-i`.
    nonprinting: bool,
    /// `-b`.
    leading_blanks: bool,
}

/// One drawn key: the argument of `-k` and the ordering letters the run reads to choose how the
/// case compares its lines.
#[derive(Clone)]
struct Key {
    /// The argument, as both programs read it.
    text: String,
    /// The ordering letters the key carries, in the order they were drawn.
    letters: String,
}

impl Key {
    /// `order` returns the order that compares this key: its own letters, or the one of the
    /// whole command when it carries no letter.
    fn order(&self, global: &Global) -> Order {
        if self.letters.is_empty() {
            global.order
        } else {
            Order::of_letters(&self.letters)
        }
    }
}

/// One drawn command line with the files its folder needs.
struct Plan {
    /// The arguments of the run.
    args: Vec<String>,
    /// Every key of the case as both programs read it: the argument of `-k`, and the definition
    /// that both programs build from the old pair.
    definitions: Vec<String>,
    /// The files the case writes in the folder of the run.
    files: Vec<(Vec<u8>, Vec<u8>)>,
    /// The bytes the case feeds to the standard input.
    stdin: Vec<u8>,
    /// How the two results are compared.
    expect: Expect,
    /// The word for the openness of the case, which a report names beside the bytes.
    open: &'static str,
    /// The words that name the drawn shapes of the case, for the count of a run.
    shapes: Vec<&'static str>,
    /// The variables the case sets beside the locale.
    vars: Vec<(String, String)>,
}

impl Plan {
    /// `case` returns the harness case of this plan, run in `locale`.
    fn case(&self, locale: &str) -> Case {
        let words: Vec<&str> = self.args.iter().map(String::as_str).collect();
        let mut case = Case::bytes(&words, &self.stdin);
        for (name, content) in &self.files {
            case = case.file(name, content);
        }
        if locale != LOCALE_C {
            case = case.var("LC_ALL", locale);
        }
        for (name, value) in &self.vars {
            case = case.var(name, value);
        }
        case.expect(self.expect)
    }
}

/// The quick way of the reference that a slice of the draw walks on purpose. Chance alone leaves
/// both ways undrawn: they need one key of the whole line carrying nothing but the `r`, or the
/// `f` and the `r`, which the free draw answers only once in many thousands of cases.
#[derive(Clone, Copy, PartialEq)]
enum Way {
    /// Draw every option free.
    Free,
    /// The plain quick way: `-k r` under no order and no filter of the whole command.
    Line,
    /// The quick way of an ASCII case-insensitive sort: `-k fr` beside `-f` of the whole
    /// command.
    Fold,
}

/// `drawn_way` returns the quick way that the case of `index` walks, two cases of every
/// twenty-four.
fn drawn_way(index: u64) -> Way {
    match index % 24 {
        7 => Way::Line,
        11 => Way::Fold,
        _ => Way::Free,
    }
}

/// `draw` returns the case of index `index`, a pure function of `seed` and the index. A wide
/// run draws more of its lines out of [`TWINS`] and a larger count of lines beside.
fn draw(index: u64, seed: u64, wide: bool) -> Plan {
    let mut rng = case_rng(seed, index);
    let mut chunks: Vec<Vec<String>> = Vec::new();
    let mut files: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
    let mut shapes: Vec<&'static str> = Vec::new();
    let way = drawn_way(index);

    // The order of the whole command line, and the options that reach a key of no letters. Both
    // quick ways of the reference need no order of the command and no filter but `-f`, so the
    // forced cases ask for none.
    let word = if way == Way::Free {
        *pick(&mut rng, ORDERS)
    } else {
        ""
    };
    let forced = way != Way::Free;
    let give_b = !forced && chance(&mut rng, 14);
    let give_d = !forced && chance(&mut rng, 12);
    let give_f = match way {
        Way::Free => chance(&mut rng, 12),
        Way::Line => false,
        Way::Fold => true,
    };
    let give_i = !forced && chance(&mut rng, 10);
    let mut global = Global {
        order: Order::of_word(word),
        reverse: false,
        stable: false,
        unique: false,
        ignore_case: false,
        dictionary: false,
        nonprinting: false,
        leading_blanks: false,
    };
    if !word.is_empty() {
        chunks.push(vec![word.to_string()]);
    }
    for (given, letter, name) in [
        (give_b, 'b', "b"),
        (give_d, 'd', "d"),
        (give_f, 'f', "f"),
        (give_i, 'i', "i"),
        (chance(&mut rng, 18), 'r', "r"),
        (chance(&mut rng, 14), 's', "s"),
        (chance(&mut rng, 12), 'u', "u"),
    ] {
        if given {
            chunks.push(vec![format!("-{letter}")]);
            shapes.push(name);
            match letter {
                'b' => global.leading_blanks = true,
                'd' => global.dictionary = true,
                'f' => global.ignore_case = true,
                'i' => global.nonprinting = true,
                'r' => global.reverse = true,
                's' => global.stable = true,
                _ => global.unique = true,
            }
        }
    }
    let zero_terminated = chance(&mut rng, 14);
    if zero_terminated {
        chunks.push(vec!["-z".to_string()]);
        shapes.push("z");
    }

    // The separator of the fields, once or twice.
    let separator = draw_separator(&mut rng, &mut chunks, &mut shapes);

    // The keys: none, one, two or three, one of them the old pair. A forced case asks for the one
    // key of the whole line that walks the quick way it names.
    let keys = match way {
        Way::Free => draw_keys(&mut rng, index, &mut chunks, &mut shapes),
        Way::Line | Way::Fold => vec![whole_line_key(&mut rng, &mut chunks, way)],
    };
    let definitions: Vec<String> = keys.iter().map(|key| key.text.clone()).collect();
    if !word.is_empty() && !keys.is_empty() {
        // An order letter of the whole command reaches every key that carries no order letter of
        // the key, and under a `-n` the number of the whole line stands before every key.
        shapes.push("order-letter-with-key");
        if separator == Some(b'.') {
            // The separator of `-t` is the byte that stands between the whole part and the
            // fraction of the numbers of the input, so the field of a key is cut out of the
            // middle of a number.
            shapes.push("order-letter-with-key-at-the-decimal-point");
        }
    }

    // The bytes that `-R` draws its order from. Both programs read the same bytes and still
    // answer in their own order, which the difference table names.
    let random =
        global.order == Order::Random || keys.iter().any(|key| key.order(&global) == Order::Random);
    if random && chance(&mut rng, 60) {
        let bytes: Vec<u8> = (0..1 + below(&mut rng, 40))
            .map(|_| rng.next_u64() as u8)
            .collect();
        files.push((SOURCE.as_bytes().to_vec(), bytes));
        chunks.push(vec!["--random-source".to_string(), SOURCE.to_string()]);
        shapes.push("random-source");
    }

    // The count of threads that sort at once.
    if chance(&mut rng, 80) {
        let threads = if chance(&mut rng, 50) { "1" } else { "8" };
        chunks.push(vec!["--parallel".to_string(), threads.to_string()]);
        shapes.push(if threads == "1" {
            "parallel-1"
        } else {
            "parallel-8"
        });
    }

    // The input, and the operands that name it.
    let terminator = if zero_terminated { 0 } else { b'\n' };
    let (text, second) = draw_inputs(&mut rng, separator, terminator, wide, &mut shapes);
    let empty_input = text.is_empty();
    let mut operands: Vec<String> = Vec::new();
    let mut stdin = Vec::new();
    match below(&mut rng, 10) {
        0..=3 => stdin = text,
        4..=7 => {
            files.push((MAIN.as_bytes().to_vec(), text));
            operands.push(MAIN.to_string());
        }
        _ => {
            files.push((MAIN.as_bytes().to_vec(), text.clone()));
            files.push((SECOND.as_bytes().to_vec(), second));
            operands.push(MAIN.to_string());
            operands.push(SECOND.to_string());
            if chance(&mut rng, 20) {
                stdin = text;
                operands.push("-".to_string());
                shapes.push("with-standard-input");
            }
        }
    }
    if empty_input {
        shapes.push("empty-input");
    }

    // The lines both programs read, which the openness of a random case below reads.
    let mut read: Vec<&[u8]> = Vec::new();
    if !stdin.is_empty() {
        read.push(&stdin);
    }
    for (name, content) in &files {
        if name == MAIN.as_bytes() || name == SECOND.as_bytes() {
            read.push(content);
        }
    }
    let twice = holds_duplicate(&read, terminator);

    // How the two results are compared. The order of `-R` is the own order of each program, and a
    // `-V` key gives no single order. A `-n` of the whole command weighs every line by the number
    // that the C language reads off the whole text of the line, before any key of `-k` is read.
    // The lines stand in no single order where the input holds both a weighed line and a line
    // that carries no weight, because the weight answers the first pair, the key answers the
    // second, and no answer carries through the three lines.
    let open = if random {
        "random"
    } else if keys.iter().any(|key| key.order(&global) == Order::Version)
        || (keys.is_empty() && global.order == Order::Version && (global.stable || global.unique))
    {
        "version"
    } else if global.order == Order::Numeric
        && !keys.is_empty()
        && holds_both_kinds_of_number(&read, terminator)
    {
        "numeric"
    } else {
        ""
    };
    let expect = match open {
        // The order of `-R` is the own order of each program, so the run asks only that both hold
        // the same lines side by side. A line that the input holds twice cannot be asked of it:
        // the number that orders a line is drawn for the line and not for its text, so the two
        // copies of one line part company in the answer of both programs. `-u` of an open order
        // keeps one line of every group, which line being the open order's own choice, as the
        // difference table of `README.md` names.
        "random" if twice || global.unique => Expect::Loosened,
        "random" => Expect::Grouped,
        "version" | "numeric" => Expect::Loosened,
        _ => Expect::Equal,
    };
    if !open.is_empty() {
        shapes.push(open);
    }

    // The version of the shell standard, which decides whether either program reads the old pair
    // at all. A value in `200112..200809` makes both of them leave `+POS1 [-POS2]` to the operand
    // list, where it stands as a file name no run can open.
    let mut vars: Vec<(String, String)> = Vec::new();
    if chance(&mut rng, 12) {
        let value = *pick(&mut rng, POSIX2_VERSIONS);
        vars.push(("_POSIX2_VERSION".to_string(), value.to_string()));
        shapes.push("posix2-version");
    }

    // The options stand before the operands, unless a shuffle spreads them over the line. The
    // operands follow, so no argument of a key ever reaches a program as a file name.
    if chance(&mut rng, 30) {
        for end in (1..chunks.len()).rev() {
            let at = below(&mut rng, end + 1);
            chunks.swap(end, at);
        }
    }
    let mut args: Vec<String> = chunks.into_iter().flatten().collect();
    args.extend(operands);
    Plan {
        args,
        definitions,
        files,
        stdin,
        expect,
        open,
        shapes,
        vars,
    }
}

/// `draw_separator` adds the option of `-t` to `chunks` and returns the byte that stands between
/// the fields of an input, which is `None` for a separator that is no one plain byte.
fn draw_separator(
    rng: &mut Rng,
    chunks: &mut Vec<Vec<String>>,
    shapes: &mut Vec<&'static str>,
) -> Option<u8> {
    if !chance(rng, 50) {
        return None;
    }
    let value = *pick(rng, SEPARATORS);
    chunks.push(vec!["-t".to_string(), value.to_string()]);
    shapes.push(match value {
        "" => "t-empty",
        "\\0" => "t-zero",
        "." => "t-decimal-point",
        "é" | "€" | "\u{65e5}" | "\u{1f600}" => "t-multibyte",
        "\u{ff}" | "\u{e9}\u{e9}" => "t-not-utf8",
        "ab" | "::" => "t-two-chars",
        _ => "t-one-char",
    });
    if chance(rng, 10) {
        // A repeated option: the last of the two separators is the one both programs take.
        let again = *pick(rng, SEPARATORS);
        chunks.push(vec!["-t".to_string(), again.to_string()]);
        shapes.push("t-repeated");
        return plain(again);
    }
    plain(value)
}

/// `plain` returns the single byte that the value `value` of `-t` names for the fields of an
/// input, or `None` when the value names no one byte a line can hold.
fn plain(value: &str) -> Option<u8> {
    if value == "\\0" {
        return Some(0);
    }
    let bytes = value.as_bytes();
    (bytes.len() == 1 && PLAIN_SEPARATORS.contains(&bytes[0])).then(|| bytes[0])
}

/// `draw_keys` adds the keys of the case to `chunks` and returns them: none, one, two or three
/// definitions of `-k`, one of them the old pair.
fn draw_keys(
    rng: &mut Rng,
    index: u64,
    chunks: &mut Vec<Vec<String>>,
    shapes: &mut Vec<&'static str>,
) -> Vec<Key> {
    let count = match below(rng, 100) {
        0..=12 => 0,
        13..=62 => 1,
        63..=85 => 2,
        _ => 3,
    };
    let mut keys: Vec<Key> = Vec::new();
    for number in 0..count {
        if chance(rng, 12) {
            let (from, to, definition) = draw_legacy(rng);
            chunks.push(vec![from, to]);
            shapes.push("legacy");
            keys.push(key_of(&definition));
            continue;
        }
        if chance(rng, 15) {
            let definition = *pick(rng, BAD_KEYS);
            push_key(rng, chunks, definition.to_string(), number == 0);
            shapes.push("bad-key");
            keys.push(key_of(definition));
            continue;
        }
        let key = draw_key(rng, index, number == 0);
        push_key(rng, chunks, key.text.clone(), number == 0);
        keys.push(key);
    }
    keys
}

/// `whole_line_key` returns the one key of the whole line that walks the quick way `way` of the
/// reference: field one from its first character, no end, and nothing but the letters of the way,
/// which are `r` for the plain way and `f` beside `r` for the way of an ASCII case-insensitive
/// sort. The field of a definition is never left out, so every one of them leads with `1`.
fn whole_line_key(rng: &mut Rng, chunks: &mut Vec<Vec<String>>, way: Way) -> Key {
    let letters: &str = match way {
        Way::Fold => match rng.next_u64() % 2 {
            0 => "1fr",
            _ => "1rf",
        },
        Way::Free | Way::Line => "1r",
    };
    push_key(rng, chunks, letters.to_string(), true);
    Key {
        text: letters.to_string(),
        letters: letters[1..].to_string(),
    }
}

/// `push_key` adds one `-k` argument to `chunks`, spelled as `-kSPEC`, as `-k SPEC`, or as
/// `--key=SPEC`.
fn push_key(rng: &mut Rng, chunks: &mut Vec<Vec<String>>, definition: String, first: bool) {
    let spelling = if first { 2 } else { below(rng, 3) };
    let argument = match spelling {
        0 => format!("-k{definition}"),
        1 => format!("--key={definition}"),
        _ => definition,
    };
    match spelling {
        0 | 1 => chunks.push(vec![argument]),
        _ => chunks.push(vec!["-k".to_string(), argument]),
    }
}

/// `draw_key` returns one `-k` definition of the well formed grammar: `F[.C][OPTS][,F[.C]
/// [OPTS]]`. The first key of the case takes its field and its character and its first letter
/// from the index, so that a run of a few dozen cases names every field, every character and
/// every ordering letter.
fn draw_key(rng: &mut Rng, index: u64, first: bool) -> Key {
    let field = if first {
        FIELDS[index as usize % FIELDS.len()]
    } else if chance(rng, 8) {
        0
    } else if chance(rng, 80) {
        1 + number(rng, 6)
    } else {
        7 + number(rng, 6)
    };
    let character = if first {
        match index % 3 {
            2 => 1,
            _ => CHARACTERS[(index / 6) as usize % CHARACTERS.len()],
        }
    } else if chance(rng, 45) {
        *pick(rng, CHARACTERS)
    } else {
        1
    };
    let letters = draw_letters(rng, index, first);
    let to = chance(rng, 50);
    let mut to_letters = String::new();
    let mut text = position(field, character);
    if to {
        let end_field = if chance(rng, 6) {
            0
        } else if chance(rng, 80) {
            1 + number(rng, 6)
        } else {
            7 + number(rng, 6)
        };
        let end_character = if chance(rng, 55) {
            *pick(rng, CHARACTERS)
        } else {
            1
        };
        text.push(',');
        text.push_str(&position(end_field, end_character));
        if letters.is_empty() && chance(rng, 40) {
            to_letters = draw_letters(rng, index, false);
        }
    }
    text.push_str(&letters);
    text.push_str(&to_letters);
    Key {
        text,
        letters: format!("{letters}{to_letters}"),
    }
}

/// `position` returns `FIELD` or `FIELD.CHARACTER`.
fn position(field: u64, character: u64) -> String {
    if character == 1 {
        field.to_string()
    } else {
        format!("{field}.{character}")
    }
}

/// `draw_letters` returns the ordering letters of one key position, with the first letter of the
/// first key of the case taken from the index so that every letter stands alone in some case.
fn draw_letters(rng: &mut Rng, index: u64, first: bool) -> String {
    if !chance(rng, 62) {
        return String::new();
    }
    let count = match below(rng, 100) {
        0..=54 => 1,
        55..=87 => 2,
        _ => 3,
    };
    let mut letters = String::new();
    for number in 0..count {
        let letter = if number == 0 && first {
            KEY_LETTERS[index as usize % KEY_LETTERS.len()] as char
        } else if chance(rng, 8) {
            STRAY_LETTERS[below(rng, STRAY_LETTERS.len())] as char
        } else {
            KEY_LETTERS[below(rng, KEY_LETTERS.len())] as char
        };
        if !letters.contains(letter) {
            letters.push(letter);
        }
    }
    letters
}

/// `key_of` returns the key of a definition that the draw did not build letter by letter: a key
/// built from the old pair, or a key definition that no program reads. Its letters are every
/// letter of the definition.
fn key_of(definition: &str) -> Key {
    Key {
        text: definition.to_string(),
        letters: definition
            .bytes()
            .filter(|&byte| byte.is_ascii_alphabetic())
            .map(char::from)
            .collect(),
    }
}

/// `draw_legacy` returns the two arguments of the old pair and the `-k` definition that both
/// programs build from them. The end of a pair always leads with a digit behind the dash, so both
/// programs read it as the end and never as an option of its own.
fn draw_legacy(rng: &mut Rng) -> (String, String, String) {
    let from_field = number(rng, 4);
    let from_character = if chance(rng, 40) { number(rng, 6) } else { 0 };
    let letters = draw_letters(rng, 0, false);
    let with_end = chance(rng, 55);
    let to_field = number(rng, 4);
    let to_character = if chance(rng, 40) { number(rng, 6) } else { 0 };
    let end_letters = if letters.is_empty() && chance(rng, 30) {
        draw_letters(rng, 0, false)
    } else {
        String::new()
    };
    let start = if from_character == 0 {
        format!("+{from_field}")
    } else {
        format!("+{from_field}.{from_character}")
    };
    let end = if to_character == 0 {
        format!("-{to_field}")
    } else {
        format!("-{to_field}.{to_character}")
    };
    let definition = key_definition(
        from_field,
        from_character,
        &letters,
        with_end.then_some(to_field),
        with_end.then_some(to_character),
        &end_letters,
    );
    let from = format!("{start}{letters}");
    let to = format!("{end}{end_letters}");
    (from, to, definition)
}

/// `key_definition` returns the `-k` definition that both programs build from the pair `+FROM`
/// and `-TO` by the rule of the reference: the two fields count up by one, a character that the
/// pair names counts up by one too, an end of no character keeps its field, and the letters of
/// both halves follow their position.
fn key_definition(
    from_field: u64,
    from_character: u64,
    letters: &str,
    to_field: Option<u64>,
    to_character: Option<u64>,
    end_letters: &str,
) -> String {
    let start_field = from_field + 1;
    let start_character = from_character + 1;
    let mut definition = format!("{start_field}");
    if from_character != 0 {
        definition.push('.');
        definition.push_str(&start_character.to_string());
    }
    definition.push_str(letters);
    if let Some(field) = to_field {
        let character = to_character.unwrap_or(0);
        definition.push(',');
        definition.push_str(
            &(if character == 0 {
                field.max(1)
            } else {
                field + 1
            })
            .to_string(),
        );
        if character != 0 {
            definition.push('.');
            definition.push_str(&character.to_string());
        }
        definition.push_str(end_letters);
    }
    definition
}

/// `draw_inputs` returns the text of a case and the text of its second file: between none and
/// many lines of up to eight fields each, with duplicates, blank lines, bytes beyond ASCII, a
/// line longer than any field, and a last line that ends at no terminator.
fn draw_inputs(
    rng: &mut Rng,
    separator: Option<u8>,
    terminator: u8,
    wide: bool,
    shapes: &mut Vec<&'static str>,
) -> (Vec<u8>, Vec<u8>) {
    let lines = match below(rng, 100) {
        0..=4 => 0,
        5..=19 => 1,
        20..=74 => 2 + below(rng, 5),
        75..=92 => 20 + below(rng, 41),
        _ => 300 + below(rng, 501),
    };
    shapes.push(match lines {
        0 => "no-line",
        1 => "one-line",
        2..=6 => "few-lines",
        7..=60 => "some-lines",
        _ => "many-lines",
    });
    // A small pool makes the lines of an input equal to one another, which is what `-u` and the
    // last resort of the whole line read.
    let repeated = chance(rng, 30);
    if repeated {
        shapes.push("duplicates");
    }
    let joiners: Vec<u8> = match separator {
        Some(byte) => vec![byte, byte, byte, b' ', b'\t', b',', b':', b'|', b'-', b'x'],
        None => vec![b' ', b' ', b' ', b'\t', b',', b':', b'|', b'-', b'x'],
    };
    let small: Vec<&[u8]> = if repeated {
        PIECES.iter().take(6).copied().collect()
    } else {
        Vec::new()
    };
    let one = draw_text(rng, &joiners, &small, terminator, wide, lines);
    let second = 1 + below(rng, 6);
    let two = draw_text(rng, &joiners, &small, terminator, wide, second);
    (one, two)
}

/// `holds_duplicate` says whether the lines that `inputs` holds in order stand twice, the pair
/// being read up to `terminator`. A random order parts the two copies of one line, because the
/// number that orders a line is drawn for the line and not for its text.
fn holds_duplicate(inputs: &[&[u8]], terminator: u8) -> bool {
    let mut seen: Vec<&[u8]> = Vec::new();
    for &bytes in inputs {
        let mut rest = bytes;
        while !rest.is_empty() {
            let line = match rest.iter().position(|&byte| byte == terminator) {
                Some(at) => {
                    let line = &rest[..at];
                    rest = &rest[at + 1..];
                    line
                }
                None => std::mem::take(&mut rest),
            };
            if seen.contains(&line) {
                return true;
            }
            seen.push(line);
        }
    }
    false
}

/// `reads_a_number` tells whether the reference keeps a number for the whole of `line`, which the
/// reference does for a line that holds no letter of the ASCII alphabet, that is valid UTF-8, that
/// does not begin with a plus sign behind the blanks, and that the C language reads as a float. The
/// reference weighs such a line and asks that number before the keys of `-k`.
fn reads_a_number(line: &[u8]) -> bool {
    if line.iter().any(u8::is_ascii_alphabetic) {
        return false;
    }
    let Ok(text) = std::str::from_utf8(line) else {
        return false;
    };
    if text
        .trim_start_matches(|byte: char| byte.is_ascii_whitespace())
        .starts_with('+')
    {
        return false;
    }
    text.parse::<f64>().is_ok()
}

/// `holds_both_kinds_of_number` says whether `inputs` hold both a line that the reference reads a
/// number from and a line that the reference reads none from, the lines being cut at `terminator`.
/// The number of the whole line answers a pair of two weighed lines, and the key or the byte of
/// the line answers the pair of a weighed line and an unweighed one, so three lines of the two
/// kinds stand in no order at all and only the walk of a sort decides between the two answers.
fn holds_both_kinds_of_number(inputs: &[&[u8]], terminator: u8) -> bool {
    let (mut weighed, mut unweighed) = (false, false);
    for &bytes in inputs {
        let mut rest = bytes;
        while !rest.is_empty() {
            let line = match rest.iter().position(|&byte| byte == terminator) {
                Some(at) => {
                    let line = &rest[..at];
                    rest = &rest[at + 1..];
                    line
                }
                None => std::mem::take(&mut rest),
            };
            if reads_a_number(line) {
                weighed = true;
            } else {
                unweighed = true;
            }
        }
    }
    weighed && unweighed
}

/// `draw_text` returns `lines` lines ended by `terminator`, the last of them left open now and
/// then.
fn draw_text(
    rng: &mut Rng,
    joiners: &[u8],
    small: &[&[u8]],
    terminator: u8,
    wide: bool,
    lines: usize,
) -> Vec<u8> {
    let mut text: Vec<u8> = Vec::new();
    for _ in 0..lines {
        let line = draw_line(rng, joiners, small, wide);
        text.extend_from_slice(&line);
        text.push(terminator);
    }
    if !text.is_empty() && chance(rng, 25) {
        text.truncate(text.len() - 1);
    }
    text
}

/// `draw_line` returns one line: one to eight fields with a separator between them, blanks now
/// and then in front and behind, a line of blanks alone, a long line, and a zero byte inside.
fn draw_line(rng: &mut Rng, joiners: &[u8], small: &[&[u8]], wide: bool) -> Vec<u8> {
    if chance(rng, 10) {
        return pick(rng, BLANKS_ONLY).to_vec();
    }
    let mut line: Vec<u8> = Vec::new();
    if chance(rng, 18) {
        line.extend_from_slice(pick(rng, BLANK_LEAD));
    }
    let fields = 1 + below(rng, 8);
    for number in 0..fields {
        if number > 0 {
            line.push(*pick(rng, joiners));
        }
        line.extend_from_slice(piece(rng, wide, small));
    }
    if chance(rng, 12) {
        line.extend_from_slice(pick(rng, BLANK_LEAD));
    }
    if chance(rng, 5) {
        line.extend((0..LONG_LINE).map(|_| LONG_ALPHABET[below(rng, LONG_ALPHABET.len())]));
    }
    if chance(rng, 4) && !line.is_empty() {
        let at = below(rng, line.len() + 1);
        line.insert(at, 0);
    }
    line
}

/// `piece` returns one piece of a line: a twin of the collation, a piece of the small pool that
/// makes the lines of an input equal to one another, or a piece of the pool of the case.
fn piece<'a>(rng: &mut Rng, wide: bool, small: &'a [&'a [u8]]) -> &'a [u8] {
    let twins = if wide { 30 } else { 15 };
    if chance(rng, twins) {
        return pick(rng, TWINS);
    }
    if !small.is_empty() && chance(rng, 55) {
        return pick(rng, small);
    }
    pick(rng, PIECES)
}

/// The count of reports one run prints of each way a difference counts.
const BUDGET: Budget = Budget {
    hard: MAX_PRINT,
    soft: MAX_SOFT_PRINT,
    known: 0,
};

/// `compare_drawn` draws the command lines of `seed`, runs each on both programs in every locale
/// of the run, prints what differs, and asks that no hard difference stands.
fn compare_drawn(test: &str, seed: u64, cases: usize) {
    let (locales, _) = common::held_locales();
    let wide = cases > CASES;
    let found = on_workers(cases, WORKERS, |index| {
        run_case(index, seed, wide, &locales)
    });
    let mut tally = Tally::new(BUDGET);
    for finding in found {
        tally.count(finding);
    }
    println!(
        "{test}: {} command lines in the locales {locales:?}, seed {seed:#x}",
        cases
    );
    // How the draw spent its cases, which says how much of it compares bytes and how much the
    // openness of the reference leaves loose. The plans are drawn again here: a plan is a pure
    // function of the seed and the index and runs no program.
    let mut ways: BTreeMap<&str, usize> = BTreeMap::new();
    for index in 0..cases {
        *ways.entry(draw(index as u64, seed, wide).open).or_default() += 1;
    }
    for (open, count) in &ways {
        if open.is_empty() {
            println!("{test}: {count} command lines compared in full");
        } else {
            println!("{test}: {count} command lines compared as {open}");
        }
    }
    tally.print_locales(test, &locales);
    tally.print_kinds(test);
    tally.print_reports();
    assert_eq!(
        tally.hard(),
        0,
        "{test}: {} soft findings on the words both programs wrote on a failure are accepted; \
         see the KY lines above for the {} hard differences (the seed is {seed:#x})",
        tally.soft(),
        tally.hard(),
    );
}

/// `run_case` compares both programs on case `index` of `seed` in every locale of `locales`, and
/// returns one report per difference found, each with the locale it came from.
fn run_case(index: usize, seed: u64, wide: bool, locales: &[&'static str]) -> Vec<Report> {
    let plan = draw(index as u64, seed, wide);
    let mut found = Vec::new();
    for &locale in locales {
        let case = plan.case(locale);
        if let Some(drift) = drift("keys", &case) {
            found.push(Report {
                locale,
                kind: drift.kind.name(),
                verdict: if drift.kind == Kind::WordsText {
                    Verdict::Soft
                } else {
                    Verdict::Hard
                },
                shape: None,
                note: None,
                line: format!(
                    "KY|{}|{index}|{locale}|args={:?}|files={:?}|stdin={:?}|shapes={:?}|vars={:?}|open={}|{}\n{}",
                    drift.kind.name(),
                    plan.args,
                    plan.files
                        .iter()
                        .map(|(name, bytes)| (
                            String::from_utf8_lossy(name).into_owned(),
                            common::report_bytes(bytes, None)
                        ))
                        .collect::<Vec<_>>(),
                    common::report_bytes(&plan.stdin, None),
                    plan.shapes,
                    plan.vars,
                    plan.open,
                    plan.expect.name(),
                    drift.report,
                ),
            });
        }
    }
    found
}

/// `drawn_keys` expands the test that draws the key command lines of one seed, so that the name
/// of the test, the name the report prints, and the seed and count of the run stand in one place.
macro_rules! drawn_keys {
    ( $(#[$attribute:meta])* $name:ident, $seed:expr, $cases:expr ) => {
        #[test]
        $(#[$attribute])*
        fn $name() {
            compare_drawn(stringify!($name), $seed, $cases);
        }
    };
}

drawn_keys!(
    drawn_key_specifications_answer_like_uusort_in_the_two_locales,
    SEED,
    CASES
);
drawn_keys!(
    #[ignore = "a large count of another seed, run with --ignored when a machine may spend hours"]
    many_drawn_key_specifications_answer_like_uusort_in_the_two_locales,
    SEED_B,
    WIDE
);

/// What the draw of keys reaches, counted without a program run.
#[derive(Default)]
struct Reached {
    /// How often each ordering letter stands alone behind a position.
    alone: BTreeMap<char, usize>,
    /// How often each ordering letter stands in a mix of two or more.
    mixed: BTreeMap<char, usize>,
    /// How often a field of a key stands.
    fields: BTreeMap<u64, usize>,
    /// How often a character of a key stands.
    characters: BTreeMap<u64, usize>,
    /// How often a shape of the draw stands.
    shapes: BTreeMap<&'static str, usize>,
    /// How often each way of the case compares its lines.
    open: BTreeMap<&'static str, usize>,
}

/// The count of command lines the reach sweep draws. None of them runs a program, so the sweep
/// costs the draw alone.
const REACH: usize = 20_000;

#[test]
fn the_key_draw_reaches_every_field_character_ordering_letter_and_separator() {
    let mut reached = Reached::default();
    for index in 0..REACH as u64 {
        let plan = draw(index, SEED, false);
        for shape in &plan.shapes {
            *reached.shapes.entry(shape).or_insert(0) += 1;
        }
        *reached.open.entry(plan.open).or_insert(0) += 1;
        for definition in &plan.definitions {
            let letters: Vec<char> = definition
                .bytes()
                .filter(|&byte| KEY_LETTERS.contains(&byte))
                .map(char::from)
                .collect();
            let side = definition.split([',', '.']).next().unwrap_or_default();
            let field: u64 = side
                .chars()
                .take_while(char::is_ascii_digit)
                .collect::<String>()
                .parse()
                .unwrap_or(0);
            *reached.fields.entry(field).or_insert(0) += 1;
            if let Some(at) = definition.find('.') {
                let after = &definition[at + 1..];
                let character: u64 = after
                    .chars()
                    .take_while(char::is_ascii_digit)
                    .collect::<String>()
                    .parse()
                    .unwrap_or(0);
                *reached.characters.entry(character).or_insert(0) += 1;
            }
            let taken = letters.len();
            for letter in letters {
                if taken == 1 {
                    *reached.alone.entry(letter).or_insert(0) += 1;
                } else {
                    *reached.mixed.entry(letter).or_insert(0) += 1;
                }
            }
        }
    }
    // The count of the sweeps that reach the shape the weight of the whole line stands in. The
    // byte-for-byte table of `an_order_letter_beside_a_key_list_writes_the_bytes_of_the_reference`
    // reads that shape on purpose; a sweep of the draw reaches the shape far less often.
    for shape in [
        "order-letter-with-key",
        "order-letter-with-key-at-the-decimal-point",
        "t-decimal-point",
    ] {
        println!(
            "the draw of {REACH} command lines reached {shape} {} times",
            reached.shapes.get(shape).copied().unwrap_or(0)
        );
    }
    for letter in KEY_LETTERS.iter().map(|&byte| byte as char) {
        assert!(
            reached.alone.get(&letter).copied().unwrap_or(0) > 0,
            "no drawn key carries the letter {letter} alone"
        );
        assert!(
            reached.mixed.get(&letter).copied().unwrap_or(0) > 0,
            "no drawn key carries the letter {letter} beside another"
        );
    }
    for field in FIELDS {
        assert!(
            reached.fields.get(field).copied().unwrap_or(0) > 0,
            "no drawn key names the field {field}"
        );
    }
    for character in CHARACTERS {
        assert!(
            reached.characters.get(character).copied().unwrap_or(0) > 0,
            "no drawn key names the character {character}"
        );
    }
    for shape in [
        "no-line",
        "one-line",
        "few-lines",
        "some-lines",
        "many-lines",
        "duplicates",
        "empty-input",
        "legacy",
        "bad-key",
        "t-empty",
        "t-zero",
        "t-multibyte",
        "t-not-utf8",
        "t-two-chars",
        "t-one-char",
        "t-repeated",
        "t-decimal-point",
        "order-letter-with-key",
        "order-letter-with-key-at-the-decimal-point",
        "b",
        "d",
        "f",
        "i",
        "r",
        "s",
        "u",
        "z",
        "parallel-1",
        "parallel-8",
        "random-source",
        "with-standard-input",
        "posix2-version",
    ] {
        assert!(
            reached.shapes.get(shape).copied().unwrap_or(0) > 0,
            "the draw reached no shape {shape}"
        );
    }
    for open in ["", "random", "version", "numeric"] {
        assert!(
            reached.open.get(open).copied().unwrap_or(0) > 0,
            "the draw reached no case that compares its lines by {open:?}"
        );
    }
}

/// The order that the run reads off a key decides how far the case compares its lines, so the
/// reading itself is worth a named case. `ordering_incompatible` of `sort.rs` of the reference
/// leaves one order only, beside the pair `V` and `R`, whose reading follows `to_mode`.
#[test]
fn the_order_of_a_key_reads_the_letters_it_carries() {
    for (letters, order) in [
        ("", Order::Bytes),
        ("f", Order::Bytes),
        ("b", Order::Bytes),
        ("n", Order::Numeric),
        ("g", Order::GeneralNumeric),
        ("h", Order::HumanNumeric),
        ("M", Order::Month),
        ("V", Order::Version),
        ("R", Order::Random),
        ("fR", Order::Random),
        ("VR", Order::Random),
        ("RV", Order::Random),
        ("Mf", Order::Month),
    ] {
        assert_eq!(
            Order::of_letters(letters),
            order,
            "the letters {letters:?} name another order than the reference reads"
        );
    }
}

#[test]
fn one_key_of_the_whole_line_takes_its_direction_as_the_reference_does() {
    // The reference reads one key of the whole line by a quick way that compares the line itself
    // and takes the direction from the whole command, never from the `r` of the key. These are
    // the shapes of that way; each must answer byte for byte as the reference does.
    let cases = [
        Case::text(&["-k", "1r"], "b\na\nc\n"),
        Case::text(&["-r", "-k", "1r"], "b\na\nc\n"),
        Case::text(&["-f", "-k", "1rf"], "b\na\n"),
        Case::text(
            &["-r", "-k", "1f", "-f"],
            "\n100 10\n1000000000000000000000000 \t 4  4\n\n",
        ),
    ];
    for case in &cases {
        if let Some(drift) = drift(
            "one_key_of_the_whole_line_takes_its_direction_as_the_reference_does",
            case,
        ) {
            panic!("{}", drift.report);
        }
    }
}

#[test]
fn a_key_that_disagrees_with_the_command_on_f_reads_the_line_by_its_own_letters() {
    // The quick way of the reference asks the key and the whole command for the same `-f`. A key
    // that spells `r` and no `f` beside a `-f` of the whole command takes the slow way: there the
    // key compares bytes, and its `r` turns the order around. Each input holds lines that the two
    // ways put in opposite orders.
    let cases = [
        Case::text(&["-f", "-k", "1r"], "b\na\nB\nA\n"),
        Case::text(&["-f", "-r", "-k", "1r"], "b\na\nB\nA\n"),
        Case::text(&["-f", "-s", "-k", "1r"], "c\nA\nb\nB\n"),
        Case::text(&["-f", "-u", "-k", "1r"], "c\nA\nb\nB\n"),
    ];
    common::check(
        "a_key_that_disagrees_with_the_command_on_f_reads_the_line_by_its_own_letters",
        None,
        &cases,
    );
}

/// Three lines of a whole part, the byte of a decimal point, and a fraction.
const DECIMALS: &str = "1.9\n2.1\n0.5\n";

/// The three lines of [`DECIMALS`], written the way a locale with a decimal comma writes a
/// number.
const COMMAS: &str = "1,9\n2,1\n0,5\n";

/// Three lines of two fields with a colon between the two fields.
const COLONS: &str = "1:9\n2:1\n0:5\n";

/// Five lines of a number and a letter, in two fields with a blank between the two fields.
const TWO: &str = "3 b\n1 c\n2 a\n10 a\n1 a\n";

/// The count of lines of the drawn text that the rows read, of two to four fields each.
const TABLE_LINES: usize = 2_000;

/// The seed of the drawn text of the rows.
const TABLE_SEED: u64 = 0x0054_6162_6c65_5365;

/// The pieces a field of the drawn text is made of: digits, the byte of a decimal point inside the
/// field, and a sign in front, beside the blanks that the draw puts in front of a line.
const TABLE_PIECES: &[&[u8]] = &[
    b"0.5", b"1.9", b"-2.1", b"+3.4", b"10.25", b"0.0", b"-0.5", b"100.0", b"7", b"-12",
    b"3.14159", b"0.25", b"99.9", b"-100.0", b".5", b"-.75", b"00.5", b"12.0", b"-7.7", b"1.0",
    b"2", b"10", b"1000", b"-0", b"0", b".0", b"-0.0", b"8.125", b"5.5", b"6", b"-6", b"0.0625",
    b"3.75e2", b"-1.25", b"11.111", b"9.9", b"-9.9", b"4.4",
];

/// The options of every row, with `@` standing for the value of `-t` that the row names. The four
/// orders that read a number, `-n`, `-g`, `-h` and `-M`, each stand as the order of the whole
/// command and as the letter of the key, and the last three rows merge two files that the reference
/// sorted under the options of the row without `-m`.
const TABLE_OPTIONS: &[&[&str]] = &[
    &["-n", "-t", "@", "-k", "2,2n"],
    &["-n", "-t", "@", "-k", "2,2"],
    &["-t", "@", "-k", "2,2n"],
    &["-t", "@", "-k", "2,2"],
    &["-g", "-t", "@", "-k", "2,2g"],
    &["-g", "-t", "@", "-k", "2,2"],
    &["-h", "-t", "@", "-k", "2,2h"],
    &["-h", "-t", "@", "-k", "2,2"],
    &["-M", "-t", "@", "-k", "2,2M"],
    &["-M", "-t", "@", "-k", "2,2"],
    &["-n", "-t", "@", "-k", "2,2n", "-s"],
    &["-n", "-t", "@", "-k", "2,2n", "-r"],
    &["-n", "-t", "@", "-k", "2,2n", "-u"],
    &["-n", "-t", "@", "-k", "2,2n", "-b"],
    &["-n", "-b", "-t", "@", "-k", "2,2n"],
    &["-n", "-t", "@", "-k", "2,2n", "-c"],
    &["-n", "-t", "@", "-k", "2,2", "-c"],
    &["-n", "-t", "@", "-k", "1.2,1.3n"],
    &["-n", "-t", "@", "-k", "1.2,1.3"],
    &["-n", "-t", "@", "-k", "2,2", "-k", "1,1"],
    &["-n", "-t", "@", "-k", "2,2n", "-k", "1,1n"],
    &["-n", "-t", "@", "-k", "2,2n", "-k", "3,3"],
    &["-r", "-t", "@", "-k", "2,2r", "-k", "1,1"],
    &["-n", "-t", "@", "-k", "2,2n", "--parallel=1"],
    &["-n", "-t", "@", "-k", "2,2n", "--parallel=8"],
    &["-n", "-t", "@", "-k", "2,2n", "-z"],
    &["-n", "-t", "@", "-k", "2,2n", "-u", "-r"],
    &["-n", "-t", "@", "-k", "2,2n", "-s", "-r"],
    &["-n", "-t", "@", "-k", "2,2n", "-k", "1,1r"],
    &["-m", "-n", "-t", "@", "-k", "2,2n"],
    &["-m", "-n", "-t", "@", "-k", "2,2"],
    &["-m", "-n", "-t", "@", "-k", "2,2n", "-u"],
];

/// `TableFile` holds one input of a row: the bytes of the input, the value of `-t` that the row
/// names, and the count of the locales that the row runs in, which is two for the files of a point
/// and three for the file of a comma, whose third locale reads the comma as the decimal point.
struct TableFile {
    /// The bytes of the input.
    text: Vec<u8>,
    /// The value of `-t`.
    separator: &'static str,
    /// `true` where the locale of a decimal comma reads the separator of the file as the decimal
    /// point of a number.
    comma: bool,
}

/// `table_files` returns the inputs of the rows: the four small texts, each over the separator of
/// the text, and the drawn text of [`TABLE_LINES`] lines over a blank, a comma and a colon.
fn table_files() -> Vec<TableFile> {
    let mut files = vec![
        TableFile {
            text: DECIMALS.into(),
            separator: ".",
            comma: false,
        },
        TableFile {
            text: COMMAS.into(),
            separator: ",",
            comma: true,
        },
        TableFile {
            text: COLONS.into(),
            separator: ":",
            comma: false,
        },
        TableFile {
            text: TWO.into(),
            separator: " ",
            comma: false,
        },
    ];
    for (separator, comma) in [(" ", false), (",", true), (":", false)] {
        let mut rng = Rng::new(TABLE_SEED);
        let text = drawn_table_text(&mut rng, separator.as_bytes()[0]);
        files.push(TableFile {
            text,
            separator,
            comma,
        });
    }
    files
}

/// `drawn_table_text` returns [`TABLE_LINES`] lines of two to four fields of [`TABLE_PIECES`], the
/// fields joined by `separator`, a line holding a blank inside a field now and then and a line
/// standing behind one or two blanks.
fn drawn_table_text(rng: &mut Rng, separator: u8) -> Vec<u8> {
    let mut text: Vec<u8> = Vec::new();
    for _ in 0..TABLE_LINES {
        let count = 2 + below(rng, 3);
        if chance(rng, 6) {
            text.extend_from_slice(pick(rng, BLANK_LEAD));
        }
        for field in 0..count {
            if field > 0 {
                text.push(separator);
                if separator == b' ' && chance(rng, 5) {
                    text.push(b' ');
                }
            }
            text.extend_from_slice(pick(rng, TABLE_PIECES));
            // A blank inside a field, and a blank behind the last field, for `-b` and for a key of
            // characters.
            if chance(rng, 25) {
                text.push(b' ');
                text.extend_from_slice(pick(rng, TABLE_PIECES));
            }
            if chance(rng, 30) {
                text.push(b' ');
            }
        }
        text.push(b'\n');
    }
    text
}

/// `merge_pair` returns the two operands of a merge row: the bytes that the reference wrote for
/// `text` under `options` in `locale`, cut at the line boundary nearest the middle of the answer,
/// which is the state that `-m` asks of the two operands of a merge.
fn merge_pair(options: &[String], text: &[u8], locale: (&str, Option<&str>)) -> (Vec<u8>, Vec<u8>) {
    let folder = common::Folder::new("keys", "merge-seed");
    folder.write(b"ky-seed.txt", text);
    let mut command = common::uutils().command();
    if let Some(numeric) = locale.1 {
        command.env_remove("LC_ALL").env("LC_NUMERIC", numeric);
    } else {
        command.env("LC_ALL", locale.0);
    }
    let output = command
        .args(options)
        .arg("ky-seed.txt")
        .current_dir(folder.path())
        .output()
        .expect("the reference sorts the seed of a merge row");
    let sorted = match output.status.success() {
        true => output.stdout,
        false => panic!(
            "the reference refused the seed of a merge row: {options:?} {:?} {}",
            locale,
            String::from_utf8_lossy(&output.stderr),
        ),
    };
    let end = match sorted[..].iter().rposition(|&byte| byte == b'\n') {
        Some(at) => at + 1,
        None => sorted.len(),
    };
    // The cut stands at the line boundary nearest the middle of the answer, the two operands
    // being of a like length.
    let middle = end as isize / 2;
    let head = sorted[..end]
        .iter()
        .enumerate()
        .filter(|&(_, &byte)| byte == b'\n')
        .map(|(at, _)| at + 1)
        .min_by_key(|&at| (at as isize - middle).abs())
        .unwrap_or(end);
    let (one, two) = sorted.split_at(head.min(end));
    (one.to_vec(), two.to_vec())
}

/// `table_locale` returns locale number `index` of a file: the C collation, the collation of
/// `en_US.UTF-8`, and for the file of a comma the `LC_NUMERIC` of `de_DE.UTF-8` with no `LC_ALL`
/// above the value of `LC_NUMERIC`, `LC_ALL` answering above `LC_NUMERIC`.
fn table_locale(index: usize, comma: bool) -> (&'static str, Option<&'static str>) {
    match (index, comma) {
        (0, _) => ("C", None),
        (1, _) => ("en_US.UTF-8", None),
        _ if comma => ("", Some("de_DE.UTF-8")),
        _ => ("C", None),
    }
}

/// The rows of [`TABLE_OPTIONS`], each compared byte for byte: an order letter of the whole
/// command beside a list of `-k` keys, over the four small texts and over the drawn text of
/// [`TABLE_LINES`] lines, in every locale of the text.
#[test]
fn an_order_letter_beside_a_key_list_writes_the_bytes_of_the_reference() {
    let mut notes: Vec<String> = Vec::new();
    let mut cases: Vec<Case> = Vec::new();
    for file in table_files() {
        let locales = usize::from(file.comma) + 2;
        for &options in TABLE_OPTIONS {
            let merge = options.first() == Some(&"-m");
            for index in 0..locales {
                let locale = table_locale(index, file.comma);
                let mut words: Vec<String> = Vec::new();
                for word in options {
                    if *word == "@" {
                        words.push(file.separator.to_string());
                    } else {
                        words.push((*word).to_string());
                    }
                }
                // A `-z` row ends every line at the zero byte.
                let zeroed = words.iter().any(|word| word == "-z");
                let (one, two): (Vec<u8>, Vec<u8>) = if merge {
                    // The two operands of `-m` have to stand in the order that the reference wrote
                    // for the whole input under the options of the row without `-m`.
                    merge_pair(&words[1..], &file.text, locale)
                } else if zeroed {
                    (
                        file.text
                            .iter()
                            .map(|&byte| if byte == b'\n' { 0 } else { byte })
                            .collect(),
                        Vec::new(),
                    )
                } else {
                    (file.text.clone(), Vec::new())
                };
                let mut arguments: Vec<String> = words.clone();
                arguments.push(MAIN.to_string());
                if merge {
                    arguments.push(SECOND.to_string());
                }
                let arguments: Vec<&str> = arguments.iter().map(String::as_str).collect();
                let mut case = Case::bytes(&arguments, &[]).file(MAIN.as_bytes(), &one);
                if merge {
                    case = case.file(SECOND.as_bytes(), &two);
                }
                if let Some(numeric) = locale.1 {
                    case = case.unset("LC_ALL").var("LC_NUMERIC", numeric);
                } else if locale.0 != "C" {
                    case = case.var("LC_ALL", locale.0);
                }
                notes.push(format!(
                    "{:?} [{}] separator {:?}",
                    arguments, locale.0, file.separator
                ));
                cases.push(case.expect(Expect::Equal));
            }
        }
    }
    let mut hard = 0;
    for (number, case) in cases.iter().enumerate() {
        if let Some(drift) = drift(
            "an_order_letter_beside_a_key_list_writes_the_bytes_of_the_reference",
            case,
        ) {
            if drift.hard() {
                hard += 1;
            }
            println!("{}\n{}", notes[number], drift.report);
        }
    }
    assert_eq!(
        hard, 0,
        "{hard} rows of the table wrote other bytes than the reference"
    );
}
