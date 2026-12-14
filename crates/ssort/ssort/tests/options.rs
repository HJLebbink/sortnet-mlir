//! Command lines that vary the OPTIONS themselves, run on the `sort` of uutils and on `ssort`.
//!
//! The other drawn files vary what is sorted and what is read: `random_lines.rs` the words of the
//! lines, `orders.rs` the orders, `keys.rs` the keys, `operands.rs` the files around the input,
//! `mergecheck.rs` the jobs of `-m`, `-c` and `-C`, and `size_limits.rs` the sizes that `-S`
//! reads. This file leaves all of those alone and varies the command line: how an option is
//! spelled, how often it stands, and what word stands as its value. Every case draws one command
//! line, runs it on both programs in both locales, and compares the status, the bytes of standard
//! output, the bytes of the file of `-o`, and the class of the message on standard error.
//!
//! Seven shapes of command line are drawn:
//!
//! - a long option cut short: a start of every long option, the starts that two or more options
//!   share, a start with its value behind an `=`, and a start with its value as the next word;
//! - `--sort=WORD` and `--check=WORD` with every word, a start of a word, a wrong word, and a
//!   word of no byte;
//! - an option that stands twice or more: the same letter twice, two ordering letters that
//!   exclude each other, `-o` twice, `-t` twice with one byte and with another, `-k` many times,
//!   `-S`, `--parallel`, `-T` and `--batch-size` twice;
//! - a value that no parser reads: the counts of `--parallel` and `--batch-size` that are no
//!   count, the separators of `-t` that are no single byte, the key definitions of `-k` that name
//!   no field, and the empty name of `-T`;
//! - letters joined into one word, a letter standing behind the value it belongs to, and an
//!   option standing behind `--`;
//! - `--help` and `--version` beside a wrong option, beside a file that is not there, and beside
//!   `--`;
//! - `-- +0 file`, where the position form of old `sort` stands behind the separator, and
//!   `-o +0.0 file`, where the position form stands behind an option that reads a second word as
//!   the value of the option. The second shape is the one that decides how many words the rewrite
//!   of the form hands the parser: an option reads the word behind the option, so a pair of two
//!   words would leave the definition of the pair for the parser to read as an operand.
//!
//! Two parts of an answer stand outside the comparison, and the README states both. The help
//! screen, the usage line and the placeholders they name are worded for the program that shows
//! them, so a case that asks for the screen compares its status alone, and a test of its own
//! checks that the screen of either program reaches standard output. Where both programs refused
//! the command line, the report of the refusal is worded by the program that writes it, in the
//! arms of `src/refusal.rs` of `ssort` and in `clap_localization.rs` of `uucore` of the reference,
//! and every byte of the two reports is compared, the usage paragraph included. In both programs
//! the usage line of a refusal holds one list of operands behind the name of the program, and the
//! harness writes the name of the program as `sort` in both reports. A run that ended another way
//! is a finding, and so is every other difference of the words.
//!
//! The orders that leave no single result of the lines are the work of the files that hold them,
//! so a case that draws one of them reads no more than one line, where no order is to be had: the
//! orders of `-V`, `-M`, `-g`, `-h` and `-R` and their words of `--sort`, and a global `-n`
//! standing beside a `-k`, where the README states that the two programs follow other parts of the
//! line. The marks of `--debug` are the work of `pipes.rs` and `mergecheck.rs`, which is why only
//! a start of that name is drawn and never the whole of it.
//!
//! Every choice comes from `Rng` of `sortnet-testkit`, the one seeded generator of the project
//! (`docs/design-rules.md` rule 12). The case with index `i` is a pure function of the seed of its
//! run and `i`, so a case that a report names returns when it is drawn again, whatever the count
//! of cases or the count of workers of the run that reports it.
//!
//! A report line starts with `OPT|kind|index|locale`, so that a run of many cases can be sorted by
//! its kind, and every count of findings names the locale it was drawn in.

#![cfg(target_os = "linux")]

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::os::unix::ffi::OsStringExt;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::process::ExitStatusExt;
use std::path::Path;
use std::thread;

use sortnet_testkit::Rng;

#[allow(dead_code, unreachable_pub)]
mod common;

use common::{
    Case, Expect, Kind, Program, Refusal, answers, args_of,
    draw::{below, chance, pick},
    finding, words_shape,
};

/// The seed every case of the default run draws from. A case mixes the seed with its index.
const SEED: u64 = 0x4F70_7469_6F6E_7361;

/// The seed of the second large run.
const SEED_B: u64 = 0x4F70_7469_6F6E_7362;

/// The count of command lines of the default run, each in both locales. The run ends well inside
/// ten seconds at this count.
const CASES: usize = 420;

/// The count of command lines one ignored run draws, each in both locales.
const WIDE: usize = 2_000;

/// The workers one run spreads the cases over.
const WORKERS: usize = 8;

/// The reports one run prints for the hard kinds, while it counts all of them.
const MAX_PRINT: usize = 150;

/// The soft reports one run prints, while it counts all of them.
const MAX_SOFT_PRINT: usize = 20;

/// The locale every run uses first.
const LOCALE_C: &str = "C";

/// The other locale every run uses.
const LOCALE_UTF8: &str = "en_US.UTF-8";

/// The name of a file the case does not make, for a value that names a file which is not there.
const NO_SUCH_FILE: &str = "opt-nope";

/// The name of the folder of `-T` that the case does not make.
const MISSING_FOLDER: &str = "opt-noflow";

/// The name of the folder of `-T` that the case does make.
const HELD_FOLDER: &str = "opt-t";

/// The name of the file of `--files0-from` a case makes, for a command line that names the option
/// at all. The shapes of the list itself are the work of `operands.rs`.
const NAME_LIST: &str = "opt-list.txt";

/// The count of lines of an input big enough that a run of a small `-S` reaches its temporary
/// files. Both programs keep an input of a few lines in memory whatever `-S` says, so only an
/// input of some size divides a run that asks for a folder from one that never asks.
const SPILL_LINES: usize = 4_000;

/// The long option names of the command line, as the reference spells them. A start of every one
/// of them is drawn, and so is a start that no option answers to.
const LONG: &[&str] = &[
    "batch-size",
    "buffer-size",
    "check",
    "check-silent",
    "compress-program",
    "debug",
    "dictionary-order",
    "field-separator",
    "files0-from",
    "general-numeric-sort",
    "help",
    "human-numeric-sort",
    "ignore-case",
    "ignore-leading-blanks",
    "ignore-nonprinting",
    "key",
    "merge",
    "month-sort",
    "numeric-sort",
    "output",
    "parallel",
    "random-sort",
    "random-source",
    "reverse",
    "sort",
    "stable",
    "temporary-directory",
    "unique",
    "version",
    "version-sort",
    "zero-terminated",
];

/// The starts that two or more long options share, which is where the parser has to answer for a
/// start of no single option.
const SHARED: &[&str] = &[
    "b", "bat", "bu", "buffer-", "c", "ch", "che", "check-", "d", "de", "di", "dic", "f", "fi",
    "fie", "g", "ge", "general-", "h", "he", "hu", "human-", "i", "ig", "ign", "ignore-", "k",
    "ke", "m", "n", "nu", "p", "pa", "r", "ra", "random-", "re", "rev", "s", "st", "t", "te",
    "tem", "u", "un", "v", "ve", "vers", "version-", "z", "ze",
];

/// The starts of one and of two letters that no long name starts with. Against such a start the
/// tip about a similar argument names an argument that no word of the draw holds, and two names of
/// the reference can score alike against the start: `no` between `ignore-case` and `random-sort`,
/// `fe` between `files0-from` and `buffer-size`, and `nn` between `ignore-nonprinting` and
/// `human-numeric-sort`.
const NOTHING: &[&str] = &["no", "nn", "fe", "q", "zz"];

/// The words of `--sort`, every one of which the parser reads as the order its letter names.
const SORT_WORDS: &[&str] = &[
    "general-numeric",
    "human-numeric",
    "month",
    "numeric",
    "version",
    "random",
];

/// The words of `--check` and `-c`.
const CHECK_WORDS: &[&str] = &["silent", "quiet", "diagnose-first"];

/// The names of the orders that leave no single result of several lines, so that a case drawing
/// one reads no more than one line.
const FUZZY_LONGS: &[&str] = &[
    "general-numeric-sort",
    "human-numeric-sort",
    "month-sort",
    "random-sort",
    "version-sort",
];

/// The letters that name one of those orders.
const FUZZY_LETTERS: &[char] = &['g', 'h', 'm', 'v', 'r', 'M', 'R', 'V'];

/// The name of the order of `-n`, which the README states stands differently beside a key.
const NUMERIC_LONG: &str = "numeric-sort";

/// The letters that name the order of `-n`.
const NUMERIC_LETTERS: &[char] = &['n'];

/// The two orderings that exclude each other, as `ordering_incompatible` of the reference names
/// them. A case draws two letters of one row, in either order.
const EXCLUDED: &[&[&str]] = &[
    &["-n", "-V"],
    &["-n", "-R"],
    &["-n", "-d"],
    &["-n", "-i"],
    &["-n", "-M"],
    &["-n", "-g"],
    &["-n", "-h"],
    &["-g", "-M"],
    &["-g", "-V"],
    &["-h", "-d"],
    &["-M", "-R"],
    &["-d", "-V"],
];

/// The whole-line orders a case may ask for beside the options under test. The empty word asks
/// for none, which is the order of the bytes.
const ORDERS: &[&str] = &[
    "", "", "", "", "-r", "-u", "-s", "-z", "-b", "-d", "-f", "-i", "-n",
];

/// The lines an input may hold. No pool holds two lines that the byte order, `-n`, `-d`, `-f` or
/// the collation of `en_US.UTF-8` calls equal, so the result of a drawn case has the one answer
/// both programs give.
const LINE_POOLS: &[&[&[u8]]] = &[
    &[b"b\n", b"a\n", b"c\n"],
    &[b"c\n", b"a\n", b"b\n"],
    &[b"bar\n", b"foo\n", b"baz\n"],
    &[b"10\n", b"2\n", b"30\n", b"1\n"],
    &[b"b\n", b"a\n"],
    &[b"zz\n", b"YY\n", b"aa\n", b"bb\n"],
    &[b"kil\n", b"em\n", b"zoo\n", b"ant\n"],
];

/// The lines of an input whose keys name fields. Every field of every pool differs from that field
/// of every other line, so a key of `-k` divides the lines and leaves no tie for the two programs
/// to place another way.
const FIELD_POOLS: &[&[&[u8]]] = &[
    &[b"x 10 p\n", b"y 2 q\n", b"z 30 r\n"],
    &[b"n b m\n", b"o a k\n", b"p c j\n"],
];

/// The parts of a merge: sorted lines that follow one another, each holding lines none of the
/// others holds.
const MERGE_PARTS: [(&str, &[u8]); 2] = [
    ("opt-p1.txt", b"1\n3\n5\n7\n"),
    ("opt-p2.txt", b"2\n4\n6\n8\n"),
];

/// The words of `-t` and `--field-separator`: one byte, no byte, two bytes, the two characters
/// `\0`, and a character that is no single byte. The separators that are no UTF-8 text at all
/// cannot stand in a word of the draw, so a test of its own runs them as raw bytes. A separator of
/// a space is the default separator and no shape of its own, which is why the pool holds none.
const SEPARATORS: &[&str] = &[",", ";", "", "ab", "\\0", "-", "\u{e9}", "x", "\t"];

/// The key definitions of `-k`: the whole line, one field, a field and a character, a field with
/// an ordering letter, and the definitions that name no field at all. No key holds an ordering
/// letter of the orders whose whole-line shape stands outside the draw, so none divides an input of
/// many lines on a key the README holds apart.
const KEYS: &[&str] = &[
    "1", "2", "1,2", "2n", "1.2", "2.1", "1.1,2.2", "0", "1.0", "0.1", "1,0", "n", "", "bad", "1n",
    "2b", "1,,",
];

/// The counts of `--parallel`: the counts the parser reads, and the words that are none of them.
const PARALLELS: &[&str] = &[
    "1",
    "2",
    "4",
    "0",
    "-1",
    "x",
    "18446744073709551616",
    "99999999999999999999",
    "",
    "1.5",
    "+2",
];

/// The counts of `--batch-size`: the counts that name a merge of at least two inputs, and the
/// words that are no count of files.
const BATCHES: &[&str] = &[
    "2",
    "3",
    "1",
    "0",
    "x",
    "",
    "99999999999999999999",
    "-2",
    "2.5",
];

/// The sizes of `-S`, of which the last four are read by no parser.
const SIZES: &[&str] = &["1K", "1M", "50%", "0", "", "x", "1Q", "1b", "0x10", "1KB"];

/// The words of `-T`. The empty name and the name of a folder that does not exist are the two
/// shapes the reference answers in a way of their own.
const FOLDERS: &[&str] = &[
    ".",
    HELD_FOLDER,
    MISSING_FOLDER,
    "",
    NO_SUCH_FILE,
    "/dev/null",
    "opt-t/deep",
];

/// The words that stand behind an option that takes no value, which is a wrong command line of
/// its own.
const NO_VALUE: &[&str] = &["=x", "=", "=1"];

/// The letters of several options joined into one word. The word that carries a value of its own
/// stands in [`JOINED_VALUE`]. A word that no letter of the command line answers to is refused by
/// both parsers, and the harness counts the two sentences of one such refusal apart from the
/// findings `ssort` owes an answer for.
const JOINED: &[&str] = &[
    "-nru", "-run", "-urn", "-nr", "-bd", "-zu", "-zur", "-sb", "-fu", "-ic", "-k2n", "-k1n",
    "-nk2", "-tu", "-t,", "-t,k2", "-S1K", "-S1Kn", "-S1Mn", "-zr", "-ub", "-cquiet", "-ck", "-y",
    "-1", "-uCq", "-nq", "-Vk",
];

/// The option letter and the pool of values joined onto it: `-ow.txt` names the file `w.txt`, and
/// `-S1Kn` gives the size `1Kn` and the order of `-n` in one word.
const JOINED_VALUE: &[(&str, &[&str])] = &[
    ("-o", &["opt-w.txt", "o-in.txt", "opt-second.txt"]),
    ("-o", &["-n", "--reverse"]),
    ("-S", &["1K", "1M", "1Kn", "x", "50%"]),
    ("-T", &[".", HELD_FOLDER, MISSING_FOLDER]),
    ("-k", &["1", "2n", "1,2", "0", "1.0", "bad"]),
    ("-t", &[",", ";", "ab", "\\0"]),
    ("-c", &["=quiet", "=silent", "=bad", "=diag", "quiet"]),
];

/// The words a screen is drawn beside.
const WRONG: &[&str] = &[
    "--nope",
    "-y",
    "--rev=q",
    "--sort=bad",
    "--check=bad",
    "--parallel=0",
    "--batch-size=x",
    "-k",
    "-t",
    "-1",
    "--deb",
];

/// The shapes of a command line that the draw picks between.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Family {
    /// A long option cut short.
    Prefix,
    /// `--sort=WORD` and `--check=WORD`.
    Word,
    /// An option that stands twice or more.
    Twice,
    /// A value that no parser reads.
    Value,
    /// Letters joined into one word, and an option behind `--`.
    Joined,
    /// `--help` or `--version` beside another word.
    Screen,
    /// The position form of old `sort`, behind `--`, behind an option that takes a word, or alone.
    Legacy,
}

/// The families, with the ones that carry the weight of the comparison standing twice.
const FAMILIES: &[Family] = &[
    Family::Prefix,
    Family::Prefix,
    Family::Word,
    Family::Word,
    Family::Twice,
    Family::Twice,
    Family::Value,
    Family::Value,
    Family::Joined,
    Family::Joined,
    Family::Screen,
    Family::Legacy,
];

/// What the lines of a case have to be for its command line to compare at all.
#[derive(Default, Clone, Copy)]
struct Wants {
    /// The run merges, so the operands name the sorted parts of a merge.
    merge: bool,
    /// A key of `-k` reads fields, so the lines hold three fields each.
    fields: bool,
    /// The input is big enough that a run of a small `-S` reaches its temporary files.
    spill: bool,
    /// The lines hold no more than one line, which [`settle`] decides for an order that leaves no
    /// single result.
    single: bool,
}

/// One drawn command line, with the files its folder needs.
struct Plan {
    args: Vec<String>,
    files: Vec<(Vec<u8>, Vec<u8>)>,
    folders: Vec<Vec<u8>>,
    /// The bytes to hand the program as its standard input. `None` gives it the empty file.
    stdin: Option<Vec<u8>>,
    expect: Expect,
    /// The shape drawn, and then the shape of its input, so that a report names the whole draw.
    tags: Vec<&'static str>,
    /// The draw took a word that no option answers to, which is the shape where both programs stop
    /// at the same word of the same option. The count of these cases is what the reachability of
    /// the draw is checked on; the comparison of one case does not read it.
    wrong: bool,
}

impl Plan {
    /// `new` returns a plan that holds nothing.
    fn new() -> Plan {
        Plan {
            args: Vec::new(),
            files: Vec::new(),
            folders: Vec::new(),
            stdin: None,
            expect: Expect::Equal,
            tags: Vec::new(),
            wrong: false,
        }
    }

    /// `refused` marks that the word just drawn is one no option answers to.
    fn refused(&mut self) {
        self.wrong = true;
        self.tags.push("wrong");
    }

    /// `push` adds one word to the command line.
    fn push(&mut self, word: &str) {
        self.args.push(word.to_string());
    }

    /// `push_value` adds an option and its value, as two words.
    fn push_value(&mut self, option: &str, value: &str) {
        self.push(option);
        self.push(value);
    }

    /// `case` returns the harness case of this plan, run in `locale`.
    fn case(&self, locale: &str) -> Case {
        let words: Vec<&str> = self.args.iter().map(String::as_str).collect();
        let mut case = match &self.stdin {
            Some(bytes) => Case::bytes(&words, bytes),
            None => Case::line(&words),
        };
        for (name, content) in &self.files {
            case = case.file(name, content);
        }
        for name in &self.folders {
            case = case.folder(name);
        }
        if locale != LOCALE_C {
            case = case.var("LC_ALL", locale);
        }
        case.expect(self.expect)
    }
}

/// `draw` returns the plan of index `index`, a pure function of `seed` and the index.
fn draw(index: u64, seed: u64) -> Plan {
    let mut rng = Rng::new(seed ^ index.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let mut plan = Plan::new();
    let family = *pick(&mut rng, FAMILIES);
    plan.tags.push(tag_of(family));
    let mut wants = Wants::default();
    match family {
        Family::Prefix => draw_prefix(&mut rng, &mut plan, &mut wants),
        Family::Word => draw_word(&mut rng, &mut plan),
        Family::Twice => draw_twice(&mut rng, &mut plan, &mut wants),
        Family::Value => draw_value(&mut rng, &mut plan, &mut wants),
        Family::Joined => draw_joined(&mut rng, &mut plan, &mut wants),
        Family::Screen => draw_screen(&mut rng, &mut plan),
        Family::Legacy => draw_legacy(&mut rng, &mut plan, &mut wants),
    }
    settle(&mut wants, &plan.args);
    fill_input(&mut rng, &mut plan, wants, family);
    plan
}

/// `tag_of` names a shape of the command line in a report.
fn tag_of(family: Family) -> &'static str {
    match family {
        Family::Prefix => "prefix",
        Family::Word => "word",
        Family::Twice => "twice",
        Family::Value => "value",
        Family::Joined => "joined",
        Family::Screen => "screen",
        Family::Legacy => "legacy",
    }
}

/// `settle` decides, from the whole command line, whether the lines have to be no more than one.
fn settle(wants: &mut Wants, args: &[String]) {
    let keys = args.iter().any(|word| names_a_key(word));
    let fuzzy = args
        .iter()
        .any(|word| may_name_order(word, FUZZY_LONGS, FUZZY_LETTERS));
    let numeric = args
        .iter()
        .any(|word| may_name_order(word, &[NUMERIC_LONG], NUMERIC_LETTERS));
    wants.single |= fuzzy || (numeric && keys);
}

/// `names_a_key` tells whether `word` asks for a key of `-k`: the long name or a start of it, or
/// the letter standing in a word of joined letters, as `-nk2` holds it. Such a word is the reason
/// the walk cannot stop at a word that merely begins with `-k`: the reference reads a global `-n`
/// of that word as its own, and then compares the number at the start of each whole line before it
/// reads any key, which is the reading the README states and no single order of the lines gives.
fn names_a_key(word: &str) -> bool {
    let Some(name) = word.strip_prefix("--") else {
        return word
            .strip_prefix('-')
            .is_some_and(|cluster| cluster.contains('k'));
    };
    let name = name.split('=').next().unwrap_or_default();
    !name.is_empty() && "key".starts_with(name)
}

/// `may_name_order` tells whether a word of the command line may name one of the orders whose long
/// names are `names` or whose letters are `letters`. A start of a long name counts, and so does any
/// word of `--sort` that carries no visible value: the value of that one may stand in the next word
/// of the line, which the walk cannot always read. A case that draws one is then held to a single
/// line, which costs a little coverage and keeps the draw from depending on the reading.
fn may_name_order(word: &str, names: &[&str], letters: &[char]) -> bool {
    if let Some(value) = word.strip_prefix("--sort") {
        let value = value.strip_prefix('=').unwrap_or_default();
        return match value.chars().next() {
            Some(first) => letters.contains(&first),
            None => true,
        };
    }
    if let Some(name) = word.strip_prefix("--") {
        let name = name.split('=').next().unwrap_or_default();
        return names.iter().any(|full| full.starts_with(name));
    }
    if let Some(cluster) = word.strip_prefix('-') {
        return cluster.chars().any(|letter| letters.contains(&letter));
    }
    false
}

/// `values` returns the words that an option of `name` may be given, and nothing for an option
/// that takes no value.
fn values(name: &str) -> &'static [&'static str] {
    match name {
        "sort" => SORT_WORDS,
        "check" => CHECK_WORDS,
        "output" => &["opt-w.txt", "o-in.txt", "opt-t/deep", "/dev/null", ""],
        "key" => KEYS,
        "field-separator" => SEPARATORS,
        "buffer-size" => SIZES,
        "temporary-directory" => FOLDERS,
        "parallel" => PARALLELS,
        "batch-size" => BATCHES,
        "compress-program" => &["true", NO_SUCH_FILE, ""],
        "random-source" => &[NO_SUCH_FILE, "/dev/null"],
        "files0-from" => &[NAME_LIST],
        _ => &[],
    }
}

/// `resolves` returns the long name that a word of the parser answers to, or `None` for a word
/// that answers to no name or to two names. A whole name answers to the whole name, whatever other
/// name starts with the word, as `infer_long_args` of `clap` reads a word of the command line:
/// `--version` is the version and not a start of `--version-sort`.
fn resolves(word: &str) -> Option<&'static str> {
    let whole = LONG.iter().copied().find(|name| *name == word);
    if whole.is_some() {
        return whole;
    }
    let mut named = LONG.iter().copied().filter(|name| name.starts_with(word));
    let name = named.next()?;
    named.next().is_none().then_some(name)
}

/// `draw_prefix` cuts a long option short, with its value behind an `=` or as the next word.
fn draw_prefix(rng: &mut Rng, plan: &mut Plan, wants: &mut Wants) {
    let name = *pick(rng, LONG);
    let mut word = if chance(rng, 30) {
        // A start of no single option, a start of nothing, or a name of no option at all.
        if chance(rng, 60) {
            (*pick(rng, SHARED)).to_string()
        } else if chance(rng, 25) {
            plan.tags.push("start-of-nothing");
            (*pick(rng, NOTHING)).to_string()
        } else {
            misspelling(rng, name)
        }
    } else {
        let end = 1 + below(rng, name.len());
        name[..end].to_string()
    };
    // A name that no one option answers to is a word the parser stops on, whatever it is drawn
    // from: a start two options share, a start of nothing, or a name of no option at all.
    // The whole name of `--debug` would compare the marks of a `--debug` run, which `pipes.rs`
    // and `mergecheck.rs` hold; a start of it is what is drawn here.
    if word == "debug" {
        word.pop();
    }
    match resolves(&word) {
        None => plan.refused(),
        // The screen of `--help` or `--version` holds the words of the program that wrote the
        // screen, as the README states, so only the status of such a case is compared, as in the
        // screen family of `draw_screen`.
        Some("help" | "version") => {
            plan.expect = Expect::Status;
            plan.tags.push("screen");
        }
        Some(_) => {}
    }
    // The two dashes go in front of the start that the draw cut, because `LONG` holds every name
    // without the two dashes: a start without the dashes is an operand to both programs and no
    // option at all.
    let option = format!("--{word}");
    let pool = values(name);
    if pool.is_empty() {
        if chance(rng, 25) {
            plan.push(&format!("{option}{}", pick(rng, NO_VALUE)));
        } else {
            plan.push(&option);
        }
        return;
    }
    let value = *pick(rng, pool);
    let joined = name != "check" && chance(rng, 50);
    if joined {
        plan.push(&format!("{option}={value}"));
    } else {
        plan.push(&option);
        if name != "check" || chance(rng, 40) {
            plan.push(value);
        }
    }
    if name == "buffer-size" || name == "temporary-directory" {
        wants.spill = chance(rng, 50);
    }
    if name == "key" {
        wants.fields = true;
    }
    if name == "batch-size" {
        plan.push("-m");
        wants.merge = true;
    }
}

/// `misspelling` returns a name that no option starts with, made of the name of a real one.
fn misspelling(rng: &mut Rng, name: &str) -> String {
    let letters: Vec<char> = name.chars().collect();
    match below(rng, 3) {
        0 => {
            let end = 1 + below(rng, letters.len().saturating_sub(1));
            letters[..end].iter().collect::<String>() + "q"
        }
        1 => {
            let at = below(rng, letters.len());
            format!(
                "{}q{}",
                &name[..at],
                name[at..].get(1..).unwrap_or_default()
            )
        }
        _ => format!("{name}{}", pick(rng, &["q", "es", "-s"])),
    }
}

/// `draw_word` draws `--sort` or `--check` with a word: every word, a start of a word, a wrong
/// word, and a word of no byte. Which lines such a word leaves the result of is what [`settle`]
/// answers for the whole command line.
fn draw_word(rng: &mut Rng, plan: &mut Plan) {
    let pool = if chance(rng, 50) {
        SORT_WORDS
    } else {
        CHECK_WORDS
    };
    let option = if pool == SORT_WORDS {
        "--sort"
    } else {
        "--check"
    };
    let word = *pick(rng, pool);
    let taken = match below(rng, 5) {
        0 => word.to_string(),
        1 => word[..1 + below(rng, word.len() - 1)].to_string(),
        2 => "bad".to_string(),
        3 => String::new(),
        _ => format!("{word}q"),
    };
    // Only a word of the option or a start of exactly one of them is a word the parser reads; a
    // word of none of them and a start of two of them are words it stops on. No word at all is a
    // word it stops on too, save behind `--check` without an `=`: that option asks for no word, and
    // the empty word behind it is a name of no byte among the operands.
    let joined = chance(rng, 50);
    let none_at_all = taken.is_empty() && (option == "--sort" || joined);
    if none_at_all
        || pool
            .iter()
            .filter(|full| full.starts_with(taken.as_str()))
            .count()
            != 1
    {
        plan.refused();
    }
    if joined {
        plan.push(&format!("{option}={taken}"));
    } else {
        plan.push_value(option, &taken);
    }
    let order = *pick(rng, ORDERS);
    if !order.is_empty() {
        plan.push(order);
    }
}

/// `draw_twice` draws an option that stands twice or more.
fn draw_twice(rng: &mut Rng, plan: &mut Plan, wants: &mut Wants) {
    match below(rng, 10) {
        0 => {
            // The same letter twice or thrice.
            let letter = *pick(
                rng,
                &[
                    "-n", "-r", "-u", "-s", "-z", "-b", "-d", "-f", "-i", "-m", "-C",
                ],
            );
            for _ in 0..2 + below(rng, 3) {
                plan.push(letter);
            }
            wants.merge = letter == "-m";
        }
        1 => {
            // Two ordering letters that exclude each other, in either order.
            let row = *pick(rng, EXCLUDED);
            let (first, second) = if chance(rng, 50) {
                (row[0], row[1])
            } else {
                (row[1], row[0])
            };
            plan.push(first);
            plan.push(second);
            wants.single = true;
        }
        2 => {
            // `-o` twice: one name twice, or two names.
            let second = if chance(rng, 50) {
                "opt-w.txt"
            } else {
                "opt-second.txt"
            };
            plan.push_value(pick(rng, &["-o", "--output"]), "opt-w.txt");
            plan.push_value(pick(rng, &["-o", "--output"]), second);
            plan.tags.push("output");
        }
        3 => {
            // `-t` twice with one byte, and with another.
            let first = *pick(rng, SEPARATORS);
            let second = if chance(rng, 50) {
                first
            } else {
                *pick(rng, SEPARATORS)
            };
            plan.push_value(pick(rng, &["-t", "--field-separator"]), first);
            plan.push_value(pick(rng, &["-t", "--field-separator"]), second);
            plan.tags.push("separator");
        }
        4 => {
            // `-k` many times.
            for _ in 0..2 + below(rng, 4) {
                plan.push_value(pick(rng, &["-k", "--key"]), pick(rng, KEYS));
            }
            wants.fields = true;
        }
        5 => {
            // `-S` twice, over a run that has to reach its temporary files.
            plan.push_value(pick(rng, &["-S", "--buffer-size"]), pick(rng, SIZES));
            plan.push_value(pick(rng, &["-S", "--buffer-size"]), pick(rng, SIZES));
            wants.spill = true;
        }
        6 => {
            // `--parallel` twice.
            plan.push_value("--parallel", pick(rng, PARALLELS));
            plan.push_value("--parallel", pick(rng, PARALLELS));
            wants.spill = chance(rng, 40);
        }
        7 => {
            // `-T` twice: the folder of the run and the folder that is not there, in both orders,
            // which is where the two programs have to agree on the one name that counts.
            let held = *pick(rng, &[HELD_FOLDER, "."]);
            let other = *pick(rng, &[MISSING_FOLDER, NO_SUCH_FILE]);
            if chance(rng, 50) {
                plan.push_value("-T", held);
                plan.push_value(pick(rng, &["-T", "--temporary-directory"]), other);
            } else {
                plan.push_value("-T", other);
                plan.push_value(pick(rng, &["-T", "--temporary-directory"]), held);
            }
            wants.spill = chance(rng, 70);
            plan.tags.push("tmp-dir");
        }
        8 => {
            // `--batch-size` twice, over a merge that reads both parts.
            plan.push_value("--batch-size", pick(rng, BATCHES));
            plan.push_value("--batch-size", pick(rng, BATCHES));
            plan.push("-m");
            wants.merge = true;
        }
        _ => {
            // `-c` twice with two words, and `-C` beside `-c`.
            match below(rng, 3) {
                0 => {
                    plan.push(&format!(
                        "-c{}",
                        pick(rng, &["=quiet", "=silent", "=quiet"])
                    ));
                    plan.push(&format!("-c{}", pick(rng, &["=quiet", "=silent", "=bad"])));
                }
                1 => {
                    plan.push("-c");
                    plan.push("-C");
                }
                _ => {
                    plan.push("-C");
                    plan.push("--check=quiet");
                }
            }
            plan.tags.push("check");
        }
    }
    let order = *pick(rng, ORDERS);
    if !order.is_empty() {
        plan.push(order);
    }
}

/// `draw_value` draws a value that no parser reads.
fn draw_value(rng: &mut Rng, plan: &mut Plan, wants: &mut Wants) {
    match below(rng, 9) {
        0 | 1 => {
            plan.push_value(pick(rng, &["--parallel", "--par"]), pick(rng, PARALLELS));
            wants.spill = chance(rng, 30);
        }
        2 | 3 => {
            plan.push_value(pick(rng, &["--batch-size", "--bat"]), pick(rng, BATCHES));
            plan.push("-m");
            wants.merge = true;
        }
        4 => {
            plan.push_value(
                pick(rng, &["-t", "--field-separator"]),
                pick(rng, SEPARATORS),
            );
        }
        5 => {
            plan.push_value(pick(rng, &["-k", "--key"]), pick(rng, KEYS));
            wants.fields = true;
        }
        6 => {
            plan.push_value(
                pick(rng, &["-T", "--temporary-directory"]),
                pick(rng, FOLDERS),
            );
            wants.spill = chance(rng, 60);
        }
        7 => {
            plan.push_value(pick(rng, &["-S", "--buffer-size"]), pick(rng, SIZES));
            wants.spill = chance(rng, 40);
        }
        _ => {
            // `--sort` and `--check` with a word of no byte, which is the value of neither.
            plan.push(pick(
                rng,
                &[
                    "--sort=",
                    "--check=",
                    "--sort",
                    "--check",
                    "--sort=q",
                    "--check=q",
                ],
            ));
            if chance(rng, 50) {
                plan.push("");
            }
        }
    }
}

/// `draw_joined` draws one word of joined letters, or an option standing behind `--`.
fn draw_joined(rng: &mut Rng, plan: &mut Plan, wants: &mut Wants) {
    match below(rng, 4) {
        0 => {
            let word = *pick(rng, JOINED);
            plan.push(word);
            wants.fields = word.starts_with("-k");
        }
        1 => {
            let (letter, pool) = *pick(rng, JOINED_VALUE);
            plan.push(&format!("{letter}{}", *pick(rng, pool)));
            wants.fields = letter == "-k";
            wants.spill = letter == "-S" && chance(rng, 50);
        }
        2 => {
            // An option behind `--`, which is a name and no longer an option.
            plan.push("--");
            plan.push(pick(
                rng,
                &[
                    "-n",
                    "-r",
                    "--reverse",
                    "-k",
                    "2",
                    "-S",
                    "1K",
                    "--sort",
                    "-o",
                    NO_SUCH_FILE,
                    "-",
                    "--",
                    "-k2n",
                ],
            ));
        }
        _ => {
            // A letter standing behind the word that holds its value.
            let (letter, pool) = *pick(rng, JOINED_VALUE);
            plan.push(&format!("{letter}{}", *pick(rng, pool)));
            plan.push(pick(rng, &["-n", "-r", "-u", "-s", "-b"]));
            wants.fields = letter == "-k";
        }
    }
}

/// `draw_screen` draws `--help` or `--version` beside another word. The screen itself is what the
/// README states about the words of a program of its own, so the case compares its status alone,
/// and [`the_help_and_the_version_of_either_program_reach_standard_output_beside_another_word`]
/// checks that the screen reaches standard output.
fn draw_screen(rng: &mut Rng, plan: &mut Plan) {
    plan.expect = Expect::Status;
    let screen = *pick(
        rng,
        &["--help", "--version", "--hel", "--vers", "--h", "--ver"],
    );
    let beside = match below(rng, 5) {
        0 => (*pick(rng, WRONG)).to_string(),
        1 => NO_SUCH_FILE.to_string(),
        2 => "--".to_string(),
        3 => "-".to_string(),
        _ => (*pick(rng, ORDERS)).to_string(),
    };
    if chance(rng, 50) {
        plan.push(screen);
        plan.push(&beside);
    } else {
        plan.push(&beside);
        plan.push(screen);
    }
    if chance(rng, 30) {
        plan.push("o-in.txt");
    }
}

/// The options that read the word behind them as their own value. The position form of old `sort`
/// standing in that word is the shape that decides how many words its rewrite hands the parser.
const WORD_TAKERS: &[&str] = &["-o", "-T", "-t", "--parallel"];

/// `draw_legacy` draws the position form of old `sort`, standing behind `--`, standing behind an
/// option that reads the word behind the option, or standing alone.
fn draw_legacy(rng: &mut Rng, plan: &mut Plan, wants: &mut Wants) {
    let pair: &[&str] = pick(
        rng,
        &[
            &["+0"][..],
            &["+1", "-2"][..],
            &["+1.2", "-2.1"][..],
            &["+0n"][..],
            &["+9"][..],
            &["+1", "-"][..],
            &["+0", "+1"][..],
        ],
    );
    match below(rng, 5) {
        0 => {
            plan.push("--");
            pair.iter().for_each(|word| plan.push(word));
        }
        1 => {
            plan.push("--");
            pair.iter().for_each(|word| plan.push(word));
            plan.push("--");
        }
        2 => {
            pair.iter().for_each(|word| plan.push(word));
            plan.push("--");
        }
        3 => pair.iter().for_each(|word| plan.push(word)),
        _ => {
            plan.push(pick(rng, WORD_TAKERS));
            plan.tags.push("behind-option");
            pair.iter().for_each(|word| plan.push(word));
        }
    }
    wants.fields = pair[0] != "+0" && pair[0] != "+0n" && pair[0] != "+9";
}

/// The shape of the input a case reads.
#[derive(Clone, Copy)]
enum Shape {
    /// Nothing at all: no operand and no byte on standard input.
    Nothing,
    /// A file of one line.
    OneLine,
    /// A file of a few lines out of order.
    FewLines,
    /// Lines enough that a run of a small `-S` reaches its temporary files.
    ManyLines,
}

/// `fill_input` stages the files of the case and pushes its operands.
fn fill_input(rng: &mut Rng, plan: &mut Plan, wants: Wants, family: Family) {
    if wants.merge {
        for (name, bytes) in &MERGE_PARTS {
            plan.files.push((name.as_bytes().to_vec(), bytes.to_vec()));
            plan.push(name);
        }
        plan.tags.push("merge");
        return;
    }
    // A run of a small `-S` only asks for the folder of its temporary files once it has read more
    // than one run holds, so a case that wants the size has to read many lines. An order that
    // leaves no single result of several lines wants the opposite, and stands before it.
    let shape = if wants.single {
        *pick(rng, &[Shape::Nothing, Shape::OneLine, Shape::OneLine])
    } else if wants.spill {
        Shape::ManyLines
    } else if family == Family::Screen {
        *pick(rng, &[Shape::Nothing, Shape::OneLine, Shape::FewLines])
    } else {
        *pick(
            rng,
            &[
                Shape::Nothing,
                Shape::OneLine,
                Shape::FewLines,
                Shape::FewLines,
                Shape::FewLines,
                Shape::ManyLines,
            ],
        )
    };
    plan.tags.push(tag_of_shape(shape));
    let pool: &[&[&[u8]]] = if wants.fields {
        FIELD_POOLS
    } else {
        LINE_POOLS
    };
    let bytes = match shape {
        Shape::Nothing => None,
        Shape::OneLine => Some(pool[below(rng, pool.len())][0].to_vec()),
        Shape::FewLines => {
            let lines = pool[below(rng, pool.len())];
            let mut bytes = Vec::new();
            for line in &lines[..1 + below(rng, lines.len())] {
                bytes.extend_from_slice(line);
            }
            Some(bytes)
        }
        Shape::ManyLines => Some(spill_lines(rng)),
    };
    let Some(bytes) = bytes else {
        return;
    };
    if wants.spill {
        plan.push_value("-S", "1K");
        if chance(rng, 50) {
            plan.folders.push(HELD_FOLDER.as_bytes().to_vec());
        }
    }
    plan.files.push((b"o-in.txt".to_vec(), bytes.clone()));
    if chance(rng, 25) && !wants.fields && !wants.spill {
        // The bytes go in on standard input, which the operand `-` names.
        plan.stdin = Some(bytes);
        plan.push("-");
    } else {
        plan.push("o-in.txt");
    }
    // A case that names the option needs the file it names to hold one name. The shapes of the
    // list are the work of `operands.rs`.
    if plan
        .args
        .iter()
        .any(|word| word.starts_with("--files0-from"))
    {
        plan.files
            .push((NAME_LIST.as_bytes().to_vec(), b"o-in.txt\0".to_vec()));
    }
}

/// `tag_of_shape` names a shape of the input in a report.
fn tag_of_shape(shape: Shape) -> &'static str {
    match shape {
        Shape::Nothing => "nothing",
        Shape::OneLine => "one-line",
        Shape::FewLines => "few-lines",
        Shape::ManyLines => "many-lines",
    }
}

/// `spill_lines` returns [`SPILL_LINES`] lines of digits out of order, which is the input that
/// makes a run of a small `-S` ask for the folder of its temporary files.
fn spill_lines(rng: &mut Rng) -> Vec<u8> {
    let mut bytes = Vec::new();
    for index in 0..SPILL_LINES {
        let drawn = (index * 2_654_435_761 + below(rng, 8)) % 1_000_000;
        bytes.extend_from_slice(drawn.to_string().as_bytes());
        bytes.push(b'\n');
    }
    bytes
}

/// The findings one locale of one run collected.
#[derive(Default, Clone, Copy)]
struct Counts {
    hard: usize,
    soft: usize,
    /// The runs of the locale that both programs refused in the report of the option parser.
    refusals: usize,
    /// The runs of [`Counts::refusals`] whose two reports agreed in every byte.
    alike: usize,
}

/// The differences one run collected.
struct Tally {
    kinds: BTreeMap<&'static str, usize>,
    /// The findings of each locale the run compared, so that every locale of every seed reports a
    /// count of its own.
    locales: BTreeMap<&'static str, Counts>,
    prints: Vec<String>,
    /// The wordings of the soft findings, with how often each one stands.
    soft_shapes: BTreeMap<String, usize>,
    /// The command line of the first case of every soft wording.
    soft_first: BTreeMap<String, String>,
    hard: usize,
    soft: usize,
}

impl Tally {
    /// `new` returns a tally that has compared nothing yet.
    fn new() -> Tally {
        Tally {
            kinds: BTreeMap::new(),
            locales: BTreeMap::new(),
            prints: Vec::new(),
            soft_shapes: BTreeMap::new(),
            soft_first: BTreeMap::new(),
            hard: 0,
            soft: 0,
        }
    }

    /// `count` records one reported case of `locale`: its kind, its total, and its print while the
    /// run has room for it. A report of a refusal of the option parser that stands apart from the
    /// report of the reference counts with the hard findings: `ssort` owes the same bytes there.
    fn count(&mut self, locale: &'static str, kind: &'static str, report: String) {
        *self.kinds.entry(kind).or_insert(0) += 1;
        if kind == Kind::WordsText.name() {
            self.soft += 1;
            self.locales.entry(locale).or_default().soft += 1;
            let shape = words_shape(&report);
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
            if self.hard <= MAX_PRINT {
                self.prints.push(report);
            }
        }
    }

    /// `refuse` records that the run of `locale` wrote the report of a refusal of the option parser
    /// in both programs, and whether the two reports agreed in every byte.
    fn refuse(&mut self, locale: &'static str, alike: bool) {
        let counts = self.locales.entry(locale).or_default();
        counts.refusals += 1;
        if alike {
            counts.alike += 1;
        }
    }
}

/// `compare_drawn` draws the command lines of `seed`, runs each on both programs in both locales,
/// prints what differs, and asks that no finding of `ssort` stand.
fn compare_drawn(test: &str, seed: u64, cases: usize) {
    let locales = [LOCALE_C, LOCALE_UTF8];
    let workers = WORKERS.min(cases.max(1));
    let chunk = cases.div_ceil(workers);
    let parts: Vec<Vec<Drawn>> = thread::scope(|scope| {
        let joins: Vec<_> = (0..workers)
            .map(|worker| {
                let from = (worker * chunk).min(cases);
                let to = (from + chunk).min(cases);
                scope.spawn(move || {
                    (from..to)
                        .map(|index| run_case(index, seed, &locales))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        joins.into_iter().map(|join| join.join().unwrap()).collect()
    });
    let mut tally = Tally::new();
    for part in parts {
        for drawn in part {
            for (locale, kind, line) in drawn.findings {
                tally.count(locale, kind, line);
            }
            for (locale, alike) in drawn.refusals {
                tally.refuse(locale, alike);
            }
        }
    }
    println!("{test}: {cases} command lines in the locales {locales:?}, seed {seed:#x}");
    for locale in locales {
        let counts = tally.locales.get(locale).copied().unwrap_or_default();
        println!(
            "{test}: {locale}: {} hard and {} soft differences, {} refusals of the option parser \
             answered by both programs, {} of them in every byte",
            counts.hard, counts.soft, counts.refusals, counts.alike
        );
    }
    let refusals = tally.locales.values().map(|c| c.refusals).sum::<usize>();
    let alike = tally.locales.values().map(|c| c.alike).sum::<usize>();
    println!(
        "{test}: total: {} hard and {} soft differences, beside {refusals} refusals of the option \
         parser, of which {alike} answered in every byte",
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
        "{test}: {0} hard differences stand in the OPT lines above, where the status, a byte of \
         the answer, a byte of the file of `-o`, every byte of the report of a refusal of the \
         option parser or the class of a message differs from the reference; {test} asks for none \
         (the seed is {seed:#x})",
        tally.hard
    );
    assert_eq!(
        tally.soft, 0,
        "{test}: {0} soft differences stand in the OPT lines above, where both programs failed \
         and only the words differ; {test} asks for none (the seed is {seed:#x})",
        tally.soft
    );
}

/// What one drawn case left for the report of its run.
struct Drawn {
    /// One report for each difference the case left, each with the locale and the kind it came
    /// from.
    findings: Vec<(&'static str, &'static str, String)>,
    /// For every locale in which both programs wrote the report of a refusal of the option parser,
    /// whether the two reports agreed in every byte.
    refusals: Vec<(&'static str, bool)>,
}

/// `run_case` compares both programs on case `index` of `seed` in every locale, and returns one
/// report for each difference it found, each with the locale and the kind it came from, beside the
/// answer of every locale that reached a refusal of the option parser.
fn run_case(index: usize, seed: u64, locales: &[&'static str]) -> Drawn {
    let plan = draw(index as u64, seed);
    let mut drawn = Drawn {
        findings: Vec::new(),
        refusals: Vec::new(),
    };
    for &locale in locales {
        let case = plan.case(locale);
        let answered = answers("options", &case);
        match answered.refusal {
            Refusal::NotBoth => {}
            Refusal::Alike => drawn.refusals.push((locale, true)),
            Refusal::Apart => drawn.refusals.push((locale, false)),
        }
        // Every byte of the report of a refusal of the option parser is compared, whatever the
        // expectation of the case, so a report whose bytes stand apart from the bytes of the
        // reference is a finding `ssort` owes an answer for, of the same kind as a wrong status or
        // a wrong byte of the answer.
        let kind = match answered.refusal {
            Refusal::Apart => Kind::Refused,
            Refusal::NotBoth | Refusal::Alike => match answered.kind {
                Some(kind) => kind,
                None => continue,
            },
        };
        drawn.findings.push((
            locale,
            kind.name(),
            format!(
                "OPT|{}|{index}|{locale}|args={:?}|tags={:?}|stdin={}|files={:?}|{}",
                kind.name(),
                plan.args,
                plan.tags,
                plan.stdin.as_deref().map_or_else(
                    || "none".to_string(),
                    |bytes| common::report_bytes(bytes, Some(120)),
                ),
                plan.files
                    .iter()
                    .map(|(name, bytes)| (
                        String::from_utf8_lossy(name).into_owned(),
                        common::report_bytes(bytes, Some(120)),
                    ))
                    .collect::<Vec<_>>(),
                finding(&case, kind, false, &answered),
            ),
        ));
    }
    drawn
}

/// Every drawn refusal of the option parser answered in every byte, on both seeds and in both
/// locales, so the drawn comparison reads a report of a refusal whole: the status, the bytes of
/// standard output, the bytes of the file of `-o` and every byte of standard error but the name of
/// the program, which the harness writes as `sort` in both reports. The usage paragraph of a
/// refusal stands inside the comparison. A report that differs from the report of the reference
/// is a finding of kind `Refused`, which weighs as much as a wrong status.
#[test]
fn drawn_options_answer_like_the_reference_in_the_two_locales() {
    compare_drawn("options", SEED, CASES);
}

#[test]
#[ignore = "a large count of command lines of a second seed, run with --ignored when a machine \
            may spend half an hour"]
fn many_drawn_options_of_the_second_seed_answer_like_the_reference_in_the_two_locales() {
    compare_drawn("options-wide", SEED_B, WIDE);
}

/// The draw has to reach every shape it says it draws, or a run of thousands of command lines
/// could pass on a shape it never entered.
#[test]
fn the_draw_reaches_every_shape_of_the_command_line_and_every_kind_of_input() {
    let mut families: BTreeSet<String> = BTreeSet::new();
    let mut shapes: BTreeSet<String> = BTreeSet::new();
    let mut starts: BTreeSet<String> = BTreeSet::new();
    let mut samples: Vec<String> = Vec::new();
    let mut screens = 0;
    let mut refusals = 0;
    let mut compared = 0;
    let mut behind = 0;
    let mut nothing = 0;
    let mut dashed = 0;
    for index in 0..4_000_u64 {
        let plan = draw(index, SEED);
        families.insert((*plan.tags.first().copied().unwrap_or_default()).to_string());
        for tag in &plan.tags {
            shapes.insert((*tag).to_string());
        }
        if plan.tags.first().copied() == Some("prefix") {
            // A word of the cut-short family reaches the parser of a long name only behind two
            // dashes. A name without the dashes is an operand to both programs.
            dashed += usize::from(
                plan.args
                    .iter()
                    .any(|word| word.strip_prefix("--").is_some_and(|name| !name.is_empty())),
            );
            if samples.len() < 6 {
                samples.push(plan.args.join(" "));
            }
        }
        screens += usize::from(plan.expect == Expect::Status);
        refusals += usize::from(plan.wrong);
        compared += usize::from(!plan.wrong && plan.expect == Expect::Equal);
        behind += usize::from(plan.tags.contains(&"behind-option"));
        nothing += usize::from(plan.tags.contains(&"start-of-nothing"));
        for arg in &plan.args {
            // The start of a word behind two dashes, with a value behind an equal sign cut off.
            let Some(word) = arg.strip_prefix("--") else {
                continue;
            };
            let word = word.split('=').next().unwrap_or_default();
            let short = !word.is_empty()
                && word.len() <= 2
                && word
                    .bytes()
                    .all(|letter| letter.is_ascii_lowercase() || letter == b'-');
            if short {
                starts.insert(word.to_string());
            }
        }
    }
    println!(
        "draw-reach: {behind} of the 4000 command lines of the seed let the position form of old \
         `sort` stand in the word that an option reads as its own value"
    );
    println!(
        "draw-reach: {nothing} of the 4000 command lines of the seed take a word that starts no \
         long name, out of the {} distinct starts of one and of two letters behind `--` that the \
         seed draws: {:?}",
        starts.len(),
        starts.into_iter().collect::<Vec<_>>()
    );
    println!(
        "draw-reach: {dashed} of the 4000 command lines of the seed hold a name of an option behind \
         two dashes"
    );
    println!("draw-reach: first command lines of the cut-short family: {samples:?}");
    for family in [
        "prefix", "word", "twice", "value", "joined", "screen", "legacy",
    ] {
        assert!(
            families.contains(family),
            "no drawn case took the shape {family}"
        );
    }
    for shape in ["nothing", "one-line", "few-lines", "many-lines", "merge"] {
        assert!(
            shapes.contains(shape),
            "no drawn case read an input of {shape}"
        );
    }
    assert!(
        dashed > 100,
        "the draw too rarely puts a name of an option behind two dashes: only {dashed} of 4000, \
         where a name without the two dashes is an operand to both programs and no option"
    );
    assert!(
        nothing > 10,
        "the draw too rarely takes a word that starts no long name: only {nothing} of 4000"
    );
    assert!(
        shapes.contains("behind-option"),
        "no drawn case let the position form of old `sort` stand in the word that an option reads \
         as its own value"
    );
    assert!(
        behind > 20,
        "the draw too rarely lets the position form of old `sort` stand in the word that an option \
         reads as its own value: only {behind} of 4000"
    );
    assert!(screens > 20, "the draw too rarely asks for the screen");
    assert!(
        refusals > 250,
        "the draw too rarely asks for a word both parsers stop on: only {refusals} of 4000"
    );
    assert!(
        compared > 1_500,
        "the draw too rarely compares a whole answer: only {compared} of 4000 cases"
    );
}

/// The screen of either program is what the README states about its own words, so the drawn cases
/// of `--help` and `--version` compare their status alone. What stays open here is that the screen
/// really goes to standard output and nothing to standard error, wherever the request for it stands
/// among the other words. A wrong word before the request is the word both parsers stop on, and no
/// screen is to be had from either program, so those lines are compared between the two programs
/// instead of asked for a screen.
#[test]
fn the_help_and_the_version_of_either_program_reach_standard_output_beside_another_word() {
    let screens: [&[&str]; 6] = [
        &["--help", "--nope"],
        &["--help", "nope.txt"],
        &["--help", "--"],
        &["--version", "--nope"],
        &["--version", "--"],
        &["--version", "nope.txt"],
    ];
    for args in screens {
        for program in [common::ssort(), common::uutils()] {
            let folder = common::folder("the_screen_of_the_program", "screen");
            let output = common::command(&program, args, folder.path())
                .output()
                .unwrap_or_else(|error| panic!("{program} {args:?}: {error}"));
            assert!(
                output.status.success(),
                "{program} {args:?}: the screen ended with {:?}",
                output.status
            );
            assert!(
                !output.stdout.is_empty(),
                "{program} {args:?}: the screen wrote nothing to standard output"
            );
            assert!(
                output.stderr.is_empty(),
                "{program} {args:?}: the screen wrote {} to standard error",
                String::from_utf8_lossy(&output.stderr)
            );
        }
    }
    let refused_first: [&[&str]; 4] = [
        &["--nope", "--help"],
        &["--nope", "--version"],
        &["--sort=bad", "--help"],
        &["-y", "--version"],
    ];
    for args in refused_first {
        let answers = [
            screen_or_not(&common::ssort(), args),
            screen_or_not(&common::uutils(), args),
        ];
        assert_eq!(
            answers[0], answers[1],
            "a wrong word before the request for the screen: {args:?} answered {} for ssort and \
             {} for uutils",
            answers[0], answers[1],
        );
    }
}

/// `screen_or_not` returns what a run answered to `args`: its status, whether it wrote any byte of
/// standard output, and the words of standard error with the name of the program taken out.
fn screen_or_not(program: &Program, args: &[&str]) -> String {
    let folder = common::folder("a_screen_behind_a_wrong_word", "screen");
    let output = common::command(program, args, folder.path())
        .output()
        .unwrap_or_else(|error| panic!("{program} {args:?}: {error}"));
    format!(
        "status {:?}, stdout {}, stderr {:?}",
        output.status.code(),
        if output.stdout.is_empty() {
            "nothing"
        } else {
            "words"
        },
        common::normalize(&output.stderr)
            .lines()
            .next()
            .unwrap_or_default(),
    )
}

/// The folder of `-T` that counts is the last one the command line names: the reference reads one
/// name for the whole run, so a run whose first `-T` names a folder that is not there owes no
/// words about it at all.
#[test]
fn the_last_temporary_directory_is_the_one_the_run_asks_for() {
    let big: Vec<u8> = (0..4_000_u64)
        .flat_map(|index| format!("{:06}\n", (index * 2_654_435_761) % 1_000_000).into_bytes())
        .collect();
    let cases = [
        Case::line(&["-S", "1K", "-T", "opt-noflow", "-T", "opt-t", "opt-big.txt"])
            .file(b"opt-big.txt", &big)
            .folder(b"opt-t"),
        Case::line(&["-S", "1K", "-T", "opt-t", "-T", "opt-noflow", "opt-big.txt"])
            .file(b"opt-big.txt", &big)
            .folder(b"opt-t"),
        Case::line(&[
            "-S",
            "1K",
            "--temporary-directory=opt-noflow",
            "--temporary-directory",
            "opt-t",
            "opt-big.txt",
        ])
        .file(b"opt-big.txt", &big)
        .folder(b"opt-t"),
        Case::line(&[
            "-S",
            "1K",
            "-T",
            "opt-noflow",
            "-T",
            "opt-t",
            "-m",
            "opt-p1.txt",
        ])
        .file(b"opt-p1.txt", MERGE_PARTS[0].1)
        .folder(b"opt-t"),
    ];
    common::check(
        "the_last_temporary_directory_is_the_one_the_run_asks_for",
        None,
        &cases,
    );
}

/// The empty name of `-T` is no folder name at all, and the reference asks for its temporary
/// files in the folder of the run. A case cannot draw that: the folder of a harness case is there
/// to write in, so both programs answer alike in it. In a folder that takes no file the two
/// answers divide, and this is the smallest command line that shows it.
#[test]
fn the_empty_name_of_a_temporary_directory_is_the_folder_the_run_stands_in() {
    for args in [
        &["-S", "1K", "-T", "", "big.txt"][..],
        &["-S", "1K", "-T", "", "-m", "p1.txt"][..],
    ] {
        let answers = [
            raw_answer(&common::ssort(), args),
            raw_answer(&common::uutils(), args),
        ];
        assert_eq!(
            answers[0], answers[1],
            "the empty name of `-T` in a folder that takes no file: {args:?} answered {} for \
             ssort and {} for uutils",
            answers[0], answers[1],
        );
    }
}

/// A name that is a number from end to end is named by that number in the words of a run, as the
/// reference names the file `+0` by `0` behind the separator of the options: what stands between
/// `cannot read:` and the reason is the number the name reads as, not the bytes a shell was typed
/// with. A name that is no number keeps every byte of it, which is why `+0n` stands here too.
#[test]
fn a_name_that_is_a_number_is_named_by_the_number_it_reads_as() {
    let cases = [
        Case::line(&["--", "+0", NO_SUCH_FILE]),
        Case::line(&["--", "+1.40", NO_SUCH_FILE]),
        Case::line(&["--", "+007", NO_SUCH_FILE]),
        Case::line(&["--", "infinity", NO_SUCH_FILE]),
        Case::line(&["--", "+0n", NO_SUCH_FILE]),
        Case::line(&["--", "1,0", NO_SUCH_FILE]),
    ];
    common::check(
        "a_name_that_is_a_number_is_named_by_the_number_it_reads_as",
        None,
        &cases,
    );
}

/// The position form of old `sort` standing in the word an option reads as the value of the option.
/// The pair of that form becomes the one word `-k` with the definition behind the letter, so the
/// option reads the whole pair and the operand behind the pair stays an operand. The command line
/// of `-o` writes the sorted lines into the file named `-k1` and reads `i.txt`, so the words about
/// file named `1` that is not there belong to an answer that hands the parser two words where one
/// stands. The three command lines of `-T`, `-t` and `--parallel` stand behind an option that
/// refuses a value of a leading dash, and both programs answer with the sentence of the option that
/// took no word.
#[test]
fn the_position_form_of_old_sort_hands_one_word_to_the_option_that_reads_the_word_behind_it() {
    let lines: &[u8] = b"b\na\nc b\n1\n";
    let cases = [
        Case::line(&["-o", "+0.0", "i.txt"]).file(b"i.txt", lines),
        Case::line(&["-T", "+0.0", "i.txt"]).file(b"i.txt", lines),
        Case::line(&["-t", "+0.0", "i.txt"]).file(b"i.txt", lines),
        Case::line(&["--parallel", "+0.0", "i.txt"]).file(b"i.txt", lines),
    ];
    common::check(
        "the_old_position_form_behind_an_option_that_takes_a_word",
        None,
        &cases,
    );
}

/// The first sentence of a refusal names the word that was refused, the option of the word, and the
/// placeholder of the value the option asks for. A drawn case reads a message of a failure as the
/// class of the failure alone, so the placeholder of `--sort` gets a case of the placeholder alone,
/// on the smallest command line that shows the placeholder. The case compares the status, the first
/// sentence, and every byte of the rest of the report: the report of `--sort=bad` holds neither the
/// name of the program nor a usage paragraph, which are the two parts a comparison takes out of
/// either report, so the bytes the case compares are the bytes of standard error themselves.
#[test]
fn the_first_sentence_of_a_refusal_names_the_option_and_the_placeholder_of_its_value() {
    let args = &["--sort=bad"][..];
    let ours = refusal(&common::ssort(), args);
    let reference = refusal(&common::uutils(), args);
    assert_eq!(
        ours.0, reference.0,
        "the status of the refusal of {args:?}: {} against {}",
        ours.0, reference.0
    );
    assert_eq!(
        first_line(&ours.1),
        first_line(&reference.1),
        "the first sentence of the refusal of {args:?}: {:?} against {:?}",
        first_line(&ours.1),
        first_line(&reference.1)
    );
    assert_eq!(
        ours.1, reference.1,
        "the whole report of the refusal of {args:?}: {:?} against {:?}",
        ours.1, reference.1
    );
}

/// The refusal of a count of no byte is the sentence that says an option asked for a word and got
/// none, which is another kind of wrong word than the word that is no count. A drawn case reads the
/// message of a failure as the class of the failure alone, so the case of `--parallel` holds the
/// whole sentence of the refusal beside the status. `--parallel` of the word of no byte is the
/// smallest command line that shows the refusal, and there both programs word every byte of the
/// message alike.
#[test]
fn the_refusal_of_a_count_of_no_byte_names_the_option_that_took_no_word() {
    let args = &["--parallel", ""][..];
    let ours = refusal(&common::ssort(), args);
    let reference = refusal(&common::uutils(), args);
    assert_eq!(
        ours.0, reference.0,
        "the status of the refusal of {args:?}: {} against {}",
        ours.0, reference.0
    );
    assert_eq!(
        ours.1, reference.1,
        "the words of the refusal of {args:?}: {:?} against {:?}",
        ours.1, reference.1
    );
}

/// Every arm of the report of a refused command line gets one byte-for-byte case here, on the
/// smallest command line that walks the arm: both programs run with standard error in a file and no
/// byte on standard input, in both locales, and the whole report is compared beside the status. The
/// arms of `ssort` stand in `src/refusal.rs` of that program, the arms of the reference in
/// `clap_localization.rs` of `uucore`, one arm of each for each kind of wrong word. Both locales
/// matter, because the reference looks every sentence of its report up in a message catalog of the
/// locale of the run and falls back on the English catalog where the locale names none.
///
/// Two parts of a report stand outside the comparison. The name of the program is `ssort` in the
/// one report and `sort` in the other, which the README of `ssort` states. The usage paragraph
/// stays inside the comparison: in both programs the usage line of a refusal holds one list of
/// operands behind the name of the program, and the harness writes the name as `sort`. Three arms
/// print what `clap` renders: the arm of a wrong count of values writes the whole render, the arm
/// of a word that names no option takes the tip lines out of the render, and the arm of a kind
/// that the reference gives no arm takes the first line out of the render. The bytes of the three
/// arms follow the release of `clap` of the program that wrote the report. Every byte of the rest
/// of every report is compared.
///
/// Two arms write on standard output instead of standard error, the help screen and the version, and
/// the bytes of a screen belong to the program that shows them, as the same row of the README
/// states. Those two cases ask for the status of the run and for no byte of standard error;
/// [`the_help_and_the_version_of_either_program_reach_standard_output_beside_another_word`] reads
/// the screens themselves. One arm has no case, the arm of an option that the command line left
/// out: every option of `ssort` is optional, so no command line walks that arm in either program.
#[test]
fn every_arm_of_the_report_of_a_refused_command_line_writes_the_bytes_of_the_reference() {
    let cases: [(&str, &[&[u8]]); 16] = [
        ("the help screen", &[b"--help"]),
        ("the version", &[b"--version"]),
        (
            "a long name of no option, far from every name of one",
            &[b"--nope"],
        ),
        (
            "a long name of no option that stands beside a name of one",
            &[b"--reverseee"],
        ),
        ("a letter of no option", &[b"-Q"]),
        (
            "a letter of no option inside a cluster of letters of one",
            &[b"-dszQ"],
        ),
        ("a word of three dashes", &[b"---"]),
        ("a long name of no option before an equal sign", &[b"--=x"]),
        (
            "a word that no list of words of `--sort` holds",
            &[b"--sort=bad"],
        ),
        (
            "a word that no list of words of `-c` holds",
            &[b"--check=bad"],
        ),
        (
            "an option that took no word behind an equal sign",
            &[b"--check="],
        ),
        (
            "a word that the parser of `--parallel` refuses",
            &[b"--parallel=0"],
        ),
        (
            "an option that reads a count of no word behind it",
            &[b"--parallel"],
        ),
        (
            "a word behind an option that takes no word",
            &[b"--reverse=x"],
        ),
        (
            "a word behind the request for the help screen",
            &[b"--help=x"],
        ),
        (
            "a word of no UTF-8 text behind an equal sign",
            &[b"--sort", &[0xff]],
        ),
    ];
    for (arm, words) in cases {
        let line = words
            .iter()
            .map(|word| format!("{:?}", String::from_utf8_lossy(word)))
            .collect::<Vec<_>>()
            .join(" ");
        for locale in [LOCALE_C, LOCALE_UTF8] {
            let ours = raw_refusal(&common::ssort(), words, locale);
            let reference = raw_refusal(&common::uutils(), words, locale);
            assert_eq!(
                ours.0, reference.0,
                "the status of the refusal of {arm}, command line {line} in {locale}: {} against \
                 {}",
                ours.0, reference.0
            );
            assert_eq!(
                ours.1, reference.1,
                "the report of the refusal of {arm}, command line {line} in {locale}: {:?} against \
                 {:?}",
                ours.1, reference.1
            );
        }
    }
}

/// `refusal` runs `args` of `program` in the C locale, in a folder that holds no file and with no
/// byte to read on standard input, and returns what a refusal owes: the status of the run as the
/// harness words the status, beside the whole report of standard error in the reading of a
/// comparison.
fn refusal(program: &Program, args: &[&str]) -> (String, String) {
    let words: Vec<&[u8]> = args.iter().map(|arg| arg.as_bytes()).collect();
    raw_refusal(program, &words, LOCALE_C)
}

/// `raw_refusal` runs the words `words` of `program` in the locale `locale`, in a folder that holds
/// no file and with no byte to read on standard input, and returns what a refusal owes: the status
/// of the run as the harness words the status, beside the whole report of standard error with every
/// program name written as `sort` and with every usage paragraph kept whole. In both programs the
/// usage line of a refusal of the option parser holds one list of operands behind the name of the
/// program, so the usage paragraph of a refusal stands inside the comparison. The words of
/// `words` are bytes, so a case can hand either program a word of no UTF-8 text, which no word of a
/// Rust text literal holds.
fn raw_refusal(program: &Program, words: &[&[u8]], locale: &str) -> (String, String) {
    let folder = common::folder("a_refusal_of_the_option_parser", "refusal");
    let args: Vec<OsString> = words
        .iter()
        .map(|word| OsString::from_vec(word.to_vec()))
        .collect();
    let output = common::command(program, &[], folder.path())
        .args(&args)
        .env("LC_ALL", locale)
        .stdin(std::process::Stdio::null())
        .output()
        .unwrap_or_else(|error| panic!("{program} {words:?}: {error}"));
    let status = format!(
        "status {:?} of signal {:?}",
        output.status.code(),
        output.status.signal()
    );
    (status, common::normalize(&output.stderr))
}

/// Three wrong words, each scored alike against two long names of the reference. The name that a
/// program defines last wins the tie, and the two programs define the options in different
/// orders. `--r` and `--v` tie between `reverse` and `version`, and `--no` ties between
/// `ignore-case` and `random-sort`. The whole report of both programs stands in the comparison,
/// the usage paragraph included.
#[test]
fn a_wrong_word_that_two_long_names_score_alike_takes_the_argument_of_the_tip_of_the_reference() {
    for word in ["--r", "--v", "--no"] {
        for locale in [LOCALE_C, LOCALE_UTF8] {
            let ours = raw_refusal(&common::ssort(), &[word.as_bytes()], locale);
            let reference = raw_refusal(&common::uutils(), &[word.as_bytes()], locale);
            assert_eq!(
                ours.0, reference.0,
                "the status of the refusal of {word} in {locale}: {} against {}",
                ours.0, reference.0
            );
            assert!(
                ours.1.contains("tip: a similar argument exists:"),
                "the refusal of {word} in {locale} holds no tip about a similar argument: {ours:?}",
            );
            assert_eq!(
                ours.1, reference.1,
                "the report of the refusal of {word} in {locale}: {:?} against {:?}",
                ours.1, reference.1
            );
        }
    }
}

/// Every start of one and of two letters behind two dashes, over the letters `a` to `z` and the
/// dash, is a word that the option parser of both programs stops on or reads as an option.
/// The whole report of both programs stands in the comparison, in both locales, with the name of
/// the program written as `sort` and with the usage paragraph kept whole, beside the status.
///
/// The run takes 756 words in each of the two locales on both programs, which is more than ten
/// seconds of runs, so the case waits for `--ignored`.
#[test]
#[ignore = "756 wrong words in both locales on both programs, run with --ignored when a machine \
            may spend a few minutes"]
fn every_start_of_one_and_of_two_letters_behind_two_dashes_answers_with_the_report_of_the_reference()
 {
    let mut words: Vec<String> = Vec::new();
    let mut letters: Vec<char> = ('a'..='z').collect();
    letters.push('-');
    for &first in &letters {
        words.push(format!("--{first}"));
        for &second in &letters {
            words.push(format!("--{first}{second}"));
        }
    }
    let workers = WORKERS.min(words.len());
    let chunk = words.len().div_ceil(workers);
    let parts: Vec<Vec<String>> = thread::scope(|scope| {
        let joins: Vec<_> = (0..workers)
            .map(|worker| {
                let from = (worker * chunk).min(words.len());
                let to = (from + chunk).min(words.len());
                let words = &words;
                scope.spawn(move || {
                    let wrong: Vec<String> = words[from..to]
                        .iter()
                        .flat_map(|word| {
                            [LOCALE_C, LOCALE_UTF8]
                                .into_iter()
                                .map(move |locale| (word, locale))
                        })
                        .filter_map(|(word, locale)| {
                            let bytes: &[u8] = word.as_bytes();
                            let ours = raw_refusal(&common::ssort(), &[bytes], locale);
                            let reference = raw_refusal(&common::uutils(), &[bytes], locale);
                            (ours != reference).then(|| {
                                format!(
                                    "{word} in {locale}: status {} against {}, report {:?} against \
                                     {:?}",
                                    ours.0, reference.0, ours.1, reference.1
                                )
                            })
                        })
                        .collect();
                    wrong
                })
            })
            .collect();
        joins.into_iter().map(|join| join.join().unwrap()).collect()
    });
    let wrong: Vec<String> = parts.into_iter().flatten().collect();
    assert!(
        wrong.is_empty(),
        "{} of the {} starts of one and of two letters behind `--` answered with another report \
         than the reference:\n{}",
        wrong.len(),
        words.len(),
        wrong.join("\n")
    );
}

/// `first_line` returns the first line of `words`, which is the sentence that names a refusal.
fn first_line(words: &str) -> &str {
    words.lines().next().unwrap_or_default()
}

/// `raw_answer` runs `args` of `program` in a folder that holds the input of 4000 lines of digits
/// and the one part of a merge, with the bits that let no file be made in it, and returns what the
/// run answered: the status, the bytes of standard output, and whether it wrote any words at all.
fn raw_answer(program: &Program, args: &[&str]) -> String {
    let folder = common::folder("the_empty_name_of_T", "raw");
    let big: Vec<u8> = (0..4_000_u64)
        .flat_map(|index| format!("{:06}\n", (index * 2_654_435_761) % 1_000_000).into_bytes())
        .collect();
    std::fs::write(folder.path().join("big.txt"), &big).unwrap();
    std::fs::write(folder.path().join("p1.txt"), MERGE_PARTS[0].1).unwrap();
    let words: Vec<OsString> = args.iter().map(OsString::from).collect();
    set_folder_bits(folder.path(), 0o555);
    let output = program
        .command()
        .args(&words)
        .current_dir(folder.path())
        .stdin(std::process::Stdio::null())
        .output()
        .unwrap_or_else(|error| panic!("{program} {args:?}: {error}"));
    set_folder_bits(folder.path(), 0o755);
    format!(
        "status {:?} of signal {:?}, stdout {:?}, stderr {}",
        output.status.code(),
        output.status.signal(),
        output.stdout,
        if output.stderr.is_empty() {
            "nothing"
        } else {
            "words"
        },
    )
    .replace("ssort:", "sort:")
}

/// `set_folder_bits` gives the folder the permission bits `mode`, which is how the case of the
/// empty name of `-T` stands in a folder that takes no file.
fn set_folder_bits(path: &Path, mode: u32) {
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode))
        .unwrap_or_else(|error| panic!("{path:?}: {error}"));
}

/// The separators that are no UTF-8 text at all, and the two characters `\0` that name the zero
/// byte, cannot stand in a word of the draw, which holds text. These are the smallest command
/// lines that show them, each run on both programs with its bytes kept whole. A separator of one
/// zero byte is not among them: a word of a command line ends at a zero byte, so no program can
/// be handed one, which is why [OsString::from_vec] of that byte is refused by the parser of both.
#[test]
fn a_separator_that_is_no_utf8_text_answers_like_the_reference() {
    for separator in [&[0xff_u8][..], &[0xc3], b"ab", b"\\0", b"\xff\xff"] {
        let answer = [
            raw_separator_answer(&common::ssort(), separator),
            raw_separator_answer(&common::uutils(), separator),
        ];
        assert_eq!(
            answer[0],
            answer[1],
            "the separator {:?}: {} against {} (the command line is `-t <bytes> big.txt`)",
            String::from_utf8_lossy(separator),
            answer[0],
            answer[1],
        );
    }
}

/// `raw_separator_answer` runs `-t <bytes> big.txt` of `program` in a folder holding the input,
/// and returns the status, the bytes of standard output, and the words of standard error with the
/// name of the program taken out.
fn raw_separator_answer(program: &Program, separator: &[u8]) -> String {
    let folder = common::folder("a_separator_of_raw_bytes", "raw");
    std::fs::write(folder.path().join("big.txt"), b"b\na\n").unwrap();
    let args: Vec<OsString> = [
        OsString::from("-t"),
        OsString::from_vec(separator.to_vec()),
        OsString::from("big.txt"),
    ]
    .to_vec();
    let output = program
        .command()
        .args(&args)
        .current_dir(folder.path())
        .stdin(std::process::Stdio::null())
        .output()
        .unwrap_or_else(|error| panic!("{program} {separator:?}: {error}"));
    let words = common::normalize(&output.stderr);
    format!(
        "status {:?} of signal {:?}, stdout {:?}, stderr {words:?}",
        output.status.code(),
        output.status.signal(),
        output.stdout,
    )
}
