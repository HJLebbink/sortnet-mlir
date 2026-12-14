//! Random command lines and random inputs, run on the `sort` of uutils and on `ssort`.
//!
//! The ported tests of `uutils_sort.rs` cover the command lines that uutils tests.
//! These tests cover the rest: every case draws a command line from the option set of
//! `ssort --help` and an input from a small alphabet, runs both programs on it, and
//! compares the status, the bytes of the standard output and of the file of `-o`, and
//! the class of the message on standard error. The words of two failures need not
//! agree: a wrong command line is worded by `clap`, and a disorder note of `-c` names
//! the line as the bytes or the number the program read from it. The own order of `-R`
//! compares as a set of lines, and the orders whose result the design decision D30
//! names open compare only as far as it leaves them open.
//!
//! Every choice comes from `Rng` of `sortnet-testkit`, the one seeded generator of the
//! project (`docs/design-rules.md` rule 12). The case with index `i` is a pure function
//! of the seed of its run and `i`, so a reported case repeats when it is drawn again,
//! whatever the count of cases and the count of workers of a run.
//!
//! A reported line starts with `FZ|kind|index|locale`, so that a run of many cases can
//! be counted and sorted by its kind, and every count of findings names its locale.
//!
//! The default run compares every case in the two locales that the file holds for every
//! run, and draws its lines from the pools of plain line pieces. A run of `--ignored`
//! takes both wider: it compares every case in every locale of [`OTHER_LOCALES`] that the
//! system holds besides, and draws part of its lines out of [`SCRIPTS`], the letters that
//! such a locale orders by more than the bytes of the line.
//!
//! The run of the shapes keeps the two locales of every run and draws the words of its
//! command lines the same way, while its inputs come out of [`Shape`] and [`Naming`]: the
//! shapes of a real input that stresses a sort beyond the words of its lines, such as a line
//! bigger than a buffer, a file of carriage returns, nothing at all among files that hold
//! lines, and one file named twice. A report names the shapes of its case beside its bytes.

#![cfg(target_os = "linux")]

use std::collections::{BTreeMap, BTreeSet};

use sortnet_testkit::Rng;

#[allow(dead_code, unreachable_pub)]
mod common;

use common::{
    Case, Expect, Kind, LOCALE_C, LOCALE_UTF8,
    draw::{below, case_rng, chance, pick},
    drift, key_letters, locale_ready, orders_the_line_by_case,
    report::{Budget, Report, Tally, Verdict, on_workers},
    words_shape,
};

/// The seed every case of the default run draws from. A case mixes the seed with its index.
const SEED: u64 = 0x534F_5254_5445_5354;

/// The seed of the second large run.
const SEED_B: u64 = 0x4C69_6E65_7341_4243;

/// The seed of the third large run.
const SEED_C: u64 = 0x4D61_726B_7341_7263;

/// The seed of the fourth large run.
const SEED_D: u64 = 0x4261_7463_6841_4465;

/// The seed of the fifth large run.
const SEED_E: u64 = 0x4D65_7267_6545_4647;

/// The seed of the sixth large run.
const SEED_F: u64 = 0x5370_696C_6C46_4748;

/// The seed of the first large run of the shape draw.
const SEED_G: u64 = 0x5368_6170_6547_4142;

/// The seed of the second large run of the shape draw.
const SEED_H: u64 = 0x5368_6170_6548_4344;

/// The seed of the third large run of the shape draw.
const SEED_I: u64 = 0x5368_6170_6549_4546;

/// The count of command lines of the default run, each in the two locales of every run.
const CASES: usize = 300;

/// The count of command lines of the shape run that `cargo test` starts.
const SHAPED: usize = 200;

/// The count of command lines one ignored run of the shape draw draws.
const SHAPED_WIDE: usize = 3_000;

/// The count of command lines the reach sweep draws, every one of them without a program run.
const MANY: usize = 20_000;

/// The count of command lines an ignored run draws, each of them read in every locale the
/// system holds. Eight locales per command line mean that 6 000 lines already cost about as
/// many program runs as 20 000 lines in the two locales that every run uses.
const WIDE: usize = 6_000;

/// The workers one run spreads the cases over.
const WORKERS: usize = 8;

/// The reports one run prints for the hard kinds, while it counts all of them.
const MAX_PRINT: usize = 150;

/// The soft reports one run prints, while it counts all of them.
const MAX_SOFT_PRINT: usize = 20;

/// The locales of [`OTHER_LOCALES`] in which `ssort` and uutils read a number of `-n` in two
/// ways. The comma is the decimal sign of these four, so `ssort` reads every line as the
/// locale writes it. uutils first reads a line without a letter as a `C` float, and so
/// `1.5` is 15 in `de_DE` and `es_ES`, where the full stop groups, and `.5` is no number in
/// `fr_FR` and `ru_RU`. A line then stands in another place in each program, and a line
/// never changes. `docs/design.md` lists the difference, and the test
/// `the_number_of_a_locale_is_the_number_its_own_reader_reads` pins both readings.
const DECIMAL_COMMA: &[&str] = &["de_DE.UTF-8", "es_ES.UTF-8", "fr_FR.UTF-8", "ru_RU.UTF-8"];

/// The locales that an ignored run adds to the two above, each one skipped where the system
/// holds no such locale. Every one of them orders the letters of [`SCRIPTS`] by more than the
/// bytes of the line: the sharp s and the digraph `ss` in German, the eñe in Spanish, the
/// accents in French, the Cyrillic letters in Russian, the kana and the kanji in Japanese,
/// and the pinyin reading of the kanji in Chinese. A run names the locales it ran and the
/// locales it skipped.
const OTHER_LOCALES: &[&str] = &[
    "de_DE.UTF-8",
    "es_ES.UTF-8",
    "fr_FR.UTF-8",
    "ja_JP.UTF-8",
    "ru_RU.UTF-8",
    "zh_CN.UTF-8",
];

/// The names of the input files a case may write into its folder. A merge takes the first
/// eight of them.
const IN_NAMES: &[&str] = &[
    "fz-in.txt",
    "fz-a.txt",
    "fz-b.txt",
    "fz-c.txt",
    "fz-d.txt",
    "fz-e.txt",
    "fz-f.txt",
    "fz-g.txt",
];

/// The orders of a whole line, as the options name them. The empty word asks for none.
const ORDERS: &[&str] = &[
    "",
    "",
    "",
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
    "--sort=general-numeric",
    "--sort=human-numeric",
    "--sort=month",
    "--sort=numeric",
    "--sort=version",
    "--sort=random",
];

/// The separators of `-t`, valid and not. The two characters `\0` name the zero byte, and
/// the two characters `\n` name a backslash and an `n`. A separator of one character that
/// is not one byte, as `é` and `€` are, is answered where it is read.
const SEPARATORS: &[&str] = &[
    ":", ",", "|", "\t", " ", "x", "\\0", "é", "", "ab", "-", "\\n", "\\", "€",
];

/// The names of the file of `-o`. Only `fz-in.txt` names an input, the rest naming files
/// that no operand of the case holds.
const OUT_NAMES: &[&str] = &[
    "fz-out.txt",
    "out",
    "fz-in.txt",
    "fz-result.dat",
    "fz-out2.txt",
    "out.bin",
];

/// The ways of naming the file of `-o`, the long one as often as the short one.
const OUT_FLAGS: &[&str] = &["-o", "-o", "--output"];

/// The folders of `-T`. `noflow` is the one that is not there, and the two below `fz-temp`
/// are made by the case.
const TEMP_DIRS: &[&str] = &[
    ".",
    "./fz-temp",
    "fz-temp",
    "fz-temp/deep",
    "fz-temp/deep/under",
    "noflow",
];

/// The values of `--batch-size` of a merge, which has more inputs than a pass takes. A
/// merge of `--debug` is drawn only where a pass takes every one of its files, because
/// uutils writes the marking lines of a pass into the temporary files of the next pass and
/// marks them again there.
const MERGE_BATCH_SIZES: &[usize] = &[2, 3, 4];

/// The values of `-S`.
const BUFFER_SIZES: &[&str] = &["1", "32", "64", "512", "1K", "64K", "1M", "0", "x", "50%"];

/// The values of `--parallel`.
const PARALLELS: &[&str] = &["1", "2", "8", "0", "x"];

/// The values of `--batch-size`.
const BATCH_SIZES: &[&str] = &["2", "3", "1", "0", "x"];

/// The options of the reference that a key may carry.
const KEY_LETTERS: &[u8] = b"MbdfhnRrV";

/// The options that only `ssort` reads per key, to probe the answer uutils gives.
const EXTRA_KEY_LETTERS: &[u8] = b"ghi";

/// The pools of line pieces for the orders that read numbers.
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
    b"100000000000000000000000",
    b"3 ",
    b" 4",
];
const SIGNS: &[&[u8]] = &[
    b"-", b"+", b"", b"--", b"-+", b" -1", b"+ 2", b"NaN", b"inf",
];
const DECIMALS: &[&[u8]] = &[
    b"1.5", b"-2.25", b".5", b"0.0", b"1,5", b"-,5", b"1.2.3", b"1e3", b"1E-2", b"5.", b",",
    b"1,000.5", b"1.000,5", b"0,00", b"1e", b".",
];
const HUMAN: &[&[u8]] = &[
    b"1K", b"1k", b"2G", b"1M", b"1Mi", b"1023", b"0K", b"-1K", b"1 PiB", b"3T", b"1024k", b"1Y",
    b"1.5K", b"5B", b"1KB", b"1e3K",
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
    b"ja",
    b"jx",
    b"",
    b" Jun",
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
    b"1..2",
    b"1.2.3.4.5",
];
const WORDS: &[&[u8]] = &[
    b"apple",
    b"Apple",
    b"ape",
    b"banana",
    b"BANANA",
    b"\xc3\xa9clair",
    b"\xc3\x89clair",
    b"\xc3\xbcber",
    b"uber",
    b"zoo",
    b"a b",
    b"a  b",
    b"x\ty",
    b"A",
    b"z",
    b"\xc3\x84pfel",
];
/// The lines of the case that draws `-R` on a whole line beside a filter of `-d`, `-f`, `-i` or
/// `-b`. Two lines stand one under a filter that reads the bytes of the two lines as one line:
/// `a` and `A` under `-f`, `a.b`, `ab`, `a-b` and `a b` under `-d`, a line of `a`, a control byte
/// and `b` beside `ab` under `-i`, and a line of two leading blanks beside the line of none under
/// `-b`. The lines differ as bytes, which is the pair that decides the rank the reference draws
/// from the selection of the pair.
const UNDER_FILTER: &[&[u8]] = &[
    b"a", b"A", b"b", b"B", b"c", b"C", b"a.b", b"ab", b"a-b", b"a b", b"a\x01b", b"a\x02b",
    b"\t a", b"  a", b" a", b"x",
];
/// The line pieces of the letters that a locale of [`OTHER_LOCALES`] orders by more than the
/// bytes of the line: the sharp s, the eñe, the `oe` ligature, the accents of French, the
/// Cyrillic letters, the kana and the kanji. Every word stands beside the spelling of the
/// same word without its accents, because a collation calls such a pair one word and the byte
/// order calls them two. The acute of the two decomposed words is the combining one, an `e`
/// followed by U+0301, which the byte order reads as two characters and a collation reads as
/// one letter.
const SCRIPTS: &[&[u8]] = &[
    b"ss",
    b"stra\xc3\x9fe", // straße
    b"strasse",
    b"stra\xc3\x9fen", // straßen
    b"STRASSE",
    b"hei\xc3\x9f", // heiß
    b"heiss",
    b"wei\xc3\x9f", // weiß
    b"weis",
    b"\xc3\xbcbermorgen", // übermorgen
    b"ubermorgen",
    b"ni\xc3\xb1o", // niño
    b"nino",
    b"\xc3\xb1and\xc3\xba", // ñandú
    b"nandu",
    b"a\xc3\xb1o", // año
    b"ano",
    b"\xc5\x93uvre", // œuvre
    b"oeuvre",
    b"c\xc5\x93ur", // cœur
    b"coeur",
    b"caf\xc3\xa9", // café
    b"cafe",
    b"cr\xc3\xa8me", // crème
    b"creme",
    b"no\xc3\xabl", // noël
    b"noel",
    b"d\xc3\xa9j\xc3\xa0", // déjà
    b"deja",
    b"e\xcc\x81t\xcc\x81e", // ete, each e with a combining acute
    b"ete",
    b"\xc3\xa9t\xc3\xa9", // été, the two letters composed
    b"chile",
    b"cinco",
    b"costa",
    b"llave",
    b"luna",
    b"\xd0\xb5\xd0\xb6",                                 // еж
    b"\xd1\x91\xd0\xb6",                                 // ёж, the same word with io
    b"\xd0\xb8",                                         // i
    b"\xd1\x8b",                                         // the Russian letter after it
    b"\xd0\xbf\xd1\x80\xd0\xb8\xd0\xb2\xd0\xb5\xd1\x82", // privet
    b"\xd0\xb4\xd0\xb0\xd0\xbd\xd0\xbd\xd1\x8b\xd0\xb5", // dannye
    b"\xd0\xb0",                                         // a, the Cyrillic one
    b"a",                                                // a, the Latin one
    b"\xe3\x81\x82",                                     // the first kana of the hiragana order
    b"\xe3\x82\xa2",                                     // the same sound in katakana
    b"\xe3\x81\x82\xe3\x81\x84",                         // ai, hiragana
    b"\xe3\x82\xa2\xe3\x82\xa4",                         // ai, katakana
    b"\xe3\x82\xab",                                     // ka
    b"\xe3\x82\xac",                                     // the same syllable voiced
    b"\xe6\x97\xa5\xe6\x9c\xac",                         // nihon, two kanji
    b"\xe4\xb8\x80",                                     // one
    b"\xe4\xba\x8c",                                     // two
    b"\xe5\x8d\x81",                                     // ten
    b"\xe7\x99\xbe",                                     // hundred
    b"\xe4\xb8\x8a\xe6\xb5\xb7",                         // Shanghai, two kanji
    b"\xe5\x8c\x97\xe4\xba\xac",                         // Peking, two kanji
];

const BLANKS: &[&[u8]] = &[
    b"", b" ", b"  ", b"\t", b" \t ", b"\r", b" \r", b"\x0b", b"\x0c",
];
const HIGH_BYTES: &[&[u8]] = &[
    b"\xff",
    b"\x80a",
    b"a\xff\xfe",
    b"\xc3",
    b"\x01\x02",
    b"\x7f",
    b"\x1b[0m",
    b"\xc2\xa0",
    b"\xff\xff",
    b"a\x80",
];

/// A pool with the partner pool its tokens mix with.
type PoolPair = (&'static [&'static [u8]], &'static [&'static [u8]]);

/// Every pool with a partner it mixes with.
const POOLS: &[PoolPair] = &[
    (DIGITS, SIGNS),
    (DECIMALS, SIGNS),
    (HUMAN, DECIMALS),
    (MONTHS, BLANKS),
    (VERSIONS, WORDS),
    (WORDS, BLANKS),
    (BLANKS, HIGH_BYTES),
    (HIGH_BYTES, WORDS),
];

/// The pools for an order that reads numbers.
const NUMBER_POOLS: &[PoolPair] = &[(DIGITS, SIGNS), (DECIMALS, SIGNS)];

/// The pairs of a wide run: the letters beyond ASCII with a partner of plain line pieces, so
/// that one line holds both kinds and the two orders of them meet in it.
const SCRIPT_PAIRS: &[PoolPair] = &[
    (SCRIPTS, WORDS),
    (WORDS, SCRIPTS),
    (SCRIPTS, BLANKS),
    (SCRIPTS, HIGH_BYTES),
];

/// The percent of the inputs of a wide run that are drawn out of [`SCRIPT_PAIRS`] instead of
/// the pools of the plain run.
const SCRIPT_CHANCE: u64 = 40;

/// The alphabet of the very long lines.
const LONG_ALPHABET: &[u8] = b"ab \t-.0123456789\xc3,";

/// The count of bytes of the long line of [`Shape::Long`]. It stands above every size of
/// [`BUFFER_SIZES`] below `1M`, so that a run holds a line its buffer cannot take whole.
const LONG_LINE: usize = 70 * 1024;

/// The count of bytes of the long line of [`Shape::Enormous`], which only a large run of the
/// shape draw draws.
const ENORMOUS_LINE: usize = 1024 * 1024;

/// The count of lines of [`Shape::Equal`] and [`Shape::LastByte`].
const MANY_LINES: usize = 1_000;

/// The pieces of a line that is nothing but blanks. The vertical tab and the form feed stand
/// here because a field of the one and of the other is a field to both programs, and a
/// carriage return because it is the blank a DOS file puts at the end of every line.
const BLANKS_ONLY: &[&[u8]] = &[
    b" ", b"  ", b"\t", b"\t\t", b" \t ", b"\x0b", b"\x0c", b"\r", b"\r ",
];

/// The bytes that are no UTF-8: a byte above `7F` that begins no sequence, a lead byte with no
/// byte behind it, a continuation byte alone, a surrogate, and a sequence past the last
/// character. A run of [`LOCALE_UTF8`] orders these lines with the collation of the locale,
/// which is read for characters, and a run of [`LOCALE_C`] orders them by their bytes.
const NOT_UTF8: &[&[u8]] = &[
    b"\xff",
    b"\x80",
    b"\xc3",
    b"\xc3\x28",
    b"\xe2\x82",
    b"\xf0\x28\x8c",
    b"\xed\xa0\x80",
    b"\xf4\x90\x80\x80",
    b"\xfe\xff",
    b"\xf5\x80\x80\x80",
    b"\xc2",
    b"\xa0\xc2",
];

/// The bytes the lines of [`Shape::LastByte`] differ in, so that a thousand lines stand in a
/// few groups of lines that are one line.
const LAST_BYTES: &[u8] = b"aAbB1_";

/// The shape of one input of the shape draw. The shapes are the ones of a real input that
/// stresses a sort beyond the words of its lines: a line bigger than a buffer, a line of
/// nothing but blanks, a zero byte inside a line, bytes that are no UTF-8 where the locale
/// reads characters, a file of carriage returns, a last line with no terminator, nothing at all
/// among files that hold lines, and a thousand lines that are equal or differ in their last
/// byte only.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Shape {
    /// One line of [`LONG_LINE`] bytes, beside lines of the pools.
    Long,
    /// One line of [`ENORMOUS_LINE`] bytes. [`draw_from`] names it by this word only where
    /// [`Inputs::Shapes`] allows it, and the file holds the line wherever it was drawn.
    Enormous,
    /// Lines of nothing but blanks.
    Blanks,
    /// A zero byte inside a line of the pools.
    ZeroByte,
    /// Bytes of [`NOT_UTF8`] spliced into lines of the pools.
    NotUtf8,
    /// A carriage return at the end of every line, before its terminator.
    CarriageReturns,
    /// A last line that ends at no terminator.
    NoFinalTerminator,
    /// Nothing at all: the empty file among the files that hold lines.
    Empty,
    /// [`MANY_LINES`] lines that are all one line.
    Equal,
    /// [`MANY_LINES`] lines that differ in their last byte only.
    LastByte,
    /// Lines of the pools, as every other run draws them.
    Pools,
}

impl Shape {
    /// `word` returns the name a run reports this shape by.
    fn word(self) -> &'static str {
        match self {
            Shape::Long => "long-line",
            Shape::Enormous => "enormous-line",
            Shape::Blanks => "blanks",
            Shape::ZeroByte => "zero-in-line",
            Shape::NotUtf8 => "not-utf8",
            Shape::CarriageReturns => "carriage-returns",
            Shape::NoFinalTerminator => "no-final-terminator",
            Shape::Empty => "empty-file",
            Shape::Equal => "equal-lines",
            Shape::LastByte => "last-byte-lines",
            Shape::Pools => "pools",
        }
    }
}

/// The shapes of one input of the shape draw, each standing as often as it should come up.
const SHAPES: &[Shape] = &[
    Shape::Pools,
    Shape::Pools,
    Shape::Pools,
    Shape::Pools,
    Shape::CarriageReturns,
    Shape::CarriageReturns,
    Shape::NoFinalTerminator,
    Shape::NoFinalTerminator,
    Shape::ZeroByte,
    Shape::NotUtf8,
    Shape::Blanks,
    Shape::Equal,
    Shape::LastByte,
    Shape::Empty,
    Shape::Long,
    Shape::Enormous,
];

/// How the operands of a case of the shape draw name the files of its folder.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Naming {
    /// Every file of the case stands once among the operands.
    Once,
    /// One file stands twice, so that the run reads the same bytes for two inputs.
    Twice,
    /// The name of a file that is not there stands among the operands.
    Absent,
    /// The name of a folder stands among the operands, no file of that name being there.
    Folder,
    /// The name `-` stands among the names of the files, so that a standard input is read
    /// beside them.
    StandardInput,
}

impl Naming {
    /// `word` returns the name a run reports this naming by.
    fn word(self) -> &'static str {
        match self {
            Naming::Once => "named-once",
            Naming::Twice => "named-twice",
            Naming::Absent => "named-absent",
            Naming::Folder => "named-folder",
            Naming::StandardInput => "named-standard-input",
        }
    }
}

/// The namings of the operands of a case of the shape draw, each standing as often as it should
/// come up.
const NAMINGS: &[Naming] = &[
    Naming::Once,
    Naming::Once,
    Naming::Twice,
    Naming::Absent,
    Naming::Folder,
    Naming::StandardInput,
];

/// The name of the file that is not there, and the name of the folder that is no file, of
/// [`Naming::Absent`] and [`Naming::Folder`].
const NO_SUCH_FILE: &str = "fz-nope.txt";

/// The folder an operand names where [`Naming::Folder`] stands, made by the case as the folder
/// of a file of its own.
const FOLDER_NAME: &str = "fz-dir";

/// `value` returns the word that follows `word` in `args`, the value of the option `word`
/// names on this command line.
fn value<'a>(args: &'a [String], word: &str) -> Option<&'a str> {
    args.iter()
        .position(|a| a == word)
        .and_then(|at| args.get(at + 1))
        .map(String::as_str)
}

/// One drawn command line with the files its folder needs.
struct Plan {
    args: Vec<String>,
    files: Vec<(Vec<u8>, Vec<u8>)>,
    scripts: Vec<(Vec<u8>, Vec<u8>)>,
    made: Vec<(String, Vec<String>, Vec<u8>)>,
    stdin: Vec<u8>,
    expect: Expect,
    /// How the results compare in a locale of [`DECIMAL_COMMA`]: the same as `expect`,
    /// except that a numeric order of the whole line leaves the order of the lines open.
    expect_with_decimal_comma: Expect,
    /// The command line holds a value that no program accepts for its option, so both
    /// answer with the words that `clap` words for each program on its own.
    refused: bool,
    /// The count of characters a report keeps of one input, result or message. `None` keeps
    /// every character, which is what a report of a small input shows.
    clip: Option<usize>,
    /// The shape of every input the case reads, followed by the naming of its operands. The
    /// run of the pools holds nothing here, every one of its lines coming from those pools.
    shapes: Vec<&'static str>,
}

impl Plan {
    /// `case` returns the harness case of this plan, run in `locale`.
    fn case(&self, locale: &str) -> Case {
        let words: Vec<&str> = self.args.iter().map(String::as_str).collect();
        let mut case = Case::bytes(&words, &self.stdin);
        for (name, content) in &self.files {
            case = case.file(name, content);
        }
        for (name, content) in &self.scripts {
            case = case.script(name, content);
        }
        for (name, made_args, fallback) in &self.made {
            case = case.made_or_fallback(name, made_args, fallback);
        }
        if let Some(bytes) = self.clip {
            case = case.clip_report(bytes);
        }
        if locale != LOCALE_C {
            case = case.var("LC_ALL", locale);
        }
        if DECIMAL_COMMA.contains(&locale) {
            case.expect(self.expect_with_decimal_comma)
        } else {
            case.expect(self.expect)
        }
    }
}

/// The inputs one case draws: the pools of line pieces of every run, or the shapes of a real
/// input with the naming of the operands that goes with them.
#[derive(Clone, Copy)]
enum Inputs {
    /// Lines of the pools of plain line pieces, of every run of this file.
    Pools,
    /// The shapes of [`Shape`], each one among the lines of the two pools, with one of the
    /// namings of [`Naming`] upon the operands. `enormous` says that the report of a case may
    /// name a line of [`ENORMOUS_LINE`] bytes, which only the run that may spend the larger count
    /// of command lines asks for, and only where the case reads files rather than merge them.
    Shapes { enormous: bool },
}

/// `draw` returns the case of index `index`, a pure function of `seed` and the index. A run
/// that asks for the letters beyond ASCII draws part of its lines out of [`SCRIPT_PAIRS`],
/// which mix those letters with the plain line pieces of the pools.
fn draw(index: u64, seed: u64, wide: bool) -> Plan {
    draw_from(index, seed, wide, Inputs::Pools)
}

/// `draw_shapes` returns the case of index `index` of `seed`, its command line drawn as `draw`
/// draws it and its inputs drawn out of [`Shape`] and [`Naming`] instead of out of the pools:
/// the shapes of a real input that stresses a sort, among the lines of those same pools.
fn draw_shapes(index: u64, seed: u64, enormous: bool) -> Plan {
    draw_from(index, seed, false, Inputs::Shapes { enormous })
}

/// `draw_from` returns the case of index `index` of `seed`, whose options are drawn the same way
/// every run draws them and whose inputs come from `inputs`. Every case is a pure function of
/// the seed, the index and the run, so a reported case of one run stands where it stood before.
fn draw_from(index: u64, seed: u64, wide: bool, inputs: Inputs) -> Plan {
    let mut rng = case_rng(seed, index);
    let mut chunks: Vec<Vec<String>> = Vec::new();
    let mut files: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
    let mut scripts: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
    let mut made: Vec<(String, Vec<String>, Vec<u8>)> = Vec::new();

    // The order of the whole line.
    let order = *pick(&mut rng, ORDERS);
    let numeric = order == "-n" || order.ends_with("=numeric");
    let human = order == "-h" || order.ends_with("=human-numeric");
    let month = order == "-M" || order.ends_with("=month");
    let version = order == "-V" || order.ends_with("=version");
    let random = order == "-R" || order.ends_with("=random");
    if !order.is_empty() {
        chunks.push(vec![order.to_string()]);
    }

    // The modifiers that stand on their own. `-u` of a random order asks which line of
    // an equal group stands, and that answer is the order of the program.
    let dictionary = chance(&mut rng, 15);
    let ignore_case = chance(&mut rng, 20);
    let leading_blanks = chance(&mut rng, 20);
    let nonprinting = chance(&mut rng, 8);
    let reverse = chance(&mut rng, 22);
    let stable = chance(&mut rng, 15);
    let unique = chance(&mut rng, 15) && !random;
    let zero_terminated = chance(&mut rng, 15);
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

    // The separator of the fields.
    let separator = chance(&mut rng, 25).then(|| *pick(&mut rng, SEPARATORS));
    if let Some(separator) = separator {
        chunks.push(vec!["-t".to_string(), separator.to_string()]);
    }

    // The keys. A key whose options reverse it names an end: a key of the whole line
    // with an `r` is a point where uutils answers another way on purpose.
    let mut keys: Vec<String> = Vec::new();
    let mut key_version = false;
    let mut key_random = false;
    if chance(&mut rng, 30) {
        let count = 1 + usize::from(chance(&mut rng, 25));
        for _ in 0..count {
            keys.push(draw_key(
                &mut rng,
                KEY_LETTERS,
                &mut key_version,
                &mut key_random,
            ));
        }
        // A key that carries an ordering option of its own does not inherit a global `-r`.
        // Both programs follow that rule on the general path. The reference leaves it behind
        // for one key whose ordering options are the letter `f`, or `f` and the letter `r`:
        // its fast path for an ASCII case-insensitive sort compares the whole line and takes
        // the direction from the global `-r` alone. Such a key gives up its `f` here, so the
        // case stays on the rule that both programs share.
        if ignore_case && keys.len() == 1 {
            let letters = key_letters(&keys[0]);
            let asks_reverse = reverse || letters.contains('r');
            if asks_reverse && orders_the_line_by_case(letters) {
                let end = keys[0].len() - letters.len();
                keys[0].truncate(end);
            }
        }
        for key in &keys {
            chunks.push(vec!["-k".to_string(), key.clone()]);
        }
    }
    let has_keys = !keys.is_empty();
    let random = random || key_random;

    // `-R` on a whole line beside a filter of `-d`, `-f`, `-i` or `-b`. Such a run answers a
    // pair from the filtered compare of the pair alone and draws the rank of the pair from the
    // bytes of the line as the line stands, so the case names one `--random-source` file to
    // both programs and reads lines that stand one under the filter and two as bytes.
    // The pools of the plain draw give such lines as often as two of the words happen to
    // translate together, which is why the case reads UNDER_FILTER instead.
    let under_filter =
        random && !has_keys && matches!(inputs, Inputs::Pools) && chance(&mut rng, 55);
    if under_filter {
        let mut letters: Vec<char> = Vec::new();
        for (letter, given) in [
            ('d', dictionary),
            ('f', ignore_case),
            ('i', nonprinting),
            ('b', leading_blanks),
        ] {
            if !given && chance(&mut rng, 55) {
                letters.push(letter);
            }
        }
        // `-b` alone leaves the compare of one group on the bytes of the line, which is the
        // answer of a run without a filter at all. One of the three that translate has to stand.
        if !letters.iter().any(|letter| *letter != 'b') {
            letters.push(*pick(&mut rng, &['d', 'f', 'i']));
        }
        for letter in letters {
            chunks.push(vec![format!("-{letter}")]);
        }
    }

    // The modes of their own. A merge does not sort, `-c` of a random order checks an
    // order the program draws itself, and `--debug` of a merge sorts, which uutils does
    // not: those pairs are left to other cases. Two halves of that last pair are left out
    // here. A line of equal keys keeps the file it came from under a merge, where the sort
    // of `--debug` may place it elsewhere; and a merge over more files than its batch takes
    // writes the marking lines of one pass into the temporary files of the next, where
    // uutils marks them again.
    let merge = chance(&mut rng, 10) && !random;
    // A merge reads three to eight files, so that a `--batch-size` of two to four really has
    // more inputs to a pass than the batch takes.
    let files_count = if merge { 3 + below(&mut rng, 6) } else { 3 };
    let merge_batch = if merge && chance(&mut rng, 70) {
        Some(*pick(&mut rng, MERGE_BATCH_SIZES))
    } else {
        None
    };
    if merge {
        chunks.push(vec!["-m".to_string()]);
    }
    let check = if merge || random {
        ""
    } else {
        *pick(
            &mut rng,
            &[
                "",
                "",
                "",
                "",
                "",
                "-c",
                "-c",
                "--check=quiet",
                "--check=silent",
                "--check=diagnose-first",
                "-C",
                "-C",
            ],
        )
    };
    if !check.is_empty() {
        chunks.push(vec![check.to_string()]);
    }
    let debug = chance(&mut rng, 8) && !random && !merge;
    if debug {
        chunks.push(vec!["--debug".to_string()]);
    }

    // The inputs: texts that fit the drawn order, in files or on standard input. Only a run
    // that asks for the letters beyond ASCII reads the pairs of those, so that every draw of
    // the plain run, and every draw of the default run with it, stands where it stands. The
    // shape draw reads the same pools beside the shape it drew into every file.
    let pools = match inputs {
        Inputs::Shapes { .. } => pools_for(numeric, human, month, version),
        Inputs::Pools if wide && chance(&mut rng, SCRIPT_CHANCE) => SCRIPT_PAIRS,
        Inputs::Pools => pools_for(numeric, human, month, version),
    };
    let (first_pool, second_pool) = *pick(&mut rng, pools);
    // The counter moves a drawn [`Shape::Enormous`] out of the report of a case and not out of
    // its bytes: `draw_shape_file` built the line of `ENORMOUS_LINE` bytes already, and a shorter
    // line would ask the generator for fewer bytes, which moves every case of every seed that
    // follows (`docs/design-rules.md` rule 12). The word of such a file is therefore
    // [`Shape::Long`] while the file holds a line of a megabyte.
    let mut enormous = match inputs {
        Inputs::Shapes { enormous: true } if !merge => 1,
        Inputs::Shapes { .. } | Inputs::Pools => 0,
    };
    let mut drawn: Vec<&'static str> = Vec::new();
    let texts: Vec<Vec<u8>> = (0..files_count)
        .map(|_| {
            if let Inputs::Shapes { .. } = inputs {
                let (shape, text) =
                    draw_shape_file(&mut rng, first_pool, second_pool, zero_terminated);
                let shape = if shape == Shape::Enormous && enormous == 0 {
                    Shape::Long
                } else {
                    enormous -= usize::from(shape == Shape::Enormous);
                    shape
                };
                drawn.push(shape.word());
                return text;
            }
            if under_filter {
                draw_under_filter_text(&mut rng, zero_terminated)
            } else {
                draw_text(&mut rng, first_pool, second_pool, zero_terminated)
            }
        })
        .collect();
    let no_lines = texts.iter().all(|text| text.is_empty());

    let mut operands: Vec<String> = Vec::new();
    // The count of the drawn inputs that reach a program: as a file of the folder or as the
    // standard input, which decides the shapes a report may name.
    let read = if merge {
        // A merge reads files that already follow the order the run compares, or that
        // stand as they are: neither program has to sort what a merge only joins. A made
        // file falls back to its raw text where uutils cannot make it of those arguments.
        let sorted = chance(&mut rng, 50);
        let switches = Switches {
            dictionary,
            ignore_case,
            leading_blanks,
            nonprinting,
            reverse,
            zero_terminated,
        };
        let sort = sort_args(order, &switches, separator, &keys);
        for (number, text) in texts.iter().enumerate() {
            let raw = format!("fz-raw{number}.txt");
            files.push((raw.as_bytes().to_vec(), text.clone()));
            if sorted {
                let name = IN_NAMES[number].to_string();
                let mut made_args = sort.clone();
                made_args.push(raw.clone());
                made.push((name.clone(), made_args, text.clone()));
                operands.push(name);
            } else {
                operands.push(raw);
            }
        }
        texts.len()
    } else if matches!(inputs, Inputs::Shapes { .. }) {
        // The shape draw names a file for every input of its case, the naming of [`Naming`]
        // standing among those names.
        let count = 1 + usize::from(chance(&mut rng, 30)) + usize::from(chance(&mut rng, 10));
        for (number, text) in texts.iter().take(count).enumerate() {
            let name = IN_NAMES[number].to_string();
            files.push((name.as_bytes().to_vec(), text.clone()));
            operands.push(name);
        }
        count.min(texts.len())
    } else if under_filter {
        // One file of the lines: the byte-for-byte answer of a random run holds while the run
        // reads fewer lines than the twenty an insertion sort finishes, and a second file of
        // operands would push the count past that line for nothing the draw has not asked.
        let name = IN_NAMES[0].to_string();
        files.push((
            name.as_bytes().to_vec(),
            texts.first().cloned().unwrap_or_default(),
        ));
        operands.push(name);
        1
    } else if chance(&mut rng, 35) {
        // The input comes from the standard input alone.
        if chance(&mut rng, 8) {
            operands.push("-".to_string());
        }
        1
    } else {
        let count = 1 + usize::from(chance(&mut rng, 30)) + usize::from(chance(&mut rng, 10));
        for (number, text) in texts.iter().take(count).enumerate() {
            let name = IN_NAMES[number].to_string();
            files.push((name.as_bytes().to_vec(), text.clone()));
            operands.push(name);
        }
        if chance(&mut rng, 8) {
            operands.push("nope.txt".to_string());
        }
        if chance(&mut rng, 8) {
            operands.push("-".to_string());
        }
        count.min(texts.len())
    };
    let mut stdin = texts.first().cloned().unwrap_or_default();

    // The naming of the operands of the shape draw: one file named twice, a name of a file that
    // is not there, the name of a folder, and the name `-` beside the names of the files. A list
    // of names of `--files0-from` takes the place of every operand, so it is drawn only where the
    // naming leaves them alone.
    let naming = match inputs {
        Inputs::Shapes { .. } => *pick(&mut rng, NAMINGS),
        Inputs::Pools => Naming::Once,
    };
    name_inputs(&mut rng, naming, &mut files, &mut operands);
    let shapes = match inputs {
        Inputs::Pools => Vec::new(),
        Inputs::Shapes { .. } => drawn
            .into_iter()
            .take(read)
            .chain([naming.word()])
            .collect(),
    };

    // The file of `-o`, never for an input of no line at all: what stays in the file of
    // an empty run is a point where `ssort` answers otherwise on purpose. A check of `-c`
    // or `-C` upon the same command line is answered as incompatible by both programs, and
    // that answer is drawn too.
    if !no_lines && chance(&mut rng, 22) {
        let name = *pick(&mut rng, OUT_NAMES);
        let flag = *pick(&mut rng, OUT_FLAGS);
        chunks.push(vec![flag.to_string(), name.to_string()]);
        if chance(&mut rng, 4) {
            chunks.push(vec![
                "-o".to_string(),
                "fz-other.txt".to_string(),
                "-o".to_string(),
                "fz-out.txt".to_string(),
            ]);
        }
    }

    // The run: buffer, threads, batch, folder, compression.
    let mut spills = false;
    // Whether the command line holds a value that no program accepts for its option. Both
    // programs answer such a line before they read any input, each with the sentence that
    // `clap` words for its own program, so only their status, their bytes and the fact that
    // both wrote words are compared. The count of threads, the count of files of a pass and
    // the size of a buffer are the options whose value the draw lets fail.
    let mut refused = false;
    if chance(&mut rng, 15) {
        let size = *pick(&mut rng, BUFFER_SIZES);
        spills = matches!(size, "1" | "32" | "64");
        refused |= size == "x";
        chunks.push(vec!["-S".to_string(), size.to_string()]);
    }
    if chance(&mut rng, 20) {
        let threads = *pick(&mut rng, PARALLELS);
        refused |= !threads.chars().all(|digit| digit.is_ascii_digit()) || threads == "0";
        chunks.push(vec!["--parallel".to_string(), threads.to_string()]);
    }
    // A merge asks for a batch of two to four of its files, which is where the count of
    // passes over the temporary files is decided. The batch of a merge was drawn with its
    // files, above.
    if let Some(batch) = merge_batch {
        chunks.push(vec!["--batch-size".to_string(), batch.to_string()]);
    }
    if !merge && chance(&mut rng, 8) {
        let batch = *pick(&mut rng, BATCH_SIZES);
        refused |= batch.parse::<usize>().ok().is_none_or(|count| count < 2);
        chunks.push(vec!["--batch-size".to_string(), batch.to_string()]);
    }
    if chance(&mut rng, 12) {
        let dir = *pick(&mut rng, TEMP_DIRS);
        if dir.contains("fz-temp") {
            files.push((format!("{dir}/.keep").into_bytes(), Vec::new()));
        }
        chunks.push(vec!["-T".to_string(), dir.to_string()]);
    }
    if (merge || spills) && chance(&mut rng, 40) {
        let script = *pick(&mut rng, &["fz-gzip.sh", "fz-cat.sh"]);
        let body: &[u8] = if script == "fz-gzip.sh" {
            b"#!/bin/sh\nif [ \"$1\" = -d ]; then exec gzip -dc; else exec gzip -nc; fi\n"
        } else {
            b"#!/bin/sh\nexec cat\n"
        };
        scripts.push((script.as_bytes().to_vec(), body.to_vec()));
        chunks.push(vec![
            "--compress-program".to_string(),
            format!("./{script}"),
        ]);
    }

    // The names of `--files0-from`, the source of `-R`, and a wrong option. The list may
    // hold a name of nothing, the name `-`, a last name without its zero byte, or nothing
    // at all, and the list itself may come from the standard input. A list takes the place of
    // every operand, so the shape draw draws one only where its naming stands alone.
    if !merge && !operands.is_empty() && naming == Naming::Once && chance(&mut rng, 6) {
        let mut list: Vec<u8> = Vec::new();
        for name in &operands {
            if chance(&mut rng, 15) {
                list.push(0);
            }
            if chance(&mut rng, 10) {
                list.extend_from_slice(b"-\0");
            }
            if chance(&mut rng, 8) {
                list.push(0);
            }
            list.extend_from_slice(name.as_bytes());
            if !chance(&mut rng, 10) {
                list.push(0);
            }
        }
        if chance(&mut rng, 15) {
            list.clear();
        }
        // A list read from the standard input takes the place of the text the case feeds
        // there, the records of the run standing in the files alone.
        let from_stdin = !list.is_empty() && chance(&mut rng, 20);
        if from_stdin {
            stdin = list.clone();
        } else {
            files.push((b"fz-list".to_vec(), list));
        }
        operands.clear();
        chunks.push(vec![
            "--files0-from".to_string(),
            if from_stdin {
                "-".to_string()
            } else {
                "fz-list".to_string()
            },
        ]);
    }
    if random && (under_filter || chance(&mut rng, 60)) {
        let bytes: Vec<u8> = (0..1 + below(&mut rng, 40))
            .map(|_| rng.next_u64() as u8)
            .collect();
        files.push((b"fz-seed".to_vec(), bytes));
        chunks.push(vec!["--random-source".to_string(), "fz-seed".to_string()]);
    }
    if chance(&mut rng, 4) {
        let wrong = *pick(
            &mut rng,
            &[
                "-y",
                "--nope",
                "--sort=xyz",
                "--check=xyz",
                "--batch-size=x",
                "--random-source",
            ],
        );
        refused = true;
        chunks.push(vec![wrong.to_string()]);
    }

    // The operands follow the options, unless a shuffle spreads the options over them.
    if chance(&mut rng, 30) {
        for end in (1..chunks.len()).rev() {
            let at = below(&mut rng, end + 1);
            chunks.swap(end, at);
        }
    }
    let mut args: Vec<String> = chunks.into_iter().flatten().collect();
    args.extend(operands);

    // The orders whose whole result the design decision D30 leaves open compare by less. A
    // run of `--debug` writes a marking line under every line of the run, and no line of
    // the input is ever such a line, so those command lines compare every line together
    // with the marking lines below it. The order of the lines stays open. `-c` and `-C`
    // ask a question of the open order itself rather than of the lines: whether the input
    // already stands in it, which is the order's own answer. A run of `-u` of any order
    // the openness reaches keeps one line of every group of equal keys, which line being
    // the order's own choice; that is answered where the comparison is made, the strict
    // reading of the lines being tried first.
    let open = (version && (stable || unique)) || key_version || (numeric && has_keys);
    let expect_of = |open: bool| {
        if open && !check.is_empty() {
            Expect::Verdict
        } else if under_filter {
            // The case asks the byte-for-byte question: one `--random-source` file to both
            // programs, a whole line to every key, and lines that one filter calls one line and
            // the bytes call two lines, which together fix the order of the run to the order of
            // the reference. The set of lines alone hides a rank drawn from the filtered bytes.
            Expect::Equal
        } else if random {
            Expect::Grouped
        } else if open {
            if debug {
                Expect::Marked
            } else {
                Expect::Loosened
            }
        } else {
            Expect::Equal
        }
    };
    Plan {
        args,
        files,
        scripts,
        made,
        stdin,
        expect: expect_of(open),
        expect_with_decimal_comma: expect_of(open || numeric),
        refused,
        clip: None,
        shapes,
    }
}

/// `pools_for` returns the pools of line pieces that fit the drawn order.
fn pools_for(numeric: bool, human: bool, month: bool, version: bool) -> &'static [PoolPair] {
    const HUMAN_POOLS: &[PoolPair] = &[(HUMAN, DECIMALS), (HUMAN, DIGITS)];
    const MONTH_POOLS: &[PoolPair] = &[(MONTHS, BLANKS), (MONTHS, WORDS)];
    const VERSION_POOLS: &[PoolPair] = &[(VERSIONS, WORDS), (WORDS, VERSIONS)];
    if numeric {
        NUMBER_POOLS
    } else if human {
        HUMAN_POOLS
    } else if month {
        MONTH_POOLS
    } else if version {
        VERSION_POOLS
    } else {
        POOLS
    }
}

/// `draw_key` returns one `-k` argument of the reference grammar, its ordering options
/// drawn from `letters`.
fn draw_key(
    rng: &mut Rng,
    letters: &[u8],
    key_version: &mut bool,
    key_random: &mut bool,
) -> String {
    let start = draw_side(rng);
    let options = draw_options(rng, letters, key_version, key_random);
    if chance(rng, 50) {
        let end = draw_side(rng);
        let end_options = if options.is_empty() && chance(rng, 40) {
            draw_options(rng, letters, key_version, key_random)
        } else {
            String::new()
        };
        format!("{start},{end}{options}{end_options}")
    } else if options.contains('r') {
        format!("{start},9{options}")
    } else {
        format!("{start}{options}")
    }
}

/// `draw_side` returns `FIELD` or `FIELD.CHAR`, probing the field zero and a field past the
/// last of every line, which the drawn lines never fill.
fn draw_side(rng: &mut Rng) -> String {
    let field = if chance(rng, 12) {
        6 + below(rng, 5)
    } else if chance(rng, 90) {
        1 + below(rng, 4)
    } else {
        below(rng, 6)
    };
    if chance(rng, 40) {
        format!("{field}.{}", below(rng, 7))
    } else {
        field.to_string()
    }
}

/// `draw_options` returns the letters that follow a key position, drawn from `letters`.
fn draw_options(
    rng: &mut Rng,
    letters: &[u8],
    key_version: &mut bool,
    key_random: &mut bool,
) -> String {
    let mut options = String::new();
    if chance(rng, 55) {
        let count = 1 + usize::from(chance(rng, 30));
        for _ in 0..count {
            let letter = if chance(rng, 10) {
                EXTRA_KEY_LETTERS[below(rng, EXTRA_KEY_LETTERS.len())] as char
            } else if chance(rng, 4) {
                'x'
            } else {
                letters[below(rng, letters.len())] as char
            };
            *key_version |= letter == 'V';
            *key_random |= letter == 'R';
            if !options.contains(letter) {
                options.push(letter);
            }
        }
    }
    options
}

/// How the case compares its lines, the switches `sort_args` turns back into arguments.
struct Switches {
    dictionary: bool,
    ignore_case: bool,
    leading_blanks: bool,
    nonprinting: bool,
    reverse: bool,
    zero_terminated: bool,
}

/// `sort_args` returns the arguments that sort as the case compares, for the files a
/// merge reads. The modes that change what a merge writes are left out.
fn sort_args(
    order: &str,
    switches: &Switches,
    separator: Option<&str>,
    keys: &[String],
) -> Vec<String> {
    let mut args: Vec<String> = Vec::new();
    if !order.is_empty() {
        args.push(order.to_string());
    }
    for (given, letter) in [
        (switches.dictionary, "-d"),
        (switches.ignore_case, "-f"),
        (switches.leading_blanks, "-b"),
        (switches.nonprinting, "-i"),
        (switches.reverse, "-r"),
        (switches.zero_terminated, "-z"),
    ] {
        if given {
            args.push(letter.to_string());
        }
    }
    if let Some(separator) = separator {
        args.push("-t".to_string());
        args.push(separator.to_string());
    }
    for key in keys {
        args.push("-k".to_string());
        args.push(key.clone());
    }
    args
}

/// `draw_text` returns an input of the pools: lines of tokens, with the blanks, zero
/// bytes, long lines and missing last newline the alphabets ask for.
fn draw_text(
    rng: &mut Rng,
    first: &'static [&'static [u8]],
    second: &'static [&'static [u8]],
    zero_terminated: bool,
) -> Vec<u8> {
    let terminator = if zero_terminated { 0 } else { b'\n' };
    let lines = match below(rng, 100) {
        0..=4 => 0,
        5..=8 => 1,
        9..=74 => 2 + below(rng, 11),
        75..=88 => 13 + below(rng, 48),
        89..=96 => 60 + below(rng, 140),
        _ => 200 + below(rng, 400),
    };
    let mut text: Vec<u8> = Vec::new();
    for _ in 0..lines {
        text.extend_from_slice(&draw_line(rng, first, second));
        text.push(terminator);
    }
    if !text.is_empty() && chance(rng, 25) {
        text.truncate(text.len() - 1);
    }
    if chance(rng, 8) && !zero_terminated {
        text.push(0);
    }
    text
}

/// `draw_under_filter_text` returns an input of [`UNDER_FILTER`] lines: every line one token of
/// the pool, the pool cut shorter than the count of lines so that a filter is asked of two lines
/// that differ as bytes, and never more lines than the twenty the reference finishes with an
/// insertion sort, which is the count where the order of a random run is one answer.
fn draw_under_filter_text(rng: &mut Rng, zero_terminated: bool) -> Vec<u8> {
    let terminator = if zero_terminated { 0 } else { b'\n' };
    let lines = 3 + below(rng, 12);
    let kinds = 2 + below(rng, UNDER_FILTER.len() - 2);
    let mut text: Vec<u8> = Vec::new();
    for _ in 0..lines {
        text.extend_from_slice(pick(rng, &UNDER_FILTER[..kinds]));
        text.push(terminator);
    }
    if chance(rng, 25) {
        text.truncate(text.len() - 1);
    }
    text
}

/// `draw_line` returns one line of the pools: a lead of blanks, up to four tokens of the two
/// pools joined by blanks, and a trail of blanks, once the line of the long alphabet, and once
/// a zero byte put inside it.
fn draw_line(
    rng: &mut Rng,
    first: &'static [&'static [u8]],
    second: &'static [&'static [u8]],
) -> Vec<u8> {
    let lead: &[&[u8]] = &[b" ", b"  ", b"\t", b" \t "];
    let join: &[&[u8]] = &[b" ", b" ", b"  ", b"\t", b" \t", b""];
    let trail: &[&[u8]] = &[b" ", b"\t", b" "];
    let mut line: Vec<u8> = Vec::new();
    if chance(rng, 15) {
        line.extend_from_slice(pick(rng, lead));
    }
    for _ in 0..below(rng, 4) {
        if !line.is_empty() {
            line.extend_from_slice(pick(rng, join));
        }
        let pool = if chance(rng, 30) { second } else { first };
        line.extend_from_slice(pick(rng, pool));
    }
    if chance(rng, 12) {
        line.extend_from_slice(pick(rng, trail));
    }
    if chance(rng, 10) {
        line.clear();
    }
    if chance(rng, 4) {
        line = (0..2000 + below(rng, 18_000))
            .map(|_| LONG_ALPHABET[below(rng, LONG_ALPHABET.len())])
            .collect();
    }
    if chance(rng, 8) {
        let at = below(rng, line.len() + 1);
        line.insert(at, 0);
    }
    line
}

/// `shape_line` returns one line of the shape draw: one to four tokens of the two pools joined
/// by a blank. The long line, the line of nothing and the zero byte of `draw_line` stand out of
/// it here, because a shape of a thousand lines would multiply them past the bytes a run of
/// temporary files may hold, and because every shape puts its own byte where it means one.
fn shape_line(
    rng: &mut Rng,
    first: &'static [&'static [u8]],
    second: &'static [&'static [u8]],
) -> Vec<u8> {
    let join: &[&[u8]] = &[b" ", b" ", b"  ", b"\t"];
    let mut line: Vec<u8> = Vec::new();
    for _ in 0..1 + below(rng, 4) {
        if !line.is_empty() {
            line.extend_from_slice(pick(rng, join));
        }
        let pool = if chance(rng, 30) { second } else { first };
        line.extend_from_slice(pick(rng, pool));
    }
    if line.is_empty() {
        line.extend_from_slice(b"z");
    }
    line
}

/// `shape_lines` returns `count` lines of the two pools.
fn shape_lines(
    rng: &mut Rng,
    first: &'static [&'static [u8]],
    second: &'static [&'static [u8]],
    count: usize,
) -> Vec<Vec<u8>> {
    (0..count).map(|_| shape_line(rng, first, second)).collect()
}

/// `join_lines` returns the bytes of `lines`, every one of them ended by `terminator` but the
/// last where `ends` says no, which is the file whose last line ends at nothing.
fn join_lines(lines: &[Vec<u8>], terminator: u8, ends: bool) -> Vec<u8> {
    let mut text: Vec<u8> = Vec::new();
    for (number, line) in lines.iter().enumerate() {
        text.extend_from_slice(line);
        if ends || number + 1 < lines.len() {
            text.push(terminator);
        }
    }
    text
}

/// `draw_shape_file` returns one input of the shape draw: the shape it drew and the bytes the
/// file holds. Every shape stands among lines of the two pools, so that one file gives the run
/// its shape and the ordinary lines of a file at once.
fn draw_shape_file(
    rng: &mut Rng,
    first: &'static [&'static [u8]],
    second: &'static [&'static [u8]],
    zero_terminated: bool,
) -> (Shape, Vec<u8>) {
    let terminator = if zero_terminated { 0 } else { b'\n' };
    let shape = *pick(rng, SHAPES);
    let mut lines: Vec<Vec<u8>> = Vec::new();
    match shape {
        Shape::Pools => return (shape, draw_text(rng, first, second, zero_terminated)),
        Shape::Empty => {}
        Shape::Long | Shape::Enormous => {
            let size = if shape == Shape::Enormous {
                ENORMOUS_LINE
            } else {
                LONG_LINE
            };
            let before = below(rng, 3);
            lines = shape_lines(rng, first, second, before);
            let long: Vec<u8> = (0..size)
                .map(|_| LONG_ALPHABET[below(rng, LONG_ALPHABET.len())])
                .collect();
            lines.push(long);
            let after = below(rng, 2);
            lines.extend(shape_lines(rng, first, second, after));
        }
        Shape::Blanks => {
            let before = below(rng, 3);
            lines = shape_lines(rng, first, second, before);
            let held = 1 + below(rng, 3);
            for _ in 0..held {
                let mut line: Vec<u8> = Vec::new();
                let pieces = 1 + below(rng, 4);
                for _ in 0..pieces {
                    line.extend_from_slice(pick(rng, BLANKS_ONLY));
                }
                lines.push(line);
            }
            let after = below(rng, 3);
            lines.extend(shape_lines(rng, first, second, after));
        }
        Shape::ZeroByte => {
            let count = 2 + below(rng, 5);
            lines = shape_lines(rng, first, second, count);
            let chosen = below(rng, lines.len());
            let line = &mut lines[chosen];
            let at = below(rng, line.len() + 1);
            line.insert(at, 0);
        }
        Shape::NotUtf8 => {
            let count = 2 + below(rng, 5);
            lines = shape_lines(rng, first, second, count);
            let splices = 1 + below(rng, 3);
            for _ in 0..splices {
                let chosen = below(rng, lines.len());
                let line = &mut lines[chosen];
                let at = below(rng, line.len() + 1);
                let bytes = *pick(rng, NOT_UTF8);
                line.splice(at..at, bytes.iter().copied());
            }
        }
        Shape::CarriageReturns => {
            let count = 2 + below(rng, 8);
            lines = shape_lines(rng, first, second, count);
            for line in &mut lines {
                line.push(b'\r');
            }
        }
        Shape::NoFinalTerminator => {
            let count = 2 + below(rng, 20);
            lines = shape_lines(rng, first, second, count);
        }
        Shape::Equal => {
            let one = shape_line(rng, first, second);
            lines = vec![one; MANY_LINES];
        }
        Shape::LastByte => {
            let one = shape_line(rng, first, second);
            lines = (0..MANY_LINES)
                .map(|_| {
                    let mut line = one.clone();
                    let last = line.len() - 1;
                    line[last] = LAST_BYTES[below(rng, LAST_BYTES.len())];
                    line
                })
                .collect();
        }
    }
    (
        shape,
        join_lines(&lines, terminator, shape != Shape::NoFinalTerminator),
    )
}

/// `name_inputs` adds the naming `naming` of the shape draw to the operands of a case, writing
/// the file that makes a folder stand in the folder the run works in.
fn name_inputs(
    rng: &mut Rng,
    naming: Naming,
    files: &mut Vec<(Vec<u8>, Vec<u8>)>,
    operands: &mut Vec<String>,
) {
    match naming {
        Naming::Once => {}
        Naming::Twice => {
            // One of the files stands twice, so that the run reads one file for two inputs. The
            // name `-` names the standard input and stands for no file.
            let held: Vec<String> = operands
                .iter()
                .filter(|name| name.as_str() != "-")
                .cloned()
                .collect();
            if let Some(name) = held.get(below(rng, held.len())) {
                operands.push(name.clone());
            }
        }
        Naming::Absent => operands.push(NO_SUCH_FILE.to_string()),
        Naming::Folder => {
            // The file of the folder makes the folder stand, and no file of that name does.
            files.push((format!("{FOLDER_NAME}/.keep").into_bytes(), Vec::new()));
            operands.push(FOLDER_NAME.to_string());
        }
        Naming::StandardInput => operands.push("-".to_string()),
    }
}

/// The fewest lines an input of the spill draw holds.
const SPILL_LEAST_LINES: usize = 2_000;

/// The most lines an input of the spill draw holds.
const SPILL_MOST_LINES: usize = 60_000;

/// The fewest bytes an input of the spill draw holds: more than the 64 KiB that `ssort`
/// never holds less of, so the smallest `-S` of the draw sends both programs to the folder
/// of `-T`.
const SPILL_LEAST_BYTES: usize = 100 * 1024;

/// The most bytes an input of the spill draw holds.
const SPILL_MOST_BYTES: usize = 3 * 1024 * 1024;

/// The bytes one run holds of each `-S` of the spill draw. Every size stands at or above the
/// 64 KiB `ssort` never holds less of, so both programs read one size the same way and ask
/// for the folder of `-T` at one byte of the input.
const SPILL_BUFFERS: &[(&str, usize)] = &[
    ("64K", 64 * 1024),
    ("100K", 100 * 1024),
    ("256K", 256 * 1024),
    ("1M", 1024 * 1024),
    ("4M", 4 * 1024 * 1024),
];

/// The values of `--batch-size` of the spill draw: the count of inputs one pass holds open,
/// which is what decides how many passes the merge of the runs takes.
const SPILL_BATCH_SIZES: &[&str] = &["2", "3", "4", "5", "6", "7", "8", "16"];

/// The values of `--parallel` of the spill draw.
const SPILL_PARALLELS: &[&str] = &["1", "2", "3", "4"];

/// The folders of `-T` of the spill draw. The case makes every one of them but `noflow`,
/// which stands for a folder that is not there.
const SPILL_TEMP_DIRS: &[&str] = &[
    ".",
    "./fz-temp",
    "fz-temp",
    "fz-temp/deep",
    "fz-temp/deep/under",
];

/// The percent of the runs of `-T` that name a folder that is not there, which is the rate
/// the draw of small inputs reaches by its own choice of folders.
const SPILL_MISSING_FOLDER: u64 = 2;

/// The ordering options a key of the spill draw may carry. The letter `V` and the letter `R`
/// stand aside: each names an order the design decision D30 leaves open, and an open order is
/// compared by less than its bytes rather than by the bytes a run writes, which are what this
/// draw compares.
const SPILL_KEY_LETTERS: &[u8] = b"Mbdfhn";

/// The characters one report of the spill draw keeps of an input, a result and a message. A
/// run of three megabytes of lines writes three megabytes of them, which no reader follows.
const SPILL_REPORT_BYTES: usize = 160;

/// The tokens one line of the spill draw may hold. The pool of blanks holds a piece of no
/// byte at all, so a line that only ever draws it needs an end to its growth.
const SPILL_MOST_TOKENS: usize = 64;

/// The bytes of the longest line the spill draw writes, which is the count the draw keeps
/// clear of its byte target before it lets a line of that size stand.
const SPILL_LONG_LINE: usize = 1_500;

/// The ways of checking an input, of which the empty word asks for a sort instead.
const CHECKS: &[&str] = &[
    "",
    "",
    "",
    "",
    "",
    "-c",
    "-c",
    "--check=quiet",
    "--check=silent",
    "--check=diagnose-first",
    "-C",
    "-C",
];

/// `draw_spill` returns the case of index `index`: a command line of the options that name
/// the temporary files, over an input big enough that both programs write runs to the folder
/// of `-T` and merge those runs in more than one pass.
///
/// The options are the ones a run of the external sort reads: the size one run holds, the
/// count of inputs one pass holds open, the count of sorts that run at once, the folder, the
/// program that compresses a run, and the modes the lines are compared by. The whole input
/// holds 2,000 to 60,000 lines and 100 KiB to 3 MiB, in one to three files or on the standard
/// input.
fn draw_spill(index: u64, seed: u64) -> Plan {
    let mut rng = case_rng(seed, index);
    let mut chunks: Vec<Vec<String>> = Vec::new();
    let mut files: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
    let mut scripts: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
    let mut made: Vec<(String, Vec<String>, Vec<u8>)> = Vec::new();

    // The order of the whole line: the bytes, or the order of a number.
    let order: &str = if chance(&mut rng, 30) {
        pick(&mut rng, &["-n", "--sort=numeric"])
    } else {
        ""
    };
    let numeric = !order.is_empty();
    if numeric {
        chunks.push(vec![order.to_string()]);
    }

    // The modifiers that stand on their own.
    let ignore_case = chance(&mut rng, 20);
    let reverse = chance(&mut rng, 22);
    let stable = chance(&mut rng, 15);
    let unique = chance(&mut rng, 15);
    let zero_terminated = chance(&mut rng, 15);
    for (given, letter) in [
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

    // The separator of the fields.
    let separator = chance(&mut rng, 25).then(|| *pick(&mut rng, SEPARATORS));
    if let Some(separator) = separator {
        chunks.push(vec!["-t".to_string(), separator.to_string()]);
    }

    // The keys, of the same grammar as the small draw draws them. A key never stands beside
    // the order of a number: the reference compares a number read from the whole line before
    // any key of a `-n`, which the design decision names an order with no single answer, and a
    // result compared by less than its bytes is a run through the temporary files compared
    // by nothing. The small draw covers that pair.
    let mut keys: Vec<String> = Vec::new();
    let mut key_version = false;
    let mut key_random = false;
    if !numeric && chance(&mut rng, 30) {
        let count = 1 + usize::from(chance(&mut rng, 25));
        for _ in 0..count {
            keys.push(draw_key(
                &mut rng,
                SPILL_KEY_LETTERS,
                &mut key_version,
                &mut key_random,
            ));
        }
        // The same rule as the small draw: one key of `f` alone beside a reverse is where the
        // fast path of the reference for a case-insensitive sort leaves the key behind.
        if ignore_case && keys.len() == 1 {
            let letters = key_letters(&keys[0]);
            let asks_reverse = reverse || letters.contains('r');
            if asks_reverse && orders_the_line_by_case(letters) {
                let end = keys[0].len() - letters.len();
                keys[0].truncate(end);
            }
        }
        for key in &keys {
            chunks.push(vec!["-k".to_string(), key.clone()]);
        }
    }
    // What makes an order open stands out of this draw by the two choices above, so that
    // every command line of it is compared by the bytes it writes.
    assert!(
        !(numeric && !keys.is_empty()) && !key_version && !key_random,
        "a command line of the spill draw asks an order the design decision leaves open"
    );

    // The modes of their own. A merge only joins, and a check of `-c` sorts nothing, so both
    // read the folder of `-T` another way than a sort does. A check ends at the first line out
    // of order and so never writes a run, which is why it stands aside from most runs.
    let merge = chance(&mut rng, 18);
    let files_count = if merge {
        2 + usize::from(chance(&mut rng, 70))
    } else {
        1 + below(&mut rng, 3)
    };
    if merge {
        chunks.push(vec!["-m".to_string()]);
    }
    let check = if merge || !chance(&mut rng, 25) {
        ""
    } else {
        *pick(&mut rng, CHECKS)
    };
    if !check.is_empty() {
        chunks.push(vec![check.to_string()]);
    }

    // The file of `-o`. An input of this draw always holds a line, so nothing of the run is
    // left behind in a file that keeps its old content.
    if chance(&mut rng, 22) {
        let name = *pick(&mut rng, OUT_NAMES);
        let flag = *pick(&mut rng, OUT_FLAGS);
        chunks.push(vec![flag.to_string(), name.to_string()]);
    }

    // The run: the memory one part of the input is sorted in, the count that run at once, the
    // width of a merge pass, the folder, the compression of a run.
    let (buffer, budget) = *pick(&mut rng, SPILL_BUFFERS);
    chunks.push(vec!["-S".to_string(), buffer.to_string()]);
    let mut operands: Vec<String> = Vec::new();
    let mut stdin: Vec<u8> = Vec::new();

    // The inputs. The standard input holds one text of its own; between the files of a case
    // stand the lines and the bytes of the case, every file at least the least count of lines.
    let from_stdin = !merge && chance(&mut rng, 35);
    let inputs = if from_stdin { 1 } else { files_count };
    let (first_pool, second_pool) = *pick(&mut rng, pools_for(numeric, false, false, false));
    let least_lines = SPILL_LEAST_LINES * inputs;
    let total_lines = least_lines + below(&mut rng, SPILL_MOST_LINES - least_lines + 1);
    let lines_of_one_file = split_lines(&mut rng, total_lines, inputs, SPILL_LEAST_LINES);
    let total_bytes = SPILL_LEAST_BYTES + below(&mut rng, SPILL_MOST_BYTES - SPILL_LEAST_BYTES + 1);
    let texts: Vec<Vec<u8>> = (0..inputs)
        .map(|number| {
            draw_spill_text(
                &mut rng,
                first_pool,
                second_pool,
                zero_terminated,
                lines_of_one_file[number],
                total_bytes / inputs,
            )
        })
        .collect();
    // Whether the bytes of the inputs pass the size one run holds: the byte of the input at
    // which a sort writes its first run to the folder of `-T`. `ssort` decides from the bytes
    // of the inputs before it reads them, while the reference reads an input whole while it
    // fits into the first two chunks of its reader. Measured over the buffers of this draw, the
    // reference asks for no folder below two and a half times `-S` and asks for one above four
    // times it, so a folder that is not there is named only where both programs are past their
    // first run.
    let bytes_of_inputs = texts.iter().map(Vec::len).sum::<usize>();
    let spills = bytes_of_inputs > budget;
    let both_write_runs = bytes_of_inputs >= budget * 4;
    if from_stdin {
        stdin = texts.into_iter().next().unwrap_or_default();
        if chance(&mut rng, 8) {
            operands.push("-".to_string());
        }
    } else {
        for (number, text) in texts.into_iter().enumerate() {
            let name = match merge {
                true => format!("fz-raw{number}.txt"),
                false => IN_NAMES[number].to_string(),
            };
            files.push((name.as_bytes().to_vec(), text));
            operands.push(name);
        }
        if merge {
            // A merge reads files that already follow the order the run compares, or that
            // stand as they are: neither program has to sort what a merge only joins. A made
            // file falls back to its raw text where uutils cannot make it of those arguments.
            let sorted = chance(&mut rng, 50);
            if sorted {
                let switches = Switches {
                    dictionary: false,
                    ignore_case,
                    leading_blanks: false,
                    nonprinting: false,
                    reverse,
                    zero_terminated,
                };
                let sort = sort_args(order, &switches, separator, &keys);
                for number in 0..inputs {
                    let raw = format!("fz-raw{number}.txt");
                    let name = IN_NAMES[number].to_string();
                    let mut made_args = sort.clone();
                    made_args.push(raw);
                    made.push((name.clone(), made_args, Vec::new()));
                    operands[number] = name;
                }
            }
        }
    }

    // The count of threads, and the count of inputs one pass holds open. A merge of more
    // files than the batch takes writes runs of its own, and a sort of more runs than that
    // merges them in passes.
    if chance(&mut rng, 60) {
        let threads = *pick(&mut rng, SPILL_PARALLELS);
        chunks.push(vec!["--parallel".to_string(), threads.to_string()]);
    }
    if merge || chance(&mut rng, 60) {
        // A merge takes a batch of its own often from the narrow end, where a pass holds fewer
        // files than the case has and the merge needs more than one pass.
        let sizes = match merge {
            true if chance(&mut rng, 50) => &SPILL_BATCH_SIZES[..3],
            _ => SPILL_BATCH_SIZES,
        };
        let batch = *pick(&mut rng, sizes);
        chunks.push(vec!["--batch-size".to_string(), batch.to_string()]);
    }
    if chance(&mut rng, 85) {
        let mut dir = *pick(&mut rng, SPILL_TEMP_DIRS);
        // The reference asks for the folder as soon as one buffer of line text is full, and
        // `ssort` asks for it when the bytes of the inputs pass the size it holds. A merge
        // asks for it where a pass holds fewer files than the merge has, which is the same
        // rule in both programs. A folder that is not there is named where the two decide
        // the same about spilling, so that the answer compares the folder and not the size.
        if chance(&mut rng, SPILL_MISSING_FOLDER) && (merge || !spills || both_write_runs) {
            dir = "noflow";
        }
        if dir.contains("fz-temp") {
            files.push((format!("{dir}/.keep").into_bytes(), Vec::new()));
        }
        chunks.push(vec!["-T".to_string(), dir.to_string()]);
    }
    if (merge || spills) && chance(&mut rng, 40) {
        let script = *pick(&mut rng, &["fz-gzip.sh", "fz-cat.sh"]);
        let body: &[u8] = if script == "fz-gzip.sh" {
            b"#!/bin/sh\nif [ \"$1\" = -d ]; then exec gzip -dc; else exec gzip -nc; fi\n"
        } else {
            b"#!/bin/sh\nexec cat\n"
        };
        scripts.push((script.as_bytes().to_vec(), body.to_vec()));
        chunks.push(vec![
            "--compress-program".to_string(),
            format!("./{script}"),
        ]);
    }

    // The options follow the operands, unless a shuffle spreads them over them.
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
        files,
        scripts,
        made,
        stdin,
        expect: Expect::Equal,
        expect_with_decimal_comma: Expect::Equal,
        refused: false,
        clip: Some(SPILL_REPORT_BYTES),
        shapes: Vec::new(),
    }
}

/// `split_lines` returns `parts` counts of lines that add up to `total`, none of them below
/// `least`.
fn split_lines(rng: &mut Rng, total: usize, parts: usize, least: usize) -> Vec<usize> {
    let mut left = total;
    let mut counts: Vec<usize> = Vec::with_capacity(parts);
    for part in 0..parts {
        let behind = parts - part - 1;
        let taken = if behind == 0 {
            left
        } else {
            least + below(rng, left - least * behind - least + 1)
        };
        counts.push(taken);
        left -= taken;
    }
    counts
}

/// `draw_spill_text` returns an input of the pools that holds `lines` lines and about `target`
/// bytes: the same lines `draw_text` draws, every one of them grown or shrunk towards the
/// share of the bytes the lines from it to the last hold between them.
fn draw_spill_text(
    rng: &mut Rng,
    first: &'static [&'static [u8]],
    second: &'static [&'static [u8]],
    zero_terminated: bool,
    lines: usize,
    target: usize,
) -> Vec<u8> {
    let terminator = if zero_terminated { 0 } else { b'\n' };
    let lead: &[&[u8]] = &[b" ", b"  ", b"\t", b" \t "];
    let join: &[&[u8]] = &[b" ", b" ", b"  ", b"\t", b" \t", b""];
    let trail: &[&[u8]] = &[b" ", b"\t", b" "];
    let mut text: Vec<u8> = Vec::with_capacity(target);
    for number in 0..lines {
        let wanted = target.saturating_sub(text.len()) / (lines - number).max(1);
        let mut line: Vec<u8> = Vec::new();
        if chance(rng, 15) {
            line.extend_from_slice(pick(rng, lead));
        }
        // The cap ends the growth of a line where its pool holds nothing to add: a pool of
        // blanks can draw a line that never fills.
        let mut tokens = 0;
        while line.len() < wanted && tokens < SPILL_MOST_TOKENS {
            tokens += 1;
            if !line.is_empty() {
                line.extend_from_slice(pick(rng, join));
            }
            let pool = if chance(rng, 30) { second } else { first };
            line.extend_from_slice(pick(rng, pool));
        }
        if chance(rng, 12) {
            line.extend_from_slice(pick(rng, trail));
        }
        if chance(rng, 4) && text.len() + SPILL_LONG_LINE < target {
            line = (0..300 + below(rng, SPILL_LONG_LINE - 300))
                .map(|_| LONG_ALPHABET[below(rng, LONG_ALPHABET.len())])
                .collect();
        }
        if chance(rng, 8) {
            let at = below(rng, line.len() + 1);
            line.insert(at, 0);
        }
        text.extend_from_slice(&line);
        text.push(terminator);
    }
    if !text.is_empty() && chance(rng, 25) {
        text.truncate(text.len() - 1);
    }
    if chance(rng, 8) && !zero_terminated {
        text.push(0);
    }
    text
}

/// The count of reports one run prints of each way a difference counts.
const BUDGET: Budget = Budget {
    hard: MAX_PRINT,
    soft: MAX_SOFT_PRINT,
    known: 0,
};

/// How one run of the draw takes its count of command lines, its locales and its inputs.
#[derive(Clone, Copy)]
enum Run {
    /// The run that `cargo test` starts: `CASES` command lines, each in the two locales of
    /// every run, drawn from the pools of plain line pieces.
    Quick,
    /// A run that `--ignored` starts: `WIDE` command lines, each in every locale of
    /// [`LOCALE_UTF8`] and [`OTHER_LOCALES`] that the system holds, drawn from those pools
    /// with the letters of [`SCRIPTS`] mixed in.
    Wide,
    /// A run over inputs big enough to reach the folder of `-T`: the given count of command
    /// lines of `draw_spill`, each in the two locales of every run.
    Spill(usize),
    /// The run that `cargo test` starts of the shapes: `SHAPED` command lines, each in the two
    /// locales of every run, drawn from [`Shape`] and [`Naming`] instead of the pools.
    Shaped,
    /// A run that `--ignored` starts of the shapes: `SHAPED_WIDE` command lines, each in the two
    /// locales of every run, and each drawing the line of [`ENORMOUS_LINE`] bytes too.
    ManyShaped,
}

impl Run {
    /// `cases` returns the count of command lines of the run.
    fn cases(self) -> usize {
        match self {
            Run::Quick => CASES,
            Run::Wide => WIDE,
            Run::Spill(cases) => cases,
            Run::Shaped => SHAPED,
            Run::ManyShaped => SHAPED_WIDE,
        }
    }

    /// `workers` returns the count of threads the run compares command lines on. A run of
    /// one program over three megabytes ends in a couple of seconds with no competition and
    /// much later while many of them share the machine, and a run that passes the end of its
    /// time is a difference of kind `OursTimeout` whether the program was slow or only
    /// patient. So the spill draw takes fewer threads than the draw of a few lines.
    fn workers(self) -> usize {
        match self {
            Run::Quick | Run::Wide | Run::Shaped | Run::ManyShaped => WORKERS,
            Run::Spill(_) => SPILL_WORKERS,
        }
    }

    /// `draw` returns case `index` of `seed`: a line of [`SCRIPTS`] may stand in it only in
    /// the wide run.
    fn draw(self, index: u64, seed: u64) -> Plan {
        match self {
            Run::Quick => draw(index, seed, false),
            Run::Wide => draw(index, seed, true),
            Run::Spill(_) => draw_spill(index, seed),
            Run::Shaped => draw_shapes(index, seed, false),
            Run::ManyShaped => draw_shapes(index, seed, true),
        }
    }

    /// `locales` returns the locales of the run, with the names it leaves out because the
    /// system holds no such locale. The C locale stands in every run, the byte order being
    /// the order that a difference in any other collation is read against.
    fn locales(self) -> (Vec<&'static str>, Vec<&'static str>) {
        match self {
            Run::Quick | Run::Spill(_) | Run::Shaped | Run::ManyShaped => {
                (vec![LOCALE_C, LOCALE_UTF8], Vec::new())
            }
            Run::Wide => {
                let mut ran = vec![LOCALE_C];
                let mut skipped = Vec::new();
                for name in [LOCALE_UTF8]
                    .into_iter()
                    .chain(OTHER_LOCALES.iter().copied())
                {
                    if locale_ready(name) {
                        ran.push(name);
                    } else {
                        skipped.push(name);
                    }
                }
                (ran, skipped)
            }
        }
    }
}

/// `compare_drawn` draws the command lines of `run` of `seed`, runs each on both programs in
/// every locale of the run, prints what differs, and asks that no hard difference stands.
fn compare_drawn(test: &str, seed: u64, run: Run) {
    common::forget_missing_folder_runs();
    common::forget_shared_rank_diffs();
    let (locales, skipped) = run.locales();
    let cases = run.cases();
    let found = on_workers(cases, run.workers(), |index| {
        run_case(index, seed, run, &locales)
    });
    let mut tally = Tally::new(BUDGET);
    for finding in found {
        tally.count(finding);
    }
    println!(
        "{test}: {} command lines in the locales {locales:?}, seed {seed:#x}",
        cases
    );
    if matches!(run, Run::Quick | Run::Wide) {
        let asked = (0..cases as u64)
            .filter(|&index| draws_random_bytes(run, index, seed))
            .count();
        println!(
            "{test}: {} of the command lines read the lines of UNDER_FILTER: -R on a whole \
             line beside a filter of -d, -f, -i or -b, one --random-source file to both \
             programs, and an expectation of the bytes",
            asked
        );
    }
    if !skipped.is_empty() {
        println!("{test}: skipped {skipped:?}: the system holds no such locale");
    }
    tally.print_locales(test, &locales);
    tally.print_kinds(test);
    println!(
        "{test}: {} runs were accepted where the reference dies on a signal after the words \
         about the folder of `-T`",
        common::missing_folder_runs()
    );
    tally.print_reports();
    tally.print_soft_shapes(test, "wording");
    common::print_shared_rank_diffs(test);
    assert_eq!(
        tally.hard(),
        0,
        "{test}: {tally_soft} soft findings on words of failures are accepted; see the \
         FZ lines above for the {} hard differences (the seed is {seed:#x})",
        tally.hard(),
        tally_soft = tally.soft()
    );
}

/// `draws_random_bytes` tells whether case `index` of `seed` is one of the runs that read
/// [`UNDER_FILTER`]: `-R` on a whole line beside a filter of `-d`, `-f`, `-i` or `-b`, with one
/// `--random-source` file named to both programs and an expectation of the bytes.
fn draws_random_bytes(run: Run, index: u64, seed: u64) -> bool {
    let plan = run.draw(index, seed);
    plan.expect == Expect::Equal
        && plan
            .args
            .iter()
            .any(|arg| arg == "--random-source" || arg == "--sort=random")
        && plan
            .args
            .iter()
            .any(|arg| matches!(arg.as_str(), "-d" | "-f" | "-i" | "-b"))
}

/// `run_case` compares both programs on case `index` of `seed` in every locale of `locales`,
/// and returns one report per difference found, each with the locale it came from.
fn run_case(index: usize, seed: u64, run: Run, locales: &[&'static str]) -> Vec<Report> {
    let plan = run.draw(index as u64, seed);
    let mut found = Vec::new();
    for &locale in locales {
        let case = plan.case(locale);
        if let Some(drift) = drift("random_lines", &case) {
            // Two sentences of one refusal of an option make one accepted difference: both
            // programs refused the same value, and `clap` words the sentence of a wrong
            // command line for each program on its own.
            let kind = match (plan.refused, drift.kind) {
                (true, Kind::WordsText) => Kind::Refused,
                (_, kind) => kind,
            };
            let verdict = match kind {
                Kind::Refused => Verdict::Accepted,
                Kind::WordsText => Verdict::Soft,
                Kind::Status
                | Kind::Bytes
                | Kind::WordsClass
                | Kind::OursTimeout
                | Kind::ReferenceTimeout => Verdict::Hard,
            };
            // A hard difference is read from the case itself, so the run keeps it: the files,
            // both outputs and both statuses stand in the folder the report names.
            let kept = drift
                .hard()
                .then(|| common::dump("random_lines", index, seed, locale, &case, &drift));
            let line = format!(
                "FZ|{}|{index}|{locale}|case={}|args={:?}|stdin={:?}|files={:?}|shapes={:?}|made={}|{}\n{}",
                kind.name(),
                kept.map_or_else(|| "-".to_string(), |folder| folder.display().to_string()),
                plan.args,
                common::report_bytes(&plan.stdin, plan.clip),
                plan.files
                    .iter()
                    .map(|(name, bytes)| (
                        String::from_utf8_lossy(name).into_owned(),
                        common::report_bytes(bytes, plan.clip)
                    ))
                    .collect::<Vec<_>>(),
                plan.shapes,
                plan.made.len(),
                plan.expect.name(),
                drift.report,
            );
            found.push(Report {
                locale,
                kind: kind.name(),
                verdict,
                shape: (verdict == Verdict::Soft).then(|| words_shape(&line)),
                note: None,
                line,
            });
        }
    }
    found
}

/// `drawn_lines` expands the test that draws the command lines of one run of one seed, so that
/// the name of the test, the name the report prints, and the seed and run of the comparison stand
/// in one place.
macro_rules! drawn_lines {
    ( $(#[$attribute:meta])* $name:ident, $seed:expr, $run:expr ) => {
        #[test]
        $(#[$attribute])*
        fn $name() {
            compare_drawn(stringify!($name), $seed, $run);
        }
    };
}

drawn_lines!(
    drawn_command_lines_answer_like_uusort_in_the_two_locales,
    SEED,
    Run::Quick
);

drawn_lines!(
    #[ignore = "a large count in every locale the system holds, run with --ignored when a \
            machine may spend hours"]
    many_drawn_command_lines_answer_like_uusort_in_every_locale_the_system_holds,
    SEED,
    Run::Wide
);

drawn_lines!(
    #[ignore = "a large count of another seed, run with --ignored when a machine may spend hours"]
    many_drawn_command_lines_of_the_second_seed_answer_like_uusort_in_every_locale_the_system_holds,
    SEED_B,
    Run::Wide
);

drawn_lines!(
    #[ignore = "a large count of another seed, run with --ignored when a machine may spend hours"]
    many_drawn_command_lines_of_the_third_seed_answer_like_uusort_in_every_locale_the_system_holds,
    SEED_C,
    Run::Wide
);

drawn_lines!(
    #[ignore = "a large count of another seed, run with --ignored when a machine may spend hours"]
    many_drawn_command_lines_of_the_fourth_seed_answer_like_uusort_in_every_locale_the_system_holds,
    SEED_D,
    Run::Wide
);

drawn_lines!(
    #[ignore = "a large count of another seed, run with --ignored when a machine may spend hours"]
    many_drawn_command_lines_of_the_fifth_seed_answer_like_uusort_in_every_locale_the_system_holds,
    SEED_E,
    Run::Wide
);

drawn_lines!(
    #[ignore = "a large count of another seed, run with --ignored when a machine may spend hours"]
    many_drawn_command_lines_of_the_sixth_seed_answer_like_uusort_in_every_locale_the_system_holds,
    SEED_F,
    Run::Wide
);

/// The seed of the run over inputs that spill.
const SEED_SPILL: u64 = 0x5370_696C_6C53_6564;

/// The second seed of the run over inputs that spill.
const SEED_SPILL_B: u64 = 0x5370_696C_6C54_6869;

/// The third seed of the run over inputs that spill.
const SEED_SPILL_C: u64 = 0x5370_696C_6C55_7365;

/// The count of command lines of the default run over inputs that spill, each in both
/// locales.
const SPILL_CASES: usize = 10;

/// The count of command lines of an ignored run over inputs that spill, each in both locales.
const SPILL_MANY: usize = 400;

/// The count of threads a run over inputs that spill compares command lines on, fewer than
/// the draw of a few lines takes: see [`Run::workers`].
const SPILL_WORKERS: usize = 4;

drawn_lines!(
    /// A run of ten command lines over inputs that spill writes the bytes of the reference, in
    /// the two locales.
    spilled_command_lines_answer_like_uusort_in_the_two_locales,
    SEED_SPILL,
    Run::Spill(SPILL_CASES)
);

drawn_lines!(
    /// Four hundred command lines over inputs that spill write the bytes of the reference, in the
    /// two locales.
    #[ignore = "400 command lines of the spill draw, run with --ignored when the machine may be \
            spared"]
    many_spilled_command_lines_answer_like_uusort_in_the_two_locales,
    SEED_SPILL,
    Run::Spill(SPILL_MANY)
);

drawn_lines!(
    /// Four hundred command lines of another seed over inputs that spill write the bytes of the
    /// reference, in the two locales.
    #[ignore = "400 command lines of another seed of the spill draw, run with --ignored when the \
            machine may be spared"]
    many_spilled_command_lines_of_the_second_seed_answer_like_uusort_in_the_two_locales,
    SEED_SPILL_B,
    Run::Spill(SPILL_MANY)
);

drawn_lines!(
    /// Four hundred command lines of another seed over inputs that spill write the bytes of the
    /// reference, in the two locales.
    #[ignore = "400 command lines of another seed of the spill draw, run with --ignored when the \
            machine may be spared"]
    many_spilled_command_lines_of_the_third_seed_answer_like_uusort_in_the_two_locales,
    SEED_SPILL_C,
    Run::Spill(SPILL_MANY)
);

/// How often each shape of the spill draw is reached, counted over the command lines of one
/// seed and printed by the test that asserts it.
#[derive(Debug, Default)]
struct SpillReached {
    sorts_that_write_runs: usize,
    sorts_that_hold_one_run: usize,
    merge_over_a_small_batch: usize,
    merge_in_one_pass: usize,
    compressed_runs: usize,
    missing_folder: usize,
    deep_folder: usize,
    wide_batch: usize,
    several_files: usize,
    of_stdin: usize,
    numeric: usize,
    keys: usize,
    separator: usize,
    reversed: usize,
    stable: usize,
    unique: usize,
    zero_terminated: usize,
    checked: usize,
    output: usize,
    least_bytes: usize,
    most_bytes: usize,
    least_lines: usize,
    most_lines: usize,
}

/// The draw of inputs that spills reaches every shape of the runs and of the merge, and holds
/// the lines and the bytes between the counts its own constants name, so that a shape dropped
/// from the draw by an edit is reported rather than run without.
#[test]
fn the_spill_draw_reaches_every_shape_of_the_runs_and_the_merge() {
    fn texts_of(plan: &Plan) -> Vec<&[u8]> {
        plan.files
            .iter()
            .filter(|(name, _)| !name.ends_with(b".keep"))
            .map(|(_, text)| text.as_slice())
            .chain(std::iter::once(plan.stdin.as_slice()))
            .collect()
    }

    fn given(args: &[String], letters: &[&str]) -> bool {
        args.iter().any(|arg| letters.contains(&arg.as_str()))
    }

    let mut reached = SpillReached {
        least_bytes: usize::MAX,
        least_lines: usize::MAX,
        ..SpillReached::default()
    };
    for index in 0..SPILL_MANY as u64 {
        let plan = draw_spill(index, SEED_SPILL);
        let args = plan.args.as_slice();
        let texts = texts_of(&plan);
        let bytes = texts.iter().map(|text| text.len()).sum();
        let lines = texts
            .iter()
            .map(|text| {
                text.iter()
                    .filter(|&&byte| byte == b'\n' || byte == 0)
                    .count()
            })
            .sum();
        reached.least_bytes = reached.least_bytes.min(bytes);
        reached.most_bytes = reached.most_bytes.max(bytes);
        reached.least_lines = reached.least_lines.min(lines);
        reached.most_lines = reached.most_lines.max(lines);
        let budget = value(args, "-S")
            .and_then(|size| {
                SPILL_BUFFERS
                    .iter()
                    .find(|(name, _)| *name == size)
                    .map(|(_, bytes)| *bytes)
            })
            .expect("every command line of the spill draw names a size of the draw");
        let files = plan
            .files
            .iter()
            .filter(|(name, _)| !name.ends_with(b".keep"))
            .count();
        let batch = value(args, "--batch-size").and_then(|size| size.parse::<usize>().ok());
        if given(args, &["-m"]) {
            match batch {
                Some(size) if size < files => reached.merge_over_a_small_batch += 1,
                Some(_) => reached.merge_in_one_pass += 1,
                None => {}
            }
        } else if bytes > budget {
            reached.sorts_that_write_runs += 1;
        } else {
            reached.sorts_that_hold_one_run += 1;
        }
        if given(args, &["--compress-program"]) {
            reached.compressed_runs += 1;
        }
        match value(args, "-T") {
            Some("noflow") => reached.missing_folder += 1,
            Some(dir) if dir.contains("deep") => reached.deep_folder += 1,
            _ => {}
        }
        if batch == Some(16) {
            reached.wide_batch += 1;
        }
        if files > 1 {
            reached.several_files += 1;
        }
        if !plan.stdin.is_empty() {
            reached.of_stdin += 1;
        }
        if given(args, &["-n", "--sort=numeric"]) {
            reached.numeric += 1;
        }
        if given(args, &["-k"]) {
            reached.keys += 1;
        }
        if given(args, &["-t"]) {
            reached.separator += 1;
        }
        if given(args, &["-r"]) {
            reached.reversed += 1;
        }
        if given(args, &["-s"]) {
            reached.stable += 1;
        }
        if given(args, &["-u"]) {
            reached.unique += 1;
        }
        if given(args, &["-z"]) {
            reached.zero_terminated += 1;
        }
        if args
            .iter()
            .any(|arg| arg == "-c" || arg == "-C" || arg.starts_with("--check"))
        {
            reached.checked += 1;
        }
        if given(args, &["-o", "--output"]) {
            reached.output += 1;
        }
    }
    println!("{reached:#?}");
    for (shape, count) in [
        (
            "a sort that writes runs to the folder of -T",
            reached.sorts_that_write_runs,
        ),
        (
            "a sort that holds its lines in one run",
            reached.sorts_that_hold_one_run,
        ),
        (
            "a merge over a batch of fewer files",
            reached.merge_over_a_small_batch,
        ),
        ("a merge in one pass", reached.merge_in_one_pass),
        (
            "runs written through a compress program",
            reached.compressed_runs,
        ),
        ("a folder of -T that is not there", reached.missing_folder),
        ("a folder of -T below another", reached.deep_folder),
        ("a batch of sixteen inputs", reached.wide_batch),
        ("a case of several files", reached.several_files),
        ("a case of the standard input", reached.of_stdin),
        ("a case of the order of a number", reached.numeric),
        ("a case of a key", reached.keys),
        ("a case of a separator", reached.separator),
        ("a case of a reverse", reached.reversed),
        ("a case of a stable run", reached.stable),
        ("a case of a -u", reached.unique),
        ("a case of a -z", reached.zero_terminated),
        ("a case of a check", reached.checked),
        ("a case of a file of -o", reached.output),
    ] {
        assert!(
            count > 0,
            "the spill draw never reaches {shape}: {count} of {SPILL_MANY}"
        );
    }
    assert!(
        reached.least_bytes >= SPILL_LEAST_BYTES
            && reached.most_bytes <= SPILL_MOST_BYTES + SPILL_MOST_BYTES / 16,
        "the inputs of the spill draw hold {} to {} bytes, which stands outside {} to {}",
        reached.least_bytes,
        reached.most_bytes,
        SPILL_LEAST_BYTES,
        SPILL_MOST_BYTES + SPILL_MOST_BYTES / 16
    );
    assert!(
        reached.least_lines >= SPILL_LEAST_LINES
            && reached.most_lines <= SPILL_MOST_LINES + SPILL_MOST_LINES / 10,
        "the inputs of the spill draw hold {} to {} lines, which stands outside {} to {}",
        reached.least_lines,
        reached.most_lines,
        SPILL_LEAST_LINES,
        SPILL_MOST_LINES
    );
}

drawn_lines!(
    /// The shapes of a real input answer like the reference: a line bigger than a buffer, a line of
    /// nothing but blanks, a zero byte inside a line, bytes that are no UTF-8 where the locale reads
    /// characters, a file of carriage returns, a last line with no terminator, nothing at all among
    /// files that hold lines, a thousand equal lines, a thousand lines that differ in their last byte
    /// only, one file named twice, a folder, a name of nothing, and the standard input read beside
    /// the named files.
    drawn_input_shapes_answer_like_uusort_in_the_two_locales,
    SEED_G,
    Run::Shaped
);

drawn_lines!(
    #[ignore = "a large count of the shapes of an input, run with --ignored when a machine may spend \
            hours"]
    many_drawn_input_shapes_answer_like_uusort_in_the_two_locales,
    SEED_G,
    Run::ManyShaped
);

drawn_lines!(
    #[ignore = "a large count of the shapes of another seed, run with --ignored when a machine may \
            spend hours"]
    many_drawn_input_shapes_of_the_second_seed_answer_like_uusort_in_the_two_locales,
    SEED_H,
    Run::ManyShaped
);

drawn_lines!(
    #[ignore = "a large count of the shapes of another seed, run with --ignored when a machine may \
            spend hours"]
    many_drawn_input_shapes_of_the_third_seed_answer_like_uusort_in_the_two_locales,
    SEED_I,
    Run::ManyShaped
);

/// The input of the command lines that mark an open order. The lines hold a number, a
/// number with a unit letter, blanks before the number, a tab, and a line of nothing.
const MARKED_INPUT: &[u8] = b"  12 34 56\n1.5x 2 3 4\n\t-7 z\n0 00 0k 1e3\n  -2.5 q r s\n\n";

/// Every marking line a run of `--debug` writes stands under the same line as the marking
/// lines of the reference do, for the orders whose whole result is open.
///
/// The order of the lines of these command lines is open: the reference reads a whole line
/// as a number before it reads any key of `-n`, and the order of `-V` has no key of its
/// own. The comparison therefore joins every line with the marking lines below it and asks
/// that the pairs of one program be the pairs of the other, byte for byte, whatever order
/// the two put the lines in. Most keys here reach nothing: their end stands before their
/// start, their start stands past the last field of the line, or their range is empty, and
/// a marking line of nothing is the hardest one to place.
#[test]
fn the_marking_lines_of_an_open_order_stand_under_the_same_line_as_the_reference() {
    let cases = [
        // A number of one key read over two fields.
        Case::bytes(&["-k", "1,2", "--debug", "-n"], MARKED_INPUT).expect(Expect::Marked),
        // Two number keys of the same line, the second one at a character position.
        Case::bytes(
            &["-n", "-b", "-k", "2", "-k", "2.5", "--debug"],
            MARKED_INPUT,
        )
        .expect(Expect::Marked),
        // `-b` of the whole command and a `b` of the end of a key.
        Case::bytes(&["-n", "-f", "-b", "-k", "3,5b", "--debug"], MARKED_INPUT)
            .expect(Expect::Marked),
        // A human-numeric key whose end lies before its start, with the filters of `-d`.
        Case::bytes(&["-n", "-d", "-b", "-k", "3.4,2h", "--debug"], MARKED_INPUT)
            .expect(Expect::Marked),
        // A key that starts past the last field of a line cut by `-t`, of a `-u`.
        Case::bytes(
            &["-t", "|", "--debug", "-n", "-u", "-k", "3.5,2"],
            MARKED_INPUT,
        )
        .expect(Expect::Marked),
        // A key of `-V` whose end lies before its start, reversed, of a stable run.
        Case::bytes(
            &["-n", "-b", "-r", "-s", "-k", "4,3.0V", "--debug"],
            MARKED_INPUT,
        )
        .expect(Expect::Marked),
        // The same key of the human-numeric order, which marks a unit letter too.
        Case::bytes(
            &["-n", "-b", "-r", "-s", "-k", "4,3.0h", "--debug"],
            MARKED_INPUT,
        )
        .expect(Expect::Marked),
        // A dictionary key of a `-u`, where one line of an equal group stands.
        Case::bytes(&["-n", "-u", "-k", "2d", "--debug"], MARKED_INPUT).expect(Expect::Marked),
        // A key of one character.
        Case::bytes(&["-n", "-k", "4,4", "--debug"], MARKED_INPUT).expect(Expect::Marked),
        // A month key over two fields.
        Case::bytes(&["-M", "-k", "1,2M", "--debug"], MARKED_INPUT).expect(Expect::Marked),
        // A general-numeric key, which marks the text its cut keeps.
        Case::bytes(&["-g", "-k", "2,3g", "--debug"], MARKED_INPUT).expect(Expect::Marked),
        // A key that starts past the end of the line, of a stable run.
        Case::bytes(&["-n", "-s", "-k", "3.5", "--debug"], MARKED_INPUT).expect(Expect::Marked),
        // Two keys whose letters mix the blanks of `b` and the reverse of `r`.
        Case::bytes(
            &["-n", "-f", "-k", "1.1nb", "-k", "4,2hr", "--debug"],
            MARKED_INPUT,
        )
        .expect(Expect::Marked),
        // A number key of an empty range beside a month key.
        Case::bytes(
            &["-n", "-k", "2.4,2", "--debug", "-b", "-s", "-k", "4M"],
            MARKED_INPUT,
        )
        .expect(Expect::Marked),
    ];
    common::check(
        "the_marking_lines_of_an_open_order_stand_under_the_same_line_as_the_reference",
        None,
        &cases,
    );
}

/// A run whose `-T` folder is not there answers with the same words and the same status in
/// both programs, whether or not it spills.
///
/// Both programs ask for the folder at the first moment a filled buffer has to be handed to
/// another read, and both take the size of that buffer from `-S` as it stands, so `-S 1` fills
/// a buffer of both and `-S 1M` keeps both of them from spilling on this input. The words of
/// the refused folder are the words of the read that could not be done, which is why the run
/// of `-S 1` ends the same way in both programs.
#[test]
fn a_temporary_folder_that_is_not_there_is_answered_by_both_programs_or_by_neither() {
    let lines: Vec<u8> = b"x\n".repeat(100_000);
    let cases = [
        Case::bytes(&["-T", "noflow", "-S", "1"], &lines),
        Case::bytes(&["-T", "noflow", "-S", "1M"], &lines),
        Case::bytes(&["-T", "noflow", "-S", "1", "--sort=random"], &lines),
        Case::bytes(&["-T", "noflow", "-S", "1M", "--sort=random"], &lines),
    ];
    common::check(
        "a_temporary_folder_that_is_not_there_is_answered_by_both_programs_or_by_neither",
        None,
        &cases,
    );
}

/// A folder operand under a check is a read that fails, and a failing read of a check says
/// nothing.
///
/// The reference opens the file of a check and lets a thread of its own read it. The open of a
/// folder succeeds, the read of it fails, and the words of that failure travel back to the
/// thread alone: the check of the folder therefore ends with no line out of order, no word, and
/// status 0, the answer of an empty stream. `ssort` reads a folder the same way under a check,
/// so the check of a folder answers alike in both programs, also where a plain merge of the same
/// operand reports the failing read and exits 2.
///
/// A check and a second operand cannot reach that shape, because the reference rejects the list
/// of operands before it reads anything. That command line is here to show that the answer of a
/// folder belongs to the single operand alone.
#[test]
fn a_lone_folder_operand_under_a_check_is_answered_as_a_file_that_follows_itself() {
    let cases = [
        Case::line(&["-c", "fz-dir"]).file(b"fz-dir/.keep", b""),
        Case::line(&["-C", "fz-dir"]).file(b"fz-dir/.keep", b""),
        Case::line(&["--check=diagnose-first", "fz-dir"]).file(b"fz-dir/.keep", b""),
        Case::line(&["-c", "a.txt", "fz-dir"])
            .file(b"a.txt", b"a\nb\n")
            .file(b"fz-dir/.keep", b""),
    ];
    common::check(
        "a_lone_folder_operand_under_a_check_is_answered_as_a_file_that_follows_itself",
        None,
        &cases,
    );
}

/// A merge that reaches a folder operand writes what it read before that read failed.
///
/// Both programs write the merged lines as they read them, so when a readable file stands ahead of
/// the folder, the lines of that file are on stdout before the read of the folder fails: the run
/// exits 2 with those lines behind the words of the error. The lines are the merge of the operands
/// it could read, and the failing operand stands in no part of them, because the reference reads
/// its inputs one after another with one reader that ends at the first read that fails.
///
/// An operand that is not there at all is answered the same in both programs whether it stands
/// first or last, and a merge whose first operand is the folder writes nothing in either program,
/// because that read fails before a line of any input was had.
#[test]
fn a_merge_that_reaches_a_folder_operand_writes_what_it_had_already_read() {
    let cases = [
        Case::line(&["-m", "a.txt", "fz-dir"])
            .file(b"a.txt", b"b\na\n")
            .file(b"fz-dir/.keep", b""),
        Case::line(&["-m", "fz-dir", "a.txt"])
            .file(b"a.txt", b"b\na\n")
            .file(b"fz-dir/.keep", b""),
        Case::line(&["-m", "fz-dir"]).file(b"fz-dir/.keep", b""),
        Case::line(&["-m", "a.txt", "nofile.txt"]).file(b"a.txt", b"b\na\n"),
        Case::line(&["-m", "nofile.txt", "a.txt"]).file(b"a.txt", b"b\na\n"),
    ];
    common::check(
        "a_merge_that_reaches_a_folder_operand_writes_what_it_had_already_read",
        None,
        &cases,
    );
}

/// The lines that one key reaches stand together, also when another line is a megabyte long.
///
/// With a line of [`ENORMOUS_LINE`] bytes in the input, the lines whose `-n` key is 7, 7 and
/// 1e20 must come out as the reference writes them, with the two lines of 7 side by side. The
/// same input without the long line and a run that compares whole lines guard the cases around
/// it.
#[test]
fn the_lines_of_one_key_stand_together_around_a_line_of_a_megabyte() {
    let mut long: Vec<u8> = Vec::with_capacity(ENORMOUS_LINE + 2);
    long.push(b'3');
    long.resize(ENORMOUS_LINE + 1, b'a');
    long.push(b'\n');
    let ties: &[u8] = b"99999999999999999999\n007 007\n 4  100  -7\n007\t10 \0 42  100\n\
                        -1 -+ +3 007\n";
    let with_long = |args: &[&str]| {
        Case::line(args)
            .file(b"fz-a.txt", &long)
            .file(b"fz-b.txt", ties)
    };
    let cases = [
        // The key of the whole line, of the minimal witness.
        with_long(&["-n", "fz-a.txt", "fz-b.txt"]),
        // The same run, stable.
        with_long(&["-n", "-s", "fz-a.txt", "fz-b.txt"]),
        // A key that starts past the end of every short line, so most keys are equal.
        with_long(&["-k", "10,3.2rf", "fz-a.txt", "fz-b.txt"]),
        // The same two files without the long line: the lines of one key stand together in
        // both programs.
        Case::line(&["-n", "fz-b.txt"]).file(b"fz-b.txt", ties),
        Case::line(&["-n", "-s", "fz-b.txt"]).file(b"fz-b.txt", ties),
        // Orders that compare the whole line keep both programs together over the same input.
        with_long(&["fz-a.txt", "fz-b.txt"]),
        with_long(&["-s", "fz-a.txt", "fz-b.txt"]),
        with_long(&["-u", "fz-a.txt", "fz-b.txt"]),
    ];
    common::check(
        "the_lines_of_one_key_stand_together_around_a_line_of_a_megabyte",
        None,
        &cases,
    );
}

/// A key that carries an ordering option of its own keeps the direction of the whole line,
/// also where the reference takes its fast path for an ASCII case-insensitive sort.
///
/// `-r -k 1f -f` asks for a reverse sort of one key whose only ordering option is `f`. The fast
/// path of the reference looks for exactly that shape and compares the whole line with a fold
/// over the ASCII letters, reversed by the global `-r`: it never reads the letter of the key.
/// `ssort` reads the letter, and both answer the same way here, because a key that spans the
/// whole line and carries nothing but `f` sorts the whole line under the direction the command
/// gives, which is the very order the fast path of the reference writes. `-f -k 1fr` holds no
/// global `-r` at all, so neither program reverses anything, and the two agree again.
#[test]
fn a_key_of_f_alone_answers_the_reference_under_a_global_reverse() {
    const LINES: &[u8] = b"\n100 10\n1000000000000000000000000 \t 4  4\n\n";
    let cases = [
        // The witness of a drawn case: the reference writes the long line first.
        Case::bytes(&["-r", "-k", "1f", "-f"], LINES),
        // The key carries the reverse itself, and the reference reads it from the
        // global `-r`, which this command line does not hold at all.
        Case::bytes(&["-f", "-k", "1fr"], LINES),
    ];
    common::check(
        "a_key_of_f_alone_answers_the_reference_under_a_global_reverse",
        None,
        &cases,
    );
}

/// Where the fast path for an ASCII case-insensitive sort is out of reach of the reference,
/// a key of `f` under a global `-f` and a global `-r` answers the same in both programs.
///
/// Every command line here stands one step away from the command line of the test above:
/// one option more, or one option less, and the reference leaves the whole-line compare
/// behind, so its general path and `ssort` answer with the same four lines.
#[test]
fn a_key_of_f_answers_alike_where_the_case_insensitive_fast_path_is_out_of_reach() {
    const LINES: &[u8] = b"\n100 10\n1000000000000000000000000 \t 4  4\n\n";
    let cases = [
        // Without the global `-f`, the fold belongs to the key alone.
        Case::bytes(&["-r", "-k", "1f"], LINES),
        // With a second key, the run no longer reads one key.
        Case::bytes(&["-r", "-k", "1f", "-k", "2", "-f"], LINES),
        // With an end written out, the key selects a part of the line.
        Case::bytes(&["-r", "-k", "1,9f", "-f"], LINES),
        // With the blanks of `b` beside the `f`, the fold is no single option.
        Case::bytes(&["-r", "-k", "1fb", "-f"], LINES),
        // With the order of a number, the compare of the whole line is no byte compare.
        Case::bytes(&["-n", "-r", "-k", "1f", "-f"], LINES),
        // Without a reverse at all, both directions already stand together.
        Case::bytes(&["-f", "-k", "1f"], LINES),
    ];
    common::check(
        "a_key_of_f_answers_alike_where_the_case_insensitive_fast_path_is_out_of_reach",
        None,
        &cases,
    );
}

/// The `--debug` marker of a number the parse reads as none stands where the selection
/// begins, whatever blanks the line of that number holds in front.
///
/// The reference parses a line of no digit to an empty range at its first byte, and the
/// scan for a first non-blank that would move the marker looks at the already-collapsed
/// empty range, so it never moves the marker. A line that is no number keeps its
/// no-match marker at the byte the selection of the key began at — here the whole line,
/// and once a key position behind the front of the line.
#[test]
fn an_invalid_number_marks_no_match_at_the_byte_the_selection_begins_at() {
    let cases = [
        // A minus and blanks, but no digit: the marker sits at column 0, not at the
        // minus.
        Case::bytes(&["--debug", "-n"], b" \t  -\t,\n1 x\n"),
        Case::bytes(&["--debug", "-n"], b"   \n"),
        Case::bytes(&["--debug", "-g"], b"   \n"),
        Case::bytes(&["--debug", "-h"], b"  hello\n"),
        // A run of zeros still earns the widening over the zeros, the minus and the
        // point, so it guards the branch the empty parse does not take.
        Case::bytes(&["--debug", "-h"], b"000k\n"),
        // A key selection that begins behind the blanks of the line: the marker sits
        // at the byte the key names, not at the first non-blank within it.
        Case::bytes(&["--debug", "-k", "2.3n"], b"  7abc\n5\n"),
        // The same from the witness of a drawn case: a human-numeric key over a line
        // of no number at all.
        Case::bytes(
            &["--debug", "-k", "1,4.0h", "--sort=general-numeric", "-b"],
            b"\t   \x1b[0m  \xff\xff\n",
        ),
    ];
    common::check(
        "an_invalid_number_marks_no_match_at_the_byte_the_selection_begins_at",
        None,
        &cases,
    );
}

/// One `--random-source` file gives both programs the same 16-byte salt, and with no character
/// filter standing the rank of a line is the hash the reference itself takes: the two orders are
/// one order, which these cases ask byte for byte. A source longer than one read of the reference
/// asks the salt to fold the whole file, which is the part of the hash that walks a long input
/// several words at a time. A source of more than a megabyte asks the cap that stops the reading,
/// and a run of `-S` that spills its lines to disk draws its order from the same salt.
#[test]
fn the_random_order_of_a_random_source_is_the_order_of_the_reference() {
    const LINES: &[u8] = b"alpha\nbeta\ngamma\ndelta\nepsilon\nzeta\n";
    const WORDS: &[u8] = b"apple\nApple\nbanana\ndate\n0012\n\tblank\n";
    const KEYED: &[u8] = b"1 a\n1 b\n1\tc\n2 d\n";
    const SEED: &[u8] = b"seedseedseedseedseedseedseedseed";
    // Nine bytes of a source behind which the line `00 0c` and the line `00 0d` draw one rank.
    // The compare of the reference calls such a pair one group and leaves both where its sort
    // left them, so the copies of one line stand apart in its output. Every case below compares
    // the bytes of the reference, the apart order of those two lines among them.
    const ONE_RANK: &[u8] = b"\x3e\x29\xc1\x96\x54\x21\x66\xcd\xc9";
    const FIRST_RANKED: &[u8] = b"\x00\x0c\n\x00\x0d\n\x00\x0c\n";
    const SECOND_RANKED_FIRST: &[u8] = b"\x00\x0d\n\x00\x0c\n";
    // Six hundred bytes of a fixed walk: the first read of the reference takes 8 KiB,
    // so these reach its hash in one piece and ask the long way through it.
    let long: Vec<u8> = (0..600u32).map(|n| (n * 37 + 11) as u8).collect();
    // Twenty thousand bytes ask the salt of a source that the reference reads more than once,
    // the fold walking the file in pieces of 8 KiB.
    let twice: Vec<u8> = (0..20_000u32).map(|n| (n * 37 + 11) as u8).collect();
    // The furthest the reference reads of a source: a megabyte of the same walk, and two
    // tails of four thousand bytes that part company behind the cap. Two sources that agree
    // over the megabyte both stand for their first megabyte, so both answer one order.
    let head: Vec<u8> = (0..1024 * 1024u32).map(|n| (n * 37 + 11) as u8).collect();
    let tail_a: Vec<u8> = (0..4096u32).map(|n| (n * 91 + 3) as u8).collect();
    let tail_b: Vec<u8> = (0..4096u32)
        .map(|n| (200 - (n * 91 + 3) % 200) as u8)
        .collect();
    let mut capped_a = head.clone();
    capped_a.extend_from_slice(&tail_a);
    let mut capped_b = head.clone();
    capped_b.extend_from_slice(&tail_b);
    let cases = [
        Case::bytes(&["-R", "--random-source", "fz-seed"], LINES)
            .file(b"fz-seed", SEED)
            .expect(Expect::Equal),
        Case::bytes(
            &["--sort=random", "--random-source", "fz-seed", "-u"],
            WORDS,
        )
        .file(b"fz-seed", SEED)
        .expect(Expect::Equal),
        Case::bytes(&["-R", "--random-source", "fz-seed", "-s"], WORDS)
            .file(b"fz-seed", SEED)
            .expect(Expect::Equal),
        Case::bytes(&["-u", "-k", "1,1R", "--random-source", "fz-seed"], KEYED)
            .file(b"fz-seed", SEED)
            .expect(Expect::Equal),
        Case::bytes(&["-R", "--random-source", "fz-seed"], WORDS)
            .file(b"fz-seed", &long)
            .expect(Expect::Equal),
        // A source of more than one read.
        Case::bytes(&["-R", "--random-source", "fz-seed"], LINES)
            .file(b"fz-seed", &twice)
            .expect(Expect::Equal),
        // The two sources behind the cap of a megabyte, which both answer the order of
        // their first megabyte.
        Case::bytes(&["-R", "--random-source", "fz-seed"], LINES)
            .file(b"fz-seed", &capped_a)
            .expect(Expect::Equal),
        Case::bytes(&["-R", "--random-source", "fz-seed"], LINES)
            .file(b"fz-seed", &capped_b)
            .expect(Expect::Equal),
        // A run that spills its lines to disk draws its order from the same salt.
        Case::bytes(&["-R", "--random-source", "fz-seed", "-S", "32"], WORDS)
            .file(b"fz-seed", SEED)
            .expect(Expect::Equal),
        // Two lines of one rank stand in the order of their arrival in both programs, the
        // copies of one line apart, with no switch, with `-s`, and with `-r`.
        Case::bytes(
            &["--sort=random", "--random-source", "fz-seed"],
            FIRST_RANKED,
        )
        .file(b"fz-seed", ONE_RANK)
        .expect(Expect::Equal),
        Case::bytes(
            &["--sort=random", "--random-source", "fz-seed", "-s"],
            FIRST_RANKED,
        )
        .file(b"fz-seed", ONE_RANK)
        .expect(Expect::Equal),
        Case::bytes(
            &["--sort=random", "--random-source", "fz-seed", "-r"],
            FIRST_RANKED,
        )
        .file(b"fz-seed", ONE_RANK)
        .expect(Expect::Equal),
        // The same two lines drawn in the other order of their arrival.
        Case::bytes(
            &["--sort=random", "--random-source", "fz-seed"],
            SECOND_RANKED_FIRST,
        )
        .file(b"fz-seed", ONE_RANK)
        .expect(Expect::Equal),
    ];
    common::check(
        "the_random_order_of_a_random_source_is_the_order_of_the_reference",
        None,
        &cases,
    );
}

/// Every row of the random order beside a filter writes the bytes of the reference when both
/// programs read one `--random-source` file. A row of `-R` alone takes the rank of the whole
/// line as the key of the line. A row of `-R` beside `-f`, `-d`, `-i` or `-b` takes the
/// filtered compare of a pair for the equality of that pair, and the rank of the whole line
/// for the order of two groups, which is the answer `sortnet_textorder::compare_random`
/// gives. A row of `-c` asks `Verdict`: a disorder line names the program that writes the
/// line, so only the class of a message is shared between the two programs.
#[test]
fn every_row_of_the_random_fold_table_writes_the_bytes_of_the_reference() {
    const NAMES: &[u8] = b"a10\na2\nb1\nb1.tar\na01.tar\n";
    const FOLD: &[u8] = b"a\nA\nb\nB\na\nc\nC\nd\n";
    const DICT: &[u8] = b"a.b\nab\na-b\nc\nc.\nd\n";
    const KEYED: &[u8] = b"x a\ny A\nz b\nw B\nv a\n";
    const BLANKED: &[u8] = b"  a\na\n b\n  b\t\nc\n   c\n";
    const NONPRINTING: &[u8] = b"a\x01b\nab\na\x02b\nc\n\x01c\n\xc3\xa9c\n";
    const FILTERED_AND_CASE: &[u8] = b"a.b\nA-B\nab\nAB\nc\nc-\n";
    const MERGE_A: &[u8] = b"a01.tar\nb1.tar\n";
    const MERGE_B: &[u8] = b"b1\na2\na10\n";
    const Z_NAMES: &[u8] = b"a10\0a2\0b1\0b1.tar\0a01.tar\0";
    const Z_FOLD: &[u8] = b"a\0A\0b\0B\0a\0c\0C\0d\0";
    // Sixty-four bytes of a `--random-source` file, one whole read of the reference, which both
    // programs fold into the salt of every rank.
    const SALT: &[u8] = &[
        0x98, 0xc1, 0xcb, 0xf7, 0x9d, 0xc8, 0x78, 0x88, 0x98, 0x50, 0x36, 0x3c, 0x47, 0x18, 0xf2,
        0x4a, 0x7d, 0xdf, 0x3f, 0x42, 0x06, 0x74, 0x82, 0x50, 0xdb, 0x20, 0x52, 0xba, 0x17, 0xa7,
        0x6b, 0x58, 0xe0, 0xc7, 0xf8, 0x31, 0x90, 0x9e, 0x17, 0x27, 0xaf, 0xc3, 0x74, 0xb2, 0xd5,
        0x0a, 0x7c, 0x3a, 0x90, 0x2b, 0x6d, 0xb7, 0x18, 0xa2, 0xdd, 0x89, 0xd6, 0x9a, 0xda, 0x5c,
        0x0c, 0xad, 0xea, 0xd9,
    ];
    let mut cases: Vec<Case> = Vec::new();
    // A row of one file: the lines of `input` behind the name `fz-in.txt`, and the salt behind
    // the name `fz-seed`, which one option of the command line names to both programs. Every row
    // runs in `C`, where the plain byte order answers, and again in `en_US.UTF-8` where the
    // machine has the locale installed, where a collation weighs every line as well.
    let mut row = |args: &[&str], input: &'static [u8], expect: Expect| {
        let mut named: Vec<&str> = args.to_vec();
        named.push("--random-source");
        named.push("fz-seed");
        named.push("fz-in.txt");
        for locale in [LOCALE_C, LOCALE_UTF8] {
            if locale != LOCALE_C && !locale_ready(locale) {
                continue;
            }
            let mut case = Case::bytes(&named, b"")
                .file(b"fz-in.txt", input)
                .file(b"fz-seed", SALT)
                .expect(expect);
            if locale != LOCALE_C {
                case = case.var("LC_ALL", locale);
            }
            cases.push(case);
        }
    };
    // Names of files with a number and a suffix, ordered by the bytes of the whole line, which no
    // filter of the five below changes.
    for args in [
        &["-R"][..],
        &["-R", "-f"][..],
        &["-R", "-d"][..],
        &["-R", "-i"][..],
        &["-R", "-b"][..],
    ] {
        row(args, NAMES, Expect::Equal);
    }
    // The fold: lines that `-f`, `-d` and `-i` each read as fewer lines than the bytes are.
    for args in [
        &["-R"][..],
        &["-R", "-f"][..],
        &["-R", "-f", "-s"][..],
        &["-R", "-f", "-u"][..],
        &["-R", "-f", "-r"][..],
        &["-R", "-f", "-r", "-u"][..],
        &["-R", "-f", "-d"][..],
        &["-R", "-d"][..],
        &["-R", "-i"][..],
        &["-R", "-b"][..],
    ] {
        row(args, FOLD, Expect::Equal);
    }
    // The check of an order the run drew itself: the one line of a disorder names the program,
    // so the status and the class of the message are the question.
    for args in [
        &["-R", "-f", "-c"][..],
        &["-R", "-c"][..],
        &["-R", "-i", "-c"][..],
    ] {
        row(args, FOLD, Expect::Verdict);
    }
    // The dictionary and the non-printing filter over lines that differ by a dot and a dash.
    for args in [
        &["-R", "-d"][..],
        &["-R", "-d", "-u"][..],
        &["-R", "-i"][..],
        &["-R", "-d", "-i"][..],
    ] {
        row(args, DICT, Expect::Equal);
    }
    // A key of the second field carries the random order, which is the path that ranks the bytes
    // of the selection of the key, the selection of a row being the second field.
    for args in [
        &["-k2,2Rf"][..],
        &["-k2,2Rf", "-s"][..],
        &["-f", "-k2,2R"][..],
    ] {
        row(args, KEYED, Expect::Equal);
    }
    // The leading blanks, where the reference trims the blanks from the front of the line and
    // hashes what stands behind the blanks.
    for args in [&["-R", "-b"][..], &["-R"][..], &["-R", "-b", "-f"][..]] {
        row(args, BLANKED, Expect::Equal);
    }
    // The non-printing filter, whose dropped bytes stand inside a line.
    for args in [
        &["-R", "-i"][..],
        &["-R"][..],
        &["-R", "-i", "-u"][..],
        &["-R", "-d", "-i"][..],
    ] {
        row(args, NONPRINTING, Expect::Equal);
    }
    // A dictionary filter and the case filter together, the bytes of a group differing by a dot,
    // a dash and a letter case at once.
    for args in [
        &["-R", "-d", "-f"][..],
        &["-R", "-d", "-f", "-u"][..],
        &["-R", "-d", "-f", "-r"][..],
        &["-R", "-i"][..],
        &["-R", "-d"][..],
        &["-R", "-f"][..],
    ] {
        row(args, FILTERED_AND_CASE, Expect::Equal);
    }
    // The version order beside the random one: the random order answers, and `-V` alone is the
    // order of the version compare, which no salt touches.
    for args in [
        &["-V", "-R", "-f"][..],
        &["-V", "-R"][..],
        &["-V", "-f"][..],
        &["-R", "-f", "-V"][..],
    ] {
        row(args, FOLD, Expect::Equal);
    }
    // The lines of the zero byte, where the reference reads records instead of lines.
    row(&["-z", "-R"], Z_NAMES, Expect::Equal);
    for args in [
        &["-z", "-R", "-f"][..],
        &["-z", "-R", "-f", "-u"][..],
        &["-z", "-R", "-d"][..],
    ] {
        row(args, Z_FOLD, Expect::Equal);
    }
    // A merge of two files that already follow the order of the bytes, where the random order
    // reads the whole line of each file.
    for args in [
        &["-m", "-R"][..],
        &["-m", "-R", "-f"][..],
        &["-m", "-R", "-d"][..],
    ] {
        let mut named: Vec<&str> = args.to_vec();
        named.push("--random-source");
        named.push("fz-seed");
        named.push("fz-a.txt");
        named.push("fz-b.txt");
        for locale in [LOCALE_C, LOCALE_UTF8] {
            if locale != LOCALE_C && !locale_ready(locale) {
                continue;
            }
            let mut case = Case::bytes(&named, b"")
                .file(b"fz-a.txt", MERGE_A)
                .file(b"fz-b.txt", MERGE_B)
                .file(b"fz-seed", SALT)
                .expect(Expect::Equal);
            if locale != LOCALE_C {
                case = case.var("LC_ALL", locale);
            }
            cases.push(case);
        }
    }
    common::check(
        "every_row_of_the_random_fold_table_writes_the_bytes_of_the_reference",
        None,
        &cases,
    );
}

/// Which line `-u` keeps of a group of equal keys, and what `-C` answers of an input that
/// already stands in one of the orders the design decision D30 leaves open, are the order's
/// own.
///
/// A global `-n` with a `-k` makes the reference compare a number read from the whole line
/// before any key, which the design decision names open, and the hash of `-R` calls another
/// pair of lines equal than the byte order of a merge does. Either way a group of equal
/// keys holds more than one line that may stand, and a check of such an order asks the
/// order itself whether the input already stands in it. The status, the count of lines,
/// and the words are what the openness leaves to compare here; the marking lines of
/// `--debug` stand under the lines of the test above, where no decision leaves an order
/// open and both programs write the same bytes.
#[test]
fn an_open_order_keeps_its_own_line_of_a_group_and_answers_its_own_check() {
    const KEYS: &[u8] = b"1 a\n1 b\n1\tc\n2 d\n";
    const NUMBERS: &[u8] = b"1 a\n1 b\n11 c\n2 d\n";
    let cases = [
        // The own order of `-R` over a group of three lines of one key.
        Case::bytes(&["-u", "--sort=random", "-k", "1,1R"], KEYS).expect(Expect::Members),
        // The same from the witness of a drawn case: a random key, a small buffer, and
        // the merge of two files.
        Case::bytes(&["-u", "-k", "1,1bR", "-S", "512", "--parallel", "8"], KEYS)
            .expect(Expect::Members),
        // `-u` of the open whole-line number read, marking its lines besides.
        Case::bytes(
            &[
                "--sort=numeric",
                "-f",
                "-b",
                "-u",
                "-k",
                "1,1.1r",
                "--debug",
            ],
            NUMBERS,
        )
        .expect(Expect::Members),
        // The check of the open whole-line number read answers for the order itself.
        Case::bytes(&["-n", "-r", "-s", "-k", "4.2,3.1", "-C"], NUMBERS).expect(Expect::Verdict),
        Case::bytes(
            &["-n", "-r", "-s", "-z", "-t", ":", "-k", "2.3h", "-C"],
            b"1:2:3\n4:5:6\n",
        )
        .expect(Expect::Verdict),
        // The byte order of the same shape of input leaves nothing open: of three lines
        // whose keys differ, `-u` keeps every one, byte for byte.
        Case::bytes(&["-u", "-k", "1,1"], b"3 x\n1 y\n2 z\n"),
    ];
    common::check(
        "an_open_order_keeps_its_own_line_of_a_group_and_answers_its_own_check",
        None,
        &cases,
    );
}

/// The records of the `-z` runs below, each ended by a zero byte. The two records of
/// `RECORDS` carry one key, the first character of their first field being the same in
/// both, while the number that the reference reads from a whole record differs.
const RECORDS: &[u8] = b"10\x00100\x00";

/// Four records: one of several lines, one of a tab, one of nothing, and one of a number
/// with a comma in it.
const LINE_RECORDS: &[u8] = b" 12 34 56\x001 x\ty\x00\x001,5 z\x00";

/// A run of `-u` whose order the design decision D30 leaves open writes only lines that the
/// input holds, whatever it keeps of them, and a run whose order it leaves closed writes
/// the same bytes as the reference.
///
/// A global `-n` with a `-k` makes the reference compare a number read from the whole
/// record before it reads any key, which the design decision names open. Two records of one
/// key then stand in a group that one program calls equal and the other does not, so `-u`
/// keeps another count of records, the choice being the order's own. The marking lines of
/// `--debug` stand under the record they mark: a record of several lines comes out as the
/// lines the newline cuts it into, and a tab comes out as the `>` that both programs write
/// for it. Both programs write the marks into the file of `-o` along with the records.
#[test]
fn a_unique_open_order_under_debug_writes_only_lines_the_input_holds() {
    const LIST: &[u8] = b"fz-in.txt\x00";
    const MARK: [&str; 10] = [
        "-n",
        "-u",
        "-z",
        "-k",
        "1,1.1r",
        "--debug",
        "-o",
        "out",
        "--files0-from",
        "fz-list",
    ];
    let cases = [
        // The witness of the drawn case: the reference keeps both records of one key, its
        // number of a whole record deciding before the key, and `ssort` keeps one.
        Case::bytes(&MARK, RECORDS)
            .file(b"fz-in.txt", RECORDS)
            .file(b"fz-list", LIST)
            .expect(Expect::Marked),
        // The same from the drawn case, with the filters of `-f` and `-b` upon it, which no
        // key of its own reads.
        Case::bytes(
            &[
                "--sort=numeric",
                "-f",
                "-b",
                "-u",
                "-z",
                "-k",
                "1,1.1r",
                "--debug",
                "-o",
                "out",
                "--files0-from",
                "fz-list",
            ],
            RECORDS,
        )
        .file(b"fz-in.txt", RECORDS)
        .file(b"fz-list", LIST)
        .expect(Expect::Marked),
        // Records of several lines, of a tab and of nothing, where a marking line stands
        // beside the newline of the record it marks.
        Case::bytes(&MARK, LINE_RECORDS)
            .file(b"fz-in.txt", LINE_RECORDS)
            .file(b"fz-list", LIST)
            .expect(Expect::Marked),
        // The same run without the file of `-o`, its result and its marks on standard
        // output, the records coming from the standard input.
        Case::bytes(&MARK[..6], RECORDS).expect(Expect::Marked),
        // Where the whole-line number read is not upon the command line, no order is open,
        // and every one of these command lines writes the bytes of the reference.
        Case::bytes(
            &[
                "-u",
                "-z",
                "-k",
                "1,1.1r",
                "--debug",
                "-o",
                "out",
                "--files0-from",
                "fz-list",
            ],
            RECORDS,
        )
        .file(b"fz-in.txt", RECORDS)
        .file(b"fz-list", LIST),
        Case::bytes(
            &[
                "-u",
                "-z",
                "-k",
                "1,1r",
                "--debug",
                "-o",
                "out",
                "--files0-from",
                "fz-list",
            ],
            RECORDS,
        )
        .file(b"fz-in.txt", RECORDS)
        .file(b"fz-list", LIST),
        Case::bytes(
            &[
                "-u",
                "-z",
                "-k",
                "1,1r",
                "--debug",
                "-o",
                "out",
                "--files0-from",
                "fz-list",
            ],
            LINE_RECORDS,
        )
        .file(b"fz-in.txt", LINE_RECORDS)
        .file(b"fz-list", LIST),
        Case::bytes(
            &[
                "-u",
                "-z",
                "-k",
                "1,1.1r",
                "--debug",
                "-o",
                "out",
                "--files0-from",
                "fz-list",
            ],
            LINE_RECORDS,
        )
        .file(b"fz-in.txt", LINE_RECORDS)
        .file(b"fz-list", LIST),
        // One record of no number at all: the open order has nothing to choose between.
        Case::bytes(&MARK, b"x\x00")
            .file(b"fz-in.txt", b"x\x00")
            .file(b"fz-list", LIST),
    ];
    common::check(
        "a_unique_open_order_under_debug_writes_only_lines_the_input_holds",
        None,
        &cases,
    );
}

/// The eight files a merge of the test below reads, each already in the order of `-n`.
const MERGE_NAMES: [&str; 8] = [
    "fz-a.txt", "fz-b.txt", "fz-c.txt", "fz-d.txt", "fz-e.txt", "fz-f.txt", "fz-g.txt", "fz-h.txt",
];

/// The text of every file of [`MERGE_NAMES`], one run of `-n` per file.
const MERGE_TEXTS: [&[u8]; 8] = [
    b"1 a\n2 b\n",
    b"3 c\n",
    b"2 e\n",
    b"0 g\n",
    b"6 j\n",
    b"8 l\n",
    b"11 n\n",
    b"4 o\n",
];

/// The shapes the draw of this file adds answer like the reference: a merge of eight files
/// under a batch of two to four, a list of names that holds a name of nothing or the name
/// `-` or comes from the standard input, a key of a field past the last of every line, a
/// separator of a backslash or of a character of two bytes, a file of `-o` beside a check,
/// and a check of a `-u`.
///
/// The merge reads files that already follow the order it merges, so that no program has to
/// sort what a merge only joins. A command line that answers with the words of a wrong
/// option is compared by its status alone, `clap` wording those words for each program on
/// its own.
#[test]
fn a_merge_a_name_list_a_deep_folder_and_a_wrong_separator_answer_like_uutils() {
    fn merge_case(args: &[String]) -> Case {
        let mut case = Case::owned(args);
        for number in 0..MERGE_NAMES.len() {
            case = case.file(MERGE_NAMES[number].as_bytes(), MERGE_TEXTS[number]);
        }
        case
    }
    let names: Vec<String> = MERGE_NAMES.iter().map(|name| (*name).to_string()).collect();
    let mut cases: Vec<Case> = Vec::new();
    // The `--debug` case takes a batch of every file at once. A merge over more files than
    // its batch writes its lines through temporary files, and uutils marks the marking lines
    // of an earlier pass again, because a `--debug` of `ssort` never merges: it holds the
    // lines and marks each of them once.
    for (batch, extra) in [
        ("8", ["-n", "--debug"].as_slice()),
        ("3", ["-n"].as_slice()),
        ("4", ["-n", "-S", "1K"].as_slice()),
    ] {
        let mut args = vec![
            "-m".to_string(),
            "--batch-size".to_string(),
            batch.to_string(),
        ];
        args.extend(extra.iter().map(|word| word.to_string()));
        args.extend(names.iter().cloned());
        cases.push(merge_case(&args));
    }
    cases.extend([
        // The list of names comes from the standard input.
        Case::bytes(
            &["--files0-from", "-"],
            b"fz-a.txt\x00fz-b.txt\x00fz-c.txt\x00",
        )
        .file(b"fz-a.txt", b"1 a\n2 b\n")
        .file(b"fz-b.txt", b"3 c\n")
        .file(b"fz-c.txt", b"0 g\n"),
        // The list holds the name `-`, which no run of a list may read.
        Case::line(&["--files0-from", "fz-list"])
            .file(b"fz-list", b"-\x00fz-a.txt\x00")
            .file(b"fz-a.txt", b"1 a\n")
            .expect(Expect::Status),
        // The list holds a name of nothing.
        Case::line(&["--files0-from", "fz-list"])
            .file(b"fz-list", b"\x00fz-a.txt\x00")
            .file(b"fz-a.txt", b"1 a\n")
            .expect(Expect::Status),
        // The name of nothing and the name `-` in one list.
        Case::line(&["--files0-from", "fz-list"])
            .file(b"fz-list", b"\x00-\x00fz-a.txt\x00")
            .file(b"fz-a.txt", b"1 a\n")
            .expect(Expect::Status),
        // A key of a field that stands past the last of every line of the input.
        Case::bytes(&["-k", "7,9"], b"1 b 2 c\n10 a\n"),
        Case::bytes(&["-k", "7.3,9.2n"], b"1 b 2 c\n10 a\n"),
        Case::bytes(&["-n", "-u", "-k", "9,7n", "--debug"], b"1 b 2 c\n10 a\n")
            .expect(Expect::Marked),
        // A separator of one backslash, and one of a character of two bytes.
        Case::bytes(&["-t", "\\", "-k", "2,2"], b"a\\b\\c\n1\\2\\3\n"),
        Case::bytes(
            &["-t", "€", "-k", "2,2n"],
            b"1\xe2\x82\xac2\n3\xe2\x82\xac4\n",
        )
        .expect(Expect::Status),
        // A file of `-o` beside a check, which both programs answer as incompatible, and a
        // file of `-o` that no operand of the case names.
        Case::line(&["--output", "out", "--check", "fz-in.txt"]).file(b"fz-in.txt", b"1 a\n"),
        Case::line(&["-o", "out", "-c", "fz-in.txt"]).file(b"fz-in.txt", b"1 a\n"),
        Case::line(&["--output", "fz-result.dat", "fz-in.txt"]).file(b"fz-in.txt", b"1 a\n"),
        // A check of a `-u`.
        Case::line(&["-c", "-u", "fz-in.txt"]).file(b"fz-in.txt", b"1 b 2 c\n1 a\n"),
        Case::line(&["--check=quiet", "-u", "fz-in.txt"]).file(b"fz-in.txt", b"1 b 2 c\n1 a\n"),
        Case::line(&["-C", "-u", "fz-in.txt"]).file(b"fz-in.txt", b"1 a\n2 b\n"),
        // The folder of `-T` below another folder of its own, made by the case.
        Case::line(&["-T", "fz-temp/deep", "-S", "1", "fz-in.txt"])
            .file(b"fz-in.txt", b"1 a\n2 b\n3 c\n")
            .file(b"fz-temp/deep/.keep", b""),
        Case::line(&["-T", "./fz-temp", "-S", "1", "--debug", "fz-in.txt"])
            .file(b"fz-in.txt", b"1 a\n2 b\n3 c\n")
            .file(b"fz-temp/.keep", b""),
    ]);
    common::check(
        "a_merge_a_name_list_a_deep_folder_and_a_wrong_separator_answer_like_uutils",
        None,
        &cases,
    );
}

/// How often each shape this file widened the draw with is reached, counted over the
/// command lines of one seed and printed by the test that asserts it.
#[derive(Debug, Default)]
struct Reached {
    merge_over_a_small_batch: usize,
    merge_in_one_pass: usize,
    deep_folder: usize,
    output_of_no_input: usize,
    list_from_stdin: usize,
    list_of_an_empty_name: usize,
    list_of_the_name_dash: usize,
    key_past_the_last_field: usize,
    backslash_separator: usize,
    two_byte_separator: usize,
    output_beside_a_check: usize,
    check_of_a_unique: usize,
    letters_beyond_ascii: usize,
}

/// The draw of this file reaches every shape the file widened it with, so that a shape
/// dropped from the draw by an edit is reported rather than run without.
#[test]
fn the_draw_reaches_every_shape_the_file_widens_it_with() {
    fn checks(args: &[String]) -> bool {
        args.iter()
            .any(|a| a == "-c" || a == "-C" || a.starts_with("--check"))
    }
    fn operands(args: &[String]) -> usize {
        const TAKES_A_VALUE: [&str; 12] = [
            "-o",
            "--output",
            "--files0-from",
            "-T",
            "-t",
            "-S",
            "--buffer-size",
            "--batch-size",
            "--parallel",
            "--compress-program",
            "--random-source",
            "-k",
        ];
        let mut count = 0;
        let mut at = 0;
        while at < args.len() {
            if TAKES_A_VALUE.contains(&args[at].as_str()) {
                at += 2;
            } else if !args[at].starts_with('-') {
                count += 1;
                at += 1;
            } else {
                at += 1;
            }
        }
        count
    }
    // The whole line is one of the letters beyond ASCII, which is the shape the wide run
    // adds. The words are read into a set once, so that the count of 20,000 cases costs one
    // lookup per line and no scan over the bytes of every line.
    let words: BTreeSet<&[u8]> = SCRIPTS.iter().copied().collect();
    let longest = SCRIPTS
        .iter()
        .map(|word| word.len())
        .max()
        .unwrap_or_default();
    let mut reached = Reached::default();
    for index in 0..MANY as u64 {
        // The run of `--ignored` is the one that draws the letters beyond ASCII, so the reach
        // of every shape is counted over that draw.
        let plan = draw(index, SEED_D, true);
        let args = plan.args.as_slice();
        let batch = value(args, "--batch-size").and_then(|size| size.parse::<usize>().ok());
        let files = operands(args);
        if args.iter().any(|a| a == "-m" || a == "--merge") && files >= 3 {
            match batch {
                Some(size) if size < files => reached.merge_over_a_small_batch += 1,
                _ => reached.merge_in_one_pass += 1,
            }
        }
        if value(args, "-T").is_some_and(|dir| dir.contains("deep")) {
            reached.deep_folder += 1;
        }
        let holds_a_script = plan
            .files
            .iter()
            .map(|(_, text)| text.as_slice())
            .chain([&plan.stdin[..]])
            .flat_map(|text| text.split(|&byte| byte == b'\n'))
            .any(|line| line.len() <= longest && words.contains(line));
        if holds_a_script {
            reached.letters_beyond_ascii += 1;
        }
        let inputs: Vec<&[u8]> = plan
            .files
            .iter()
            .map(|(name, _)| name.as_slice())
            .chain(plan.made.iter().map(|(name, _, _)| name.as_bytes()))
            .collect();
        let output = value(args, "-o").or_else(|| value(args, "--output"));
        if output.is_some_and(|name| !inputs.contains(&name.as_bytes())) {
            reached.output_of_no_input += 1;
        }
        if checks(args) {
            if output.is_some() {
                reached.output_beside_a_check += 1;
            }
            if args.iter().any(|a| a == "-u") {
                reached.check_of_a_unique += 1;
            }
        }
        if value(args, "--files0-from") == Some("-") {
            reached.list_from_stdin += 1;
        }
        let list = plan
            .files
            .iter()
            .find(|(name, _)| name == b"fz-list")
            .map(|(_, names)| names.as_slice())
            .or_else(|| {
                plan.made
                    .iter()
                    .find(|(name, _, _)| name == "fz-list")
                    .map(|(_, _, names)| names.as_slice())
            });
        if let Some(names) = list {
            if names.starts_with(b"\0") || names.windows(2).any(|pair| pair == &b"\0\0"[..]) {
                reached.list_of_an_empty_name += 1;
            }
            if names.starts_with(b"-\0") || names.windows(3).any(|pair| pair == &b"\0-\0"[..]) {
                reached.list_of_the_name_dash += 1;
            }
        }
        if args.iter().position(|a| a == "-k").is_some_and(|at| {
            args.get(at + 1)
                .is_some_and(|key| key.bytes().any(|byte| (b'6'..=b'9').contains(&byte)))
        }) {
            reached.key_past_the_last_field += 1;
        }
        match value(args, "-t") {
            Some("\\") => reached.backslash_separator += 1,
            Some("€") => reached.two_byte_separator += 1,
            _ => {}
        }
    }
    println!("{reached:#?}");
    for (shape, count) in [
        (
            "a merge over a batch of fewer files",
            reached.merge_over_a_small_batch,
        ),
        ("a merge in one pass", reached.merge_in_one_pass),
        ("a folder of -T below another", reached.deep_folder),
        ("-o of a name no input holds", reached.output_of_no_input),
        (
            "a list of names from the standard input",
            reached.list_from_stdin,
        ),
        (
            "a list of names of an empty name",
            reached.list_of_an_empty_name,
        ),
        (
            "a list of names of the name -",
            reached.list_of_the_name_dash,
        ),
        ("a key past the last field", reached.key_past_the_last_field),
        ("a separator of a backslash", reached.backslash_separator),
        ("a separator of two bytes", reached.two_byte_separator),
        ("-o beside a check", reached.output_beside_a_check),
        ("a check of a -u", reached.check_of_a_unique),
        (
            "a line of the letters beyond ASCII",
            reached.letters_beyond_ascii,
        ),
    ] {
        assert!(
            count > 0,
            "the draw never reaches {shape}: {count} of {MANY}"
        );
    }
}

/// The count of command lines the sweep of the shape draw goes over, every one of them without a
/// program run. Three files to a case and sixteen shapes to a case put every one of them past a
/// hundred draws of this sweep.
const SHAPE_SWEEP: usize = 1_000;

/// The shape draw reaches every shape of [`SHAPES`] and every naming of [`NAMINGS`], so that a
/// shape dropped from the draw by an edit is reported rather than run without. The line of
/// [`ENORMOUS_LINE`] bytes is reached by the first case that draws it, the sweep that counts the
/// rest leaving it out because a megabyte to a file costs the sweep more bytes than it counts.
#[test]
fn the_shape_draw_reaches_every_shape_and_naming_it_draws() {
    let mut reached: BTreeMap<&'static str, usize> = BTreeMap::new();
    for index in 0..SHAPE_SWEEP as u64 {
        let plan = draw_shapes(index, SEED_G, false);
        for word in plan.shapes {
            *reached.entry(word).or_insert(0) += 1;
        }
    }
    println!("{reached:#?}");
    let enormous = (0..SHAPE_SWEEP as u64).any(|index| {
        draw_shapes(index, SEED_G, true)
            .shapes
            .iter()
            .any(|word| *word == Shape::Enormous.word())
    });
    assert!(
        enormous,
        "the shape draw never reaches a line of {ENORMOUS_LINE} bytes"
    );
    let words = SHAPES
        .iter()
        .filter(|shape| **shape != Shape::Enormous)
        .map(|shape| shape.word())
        .chain(NAMINGS.iter().map(|naming| naming.word()))
        .collect::<BTreeSet<&'static str>>();
    for word in words {
        assert!(
            reached.get(word).copied().unwrap_or_default() > 0,
            "the shape draw never reaches {word}: 0 of {SHAPE_SWEEP}"
        );
    }
}
