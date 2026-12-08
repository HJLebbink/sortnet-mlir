//! The orders of text drawn in more locales than `C` and `en_US.UTF-8`.
//!
//! The draw of `random_lines.rs` compares both programs in `C` and in `en_US.UTF-8`, and the
//! draw of `bad_lines.rs` in those two as well. The sort of uutils 0.10.0 takes the order of a
//! text from the collation data of the locale, reads a number with the two bytes of the locale,
//! and matches the month names of the `-M` order with the names the C library answers for the
//! locale. None of those three is walked by a run of the two locales above. This file draws the
//! locales of the machine that write a number with a comma, that order an accent, a digraph or
//! a letter of another script by more than the bytes of the line, and that name the months their
//! own way, and it compares both programs in each of them.
//!
//! Every case draws one command line out of the orders `-n`, `-g`, `-h` and `-M` and the
//! modifiers `-f`, `-d`, `-i`, `-b`, `-r`, `-s`, `-u`, `-z`, with the keys of `-k` and the
//! separator of `-t`, and one input of lines made of ASCII words, of accented letters in their
//! precomposed and in their decomposed spelling, of the dotted and the dotless `i`, of the
//! digraphs `ch`, `ll` and `ss`, of digits with a full stop and with a comma, of the month names
//! of the locale, of sizes with a suffix, and of blanks and non-printing characters. A locale
//! the system holds no data for is skipped, and the run names the locales it ran and the ones it
//! left out.
//!
//! A difference that the table of known differences of the `ssort` README names is counted and not
//! reported. The case is run again under the loose comparison that an open order allows,
//! and only a difference that survives it is hard. That comparison accepts an `-n` case whose
//! input holds a number with a full stop or a comma in a locale whose decimal point is a comma,
//! and an `-n` case that reads its numbers through a key of `-k`: the reference reads the number
//! of a whole line as the `C` locale writes it, so such a case has no single order. The two signs
//! of every locale are asked of the machine, so that no list of locale names excuses a locale
//! that was never asked.
//!
//! Every choice comes from `Rng` of `sortnet-testkit`, the one seeded generator of the project
//! (`docs/design-rules.md` rule 12). The case with index `i` is a pure function of the seed of
//! its run, of its index and of the month names the system answers for its locale, so a reported
//! case repeats when it is drawn again, whatever the count of cases and the count of workers.
//!
//! A reported line starts with `LL|kind|index|locale`, so that a run of many cases can be
//! counted and sorted by its kind, and every count of findings names its locale.

#![cfg(target_os = "linux")]

use std::collections::BTreeMap;
use std::thread;

use sortnet_testkit::Rng;

#[allow(dead_code, unreachable_pub)]
mod common;

use common::{
    Case, Expect,
    draw::{below, chance, pick},
    drift, key_letters, locale_ready,
};

/// The seed every case of both runs draws from. A case mixes the seed with its index.
const SEED: u64 = 0x4C6F_6361_6C65_7321;

/// The count of command lines of the default run, each of them read in every locale of
/// [`LOCALES`] the system holds. The run stays well under five seconds at this count.
const QUICK: usize = 40;

/// The count of command lines of the ignored run, each of them read in every locale of
/// [`LOCALES`] the system holds.
const MANY: usize = 3_000;

/// The workers one run spreads the cases over.
const WORKERS: usize = 10;

/// The reports one run prints for the hard kinds, while it counts all of them.
const MAX_PRINT: usize = 100;

/// The soft reports one run prints, while it counts all of them.
const MAX_SOFT_PRINT: usize = 20;

/// The reports of the known table one run prints, while it counts all of them.
const MAX_KNOWN_PRINT: usize = 40;

/// The locale every run uses first, the byte order every other locale is read against.
const LOCALE_C: &str = "C";

/// The byte that makes a locale one of the decimal-comma locales that the table of known
/// differences names for `-n`.
const COMMA: &[u8] = b",";

/// The English month abbreviations, which the C library answers for a locale it holds no data
/// for, and which the `-M` order of both programs reads then.
const MONTHS_C: [&[u8]; 12] = [
    b"JAN", b"FEB", b"MAR", b"APR", b"MAY", b"JUN", b"JUL", b"AUG", b"SEP", b"OCT", b"NOV", b"DEC",
];

/// The locales the run draws in, every one of them in its UTF-8 spelling. `C` and
/// `en_US.UTF-8` stand first: the two other draws walk them, and the answer that tells a
/// locale of its own apart from them. The rest each bring something those two do not: the comma
/// of `de_DE`, `es_ES`, `it_IT`, `pt_BR` and `ru_RU`, the comma of `fr_FR` behind a separator of
/// three bytes, the Cyrillic letters of `ru_RU` beside the Latin ones, the kana and the kanji of
/// `ja_JP`, the pinyin order and the kanji of `zh_CN`, the hanja of `ko_KR`, the eñe and the
/// digraphs of `es_ES`, the stroke order of `zh_TW` beside the pinyin order of `zh_CN`, the
/// letters with hooks of `pl_PL`, and the letters of `he_IL`. A locale the system holds no data
/// for is skipped by name. `pl_PL`, `cs_CZ`, `sv_SE` and `tr_TR` each order the letters their
/// own way, and they stand here so that a machine which installs them draws them too.
const LOCALES: &[&str] = &[
    LOCALE_C,
    "en_US.UTF-8",
    "de_DE.UTF-8",
    "es_ES.UTF-8",
    "fr_FR.UTF-8",
    "it_IT.UTF-8",
    "ja_JP.UTF-8",
    "ko_KR.UTF-8",
    "pl_PL.UTF-8",
    "pt_BR.UTF-8",
    "ru_RU.UTF-8",
    "zh_CN.UTF-8",
    "zh_TW.UTF-8",
    "he_IL.UTF-8",
    "cs_CZ.UTF-8",
    "sv_SE.UTF-8",
    "tr_TR.UTF-8",
];

/// The five lines that tell the locales whose `-n` answer is their own from the ones that read a
/// number in one way. The reference caches the number of a whole line as the `C` locale writes it
/// and compares two lines by that number whenever both of them are a `C` number, while it reads a
/// line that is none with the bytes of the locale. In a locale whose decimal sign is no full
/// stop the two readings put these five lines in another order, and no single order of them
/// exists, which is the difference the table of the `ssort` README names. The answer of the
/// reference to these lines, and not a list written into this file, decides which locales of a
/// run the count of that row covers.
const NUMBER_PROBE: &[u8] = b"1.5\n1,5\n1.000,5\n1,000.5\n2\n";

/// The name of the file the numeric probe is read from.
const PROBE_FILE: &str = "lo-probe.txt";

/// The names of the input files a case may write, and of the file of `-o`.
const IN_NAMES: [&str; 3] = ["lo-a.txt", "lo-b.txt", "lo-c.txt"];
const OUT_NAMES: [&str; 3] = ["lo-out.txt", "lo-result.txt", "lo-out2.txt"];

/// The orders of a whole line that read the locale: the collation of the text, a number, a
/// number of any shape, a size with a suffix, and a month name.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Order {
    /// The collation of the locale, or the bytes of the line where the locale has none.
    Plain,
    /// `-n`: the number at the start of the line.
    Numeric,
    /// `-g`: a number of any shape, with a sign, an exponent and a special value.
    General,
    /// `-h`: a number with a suffix such as `K` or `Mi`.
    Human,
    /// `-M`: the month name at the start of the line.
    Month,
}

impl Order {
    /// `flags` returns the spellings of this order that a case draws between.
    fn flags(self) -> &'static [&'static str] {
        match self {
            Order::Plain => &[""],
            Order::Numeric => &["-n", "-n", "--sort=numeric"],
            Order::General => &["-g", "-g", "--sort=general-numeric"],
            Order::Human => &["-h", "-h", "--sort=human-numeric"],
            Order::Month => &["-M", "-M", "--sort=month"],
        }
    }

    /// `word` returns the name a report names this order by.
    fn word(self) -> &'static str {
        match self {
            Order::Plain => "plain",
            Order::Numeric => "numeric",
            Order::General => "general",
            Order::Human => "human",
            Order::Month => "month",
        }
    }
}

/// The orders one run draws, each standing as often as it should come up. The orders that read a
/// number or a name are the ones that read the locale, so they stand beside the collation of the
/// text, which every locale of the run answers for on its own.
const ORDERS: &[Order] = &[
    Order::Plain,
    Order::Plain,
    Order::Plain,
    Order::Numeric,
    Order::Numeric,
    Order::General,
    Order::Human,
    Order::Month,
];

/// The separators of `-t`. The two characters `\0` name the zero byte, and the two characters
/// `\n` a backslash and an `n`. A separator that is no single byte, as `é` and `€` are, is
/// answered where it is read.
const SEPARATORS: &[&str] = &[
    ":", ",", "|", "\t", " ", "x", "é", "€", "-", "\\", "\\0", "\\n", "ab",
];

/// The ordering options a key of `-k` may carry. The draw of `random_lines.rs` adds the letters
/// `R` and `V`, whose orders design decision D30 leaves open; those two stand out of this list,
/// their openness being the same in every locale and drawn there.
const KEY_LETTERS: &[u8] = b"bdfhnMrM";

/// The four letters that read a line as characters rather than as bytes: the dictionary order,
/// the folding of the case, the leading blanks and the non-printing characters.
const FOLD_LETTERS: &[u8] = b"dfib";

/// ASCII words, the plain letters every locale orders the same way and the base that every accent
/// is compared against.
const WORDS: &[&[u8]] = &[
    b"apple", b"Apple", b"APPLE", b"ape", b"Ape", b"banana", b"BANANA", b"zoo", b"Zoo", b"a", b"x",
    b"no", b"No", b"yes", b"yes sir", b"aa", b"ab",
];

/// Accented letters in their precomposed and in their decomposed spelling, each beside the
/// spelling without its accent. The byte order reads a combining mark as a character of its own
/// and a collation reads it as the letter it sits on, so the three spellings of one word stand in
/// three places, in each of them another. The Cyrillic letters stand beside the Latin ones that
/// look like them, because a collation orders the two by their sound and the bytes order them by
/// their code points.
const ACCENTS: &[&[u8]] = &[
    b"caf\xc3\xa9",                                      // café
    b"cafe\xcc\x81",                                     // café, the e behind a combining acute
    b"cafe",                                             //
    b"\xc3\xbcber",                                      // über
    b"u\xcc\x88ber",                                     // über, the u behind a combining diaeresis
    b"uber",                                             //
    b"\xc3\x89clair",                                    // Éclair
    b"E\xcc\x81clair",                                   // Éclair, the E behind a combining acute
    b"\xc3\xa9clair",                                    // éclair
    b"eclair",                                           //
    b"\xc3\xbcbermorgen",                                // übermorgen
    b"cr\xc3\xa8me",                                     // crème
    b"creme",                                            //
    b"no\xc3\xabl",                                      // noël
    b"noel",                                             //
    b"d\xc3\xa9j\xc3\xa0",                               // déjà
    b"dej\xc3\xa0",                                      // déjà, the first letter plain
    b"\xc3\xb1and\xc3\xba",                              // ñandú
    b"nandu",                                            //
    b"a\xc3\xb1o",                                       // año
    b"ano",                                              //
    b"\xc5\x93uvre",                                     // œuvre
    b"oeuvre",                                           //
    b"\xd0\xbf\xd1\x80\xd0\xb8\xd0\xb2\xd0\xbe\xd0\xb4", // the Russian for drive
    b"\xd0\xbf\xd1\x80\xd0\xb8\xd0\xb2\xd0\xb5\xd1\x82", // the Russian for hello
    b"\xd0\xb0",                                         // the Cyrillic a
    b"\xd0\xb8",                                         // the Cyrillic i
    b"\xd1\x8b",                                         // the Russian letter after the Cyrillic i
    b"\xd0\xb5\xd0\xb6",                                 // the Russian for hedgehog, without the io
    b"\xd1\x91\xd0\xb6",                                 // the same word with the io
];

/// The dotted and the dotless `i`, each beside the plain one and its own case. The Turkish
/// collation folds `i` to the dotless letter and `I` to the dotted one, so the case of these four
/// letters is not the case of the rest, and the combining dot above is the third spelling of the
/// dotted one.
const DOTTED: &[&[u8]] = &[
    b"i",
    b"I",
    b"\xc4\xb1",  // the dotless i
    b"\xc4\xb0",  // the capital I with a dot above
    b"i\xcc\x87", // the i behind a combining dot above
    b"istanbul",
    b"Istanbul",
    b"ISTANBUL",
    b"\xc4\xb0stanbul", // İstanbul
    b"\xc4\xb1stanbul", // ıstanbul
    b"il",
    b"\xc4\xb1l", // ıl
    b"ilk",
    b"\xc4\xb1lk", // ılk
    b"hilti",
    b"hill",
];

/// The digraphs a collation may call one letter, and the words that hold them. The sharp s of
/// German is the partner of the two `s` of `strasse`, and the `ch` and the `ll` of Spanish are the
/// two that a Spanish or a Czech collation lifts above the plain letters.
const DIGRAPHS: &[&[u8]] = &[
    b"ch",
    b"Ch",
    b"CH",
    b"chile",
    b"Chile",
    b"chao",
    b"ll",
    b"LL",
    b"llama",
    b"llave",
    b"luna",
    b"ss",
    b"SS",
    b"ssd",
    b"\xc3\x9f",      // the sharp s
    b"stra\xc3\x9fe", // straße
    b"strasse",       //
    b"hei\xc3\x9f",   // heiß
    b"heiss",         //
    b"wei\xc3\x9f",   // weiß
    b"fluss",         //
    b"flu\xc3\x9f",   // fluß
    b"chauffeur",     //
];

/// Digits with a full stop and with a comma, in the shapes that the readers of `-n`, `-g` and `-h`
/// walk: the sign in front, the exponent, the two special words, the number that is nothing, and
/// the thousands separators of the locales that group with a full stop.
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
    b"1,5",
    b"-2.25",
    b"-,25",
    b".5",
    b",5",
    b"0.0",
    b"0,00",
    b"1.000,5",
    b"1,000.5",
    b"1.000.500",
    b"1,000,500",
    b"1e3",
    b"1E-2",
    b"5.",
    b"5,",
    b"1.2.3",
    b"1,2,3",
    b",",
    b".",
    b"1e",
    b"99999999999999999999",
    b"NaN",
    b"inf",
    b"3 ",
    b" 4",
    b"+0,5",
    b"--1",
    b"0,0",
];

/// Sizes with a suffix, of the two families and of the counts that the two families tell apart.
const SIZES: &[&[u8]] = &[
    b"1K", b"1k", b"2G", b"1M", b"1Mi", b"1Ki", b"1023", b"0K", b"-1K", b"1 PiB", b"3T", b"1024k",
    b"1Y", b"1.5K", b"1,5K", b"5B", b"1KB", b"1e3K", b"2M", b"1024K", b"1 Z", b"8Q", b"1 GiB",
    b"0,5M",
];

/// The English month abbreviations in three shapes each. In a locale of its own these are the
/// names that the order knows nothing about, which is the other half of a month draw.
const MONTHS_EN: &[&[u8]] = &[
    b"Jan",
    b"jan",
    b"JAN",
    b"February",
    b"FEB",
    b"feb",
    b"mar",
    b"MAR",
    b"Mar",
    b"APR",
    b"Apr",
    b"May",
    b"may",
    b"MAY",
    b"jun",
    b"JUN",
    b"Jul",
    b"jul",
    b"JUL",
    b"aug",
    b"AUG",
    b"Sep",
    b"sep",
    b"SEPT",
    b"Sept",
    b"sept",
    b"oct",
    b"OCT",
    b"nov",
    b"NOV",
    b"December",
    b"DEC",
    b"dec",
    b"ja",
    b"juil",
    b"Juil",
    b"Mars",
    b"mars",
    b"Oktober",
    b"Dezember",
    b"juin",
    b"Juin",
    b"ju",
    b"dez",
];

/// Blanks of every kind that the field split of both programs knows, and the empty line.
const BLANKS: &[&[u8]] = &[
    b"", b" ", b"  ", b"\t", b" \t ", b"\x0b", b"\x0c", b"\r", b" \r", b"\t\t",
];

/// The non-printing characters: the bytes that a dictionary order and the `-i` order drop out of a
/// comparison, and the escape sequence among them.
const NONPRINT: &[&[u8]] = &[
    b"\x01",
    b"a\x01b",
    b"\x07",
    b"\x08x",
    b"\x1b[0m",
    b"\x7f",
    b"a\x7f",
    b"\x02y",
    b"x\x1f",
    b"\x0b",
    b"\x1f\x1e",
];

/// Two pools that a line mixes its tokens out of.
type Pair = (usize, usize);

/// The pool numbers of the pairs below.
const POOL_WORDS: usize = 0;
const POOL_ACCENTS: usize = 1;
const POOL_DOTTED: usize = 2;
const POOL_DIGRAPHS: usize = 3;
const POOL_NUMBERS: usize = 4;
const POOL_SIZES: usize = 5;
const POOL_MONTHS: usize = 6;
const POOL_BLANKS: usize = 7;
const POOL_NONPRINT: usize = 8;

/// The count of pools.
const POOLS: usize = 9;

/// The pairs of every order. The months pool holds the twelve names that the C library answers for
/// the locale of the case, the English abbreviations of `MONTHS_EN` among them.
fn pairs(order: Order) -> &'static [Pair] {
    match order {
        Order::Plain => &[
            (POOL_ACCENTS, POOL_WORDS),
            (POOL_DIGRAPHS, POOL_WORDS),
            (POOL_DOTTED, POOL_WORDS),
            (POOL_WORDS, POOL_BLANKS),
            (POOL_NONPRINT, POOL_WORDS),
            (POOL_MONTHS, POOL_WORDS),
            (POOL_ACCENTS, POOL_DOTTED),
            (POOL_DIGRAPHS, POOL_ACCENTS),
            (POOL_NUMBERS, POOL_WORDS),
        ],
        Order::Numeric | Order::General => &[
            (POOL_NUMBERS, POOL_BLANKS),
            (POOL_NUMBERS, POOL_WORDS),
            (POOL_NUMBERS, POOL_NONPRINT),
            (POOL_NUMBERS, POOL_DIGRAPHS),
            (POOL_SIZES, POOL_NUMBERS),
        ],
        Order::Human => &[
            (POOL_SIZES, POOL_NUMBERS),
            (POOL_SIZES, POOL_BLANKS),
            (POOL_SIZES, POOL_WORDS),
            (POOL_SIZES, POOL_NONPRINT),
        ],
        Order::Month => &[
            (POOL_MONTHS, POOL_BLANKS),
            (POOL_MONTHS, POOL_NONPRINT),
            (POOL_MONTHS, POOL_WORDS),
            (POOL_MONTHS, POOL_NUMBERS),
        ],
    }
}

/// `pool` returns the line pieces of one pool number, the month names of the locale of the case
/// standing where `POOL_MONTHS` asks for them.
fn pool<'a>(number: usize, months: &'a [&'a [u8]]) -> &'a [&'a [u8]] {
    match number {
        POOL_WORDS => WORDS,
        POOL_ACCENTS => ACCENTS,
        POOL_DOTTED => DOTTED,
        POOL_DIGRAPHS => DIGRAPHS,
        POOL_NUMBERS => NUMBERS,
        POOL_SIZES => SIZES,
        POOL_MONTHS => months,
        POOL_BLANKS => BLANKS,
        _ => NONPRINT,
    }
}

/// What the run knows about one locale, read from the machine once before the cases run.
struct Locale {
    /// The name the run puts in `LC_ALL`.
    name: &'static str,
    /// The month names of the locale, with their English partners, as the month pool holds them.
    months: Vec<&'static [u8]>,
    /// The decimal point of the locale, as the machine writes it.
    decimal: Vec<u8>,
    /// The thousands separator of the locale, as the machine writes it.
    grouping: Vec<u8>,
    /// Whether the reference answers [`NUMBER_PROBE`] another way in this locale than it does in
    /// the `C` locale: a report of the locales whose own signs reach the number of a line. This
    /// flag is narrower than the row of the table of known differences, because the reference
    /// caches the number of a whole line as the `C` locale writes it and answers these five lines
    /// the C way even in a locale that writes its numbers with a comma.
    probe_unlike_c: bool,
}

/// `locales_held` returns the locales of [`LOCALES`] that the system holds, each with the month
/// names, the two number signs and the number-probe answer of its own, beside the names of the
/// locales the system holds no data for.
fn locales_held() -> (Vec<Locale>, Vec<&'static str>) {
    let mut held = Vec::new();
    let mut skipped = Vec::new();
    let c_answer = number_answer(LOCALE_C);
    for &name in LOCALES {
        if !locale_ready(name) {
            skipped.push(name);
            continue;
        }
        held.push(Locale {
            name,
            months: month_pool(name),
            decimal: locale_field(name, "decimal_point"),
            grouping: locale_field(name, "thousands_sep"),
            probe_unlike_c: name != LOCALE_C && number_answer(name) != c_answer,
        });
    }
    (held, skipped)
}

/// `locale_field` returns the value that the machine answers for the keyword `key` of the locale
/// `name`, which is the same reading of the locale that answers its month names. An empty value
/// stands where the machine gives no answer.
fn locale_field(name: &str, key: &str) -> Vec<u8> {
    let Ok(output) = std::process::Command::new("locale")
        .args(["-k", key])
        .env_clear()
        .env("LC_ALL", name)
        .env("PATH", common::PATH)
        .output()
    else {
        return Vec::new();
    };
    if !output.status.success() {
        return Vec::new();
    }
    quoted(&String::from_utf8_lossy(&output.stdout))
        .unwrap_or_default()
        .as_bytes()
        .to_vec()
}

/// `quoted` returns the text between the first pair of quotes of the line that `locale -k` wrote,
/// where it holds one.
fn quoted(text: &str) -> Option<&str> {
    let open = text.find('"')?;
    let rest = &text[open + 1..];
    let close = rest.find('"')?;
    Some(&rest[..close])
}

/// `number_answer` returns the bytes that the reference writes for [`NUMBER_PROBE`] under `-n` in
/// the locale `name`.
fn number_answer(name: &str) -> Vec<u8> {
    let folder = common::folder("locale_number_probe", "reference");
    folder.write(PROBE_FILE.as_bytes(), NUMBER_PROBE);
    let mut command = common::command(&common::uutils(), &["-n", PROBE_FILE], folder.path());
    command.env("LC_ALL", name);
    command
        .output()
        .unwrap_or_else(|error| panic!("{name}: the reference gave no answer: {error}"))
        .stdout
}

/// `leak` returns `bytes` as a slice that lives as long as the run. The month names of a locale
/// are read once for the whole run, and the pools of every case point at them.
fn leak(bytes: Vec<u8>) -> &'static [u8] {
    Vec::leak(bytes)
}

/// `month_pool` returns the month names of the locale `name`, as the `-M` order of both programs
/// meets them: the name that the C library answers, the same name without its blanks, its two
/// cases, its prefixes, the name with a day behind it and the name with a blank in front, and the
/// English abbreviations of `MONTHS_EN` beside them all.
fn month_pool(name: &str) -> Vec<&'static [u8]> {
    let mut pieces: Vec<&'static [u8]> = Vec::new();
    for raw in abimon(name) {
        let bytes = leak(raw);
        pieces.push(bytes);
        for shape in name_shapes(bytes) {
            pieces.push(shape);
        }
    }
    pieces.extend_from_slice(MONTHS_EN);
    pieces
}

/// `english_names` returns the twelve English abbreviations, which the C library answers for a
/// locale that the system holds no data for.
fn english_names() -> Vec<Vec<u8>> {
    MONTHS_C.iter().map(|&word| word.to_vec()).collect()
}

/// `abimon` returns the twelve abbreviated month names that the system answers for the locale
/// `name`, as the C library hands them to the two programs. A name the system holds no data for
/// gives the English abbreviations, which is what the C library answers then.
fn abimon(name: &str) -> Vec<Vec<u8>> {
    let Ok(output) = std::process::Command::new("locale")
        .args(["-k", "abmon"])
        .env_clear()
        .env("LC_ALL", name)
        .env("PATH", common::PATH)
        .output()
    else {
        return english_names();
    };
    if !output.status.success() {
        return english_names();
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let Some(value) = quoted(&text) else {
        return english_names();
    };
    let names: Vec<Vec<u8>> = value
        .split(';')
        .map(|word| word.as_bytes().to_vec())
        .collect();
    if names.len() != 12 || names.iter().any(Vec::is_empty) {
        return english_names();
    }
    names
}

/// `name_shapes` returns the shapes of one month name that a line may hold: the name without its
/// blanks, its two cases, its prefixes, the name with a day behind it and the name with a blank in
/// front of it. A prefix is kept only while it ends on a character boundary, so that no line of
/// the run holds bytes that are no UTF-8.
fn name_shapes(name: &[u8]) -> Vec<&'static [u8]> {
    let mut shapes = vec![leak(name.to_vec())];
    let stripped: Vec<u8> = name
        .iter()
        .filter(|&&byte| !byte.is_ascii_whitespace())
        .copied()
        .collect();
    let cases = [
        stripped.clone(),
        stripped.to_ascii_lowercase(),
        stripped.to_ascii_uppercase(),
    ];
    for shape in cases {
        if !shape.is_empty() {
            shapes.push(leak(shape));
        }
    }
    for cut in 1..stripped.len().min(4) {
        if std::str::from_utf8(&stripped[..cut]).is_ok() {
            shapes.push(leak(stripped[..cut].to_vec()));
        }
    }
    shapes.push(leak([stripped.as_slice(), b" 3"].concat()));
    shapes.push(leak([b" ", name].concat()));
    shapes
}

/// One drawn command line with the files its folder needs.
struct Plan {
    args: Vec<String>,
    files: Vec<(String, Vec<u8>)>,
    stdin: Vec<u8>,
    /// The order of the whole line, for the report.
    order: Order,
    /// The pair of pools the input was drawn out of, for the test of the draw.
    pair: Pair,
    /// Whether a key of `-k` stands among the arguments.
    keys: bool,
    /// Whether the order of `-n` stands among the arguments, the one order that reads a number of
    /// the locale in two ways at once.
    numeric: bool,
    /// Whether the bytes the case reads hold a number that carries a full stop or a comma between
    /// two digits: the sign that lets the two readings of `-n` of the reference disagree. An input
    /// of neither holds no number that either reading reads the other way, so a difference of such
    /// an input stands for a real one.
    numberish: bool,
}

impl Plan {
    /// `case` returns the harness case of this plan, run in `locale` and compared as `expect`
    /// says. The run of a case asks the strict comparison first, so that the openness of an order
    /// excuses nothing that is not the order itself.
    fn case(&self, locale: &Locale, expect: Expect) -> Case {
        let words: Vec<&str> = self.args.iter().map(String::as_str).collect();
        let mut case = Case::bytes(&words, &self.stdin);
        for (name, content) in &self.files {
            case = case.file(name.as_bytes(), content);
        }
        if locale.name != LOCALE_C {
            case = case.var("LC_ALL", locale.name);
        }
        case.expect(expect)
    }
}

/// `draw` returns the case of index `index` of `seed`, its lines drawn out of the pools that fit
/// its order, the month names of `months` among them. The command line of a case does not read the
/// pools, so every locale of one index runs the same command line over its own lines.
fn draw(index: u64, seed: u64, months: &[&[u8]]) -> Plan {
    let mut rng = Rng::new(seed ^ index.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let mut chunks: Vec<Vec<String>> = Vec::new();

    let order = *pick(&mut rng, ORDERS);
    let flag = *pick(&mut rng, order.flags());
    if !flag.is_empty() {
        chunks.push(vec![flag.to_string()]);
    }
    let numeric = order == Order::Numeric;

    let reverse = chance(&mut rng, 22);
    for (given, letter) in [
        (chance(&mut rng, 15), "-d"),
        (chance(&mut rng, 20), "-f"),
        (chance(&mut rng, 15), "-b"),
        (chance(&mut rng, 10), "-i"),
        (reverse, "-r"),
        (chance(&mut rng, 15), "-s"),
        (chance(&mut rng, 15), "-u"),
        (chance(&mut rng, 10), "-z"),
    ] {
        if given {
            chunks.push(vec![letter.to_string()]);
        }
    }

    if let Some(separator) = chance(&mut rng, 25).then(|| *pick(&mut rng, SEPARATORS)) {
        chunks.push(vec!["-t".to_string(), separator.to_string()]);
    }

    let keys = chance(&mut rng, 30);
    if keys {
        let mut drawn: Vec<String> = Vec::new();
        for _ in 0..1 + usize::from(chance(&mut rng, 25)) {
            drawn.push(draw_key(&mut rng));
        }
        // The reference has a quick way for a sort that folds the case by ASCII bytes, which takes
        // the direction of the line from the global `-r` alone. The rule that both programs follow
        // is the one the keys name, so the lone `f` of one key under a global `-r` loses that
        // letter here, as the draw of `random_lines.rs` loses it.
        if reverse && drawn.len() == 1 && key_letters(&drawn[0]) == "f" {
            let end = drawn[0].len() - 1;
            drawn[0].truncate(end);
        }
        for key in &drawn {
            chunks.push(vec!["-k".to_string(), key.clone()]);
        }
    }

    let pair = *pick(&mut rng, pairs(order));
    let count = 1 + usize::from(chance(&mut rng, 30)) + usize::from(chance(&mut rng, 10));
    let texts: Vec<Vec<u8>> = (0..count)
        .map(|_| {
            draw_text(
                &mut rng,
                pool(pair.0, months),
                pool(pair.1, months),
                zero_terminated(&chunks),
            )
        })
        .collect();

    let mut operands: Vec<String> = Vec::new();
    let mut files: Vec<(String, Vec<u8>)> = Vec::new();
    if chance(&mut rng, 40) {
        if chance(&mut rng, 20) {
            operands.push("-".to_string());
        }
    } else {
        for (number, text) in texts.iter().take(IN_NAMES.len()).enumerate() {
            let name = IN_NAMES[number].to_string();
            files.push((name.clone(), text.clone()));
            operands.push(name);
        }
    }
    let stdin = texts.first().cloned().unwrap_or_default();

    if !files.is_empty() && chance(&mut rng, 20) {
        let name = *pick(&mut rng, &OUT_NAMES);
        let flag = *pick(&mut rng, &["-o", "--output"]);
        chunks.push(vec![flag.to_string(), name.to_string()]);
    }

    if chance(&mut rng, 30) {
        for end in (1..chunks.len()).rev() {
            let at = below(&mut rng, end + 1);
            chunks.swap(end, at);
        }
    }
    let mut args: Vec<String> = chunks.into_iter().flatten().collect();
    args.extend(operands);
    // The bytes the case reads: the files it names in their order, or the standard input where it
    // names none.
    let read: Vec<u8> = if files.is_empty() {
        stdin.clone()
    } else {
        files
            .iter()
            .flat_map(|(_, text)| text.clone())
            .collect::<Vec<u8>>()
    };
    Plan {
        args,
        files,
        stdin,
        order,
        pair,
        keys,
        numeric,
        numberish: numberish(&read),
    }
}

/// `numberish` says whether the bytes hold a number that carries a full stop or a comma between
/// two digits: the sign that lets the two readings of `-n` of the reference disagree. A line of
/// neither sign reads the same in every locale, so a difference over an input of neither is a
/// real one.
fn numberish(bytes: &[u8]) -> bool {
    let digit = |byte: u8| byte.is_ascii_digit();
    bytes.windows(2).any(|pair| {
        let (left, right) = (pair[0], pair[1]);
        let stop = |byte: u8| matches!(byte, b'.' | b',');
        (stop(left) && digit(right)) || (digit(left) && stop(right))
    })
}

/// `zero_terminated` says whether the chunks drawn so far hold the `-z` option, which decides the
/// byte that ends every line of the input.
fn zero_terminated(chunks: &[Vec<String>]) -> bool {
    chunks
        .iter()
        .any(|chunk| chunk.first().is_some_and(|word| word == "-z"))
}

/// `draw_key` returns one `-k` argument of the reference grammar. A key whose options reverse it is
/// written with an end, because one key that spans the whole line and carries an `r` is a point
/// where the reference answers another way on purpose, the table of the README naming it.
fn draw_key(rng: &mut Rng) -> String {
    let start = draw_side(rng);
    let options = draw_options(rng);
    if options.contains('r') {
        format!("{start},9{options}")
    } else if chance(rng, 50) {
        format!("{start},{}", draw_side(rng))
    } else {
        format!("{start}{options}")
    }
}

/// `draw_side` returns `FIELD` or `FIELD.CHAR`, the field of zero and a field past the last of
/// every line standing among the draws.
fn draw_side(rng: &mut Rng) -> String {
    let field = if chance(rng, 10) {
        5 + below(rng, 4)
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

/// `draw_options` returns the letters that follow a key position, the four that read a line as
/// characters among them.
fn draw_options(rng: &mut Rng) -> String {
    let mut options = String::new();
    if chance(rng, 55) {
        for _ in 0..1 + usize::from(chance(rng, 30)) {
            let letter = if chance(rng, 30) {
                FOLD_LETTERS[below(rng, FOLD_LETTERS.len())] as char
            } else {
                KEY_LETTERS[below(rng, KEY_LETTERS.len())] as char
            };
            if !options.contains(letter) {
                options.push(letter);
            }
        }
    }
    options
}

/// `draw_text` returns an input of `lines` lines of the two pools, its last line left without its
/// terminator at times. One line of the input stands several times, so that the `-u` order has
/// a group of equal keys to choose one line out of.
fn draw_text(rng: &mut Rng, first: &[&[u8]], second: &[&[u8]], zero: bool) -> Vec<u8> {
    let terminator = if zero { 0 } else { b'\n' };
    let lines = match below(rng, 100) {
        0..=4 => 0,
        5..=14 => 1,
        15..=84 => 2 + below(rng, 14),
        _ => 20 + below(rng, 21),
    };
    let mut text: Vec<u8> = Vec::new();
    for _ in 0..lines {
        text.extend_from_slice(&draw_line(rng, first, second));
        text.push(terminator);
    }
    if chance(rng, 20) && lines > 1 {
        let again = draw_line(rng, first, second);
        for _ in 0..1 + below(rng, 3) {
            text.extend_from_slice(&again);
            text.push(terminator);
        }
    }
    if !text.is_empty() && chance(rng, 15) {
        text.truncate(text.len() - 1);
    }
    text
}

/// `draw_line` returns one line of the pools: a lead of blanks, up to four tokens of the two pools
/// joined by blanks or by nothing at all, and a trail of blanks.
fn draw_line(rng: &mut Rng, first: &[&[u8]], second: &[&[u8]]) -> Vec<u8> {
    let lead: &[&[u8]] = &[b" ", b"  ", b"\t", b" \t "];
    let join: &[&[u8]] = &[b" ", b" ", b"  ", b"\t", b" \t", b""];
    let trail: &[&[u8]] = &[b" ", b"\t", b" "];
    let mut line: Vec<u8> = Vec::new();
    if chance(rng, 15) {
        line.extend_from_slice(pick(rng, lead));
    }
    for _ in 0..1 + below(rng, 4) {
        if !line.is_empty() {
            line.extend_from_slice(pick(rng, join));
        }
        let chosen = if chance(rng, 35) { second } else { first };
        line.extend_from_slice(pick(rng, chosen));
    }
    if chance(rng, 12) {
        line.extend_from_slice(pick(rng, trail));
    }
    line
}

/// How one difference of the run reads.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Class {
    /// `ssort` has to answer for the difference.
    Hard,
    /// The words that both programs wrote on a failure may be worded another way.
    Soft,
    /// The table of known differences of the `ssort` README names this shape, and the loose
    /// comparison of the open order accepts it.
    Known,
}

/// One difference the run reported.
struct Finding {
    class: Class,
    kind: &'static str,
    /// The row of the known table that covers the difference.
    note: Option<&'static str>,
    line: String,
}

/// The row of the known table that covers the open order of `-n`: the reference reads the number of
/// a whole line as the `C` locale writes it, while the locale writes it another way, and it reads
/// the number at the start of a line before it reads the keys.
const OPEN_ORDER: &str = "the order of -n of the reference is open: it reads the number of a line \
                          in two ways";

/// `classify` returns how one difference reads. The kinds that the words of a failure decides are
/// soft. A difference of an `-n` case is counted as the known table names it while the loose
/// comparison accepts it and the open order of `-n` reaches the case: a key of `-k`, because the
/// reference reads the number at the start of the line before it reads the keys; or a number that
/// carries a full stop or a comma in a locale whose decimal point is a comma, which is the reading
/// the table names. The two signs of the locale are asked of the machine and not of a list of
/// names written into this file. Every other hard difference is one that `ssort` has to answer for.
fn classify(
    numeric: bool,
    keys: bool,
    numberish: bool,
    decimal_comma: bool,
    hard: bool,
    loose_ok: bool,
) -> Class {
    if !hard {
        return Class::Soft;
    }
    let open = keys || (numberish && decimal_comma);
    if numeric && loose_ok && open {
        return Class::Known;
    }
    Class::Hard
}

/// `run_case` compares both programs on case `index` of `seed` in every locale, and returns one
/// finding per difference, each with the locale it came from.
fn run_case(index: usize, seed: u64, locales: &[Locale]) -> Vec<(&'static str, Finding)> {
    let mut found = Vec::new();
    for locale in locales {
        let plan = draw(index as u64, seed, &locale.months);
        let Some(one) = drift("locales", &plan.case(locale, Expect::Equal)) else {
            continue;
        };
        // The openness of `-n` is the one shape that the known table names for this draw. The same
        // bytes are compared again as an open order, which tells the openness of the order apart
        // from a difference of the bytes, the status or the message behind it.
        let loose_ok = one.hard()
            && plan.numeric
            && drift("locales", &plan.case(locale, Expect::Loosened)).is_none();
        let class = classify(
            plan.numeric,
            plan.keys,
            plan.numberish,
            locale.decimal == COMMA,
            one.hard(),
            loose_ok,
        );
        let note = (class == Class::Known).then_some(OPEN_ORDER);
        found.push((
            locale.name,
            Finding {
                class,
                kind: one.kind.name(),
                note,
                line: format!(
                    "LL|{}|{index}|{}|order={}|decimal={}|grouping={}|keys={}\
                     |args={:?}|files={:?}|stdin={}|{}\n{}",
                    one.kind.name(),
                    locale.name,
                    plan.order.word(),
                    shown(&locale.decimal),
                    shown(&locale.grouping),
                    plan.keys,
                    plan.args,
                    plan.files
                        .iter()
                        .map(|(name, bytes)| (name.clone(), shown(bytes)))
                        .collect::<Vec<_>>(),
                    shown(&plan.stdin),
                    note.unwrap_or("hard"),
                    one.report,
                ),
            },
        ));
    }
    found
}

/// `shown` returns the bytes of a report as text that stays text, the first bytes of a long input
/// with the count of the bytes left out behind them.
fn shown(bytes: &[u8]) -> String {
    const KEEP: usize = 120;
    let limit = bytes.len().min(KEEP);
    let mut text = String::new();
    for &byte in &bytes[..limit] {
        match byte {
            b'\\' => text.push_str(r"\\"),
            b'\n' => text.push_str(r"\n"),
            b'\r' => text.push_str(r"\r"),
            b'\t' => text.push_str(r"\t"),
            0x20..=0x7e => text.push(byte as char),
            other => text.push_str(&format!("\\x{other:02x}")),
        }
    }
    if bytes.len() > limit {
        text.push_str(&format!("[{} bytes left out]", bytes.len() - limit));
    }
    text
}

/// The differences one run collected.
#[derive(Default)]
struct Tally {
    kinds: BTreeMap<&'static str, usize>,
    /// The findings of each locale the run compared, so that every locale of every seed reports a
    /// count of its own.
    locales: BTreeMap<&'static str, Counts>,
    prints: Vec<String>,
    soft_prints: usize,
    /// The first differences of the known table, printed so that a count of them can be read.
    known_lines: Vec<String>,
    known_prints: BTreeMap<&'static str, usize>,
    hard: usize,
    soft: usize,
    knowns: usize,
}

/// The hard, soft and known counts of one locale.
#[derive(Clone, Copy, Default)]
struct Counts {
    hard: usize,
    soft: usize,
    known: usize,
}

impl Tally {
    /// `count` records one reported case of `locale`.
    fn count(&mut self, locale: &'static str, finding: &Finding) {
        *self.kinds.entry(finding.kind).or_insert(0) += 1;
        match finding.class {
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
                self.locales.entry(locale).or_default().known += 1;
                if self.known_lines.len() < MAX_KNOWN_PRINT {
                    self.known_lines.push(finding.line.clone());
                }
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
                    .filter(|line| line.starts_with("LL|"))
                    .count()
                    < MAX_PRINT
                {
                    self.prints.push(finding.line.clone());
                }
            }
        }
    }
}

/// `compare_drawn` draws the `cases` command lines of `seed`, runs each on both programs in every
/// locale the system holds, prints what differs, and asks that no hard difference stands.
fn compare_drawn(test: &str, seed: u64, cases: usize) {
    let (locales, skipped) = locales_held();
    let workers = WORKERS.min(cases.max(1));
    let chunk = cases.div_ceil(workers);
    let parts: Vec<Vec<(&'static str, Finding)>> = thread::scope(|scope| {
        let joins: Vec<_> = (0..workers)
            .map(|worker| {
                let from = (worker * chunk).min(cases);
                let to = (from + chunk).min(cases);
                let held = locales.as_slice();
                scope.spawn(move || {
                    (from..to)
                        .flat_map(|index| run_case(index, seed, held))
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
    let names: Vec<&str> = locales.iter().map(|locale| locale.name).collect();
    println!("{test}: {cases} command lines in the locales {names:?}, seed {seed:#x}");
    if !skipped.is_empty() {
        println!("{test}: skipped {skipped:?}: the system holds no such locale");
    }
    for locale in &locales {
        let counts = tally.locales.get(locale.name).copied().unwrap_or_default();
        println!(
            "{test}: {}: {} hard and {} soft differences, {} of the known table; the machine \
             writes its numbers with decimal {} and grouping {}, and the reference answers its \
             number probe {}",
            locale.name,
            counts.hard,
            counts.soft,
            counts.known,
            shown(&locale.decimal),
            shown(&locale.grouping),
            if locale.probe_unlike_c {
                "another way than in C"
            } else {
                "as in C"
            }
        );
    }
    for (kind, count) in &tally.kinds {
        println!("{test}: {count} differences of kind {kind}");
    }
    for line in &tally.known_lines {
        println!("{line}");
    }
    for line in &tally.prints {
        println!("{line}");
    }
    for (note, count) in &tally.known_prints {
        println!("{test}: {count} differences of the known table: {note}");
    }
    println!(
        "{test}: totals: hard {}, soft {}, known {}",
        tally.hard, tally.soft, tally.knowns
    );
    assert_eq!(
        tally.hard, 0,
        "{test}: see the LL lines above for the {} hard differences (the seed is {seed:#x})",
        tally.hard
    );
}

#[test]
fn drawn_locale_lines_answer_like_uusort_in_every_locale_the_system_holds() {
    compare_drawn(
        "drawn_locale_lines_answer_like_uusort_in_every_locale_the_system_holds",
        SEED,
        QUICK,
    );
}

/// Three thousand command lines of the locale draw, every one of them read in every locale the
/// system holds, answer with the status, the bytes and the words of the reference.
#[test]
#[ignore = "3 000 locale command lines in every locale the system holds, run with --ignored when \
            a machine may spend the time"]
fn many_drawn_locale_lines_answer_like_uusort_in_every_locale_the_system_holds() {
    compare_drawn(
        "many_drawn_locale_lines_answer_like_uusort_in_every_locale_the_system_holds",
        SEED,
        MANY,
    );
}

#[test]
fn the_draw_reaches_every_order_and_every_pair_it_draws_from() {
    let months = month_pool(LOCALE_C);
    let mut orders: BTreeMap<&'static str, usize> = BTreeMap::new();
    let mut pairs_seen: BTreeMap<(Order, Pair), usize> = BTreeMap::new();
    for index in 0..2_000u64 {
        let plan = draw(index, SEED, &months);
        *orders.entry(plan.order.word()).or_insert(0) += 1;
        *pairs_seen.entry((plan.order, plan.pair)).or_insert(0) += 1;
        assert!(
            plan.args.iter().all(|arg| !arg.is_empty()),
            "case {index} of the locale draw passed an argument of no byte"
        );
    }
    for order in [
        Order::Plain,
        Order::Numeric,
        Order::General,
        Order::Human,
        Order::Month,
    ] {
        assert!(
            orders.contains_key(order.word()),
            "the draw never reached the order of {}",
            order.word()
        );
        for pair in pairs(order) {
            assert!(
                pairs_seen.contains_key(&(order, *pair)),
                "the draw never reached the pair {pair:?} of the order of {}",
                order.word()
            );
        }
    }
    let mut reached = [false; POOLS];
    for order in [
        Order::Plain,
        Order::Numeric,
        Order::General,
        Order::Human,
        Order::Month,
    ] {
        for (first, second) in pairs(order) {
            reached[*first] = true;
            reached[*second] = true;
        }
    }
    assert!(
        reached.iter().all(|&seen| seen),
        "some pool of the draw stands in no pair of any order"
    );
}

#[test]
fn the_number_of_a_comma_locale_gives_the_reference_no_single_order() {
    // The count of the known table rests on this: the reference reads the number of a line as the
    // `C` locale writes it, and a locale that writes a number another way puts the same lines in
    // another order than it does there.
    let answer = |name: &str| String::from_utf8_lossy(&number_answer(name)).replace('\n', "|");
    let c = answer(LOCALE_C);
    assert_eq!(
        c, "1,000.5|1,5|1.000,5|1.5|2|",
        "the C answer of the reference to the probe changed shape: {c}"
    );
    for name in ["de_DE.UTF-8", "ja_JP.UTF-8"] {
        assert_ne!(
            c,
            answer(name),
            "the reference reads the numbers of {name} the C way, so the count of the known table \
             would excuse a locale that has no such reading"
        );
    }
}

#[test]
fn the_month_names_of_the_system_answer_their_locale() {
    // The month pool of a locale holds the names that the C library answers for it, which is what
    // the `-M` order of both programs matches a line against.
    if locale_ready("de_DE.UTF-8") {
        let german = abimon("de_DE.UTF-8");
        assert_eq!(german.len(), 12);
        assert_eq!(
            german[2],
            "Mär".as_bytes(),
            "the March of the German locale"
        );
    }
    if locale_ready("ru_RU.UTF-8") {
        let russian = abimon("ru_RU.UTF-8");
        assert_eq!(
            russian[0],
            "янв".as_bytes(),
            "the January of the Russian locale"
        );
    }
    let missing = abimon("no_NO.NOPE");
    assert_eq!(
        missing.len(),
        12,
        "a nameless locale still gives twelve names"
    );
    assert_eq!(
        missing,
        abimon(LOCALE_C),
        "a locale the system holds no data for gives the month names of the C locale, which is \
         what both programs read then"
    );
    let shapes = name_shapes(b" Mar");
    assert!(
        shapes.contains(&"Mar".as_bytes()) && shapes.contains(&"MAR".as_bytes()),
        "the blanks of a month name are stripped and its two cases stand beside it"
    );
    if locale_ready("ja_JP.UTF-8") {
        assert!(
            !month_pool("ja_JP.UTF-8").is_empty(),
            "the month pool of the Japanese locale holds the names of the system"
        );
    }
}

/// The lines that tell whether the collation of a locale reached a program: `café` in its
/// precomposed and in its decomposed spelling, the digraph `ch` between `ce` and `cz`, the `u`
/// with its hook, the `n` with its tilde, the sharp `s` beside the two `s` of `strasse`, and the
/// four letters that an `i` with or without its dot and its hook makes.
const COLLATION_PROBE: &[u8] = concat!(
    "caf\u{e9}\ncafe\u{301}\n",
    "ce\ncz\nch\n",
    "\u{fc}ber\nuber\n",
    "\u{f1}and\u{fa}\n",
    "\u{df}\nstrasse\nss\n",
    "I\n\u{131}\ni\n\u{130}\n",
)
.as_bytes();

/// The lines that tell whether the month names of a locale reached a program: the German March,
/// the French March, and `JAN` and `DEC` beside them. Where the locale names its months another
/// way, two of these four lines are no month at all and stand before `JAN`.
const MONTH_PROBE: &[u8] = "JAN\nM\u{e4}rz\nDEC\nmars\n".as_bytes();

/// `answer` returns the bytes that `program` writes for the lines of `probe` under the options
/// `args`, in the locale `name`.
fn answer(program: &common::Program, args: &[&str], probe: &[u8], name: &str) -> Vec<u8> {
    let folder = common::folder("locale_wiring", "probe");
    folder.write(PROBE_FILE.as_bytes(), probe);
    let mut words: Vec<&str> = args.to_vec();
    words.push(PROBE_FILE);
    let mut command = common::command(program, &words, folder.path());
    command.env("LC_ALL", name);
    command.stdin(std::process::Stdio::null());
    command
        .output()
        .unwrap_or_else(|error| panic!("{name}: the probe gave no answer: {error}"))
        .stdout
}

#[test]
fn the_three_readings_of_a_locale_reach_both_programs() {
    // A run whose `LC_ALL` never reached the two programs would report no difference at all and
    // look as clean as a run that found none, so each of the three readings of a locale is asked
    // for by name: the collation of the text, the two signs of a number, and the month names.
    let reference = common::uutils();
    let ours = common::ssort();
    let c_collation = answer(&reference, &[], COLLATION_PROBE, LOCALE_C);
    let c_month = answer(&reference, &["-M"], MONTH_PROBE, LOCALE_C);
    let c_our_collation = answer(&ours, &[], COLLATION_PROBE, LOCALE_C);
    let c_our_numbers = answer(&ours, &["-n"], NUMBER_PROBE, LOCALE_C);
    let mut months_reached = false;
    let mut ran = 0;
    for name in ["de_DE.UTF-8", "ru_RU.UTF-8", "ja_JP.UTF-8"] {
        if !locale_ready(name) {
            continue;
        }
        ran += 1;
        assert_ne!(
            answer(&reference, &[], COLLATION_PROBE, name),
            c_collation,
            "{name}: the reference ordered the collation probe as the C locale does, so the name \
             of the locale may not reach it"
        );
        assert_ne!(
            answer(&ours, &[], COLLATION_PROBE, name),
            c_our_collation,
            "{name}: `ssort` ordered the collation probe as the C locale does, so the name of the \
             locale may not reach it"
        );
        assert_eq!(
            answer(&reference, &[], COLLATION_PROBE, name),
            answer(&ours, &[], COLLATION_PROBE, name),
            "{name}: the two programs ordered the collation probe apart"
        );
        assert_eq!(
            answer(&reference, &["-M"], MONTH_PROBE, name),
            answer(&ours, &["-M"], MONTH_PROBE, name),
            "{name}: the two programs ordered the month probe apart"
        );
        assert_ne!(
            answer(&ours, &["-n"], NUMBER_PROBE, name),
            c_our_numbers,
            "{name}: `ssort` read the numbers of the probe as the C locale writes them, so the \
             name of the locale may not reach it"
        );
        assert_ne!(
            answer(&reference, &["-n"], NUMBER_PROBE, name),
            answer(&reference, &["-n"], NUMBER_PROBE, LOCALE_C),
            "{name}: the reference read the numbers of the probe as the C locale writes them, so \
             the name of the locale may not reach it"
        );
        if answer(&reference, &["-M"], MONTH_PROBE, name) != c_month {
            months_reached = true;
        }
    }
    assert!(
        ran == 0 || months_reached,
        "none of the locales that ran answered the month probe another way than the C locale, so \
         the name of a locale may not reach the month names of either program"
    );
}

#[test]
fn the_draw_reaches_every_option_it_names_and_both_shapes_of_its_input() {
    // A long run over a command line that never reached one of its options would report a clean
    // count for the reading that the option walks, so the reach of the draw is measured too.
    let months = month_pool(LOCALE_C);
    let mut words: BTreeMap<String, usize> = BTreeMap::new();
    let mut through_stdin = 0;
    let mut through_files = 0;
    for index in 0..2_000u64 {
        let plan = draw(index, SEED, &months);
        for arg in &plan.args {
            *words.entry(arg.clone()).or_insert(0) += 1;
        }
        if plan.files.is_empty() {
            through_stdin += 1;
        } else {
            through_files += 1;
        }
    }
    for option in [
        "-n",
        "--sort=numeric",
        "-g",
        "--sort=general-numeric",
        "-h",
        "--sort=human-numeric",
        "-M",
        "--sort=month",
        "-f",
        "-d",
        "-i",
        "-b",
        "-r",
        "-s",
        "-u",
        "-z",
        "-k",
        "-t",
        "-o",
        "--output",
    ] {
        assert!(
            words.contains_key(option),
            "the draw of two thousand command lines never gave the option {option}, whose reading \
             no case of the run walked"
        );
    }
    assert!(
        through_stdin > 0 && through_files > 0,
        "the draw read its lines through {through_stdin} command lines of the standard input and \
         {through_files} of files: both shapes of its input have to stand"
    );
}
