//! `sortnet_textorder` turns one line into a key: a byte string whose plain byte order
//! is the order that uutils `sort` gives the line under a set of options. A later
//! program sorts the keys with one byte string sort.
//!
//! The one reference is uutils `sort` 0.10.0. The number parser mirrors `NumInfo::parse`,
//! `numeric_str_cmp` and `human_numeric_str_cmp` of `numeric_str_cmp.rs`, and the
//! character filters mirror `filter_char` and `cmp_chars` of `custom_str_cmp.rs`, both
//! of uutils commit 28b6856d, MIT licence. In the C locale the thousands separator is
//! absent, the decimal point is a `.`, the month names are the English abbreviations,
//! and the order of the whole line is the order of its bytes.
//!
//! # Key layout
//!
//! Every key is prefix free: no key is the proper prefix of another key. A text part
//! writes a zero byte of the text as `00 FF` and ends with `00 00`, so a shorter text
//! comes first. The reverse option inverts every bit of the key the other options
//! built, which reverses the order with the prefix-free layout.
//!
//! `Compare::Bytes` writes the selected line, after the `Options` filters, as one
//! text part. Under a collation, which [`Locale::collation`] holds while no filter of
//! `Options` is set, it writes the collation sort key of the selected line instead:
//! every zero byte doubled to `00 FF` and the part ended by `00 00`, so that the byte
//! order of two keys is the collation order of the two lines.
//!
//! `Compare::Numeric` writes one byte for the sign, then an exponent field, then the
//! significant digits of the number, then the digit terminator `00`. The sign byte is
//! `00` for a negative number, `80` for zero or for a line that is not a number, and
//! `FF` otherwise. The exponent field is one byte `01` to `FE` for an exponent `e` in
//! `-127..=126`, holding `e + 128`; `00` followed by the inverted 8-byte big-endian
//! magnitude of `-e - 127` below that; `FF` followed by the 8-byte big-endian count of
//! `e - 127` above that. The digits are the ASCII digits of the number from its first
//! non-zero digit, without trailing zeros. All digits are bytes `30` to `39`, so none
//! collides with the terminator. The two bytes of [`Locale::numbers`] name the byte
//! that stands between the whole part and the fraction of the number and the byte that
//! groups the thousands and drops out of it.
//!
//! The number of a whole line has one weight beside the key. For a run whose mode is `-n`,
//! the reference keeps the `f64` of every line that parses as a number of the C language,
//! and answers a pair of two such lines with that weight before it reads a key, the number
//! of either line, or the bytes of the line. [`compare_whole_line_weights`] answers such a
//! pair. The weight and the number of the line read different bytes, so the order of such a
//! run is not the byte order of one key, and a program that sorts such lines asks the pair.
//!
//! `Compare::HumanNumeric` writes the same as `Compare::Numeric`, and inserts one unit
//! byte after the sign byte, so the unit weighs before the number. The byte is the
//! rank of the trailing unit letter of the number, `01` for `K` or `k`, up to `0A` for
//! `Q`, and `00` without a unit.
//!
//! `Compare::Month` writes one byte: `00` for a line that names no month, and `01` to
//! `0C` for January to December. A line that names one of the month names of
//! [`Locale::months`] names a month too, and the byte stays the place of that month in
//! the year.
//!
//! `Compare::GeneralNumeric` writes one byte of the class uutils puts the line in, and
//! a number adds the same three fields `Compare::Numeric` writes, so see [`general`]
//! for the bytes and the cases around them.
//!
//! `Compare::Random` writes the eight big-endian bytes of the rank of the group the
//! line is in, so the lines uutils treats as equal stand together and the groups come
//! in the order the salt of [`Options::random_salt`] picks, as [`random`] tells. Where a
//! filter of `-d`, `-f` or `-i` stands beside `-R`, the rank of a line is drawn from the
//! bytes the filters leave behind, which keeps one group in one key. The whole line of
//! such a run takes no key: the reference draws the rank from the bytes of the line as
//! the line stands and asks the filters for the equality of a pair only, so
//! [`compare_random`] answers such a pair.
//!
//! The order of `-V` has no key: it is not transitive. [`compare_version`] compares two
//! lines in its place.
//!
//! For a negative number the bytes after the sign byte are inverted, so a bigger
//! magnitude comes first while the sign byte keeps negatives below zero and
//! positives.

pub mod fields;
pub mod quote;

mod collate;
mod general;
mod locale;
mod months;
mod number;
mod random;
mod version;

use std::cmp::Ordering;
use std::ops::Range;

pub use collate::{Collator, WholeLine, append_whole_line};
pub use locale::{Locale, NumberFormat, collating_name, collation_failed};
pub use months::MonthNames;
pub use number::compare_whole_line_weights;
pub use random::salt_from_bytes;
pub use version::{compare_version, file_ending};

/// How the lines compare.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Compare {
    /// The byte order of the (filtered) line, which is the order with no option.
    #[default]
    Bytes,
    /// The value of the leading number, as uutils `-n` reads it.
    Numeric,
    /// The value of the leading number with a trailing unit letter, as `-h` reads it.
    HumanNumeric,
    /// The month named by the first three letters, as `-M` reads it.
    Month,
    /// The value of the leading number, read with any precision, as `-g` reads it.
    GeneralNumeric,
    /// The group of the line under the salt of `-R`.
    Random,
}

/// The count of bytes of the salt of `-R`, which is `SALT_LEN` of the reference.
pub const SALT_LEN: usize = 16;

/// The options of the whole line, the ones uutils `sort` takes outside `-k`.
///
/// uutils refuses `-d` and `-i` beside `-n`, `-h`, `-M` and `-g`, so `dictionary` and
/// `ignore_nonprinting` only carry meaning with [`Compare::Bytes`] and
/// [`Compare::Random`]. The other fields carry meaning with every order:
/// `ignore_leading_blanks` before every compare, and `ignore_case` beside every mode,
/// even where it changes nothing.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct Options {
    /// The compare that turns the line into a value.
    pub compare: Compare,
    /// `-b`: ignore the blanks before the line.
    pub ignore_leading_blanks: bool,
    /// `-d`: keep only the alphanumeric bytes and the blanks.
    pub dictionary: bool,
    /// `-f`: fold the lower letters onto the upper letters.
    pub ignore_case: bool,
    /// `-i`: keep only the printing ASCII bytes.
    pub ignore_nonprinting: bool,
    /// `-r`: invert every bit of the key, which reverses the order.
    pub reverse: bool,
    /// The locale the line comes from: the collation that may take the place of the
    /// byte order, the two bytes of a number and the month names.
    pub locale: Locale,
    /// `-R`: the 16 bytes the rank of a group is drawn from. uutils draws these itself
    /// for a run, from `--random-source` or from its random generator. Only
    /// [`Compare::Random`] reads them, and no other part of the locale reaches that
    /// order: the reference compares the filtered bytes and the hash, never the
    /// collation.
    pub random_salt: [u8; SALT_LEN],
}

impl Options {
    /// `needs_key` tells whether the options give another order than the plain byte
    /// order of the whole line, which is the one order that needs no key of its own.
    pub fn needs_key(&self) -> bool {
        self.compare != Compare::Bytes
            || self.ignore_leading_blanks
            || self.dictionary
            || self.ignore_case
            || self.ignore_nonprinting
            || self.reverse
            || self.locale.collation.is_some()
    }

    /// `compares_groups` tells whether the order of `-R` asks the filters of `-d`, `-f` or `-i`
    /// before the rank of either line, which is the case where no key holds the order of a whole
    /// line and a program asks two lines instead of two keys.
    ///
    /// The reference asks the filtered compare of a pair for the equality of the pair alone, and
    /// draws the rank from the bytes of a line as the line stands in the file. The lines of one
    /// group therefore have to answer equal, while the rank that orders the groups stands or
    /// falls on bytes that differ inside one group, so no byte string holds both halves of the
    /// answer.
    pub fn compares_groups(&self) -> bool {
        self.compare == Compare::Random
            && (self.dictionary || self.ignore_case || self.ignore_nonprinting)
    }

    /// `whole_line` returns how the bytes of a whole line order the lines whose keys
    /// are equal, or None when such lines keep the order they came in.
    ///
    /// The line that uutils compares by its collation sort key alone keeps the bytes of
    /// the line in the other order behind that key, even under `-s` and `-u`: the fast
    /// locale path of `compare_by` compares `b.line` to `a.line`. Every other line
    /// takes the byte order itself, which `-s` or `-u` turns off.
    ///
    /// The last-resort compare of the whole line is off for `-R` whatever else the run
    /// asks for: the reference answers equal for it as soon as the mode is the random
    /// one, so the lines of one group stay in the order they came.
    pub fn whole_line(&self, stable: bool, unique: bool) -> Option<WholeLine> {
        if self.compare == Compare::Random {
            return None;
        }
        if self.collates_whole_line() {
            return Some(WholeLine::Descending);
        }
        (!stable && !unique).then_some(WholeLine::Ascending)
    }

    /// `collates_whole_line` tells whether the line is compared by its collation sort
    /// key and nothing else, which is the case uutils calls the fast locale path. A
    /// filter of `-d`, `-f` or `-i` keeps the byte order, and `-b` moves the key to the
    /// part of the line behind the blanks.
    fn collates_whole_line(&self) -> bool {
        self.locale.collation.is_some()
            && self.compare == Compare::Bytes
            && !self.ignore_leading_blanks
            && !self.dictionary
            && !self.ignore_case
            && !self.ignore_nonprinting
    }
}

/// `append_key` appends the key of `line` to `key`.
///
/// The byte order of two keys is the order uutils gives the two lines before its
/// last-resort compare of the whole lines, and two keys are equal exactly when uutils
/// treats the two lines as equal. The key is prefix free, so a later task can join the
/// keys of several fields into one key.
pub fn append_key(options: &Options, line: &[u8], key: &mut Vec<u8>) {
    let start = key.len();
    match options.compare {
        Compare::Bytes => match &options.locale.collation {
            Some(collator)
                if !options.dictionary && !options.ignore_case && !options.ignore_nonprinting =>
            {
                let selected = if options.ignore_leading_blanks {
                    trim_blanks(line)
                } else {
                    line
                };
                collator.append_sort_key(selected, key);
            }
            _ => append_text_key(options, line, key),
        },
        Compare::Numeric => number::append_number_key(line, key, false, &options.locale.numbers),
        Compare::HumanNumeric => {
            number::append_number_key(line, key, true, &options.locale.numbers)
        }
        Compare::Month => key.push(number::month_value(line, options.locale.months.as_ref())),
        Compare::GeneralNumeric => {
            general::append_general_key(line, key, options.locale.numbers.decimal_point);
        }
        Compare::Random => random::append_random_key(options, line, key),
    }
    if options.reverse {
        for byte in &mut key[start..] {
            *byte = !*byte;
        }
    }
}

/// `compare_random` returns the order that the random branch of the reference gives `one` and
/// `two`, which is the order of `-R` beside a filter of `-d`, `-f` or `-i`. The filters answer
/// whether the two lines are one group, and only a pair the filters leave apart is answered by
/// the rank of the two lines, which the salt of [`Options::random_salt`] picks. Where no filter
/// stands, [`append_key`] of [`Compare::Random`] writes the whole order as eight bytes.
///
/// The order is not transitive: of three lines whose filtered bytes make two groups, one pair
/// answers equal, and the two lines of that pair answer apart once a line of the other group
/// stands between the two.
pub fn compare_random(options: &Options, one: &[u8], two: &[u8]) -> Ordering {
    random::compare_random(options, one, two)
}

/// `read_range` returns the part of `line` that the order of `options` reads, cut the way
/// the `--debug` marking of the reference underlines it. It answers for the same part of
/// the line that [`append_key`] turns into a key, so a program that marks what an order
/// reads and a program that sorts by that order cannot disagree about it.
///
/// The byte order and the hashed order of `-R` read the whole line, with `-b` moving the
/// start behind the blanks. A number of `-n` or `-h` marks the digits it compares, with
/// the sign, the leading zeros and the decimal point in front of them and the unit letter
/// of `-h` behind them; `-g` marks the text its cut keeps, and `-M` the month name it
/// found. An order that finds nothing marks nothing, at the byte where it looked, and the
/// answer is then an empty range there.
pub fn read_range(options: &Options, line: &[u8]) -> Range<usize> {
    let blanks = if options.ignore_leading_blanks {
        line.len() - trim_blanks(line).len()
    } else {
        0
    };
    let selected = &line[blanks..];
    let marked = match options.compare {
        Compare::Bytes | Compare::Random => 0..selected.len(),
        Compare::Numeric => {
            number::marked_range(selected, false, options.locale.numbers.decimal_point)
        }
        Compare::HumanNumeric => {
            number::marked_range(selected, true, options.locale.numbers.decimal_point)
        }
        Compare::GeneralNumeric => {
            general::leading_gen_range(selected, options.locale.numbers.decimal_point)
        }
        Compare::Month => {
            let name = trim_blanks(selected);
            let front = selected.len() - name.len();
            front..front + number::month_mark(name, options.locale.months.as_ref())
        }
    };
    marked.start + blanks..marked.end + blanks
}

/// `filtered_byte` returns the byte the filters of `options` leave of `byte`, or `None`
/// when they drop it. This is `filter_char` and `cmp_chars` of `custom_str_cmp.rs`,
/// which both the text key and the rank of a group read.
pub(crate) fn filtered_byte(options: &Options, byte: u8) -> Option<u8> {
    let kept = !options.dictionary || byte.is_ascii_alphanumeric() || byte.is_ascii_whitespace();
    let printing = !options.ignore_nonprinting || byte.is_ascii() && !byte.is_ascii_control();
    if !kept || !printing {
        return None;
    }
    Some(if options.ignore_case {
        byte.to_ascii_uppercase()
    } else {
        byte
    })
}

/// The bytes that end a text part, which put a shorter text before a longer text that
/// starts like it.
const TEXT_END: [u8; 2] = [0x00, 0x00];

/// The two bytes a zero byte of a text part stands for, which keep a text that holds a
/// zero byte away from being the prefix of another.
const ZERO_DOUBLED: [u8; 2] = [0x00, 0xFF];

/// `append_text_key` appends the selected, filtered and folded line as one text part.
fn append_text_key(options: &Options, line: &[u8], key: &mut Vec<u8>) {
    let selected = if options.ignore_leading_blanks {
        trim_blanks(line)
    } else {
        line
    };
    if !options.dictionary && !options.ignore_nonprinting && !selected.contains(&0) {
        // No filter drops a byte and no zero byte needs doubling, so the part is the
        // selection itself, folded where `-f` asks for it.
        let start = key.len();
        key.extend_from_slice(selected);
        if options.ignore_case {
            key[start..].make_ascii_uppercase();
        }
        key.extend_from_slice(&TEXT_END);
        return;
    }
    key.reserve(selected.len() + TEXT_END.len());
    for &byte in selected {
        if let Some(folded) = filtered_byte(options, byte) {
            if folded == 0 {
                key.extend_from_slice(&ZERO_DOUBLED);
            } else {
                key.push(folded);
            }
        }
    }
    key.extend_from_slice(&TEXT_END);
}

/// `trim_blanks` drops the ASCII blanks before the line, as uutils does for `-b` and
/// before a month name. This is the line `-V` compares when `-b` is given.
pub fn trim_blanks(line: &[u8]) -> &[u8] {
    let first = line
        .iter()
        .position(|&byte| !byte.is_ascii_whitespace())
        .unwrap_or(line.len());
    &line[first..]
}

#[cfg(test)]
mod tests {
    use super::{
        Collator, Compare, Locale, NumberFormat, Options, SALT_LEN, WholeLine, append_key,
        append_whole_line, filtered_byte, trim_blanks,
    };
    use icu_locale::Locale as LocaleTag;
    use sortnet_testkit::Rng;

    /// `option_sets` returns one Options for every set of flags uutils accepts for one
    /// whole line.
    fn option_sets() -> Vec<Options> {
        let mut sets = Vec::new();
        for bits in 0..32u8 {
            sets.push(Options {
                compare: Compare::Bytes,
                ignore_leading_blanks: bits & 1 != 0,
                dictionary: bits & 2 != 0,
                ignore_case: bits & 4 != 0,
                ignore_nonprinting: bits & 8 != 0,
                reverse: bits & 16 != 0,
                locale: Locale::default(),
                random_salt: [0; SALT_LEN],
            });
        }
        for compare in [Compare::Numeric, Compare::HumanNumeric, Compare::Month] {
            for bits in 0..16u8 {
                sets.push(Options {
                    compare,
                    ignore_leading_blanks: bits & 1 != 0,
                    dictionary: false,
                    ignore_case: bits & 2 != 0,
                    ignore_nonprinting: false,
                    reverse: bits & 4 != 0,
                    locale: Locale::default(),
                    random_salt: [0; SALT_LEN],
                });
            }
        }
        // uutils refuses `-d` and `-i` beside `-g`, so those two stay off here. The
        // decimal point of the number is the one of the locale, so a set of them reads
        // it as a `,` too.
        for bits in 0..16u8 {
            sets.push(Options {
                compare: Compare::GeneralNumeric,
                ignore_leading_blanks: bits & 1 != 0,
                dictionary: false,
                ignore_case: bits & 2 != 0,
                ignore_nonprinting: false,
                reverse: bits & 4 != 0,
                locale: Locale {
                    numbers: NumberFormat {
                        decimal_point: if bits & 8 != 0 { b',' } else { b'.' },
                        thousands: None,
                    },
                    ..Locale::default()
                },
                random_salt: [0; SALT_LEN],
            });
        }
        for bits in 0..32u8 {
            sets.push(Options {
                compare: Compare::Random,
                ignore_leading_blanks: bits & 1 != 0,
                dictionary: bits & 2 != 0,
                ignore_case: bits & 4 != 0,
                ignore_nonprinting: bits & 8 != 0,
                reverse: bits & 16 != 0,
                locale: Locale::default(),
                random_salt: salt_of(bits),
            });
        }
        sets
    }

    /// `salt_of` returns the salt of one option set, so that the sets of `-R` do not
    /// all order the lines in the same way.
    fn salt_of(index: u8) -> [u8; SALT_LEN] {
        let mut salt = [0u8; SALT_LEN];
        for (place, byte) in salt.iter_mut().enumerate() {
            *byte = index
                .wrapping_mul(31)
                .wrapping_add(place as u8)
                .wrapping_add(0x5E);
        }
        salt
    }

    /// The locale name the collation tests sort in. Its data holds every byte pair of
    /// the alphabets below.
    const TEST_LOCALE: &str = "en-US";

    /// `collated_option_sets` returns the sets of `option_sets` again, with the
    /// collation of [`TEST_LOCALE`] in place of the byte order.
    fn collated_option_sets() -> Vec<Options> {
        let tag = LocaleTag::try_from_str(TEST_LOCALE).expect("a tag the data holds");
        let locale = Locale {
            collation: Collator::of(&tag),
            ..Locale::default()
        };
        option_sets()
            .into_iter()
            .map(|mut options| {
                options.locale = locale.clone();
                options
            })
            .collect()
    }

    /// `every_option_set` returns the sets of the byte order and of the collation.
    fn every_option_set() -> impl Iterator<Item = Options> {
        option_sets().into_iter().chain(collated_option_sets())
    }

    /// `drawn_lines` returns lines of the alphabet bytes a key must survive.
    fn drawn_lines(rng: &mut Rng, count: usize) -> Vec<Vec<u8>> {
        const ALPHABETS: [&[u8]; 8] = [
            b"ab \t",
            b"0123456789.-+KkM",
            b"JAanFeb ru\t\x00\x7f\xff",
            b" jan\x00\x0b\x0c\r\n-_.,0OoKQi",
            b"caf\xc3\xa9Caf\xcc\x81\xc3\x84\x00\xe9\0",
            b"\xe2\x80\x8b\xef\xac\x81aA_- 01,.\x00",
            b"0123456789.eExXpP+-",
            b"infnanINF01 \t\x00",
        ];
        (0..count)
            .map(|_| {
                let alphabet = ALPHABETS[(rng.next_u64() % ALPHABETS.len() as u64) as usize];
                let length = rng.next_u64() % 40;
                (0..length)
                    .map(|_| alphabet[(rng.next_u64() % alphabet.len() as u64) as usize])
                    .collect()
            })
            .collect()
    }

    #[test]
    fn no_drawn_key_is_a_proper_prefix_of_another_drawn_key() {
        let mut rng = Rng::new(0x0005_EED1);
        let lines = drawn_lines(&mut rng, 600);
        for options in every_option_set() {
            let mut keys: Vec<Vec<u8>> = Vec::new();
            for line in &lines {
                let mut key = Vec::new();
                append_key(&options, line, &mut key);
                keys.push(key);
            }
            keys.sort();
            keys.dedup();
            for pair in keys.windows(2) {
                assert!(
                    !pair[1].starts_with(&pair[0][..]) || pair[0].len() == pair[1].len(),
                    "a key is a proper prefix of the next for {options:?}"
                );
            }
        }
    }

    #[test]
    fn the_reversed_key_inverts_every_bit_of_the_key() {
        let mut rng = Rng::new(0x0005_EED2);
        let lines = drawn_lines(&mut rng, 400);
        for forward in every_option_set() {
            let mut backward = forward.clone();
            backward.reverse = !forward.reverse;
            for line in &lines {
                let mut one = Vec::new();
                let mut other = Vec::new();
                append_key(&forward, line, &mut one);
                append_key(&backward, line, &mut other);
                assert_eq!(one.len(), other.len(), "keys of {line:?} differ in length");
                let inverted = if forward.reverse {
                    one.iter().map(|byte| !byte).eq(other.iter().copied())
                } else {
                    other.iter().map(|byte| !byte).eq(one.iter().copied())
                };
                assert!(
                    inverted,
                    "the reverse key is not the bit inversion for {line:?}"
                );
            }
        }
    }

    /// `key_of` returns the key `options` gives `line`, with the bytes of the whole line
    /// behind it as the run orders them.
    fn key_of(options: &Options, line: &[u8]) -> Vec<u8> {
        let mut key = Vec::new();
        append_key(options, line, &mut key);
        if let Some(order) = options.whole_line(false, false) {
            append_whole_line(line, order, &mut key);
        }
        key
    }

    #[test]
    fn the_collation_key_orders_lines_as_the_collator_compares_them() {
        let mut rng = Rng::new(0x0005_EED3);
        let lines = drawn_lines(&mut rng, 300);
        let mut collated = Options {
            locale: Locale {
                collation: Collator::of(
                    &LocaleTag::try_from_str(TEST_LOCALE).expect("a tag the data holds"),
                ),
                ..Locale::default()
            },
            ..Options::default()
        };
        let collator = collated.locale.collation.clone().unwrap();
        // A line that is not in the collation order and its neighbour must never trade
        // places because the key says something else than the compare of the collator.
        collated.reverse = false;
        for a in &lines {
            for b in &lines {
                let compared = collator.compare(a, b).then_with(|| b.cmp(a));
                assert_eq!(
                    key_of(&collated, a).cmp(&key_of(&collated, b)),
                    compared,
                    "the key of {a:?} and {b:?} orders them another way"
                );
            }
        }
    }

    #[test]
    fn the_descending_whole_line_key_reverses_the_byte_order_of_two_lines() {
        let mut rng = Rng::new(0x0005_EED4);
        let lines = drawn_lines(&mut rng, 200);
        for a in &lines {
            for b in &lines {
                let mut one = Vec::new();
                let mut other = Vec::new();
                append_whole_line(a, WholeLine::Descending, &mut one);
                append_whole_line(b, WholeLine::Descending, &mut other);
                assert_eq!(
                    one.cmp(&other),
                    b.cmp(a),
                    "the descending key of {a:?} and {b:?} keeps their order"
                );
            }
        }
    }

    #[test]
    fn only_a_line_without_a_filter_or_an_order_keeps_the_reversed_line_behind_its_key() {
        let collated = Options {
            locale: Locale {
                collation: Collator::of(
                    &LocaleTag::try_from_str(TEST_LOCALE).expect("a tag the data holds"),
                ),
                ..Locale::default()
            },
            ..Options::default()
        };
        assert_eq!(
            collated.whole_line(false, false),
            Some(WholeLine::Descending)
        );
        assert_eq!(collated.whole_line(true, true), Some(WholeLine::Descending));
        for options in [
            Options {
                ignore_leading_blanks: true,
                ..collated.clone()
            },
            Options {
                dictionary: true,
                ..collated.clone()
            },
            Options {
                ignore_case: true,
                ..collated.clone()
            },
            Options {
                ignore_nonprinting: true,
                ..collated.clone()
            },
            Options {
                compare: Compare::Numeric,
                ..collated.clone()
            },
            Options::default(),
        ] {
            assert_eq!(
                options.whole_line(false, false),
                Some(WholeLine::Ascending),
                "{options:?}"
            );
            assert_eq!(options.whole_line(true, false), None, "{options:?}");
            assert_eq!(options.whole_line(false, true), None, "{options:?}");
        }
    }

    #[test]
    fn a_line_of_the_c_locale_needs_no_key_of_its_own() {
        assert!(!Options::default().needs_key());
        for options in option_sets() {
            let plain = options.compare == Compare::Bytes
                && !options.ignore_leading_blanks
                && !options.dictionary
                && !options.ignore_case
                && !options.ignore_nonprinting
                && !options.reverse;
            assert_eq!(options.needs_key(), !plain, "{options:?}");
        }
        let collated = Options {
            locale: Locale {
                collation: Collator::of(
                    &LocaleTag::try_from_str(TEST_LOCALE).expect("a tag the data holds"),
                ),
                ..Locale::default()
            },
            ..Options::default()
        };
        assert!(collated.needs_key(), "a collated line needs a key");
    }

    /// `line_option_sets` returns one set of the four options of the line that the text key
    /// asks, `-b`, `-d`, `-f` and `-i`, every combination of them, with `-r` off and on.
    fn line_option_sets() -> Vec<Options> {
        (0..32u8)
            .map(|bits| Options {
                compare: Compare::Bytes,
                ignore_leading_blanks: bits & 1 != 0,
                dictionary: bits & 2 != 0,
                ignore_case: bits & 4 != 0,
                ignore_nonprinting: bits & 8 != 0,
                reverse: bits & 16 != 0,
                locale: Locale::default(),
                random_salt: [0; SALT_LEN],
            })
            .collect()
    }

    /// `key_of_the_filtered_loop` returns the text key of `line` as the loop of byte by
    /// byte builds it: every byte the filters of `options` leave, a zero byte doubled, the
    /// end mark behind them, and the bits of that part inverted under `-r`.
    fn key_of_the_filtered_loop(options: &Options, line: &[u8]) -> Vec<u8> {
        let selected = if options.ignore_leading_blanks {
            trim_blanks(line)
        } else {
            line
        };
        let mut key = Vec::new();
        for &byte in selected {
            if let Some(folded) = filtered_byte(options, byte) {
                if folded == 0 {
                    key.extend_from_slice(&[0x00, 0xFF]);
                } else {
                    key.push(folded);
                }
            }
        }
        key.extend_from_slice(&[0x00, 0x00]);
        if options.reverse {
            for byte in &mut key {
                *byte = !*byte;
            }
        }
        key
    }

    #[test]
    fn the_text_key_of_a_line_is_the_key_of_the_filtered_loop_for_every_option_of_the_line() {
        let mut rng = Rng::new(0x0005_EED5);
        let mut lines = drawn_lines(&mut rng, 600);
        // Every byte on its own, and every byte beside a zero byte, which the two ways of
        // writing a text part differ on.
        lines.extend((0..=255u8).map(|byte| vec![byte]));
        lines.extend((0..=255u8).map(|byte| vec![0x00, byte, 0x00]));
        lines.extend((0..=255u8).map(|byte| vec![byte, 0x00, byte]));
        for options in line_option_sets() {
            for line in &lines {
                let mut key = Vec::new();
                append_key(&options, line, &mut key);
                assert_eq!(
                    key,
                    key_of_the_filtered_loop(&options, line),
                    "{line:?} under {options:?}"
                );
            }
        }
    }
}
