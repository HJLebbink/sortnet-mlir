//! The keys of `-k` and `-t`: one sort key, the selection it cuts out of a line, and the
//! joined key of a list of keys.
//!
//! The reference is uutils `sort` 0.10.0 read with `LC_ALL=C`, the C locale only. The
//! parse of a definition follows `FieldSelector::parse`, `parse_field_count`,
//! `parse_ordering_options`, `ordering_opts_string` and `ordering_incompatible`; the cut
//! of a selection follows `tokenize_default`, `tokenize_with_separator`, `resolve_index`
//! and `get_range`; the old form follows `parse_legacy_part` and `legacy_key_to_k`; all
//! of `sort.rs` of uutils commit 28b6856d, MIT licence. A name in a message is quoted as
//! `os_display` 0.1.4 quotes it, the crate uutils quotes its messages with.
//!
//! # The joined key
//!
//! [`append_keys`] appends, for a list of keys in order, the key of every selection with
//! the options of that one key, through [`append_key`] of the crate. The keys of this
//! crate are prefix free, so the byte order of the joined key is the order uutils gives
//! the line for its keys: uutils compares the keys one after another and stops at the
//! first difference, and a `-r` of one key reverses that key alone, which the bit
//! inversion of that one part does too.
//!
//! Every order a key can name has a key of its own except `-V`, whose order is not
//! transitive. [`Key::order`] names the order, [`Order::compare`] answers `None` for the
//! one order that has no key, and [`append_keys`] refuses a list that holds such a key.
//!
//! # The walk a program of its own reuses
//!
//! [`append_keys`] cuts every selection of one line out of one walk of that line, and a
//! caller that sorts a whole file reads the same line again for every key it has. Such a
//! caller keeps the [`Options`] of every key, which never change, and walks the line
//! itself: [`Fields::new`] starts the walk, [`Key::selection_of`] takes one key further
//! along it, and [`append_key`] of the crate turns that selection into key bytes.
//!
//! ```
//! use sortnet_textorder::append_key;
//! use sortnet_textorder::fields::{Fields, Global, Run, parse_key};
//!
//! let key = parse_key("2,2n", &Global::default()).expect("a valid definition");
//! let options = key.options(&Run::default()).expect("a buildable order");
//! let mut fields = Fields::new(b"a b c", None);
//! let mut key_bytes = Vec::new();
//! append_key(&options, key.selection_of(&mut fields), &mut key_bytes);
//! ```
//!
//! # What the caller must still do
//!
//! - Last resort: when every key of two lines is equal, uutils compares the whole lines,
//!   unless `-s`, `-u` or a `-R` of the whole command was given. Those compare by the key
//!   alone and keep the input order of equal keys.
//! - A `-r` of the whole command reverses that whole-line compare. It reaches the keys
//!   only through [`Global`], which a key without option letters takes over.
//! - `-u` keeps the first line of every run of lines whose joined keys are equal.
//! - With no `-k` at all, uutils compares the whole line, and the caller uses
//!   [`append_key`] with the [`Options`] that [`Global::options`] returns.
//! - `-z` only changes how lines are cut out of the input, which is the caller's work.
//! - The locale and the salt of `-R` are the caller's, and reach a key through [`Run`].
//!
//! # Two whole-line readings of uutils that decide before the keys
//!
//! Two paths of `compare_by` of uutils 0.10.0 answer for a pair of lines before it reads a
//! single key, so neither is an order any key can give. A caller that must reach the bytes
//! uutils writes has to know them; a caller that only needs a correct order does not.
//!
//! - The lexicographic fast path of `can_use_fast_lexicographic` is taken for one key that
//!   spans the whole line — `-k 1` with no end, no letter and no option of its own but a
//!   possible `-r` — while the command has none of `-b -d -f -i -n -h -M -g -V -R`. It
//!   compares the raw lines and returns at once, and the check that lets it run leaves the
//!   `reverse` of the key out, so there the `-r` of the key does nothing. This module builds
//!   the key that key names, with its `-r`; the fast path is the one place where the bytes
//!   uutils writes come out in a different order.
//! - With `-n` on the whole command, `Line::create` reads each whole line as a number and
//!   keeps it in `line_num_floats`, and `compare_by` compares two such lines by their value
//!   before it reads any key. The reading is not a key order: it orders the plain numbers by
//!   value and every other pair by the keys, which makes the comparator of uutils itself
//!   intransitive once the input holds two plain numbers and one line that falls between them
//!   by key. The order of those command lines is then the order its sort algorithm happens to
//!   reach. This module gives the order of the keys, which is the only order a compare
//!   that is transitive can give.
//!
//! ```
//! use sortnet_textorder::fields::{Global, Run, append_keys, parse_keys};
//!
//! let keys = parse_keys(&["2,3n", "1"], &Global::default()).expect("a valid key list");
//! let mut key = Vec::new();
//! append_keys(&keys, b"a,b,c", Some(b','), &Run::default(), &mut key)
//!     .expect("a buildable order");
//! ```

use std::ffi::OsString;
use std::ops::Range;

use crate::quote::quoted;
use crate::{Compare, Locale, Options, SALT_LEN, append_key};

/// The order one key compares its selection in.
///
/// Every order but [`Order::Version`] has a key of its own, which [`Order::compare`]
/// names. The order of `-V` has no key, because it is not transitive; `compare_version`
/// of the crate compares two selections in its place.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Order {
    /// The byte order of the selection, after the filters.
    #[default]
    Bytes,
    /// The value of the leading number, as `-n` reads it.
    Numeric,
    /// The value of the leading number with a unit letter, as `-h` reads it.
    HumanNumeric,
    /// The month named at the start, as `-M` reads it.
    Month,
    /// The value of the leading number read as a decimal, as `-g` reads it.
    GeneralNumeric,
    /// The version order of `-V`.
    Version,
    /// The hashed order of `-R`.
    Random,
}

impl Order {
    /// `compare` returns the compare of this order, or `None` for [`Order::Version`],
    /// which no key can hold.
    pub fn compare(self) -> Option<Compare> {
        match self {
            Self::Bytes => Some(Compare::Bytes),
            Self::Numeric => Some(Compare::Numeric),
            Self::HumanNumeric => Some(Compare::HumanNumeric),
            Self::Month => Some(Compare::Month),
            Self::GeneralNumeric => Some(Compare::GeneralNumeric),
            Self::Version => None,
            Self::Random => Some(Compare::Random),
        }
    }
}

/// What every key of one run reads from the run itself: the locale the lines come from
/// and the salt `-R` draws its order from.
///
/// The default is the C locale with the empty salt, which is what a run without a
/// collation, without a locale number and without `-R` reads.
#[derive(Clone, Debug, Default)]
pub struct Run {
    /// The collation that may take the place of the byte order, the two bytes of a
    /// number and the month names.
    pub locale: Locale,
    /// The 16 bytes the rank of a group of `-R` is drawn from.
    pub random_salt: [u8; SALT_LEN],
}

/// One end of a key: a field, a position in it, and the blanks before that position.
///
/// `field` counts from one. `char` counts the bytes of the field from one, and zero
/// stands for the end of the field, which only the end of a key can name.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct KeyPosition {
    /// The field number, from one.
    pub field: usize,
    /// The position in the field, from one, or zero for the end of the field.
    pub char: usize,
    /// Whether the blanks before the position are dropped.
    pub ignore_blanks: bool,
}

/// One key of a `-k` definition.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Key {
    /// The first position of the key.
    pub from: KeyPosition,
    /// The last position of the key, inclusive, or `None` to the end of the line.
    pub to: Option<KeyPosition>,
    /// The order the selection is compared in.
    pub order: Order,
    /// `-d` of this key: keep the alphanumeric bytes and the blanks.
    pub dictionary: bool,
    /// `-f` of this key: fold the lower letters onto the upper letters.
    pub ignore_case: bool,
    /// `-i` of this key: keep the printing ASCII bytes.
    pub ignore_nonprinting: bool,
    /// `-r` of this key: invert every bit of the part, which reverses the order.
    pub reverse: bool,
}

impl Key {
    /// `options` returns the options of this one key, for a call of [`append_key`], or
    /// `None` when [`Key::order`] is [`Order::Version`], which has no key.
    ///
    /// The blanks before the start of the key are already gone: they are dropped while
    /// the start is resolved, so the selection never carries blanks to drop again.
    ///
    /// `run` holds the locale and the salt of `-R` that every key of the run reads. The
    /// salt reaches only the order of `-R`, and the collation of the locale only the
    /// order of [`Order::Bytes`] without a filter of its own.
    pub fn options(&self, run: &Run) -> Option<Options> {
        Some(Options {
            compare: self.order.compare()?,
            ignore_leading_blanks: false,
            dictionary: self.dictionary,
            ignore_case: self.ignore_case,
            ignore_nonprinting: self.ignore_nonprinting,
            reverse: self.reverse,
            locale: run.locale.clone(),
            random_salt: run.random_salt,
        })
    }

    /// `selection_of` cuts the selection out of the line of `fields`. The walk of
    /// `fields` is shared by the keys of one line, so that a list of keys in field order
    /// reads the line once.
    pub fn selection_of<'a>(&self, fields: &mut Fields<'a>) -> &'a [u8] {
        let range = self.selection_range_of(fields);
        &fields.line[range]
    }

    /// `selection_range_of` returns where in the line of `fields` this key reads. It is
    /// [`Key::selection_of`] as byte positions, for a caller that marks the part of the
    /// line it reads and needs the place inside the whole line, not the bytes.
    pub fn selection_range_of(&self, fields: &mut Fields<'_>) -> Range<usize> {
        let line = fields.line;
        let from = match resolve(fields, &self.from) {
            Resolved::TooHigh => return line.len()..line.len(),
            Resolved::Start(index) => index,
            // The start of a key never has the character position zero, which
            // `parse_key` already refuses.
            Resolved::TooLow | Resolved::End(_) => return 0..0,
        };
        let mut range = match self.to.as_ref().map(|to| resolve(fields, to)) {
            Some(Resolved::Start(index)) => from..index + 1,
            Some(Resolved::End(index)) => from..index,
            None | Some(Resolved::TooHigh) => from..line.len(),
            Some(Resolved::TooLow) => 0..0,
        };
        if range.end < range.start {
            range.end = range.start;
        }
        range
    }
}

/// The options of the whole command, the ones a key without option letters takes over.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Global {
    /// The order of the whole command, from `-n`, `-h`, `-M`, `-g`, `-V` or `-R`.
    pub order: Order,
    /// `-b` of the command.
    pub ignore_leading_blanks: bool,
    /// `-d` of the command.
    pub dictionary: bool,
    /// `-f` of the command.
    pub ignore_case: bool,
    /// `-i` of the command.
    pub ignore_nonprinting: bool,
    /// `-r` of the command.
    pub reverse: bool,
}

impl Global {
    /// `options` returns the whole-line options of the command, for a sort with no `-k`
    /// at all, which compares the whole line. The error is the message of uutils for
    /// options that exclude each other, or [`Error::UnbuiltOrder`] for the one order no
    /// key can hold. `run` holds the locale and the salt of `-R` of the run.
    pub fn options(&self, run: &Run) -> Result<Options, Error> {
        let flags = ModeFlags::from_order(self.order);
        if ordering_incompatible(&flags, self.dictionary, self.ignore_nonprinting) {
            return Err(Error::Invalid(incompatible_message(
                &flags,
                self.dictionary,
                self.ignore_case,
                self.ignore_nonprinting,
            )));
        }
        let compare = self
            .order
            .compare()
            .ok_or(Error::UnbuiltOrder(self.order))?;
        Ok(Options {
            compare,
            ignore_leading_blanks: self.ignore_leading_blanks,
            dictionary: self.dictionary,
            ignore_case: self.ignore_case,
            ignore_nonprinting: self.ignore_nonprinting,
            reverse: self.reverse,
            locale: run.locale.clone(),
            random_salt: run.random_salt,
        })
    }
}

/// A wrong key definition, or a key whose order no key can hold.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Error {
    /// The definition is wrong. The text is the message of uutils, without the `sort: `
    /// prefix that the program of uutils puts before it.
    Invalid(String),
    /// The key names [`Order::Version`], whose order is not transitive and has no key.
    UnbuiltOrder(Order),
}

impl Error {
    /// `message` returns the text of the error.
    pub fn message(&self) -> &str {
        match self {
            Self::Invalid(message) => message,
            Self::UnbuiltOrder(order) => match order {
                Order::Version => "the module cannot build a key of order 'V'",
                Order::Bytes
                | Order::Numeric
                | Order::HumanNumeric
                | Order::Month
                | Order::GeneralNumeric
                | Order::Random => "the module cannot build this key",
            },
        }
    }
}

impl core::fmt::Display for Error {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter.write_str(self.message())
    }
}

impl std::error::Error for Error {}

/// `parse_key` parses one `-k` definition, `F[.C][OPTS][,F[.C][OPTS]]`, with the options
/// of the whole command in `global`.
///
/// The definition is looked at as a whole first: if it holds any option letter at all,
/// the key starts from empty settings, so it takes over none of `global`. Without a
/// letter it starts from `global`.
pub fn parse_key(definition: &str, global: &Global) -> Result<Key, Error> {
    let bytes = definition.as_bytes();
    let has_options = bytes.iter().any(|&byte| is_ordering_option_char(byte));
    let mut flags = if has_options {
        ModeFlags::default()
    } else {
        ModeFlags::from_order(global.order)
    };
    let mut settings = if has_options {
        KeySettings::default()
    } else {
        KeySettings {
            dictionary: global.dictionary,
            ignore_case: global.ignore_case,
            ignore_nonprinting: global.ignore_nonprinting,
            reverse: global.reverse,
        }
    };
    let mut from_ignore_blanks = !has_options && global.ignore_leading_blanks;
    let mut to_ignore_blanks = from_ignore_blanks;

    let (from_field, rest) = parse_count(bytes, "invalid number at field start")?;
    if from_field == 0 {
        return Err(bad_field_spec("field number is zero", bytes));
    }
    let mut from_char = 1;
    let mut rest = rest;
    if let Some(stripped) = rest.strip_prefix(b".") {
        let (char_index, after) = parse_count(stripped, "invalid number after '.'")?;
        if char_index == 0 {
            return Err(bad_field_spec("character offset is zero", bytes));
        }
        from_char = char_index;
        rest = after;
    }

    let (rest_after_options, ignore_blanks) = scan_options(rest, &mut flags, &mut settings);
    if ignore_blanks {
        from_ignore_blanks = true;
    }

    let mut to = None;
    if let Some(after_comma) = rest_after_options.strip_prefix(b",") {
        let (to_field, mut rest) = parse_count(after_comma, "invalid number after ','")?;
        if to_field == 0 {
            return Err(bad_field_spec("field number is zero", bytes));
        }
        let mut to_char = 0;
        if let Some(stripped) = rest.strip_prefix(b".") {
            let (char_index, after) = parse_count(stripped, "invalid number after '.'")?;
            to_char = char_index;
            rest = after;
        }
        let (rest, ignore_blanks_end) = scan_options(rest, &mut flags, &mut settings);
        if ignore_blanks_end {
            to_ignore_blanks = true;
        }
        if !rest.is_empty() {
            return Err(bad_field_spec("stray character in field spec", bytes));
        }
        to = Some(KeyPosition {
            field: to_field,
            char: to_char,
            ignore_blanks: to_ignore_blanks,
        });
    } else if !rest_after_options.is_empty() {
        return Err(bad_field_spec("stray character in field spec", bytes));
    }

    if ordering_incompatible(&flags, settings.dictionary, settings.ignore_nonprinting) {
        return Err(Error::Invalid(incompatible_message(
            &flags,
            settings.dictionary,
            settings.ignore_case,
            settings.ignore_nonprinting,
        )));
    }

    Ok(Key {
        from: KeyPosition {
            field: from_field,
            char: from_char,
            ignore_blanks: from_ignore_blanks,
        },
        to,
        order: flags.to_order(),
        dictionary: settings.dictionary,
        ignore_case: settings.ignore_case,
        ignore_nonprinting: settings.ignore_nonprinting,
        reverse: settings.reverse,
    })
}

/// `parse_keys` parses a `-k` list in order, with the options of the whole command in
/// `global`. The error is that of the first wrong definition.
pub fn parse_keys(definitions: &[&str], global: &Global) -> Result<Vec<Key>, Error> {
    definitions
        .iter()
        .map(|definition| parse_key(definition, global))
        .collect()
}

/// `append_keys` appends the joined key of `line` to `key`: for every key of `keys` in
/// order, [`append_key`] of the selection of that key with the options of that key.
///
/// `separator` is the byte of `-t`, or `None` for the blank splitting of no `-t`. `run`
/// holds the locale and the salt of `-R` that every key of the run reads. The caller adds
/// the last resort of the whole line, `-s`, `-u` and a global `-r`, as the module doc
/// states. A program that reads every line more than once keeps the [`Options`] of the
/// keys and walks the line itself, as the module doc tells.
pub fn append_keys(
    keys: &[Key],
    line: &[u8],
    separator: Option<u8>,
    run: &Run,
    key: &mut Vec<u8>,
) -> Result<(), Error> {
    let mut fields = Fields::new(line, separator);
    for part in keys {
        let options = part.options(run).ok_or(Error::UnbuiltOrder(part.order))?;
        append_key(&options, part.selection_of(&mut fields), key);
    }
    Ok(())
}

/// `parse_separator` returns the byte that `-t` names, and its error is the message of
/// uutils for a `-t` argument of the wrong length.
///
/// The argument is the bytes of the command line argument, which never holds the zero
/// byte itself: uutils reads the two characters `\0` as the zero byte, and this function
/// does the same. A separator that is a blank, a comma or any other single byte is
/// passed as that byte.
pub fn parse_separator(argument: &[u8]) -> Result<u8, Error> {
    if argument == br"\0" {
        return Ok(0);
    }
    if core::str::from_utf8(argument).is_err() {
        return Err(Error::Invalid(format!(
            "separator is not valid unicode: {}",
            quoted(argument)
        )));
    }
    let &[byte] = argument else {
        return Err(Error::Invalid(format!(
            "separator must be exactly one character long: {}",
            quoted(argument)
        )));
    };
    Ok(byte)
}

/// One position of the old `+POS1 [-POS2]` form: the field, the character position behind
/// a `.`, and the option letters behind it.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LegacyPosition {
    /// The field number, from zero.
    pub field: usize,
    /// The position in the field, from zero, or zero for the end of the field.
    pub char: usize,
    /// The characters behind the position, which uutils pastes into the key definition.
    pub options: String,
}

/// `legacy_keys_allowed` says whether uutils reads the old `+POS1 [-POS2]` form at all.
///
/// uutils reads it unless `_POSIX2_VERSION` names a version in `200112..200809`, which
/// are the traditional years of POSIX 1003.1-2001 up to the modern ones of 1003.1-2008.
/// An unset or unparsable variable allows the form.
pub fn legacy_keys_allowed() -> bool {
    const TRADITIONAL: usize = 200_112;
    const MODERN: usize = 200_809;
    let version = std::env::var("_POSIX2_VERSION")
        .ok()
        .and_then(|value| value.parse::<usize>().ok());
    !matches!(version, Some(value) if (TRADITIONAL..MODERN).contains(&value))
}

/// `legacy_position` parses `POS1` of `+POS1`, or `POS2` of `-POS2`. `None` means that
/// uutils does not read the argument this way, because it leads with no digit, or because
/// a `.` is followed by no digit. A digit run that does not fit into `usize` becomes
/// `usize::MAX`, and everything behind the digits becomes [`LegacyPosition::options`].
pub fn legacy_position(spec: &str) -> Option<LegacyPosition> {
    let bytes = spec.as_bytes();
    let digits = digit_run(bytes);
    if digits == 0 {
        return None;
    }
    let field = count_of(&bytes[..digits])?;
    let mut char_pos = 0;
    let mut behind_digits = digits;
    if bytes[digits..].first() == Some(&b'.') {
        let after = &bytes[digits + 1..];
        let char_digits = digit_run(after);
        if char_digits == 0 {
            return None;
        }
        char_pos = count_of(&after[..char_digits])?;
        behind_digits = digits + 1 + char_digits;
    }
    Some(LegacyPosition {
        field,
        char: char_pos,
        options: spec[behind_digits..].to_string(),
    })
}

/// `legacy_key_definition` returns the `-k` definition that uutils builds from the
/// argument pair `from` and `to`, or `None` when uutils does not read the pair this way.
///
/// uutils reads the pair while it walks the arguments before it parses any option:
///
/// - `from` must start with `+` and then a digit, as `legacy_position` reads it.
/// - `to`, when given, must be the argument right after `from`, must start with `-`, and
///   must have a digit behind the `-`. When it does not, uutils leaves both arguments
///   alone, and the answer is `None`.
/// - Everything from the first `--` on is a file name, so no pair is read there.
/// - [`legacy_keys_allowed`] must hold, or no pair is read at all.
///
/// The pair `+1 -1.18446744073709551615R` is read: the character count does not fit into
/// `usize` and becomes `usize::MAX`, and the `R` behind the digits is an option letter,
/// so the answer is `2,2.18446744073709551615R`, a key of the order of `-R`.
pub fn legacy_key_definition(from: &str, to: Option<&str>) -> Option<String> {
    let from_spec = from.strip_prefix('+')?;
    let from = legacy_position(from_spec)?;
    let to_part = match to {
        None => None,
        Some(argument) => {
            let after_dash = argument.strip_prefix('-')?;
            if !after_dash.starts_with(|first: char| first.is_ascii_digit()) {
                return None;
            }
            Some(legacy_position(after_dash)?)
        }
    };
    Some(key_definition(&from, to_part.as_ref()))
}

/// `RewrittenKey` names one pair of the old `+POS1 [-POS2]` form that
/// [`rewrite_legacy_arguments`] replaced by a `-k` argument: where that `-k` stands
/// among the arguments the option parser is handed, and the two positions the pair was
/// read as.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RewrittenKey {
    /// The place of the `-k` the walk wrote among the rewritten arguments.
    pub argument: usize,
    /// The start of the pair.
    pub from: LegacyPosition,
    /// The end of the pair, or None where the command named none.
    pub to: Option<LegacyPosition>,
}

/// `rewrite_legacy_arguments` returns `arguments` with every old `+POS1 [-POS2]` pair
/// replaced by the one argument that [`legacy_key_definition`] builds: the letter `-k` with
/// the definition of the pair pasted behind the letter, which is how uutils hands the pair to
/// the option parser. The option parser reads the word behind an option that takes a value as
/// the value of the option, so a pair that stands behind such an option has to be one word: two
/// words would hand the name `-k` to the option and leave the definition to be read as an
/// operand. The second part of the answer holds one entry per pair the walk rewrote, so a
/// caller that names the pairs needs no walk of its own.
///
/// The walk is the one uutils makes over its arguments:
///
/// - Everything from the first `--` on is a file name, and no pair is read there.
/// - An argument is the start of a pair when [`legacy_position`] reads its text behind
///   the `+`. The argument right behind it is the end of the pair when it starts with `-`
///   and a digit that [`legacy_position`] reads; that argument is taken too. An argument
///   behind the start that is no readable end stays an argument, and the start alone
///   names the key.
/// - [`legacy_keys_allowed`] must hold, or no pair is read at all and every argument
///   stays as it was.
///
/// An argument that is no UTF-8 text is read as its lossy text, as uutils reads it.
pub fn rewrite_legacy_arguments<I>(arguments: I) -> (Vec<OsString>, Vec<RewrittenKey>)
where
    I: IntoIterator<Item = OsString>,
{
    if !legacy_keys_allowed() {
        return (arguments.into_iter().collect(), Vec::new());
    }
    let mut processed = Vec::new();
    let mut rewritten = Vec::new();
    let mut rest = arguments.into_iter().peekable();
    while let Some(argument) = rest.next() {
        if argument == "--" {
            processed.push(argument);
            processed.extend(rest);
            break;
        }
        let text = argument.to_string_lossy();
        let Some(spec) = text.strip_prefix('+') else {
            processed.push(argument);
            continue;
        };
        let Some(from) = legacy_position(spec) else {
            processed.push(argument);
            continue;
        };
        // Only an argument that leads with `-` and a digit can be the end of the pair. An
        // argument that is no readable position stays an argument of its own, as uutils
        // leaves it, and the start alone names a key of no end.
        let behind = rest
            .peek()
            .map(|next| next.to_string_lossy().into_owned())
            .filter(|next| {
                next.strip_prefix('-')
                    .is_some_and(|after| after.starts_with(|first: char| first.is_ascii_digit()))
            });
        let to = match behind.as_deref().and_then(|next| next.strip_prefix('-')) {
            Some(after_dash) => match legacy_position(after_dash) {
                Some(to) => {
                    rest.next();
                    Some(to)
                }
                None => {
                    processed.push(argument);
                    if let Some(end) = rest.next() {
                        processed.push(end);
                    }
                    continue;
                }
            },
            None => None,
        };
        let definition = key_definition(&from, to.as_ref());
        rewritten.push(RewrittenKey {
            argument: processed.len(),
            from,
            to,
        });
        processed.push(OsString::from(format!("-k{definition}")));
    }
    (processed, rewritten)
}

/// `key_definition` builds the definition of a parsed pair, as `legacy_key_to_k` does.
fn key_definition(from: &LegacyPosition, to: Option<&LegacyPosition>) -> String {
    let mut definition = (from.field.saturating_add(1)).to_string();

    if from.char != 0 {
        definition.push('.');
        definition.push_str(&(from.char.saturating_add(1)).to_string());
    }
    definition.push_str(&from.options);
    if let Some(to) = to {
        definition.push(',');
        // A zero end character keeps the field number, because it names the end of that
        // field. Zero itself is no field, so the number is clamped to one.
        let end_field = if to.char == 0 {
            to.field.max(1)
        } else {
            to.field.saturating_add(1)
        };
        definition.push_str(&end_field.to_string());
        if to.char != 0 {
            definition.push('.');
            definition.push_str(&to.char.to_string());
        }
        definition.push_str(&to.options);
    }
    definition
}

/// `ModeFlags` holds the mode flags of the letters that choose an order, of one key or
/// of a whole command line.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ModeFlags {
    /// `-n`: the order of whole and decimal numbers.
    pub numeric: bool,
    /// `-g`: the order of a number read with any precision.
    pub general_numeric: bool,
    /// `-h`: the order of a number with a suffix such as `2K`.
    pub human_numeric: bool,
    /// `-M`: the order of a month name.
    pub month: bool,
    /// `-V`: the order of version numbers inside text.
    pub version: bool,
    /// `-R`: the order of the groups a salt draws.
    pub random: bool,
}

impl ModeFlags {
    /// `from_order` sets the one flag of `order`, as `ModeFlags::from_mode` does.
    #[must_use]
    pub fn from_order(order: Order) -> Self {
        let mut flags = Self::default();
        match order {
            Order::Numeric => flags.numeric = true,
            Order::GeneralNumeric => flags.general_numeric = true,
            Order::HumanNumeric => flags.human_numeric = true,
            Order::Month => flags.month = true,
            Order::Version => flags.version = true,
            Order::Random => flags.random = true,
            Order::Bytes => {}
        }
        flags
    }

    /// `to_order` takes the first flag set, in the order of `to_mode`.
    #[must_use]
    pub const fn to_order(self) -> Order {
        if self.numeric {
            Order::Numeric
        } else if self.general_numeric {
            Order::GeneralNumeric
        } else if self.human_numeric {
            Order::HumanNumeric
        } else if self.month {
            Order::Month
        } else if self.random {
            Order::Random
        } else if self.version {
            Order::Version
        } else {
            Order::Bytes
        }
    }

    /// `count_modes` counts the flags that name a number or a month.
    #[must_use]
    pub fn count_modes(self) -> usize {
        usize::from(self.numeric)
            + usize::from(self.general_numeric)
            + usize::from(self.human_numeric)
            + usize::from(self.month)
    }
}

/// The byte filters of one key.
#[derive(Clone, Copy, Debug, Default)]
struct KeySettings {
    dictionary: bool,
    ignore_case: bool,
    ignore_nonprinting: bool,
    reverse: bool,
}

/// `ordering_incompatible` says whether the options of one key exclude each other: two
/// of `-n`, `-g`, `-h` and `-M`, or one of them beside `-V`, `-R`, `-d` or `-i`.
#[must_use]
pub fn ordering_incompatible(
    flags: &ModeFlags,
    dictionary: bool,
    ignore_nonprinting: bool,
) -> bool {
    let modes = flags.count_modes();
    if modes > 1 {
        return true;
    }
    modes == 1 && (flags.version || flags.random || dictionary || ignore_nonprinting)
}

/// `incompatible_message` returns the message of uutils for options that exclude each
/// other, which names the options in the order of `ordering_opts_string`.
#[must_use]
pub fn incompatible_message(
    flags: &ModeFlags,
    dictionary: bool,
    ignore_case: bool,
    ignore_nonprinting: bool,
) -> String {
    let mut options = String::new();
    if dictionary {
        options.push('d');
    }
    if ignore_case {
        options.push('f');
    }
    if flags.general_numeric {
        options.push('g');
    }
    if flags.human_numeric {
        options.push('h');
    }
    if !dictionary && ignore_nonprinting {
        options.push('i');
    }
    if flags.month {
        options.push('M');
    }
    if flags.numeric {
        options.push('n');
    }
    if flags.random {
        options.push('R');
    }
    if flags.version {
        options.push('V');
    }
    format!("options '-{options}' are incompatible")
}

/// `is_ordering_option_char` says whether `byte` is an option letter that a key takes.
fn is_ordering_option_char(byte: u8) -> bool {
    matches!(
        byte,
        b'b' | b'd' | b'f' | b'g' | b'h' | b'i' | b'M' | b'n' | b'R' | b'r' | b'V'
    )
}

/// `scan_options` reads the option letters at the front of `input` into `flags` and
/// `settings` and returns the rest, with whether a `b` appeared.
fn scan_options<'a>(
    input: &'a [u8],
    flags: &mut ModeFlags,
    settings: &mut KeySettings,
) -> (&'a [u8], bool) {
    let mut ignore_blanks = false;
    let mut index = 0;
    while let Some(&byte) = input.get(index) {
        match byte {
            b'b' => ignore_blanks = true,
            b'd' => {
                settings.dictionary = true;
                settings.ignore_nonprinting = false;
            }
            b'f' => settings.ignore_case = true,
            b'g' => flags.general_numeric = true,
            b'h' => flags.human_numeric = true,
            b'i' => {
                if !settings.dictionary {
                    settings.ignore_nonprinting = true;
                }
            }
            b'M' => flags.month = true,
            b'n' => flags.numeric = true,
            b'R' => flags.random = true,
            b'r' => settings.reverse = true,
            b'V' => flags.version = true,
            _ => break,
        }
        index += 1;
    }
    (&input[index..], ignore_blanks)
}

/// `parse_count` reads the digit run at the front of `input`, and returns its value and
/// the rest. A run that does not fit into `usize` becomes `usize::MAX`. `name` is the
/// message of uutils for a count at this place.
fn parse_count<'a>(input: &'a [u8], name: &str) -> Result<(usize, &'a [u8]), Error> {
    let digits = digit_run(input);
    if digits == 0 {
        return Err(invalid_count(name, input));
    }
    let value = count_of(&input[..digits]).ok_or_else(|| invalid_count(name, input))?;
    Ok((value, &input[digits..]))
}

/// `digit_run` returns how many bytes of `input` are ASCII digits.
fn digit_run(input: &[u8]) -> usize {
    input
        .iter()
        .position(|&byte| !byte.is_ascii_digit())
        .unwrap_or(input.len())
}

/// `count_of` reads a run of ASCII digits as a number, saturating at `usize::MAX`.
fn count_of(digits: &[u8]) -> Option<usize> {
    let mut value: usize = 0;
    for &byte in digits {
        if !byte.is_ascii_digit() {
            return None;
        }
        value = value
            .saturating_mul(10)
            .saturating_add(usize::from(byte - b'0'));
    }
    Some(value)
}

/// `invalid_count` returns the message of uutils for a count that is missing or wrong.
fn invalid_count(name: &str, input: &[u8]) -> Error {
    Error::Invalid(format!(
        "{name}: invalid count at start of {}",
        quoted(input)
    ))
}

/// `bad_field_spec` returns the message of uutils for a wrong definition of a whole key.
fn bad_field_spec(name: &str, definition: &[u8]) -> Error {
    Error::Invalid(format!(
        "{name}: invalid field specification {}",
        quoted(definition)
    ))
}

/// The answer of uutils for one position of a key.
enum Resolved {
    /// The index of the first byte of the position.
    Start(usize),
    /// The index behind the last byte of the position, for the character zero.
    End(usize),
    /// The position would be before the first byte of the line.
    TooLow,
    /// The position would be after the last byte of the line.
    TooHigh,
}

/// `resolve` looks one position up in the line of `fields`.
fn resolve(fields: &mut Fields<'_>, position: &KeyPosition) -> Resolved {
    let Some(range) = fields.range(position.field) else {
        return Resolved::TooHigh;
    };
    let line = fields.line;
    if position.char == 0 {
        if range.end == 0 {
            Resolved::TooLow
        } else {
            Resolved::End(range.end)
        }
    } else {
        let mut index = range.start;
        if position.ignore_blanks {
            index += line[index..]
                .iter()
                .position(|&byte| !byte.is_ascii_whitespace())
                .unwrap_or(line.len() - index);
        }
        index += (position.char - 1).min(line.len() - index);
        if index >= line.len() {
            Resolved::TooHigh
        } else {
            Resolved::Start(index)
        }
    }
}

/// `Fields` walks the fields of one line from the front, with no allocation. The walk
/// only goes on: a smaller field number starts it again, which a key that ends before it
/// starts needs.
///
/// A caller that reads one line once uses [`append_keys`]. A caller that reads a line for
/// every key it has keeps the walk here and takes each key further along it with
/// [`Key::selection_of`].
pub struct Fields<'a> {
    line: &'a [u8],
    separator: Option<u8>,
    /// The field number of `start..end`, zero before the first field.
    walked: usize,
    start: usize,
    end: usize,
    /// Where the walk looks for the boundary behind the field it has.
    scan: usize,
    /// Whether the field `walked + 1` can still exist.
    more: bool,
}

impl<'a> Fields<'a> {
    /// `new` returns a walk before the first field of `line`, cut into fields by
    /// `separator`, the byte of `-t` or `None` for the blank splitting of no `-t`. Without
    /// a separator the empty line has one empty field. With one it has none, because a
    /// separator at the end of the line ends the last field instead of opening a new one.
    pub fn new(line: &'a [u8], separator: Option<u8>) -> Self {
        Self {
            line,
            separator,
            walked: 0,
            start: 0,
            end: 0,
            scan: 0,
            more: separator.is_none() || !line.is_empty(),
        }
    }

    /// `restart` puts the walk back before the first field.
    fn restart(&mut self) {
        self.walked = 0;
        self.start = 0;
        self.end = 0;
        self.scan = 0;
        self.more = self.separator.is_none() || !self.line.is_empty();
    }

    /// `range` returns the bytes of field `number`, counting from one, or `None` when the
    /// line has fewer fields.
    fn range(&mut self, number: usize) -> Option<Range<usize>> {
        if number == 0 {
            return None;
        }
        if number < self.walked {
            self.restart();
        }
        while self.walked < number {
            if !self.more || !self.step() {
                return None;
            }
        }
        Some(self.start..self.end)
    }

    /// `step` walks the field behind the one the walk has, and says whether it exists. It
    /// changes nothing when no such field exists.
    fn step(&mut self) -> bool {
        let start = self.scan;
        match self.separator {
            Some(separator) => match self.line[start..]
                .iter()
                .position(|&byte| byte == separator)
            {
                Some(offset) => {
                    let end = start + offset;
                    self.walked += 1;
                    self.start = start;
                    self.end = end;
                    self.scan = end + 1;
                    true
                }
                None => {
                    self.more = false;
                    // The last part is a field only when it holds a byte, which the line
                    // that ends in a separator does not have.
                    if start < self.line.len() {
                        self.walked += 1;
                        self.start = start;
                        self.end = self.line.len();
                        true
                    } else {
                        false
                    }
                }
            },
            None => {
                // The blanks before a field belong to it, and the field ends at the first
                // blank that follows a byte that is not a blank.
                let mut index = start;
                while index < self.line.len() && self.line[index].is_ascii_whitespace() {
                    index += 1;
                }
                let end = self.line[index..]
                    .iter()
                    .position(|&byte| byte.is_ascii_whitespace())
                    .map_or(self.line.len(), |offset| index + offset);
                self.walked += 1;
                self.start = start;
                self.end = end;
                if end == self.line.len() {
                    self.more = false;
                } else {
                    self.scan = end;
                }
                true
            }
        }
    }
}
