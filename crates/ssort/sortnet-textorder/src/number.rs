//! The number and month orders of a whole line.
//!
//! The parser mirrors `NumInfo::parse`, `numeric_str_cmp` and `human_numeric_str_cmp`
//! of `numeric_str_cmp.rs` of uutils commit 28b6856d, MIT licence: the byte between the
//! whole part and the fraction and the byte that groups the thousands come from the
//! locale, and in the C locale the first is a `.`, the second is absent, and the month
//! names are the English abbreviations.

use crate::locale::NumberFormat;
use crate::months::MonthNames;
use crate::trim_blanks;
use std::cmp::Ordering;
use std::ops::Range;

/// `append_number_key` appends the key of the leading number of `line`. With `human`,
/// it weighs a trailing unit letter before the number, as `-h` does. `numbers` names the
/// two bytes a number of the locale is written with.
pub(crate) fn append_number_key(
    line: &[u8],
    key: &mut Vec<u8>,
    human: bool,
    numbers: &NumberFormat,
) {
    let parsed = parse_number(line, human, numbers.decimal_point, numbers.thousands);
    let Some(digits) = parsed.digits else {
        // Zero and a line that is no number are one value, as they are for the reference.
        key.push(0x80);
        return;
    };
    let digits = &line[digits];
    key.push(if parsed.negative { 0x00 } else { 0xFF });
    let magnitude = key.len();
    if human {
        key.push(unit_value(digits.last().copied()));
    }
    append_exponent(parsed.exponent, key);
    append_significant_digits(digits.iter(), key);
    key.push(0x00);
    if parsed.negative {
        // The sign byte keeps negatives below zero and positives, and the
        // inverted magnitude brings the bigger numbers first.
        for byte in &mut key[magnitude..] {
            *byte = !*byte;
        }
    }
}

/// The parse of the leading number, as `NumInfo::parse` of the reference answers it.
/// `digits` is the range of digits uutils passes to `numeric_str_cmp`, which begins at
/// the first non-zero digit; `None` stands for zero and for a line that is no number,
/// which uutils treats as equal to zero. `range` is the part of the line the reference
/// says it read: the digits, or an empty range at the byte behind the last zero when the
/// line holds zeros only, and `0..0` when it holds no digit at all.
struct ParsedNumber {
    negative: bool,
    exponent: i64,
    digits: Option<Range<usize>>,
    range: Range<usize>,
}

/// `parse_number` walks the line as `NumInfo::parse` does: the blanks and one minus sign
/// in front, then the digits around one decimal point, `decimal_point`, with the
/// thousands separator `thousands` skipped. `accept_si_units` lets a unit letter end the
/// number, as `-h` does.
fn parse_number(
    line: &[u8],
    accept_si_units: bool,
    decimal_point: u8,
    thousands: Option<u8>,
) -> ParsedNumber {
    let mut exponent = -1i64;
    let mut had_decimal_point = false;
    let mut had_digit = false;
    let mut start: Option<usize> = None;
    let mut negative = false;
    let mut first_char = true;
    for (index, &byte) in line.iter().enumerate() {
        if first_char && byte.is_ascii_whitespace() {
            continue;
        }
        if first_char && byte == b'-' {
            negative = true;
            first_char = false;
            continue;
        }
        first_char = false;
        if Some(byte) == thousands {
            continue;
        }
        let digit = byte.is_ascii_digit();
        if byte == decimal_point {
            if had_decimal_point {
                return end_of_number(
                    start,
                    had_digit,
                    negative,
                    exponent,
                    line,
                    index,
                    accept_si_units,
                );
            }
            had_decimal_point = true;
            continue;
        }
        if !digit {
            return end_of_number(
                start,
                had_digit,
                negative,
                exponent,
                line,
                index,
                accept_si_units,
            );
        }
        had_digit = true;
        if start.is_none() && byte == b'0' {
            if had_decimal_point {
                exponent -= 1;
                continue;
            }
            continue;
        }
        if !had_decimal_point {
            exponent += 1;
        }
        if start.is_none() {
            start = Some(index);
        }
    }
    end_of_number(
        start,
        had_digit,
        negative,
        exponent,
        line,
        line.len(),
        accept_si_units,
    )
}

/// `end_of_number` ends a parse at `index`. The range ends behind a trailing unit
/// letter, as the uutils parse does, and a number with no non-zero digit is zero.
fn end_of_number(
    start: Option<usize>,
    had_digit: bool,
    negative: bool,
    exponent: i64,
    line: &[u8],
    index: usize,
    accept_si_units: bool,
) -> ParsedNumber {
    let end = if accept_si_units && line.get(index).is_some_and(|&byte| is_si_unit(byte)) {
        index + 1
    } else {
        index
    };
    match start {
        Some(start) => ParsedNumber {
            negative,
            exponent,
            digits: Some(start..end),
            range: start..end,
        },
        None => ParsedNumber {
            negative: false,
            exponent: 0,
            digits: None,
            // A run of zeros ends at the byte that stopped it, and a line without any
            // digit at 0, which is where the marking of the reference then looks.
            range: if had_digit { index..index } else { 0..0 },
        },
    }
}

/// `marked_range` returns the part of `line` that the `--debug` marking of the reference
/// underlines for the number it reads: the digits, with the sign, the leading zeros and
/// the decimal point in front of them, and the unit letter behind them for `-h`. A line
/// that is no number underlines nothing, at its very first byte.
///
/// The thousands separator is absent here whatever the locale names, because the
/// marking of the reference asks for none: a separator then ends the number where it
/// stands, and the underline stops there too.
pub(crate) fn marked_range(line: &[u8], human: bool, decimal_point: u8) -> Range<usize> {
    let parsed = parse_number(line, human, decimal_point, None);
    let mut range = parsed.range;
    if range == (0..0) {
        // A line with no digit parses to `0..0`, and the no-match marker of the
        // reference stays at the byte the selection began at: its scan for the first
        // non-blank runs over the already-collapsed empty range, which names none.
        return range;
    }
    // A unit letter that the parse stopped in front of belongs to the number.
    if human && line.get(range.end).is_some_and(|&byte| is_si_unit(byte)) {
        range.end += 1;
    }
    while line[..range.start]
        .last()
        .is_some_and(|&byte| matches!(byte, b'-' | b'0' | b'.'))
    {
        range.start -= 1;
    }
    range
}

/// `is_si_unit` says whether `byte` names a unit behind a number of `-h`.
fn is_si_unit(byte: u8) -> bool {
    unit_value(Some(byte)) != 0
}

/// `whole_line_weight` returns the value the whole line has for the reference before the
/// number of the line is read: the `f64` that the whole text of the line parses to, which the
/// reference keeps beside every line of a run whose mode is `-n`. `None` stands for the lines
/// the reference does not weigh this way: a line that holds a letter of the ASCII alphabet,
/// one whose bytes are no valid UTF-8, and one that begins with a `+` behind its blanks. The
/// parse is the one of the C language, so a `.` divides the whole part from the fraction
/// whatever the locale of the run names, and the blanks about the number are no part of it.
fn whole_line_weight(line: &[u8]) -> Option<f64> {
    if line.iter().any(u8::is_ascii_alphabetic) {
        return None;
    }
    let text = std::str::from_utf8(line).ok()?;
    if text
        .trim_start_matches(|byte: char| byte.is_ascii_whitespace())
        .starts_with('+')
    {
        return None;
    }
    text.parse::<f64>().ok()
}

/// `compare_whole_line_weights` returns the order that the weights of two whole lines give
/// them, or None when those weights answer nothing for the pair. The reference asks this
/// before it reads the number of either line, for every pair of a run whose mode is `-n`, and
/// keeps the answer of a pair of two weighed lines: neither key of `-k`, the number of the
/// line, nor the bytes of the line, is asked behind a weight that says one line before the
/// other. A weight of `Equal` decides nothing between two lines whose bytes differ, which the
/// reference says itself: it trusts `Equal` only of two lines that hold the very bytes.
pub fn compare_whole_line_weights(a: &[u8], b: &[u8]) -> Option<Ordering> {
    let (one, other) = (whole_line_weight(a)?, whole_line_weight(b)?);
    let found = one.partial_cmp(&other)?;
    (found != Ordering::Equal || a == b).then_some(found)
}

/// `month_mark` returns the count of bytes of the month name at the front of `line`,
/// which is what the `--debug` marking of `-M` underlines: a name of `names` when one
/// fits, else the three bytes of an English abbreviation, else nothing.
pub(crate) fn month_mark(line: &[u8], names: Option<&MonthNames>) -> usize {
    match names {
        Some(names) => names.longest_name(line),
        None => None,
    }
    .or_else(|| english_month(line).map(|(_, length)| length))
    .unwrap_or(0)
}

/// `append_exponent` appends the exponent as bytes whose order is the order of the
/// exponent, one byte for the usual range and nine bytes outside it.
pub(crate) fn append_exponent(exponent: i64, key: &mut Vec<u8>) {
    if exponent > 126 {
        key.push(0xFF);
        key.extend_from_slice(&((exponent - 127) as u64).to_be_bytes());
    } else if exponent < -127 {
        key.push(0x00);
        for byte in (exponent.unsigned_abs() - 127).to_be_bytes() {
            key.push(!byte);
        }
    } else {
        key.push((exponent + 128) as u8);
    }
}

/// `append_significant_digits` appends the ASCII digits of the range, which begin at
/// the first non-zero digit, without the zeros behind the last significant digit.
/// `numeric_str_cmp` ignores those zeros.
pub(crate) fn append_significant_digits<'a>(
    digits: impl Iterator<Item = &'a u8>,
    key: &mut Vec<u8>,
) {
    let base = key.len();
    let mut last_significant = base;
    for &byte in digits {
        if byte.is_ascii_digit() {
            key.push(byte);
            if byte != b'0' {
                last_significant = key.len();
            }
        }
    }
    key.truncate(last_significant);
}

/// `unit_value` returns the rank of a trailing unit letter, as `get_unit` of the uutils
/// source does: `01` for `K` or `k`, up to `0A` for `Q`, and `00` without a unit.
fn unit_value(byte: Option<u8>) -> u8 {
    match byte {
        Some(b'K') | Some(b'k') => 1,
        Some(b'M') => 2,
        Some(b'G') => 3,
        Some(b'T') => 4,
        Some(b'P') => 5,
        Some(b'E') => 6,
        Some(b'Z') => 7,
        Some(b'Y') => 8,
        Some(b'R') => 9,
        Some(b'Q') => 10,
        _ => 0,
    }
}

/// `month_value` returns the byte of the month named by the line after the blanks: `00`
/// for no month, `01` for January up to `0C` for December, as `month_parse` and the
/// `Month` enum of the uutils source do. With `names`, a line that starts with one of
/// the month names of the locale names that month too; the English abbreviations then
/// only decide a line no locale name fits.
pub(crate) fn month_value(line: &[u8], names: Option<&MonthNames>) -> u8 {
    let text = trim_blanks(line);
    match names.and_then(|names| names.month_of(text)) {
        Some(month) => month,
        None => english_month(text).map_or(0, |(month, _)| month),
    }
}

/// `english_month` returns the month that the three letters at the front of `line` name
/// and the three bytes they take, as the English abbreviations that `month_parse` falls
/// back to do. The case of the letters does not matter.
fn english_month(line: &[u8]) -> Option<(u8, usize)> {
    let name = line.get(..3).map(|first| {
        (
            first[0].to_ascii_uppercase(),
            first[1].to_ascii_uppercase(),
            first[2].to_ascii_uppercase(),
        )
    });
    let month = match name {
        Some((b'J', b'A', b'N')) => 1,
        Some((b'F', b'E', b'B')) => 2,
        Some((b'M', b'A', b'R')) => 3,
        Some((b'A', b'P', b'R')) => 4,
        Some((b'M', b'A', b'Y')) => 5,
        Some((b'J', b'U', b'N')) => 6,
        Some((b'J', b'U', b'L')) => 7,
        Some((b'A', b'U', b'G')) => 8,
        Some((b'S', b'E', b'P')) => 9,
        Some((b'O', b'C', b'T')) => 10,
        Some((b'N', b'O', b'V')) => 11,
        Some((b'D', b'E', b'C')) => 12,
        _ => return None,
    };
    Some((month, 3))
}
