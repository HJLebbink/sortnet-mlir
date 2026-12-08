//! The general numeric order of a whole line, the order of `-g`.
//!
//! The cut of the number mirrors `get_leading_gen`, and the read mirrors
//! `general_bd_parse` of `sort.rs` and `parse` of `num_parser.rs`, both of uutils
//! commit 28b6856d, MIT licence. The byte between the whole part and the fraction is
//! the one the locale of the run names, and the thousands separator is none, as in the
//! reference: `-g` asks only for the decimal separator of `LC_NUMERIC`.
//!
//! uutils compares values of any precision, wrapped in the five cases of
//! `GeneralBigDecimalParseResult`, and the key spells that order. A line that holds
//! no number is smallest, then `nan`, then `-inf`, then the numbers, then `inf`. The
//! class byte comes first. A number adds a sign byte, the exponent of its first
//! significant digit, its significant digits and the digit terminator `00`. For a
//! negative number every byte behind the sign byte is inverted, so the bigger
//! magnitude comes first while the sign byte keeps negatives below zero and positives.
//!
//! The value of a decimal number keeps every digit it spells, as `BigDecimal` of the
//! reference does: `0.1` and `0.1000000000000000000000000001` are apart. A hexadecimal
//! number is read with the two crates of the reference, at the precision they give it,
//! so it is rounded where the reference rounds: `0x1.0000000000000001` and `0x1` are
//! apart, and `0x1.` with 85 zeros and a `1` is one value with `0x1`. A decimal number
//! is read in place, and only a hexadecimal one costs the crates.

use std::iter::Chain;
use std::ops::Range;
use std::slice::Iter;

use bigdecimal::BigDecimal;
use num_bigint::{BigInt, BigUint};

use crate::number::{append_exponent, append_significant_digits};
use crate::trim_blanks;

/// The digits of a value, in the two runs the value has them in.
type DigitRuns<'a> = Chain<Iter<'a, u8>, Iter<'a, u8>>;

/// The empty second run of a value whose digits are all in one run.
const NO_DIGITS: &[u8] = &[];

/// The class bytes, in the order of the cases of `GeneralBigDecimalParseResult`.
const CLASS_NO_NUMBER: u8 = 0x00;
const CLASS_NAN: u8 = 0x01;
const CLASS_MINUS_INFINITY: u8 = 0x02;
const CLASS_NUMBER: u8 = 0x80;
const CLASS_INFINITY: u8 = 0xFF;

/// The sign bytes, the same three the numeric key of `-n` writes.
const SIGN_NEGATIVE: u8 = 0x00;
const SIGN_ZERO: u8 = 0x80;
const SIGN_POSITIVE: u8 = 0xFF;

/// The byte that ends the digits of a number, below every digit byte.
const DIGIT_END: u8 = 0x00;

/// The largest exponent value that is read exactly. Beyond it only the sign of the
/// exponent decides, because `construct_extended_big_decimal` then asks one question:
/// whether the scaled value still fits an `i32`, or whether the exponent still fits an
/// `i64`. The cap stands far above both, so the answer of either never changes.
const EXPONENT_CAP: i128 = 1 << 70;

/// `append_general_key` appends the key of the leading number of `line`, which `-g`
/// reads with any precision.
pub(crate) fn append_general_key(line: &[u8], key: &mut Vec<u8>, decimal_point: u8) {
    match read_number(line, decimal_point) {
        Value::NoNumber => key.push(CLASS_NO_NUMBER),
        Value::Nan => key.push(CLASS_NAN),
        Value::MinusInfinity => key.push(CLASS_MINUS_INFINITY),
        Value::Infinity => key.push(CLASS_INFINITY),
        Value::Number(number) => append_number_key(&number, key),
    }
}

/// `append_number_key` appends a finite value: the class byte, the sign, the exponent
/// of the first significant digit, the significant digits, and the digit terminator.
/// The bytes behind the sign byte are inverted for a negative value, which puts the
/// bigger magnitude first.
fn append_number_key(number: &Number, key: &mut Vec<u8>) {
    key.push(CLASS_NUMBER);
    let digits = number.digits.len();
    if number.leading_zeros == digits {
        key.push(SIGN_ZERO);
        key.push(DIGIT_END);
        return;
    }
    let exponent = (digits - number.leading_zeros) as i64 - number.scale - 1;
    key.push(if number.negative {
        SIGN_NEGATIVE
    } else {
        SIGN_POSITIVE
    });
    let magnitude = key.len();
    append_exponent(exponent, key);
    append_significant_digits(number.digits.iter().skip_while(|&&byte| byte == b'0'), key);
    key.push(DIGIT_END);
    if number.negative {
        for byte in &mut key[magnitude..] {
            *byte = !*byte;
        }
    }
}

/// The value `read_number` reads.
enum Value<'a> {
    /// A line that holds no number, which uutils puts below `-inf`.
    NoNumber,
    /// A `nan` spelling. Both spellings of it are one class.
    Nan,
    /// A `-inf` spelling, or a value that overflows to it.
    MinusInfinity,
    /// An `inf` spelling, or a value that overflows to it.
    Infinity,
    /// A finite value.
    Number(Number<'a>),
}

/// A finite value: its digits, with the point `scale` places behind the last digit, so
/// that the value is the digits read as an integer times 10 to the minus `scale`.
struct Number<'a> {
    negative: bool,
    digits: Digits<'a>,
    scale: i64,
    leading_zeros: usize,
}

/// The digits of a finite value, most significant first.
enum Digits<'a> {
    /// The digits of a decimal number, in the two runs of the line around the point.
    Decimal { int: &'a [u8], frac: &'a [u8] },
    /// The decimal digits of a hexadecimal number, as the two crates of the reference
    /// write them. A decimal number has its digits in the line already.
    Hexadecimal(Vec<u8>),
}

impl Digits<'_> {
    /// `iter` returns the digits, most significant first.
    fn iter(&self) -> DigitRuns<'_> {
        match self {
            Self::Decimal { int, frac } => int.iter().chain(frac.iter()),
            Self::Hexadecimal(digits) => digits.iter().chain(NO_DIGITS.iter()),
        }
    }

    /// `len` returns the count of digits.
    fn len(&self) -> usize {
        match self {
            Self::Decimal { int, frac } => int.len() + frac.len(),
            Self::Hexadecimal(digits) => digits.len(),
        }
    }
}

/// `zero` returns the key parts of zero, which has no sign of its own: `-0` and `0`
/// are one value to uutils.
fn zero<'a>() -> Value<'a> {
    Value::Number(Number {
        negative: false,
        digits: Digits::Decimal {
            int: &[],
            frac: &[],
        },
        scale: 0,
        leading_zeros: 0,
    })
}

/// `read_number` reads the number of `line` as `-g` does: the cut of
/// `get_leading_gen` first, then the sign, the base, the digits and the exponent of
/// `parse`.
fn read_number(line: &[u8], decimal_point: u8) -> Value<'_> {
    let selected = &line[leading_gen_range(line, decimal_point)];
    // Every byte the cut keeps is ASCII, so the utf-8 test of `general_bd_parse`
    // never rejects what is left here.
    let (negative, unsigned) = match selected.first() {
        Some(b'-') => (true, &selected[1..]),
        Some(b'+') => (false, &selected[1..]),
        _ => (false, selected),
    };
    let hexadecimal = matches!(unsigned.get(..2), Some(b"0x") | Some(b"0X"));
    let body = if hexadecimal {
        &unsigned[2..]
    } else {
        unsigned
    };
    let int_end = scan_digits(body, 0, hexadecimal);
    let int = &body[..int_end];
    let mut frac = &body[int_end..int_end];
    let mut rest = &body[int_end..];
    if body.get(int_end) == Some(&decimal_point) {
        let frac_end = scan_digits(body, int_end + 1, hexadecimal);
        frac = &body[int_end + 1..frac_end];
        rest = &body[frac_end..];
    }
    if int.is_empty() && frac.is_empty() {
        // `parse` hands back a partial match of zero once a base prefix was eaten,
        // and else looks the string up in the table of special values.
        if unsigned.first() == Some(&b'0') {
            return zero();
        }
        return special_value(unsigned, negative);
    }
    let leading_zeros = count_leading_zeros(int, frac);
    if leading_zeros == int.len() + frac.len() {
        // A value of zero is returned before any overflow or underflow test, as
        // `construct_extended_big_decimal` does.
        return zero();
    }
    let exponent = read_exponent(rest, hexadecimal);
    if hexadecimal {
        hexadecimal_value(negative, int, frac, exponent)
    } else {
        decimal_value(negative, int, frac, exponent, leading_zeros)
    }
}

/// `special_value` returns the class of an `inf`, an `infinity` or a `nan` spelling,
/// the table `parse_special_value` walks. The text behind the spelling is a partial
/// match, which `-g` ignores, so the classes are one.
fn special_value(unsigned: &[u8], negative: bool) -> Value<'static> {
    if unsigned.len() >= 3 && unsigned[..3].eq_ignore_ascii_case(b"inf") {
        if negative {
            return Value::MinusInfinity;
        }
        return Value::Infinity;
    }
    if unsigned.len() >= 3 && unsigned[..3].eq_ignore_ascii_case(b"nan") {
        return Value::Nan;
    }
    Value::NoNumber
}

/// `decimal_value` returns the finite value of a decimal number, or the infinity or
/// the zero that an exponent beyond the `i32` scale range turns it into.
fn decimal_value<'a>(
    negative: bool,
    int: &'a [u8],
    frac: &'a [u8],
    exponent: Exponent,
    leading_zeros: usize,
) -> Value<'a> {
    let scale = i128::from(frac.len() as u64) - exponent.value;
    if exponent.value != 0 && i32::try_from(scale).is_err() {
        // `make_error` of the reference: a scale below zero overflows to an infinity,
        // one above it underflows to zero.
        if scale < 0 {
            return signed_infinity(negative);
        }
        return zero();
    }
    Value::Number(Number {
        negative,
        digits: Digits::Decimal { int, frac },
        scale: scale as i64,
        leading_zeros,
    })
}

/// `hexadecimal_value` returns the finite value of a hexadecimal number, whose point sits
/// at a power of two. The value is the one of `construct_extended_big_decimal`: the digits
/// divided by 16 to the count of the fractional digits, the result times 2 to the exponent,
/// every step of it made by the crates the reference builds on. Each factor is rounded on
/// its own, so two spellings of one value, `0x1p40000` and `0x2p39999`, can be apart.
fn hexadecimal_value<'a>(
    negative: bool,
    int: &'a [u8],
    frac: &'a [u8],
    exponent: Exponent,
) -> Value<'a> {
    if frac.len() > u32::MAX as usize {
        // The `NotNumeric` of the reference for more than 2^32 fractional digits.
        return Value::NoNumber;
    }
    let digits = hexadecimal_digits(int, frac);
    if frac.is_empty() && exponent.value == 0 {
        // The first case of the reference: a number with no point and no exponent is the
        // whole of it, whatever its length.
        return hexadecimal_number(negative, digits.to_str_radix(10).into_bytes(), 0);
    }
    let divisor = BigInt::from(16u32).pow(frac.len() as u32);
    let scaled =
        BigDecimal::from_bigint(BigInt::from(digits), 0) / BigDecimal::from_bigint(divisor, 0);
    if !exponent.fits_i64 {
        return if exponent.value > 0 {
            signed_infinity(negative)
        } else {
            zero()
        };
    }
    let pow2 = BigDecimal::from(2).powi(exponent.value as i64);
    let (digits, scale) = (scaled * pow2).into_bigint_and_exponent();
    hexadecimal_number(
        negative,
        digits.magnitude().to_str_radix(10).into_bytes(),
        scale,
    )
}

/// `hexadecimal_digits` returns the value of the digits of a hexadecimal number, the whole
/// part followed by the fraction, as `parse_digits` of the reference reads them.
fn hexadecimal_digits(int: &[u8], frac: &[u8]) -> BigUint {
    let whole = BigUint::parse_bytes(int, 16).unwrap_or_default();
    if frac.is_empty() {
        return whole;
    }
    let fraction = BigUint::parse_bytes(frac, 16).unwrap_or_default();
    whole * BigUint::from(16u32).pow(frac.len() as u32) + fraction
}

/// `hexadecimal_number` returns the value the decimal digits `digits` name, with the point
/// that `scale` places behind the last of them.
fn hexadecimal_number<'a>(negative: bool, digits: Vec<u8>, scale: i64) -> Value<'a> {
    Value::Number(Number {
        negative,
        digits: Digits::Hexadecimal(digits),
        scale,
        leading_zeros: 0,
    })
}

/// `signed_infinity` returns the infinity of the sign `negative` asks for.
fn signed_infinity(negative: bool) -> Value<'static> {
    if negative {
        Value::MinusInfinity
    } else {
        Value::Infinity
    }
}

/// `leading_gen_range` returns the range `get_leading_gen` of the reference cuts out
/// of `line`: one of the `inf`, `-inf` and `nan` spellings, else the sign, the digits,
/// one point, the `0x` prefix and the exponent that can still begin a number. The
/// point is the byte `decimal_point`, which the locale of the run names. It is both the
/// cut that `read_number` reads and the part that the `--debug` marking of `-g`
/// underlines.
pub(crate) fn leading_gen_range(line: &[u8], decimal_point: u8) -> Range<usize> {
    let trimmed = trim_blanks(line);
    let skipped = line.len() - trimmed.len();
    for prefix in [b"inf".as_slice(), b"-inf".as_slice(), b"nan".as_slice()] {
        if trimmed.len() >= prefix.len() && trimmed[..prefix.len()].eq_ignore_ascii_case(prefix) {
            return skipped..skipped + prefix.len();
        }
    }
    let mut index = usize::from(matches!(trimmed.first(), Some(b'-') | Some(b'+')));
    let mut had_exponent = false;
    let mut had_point = false;
    let mut had_hex = false;
    while index < trimmed.len() {
        let byte = trimmed[index];
        if had_hex && byte.is_ascii_hexdigit() {
            index += 1;
            continue;
        }
        if byte.is_ascii_digit() {
            // A `0x` opens a hexadecimal number, whose digits the branch above takes.
            if byte == b'0' && matches!(trimmed.get(index + 1), Some(b'x') | Some(b'X')) {
                had_hex = true;
                index += 2;
            } else {
                index += 1;
            }
            continue;
        }
        if byte == decimal_point && !had_point && !had_exponent {
            had_point = true;
            index += 1;
            continue;
        }
        let decimal_exponent = matches!(byte, b'e' | b'E') && !had_hex;
        let hex_exponent = matches!(byte, b'p' | b'P') && had_hex;
        if (decimal_exponent || hex_exponent) && !had_exponent {
            // The letter is eaten only when a digit follows it, or a sign and a digit.
            match (trimmed.get(index + 1), trimmed.get(index + 2)) {
                (Some(b'+' | b'-'), Some(&digit)) if digit.is_ascii_digit() => {
                    had_exponent = true;
                    index += 2;
                }
                (Some(&digit), _) if digit.is_ascii_digit() => {
                    had_exponent = true;
                    index += 1;
                }
                _ => return skipped..skipped + index,
            }
            continue;
        }
        return skipped..skipped + index;
    }
    skipped..line.len()
}

/// `scan_digits` returns the index behind the run of digits of base `hexadecimal` that
/// starts at `from`.
fn scan_digits(body: &[u8], from: usize, hexadecimal: bool) -> usize {
    let mut index = from;
    while index < body.len() {
        let byte = body[index];
        let digit = if hexadecimal {
            byte.is_ascii_hexdigit()
        } else {
            byte.is_ascii_digit()
        };
        if !digit {
            break;
        }
        index += 1;
    }
    index
}

/// `count_leading_zeros` returns the count of `0` bytes before the first significant
/// digit of the two runs of a number.
fn count_leading_zeros(int: &[u8], frac: &[u8]) -> usize {
    let zeros = int.iter().take_while(|&&byte| byte == b'0').count();
    if zeros < int.len() {
        return zeros;
    }
    int.len() + frac.iter().take_while(|&&byte| byte == b'0').count()
}

/// The exponent of a number: its value, capped at `EXPONENT_CAP`, and whether it fits
/// an `i64`, which is what the overflow and underflow tests of the reference ask.
struct Exponent {
    value: i128,
    fits_i64: bool,
}

/// `read_exponent` reads the exponent part `parse_exponent` reads: the letter of the
/// base, an optional sign, and the decimal digits behind them. Without a digit the
/// letter is no exponent, and the value is zero.
fn read_exponent(rest: &[u8], hexadecimal: bool) -> Exponent {
    let absent = Exponent {
        value: 0,
        fits_i64: true,
    };
    let letter = if hexadecimal { b'p' } else { b'e' };
    if !rest
        .first()
        .is_some_and(|byte| byte.eq_ignore_ascii_case(&letter))
    {
        return absent;
    }
    let mut index = 1;
    let minus = matches!(rest.get(index), Some(b'-'));
    if minus || matches!(rest.get(index), Some(b'+')) {
        index += 1;
    }
    let start = index;
    while matches!(rest.get(index), Some(byte) if byte.is_ascii_digit()) {
        index += 1;
    }
    if index == start {
        return absent;
    }
    let mut value: i128 = 0;
    for &byte in &rest[start..index] {
        value = value * 10 + i128::from(byte - b'0');
        if value > EXPONENT_CAP {
            value = EXPONENT_CAP;
            break;
        }
    }
    // `to_i64` of the reference weighs the value, not the run of digits that spells it, so
    // `0x1p09223372036854775807` fits and so does the least `i64` with its sign.
    let widest = if minus { 1i128 << 63 } else { i64::MAX as i128 };
    Exponent {
        value: if minus { -value } else { value },
        fits_i64: value <= widest,
    }
}
