//! The keys of `-k` and `-t`: the definition of one key, the selection it cuts out of a line, and
//! the compare of two selections.
//!
//! The reference is uutils `sort` 0.10.0 read with `LC_ALL=C`, the C locale only. The parse of a
//! definition follows `FieldSelector::parse`, `parse_field_count` and `parse_ordering_options`, and
//! the cut of a selection follows `tokenize_default`, `tokenize_with_separator`, `resolve_index` and
//! `get_range`, all of `sort.rs` of uutils, MIT licence.
//!
//! The orders of this release are the byte order and the number order of `-n`. A definition that asks
//! for one of the other orders names the letter it asks for, and the run refuses that letter. The
//! letters `-b`, `-d`, `-f` and `-i` of a whole command are refused the same way, so a key takes over
//! nothing from the command but the number order and the reverse, and only when its definition holds
//! no letter at all.

use core::cmp::Ordering;
use core::ops::Range;

/// One end of a key: a field, a position in it, and the blanks before that position.
///
/// `field` counts from one. `char` counts the bytes of the field from one, and zero stands for the end
/// of the field, which only the end of a key can name.
#[derive(Clone, Copy)]
pub(crate) struct KeyPosition {
    pub field: usize,
    pub char: usize,
    pub blanks: bool,
}

/// One key of a `-k` definition.
#[derive(Clone, Copy)]
pub(crate) struct Key {
    /// The first position of the key.
    pub from: KeyPosition,
    /// The last position of the key, inclusive, or `None` to the end of the line.
    pub to: Option<KeyPosition>,
    /// `-n` of this key: compare the value of the leading number.
    pub numeric: bool,
    /// `-r` of this key: reverse the compare of this one selection.
    pub reverse: bool,
}

/// The key of an unused slot of the table, which no compare reads.
pub(crate) const NO_KEY: Key = Key {
    from: KeyPosition {
        field: 1,
        char: 1,
        blanks: false,
    },
    to: None,
    numeric: false,
    reverse: false,
};

/// What a run says about a definition it could not read: `name` and one of the two texts the
/// reference joins with a `:`.
pub(crate) struct Bad {
    /// The words that name what went wrong, such as `invalid number at field start`.
    pub name: &'static str,
    /// Whether the whole definition is named, as `invalid field specification 'X'`, or the text where
    /// a count was expected, as `invalid count at start of 'X'`.
    pub count: bool,
    /// The bytes the message names.
    pub text: &'static [u8],
}

/// The option letters a key definition can hold.
fn is_letter(byte: u8) -> bool {
    matches!(
        byte,
        b'b' | b'd' | b'f' | b'g' | b'h' | b'i' | b'M' | b'n' | b'r' | b'R' | b'V'
    )
}

/// `refused` returns the first letter of `definition` whose order this program does not read, which
/// the run refuses by name.
pub(crate) fn refused(definition: &[u8]) -> Option<u8> {
    definition
        .iter()
        .copied()
        .find(|&byte| is_letter(byte) && !matches!(byte, b'b' | b'n' | b'r'))
}

/// The order one key compares its selection in.
#[derive(Clone, Copy, PartialEq)]
enum Order {
    /// The byte order of the selection.
    Plain,
    /// The value of the leading number.
    Number,
}

/// `parse` reads one `-k` definition, `F[.C][OPTS][,F[.C][OPTS]]`. `numeric` and `reverse` are the
/// whole command's `-n` and `-r`, which a definition that holds no letter of its own takes over and a
/// definition that holds one leaves behind.
pub(crate) fn parse(definition: &'static [u8], numeric: bool, reverse: bool) -> Result<Key, Bad> {
    let held = definition.iter().any(|&byte| is_letter(byte));
    let mut order = if held {
        Order::Plain
    } else if numeric {
        Order::Number
    } else {
        Order::Plain
    };
    let mut key_reverse = if held { false } else { reverse };

    let (field, rest) = count(definition, "invalid number at field start")?;
    if field == 0 {
        return Err(wrong("field number is zero", definition));
    }
    let mut from_char = 1;
    let rest = match rest.strip_prefix(b".") {
        Some(after) => {
            let (index, behind) = count(after, "invalid number after '.'")?;
            if index == 0 {
                return Err(wrong("character offset is zero", definition));
            }
            from_char = index;
            behind
        }
        None => rest,
    };
    let (rest, from_blanks) = letters_of(rest, &mut order, &mut key_reverse);

    let mut to = None;
    if let Some(after) = rest.strip_prefix(b",") {
        let (field, behind) = count(after, "invalid number after ','")?;
        if field == 0 {
            return Err(wrong("field number is zero", definition));
        }
        let mut rest = behind;
        let mut to_char = 0;
        if let Some(after_dot) = rest.strip_prefix(b".") {
            let (index, behind_dot) = count(after_dot, "invalid number after '.'")?;
            to_char = index;
            rest = behind_dot;
        }
        let (rest, to_blanks) = letters_of(rest, &mut order, &mut key_reverse);
        if !rest.is_empty() {
            return Err(wrong("stray character in field spec", definition));
        }
        to = Some(KeyPosition {
            field,
            char: to_char,
            blanks: to_blanks,
        });
    } else if !rest.is_empty() {
        return Err(wrong("stray character in field spec", definition));
    }

    Ok(Key {
        from: KeyPosition {
            field,
            char: from_char,
            blanks: from_blanks,
        },
        to,
        numeric: order == Order::Number,
        reverse: key_reverse,
    })
}

/// `letters_of` reads the option letters at the front of `input`, keeping the two this program reads,
/// and answers the rest with whether a `b` stood among them.
fn letters_of(
    input: &'static [u8],
    order: &mut Order,
    reverse: &mut bool,
) -> (&'static [u8], bool) {
    let mut blanks = false;
    let mut at = 0;
    while let Some(&byte) = input.get(at) {
        match byte {
            b'b' => blanks = true,
            b'n' => *order = Order::Number,
            b'r' => *reverse = true,
            _ => break,
        }
        at += 1;
    }
    (&input[at..], blanks)
}

/// `count` reads the digit run at the front of `input` and answers its value with the rest behind it.
/// A run that does not fit into `usize` becomes the largest `usize`, as the reference makes it.
fn count(input: &'static [u8], name: &'static str) -> Result<(usize, &'static [u8]), Bad> {
    let digits = input
        .iter()
        .position(|&byte| !byte.is_ascii_digit())
        .unwrap_or(input.len());
    if digits == 0 {
        return Err(Bad {
            name,
            count: true,
            text: input,
        });
    }
    let mut value: usize = 0;
    for &byte in input.iter().take(digits) {
        value = value
            .saturating_mul(10)
            .saturating_add(usize::from(byte - b'0'));
    }
    Ok((value, &input[digits..]))
}

fn wrong(name: &'static str, definition: &'static [u8]) -> Bad {
    Bad {
        name,
        count: false,
        text: definition,
    }
}

/// The answer of the reference for one position of a key.
enum Resolved {
    /// The index of the first byte of the position.
    Start(usize),
    /// The index behind the last byte of the position, which the character zero names.
    End(usize),
    /// The position would be before the first byte of the line.
    TooLow,
    /// The position would be after the last byte of the line.
    TooHigh,
}

/// `selection` returns the part of `line` that `key` reads, as the offsets in `line` of its first byte
/// and of the byte behind it. The line is cut into fields by `separator`, the byte of `-t` or `None`
/// for the blank splitting of no `-t`.
pub(crate) fn selection(line: &[u8], separator: Option<u8>, key: &Key) -> Range<usize> {
    let from = match resolve(line, separator, &key.from) {
        Resolved::TooHigh => line.len(),
        Resolved::Start(index) => index,
        // The start of a key never names the character zero, which `parse` already refuses.
        Resolved::TooLow | Resolved::End(_) => 0,
    };
    let mut end = match key.to.as_ref().map(|to| resolve(line, separator, to)) {
        Some(Resolved::Start(index)) => index + 1,
        Some(Resolved::End(index)) => index,
        None | Some(Resolved::TooHigh) => line.len(),
        Some(Resolved::TooLow) => 0,
    };
    if end < from {
        end = from;
    }
    from..end
}

/// `resolve` looks one position of a key up in `line`.
fn resolve(line: &[u8], separator: Option<u8>, position: &KeyPosition) -> Resolved {
    let Some(range) = field_range(line, separator, position.field) else {
        return Resolved::TooHigh;
    };
    if position.char == 0 {
        return if range.end == 0 {
            Resolved::TooLow
        } else {
            Resolved::End(range.end)
        };
    }
    let mut index = match line.get(range.start..) {
        Some(_) => range.start,
        None => return Resolved::TooHigh,
    };
    let rest = match line.get(index..) {
        Some(rest) => rest,
        None => return Resolved::TooHigh,
    };
    if position.blanks {
        index += rest
            .iter()
            .position(|&byte| !byte.is_ascii_whitespace())
            .unwrap_or(rest.len());
    }
    let back = match line.len().checked_sub(index) {
        Some(back) => back,
        None => return Resolved::TooHigh,
    };
    index += (position.char - 1).min(back);
    if index >= line.len() {
        Resolved::TooHigh
    } else {
        Resolved::Start(index)
    }
}

/// `field_range` returns the bytes of field `number` of `line`, counting from one, or `None` when the
/// line has fewer fields. The walk is the one the reference walks: the blanks before a field belong to
/// it, and the part behind the last separator is a field only when it holds a byte.
fn field_range(line: &[u8], separator: Option<u8>, number: usize) -> Option<Range<usize>> {
    if number == 0 {
        return None;
    }
    let mut walked = 0;
    let mut start = 0;
    let mut end = 0;
    let mut scan = 0;
    let mut more = separator.is_none() || !line.is_empty();
    while walked < number {
        if !more {
            return None;
        }
        let at = scan;
        match separator {
            Some(byte) => {
                let found = match line.get(at..) {
                    Some(rest) => rest.iter().position(|&b| b == byte),
                    None => None,
                };
                match found {
                    Some(offset) => {
                        let stop = at + offset;
                        walked += 1;
                        start = at;
                        end = stop;
                        scan = stop + 1;
                    }
                    None => {
                        more = false;
                        if at < line.len() {
                            walked += 1;
                            start = at;
                            end = line.len();
                        } else {
                            return None;
                        }
                    }
                }
            }
            None => {
                let mut index = at;
                while line
                    .get(index)
                    .is_some_and(|byte| byte.is_ascii_whitespace())
                {
                    index += 1;
                }
                let rest = line.get(index..).unwrap_or(&[]);
                let stop = index
                    + rest
                        .iter()
                        .position(|byte| byte.is_ascii_whitespace())
                        .unwrap_or(rest.len());
                walked += 1;
                start = at;
                end = stop;
                if stop == line.len() {
                    more = false;
                } else {
                    scan = stop;
                }
            }
        }
    }
    Some(start..end)
}

/// The leading number of a selection, as `-n` reads it.
pub(crate) struct Number<'a> {
    /// `-1` for a negative number, `0` for zero and for a line that is no number, `1` for a positive.
    class: i8,
    /// Where the first significant digit stands, as a power of ten.
    exponent: i64,
    /// The digits of the number, from the first significant one to the byte that ended the read.
    digits: &'a [u8],
}

/// `number` reads the leading number of `line`: the blanks and one minus sign in front, then the
/// digits around one decimal point. A line that reaches no significant digit is worth zero, whether it
/// holds digits at all, which is how the reference treats `0` and a word alike.
pub(crate) fn number(line: &[u8]) -> Number<'_> {
    let mut exponent = -1i64;
    let mut point = false;
    let mut start: Option<usize> = None;
    let mut negative = false;
    let mut first = true;
    let mut index = 0;
    while let Some(&byte) = line.get(index) {
        if first && byte.is_ascii_whitespace() {
            index += 1;
            continue;
        }
        if first && byte == b'-' {
            negative = true;
            first = false;
            index += 1;
            continue;
        }
        first = false;
        if byte == b'.' {
            if point {
                break;
            }
            point = true;
            index += 1;
            continue;
        }
        if !byte.is_ascii_digit() {
            break;
        }
        if start.is_none() && byte == b'0' {
            if point {
                exponent -= 1;
            }
            index += 1;
            continue;
        }
        if !point {
            exponent += 1;
        }
        if start.is_none() {
            start = Some(index);
        }
        index += 1;
    }
    match start {
        Some(at) => Number {
            class: if negative { -1 } else { 1 },
            exponent,
            digits: line.get(at..index).unwrap_or(&[]),
        },
        None => Number {
            class: 0,
            exponent: 0,
            digits: &[],
        },
    }
}

/// The first key of a line, as the index of the run holds it.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Cached {
    /// The bounds of the first key's selection, as two offsets in the input.
    Range,
    /// The leading number of the first key's selection.
    Number,
    /// The first [`PREFIX_MAX`] bytes of the whole line, which is the key of a run that names neither
    /// `-k` nor `-n`. Only such a run reaches this form.
    Prefix,
}

/// The most bytes of a line its word holds in the byte order. A line shorter than this is held with
/// zero bytes behind it.
pub(crate) const PREFIX_MAX: usize = 8;

/// `keep_range` answers the word that holds the selection `range` of the line that begins at `base`.
pub(crate) fn keep_range(range: Range<usize>, base: u32) -> u64 {
    let from = u64::from(base) + range.start as u64;
    let to = u64::from(base) + range.end as u64;
    from | (to << 32)
}

/// `held_range` answers the bytes of `input` that the word of a line selects.
pub(crate) fn held_range(word: u64, input: &[u8]) -> &[u8] {
    &input[word as u32 as usize..(word >> 32) as u32 as usize]
}

/// `keep_prefix` answers the word that holds the first [`PREFIX_MAX`] bytes of `bytes` as a
/// big-endian number, with zero bytes behind a line shorter than that. Two words that differ stand in
/// the byte order of the two lines they were read from: a line padded with zeros is never greater
/// than a longer line that starts with the same bytes.
pub(crate) fn keep_prefix(bytes: &[u8]) -> u64 {
    let mut word = [0u8; PREFIX_MAX];
    let n = bytes.len().min(PREFIX_MAX);
    let mut at = 0;
    while at < n {
        word[at] = bytes[at];
        at += 1;
    }
    u64::from_be_bytes(word)
}

/// The class of a held number: the two top bits of its word, in the order the number order wants.
const CLASS_NEGATIVE: u64 = 0;
const CLASS_ZERO: u64 = 1;
const CLASS_POSITIVE: u64 = 2;

/// The class of a number the word cannot hold, which sends every compare of it back to the line.
const CLASS_UNHELD: u64 = 3;

/// The bits below the class that hold one number's weight.
const PAYLOAD_BITS: u32 = 64 - 2;

/// The mask of those bits.
const PAYLOAD_TOP: u64 = (1 << PAYLOAD_BITS) - 1;

/// The most significant digits one word holds, four bits each.
const DIGITS_HELD: usize = 12;

/// The width of the exponent field, and the bias that lifts a negative exponent into it.
const EXPONENT_BITS: u32 = 13;
const EXPONENT_BIAS: i64 = 1 << (EXPONENT_BITS - 1);

/// `keep_number` answers the word that holds the leading number `num`, written so that the unsigned
/// order of two words is the number order of the two numbers: two words that differ order their two
/// numbers exactly as [`numbers`] does, and two equal words hold two equal numbers unless they say
/// that more digits follow.
///
/// The two top bits hold the class: negative, zero, positive, in that order, so that every negative
/// number stands below every zero and every zero below every positive number. The 62 bits under
/// them hold the weight of the number as one unsigned field: the exponent first, then the leading
/// significant digits four bits apiece, most significant first, then one bit saying whether the
/// digits the word holds are all the number has. The exponent is the weight of the first
/// significant digit, so it orders the numbers before any digit does; the digits follow in their
/// own order because a bigger digit at the first place they differ in makes the bigger number; and
/// a number whose digits run on behind the twelve the word holds outweighs one that stops there
/// with the same digits, which is what the last bit reads out. A negative number carries the
/// complement of that field instead, because the bigger its weight the smaller the number, and the
/// complement turns the weight around.
///
/// A number whose exponent does not fit the field is answered with [`CLASS_UNHELD`], whose every
/// compare is read from the line instead.
pub(crate) fn keep_number(num: &Number) -> u64 {
    if num.class != 0 && (num.exponent >= EXPONENT_BIAS || num.exponent <= -EXPONENT_BIAS) {
        return CLASS_UNHELD << PAYLOAD_BITS;
    }
    let class = match num.class {
        _ if num.class < 0 => CLASS_NEGATIVE,
        _ if num.class > 0 => CLASS_POSITIVE,
        _ => CLASS_ZERO,
    };
    if num.class == 0 {
        return CLASS_ZERO << PAYLOAD_BITS;
    }
    // The significant digits: the run the read left, with the zeros behind the last weighty digit
    // left out, and the point passed over.
    let end = last_significant(num.digits);
    let mut digits = 0u64;
    let mut held = 0;
    let mut at = 0;
    while at < end && held < DIGITS_HELD {
        if num.digits[at].is_ascii_digit() {
            digits = (digits << 4) | u64::from(num.digits[at] - b'0');
            held += 1;
        }
        at += 1;
    }
    // A digit that stands behind the twelfth is weighty: none behind the last weighty one is a
    // zero.
    let goes_on =
        u64::from(held == DIGITS_HELD && num.digits[at..end].iter().any(u8::is_ascii_digit));
    digits <<= 4 * (DIGITS_HELD - held);
    let exponent = (num.exponent as u64) + EXPONENT_BIAS as u64;
    let mut payload = (exponent << (4 * DIGITS_HELD + 1)) | (digits << 1) | goes_on;
    if num.class < 0 {
        payload = !payload & PAYLOAD_TOP;
    }
    (class << PAYLOAD_BITS) | payload
}

/// Whether the word of a line holds no number, which sends the compare of the number back to the
/// line.
pub(crate) fn unheld(word: u64) -> bool {
    word >> PAYLOAD_BITS == CLASS_UNHELD
}

/// Whether the word of a line holds all the significant digits of its number, so that two equal
/// words hold two equal numbers and no byte of the input need be read. A negative number carries
/// the complement of the weight field, where that answer stands, so its bit reads the other way
/// round.
pub(crate) fn complete(word: u64) -> bool {
    match word >> PAYLOAD_BITS {
        CLASS_NEGATIVE => word & 1 != 0,
        CLASS_POSITIVE => word & 1 == 0,
        _ => true,
    }
}

/// `numbers` compares the values of two leading numbers. Two lines that reach no digit are equal, and
/// so are two spellings of one value, which is what the reference makes of them.
pub(crate) fn numbers(a: &Number<'_>, b: &Number<'_>) -> Ordering {
    let order = a.class.cmp(&b.class);
    if order != Ordering::Equal || a.class == 0 {
        return order;
    }
    let order = a.exponent.cmp(&b.exponent);
    if order != Ordering::Equal {
        return if a.class < 0 { order.reverse() } else { order };
    }
    let order = compare_digits(a.digits, b.digits);
    if a.class < 0 { order.reverse() } else { order }
}

/// `compare_digits` compares the significant digits of two numbers as the bytes that spell them, with
/// the decimal point passed over and the zeros behind the last significant digit left out. The shorter
/// run comes first, which is where the key of the reference ends its digits with a zero byte.
fn compare_digits(a: &[u8], b: &[u8]) -> Ordering {
    let end_a = last_significant(a);
    let end_b = last_significant(b);
    let (mut at_a, mut at_b) = (0, 0);
    loop {
        let left = next_digit(a, &mut at_a, end_a);
        let right = next_digit(b, &mut at_b, end_b);
        match (left, right) {
            (Some(x), Some(y)) => {
                let order = x.cmp(&y);
                if order != Ordering::Equal {
                    return order;
                }
            }
            (None, None) => return Ordering::Equal,
            (None, Some(_)) => return Ordering::Less,
            (Some(_), None) => return Ordering::Greater,
        }
    }
}

/// `last_significant` answers how far `digits` is worth reading: behind the last digit that is not a
/// zero, which carries no weight.
fn last_significant(digits: &[u8]) -> usize {
    digits
        .iter()
        .rposition(|&byte| byte.is_ascii_digit() && byte != b'0')
        .map_or(0, |last| last + 1)
}

/// `next_digit` answers the next digit of `digits`, skipping the decimal point.
fn next_digit(digits: &[u8], at: &mut usize, end: usize) -> Option<u8> {
    while *at < end {
        let byte = digits.get(*at).copied().unwrap_or(b'0');
        *at += 1;
        if byte.is_ascii_digit() {
            return Some(byte);
        }
    }
    None
}

/// `bytes` compares two selections in the byte order, which is the order of the C locale. Eight bytes
/// are looked at together as far as both sides hold that many: the order of two big-endian numbers is
/// the byte order of the eight bytes each was read from, so one compare answers for eight bytes.
pub(crate) fn bytes(a: &[u8], b: &[u8]) -> Ordering {
    let both = a.len().min(b.len());
    let head = both - both % 8;
    let (left, _) = a[..head].as_chunks::<8>();
    let (right, _) = b[..head].as_chunks::<8>();
    for (x, y) in left.iter().zip(right) {
        let order = u64::from_be_bytes(*x).cmp(&u64::from_be_bytes(*y));
        if order != Ordering::Equal {
            return order;
        }
    }
    let mut at = head;
    while at < both {
        let order = a[at].cmp(&b[at]);
        if order != Ordering::Equal {
            return order;
        }
        at += 1;
    }
    a.len().cmp(&b.len())
}
