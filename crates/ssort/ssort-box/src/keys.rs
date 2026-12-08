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
    /// The offset of `digits` in the line `number` was given.
    offset: u32,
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
            offset: at as u32,
        },
        None => Number {
            class: 0,
            exponent: 0,
            digits: &[],
            offset: 0,
        },
    }
}

/// The first key of a line, as the index of the run holds it.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Cached {
    /// Nothing is held: the key of such a run is the whole line, which is where the compare begins
    /// anyway.
    Nothing,
    /// The bounds of the first key's selection, as two offsets in the input.
    Range,
    /// The leading number of the first key's selection.
    Number,
}

/// The word of a line that holds no number: its key is read from the line when two lines are compared.
const UNHELD: u64 = 0xFFFF;

/// The deepest offset in a line that its word can hold, and the longest run of digits it can hold.
const HELD_MAX: u64 = 0xFFFE;

/// The bound every held exponent stays within, which is what leaves the class a place in the same word.
const EXPONENT_BOUND: i64 = 1 << 29;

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

/// `keep_number` answers the word that holds the leading number `num` of the selection that begins
/// `from` bytes into its line, so that the digits are found again from the line's own start and the line
/// is never read for them. A number whose digits stand deeper than [`HELD_MAX`] bytes into the line, run
/// longer than [`HELD_MAX`] bytes, or need an exponent outside [`EXPONENT_BOUND`], is answered with
/// [`UNHELD`] and read again at every compare.
pub(crate) fn keep_number(num: &Number, from: u32) -> u64 {
    let offset = u64::from(from) + u64::from(num.offset);
    let length = num.digits.len() as u64;
    if offset > HELD_MAX
        || length > HELD_MAX
        || num.exponent >= EXPONENT_BOUND
        || num.exponent <= -EXPONENT_BOUND
    {
        return UNHELD;
    }
    let class = (num.class + 1) as u64;
    offset | (length << 16) | (class << 32) | ((num.exponent as u64) << 34)
}

/// `held_number` answers the leading number the word of a line holds, reading its digits from `input`,
/// whose line begins at `start`. It answers `None` for a line that holds no number.
///
/// The word holds the offset of the first significant digit in sixteen bits, the count of bytes the
/// digits run in the next sixteen, the class in the next two, and the exponent above them, where the
/// sign of the exponent reaches the top of the word and comes back by the signed shift.
pub(crate) fn held_number(word: u64, input: &[u8], start: u32) -> Option<Number<'_>> {
    let offset = word & 0xFFFF;
    if offset == UNHELD {
        return None;
    }
    let length = (word >> 16) & 0xFFFF;
    let class = ((word >> 32) & 3) as i8 - 1;
    let exponent = (word as i64) >> 34;
    let from = start as usize + offset as usize;
    Some(Number {
        class,
        exponent,
        digits: &input[from..from + length as usize],
        offset: offset as u32,
    })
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
