//! The version order of a whole line, the order of `-V`.
//!
//! `compare_version` mirrors `version_cmp`, `version_non_digit_cmp` and
//! `remove_file_ending` of `version_cmp.rs` in the `uucore` crate of uutils commit
//! 28b6856d, MIT licence, read with `LC_ALL=C`.
//!
//! # Why this order has no key
//!
//! The order is not transitive, so no byte string holds it. What a line compares by
//! depends on its partner: the file ending of both lines is stripped, except when the
//! two stripped forms are equal, in which case both keep their ending. Three lines
//! break transitivity, and each pair shows itself on the command line:
//!
//! ```text
//! printf '%s\n' a1.tar a01.tar | uusort -V -u    one line: the two are equal
//! printf '%s\n' a01.tar a1.gz  | uusort -V -u    one line: the two are equal
//! printf '%s\n' a1.gz a1.tar   | uusort -V       a1.gz first: the two are apart
//! ```
//!
//! The stripped forms of `a1.tar` and `a1.gz` are both `a1`, so that pair keeps its
//! endings and is compared as written, which puts `a1.gz` below. The stripped form of
//! `a01.tar` is `a01`, apart from both, so those two pairs are compared stripped,
//! where the leading zero of `a01` counts for nothing. A key that is equal for the
//! first two pairs must be equal for the third. So `-V` has a compare function, and
//! `ssort` sorts with it instead of with a byte string sort.
//!
//! Within one run of the walk the order is a lexicographic compare over the alternating
//! runs of non-digits and digits of the line. A non-digit run puts `~` below
//! everything, even below the end of the line, then the letters, then the other bytes.
//! A digit run is compared by its length without the leading zeros, and then by its
//! digits.

use std::cmp::Ordering;

/// `compare_version` returns the order of two whole lines under `-V`.
#[inline]
pub fn compare_version(a: &[u8], b: &[u8]) -> Ordering {
    if a == b {
        return Ordering::Equal;
    }
    // The four cases `version_cmp` decides before it looks at the rest of the line.
    if a.is_empty() {
        return Ordering::Less;
    }
    if b.is_empty() {
        return Ordering::Greater;
    }
    if a == b"." {
        return Ordering::Less;
    }
    if b == b"." {
        return Ordering::Greater;
    }
    if a == b".." {
        return Ordering::Less;
    }
    if b == b".." {
        return Ordering::Greater;
    }
    // The count of bytes `-V` keeps is taken from the whole line, which is also the line
    // behind the dot of a pair where both lines carry one.
    let (cut_a, cut_b) = (file_ending(a), file_ending(b));
    let (mut a, mut b) = match (a.starts_with(b"."), b.starts_with(b".")) {
        (true, false) => return Ordering::Less,
        (false, true) => return Ordering::Greater,
        (true, true) => (&a[1..], &b[1..]),
        (false, false) => (a, b),
    };
    let (stripped_a, stripped_b) = (&a[..cut_a], &b[..cut_b]);
    if stripped_a != stripped_b {
        a = stripped_a;
        b = stripped_b;
    }
    version_parts_cmp(a, b)
}

/// `version_parts_cmp` walks the two lines in runs of non-digits and of digits, which
/// is the body of `version_cmp`.
fn version_parts_cmp(mut a: &[u8], mut b: &[u8]) -> Ordering {
    while !a.is_empty() || !b.is_empty() {
        let a_digits = a.iter().position(u8::is_ascii_digit).unwrap_or(a.len());
        let b_digits = b.iter().position(u8::is_ascii_digit).unwrap_or(b.len());
        let order = version_non_digit_cmp(&a[..a_digits], &b[..b_digits]);
        if order != Ordering::Equal {
            return order;
        }
        // Two non-digit runs that compare equal are as long as each other, so both
        // lines stand at the same place in their run of digits.
        a = &a[a_digits..];
        b = &b[b_digits..];
        let a_end = a
            .iter()
            .position(|&byte| !byte.is_ascii_digit())
            .unwrap_or(a.len());
        let b_end = b
            .iter()
            .position(|&byte| !byte.is_ascii_digit())
            .unwrap_or(b.len());
        let a_number = &a[a.iter().position(|&byte| byte != b'0').unwrap_or(a.len())..a_end];
        let b_number = &b[b.iter().position(|&byte| byte != b'0').unwrap_or(b.len())..b_end];
        let order = a_number
            .len()
            .cmp(&b_number.len())
            .then_with(|| a_number.cmp(b_number));
        if order != Ordering::Equal {
            return order;
        }
        a = &a[a_end..];
        b = &b[b_end..];
    }
    Ordering::Equal
}

/// `version_non_digit_cmp` compares the non-digit part of a run, as
/// `version_non_digit_cmp` of the reference does: a `~` comes before every other byte
/// and before the end of the run, and the letters come before the other bytes.
fn version_non_digit_cmp(a: &[u8], b: &[u8]) -> Ordering {
    let mut a_bytes = a.iter();
    let mut b_bytes = b.iter();
    loop {
        match (a_bytes.next(), b_bytes.next()) {
            (Some(one), Some(two)) if one == two => {}
            (None, None) => return Ordering::Equal,
            (_, Some(b'~')) => return Ordering::Greater,
            (Some(b'~'), _) | (None, Some(_)) => return Ordering::Less,
            (Some(_), None) => return Ordering::Greater,
            (Some(one), Some(two)) if one.is_ascii_alphabetic() && !two.is_ascii_alphabetic() => {
                return Ordering::Less;
            }
            (Some(one), Some(two)) if !one.is_ascii_alphabetic() && two.is_ascii_alphabetic() => {
                return Ordering::Greater;
            }
            (Some(one), Some(two)) => return one.cmp(two),
        }
    }
}

/// `file_ending` returns where the file ending of `line` starts, which is the count of
/// leading bytes that `-V` keeps. The dot a line starts with is left out of the count,
/// because `compare_version` drops that dot as soon as it knows that both lines of the
/// pair carry one.
pub fn file_ending(line: &[u8]) -> usize {
    ending_of(line.strip_prefix(b".").unwrap_or(line))
}

/// `ending_of` returns where the file ending of `line` starts, which is the run of
/// `.name` parts that `remove_file_ending` of the reference accepts, the last one
/// starting at the first dot whose parts all hold letters, digits and `~` only. `line`
/// holds no dot at its start, and the count is the length of `line` when it holds no
/// file ending.
fn ending_of(line: &[u8]) -> usize {
    let mut ending_start: Option<usize> = None;
    let mut after_dot = false;
    for (index, &byte) in line.iter().enumerate() {
        if byte == b'.' {
            if ending_start.is_none() || after_dot {
                ending_start = Some(index);
            }
            after_dot = true;
        } else if after_dot {
            after_dot = false;
            if !byte.is_ascii_alphabetic() && byte != b'~' {
                ending_start = None;
            }
        } else if !byte.is_ascii_alphanumeric() && byte != b'~' {
            ending_start = None;
        }
    }
    if after_dot {
        ending_start = None;
    }
    ending_start.unwrap_or(line.len())
}
