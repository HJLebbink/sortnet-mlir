//! The sizes the command line names: the memory one run holds (`-S`) and the count of
//! inputs a merge holds open (`--batch-size`).
//!
//! A value that cannot be read is refused with the words and the status of the `sort` of
//! uutils 0.10.0: `GlobalSettings::parse_byte_count` and the reading of `--batch-size` in
//! `src/sort.rs`, and the default of `-S` in `src/buffer_hint.rs` (uutils commit
//! 28b6856d, MIT licence). The size in a message is the text as it was given, spaces
//! included.

use std::ffi::{OsStr, OsString};
use std::fs;
use std::num::IntErrorKind;

use sortnet_textorder::quote::named;

use crate::Failure;
use crate::cli::Cli;
use crate::spill::FLOOR;

/// The bytes one run holds when `-S` is absent and neither hint is to be had.
const FALLBACK: usize = 32 * 1024 * 1024;

/// The fewest bytes the size of a run may be held to when `-S` is absent.
const LEAST: u128 = 512 * 1024;

/// The most bytes the size of a run may be held to when `-S` is absent.
const MOST: u128 = 1 << 30;

/// The suffixes `-S` accepts, as `GlobalSettings::parse_byte_count` of uutils lists
/// them. Each names a power of 1024, except `b`, which is one byte, and `%`, which is a
/// part of the memory of the machine.
const SUFFIXES: [(&str, u32); 16] = [
    ("b", 0),
    ("k", 1),
    ("K", 1),
    ("m", 2),
    ("M", 2),
    ("g", 3),
    ("G", 3),
    ("t", 4),
    ("T", 4),
    ("P", 5),
    ("E", 6),
    ("Z", 7),
    ("Y", 8),
    ("R", 9),
    ("Q", 10),
    ("%", 0),
];

/// How the digits of a size are written.
#[derive(Clone, Copy)]
enum Base {
    /// Digits `0` to `9`.
    Decimal,
    /// Digits `0` to `7` behind a leading `0`.
    Octal,
    /// Digits `0` to `9` and `a` to `f` behind `0x`.
    Hexadecimal,
    /// Digits `0` and `1` behind `0b`.
    Binary,
}

/// What the command line says about the memory of a run and the width of a merge.
pub(crate) struct Sizes {
    /// The bytes of line text one run holds, as `-S` names them or as the inputs do.
    pub(crate) budget: usize,
    /// The inputs a merge holds open at once.
    pub(crate) batch: usize,
    /// The bytes the run reads, or None when the size of one input is not to be had.
    pub(crate) read: Option<usize>,
}

/// `sizes` returns what `cli` says about memory and batches, or the refusal of uutils for
/// a value it cannot read. The default of `-S` depends on the inputs, so `files` is
/// needed for a line without it.
pub(crate) fn sizes(cli: &Cli, program: &str, files: &[OsString]) -> Result<Sizes, Failure> {
    // The bytes of every input are looked at once, and both answers below come of that look.
    let read: Vec<Option<u64>> = files.iter().map(|file| bytes_of(file)).collect();
    let budget = match &cli.buffer_size {
        Some(text) => byte_count(text).map_err(Failure::Message)?,
        None => automatic(&read, memory_bytes),
    };
    let batch = match &cli.batch_size {
        Some(text) => batch_size(text, program).map_err(Failure::Message)?,
        None => sortnet_extsort::Batch::default().get(),
    };
    Ok(Sizes {
        budget,
        batch,
        read: read_bytes(&read),
    })
}

/// `bytes_of` returns the bytes of `file`, or None when the name is standard input or not
/// a file whose size can be read.
fn bytes_of(file: &OsStr) -> Option<u64> {
    if file == "-" {
        return None;
    }
    let meta = fs::metadata(file).ok()?;
    meta.is_file().then_some(meta.len())
}

/// `read_bytes` returns the bytes that every input of `sizes` holds together, or None when
/// the size of one of them is not to be had. A count no address holds is no answer either.
fn read_bytes(sizes: &[Option<u64>]) -> Option<usize> {
    let mut total: u128 = 0;
    for size in sizes.iter().copied() {
        total += u128::from(size?);
    }
    usize::try_from(total).ok()
}

/// `invalid` returns the words for a size that is not a number.
fn invalid(text: &str) -> String {
    format!("invalid --buffer-size argument {}", named(OsStr::new(text)))
}

/// `too_large` returns the words for a size no address can hold.
fn too_large(text: &str) -> String {
    format!(
        "--buffer-size argument {} too large",
        named(OsStr::new(text))
    )
}

/// `byte_count` returns the bytes `text` names, following `parse_byte_count` of uutils:
/// the text is trimmed, the digits may be decimal, octal, hexadecimal or binary, and a
/// suffix defaults to `K`, which is 1024.
fn byte_count(text: &str) -> Result<usize, String> {
    let size = text.trim();
    if size.is_empty() {
        return Err(invalid(text));
    }
    let base = Base::of(size);
    let digits: String = match base {
        Base::Decimal | Base::Octal => size.chars().take_while(char::is_ascii_digit).collect(),
        Base::Hexadecimal => size
            .chars()
            .take(2)
            .chain(size.chars().skip(2).take_while(char::is_ascii_hexdigit))
            .collect(),
        Base::Binary => size
            .chars()
            .take(2)
            .chain(size.chars().skip(2).take_while(|&byte| byte.is_digit(2)))
            .collect(),
    };
    let mut suffix = &size[digits.len()..];
    if suffix.is_empty() {
        suffix = "K";
    }
    // A trailing `b` counts bytes, so `150b` is 150 of them and `1kb` is one k.
    if suffix.ends_with('b') {
        if digits.is_empty() {
            return Err(invalid(text));
        }
        suffix = &suffix[..suffix.len() - 1];
    }
    if !suffix.is_empty() && !SUFFIXES.iter().any(|(name, _)| *name == suffix) {
        return Err(if digits.is_empty() {
            invalid(text)
        } else {
            format!(
                "invalid suffix in --buffer-size argument {}",
                named(OsStr::new(text))
            )
        });
    }
    if suffix == "%" {
        // The part of the memory of the machine, as uutils takes it, with the division by
        // 100 taken before the multiplication, so that `50%` gives no byte at all.
        let part = number(&digits, 10, text)? / 100;
        let total = memory_bytes().ok_or_else(|| invalid(text))?;
        return counted(part.saturating_mul(total), text);
    }
    let power = SUFFIXES
        .iter()
        .find(|(name, _)| *name == suffix)
        .map_or(0, |(_, power)| *power);
    let (digits, radix) = match base {
        Base::Decimal => (digits.as_str(), 10),
        Base::Octal => (digits.trim_start_matches('0'), 8),
        Base::Hexadecimal => (digits.trim_start_matches("0x"), 16),
        Base::Binary => (digits.trim_start_matches("0b"), 2),
    };
    // A size with no digit at all, `K` for one, counts one of its own unit.
    let count = match digits.is_empty() && matches!(base, Base::Decimal) {
        true => 1,
        false => number(digits, radix, text)?,
    };
    let factor = 1024u128
        .checked_pow(power)
        .expect("a suffix is a power of 1024 that u128 holds");
    count
        .checked_mul(factor)
        .ok_or_else(|| too_large(text))
        .and_then(|bytes| counted(bytes, text))
}

/// `number` reads `digits` in base `radix`, with the words of uutils when they are not a
/// number or too big for an address.
fn number(digits: &str, radix: u32, text: &str) -> Result<u128, String> {
    u128::from_str_radix(digits, radix).map_err(|error| {
        if *error.kind() == IntErrorKind::PosOverflow {
            too_large(text)
        } else {
            invalid(text)
        }
    })
}

/// `counted` returns `bytes` as a count the machine can address, in the words of uutils
/// when it is bigger than any address.
fn counted(bytes: u128, text: &str) -> Result<usize, String> {
    usize::try_from(bytes).map_err(|_| too_large(text))
}

impl Base {
    /// `of` returns the way the digits of `size` are written, as uutils decides it.
    fn of(size: &str) -> Base {
        if size.len() <= 1 {
            return Base::Decimal;
        }
        if size.starts_with("0x") {
            return Base::Hexadecimal;
        }
        if size.strip_prefix("0b").is_some_and(|rest| !rest.is_empty()) {
            return Base::Binary;
        }
        let digits = size.chars().take_while(char::is_ascii_digit).count();
        // `0` and `00` are decimal: only a zero that leads real digits opens octal.
        if size.starts_with('0') && digits > 1 && !size.chars().all(|byte| byte == '0') {
            return Base::Octal;
        }
        Base::Decimal
    }
}

/// `batch_size` returns the count `text` names, or the refusal of uutils, which is a line
/// of its own for each of the two kinds of error uutils prints.
fn batch_size(text: &str, program: &str) -> Result<usize, String> {
    // The first line goes before the name of the program, which `main` writes; every line
    // behind it carries that name itself, as the lines of uutils do.
    let tried = format!("Try '{program} --help' for more information.");
    let prefixed = |words: &str| format!("{program}: {words}");
    match text.parse::<usize>() {
        Ok(count) if count < sortnet_extsort::Batch::MIN => Err(format!(
            "invalid --batch-size argument '{text}'\n{}\n{tried}",
            prefixed("minimum --batch-size argument is '2'")
        )),
        Ok(count) => Ok(count),
        Err(error) if *error.kind() == IntErrorKind::PosOverflow => {
            let first = format!(
                "--batch-size argument {} too large",
                named(OsStr::new(text))
            );
            match sortnet_extsort::descriptor_limit() {
                Some(limit) => Err(format!(
                    "{first}\n{}\n{tried}",
                    prefixed(&format!(
                        "maximum --batch-size argument with current rlimit is {limit}"
                    ))
                )),
                None => Err(format!("{first}\n{tried}")),
            }
        }
        Err(_) => Err(format!("invalid --batch-size argument '{text}'\n{tried}")),
    }
}

/// `automatic` returns the bytes one run holds when `-S` is absent, which is the tighter
/// of the hint the inputs give and the hint the memory of the machine gives, as
/// `automatic_buffer_size` of uutils does. `memory` answers for the memory of the machine,
/// and the run asks only where the answer can still reach the size of a buffer: a hint of
/// the inputs below [`FLOOR`] stands there at the end, whatever the memory of the machine
/// says, because `spill::buffer` lifts every budget that `-S` did not name to that floor.
fn automatic(sizes: &[Option<u64>], memory: impl FnOnce() -> Option<u128>) -> usize {
    let Some(files) = file_hint(sizes) else {
        return memory().map_or(FALLBACK, |bytes| clamped(bytes / 4));
    };
    if files < FLOOR {
        return files;
    }
    memory().map_or(files, |bytes| files.min(clamped(bytes / 4)))
}

/// `file_hint` returns the bytes the inputs of `sizes` ask a run to hold. An input whose
/// size is not to be had gives no hint, which is what uutils does for a pipe.
fn file_hint(sizes: &[Option<u64>]) -> Option<usize> {
    let mut total: u128 = 0;
    for size in sizes.iter().copied().flatten() {
        total = total.saturating_add(u128::from(size));
        if total >= MOST * 8 {
            break;
        }
    }
    if total == 0 {
        return None;
    }
    let wanted = if total <= MOST {
        total.saturating_mul(12).clamp(total, MOST)
    } else {
        (total / 4).max(MOST)
    };
    Some(clamped(wanted))
}

/// `memory_bytes` returns the bytes of memory that are free to use, read from
/// `/proc/meminfo`: what is available, or, when that line is not standing there, what is
/// free together with the buffers and the cache.
fn memory_bytes() -> Option<u128> {
    let text = fs::read_to_string("/proc/meminfo").ok()?;
    if let Some(available) = kib(&text, "MemAvailable:")
        && available > 0
    {
        return Some(available);
    }
    // Before `MemAvailable` was invented, the free memory was the sum of these three.
    let free = kib(&text, "MemFree:")? + kib(&text, "Buffers:")? + kib(&text, "Cached:")?;
    (free > 0).then_some(free)
}

/// `kib` returns the count of kilobytes the line of `text` that starts with `name` holds,
/// in bytes.
fn kib(text: &str, name: &str) -> Option<u128> {
    let count: u128 = text
        .lines()
        .find(|line| line.starts_with(name))?
        .split_whitespace()
        .nth(1)?
        .parse()
        .ok()?;
    Some(count.saturating_mul(1024))
}

/// `clamped` holds `bytes` between `LEAST` and `MOST`, as `clamp_hint` of uutils holds the
/// two hints.
fn clamped(bytes: u128) -> usize {
    let clamped = bytes.clamp(LEAST, MOST);
    usize::try_from(clamped).unwrap_or(usize::MAX)
}

#[cfg(test)]
mod tests {
    use super::{FALLBACK, automatic, clamped, file_hint};
    use crate::spill;
    use std::cell::Cell;

    /// The bytes of the biggest input whose hint stays below the floor that
    /// `spill::buffer` puts under a budget `-S` did not name. The hint of the inputs is
    /// twelve times the bytes of the inputs, held to two bounds.
    const BOUND: usize = (spill::FLOOR - 1) / 12;

    /// The bytes of the memory of a machine small enough that the hint of a big input is
    /// held by it.
    const LITTLE: u128 = 1024 * 1024 * 1024;

    /// The bytes of the memory of a machine big enough that the hint of an input never is.
    const BIG: u128 = 64 * 1024 * 1024 * 1024;

    /// `sizes_of` returns the sizes of the inputs of `bytes`, one entry for each.
    fn sizes_of(bytes: &[usize]) -> Vec<Option<u64>> {
        bytes.iter().map(|&bytes| Some(bytes as u64)).collect()
    }

    #[test]
    fn a_budget_below_the_buffer_floor_asks_the_memory_of_the_machine_nothing() {
        for total in 1..=BOUND {
            for sizes in [
                sizes_of(&[total]),
                sizes_of(&[total / 2, total - total / 2]),
            ] {
                let hint = file_hint(&sizes).expect("an input of at least one byte");
                assert!(hint < spill::FLOOR, "inputs of {total} bytes");
                let asked = Cell::new(false);
                let with = automatic(&sizes, || {
                    asked.set(true);
                    Some(BIG)
                });
                assert!(
                    !asked.get(),
                    "the hint of inputs of {total} bytes stands below the floor of \
                     {hint}, and the memory of the machine was asked for it"
                );
                let without = automatic(&sizes, || None);
                assert_eq!(with, without, "inputs of {total} bytes");
                assert_eq!(
                    spill::buffer(with, false),
                    spill::buffer(without, false),
                    "the buffer of inputs of {total} bytes"
                );
                assert_eq!(spill::buffer(with, false), spill::FLOOR);
            }
        }
    }

    #[test]
    fn a_budget_above_the_buffer_floor_is_the_tighter_of_the_two_hints() {
        // An input of 64 MiB asks for 768 MiB, above the floor of 8 MiB, so a machine of
        // 1 GiB holds the budget of the run to the quarter of its memory.
        let sizes = sizes_of(&[64 * 1024 * 1024]);
        let asked = Cell::new(false);
        let little = automatic(&sizes, || {
            asked.set(true);
            Some(LITTLE)
        });
        assert!(asked.get(), "the hint of the inputs stands above the floor");
        assert_eq!(little, clamped(LITTLE / 4));
        let big = automatic(&sizes, || Some(BIG));
        assert_eq!(big, file_hint(&sizes).expect("an input of bytes"));
    }

    #[test]
    fn an_input_whose_size_is_not_to_be_had_takes_the_hint_of_the_machine_or_the_fallback() {
        assert_eq!(automatic(&[None], || Some(LITTLE)), clamped(LITTLE / 4));
        assert_eq!(automatic(&[None], || None), FALLBACK);
    }
}
