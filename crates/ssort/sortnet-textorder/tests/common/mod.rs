//! The parts two runs of the key tests share: the reference program, and the three ways
//! of putting lines together and pulling them apart. Every run has the C locale and needs
//! uutils on a Linux system.

use std::path::PathBuf;

use sortnet_testkit::Rng;

/// `uutils` returns the path of the sort of uutils of the machine, which is the release the
/// comparisons of the project stand on.
pub fn uutils() -> PathBuf {
    sortnet_testkit::reference::uutils()
}

/// `letter` returns a byte drawn from `alphabet`.
pub fn letter(rng: &mut Rng, alphabet: &[u8]) -> u8 {
    *rng.pick(alphabet)
}

/// The three ways of putting equal lines next to each other: the default, which falls back
/// on the whole line, `-s`, which keeps the input order of equal keys, and `-u`, which keeps
/// the first line of every run of equal keys.
#[derive(Clone, Copy, PartialEq)]
pub enum Mode {
    /// The whole-line fallback stands.
    Default,
    /// `-s`: the input order of equal keys stands.
    Stable,
    /// `-u`: only the first line of a run of equal keys is kept.
    Unique,
}

/// `report` ends a comparison that parted: the panic names the command line and the seed,
/// counts the lines up to the first difference, and shows eight lines around it. `actual`
/// and `wanted` are the two outputs, each ended by `terminator`.
#[allow(clippy::needless_pass_by_value)]
pub fn report(
    arguments: &[&str],
    seed: u64,
    read: usize,
    terminator: u8,
    actual: &[u8],
    wanted: &[u8],
) -> ! {
    let actual_lines = split(actual, terminator);
    let wanted_lines = split(wanted, terminator);
    let difference = actual_lines
        .iter()
        .zip(&wanted_lines)
        .position(|(a, b)| a != b)
        .unwrap_or_else(|| actual_lines.len().min(wanted_lines.len()));
    let low = difference.saturating_sub(4);
    let high = difference
        .saturating_add(4)
        .min(actual_lines.len())
        .min(wanted_lines.len());
    panic!(
        "{arguments:?} with seed {seed:#x}: line {difference} of {read}\ndrawn {low}..{high}: \
         wanted {:?}, actual {:?}",
        &wanted_lines[low..high],
        &actual_lines[low..high],
    );
}

/// `joined` returns the lines as input for uutils, one line per terminator run.
pub fn joined(lines: &[&[u8]], terminator: u8) -> Vec<u8> {
    let mut input = Vec::new();
    for line in lines {
        input.extend_from_slice(line);
        input.push(terminator);
    }
    input
}

/// `split` returns the lines uutils reads or wrote: one per terminator run. A line that
/// holds the terminator byte itself becomes two lines, here and in uutils alike.
pub fn split(bytes: &[u8], terminator: u8) -> Vec<&[u8]> {
    let mut lines = Vec::new();
    let mut rest = bytes;
    while !rest.is_empty() {
        let end = rest
            .iter()
            .position(|&byte| byte == terminator)
            .unwrap_or(rest.len());
        lines.push(&rest[..end]);
        rest = &rest[end..];
        if !rest.is_empty() {
            rest = &rest[1..];
        }
    }
    lines
}
