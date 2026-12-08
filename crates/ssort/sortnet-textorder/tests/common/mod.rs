//! The parts two runs of the key tests share: the reference program, and the three ways
//! of putting lines together and pulling them apart. Every run has the C locale and needs
//! uutils on a Linux system.

use std::process::Command;

use sortnet_testkit::Rng;

/// `uutils` returns the `sort` of uutils of the machine.
pub fn uutils() -> &'static str {
    ["sort", "uu-sort", "uusort"]
        .into_iter()
        .find(|name| {
            Command::new(name)
                .arg("--version")
                .output()
                .is_ok_and(|output| {
                    String::from_utf8_lossy(&output.stdout).contains("uutils coreutils")
                })
        })
        .expect("these tests need the sort of uutils")
}

/// `letter` returns a byte drawn from `alphabet`.
pub fn letter(rng: &mut Rng, alphabet: &[u8]) -> u8 {
    alphabet[(rng.next_u64() % alphabet.len() as u64) as usize]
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
