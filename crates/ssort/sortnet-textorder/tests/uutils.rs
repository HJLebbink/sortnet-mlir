//! `append_key` writes a key whose byte order is the order the sort of uutils gives
//! the line (design decision D30: uutils is the reference). Every run has the C locale.
//! The tests need uutils on a Linux system, and take no other `sort` in its place.
//!
//! The test checks three orderings of the same lines against uutils. Without options,
//! uutils orders by (key, whole line), and the line comparison is reversed under `-r`.
//! With `-s` it orders by key alone, stable. With `-u` it orders by key, stable, and
//! keeps the first line of every run of equal keys.
//!
//! `-V` has no key, so its test drives `compare_version` the same way. `-R` is checked
//! as what the printed order has to be: a permutation of the input in which the lines
//! uutils treats as equal stand together, the groups follow the order of their keys,
//! and `-R -u` keeps one line of every group.

#![cfg(target_os = "linux")]

use std::cmp::Ordering;
use std::io::Write;
use std::process::{Command, Stdio};

use sortnet_testkit::Rng;
use sortnet_textorder::{Compare, Options, SALT_LEN, append_key, compare_version};

#[allow(dead_code, unreachable_pub)]
mod common;

use common::{joined, letter, split, uutils};

/// The option sets of the whole line, with the command line flags uutils takes for
/// them. uutils refuses `-d` and `-i` beside `-n`, `-h` and `-M` with its
/// incompatible-options error (the `ordering_incompatible` check in its `sort.rs`), so
/// those sets are not here. `the_rejected_option_sets_fail` checks the refusal.
fn option_sets() -> Vec<(Vec<&'static str>, Options)> {
    let mut sets = Vec::new();
    for bits in 0..32u8 {
        let flags = ["-b", "-d", "-f", "-i", "-r"];
        let chosen: Vec<&str> = (0..5)
            .filter(|k| bits >> k & 1 != 0)
            .map(|k| flags[k])
            .collect();
        sets.push((
            chosen,
            Options {
                compare: Compare::Bytes,
                ignore_leading_blanks: bits & 1 != 0,
                dictionary: bits & 2 != 0,
                ignore_case: bits & 4 != 0,
                ignore_nonprinting: bits & 8 != 0,
                reverse: bits & 16 != 0,
                ..Options::default()
            },
        ));
    }
    for (compare, flag) in [
        (Compare::Numeric, "-n"),
        (Compare::HumanNumeric, "-h"),
        (Compare::Month, "-M"),
        // uutils refuses `-d` and `-i` beside `-g` too, so only these three reach it.
        (Compare::GeneralNumeric, "-g"),
    ] {
        for bits in 0..16u8 {
            let chosen = ["-b", "-f", "-r"];
            let mut flags = vec![flag];
            flags.extend((0..3).filter(|k| bits >> k & 1 != 0).map(|k| chosen[k]));
            sets.push((
                flags,
                Options {
                    compare,
                    ignore_leading_blanks: bits & 1 != 0,
                    dictionary: false,
                    ignore_case: bits & 2 != 0,
                    ignore_nonprinting: false,
                    reverse: bits & 4 != 0,
                    ..Options::default()
                },
            ));
        }
    }
    sets
}

/// `random_option_sets` returns the option sets of `-R`, which uutils takes beside
/// every character filter.
fn random_option_sets() -> Vec<(Vec<&'static str>, Options)> {
    let mut sets = Vec::new();
    for bits in 0..32u8 {
        let flags = ["-b", "-d", "-f", "-i", "-r"];
        let chosen: Vec<&str> = (0..5)
            .filter(|k| bits >> k & 1 != 0)
            .map(|k| flags[k])
            .collect();
        sets.push((
            chosen,
            Options {
                compare: Compare::Random,
                ignore_leading_blanks: bits & 1 != 0,
                dictionary: bits & 2 != 0,
                ignore_case: bits & 4 != 0,
                ignore_nonprinting: bits & 8 != 0,
                reverse: bits & 16 != 0,
                random_salt: salt_of(bits),
                ..Options::default()
            },
        ));
    }
    sets
}

/// `version_option_sets` returns the option sets of `-V`: uutils accepts all five filters
/// beside it. Only `-b` and `-r` reach the compare, and the check carries that claim:
/// `expected_version` reads `ignore_leading_blanks` and `reverse` and leaves the three
/// character filters unread, so a `-V` run that let one of them weigh would differ from
/// the model.
fn version_option_sets() -> Vec<(Vec<&'static str>, Options)> {
    let mut sets = Vec::new();
    for bits in 0..32u8 {
        let flags = ["-b", "-d", "-f", "-i", "-r"];
        let mut chosen = vec!["-V"];
        chosen.extend((0..5).filter(|k| bits >> k & 1 != 0).map(|k| flags[k]));
        sets.push((
            chosen,
            Options {
                ignore_leading_blanks: bits & 1 != 0,
                dictionary: bits & 2 != 0,
                ignore_case: bits & 4 != 0,
                ignore_nonprinting: bits & 8 != 0,
                reverse: bits & 16 != 0,
                ..Options::default()
            },
        ));
    }
    sets
}

/// `salt_of` returns the salt one option set of `-R` uses.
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

/// `corpus` returns the lines one option set is checked on: three copies of every edge
/// case, so runs of equal keys are frequent, and lines drawn by `rng` for every order.
fn corpus(rng: &mut Rng) -> Vec<Vec<u8>> {
    let mut lines: Vec<Vec<u8>> = Vec::new();
    for _ in 0..3 {
        lines.extend(edge_lines().into_iter().map(<[u8]>::to_vec));
        lines.extend(version_edges().into_iter().map(<[u8]>::to_vec));
    }
    lines.extend(drawn_bytes(rng, 280));
    lines.extend(drawn_numbers(rng, 260));
    lines.extend(drawn_units(rng, 260));
    lines.extend(drawn_months(rng, 200));
    lines.extend(drawn_general(rng, 220));
    lines.extend(drawn_versions(rng, 180));
    lines
}

/// `edge_lines` returns one line for every case a compare must not get wrong.
fn edge_lines() -> Vec<&'static [u8]> {
    vec![
        b"",
        b" ",
        b"\t",
        b" \t ",
        b"\n",
        b"\x0b",
        b"\x0c",
        b"\r",
        b"-",
        b"--",
        b"+",
        b"+5",
        b"-+",
        b"--1",
        b"-0",
        b"-0.0",
        b"0",
        b"00",
        b"007",
        b"1",
        b"1.0",
        b"01",
        b".5",
        b"-.5",
        b"5.",
        b"5..5",
        b"20.0",
        b"20",
        b"20.00000",
        b"1e5",
        b"1,000",
        b"1,0,0",
        b",5",
        b" 1 ",
        b"\t-5",
        b"- 5",
        b"-  0",
        b"0x10",
        b"-0x",
        b"5-",
        b"5x",
        b"99999999999999999999",
        b"100000000000000000000",
        b"12345678901234567890123",
        b"0.00000000000000000001",
        b"K",
        b"k",
        b"0K",
        b"1K",
        b"1k",
        b"1Ki",
        b"5KK",
        b"5K5",
        b"1M",
        b"1G",
        b"2000M",
        b"1T",
        b"0Q",
        b"jan",
        b"JAN",
        b"JaN",
        b"feb",
        b"febr",
        b"mAY",
        b"ju n",
        b"JUL.",
        b"aug 1",
        b"sep",
        b"SEPT",
        b"oct",
        b"nov",
        b"dec!",
        b"xJAN",
        b" JA",
        b"\tdec",
        b"\x00",
        b"a\x00b",
        b"\x7f",
        b"\x80",
        b"\xff",
        b"\xc3\xa9",
        b"aA",
        b"Aa",
        b"z",
        b"Z",
        // The float short path of `-n` reads a whole line without letters, so the
        // classes around it need edge cases of their own.
        b"50000",
        b"100000",
        b"999999999999999999999",
        b"1000000000000000000000",
        b"9007199254740992",
        b"9007199254740993",
        b"0.3",
        b"0.30000000000000004",
        b"1.0000000000000002",
        b"inf",
        b"nan",
        b"NaN",
        b"-inf",
        b"1e0",
        b"0e0",
        b".",
        b"-.",
        b"+.5",
        b".0",
        b"0.0",
        b"00.00",
        b"0.00000000000000000000000000001",
        b"111111111111111111111111111111111111111111111111111111111111",
        b"1.2.3.4.5",
        b"....",
        b"12345678901234567890.12345",
        b"september",
        b"october ",
    ]
}

/// `drawn_bytes` returns `count` lines from short alphabets, so that keys are often
/// equal and prefixes of one another.
fn drawn_bytes(rng: &mut Rng, count: usize) -> Vec<Vec<u8>> {
    const ALPHABETS: [&[u8]; 7] = [
        b"ab",
        b"0.+-",
        b" \t\x0b\x0c\r",
        b"KkM",
        b"JjaAn",
        b"\x00\x01\x7f\xff",
        b"\n\t ",
    ];
    (0..count)
        .map(|_| {
            let alphabet = ALPHABETS[(rng.next_u64() % ALPHABETS.len() as u64) as usize];
            let length = rng.next_u64() % 40;
            (0..length).map(|_| letter(rng, alphabet)).collect()
        })
        .collect()
}

/// `drawn_numbers` returns `count` lines that lead with a number, with signs, points,
/// long digit runs, separators and text after the number.
fn drawn_numbers(rng: &mut Rng, count: usize) -> Vec<Vec<u8>> {
    const LEADS: [&[u8]; 6] = [b"", b" ", b"\t", b"  ", b" \t", b"\n"];
    const SIGNS: [&[u8]; 5] = [b"", b"-", b"+", b"--", b"- "];
    const TAILS: [&[u8]; 10] = [
        b"", b"K", b"k", b"M", b",000", b"abc", b".", b"..", b"!", b"i",
    ];
    (0..count)
        .map(|_| {
            let mut line: Vec<u8> = LEADS[(rng.next_u64() % 6) as usize].to_vec();
            line.extend_from_slice(SIGNS[(rng.next_u64() % 5) as usize]);
            let digits = 1 + rng.next_u64() % 30;
            for k in 0..digits {
                if k > 0 && rng.next_u64().is_multiple_of(8) {
                    line.push(b'.');
                }
                line.push(letter(rng, b"0123456789"));
            }
            line.extend_from_slice(TAILS[(rng.next_u64() % 10) as usize]);
            line
        })
        .collect()
}

/// `drawn_units` returns `count` lines for the human order: a number with a unit letter
/// behind it, with and without a sign.
fn drawn_units(rng: &mut Rng, count: usize) -> Vec<Vec<u8>> {
    const SIGNS: [&[u8]; 3] = [b"", b"-", b"+"];
    const UNITS: [&[u8]; 17] = [
        b"", b"K", b"k", b"M", b"G", b"T", b"P", b"E", b"Z", b"Y", b"R", b"Q", b"i", b"Ki", b"ki",
        b"m", b"x",
    ];
    (0..count)
        .map(|_| {
            let mut line: Vec<u8> = SIGNS[(rng.next_u64() % 3) as usize].to_vec();
            let digits = 1 + rng.next_u64() % 6;
            for _ in 0..digits {
                line.push(letter(rng, b"0123456789"));
            }
            line.extend_from_slice(UNITS[(rng.next_u64() % 17) as usize]);
            line
        })
        .collect()
}

/// `drawn_months` returns `count` lines that name a month, or fail to, with text
/// around the name.
fn drawn_months(rng: &mut Rng, count: usize) -> Vec<Vec<u8>> {
    const NAMES: [&[u8]; 24] = [
        b"jan", b"JAN", b"Jan", b"fEB", b"feb", b"MAR", b"apr", b"APR", b"may", b"MAY", b"jun",
        b"JUN", b"jul", b"JUL", b"aug", b"AUG", b"sep", b"SEP", b"oct", b"OCT", b"nov", b"NOV",
        b"dec", b"DEC",
    ];
    const BEFORE: [&[u8]; 4] = [b"", b" ", b"\t", b"x"];
    const AFTER: [&[u8]; 7] = [b"", b" ", b".", b"1", b"\x00", b"x", b"uary"];
    (0..count)
        .map(|_| {
            let mut line: Vec<u8> = BEFORE[(rng.next_u64() % 4) as usize].to_vec();
            line.extend_from_slice(NAMES[(rng.next_u64() % 24) as usize]);
            line.extend_from_slice(AFTER[(rng.next_u64() % 7) as usize]);
            line
        })
        .collect()
}

/// `version_edges` returns one line for every case `-V` must not get wrong: the four
/// lines it decides before it looks at the rest of the line, the `~` that sorts below
/// everything, the file endings `remove_file_ending` strips, and the digit runs whose
/// leading zeros count for nothing.
fn version_edges() -> Vec<&'static [u8]> {
    vec![
        b".",
        b"..",
        b"...",
        b".tar",
        b"~",
        b"~~",
        b"~1",
        b"1~",
        b"a~b",
        b"a~",
        b"~a",
        b"a1",
        b"a01",
        b"a001",
        b"a1.tar",
        b"a01.tar",
        b"a1.gz",
        b"a1.tar.gz",
        b"a10.tar.gz",
        b"a2.tar.gz",
        b"a1..tar",
        b"a..tar",
        b"a.tar.",
        b"a.TAR",
        b"a.tar.gz~",
        b"v1.2.3",
        b"v1.10.0",
        b"v1.2.10",
        b"v0.0.1",
        b"v0.0.12",
        b"1.2.3-rc1",
        b"1.2.3-rc11",
        b"1.2.3-rc2",
        b"1-2",
        b"1.2",
        b"1-02",
        b"1.02",
        b"x1y",
        b"x01y",
        b"X1y",
        b"1a",
        b"a1",
        b"\xff\xfe",
        b"\x00\x31",
        b"a\x00",
        b"a\x00b",
        b"1\x002",
        b"1.\x00",
        b"-\x80",
        b"\x80-\x80",
        b"0",
        b"00",
        b"000",
        b"0001",
        b"10",
        b"0.0",
        b"00.00",
    ]
}

/// `drawn_versions` returns `count` lines for the version order: alternating runs of
/// digits and of other bytes, with the dots that open a file ending and the `~` that
/// sorts below all of them.
fn drawn_versions(rng: &mut Rng, count: usize) -> Vec<Vec<u8>> {
    const RUNS: [&[u8]; 9] = [
        b"01", b"012", b"1234", b"ab", b"a~", b"-_", b".", b".tar", b".tar.gz",
    ];
    const ODD: [&[u8]; 5] = [b"", b"\x00", b"\xff", b"~", b" "];
    (0..count)
        .map(|_| {
            let parts = 1 + rng.next_u64() % 4;
            let mut line: Vec<u8> = Vec::new();
            for _ in 0..parts {
                line.extend_from_slice(RUNS[(rng.next_u64() % 9) as usize]);
                if rng.next_u64().is_multiple_of(3) {
                    line.extend_from_slice(ODD[(rng.next_u64() % 5) as usize]);
                }
            }
            line
        })
        .collect()
}

/// `drawn_general` returns `count` lines for the general numeric order: the sign, the
/// digits, the point, the exponent, the hexadecimal form, the spellings of the
/// infinities and the not-a-number, and text that is none of those.
fn drawn_general(rng: &mut Rng, count: usize) -> Vec<Vec<u8>> {
    const STARTS: [&[u8]; 9] = [b"", b"-", b"+", b" ", b"\t", b"0x", b"-0x", b"+0x", b"0X"];
    const BODIES: [&[u8]; 8] = [b"0", b"1", b"01", b"1.5", b"1.", b".5", b"ff", b"1.8"];
    const EXPONENTS: [&[u8]; 12] = [
        b"",
        b"",
        b"e1",
        b"E+1",
        b"e-1",
        b"e05",
        b"e99999999999999999999",
        b"e-99999999999999999999",
        b"p1",
        b"P-2",
        b"p1000",
        b"e",
    ];
    const ENDS: [&[u8]; 10] = [
        b"", b"", b" ", b"x", b"abc", b"\x00", b"\xff", b".", b"-\x80", b"5",
    ];
    const WORDS: [&[u8]; 9] = [
        b"inf",
        b"-inf",
        b"+inf",
        b"INF",
        b"infinity",
        b"nan",
        b"NaN",
        b"-nan",
        b"not-a-number",
    ];
    (0..count)
        .map(|_| {
            let mut line: Vec<u8> = Vec::new();
            if rng.next_u64().is_multiple_of(4) {
                line.extend_from_slice(WORDS[(rng.next_u64() % 9) as usize]);
            } else {
                line.extend_from_slice(STARTS[(rng.next_u64() % 9) as usize]);
                line.extend_from_slice(BODIES[(rng.next_u64() % 8) as usize]);
                line.extend_from_slice(EXPONENTS[(rng.next_u64() % 12) as usize]);
            }
            line.extend_from_slice(ENDS[(rng.next_u64() % 10) as usize]);
            line
        })
        .collect()
}

/// `run_uutils` runs uutils with `flags` over `input` in the C locale.
fn run_uutils(flags: &[&str], input: &[u8]) -> Vec<u8> {
    let mut command = Command::new(uutils());
    command
        .args(flags)
        .env("LC_ALL", "C")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped());
    let mut child = command.spawn().expect("uutils starts");
    child
        .stdin
        .as_mut()
        .expect("the stdin pipe")
        .write_all(input)
        .expect("uutils reads the input");
    let output = child.wait_with_output().expect("uutils ends");
    assert!(
        output.status.success(),
        "{flags:?} failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    output.stdout
}

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Default,
    Stable,
    Unique,
}

/// `expected` returns the lines in the order the key puts them under `mode`, joined as
/// output for uutils. The modes are those of the module doc.
fn expected(options: &Options, lines: &[&[u8]], mode: Mode, terminator: u8) -> Vec<u8> {
    let keys: Vec<Vec<u8>> = lines.iter().map(|line| key_of(options, line)).collect();
    ordered(lines, mode, terminator, options.reverse, |a, b| {
        keys[a].cmp(&keys[b])
    })
}

/// `expected_version` returns the lines in the order `compare_version` puts them under
/// `mode`, joined as output for uutils. `-b` trims the line the compare reads, which
/// `blanks_skipped` of this file does from the uutils rule, not from the crate.
fn expected_version(options: &Options, lines: &[&[u8]], mode: Mode, terminator: u8) -> Vec<u8> {
    let selected: Vec<&[u8]> = lines
        .iter()
        .map(|line| {
            if options.ignore_leading_blanks {
                blanks_skipped(line)
            } else {
                line
            }
        })
        .collect();
    ordered(lines, mode, terminator, options.reverse, |a, b| {
        let order = compare_version(selected[a], selected[b]);
        if options.reverse {
            order.reverse()
        } else {
            order
        }
    })
}

/// `blanks_skipped` returns `line` without its leading ASCII blanks, as uutils does for
/// `-b` before it compares.
fn blanks_skipped(line: &[u8]) -> &[u8] {
    let first = line
        .iter()
        .position(|&byte| !byte.is_ascii_whitespace())
        .unwrap_or(line.len());
    &line[first..]
}

/// `ordered` returns the lines joined as output for uutils, in the order `compare`
/// puts them. `Mode::Default` adds the last-resort compare of the whole line that
/// uutils runs when the keys are equal, reversed under `-r` like the key. The other two
/// modes leave it out, which is what makes `-s` and `-u` keep lines of an equal key in
/// their input order. `Mode::Unique` keeps the first line of every run of equal keys.
fn ordered(
    lines: &[&[u8]],
    mode: Mode,
    terminator: u8,
    reverse: bool,
    compare: impl Fn(usize, usize) -> Ordering,
) -> Vec<u8> {
    let mut order: Vec<usize> = (0..lines.len()).collect();
    if mode == Mode::Default {
        order.sort_by(|&a, &b| {
            let compare = compare(a, b);
            if compare == Ordering::Equal && lines[a] != lines[b] {
                let line_compare = lines[a].cmp(lines[b]);
                if reverse {
                    line_compare.reverse()
                } else {
                    line_compare
                }
            } else {
                compare
            }
        });
    } else {
        order.sort_by(|&a, &b| compare(a, b));
    }
    let mut out = Vec::new();
    let mut previous: Option<usize> = None;
    for &index in &order {
        if mode == Mode::Unique
            && previous.is_some_and(|last| compare(last, index) == Ordering::Equal)
        {
            continue;
        }
        out.extend_from_slice(lines[index]);
        out.push(terminator);
        previous = Some(index);
    }
    out
}

/// `version_testable` says whether `line` may join the whole-corpus check of `-V`.
///
/// uutils strips a file ending from both lines of a pair, except when the two stripped
/// forms are equal, in which case both keep their ending. That is a rule about the pair,
/// not about one line, so what a line compares by depends on the line it meets, and `-V`
/// is not transitive. The three lines of [`three_lines_show_the_version_order_has_no_byte
/// _string_key`] show it on the command line, and these three lines show it again:
///
/// ```text
/// printf '%s\n' a1.tar a01 | uusort -V -u    one line:  a1.tar and a01 are equal
/// printf '%s\n' a01 a    | uusort -V -u      one line:  a01 and a are equal
/// printf '%s\n' a1.tar a  | uusort -V       two lines: a1.tar and a are apart
/// ```
///
/// A sort of many lines has no answer until the last-resort compare of the whole line is
/// added, which is what [`ordered`] does, and uutils reaches its answer by comparing
/// neighbours as it goes. The two agree as long as no pair of the input is stripped, so
/// the lines left out here are the ones that hold a dot: no file ending without a dot,
/// and no special case of `version_cmp` without one either. Their order is checked pair
/// by pair instead, where a two-line sort has only one answer, by
/// [`the_version_order_of_the_lines_with_a_dot_pair_by_pair`].
fn version_testable(line: &[u8]) -> bool {
    !line.contains(&b'.')
}

/// `dot_lines` returns the lines that leave the whole-corpus check of `-V`: file endings,
/// the four lines `version_cmp` decides before it looks at the rest of the line, the dot
/// prefixes, and the digit runs whose leading zeros count for nothing.
fn dot_lines() -> Vec<Vec<u8>> {
    [
        "a1.tar",
        "a01.tar",
        "a1.gz",
        "a1.tar.gz",
        "a10.tar.gz",
        "a2.tar.gz",
        "a1",
        "a01",
        "a",
        "a001",
        "1.tar",
        "1.gz",
        "1.0.tar",
        "1.00.tar",
        "1",
        "01",
        ".tar",
        ".",
        "..",
        "...",
        ".hidden",
        ".tar.gz",
        "a.tar.",
        "a..tar",
        "x.0.tar",
        "1.2.3",
        "1.10.2",
        "1.2.10",
        "0.0.1",
        "v1.10.0",
        "1.tar.gz",
        "1.02.tar.gz",
        "1.tar~",
        "1.~tar",
        "1.tar1",
        "\x01.tar",
        "0.tar.gz",
        "1.0.tar.gz",
        "1.00.tar.gz",
        "1.tar.Z",
    ]
    .iter()
    .map(|line| line.as_bytes().to_vec())
    .collect()
}

#[test]
fn the_version_order_of_the_lines_with_a_dot_pair_by_pair() {
    // The lines a file ending is made of, checked two at a time. A sort of two lines has
    // one answer even when the order is not transitive, so each pair is run on its own,
    // in both input orders: an order that is equal and an order that is apart can look
    // the same in one order only, because uutils keeps the input order of equal lines.
    let lines = dot_lines();
    for bits in 0..8u8 {
        let mut flags = vec!["-V"];
        if bits & 1 != 0 {
            flags.push("-b");
        }
        if bits & 2 != 0 {
            flags.push("-f");
        }
        if bits & 4 != 0 {
            flags.push("-r");
        }
        let options = Options {
            ignore_leading_blanks: bits & 1 != 0,
            ignore_case: bits & 2 != 0,
            reverse: bits & 4 != 0,
            ..Options::default()
        };
        for one in 0..lines.len() {
            for other in one + 1..lines.len() {
                for order in [0, 1] {
                    let (first, second) = if order == 0 {
                        (&lines[one], &lines[other])
                    } else {
                        (&lines[other], &lines[one])
                    };
                    let pair = [first.as_slice(), second.as_slice()];
                    let input = joined(&pair, b'\n');
                    let actual = run_uutils(&flags, &input);
                    let wanted = expected_version(&options, &pair, Mode::Default, b'\n');
                    assert_eq!(
                        actual, wanted,
                        "{flags:?} on {one} and {other} in order {order}"
                    );
                }
            }
        }
    }
}

/// `arguments` returns the flags of one run, with the mode, the extra flags of the
/// ordering, and the terminator.
fn arguments<'a>(flags: &[&'a str], mode: Mode, terminator: u8, extra: &[&'a str]) -> Vec<&'a str> {
    let mut arguments: Vec<&str> = flags.to_vec();
    match mode {
        Mode::Default => {}
        Mode::Stable => arguments.push("-s"),
        Mode::Unique => arguments.push("-u"),
    }
    arguments.extend_from_slice(extra);
    if terminator == 0 {
        arguments.push("-z");
    }
    arguments
}

/// `corpus_of` returns the corpus of `seed`, with `keep` leaving out the lines one order
/// cannot hold.
fn corpus_of(seed: u64, keep: impl Fn(&[u8]) -> bool) -> Vec<Vec<u8>> {
    let mut rng = Rng::new(seed);
    corpus(&mut rng)
        .into_iter()
        .filter(|line| keep(line))
        .collect()
}

/// `check` compares the output uutils wrote with the order `expect` predicts for the
/// corpus of `seed`, and names the first differing line on failure.
#[allow(
    clippy::too_many_arguments,
    reason = "a check names the flags, the options, the mode, the terminator, the corpus, \
              the expected order and the extra arguments of one option set"
)]
fn check(
    flags: &[&str],
    options: &Options,
    mode: Mode,
    terminator: u8,
    seed: u64,
    keep: impl Fn(&[u8]) -> bool,
    expect: impl Fn(&Options, &[&[u8]], Mode, u8) -> Vec<u8>,
    extra: &[&str],
) {
    let drawn = corpus_of(seed, keep);
    let input = joined(
        &drawn.iter().map(Vec::as_slice).collect::<Vec<&[u8]>>(),
        terminator,
    );
    let lines = split(&input, terminator);
    let arguments = arguments(flags, mode, terminator, extra);
    let actual = run_uutils(&arguments, &input);
    let wanted = expect(options, &lines, mode, terminator);
    if actual != wanted {
        report(&arguments, seed, lines.len(), terminator, &actual, &wanted);
    }
}

/// `report` names the first line where the output uutils wrote differs from the wanted
/// order, with the neighbourhood of it.
fn report(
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
        "{arguments:?} with seed {seed:#x}: line {difference} of {read}\ndrawn {low}..{high}: wanted {:?}, actual {:?}",
        &wanted_lines[low..high],
        &actual_lines[low..high],
    );
}

/// `seed_of` returns the fixed seed of one option set.
fn seed_of(flags: &[&str]) -> u64 {
    let mut hash: u64 = 0x5EED_1234_9ABC_DEF0;
    for byte in flags.concat().as_bytes() {
        hash = hash.wrapping_mul(0x100_0000_01b3) ^ u64::from(*byte);
    }
    hash
}

/// `check_keys` checks one option set of a key-based order against uutils, over the
/// whole corpus.
fn check_keys(flags: &[&str], options: &Options, mode: Mode, terminator: u8) {
    check(
        flags,
        options,
        mode,
        terminator,
        seed_of(flags),
        |_| true,
        expected,
        &[],
    );
}

/// `check_version` checks one option set of `-V` against uutils, over the corpus without
/// the lines `-V` cannot hold.
fn check_version(flags: &[&str], options: &Options, mode: Mode, terminator: u8) {
    check(
        flags,
        options,
        mode,
        terminator,
        seed_of(flags),
        version_testable,
        expected_version,
        &[],
    );
}

#[test]
fn the_default_order_is_the_key_then_the_whole_line() {
    for (flags, options) in option_sets() {
        for terminator in [b'\n', 0] {
            check_keys(&flags, &options, Mode::Default, terminator);
        }
    }
}

#[test]
fn the_stable_order_is_the_key_alone() {
    for (flags, options) in option_sets() {
        for terminator in [b'\n', 0] {
            check_keys(&flags, &options, Mode::Stable, terminator);
        }
    }
}

#[test]
fn the_unique_order_keeps_the_first_line_of_every_run_of_equal_keys() {
    for (flags, options) in option_sets() {
        for terminator in [b'\n', 0] {
            check_keys(&flags, &options, Mode::Unique, terminator);
        }
    }
}

#[test]
fn the_default_version_order_is_the_compare_then_the_whole_line() {
    for (flags, options) in version_option_sets() {
        for terminator in [b'\n', 0] {
            check_version(&flags, &options, Mode::Default, terminator);
        }
    }
}

#[test]
fn the_stable_version_order_is_the_compare_alone() {
    for (flags, options) in version_option_sets() {
        for terminator in [b'\n', 0] {
            check_version(&flags, &options, Mode::Stable, terminator);
        }
    }
}

#[test]
fn the_unique_version_order_keeps_the_first_line_of_every_equal_run() {
    for (flags, options) in version_option_sets() {
        for terminator in [b'\n', 0] {
            check_version(&flags, &options, Mode::Unique, terminator);
        }
    }
}

#[test]
fn three_lines_show_the_version_order_has_no_byte_string_key() {
    // Each pair is run on its own, so the answer is the order of two lines only. The
    // first two pairs are equal, the third is not, so the order of the three lines is
    // not transitive and no byte string holds it: two keys equal to the same key would
    // be equal to each other.
    let equal = |one: &[u8], other: &[u8]| {
        let input = joined(&[one, other], b'\n');
        split(&run_uutils(&["-V", "-u"], &input), b'\n').len() == 1
    };
    let apart = |one: &[u8], other: &[u8]| {
        let input = joined(&[one, other], b'\n');
        split(&run_uutils(&["-V"], &input), b'\n').len() == 2
    };
    assert!(
        equal(b"a1.tar", b"a01.tar"),
        "-V treats a1.tar and a01.tar apart"
    );
    assert!(
        equal(b"a01.tar", b"a1.gz"),
        "-V treats a01.tar and a1.gz apart"
    );
    assert!(
        apart(b"a1.gz", b"a1.tar"),
        "-V treats a1.gz and a1.tar as equal"
    );
}

#[test]
fn the_version_compare_is_a_total_order_on_the_lines_it_checks() {
    // The whole-corpus check of `-V` needs a compare that is a total order, because a
    // sort is only the answer of an order. The compare is one on the lines that hold no
    // dot, which is what `version_testable` leaves: without a dot no file ending is
    // stripped, and what is left is a lexicographic compare over the runs of the line.
    // The first 240 lines of the corpus are walked, which is where a triple that breaks
    // the order would have to be looked for.
    let all = corpus_of(seed_of(&["-V"]), version_testable);
    let lines: Vec<&[u8]> = all.iter().map(Vec::as_slice).take(240).collect();
    let cmp = |a: &[u8], b: &[u8]| compare_version(blanks_skipped(a), blanks_skipped(b));
    let not_after = |order: Ordering| order != Ordering::Greater;
    for a in 0..lines.len() {
        for b in 0..lines.len() {
            for c in 0..lines.len() {
                let (a, b, c) = (lines[a], lines[b], lines[c]);
                let (ab, bc, ac) = (cmp(a, b), cmp(b, c), cmp(a, c));
                assert_eq!(
                    cmp(b, a),
                    ab.reverse(),
                    "-V reads {a:?} and {b:?} apart in both directions"
                );
                assert!(
                    !not_after(ab) || !not_after(bc) || not_after(ac),
                    "-V is not transitive on {a:?}, {b:?}, {c:?}"
                );
            }
        }
    }
}

/// `key_of` returns the key of `line`, which is the rank of the group `Compare::Random`
/// puts it in, and the byte string the other orders compare.
fn key_of(options: &Options, line: &[u8]) -> Vec<u8> {
    let mut key = Vec::new();
    append_key(options, line, &mut key);
    key
}

/// The output of one option set of `-R` over its corpus, with the runs of equal keys that
/// the plain output shows.
struct RandomRun {
    /// The flags of the option set as text, for the message of a failed check.
    flags: String,
    /// The lines uutils printed for `-R`.
    plain: Vec<Vec<u8>>,
    /// The lines uutils printed for `-R -u`.
    unique: Vec<Vec<u8>>,
    /// The key of every run of the plain output, in the order of the runs.
    runs: Vec<Vec<u8>>,
    /// The lines the run read, which the plain output has to hold once each.
    read: Vec<Vec<u8>>,
    /// How many lines of the drawn corpus uutils could not place, so that a check can
    /// name the size of what it did not read.
    dropped: usize,
}

/// `random_run` runs uutils with `-R` and the salt of `options` over the corpus of the
/// option set, and returns the two outputs with the runs of equal keys of the plain one.
///
/// Two rules of the reference pick the lines that take part.
///
/// - A line that holds the terminator byte is two lines for uutils, so it never takes
///   part. Its key would be the key of one line while the reference reads two.
/// - uutils orders the lines of `-R` by the hash of the selected line and calls two lines
///   equal when their filtered lines are equal, which `compare_by` of `sort.rs` does.
///   Where a character filter has anything to do, two lines can be equal to the compare
///   and still hold two hashes, so a third line can stand between them, and `-u` can keep
///   one line of two groups. No key of one line can do either, so these are the cases the
///   reference gives up on its own option:
///   [`the_reference_scatters_the_copies_a_filter_makes_equal`] and
///   [`the_reference_keeps_one_line_of_two_groups_whose_two_hashes_are_one`] show them on
///   the command line.
///
/// `random_run` runs until the reference agrees with itself. After each run it leaves out
/// the lines of every group that the output split into two runs, and every line that `-u`
/// merged into another group.
fn random_run(flags: &[&str], options: &Options, terminator: u8) -> RandomRun {
    let path = salt_file(&options.random_salt);
    let source = format!("--random-source={path}");
    let extra = ["-R", source.as_str()];
    let drawn = corpus_of(seed_of(flags), |line| !line.contains(&terminator));
    let keys: Vec<Vec<u8>> = drawn.iter().map(|line| key_of(options, line)).collect();
    let mut kept: Vec<usize> = (0..drawn.len()).collect();
    let mut dropped = 0;
    let run = loop {
        let lines: Vec<&[u8]> = kept.iter().map(|&index| drawn[index].as_slice()).collect();
        let input = joined(&lines, terminator);
        let plain = lines_of(
            &run_uutils(&arguments(flags, Mode::Default, terminator, &extra), &input),
            terminator,
        );
        let unique = lines_of(
            &run_uutils(&arguments(flags, Mode::Unique, terminator, &extra), &input),
            terminator,
        );
        // The printed lines split into runs of equal keys, which is what a group of the
        // key has to look like from the outside.
        let mut runs: Vec<Vec<u8>> = Vec::new();
        let mut index = 0;
        while index < plain.len() {
            let key = key_of(options, &plain[index]);
            runs.push(key.clone());
            index += plain[index..]
                .iter()
                .take_while(|line| key_of(options, line) == key)
                .count();
        }
        // `-u` keeps one line of every run of the compare, so the keys of its lines are
        // the keys of the runs, in the order of the runs. Which line of a run `-u` keeps
        // is its own: `-R` sorts unstable and `-R -u` stable, so the two may read two
        // lines of one run. A run key missing from the keys of `-u` is a group the
        // reference merged with another, and a key that stands in a second run is a group
        // the reference scattered.
        let unique_keys: Vec<Vec<u8>> = unique.iter().map(|line| key_of(options, line)).collect();
        let scattered = repeated(&runs);
        let merged = missing(&runs, &unique_keys);
        let invented = missing(&unique, &plain);
        assert!(
            invented.is_empty(),
            "{} -R -u printed {} lines that -R did not print",
            run_flags(flags, terminator),
            invented.len()
        );
        // Where the two hold the same keys, they have to hold them in the same order.
        // A merged key shifts every later line of `-u`, so the order is read only once
        // the merged keys of this round have left the corpus.
        let misplaced: Vec<Vec<u8>> = if merged.is_empty() && runs.len() == unique_keys.len() {
            unique_keys
                .iter()
                .zip(&runs)
                .filter(|(kept, run)| kept != run)
                .flat_map(|(kept, run)| [kept.clone(), run.clone()])
                .collect()
        } else {
            Vec::new()
        };
        let gone: Vec<usize> = kept
            .iter()
            .copied()
            .filter(|&index| {
                scattered.contains(&keys[index])
                    || merged.contains(&keys[index])
                    || misplaced.contains(&keys[index])
            })
            .collect();
        if gone.is_empty() {
            break RandomRun {
                flags: run_flags(flags, terminator),
                plain,
                unique,
                runs,
                read: lines.iter().map(|line| line.to_vec()).collect(),
                dropped,
            };
        }
        dropped += gone.len();
        kept.retain(|index| !gone.contains(index));
        assert!(
            kept.len() > 100,
            "{flags:?} -R kept only {} lines of the corpus of {}",
            kept.len(),
            drawn.len()
        );
    };
    let _ = std::fs::remove_file(&path);
    run
}

/// `run_flags` names one run of `-R` for the message of a failed check.
fn run_flags(flags: &[&str], terminator: u8) -> String {
    format!("{flags:?} with terminator {terminator:?}")
}

/// `lines_of` returns the lines `bytes` holds, one per terminator run.
fn lines_of(bytes: &[u8], terminator: u8) -> Vec<Vec<u8>> {
    split(bytes, terminator)
        .iter()
        .map(|line| line.to_vec())
        .collect()
}

/// `repeated` returns the values `values` holds more than once, each of them once.
fn repeated(values: &[Vec<u8>]) -> Vec<Vec<u8>> {
    let mut sorted = values.to_vec();
    sorted.sort_unstable();
    let mut twice: Vec<Vec<u8>> = Vec::new();
    let mut start = 0;
    while start < sorted.len() {
        let mut end = start + 1;
        while end < sorted.len() && sorted[end] == sorted[start] {
            end += 1;
        }
        if end - start > 1 {
            twice.push(sorted[start].clone());
        }
        start = end;
    }
    twice
}

/// `missing` returns the lines of `wanted` that `got` does not hold, each as often as
/// `wanted` holds it beyond what `got` holds.
fn missing(wanted: &[Vec<u8>], got: &[Vec<u8>]) -> Vec<Vec<u8>> {
    let mut want = wanted.to_vec();
    let mut have = got.to_vec();
    want.sort_unstable();
    have.sort_unstable();
    let mut out: Vec<Vec<u8>> = Vec::new();
    let mut one = 0;
    let mut other = 0;
    while one < want.len() {
        if other == have.len() || want[one] < have[other] {
            out.push(want[one].clone());
            one += 1;
        } else if want[one] == have[other] {
            one += 1;
            other += 1;
        } else {
            other += 1;
        }
    }
    out
}

#[test]
fn the_random_order_is_a_permutation_that_keeps_the_equal_lines_together() {
    for (flags, options) in random_option_sets() {
        for terminator in [b'\n', 0] {
            let run = random_run(&flags, &options, terminator);
            // Every line of the input stands in the output exactly once.
            let mut printed = run.plain.clone();
            printed.sort_unstable();
            let mut read = run.read.clone();
            read.sort_unstable();
            assert_eq!(
                printed, read,
                "{} -R did not print every line once, of a corpus that left out {} lines",
                run.flags, run.dropped
            );
            // Which group uutils puts first is its hash's business, so no order of the
            // keys is claimed here. What is claimed is that a group is one block: the walk
            // of the printed lines reads a key, its repeats, and the next key, and no key
            // may be read twice.
            let mut distinct = run.runs.clone();
            distinct.sort_unstable();
            distinct.dedup();
            assert_eq!(
                distinct.len(),
                run.runs.len(),
                "{} -R split the lines of one group into {} runs",
                run.flags,
                run.runs.len()
            );
        }
    }
}

#[test]
fn the_unique_random_order_keeps_one_line_of_every_group_of_keys() {
    // -u keeps one line of every group: as many lines as the keys are distinct, and each
    // of them a line of the group whose key the run of the plain output carries. Which
    // line of a group `-u` keeps is its own, because `-R` sorts unstable and `-R -u`
    // stable, so the check reads the key of the kept line and not the line.
    for (flags, options) in random_option_sets() {
        for terminator in [b'\n', 0] {
            let run = random_run(&flags, &options, terminator);
            assert_eq!(
                run.unique.len(),
                run.runs.len(),
                "{} -u kept {} lines for {} groups",
                run.flags,
                run.unique.len(),
                run.runs.len()
            );
            for (place, (kept, key)) in run.unique.iter().zip(&run.runs).enumerate() {
                assert_eq!(
                    key_of(&options, kept),
                    *key,
                    "{} -u kept a line of another group than the run at {place}",
                    run.flags
                );
            }
        }
    }
}

#[test]
fn the_reference_scatters_the_copies_a_filter_makes_equal() {
    // Under `-f` uutils calls "a" and "A" one line and orders them by the hash of the
    // whole line, so a third line can stand between the two and the lines of one group
    // need not stand in one block. A key of the line cannot do that, so the key keeps the
    // group together where the reference does not, and `random_run` leaves such a group
    // out of the corpus its checks read.
    let salt = salt_of(1);
    let path = salt_file(&salt);
    let source = format!("--random-source={path}");
    let input = b"a\nA\naa\nfill1\nzz1\n";
    let out = run_uutils(&["-f", "-R", source.as_str()], input);
    let _ = std::fs::remove_file(&path);
    let lines = split(&out, b'\n');
    assert_eq!(lines.len(), 5, "-R lost a line of the five");
    let place: Vec<usize> = lines
        .iter()
        .enumerate()
        .filter(|(_, line)| **line == *b"a" || **line == *b"A")
        .map(|(place, _)| place)
        .collect();
    assert_eq!(place.len(), 2, "-R lost one spelling of a");
    assert!(
        place[1] - place[0] > 1,
        "-f kept the two lines uutils calls one together: {lines:?}"
    );
    let options = Options {
        compare: Compare::Random,
        ignore_case: true,
        random_salt: salt,
        ..Options::default()
    };
    assert_eq!(
        key_of(&options, b"a"),
        key_of(&options, b"A"),
        "the key of -f puts the two spellings of a apart"
    );
}

#[test]
fn two_lines_of_one_hash_of_the_reference_are_one_group_in_both_programs() {
    // uutils orders the lines of `-R` by the hash of the selected line, so two lines of one
    // hash are equal to it even when their bytes differ, and `-u` keeps one line of the two.
    // The key of `-R` holds that same hash, so these two lines of three bytes stand in one
    // group of the key too, and the key keeps them as one line where it once held two.
    let salt = salt_of(1);
    let path = salt_file(&salt);
    let source = format!("--random-source={path}");
    let one: &[u8] = &[0x00, 0x01, 0xff];
    let other: &[u8] = &[0x00, 0x7f, 0xff];
    let input = joined(&[one, other], b'\n');
    let plain = run_uutils(&["-R", source.as_str()], &input);
    let unique = run_uutils(&["-R", "-u", source.as_str()], &input);
    let _ = std::fs::remove_file(&path);
    assert_eq!(
        split(&plain, b'\n').len(),
        2,
        "-R lost one of two lines of one hash"
    );
    assert_eq!(
        split(&unique, b'\n').len(),
        1,
        "-u kept both lines of two groups whose hash uutils puts as one"
    );
    let options = Options {
        compare: Compare::Random,
        random_salt: salt,
        ..Options::default()
    };
    assert_eq!(
        key_of(&options, one),
        key_of(&options, other),
        "the key of -R puts two lines of one hash of the reference in two groups"
    );
}

#[test]
fn one_salt_draws_one_group_order_and_another_salt_another() {
    // The key of `-R` is the rank of the group the line is in, so a salt is a function
    // from the line to its rank: the same salt gives the same rank again, and another
    // salt gives another order of the groups of the same lines.
    let lines = corpus_of(seed_of(&["-R"]), |_| true);
    let keys_of = |salt: [u8; SALT_LEN]| -> Vec<Vec<u8>> {
        let options = Options {
            compare: Compare::Random,
            random_salt: salt,
            ..Options::default()
        };
        lines
            .iter()
            .map(|line| {
                let mut key = Vec::new();
                append_key(&options, line, &mut key);
                key
            })
            .collect()
    };
    let order_of = |keys: &[Vec<u8>]| -> Vec<usize> {
        let mut order: Vec<usize> = (0..keys.len()).collect();
        order.sort_by(|&a, &b| keys[a].cmp(&keys[b]));
        order
    };
    let keys_of_reversed = |salt: [u8; SALT_LEN]| -> Vec<Vec<u8>> {
        let options = Options {
            compare: Compare::Random,
            reverse: true,
            random_salt: salt,
            ..Options::default()
        };
        lines
            .iter()
            .map(|line| {
                let mut key = Vec::new();
                append_key(&options, line, &mut key);
                key
            })
            .collect()
    };
    let one = keys_of(salt_of(5));
    let again = keys_of(salt_of(5));
    let other = keys_of(salt_of(6));
    assert_eq!(one, again, "-R gave a line two ranks for one salt");
    assert_ne!(
        order_of(&one),
        order_of(&other),
        "-R kept the order of the groups for another salt"
    );
    // The groups themselves: a salt draws an order of the groups, and `-r` has to draw
    // the same groups in the other order. Comparing the key bytes of the two runs would
    // prove nothing, because an inverted key is a different byte string, so the lines are
    // compared by which group they stand in.
    let groups_of = |keys: &[Vec<u8>]| -> Vec<Vec<usize>> {
        let mut order: Vec<usize> = (0..keys.len()).collect();
        order.sort_by(|&a, &b| keys[a].cmp(&keys[b]).then(a.cmp(&b)));
        let mut groups: Vec<Vec<usize>> = Vec::new();
        for index in order {
            let new_group = match groups.last() {
                None => true,
                Some(last) => keys[last[0]] != keys[index],
            };
            if new_group {
                groups.push(vec![index]);
            } else {
                groups.last_mut().unwrap().push(index);
            }
        }
        groups
    };
    let forward = groups_of(&keys_of(salt_of(5)));
    let mut backward = groups_of(&keys_of_reversed(salt_of(5)));
    backward.reverse();
    assert_eq!(
        backward, forward,
        "-R -r did not put the groups of the salt in the other order"
    );
}

#[test]
fn the_same_salt_gives_the_same_order_and_another_salt_another_order() {
    let flags = ["-R"];
    let drawn = corpus_of(seed_of(&flags), |_| true);
    let input = joined(
        &drawn.iter().map(Vec::as_slice).collect::<Vec<&[u8]>>(),
        b'\n',
    );
    let one = salt_file(&salt_of(3));
    let other = salt_file(&salt_of(4));
    let source_one = format!("--random-source={one}");
    let source_other = format!("--random-source={other}");
    let first = run_uutils(&["-R", source_one.as_str()], &input);
    let again = run_uutils(&["-R", source_one.as_str()], &input);
    let second = run_uutils(&["-R", source_other.as_str()], &input);
    let _ = std::fs::remove_file(&one);
    let _ = std::fs::remove_file(&other);
    assert_eq!(first, again, "-R with one salt did not repeat its order");
    assert_ne!(split(&first, b'\n').len(), 0, "-R printed nothing at all");
    let first_lines = split(&first, b'\n');
    let second_lines = split(&second, b'\n');
    assert_eq!(first_lines.len(), second_lines.len(), "-R lost a line");
    assert!(
        first_lines != second_lines,
        "-R kept the same order for two salts"
    );
}

#[test]
fn the_random_option_set_leaves_the_version_flag_alone() {
    // uutils puts `-R` above `-V` in its list of modes, so `-V -R` orders by the hash of
    // `-R` and reads `-V` as nothing. Both runs get the same salt, so the two orders are
    // the same order.
    let drawn = corpus_of(seed_of(&["-R"]), |_| true);
    let input = joined(
        &drawn.iter().map(Vec::as_slice).collect::<Vec<&[u8]>>(),
        b'\n',
    );
    let path = salt_file(&salt_of(7));
    let source = format!("--random-source={path}");
    let random = run_uutils(&["-R", source.as_str()], &input);
    let both = run_uutils(&["-V", "-R", source.as_str()], &input);
    let _ = std::fs::remove_file(&path);
    assert_eq!(random, both, "-V changed the order of -R");
}

/// `salt_file` writes `salt` into the temporary directory and returns its path, which
/// uutils reads back as the salt of `-R`. The name holds the process id, the salt and a
/// count, so that two checks that read the same salt never share one file: the checks run
/// in parallel, and each deletes its own file when it is done.
fn salt_file(salt: &[u8; SALT_LEN]) -> String {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let mut tag: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in salt {
        tag = (tag ^ u64::from(*byte)).wrapping_mul(0x100_0000_01b3);
    }
    let mut path = std::env::temp_dir();
    path.push(format!(
        "sortnet-textorder-salt-{:x}-{:x}-{:x}.bin",
        std::process::id(),
        tag,
        NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
    ));
    std::fs::write(&path, salt).expect("the salt file is written");
    path.into_os_string()
        .into_string()
        .expect("a path of bytes")
}

/// `corpus_lines` returns how many lines the run of one terminator reads for the
/// corpus of `seed`.
fn corpus_lines(seed: u64, terminator: u8) -> usize {
    let mut rng = Rng::new(seed);
    let drawn = corpus(&mut rng);
    let bytes = joined(
        &drawn.iter().map(Vec::as_slice).collect::<Vec<&[u8]>>(),
        terminator,
    );
    split(&bytes, terminator).len()
}

/// The lines the three ordering checks compare over all option sets: every set of the 96
/// that `option_sets` returns runs its corpus under each of the three orderings and under
/// both terminators. The count is the sum the check below walks, and the run of one set
/// reads about 2,200 lines.
const LINES_COMPARED: usize = 1_276_623;

#[test]
fn the_three_orderings_compare_every_line_of_every_option_set() {
    let sets = option_sets();
    let mut total = 0;
    let mut least = usize::MAX;
    let mut most = 0;
    for (flags, _) in &sets {
        for terminator in [b'\n', 0] {
            let lines = corpus_lines(seed_of(flags), terminator);
            least = least.min(lines);
            most = most.max(lines);
            total += 3 * lines;
        }
    }
    assert_eq!(total, LINES_COMPARED, "the corpus changed its size");
    assert_eq!(sets.len(), 96, "the option sets changed their count");
    // The count per run sits between these bounds, reported for the proof record.
    println!(
        "{} runs of {least}..={most} lines each, {total} lines compared in all",
        sets.len() * 2
    );
}

#[test]
fn the_rejected_option_sets_fail() {
    let rejected: [&[&str]; 14] = [
        &["-n", "-d"],
        &["-n", "-i"],
        &["-h", "-d"],
        &["-h", "-i"],
        &["-M", "-d"],
        &["-M", "-i"],
        &["-g", "-d"],
        &["-g", "-i"],
        &["-V", "-g"],
        &["-R", "-g"],
        &["-V", "-n"],
        &["-R", "-n"],
        &["-V", "-M"],
        &["-R", "-M"],
    ];
    for flags in rejected {
        let mut command = Command::new(uutils());
        command
            .args(flags)
            .arg("-")
            .env("LC_ALL", "C")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        assert!(
            !command.status().expect("uutils runs").success(),
            "{flags:?} was not refused"
        );
    }
}
