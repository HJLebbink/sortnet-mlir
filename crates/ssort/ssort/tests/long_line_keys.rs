//! A file of one long line beside a file of short lines: the short lines still take the
//! order of their own key, and `ssort` writes the bytes the `sort` of uutils writes for
//! the same inputs (design decision D30). The result of `ssort` goes back through its own
//! check, which answers for a text whose lines already follow the order.

#![cfg(target_os = "linux")]

use std::path::Path;
use std::process::{Output, Stdio};

#[allow(dead_code, unreachable_pub)]
mod common;

use common::{Program, command, folder, ssort, uutils};

/// The file of the short lines. The numeric keys of its lines are 1e20, 7, 4, 7 and -1, in
/// the order they stand, and one of its lines holds a zero byte.
const SHORT: &[u8] =
    b"99999999999999999999\n007 007\n 4  100  -7\n007\t10 \0 42  100\n-1 -+ +3 007\n";

/// The count of bytes a text reaches before its lines are split over more threads. The
/// pieces of a smaller text are one, so a run asks the place between two pieces of a text
/// only from this count. The sizes below stand on each side of it.
const SPLIT_FROM: usize = 1 << 18;

/// The orders of the keys that the tests cover: the numeric key of the whole line, that
/// key with the order of the lines beside equal keys left as it came, and a `-k` list.
const ORDERS: [&[&str]; 3] = [
    ["-n"].as_slice(),
    ["-n", "-s"].as_slice(),
    ["-k", "10,3.2rf"].as_slice(),
];

/// `long_line` returns the file of one line that makes the whole text of a run `whole`
/// bytes beside the file of `SHORT`: the byte `3`, the byte `a` to fill the line, and the
/// newline behind it. The byte `3` gives the long line the numeric key 3, which stands
/// between the keys of the short lines.
fn long_line(whole: usize) -> Vec<u8> {
    let mut text = Vec::with_capacity(whole);
    text.push(b'3');
    text.resize(whole - SHORT.len() - 1, b'a');
    text.push(b'\n');
    text
}

/// `output_of` runs `program` on the two inputs in `directory` and returns what it wrote.
fn output_of(program: &Program, directory: &Path, arguments: &[&str]) -> Output {
    let mut command = command(program, arguments, directory);
    command.stdin(Stdio::null());
    command.output().expect("the program starts")
}

/// `shown` returns the lines of `text`, each held to its first 24 bytes, so that a line of
/// a megabyte adds no page to the words of a failing test.
fn shown(text: &[u8]) -> Vec<Vec<u8>> {
    text.split(|&byte| byte == b'\n')
        .map(|line| line[..line.len().min(24)].to_vec())
        .collect()
}

/// `same_bytes` writes the two inputs, runs the reference and `ssort` on them with
/// `arguments` over a text of `whole` bytes, and compares their bytes and their statuses.
/// The result of `ssort` goes back through its own check, which a text whose lines stand
/// out of order fails.
fn same_bytes(arguments: &[&str], whole: usize) {
    let folder = folder("long_line_keys", "both");
    folder.write(b"fz-a.txt", &long_line(whole));
    folder.write(b"fz-b.txt", SHORT);
    let mut sort = arguments.to_vec();
    sort.extend_from_slice(&["fz-a.txt", "fz-b.txt"]);
    let reference = output_of(&uutils(), folder.path(), &sort);
    let ours = output_of(&ssort(), folder.path(), &sort);
    assert_eq!(
        ours.status.code(),
        reference.status.code(),
        "{arguments:?} on a text of {whole} bytes: {}",
        String::from_utf8_lossy(&ours.stderr)
    );
    if ours.stdout != reference.stdout {
        panic!(
            "{arguments:?} on a text of {whole} bytes: uutils wrote {} bytes, ssort {}\n  \
             uutils: {:?}\n  ssort:  {:?}",
            reference.stdout.len(),
            ours.stdout.len(),
            shown(&reference.stdout),
            shown(&ours.stdout)
        );
    }
    folder.write(b"result.txt", &ours.stdout);
    let mut check_arguments = arguments.to_vec();
    check_arguments.extend_from_slice(&["-c", "result.txt"]);
    let checked = output_of(&ssort(), folder.path(), &check_arguments);
    assert_eq!(
        checked.status.code(),
        Some(0),
        "{arguments:?} on a text of {whole} bytes: ssort reads its own result back out of \
         order: {}",
        String::from_utf8_lossy(&checked.stderr)
    );
}

#[test]
fn short_lines_keep_the_order_of_their_keys_beside_a_long_line_on_each_side_of_the_split() {
    for whole in [SPLIT_FROM - 1, SPLIT_FROM, SPLIT_FROM + 1] {
        for arguments in ORDERS {
            same_bytes(arguments, whole);
        }
    }
}

#[test]
fn short_lines_keep_the_order_of_their_keys_beside_a_line_of_half_a_megabyte_and_a_megabyte() {
    for whole in [2 * SPLIT_FROM, 4 * SPLIT_FROM] {
        for arguments in ORDERS {
            same_bytes(arguments, whole);
        }
    }
}
