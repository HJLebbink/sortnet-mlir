//! Drawn inputs through every combination of the options of the release, compared byte for byte with
//! the reference, read from a pipe and read from a file.

mod common;

use common::{Drawn, check, check_files};

/// The combinations of `-r`, `-n`, `-u`, `-k` and `-t` the release reads, with the shapes of the keys
/// it reads: a field, a field to itself, a position inside a field, two keys, and the separator of
/// `-t` as a comma and as a tab.
const OPTION_SETS: &[&[&str]] = &[
    &[],
    &["-r"],
    &["-n"],
    &["-u"],
    &["-r", "-n"],
    &["-r", "-u"],
    &["-n", "-u"],
    &["-r", "-n", "-u"],
    &["-k", "1"],
    &["-k", "2"],
    &["-k", "1.2"],
    &["-k", "2,2"],
    &["-k", "1,2"],
    &["-n", "-k", "1"],
    &["-n", "-k", "2,2"],
    &["-n", "-k", "1.2"],
    &["-n", "-k", "2,2n"],
    &["-u", "-k", "2,2"],
    &["-u", "-k", "1.2"],
    &["-r", "-k", "2,2"],
    &["-r", "-k", "2,2r"],
    &["-r", "-k", "1,1b"],
    &["-k", "1", "-k", "2"],
    &["-k", "2", "-k", "1"],
    &["-t", ",", "-k", "2,2"],
    &["-t", ",", "-n", "-k", "2"],
    &["-t", ",", "-u", "-k", "1,1"],
    &["-t", ",", "-r", "-k", "2,2n"],
    &["-t", "\t", "-k", "1,1"],
    &["-t", ":", "-n", "-k", "1.2,2"],
];

/// The alphabets the lines are drawn from: the digits of a number, the letters of a word, the blanks a
/// field may lead with, and the separators a line is cut at.
///
/// The digits stand for whole numbers, drawn by [`drawn`] as digits with a minus now and then. A `-n`
/// comparison that is handed a number on one side and no number on the other is answered by the
/// reference out of the shape of its own sort, which is no answer another program is asked to give,
/// so an input either has numbers for its fields or has none of them.
const DIGITS: &[u8] = b"0123456789";
const WORDS: &[u8] = b"aAbBcX";
const BLANKS: &[u8] = b" \t";

/// Every drawn input of every option set, through a pipe.
#[test]
fn a_drawn_pipe_input_answers_the_bytes_of_the_reference_for_every_option_of_the_release() {
    for (number, options) in OPTION_SETS.iter().enumerate() {
        for seed in 0..3 {
            let input = drawn(3 * number + seed, 40, 3, kind(options, 3 * number + seed));
            check(&format!("pipe {number} {seed}"), options, &input);
        }
    }
}

/// Every drawn input of every option set, read from a file operand.
#[test]
fn a_drawn_file_input_answers_the_bytes_of_the_reference_for_every_option_of_the_release() {
    for (number, options) in OPTION_SETS.iter().enumerate() {
        for seed in 0..2 {
            let input = drawn(7 * number + seed, 25, 4, kind(options, 7 * number + seed));
            check_files(
                &format!("file {number} {seed}"),
                options,
                &["one.txt", "two.txt"],
                &input,
            );
        }
    }
}

/// The alphabet one run is drawn from: a number, a word or a blank, as the draw of `seed` chooses,
/// except that a run reading `-n` together with `-k` is always drawn from words. Such a run of drawn
/// numbers cannot be kept free of a comparison that has a number on one side and no number on the other,
/// such as a field the line does not hold or a `-k` that cuts a number in two, and the reference
/// answers those out of the shape of its own sort, which is no answer another program is asked for.
/// A run of words holds no number at all, so both programs read it in the byte order alike.
fn kind(options: &[&str], seed: usize) -> usize {
    if reads_numbers_and_keys(options) {
        1
    } else {
        seed % 3
    }
}

/// Whether the command reads `-n` and names a key of `-k` to read numbers in.
fn reads_numbers_and_keys(options: &[&str]) -> bool {
    options.contains(&"-n") && options.windows(2).any(|pair| pair[0] == "-k")
}

/// One drawn input of one option set: lines of drawn fields, with the keys of a line drawn from a
/// small set every third input, which is the shape of many equal keys.
fn drawn(seed: usize, count: usize, fields: usize, drawn_kind: usize) -> Vec<u8> {
    let mut draw = Drawn::new(seed as u64 * 7919 + 17);
    let numbers = drawn_kind == 0;
    // A number input is cut at a mark that is no blank, so that the fields a key reads stay the fields
    // the line was built of: blanks would merge them and leave a key without a field at all, which is
    // the mixing of numbers and no numbers this draw stays out of.
    let separator = if numbers {
        *b",:".get(draw.below(2)).unwrap_or(&b',')
    } else {
        *b",: \t".get(draw.below(4)).unwrap_or(&b',')
    };
    let alphabet: &[u8] = match drawn_kind {
        0 => DIGITS,
        1 => WORDS,
        _ => BLANKS,
    };
    let wide = draw.below(3) == 0;
    let mut lines = Vec::new();
    for _ in 0..count {
        for field in 0..fields {
            if field > 0 {
                lines.push(separator);
            }
            let long = wide && draw.below(6) == 0;
            if numbers {
                // A whole number, which every piece of it is a whole number too: a `-k` of a position
                // inside the field then cuts a number out of it, never half of one.
                if draw.below(4) == 0 {
                    lines.push(b'-');
                }
                let digits = if long {
                    40 + draw.below(300)
                } else {
                    1 + draw.below(4)
                };
                for _ in 0..digits {
                    lines.push(DIGITS[draw.below(DIGITS.len())]);
                }
            } else {
                let len = if long {
                    40 + draw.below(300)
                } else {
                    draw.below(5)
                };
                for _ in 0..len {
                    lines.push(alphabet[draw.below(alphabet.len())]);
                }
            }
        }
        lines.push(b'\n');
    }
    if draw.below(4) == 0 {
        lines.pop();
    }
    lines
}

/// The shapes the release has to answer although no draw reaches them: nothing at all, a line of
/// nothing, a last line with no newline, blanks alone, a line longer than the answer block, and a
/// group of keys that all stand equal.
#[test]
fn the_edges_of_the_input_answer_the_bytes_of_the_reference() {
    let mut long = vec![b'y'; 70_000];
    long.push(b'\n');
    let mut wide = vec![b'z'; 120_000];
    wide.push(b'\n');
    let cases: Vec<(&str, Vec<u8>)> = vec![
        ("empty", b"".to_vec()),
        ("one", b"x\n".to_vec()),
        ("blank", b"\n".to_vec()),
        ("blanks", b"   \n\t\n".to_vec()),
        ("no newline", b"b\na".to_vec()),
        ("no newline alone", b"z".to_vec()),
        ("many newlines", b"\n\n\n\n".to_vec()),
        ("leading zeros", b"007\n7\n0007\n00007\n".to_vec()),
        (
            "numbers",
            b"10\n2\n-3\n0\n1\n100\n-100\n-0\n00012\n".to_vec(),
        ),
        ("not numbers", b"zz\nab\nQ\n--\n..\n\n".to_vec()),
        ("signs", b"-1\n-2\n-10\n-0\n0\n10\n2\n1\n".to_vec()),
        ("fields", b"a,,b\n,,\n,\na\n".to_vec()),
        ("tabs", b"\ta\n b\n\ta b\n".to_vec()),
        (
            "equal keys",
            b"1 same a\n1 same b\n1 same c\n2 other z\n".to_vec(),
        ),
        ("long line", long),
        ("wide line", wide),
        ("high bytes", b"\xff\xfe\n\x01\x02\n\x80\n".to_vec()),
    ];
    for (name, input) in &cases {
        for options in OPTION_SETS {
            // The same reason the drawn inputs of such a run are made of words: an edge input holding
            // both a number and no number is answered by the reference out of its own sort.
            if reads_numbers_and_keys(options) && holds_numbers(input) {
                continue;
            }
            check(name, options, input);
        }
    }
}

/// The options of the two tests below, which name no field beyond the first: a line of these inputs has
/// one field, so a key that named a second field would read a number on one side and no number on the
/// other, which the reference answers out of the shape of its own sort.
const ORDER_OPTIONS: &[&[&str]] = &[
    &[],
    &["-r"],
    &["-u"],
    &["-r", "-u"],
    &["-n"],
    &["-n", "-u"],
    &["-k", "1,1"],
    &["-r", "-k", "1,1"],
    &["-n", "-k", "1,1"],
    &["-u", "-k", "1,1"],
];

/// An input the reader already hands over in order is settled by one walk over the neighbours of the
/// table and never reaches the partitioning, whether the lines stand forwards or backwards. The lines
/// of one key stand in the order the input gave them, so such lines never read as standing all
/// backwards, and a table that is turned around keeps the stable answer.
#[test]
fn an_input_that_already_stands_in_order_answers_the_bytes_of_the_reference() {
    let rising = numbered(1, 400, 1);
    let falling = numbered(400, 400, -1);
    // One line out of place ends both questions, so this table is partitioned like any other.
    let almost = {
        let mut bytes = numbered(1, 399, 1);
        bytes.extend_from_slice(b"0000\n");
        bytes
    };
    // The lines of one key, which stand in the order the input gave them.
    let mut ties = Vec::new();
    for at in 0..300 {
        ties.extend_from_slice(format!("{:03} same {}\n", at / 3 + 1, at).as_bytes());
    }
    // An ordered table whose last line holds no newline.
    let mut open = numbered(1, 400, 1);
    open.pop();
    let cases: Vec<(&str, Vec<u8>)> = vec![
        ("rising", rising),
        ("falling", falling),
        ("almost ordered", almost),
        ("equal keys", ties),
        ("no newline", open),
    ];
    for (name, input) in &cases {
        for options in ORDER_OPTIONS {
            check(name, options, input);
        }
    }
}

/// `numbered` answers `count` lines of the numbers from `first`, stepped by `step`, each padded to four
/// digits, which is the shape of a table that already stands in the byte order.
fn numbered(first: i32, count: usize, step: i32) -> Vec<u8> {
    let mut bytes = Vec::new();
    for at in 0..count {
        bytes.extend_from_slice(format!("{:04}\n", first + step * at as i32).as_bytes());
    }
    bytes
}

/// The first eight bytes of a line stand in the word beside the line, so two words that differ answer
/// the order of two lines, two equal words of two lines of eight bytes or fewer are answered by the two
/// lengths, and two longer lines of equal words are read on from their ninth byte. NUL bytes, a line of
/// exactly eight bytes, a line that is a longer spelling of the same front, high bytes and a shared
/// twenty byte front all stand among these inputs.
#[test]
fn lines_that_share_their_first_bytes_answer_the_bytes_of_the_reference() {
    let cases: Vec<(&str, Vec<u8>)> = vec![
        ("short padded", b"ab\nab\0\0\n\0ab\nab\0\n".to_vec()),
        (
            "eight bytes",
            b"12345678\n123456789\n12345678\0\n1234567a\n1234567\n".to_vec(),
        ),
        (
            "nul behind eight",
            b"aaaa\0\0\0\0a\naaaa\0\0\0\0\naaaa\0\0\0\0b\naaaa\n".to_vec(),
        ),
        (
            "high bytes",
            b"\xff\n\xff\xff\n\xff\xff\xff\xff\xff\xff\xff\xff\n\xff\xfe\n\xff\xff\xff\xff\xff\xff\xff\xff\0\n"
                .to_vec(),
        ),
        (
            "shared front",
            b"src/module/part/b.rs\nsrc/module/part/a.rs\nsrc/module/part/aa.rs\nsrc/module/part/a.rs\n"
                .to_vec(),
        ),
    ];
    for (name, input) in &cases {
        for options in ORDER_OPTIONS {
            check(name, options, input);
        }
    }
    // The same bytes read from two file operands, which is the other way a run meets a NUL byte.
    check_files("nul files", &[], &["one.txt", "two.txt"], &cases[2].1);
}

/// Whether the bytes hold a digit anywhere, which is to say whether a run reading `-n` over them can
/// meet a line that is a number beside a line that is not.
fn holds_numbers(input: &[u8]) -> bool {
    input.iter().any(|byte| byte.is_ascii_digit())
}

/// The separators of `-t` that the release reads, each with a key that shows the separator worked.
#[test]
fn every_separator_of_t_that_the_release_reads_answers_the_bytes_of_the_reference() {
    let input = b"b,1\na,2\nb,10\na,10\n";
    for separator in [",", ":", "|", " ", "\t", "#", "\\", "."] {
        check("separator", &["-t", separator, "-k", "2,2", "-n"], input);
        check(
            "separator reverse",
            &["-t", separator, "-k", "1,1", "-r"],
            input,
        );
    }
    check(
        "separator zero",
        &["-t", "\\0", "-k", "1,1"],
        b"a\0b\nb\0a\n",
    );
}

/// The keys of one run are compared in the order the line gave them, which a draw of two keys that
/// disagree shows.
#[test]
fn the_keys_of_one_run_are_compared_in_the_order_they_were_given() {
    let input = b"a 2\nb 1\na 1\nb 2\nc 3\n";
    for options in [
        vec!["-k", "1,1", "-k", "2,2n"],
        vec!["-k", "2,2n", "-k", "1,1"],
        vec!["-k", "1,1r", "-k", "2,2n"],
        vec!["-r", "-k", "1,1", "-k", "2,2n"],
        vec!["-u", "-k", "1,1"],
        vec!["-u", "-k", "2,2n"],
    ] {
        check("key order", &options, input);
    }
}

/// A key of the number order reads the value of its selection and no byte of it, so two spellings of one
/// value are one key and a selection that is no number is worth zero. The bytes of the whole line order
/// the lines such a key leaves equal, and `-u` leaves that last resort out.
#[test]
fn lines_that_a_number_key_leaves_equal_are_ordered_by_the_bytes_of_the_whole_line() {
    let no_numbers = b"zz\nab\nQ\n--\n..\n\n";
    check("no numbers", &["-n", "-k", "1.2"], no_numbers);
    check(
        "no numbers reversed",
        &["-r", "-n", "-k", "1.2"],
        no_numbers,
    );
    check(
        "one key of a line of words",
        &["-n", "-k", "2,2"],
        b"10 x\n2 x\n-3 x\n",
    );
    check(
        "spellings of one value",
        &["-n", "-k", "1,1"],
        b"2.0 b\n2 a\n2.000 c\n",
    );
    check(
        "one value of a separated field",
        &["-t", ",", "-n", "-k", "2,2"],
        b"a,2,z\na,2.0,b\na,02,c\n",
    );
    check(
        "no last resort under -u",
        &["-u", "-n", "-k", "1,1"],
        b"2 a\n2.0 b\n02 c\n3 z\n",
    );
}

/// The options of the two tests below: the plain run, the run of `-u`, the run of `-r`, and the run
/// of `-r -u`, which are the four the words beside the lines are asked to answer for themselves.
const WORD_OPTIONS: &[&[&str]] = &[&[], &["-u"], &["-r"], &["-r", "-u"]];

/// `shared` answers the bytes of one input: every line of `tails` written behind the same `count`
/// copies of `byte`, which is the shape that sends a compare past the word beside the line and on
/// from window to window. The tails of one case are never given in the order the bytes put them in,
/// so the walk over the neighbours of the table reads them as an unsorted table and the
/// partitioning is reached.
fn shared(count: usize, byte: u8, tails: &[&[u8]]) -> Vec<u8> {
    let mut bytes = Vec::new();
    for tail in tails {
        for _ in 0..count {
            bytes.push(byte);
        }
        bytes.extend_from_slice(tail);
        bytes.push(b'\n');
    }
    bytes
}

/// `bordered` answers the bytes of one input whose lines are `len` copies of `p` with one NUL byte
/// at `nul`, each pair of a window border and the byte behind it standing out of its own order. Two
/// lines that differ only at such a byte are told apart by it, and a line that ends at the border
/// ends the window it stands in.
fn bordered(pairs: &[(usize, usize)]) -> Vec<u8> {
    let mut bytes = Vec::new();
    for &(len, nul) in pairs {
        for at in 0..len {
            bytes.push(if at == nul { 0 } else { b'p' });
        }
        bytes.push(b'\n');
    }
    bytes
}

/// The first eight bytes of a line stand in the word beside it, and a line that reaches behind them
/// is read on eight bytes at a time from the window it stands at, so a shared start of any length
/// is answered one window after another. These inputs share a start of eight, nine, sixteen,
/// seventeen and one hundred bytes, hold a NUL byte at the border of a window and behind it, let
/// one line be the prefix of another, and repeat a line outright.
#[test]
fn lines_that_share_a_start_past_the_word_answer_the_bytes_of_the_reference() {
    let cases: Vec<(&str, Vec<u8>)> = vec![
        (
            "shared start of eight bytes",
            shared(8, b'h', &[b"a", b"", b"b", b"\0"]),
        ),
        (
            "shared start of nine bytes",
            shared(9, b'i', &[b"a", b"", b"b", b"\0"]),
        ),
        (
            "shared start of sixteen bytes",
            shared(16, b'F', &[b"x", b"", b"y", b"\0z", b"\0"]),
        ),
        (
            "shared start of seventeen bytes",
            shared(17, b'G', &[b"a", b"", b"b\0", b"b", b"\0"]),
        ),
        (
            "shared start of one hundred bytes",
            shared(100, b'q', &[b"ab", b"", b"b", b"\0a", b"a", b"\0"]),
        ),
        (
            "nul at a window border",
            bordered(&[(17, 16), (8, 8), (25, 24), (9, 8), (16, 15), (24, 23)]),
        ),
        (
            "nul behind a window border",
            bordered(&[(10, 8), (18, 16), (26, 24), (17, 9), (11, 8), (19, 16)]),
        ),
        (
            "the prefix of another line",
            shared(8, b'a', &[b"\0bbbb", b"", b"\0bbbbbbbb", b"\0", b"\0b"]),
        ),
        (
            "equal lines",
            shared(12, b'e', &[b"2000", b"1000", b"2000", b"1000", b"1000"]),
        ),
    ];
    for (name, input) in &cases {
        for options in WORD_OPTIONS {
            check(name, options, input);
        }
    }
    check_files(
        "shared files",
        &["-u"],
        &["one.txt", "two.txt"],
        &cases[4].1,
    );
}

/// The options of the test below, all of them the number order: forwards, backwards, with the
/// duplicates left out, of one key that names the number order itself, and of one field between
/// commas.
const NUMBER_OPTIONS: &[&[&str]] = &[
    &["-n"],
    &["-n", "-r"],
    &["-n", "-u"],
    &["-n", "-r", "-u"],
    &["-k", "1,1n"],
];

/// The word beside a line holds the sign of its number, the weight of its first significant digit
/// and twelve significant digits four bits apiece, so two words that differ order their two numbers
/// with no byte of either line, and two equal words that hold every digit are one value, which is
/// what `-u` asks for. These inputs hold the spellings one word cannot tell apart on its own: two
/// decimals that differ at the thirteenth significant digit, a number of thirty digits, the several
/// spellings of zero, a blank before the number, and a line that is no number at all.
#[test]
fn numbers_that_differ_behind_the_digits_their_word_holds_answer_the_bytes_of_the_reference() {
    let cases: Vec<(&str, Vec<u8>)> = vec![
        (
            "behind the held digits",
            b"7\n1.0000000000002\n-3\n0.5\n1.0000000000001\n-3.0000000000002\n".to_vec(),
        ),
        (
            "thirty digits",
            b"999999999999999999999999999991\n250\n999999999999999999999999999990\n-250\n0\n"
                .to_vec(),
        ),
        (
            "spellings of zero",
            b"-0\n000\n0\n0.0\n7\n-3\n0000.0000\n".to_vec(),
        ),
        (
            "blanks and no number",
            b" 7\n-2\n  0.5\nzz\n-0.5\n 007\n".to_vec(),
        ),
        (
            "a point at either end",
            b"5.\n5\n-.5\n.5\nzz\n-5.\n".to_vec(),
        ),
        (
            "one spelling behind another",
            b"1\n1.000000000000000\n9\n0.5\n.500000000000000\n-1\n-1.000000000000000\n-0.5\n"
                .to_vec(),
        ),
    ];
    for (name, input) in &cases {
        for options in NUMBER_OPTIONS {
            check(name, options, input);
        }
    }
    check(
        "number of a separated field",
        &["-t", ",", "-n", "-k", "2n"],
        b"z,2.0\na,-3\nb,2\nm,1.0000000000002\nj,.50000000000000000\n",
    );
    check(
        "number of a separated field reversed",
        &["-t", ",", "-n", "-r", "-k", "2n"],
        b"z,2.0\na,-3\nb,2\nm,1.0000000000002\nj,.50000000000000000\n",
    );
    check_files(
        "number files",
        &["-n", "-u"],
        &["one.txt", "two.txt"],
        &cases[5].1,
    );
}
