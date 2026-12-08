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
