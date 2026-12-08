//! The refusals of the release and the limits of its memory: an option the release does not read is
//! refused by name with the words of the sandbox, an option that only tunes speed is read and passed
//! over, and an input over a limit is refused with the limit it passed.

mod common;

use common::{BIN, Drawn, ours, theirs};

/// The letters of the options the release does not read. Each is refused by the name it was given
/// under, with the status the sandbox answers an unsupported option with.
const REFUSED: &[&str] = &[
    "-o", "-c", "-C", "-m", "-s", "-z", "-b", "-d", "-f", "-i", "-g", "-h", "-M", "-V", "-R", "-y",
    "-j", "-Z", "-e",
];

/// The long options the release does not read, each with the name it is refused under.
const REFUSED_LONG: &[(&str, &str)] = &[
    ("--check", "--check"),
    ("--random-sort", "--random-sort"),
    ("--output=out.txt", "--output"),
    ("--key=2", "--key"),
    ("--stable", "--stable"),
    ("--unique", "--unique"),
    ("--numeric-sort", "--numeric-sort"),
    ("--reverse", "--reverse"),
    ("--help", "--help"),
    ("--version", "--version"),
    ("--zero-terminated", "--zero-terminated"),
    ("--debug", "--debug"),
    ("--random-source=x", "--random-source"),
];

/// An option the release does not read is refused by name, with the words of the sandbox and status 2.
#[test]
fn an_option_the_release_does_not_read_is_refused_by_its_own_name() {
    for name in REFUSED {
        let words = format!("sort: {name} is not supported here\n");
        let mine = ours(&[name], b"", None);
        assert_eq!(mine.status, 2, "{name}: the status of a refused option");
        assert!(mine.bytes.is_empty(), "{name}: a refused option answered");
        assert_eq!(
            String::from_utf8_lossy(&mine.words),
            words,
            "{name}: the words of a refused option"
        );
    }
    for (given, name) in REFUSED_LONG {
        let words = format!("sort: {name} is not supported here\n");
        let mine = ours(&[given], b"", None);
        assert_eq!(mine.status, 2, "{given}: the status of a refused option");
        assert!(mine.bytes.is_empty(), "{given}: a refused option answered");
        assert_eq!(
            String::from_utf8_lossy(&mine.words),
            words,
            "{given}: the words of a refused option"
        );
    }
}

/// A refused option is refused in the middle of a cluster of options the release does read, and before
/// any of its input is answered.
#[test]
fn a_refused_option_in_a_cluster_of_read_options_refuses_the_run() {
    for name in ["-rdb", "-nc", "-uZ", "-rz"] {
        let letter = name[2..3].to_string();
        let mine = ours(&[name], b"", None);
        assert_eq!(mine.status, 2, "{name}: the status of a refused cluster");
        assert_eq!(
            String::from_utf8_lossy(&mine.words),
            format!("sort: -{letter} is not supported here\n"),
            "{name}: the words of a refused cluster"
        );
    }
}

/// An option that names a value and reaches the end of the line without one is refused with the words
/// of the reference and its status.
#[test]
fn an_option_that_reached_the_end_of_the_line_without_its_value_is_refused() {
    for (name, long) in [
        ("-k", "--key <key>"),
        ("-t", "--field-separator <field-separator>"),
        ("-S", "--buffer-size <SIZE>"),
        ("-T", "--temporary-directory <DIR>"),
    ] {
        let mine = ours(&[name], b"", None);
        assert_eq!(mine.status, 1, "{name}: the status of a missing value");
        assert_eq!(
            String::from_utf8_lossy(&mine.words),
            format!(
                "error: a value is required for '{long}' but none was supplied\n\n\
                 For more information, try '--help'.\n"
            ),
            "{name}: the words of a missing value"
        );
        let hold = theirs(&[name], b"", None);
        assert_eq!(mine.status, hold.status, "{name}: the reference status");
        assert_eq!(mine.words, hold.words, "{name}: the words of the reference");
    }
}

/// The three options that only tune speed are read and passed over: the answer of a run that named them
/// is the answer of the same run without them.
#[test]
fn an_option_that_only_tunes_speed_changes_the_answer_of_a_run_nothing() {
    let input = b"b 3\na 12\nb 12\na 3\n";
    let wanted = ours(&["-n", "-k", "2,2"], input, None);
    for tuned in [
        vec!["--parallel=4"],
        vec!["--parallel=1"],
        vec!["-S", "1G"],
        vec!["-S1G"],
        vec!["-T", "/tmp"],
        vec!["-T/tmp"],
        vec!["--parallel=8", "-S", "10M", "-T", "/tmp"],
    ] {
        let mut line: Vec<&str> = tuned.clone();
        line.extend(["-n", "-k", "2,2"]);
        let mine = ours(&line, input, None);
        assert_eq!(mine.status, 0, "{tuned:?}: the status of a tuned run");
        assert_eq!(
            mine.bytes, wanted.bytes,
            "{tuned:?}: the answer of a tuned run"
        );
        let hold = theirs(&line, input, None);
        assert_eq!(
            mine.bytes, hold.bytes,
            "{tuned:?}: the answer of the reference"
        );
    }
}

/// The old `+POS` operand of a key is an option of the reference the release does not read, so it is
/// refused by the name it was given under.
#[test]
fn an_operand_of_the_old_key_form_is_refused_by_its_own_name() {
    for name in ["+1", "+2.5", "+0"] {
        let mine = ours(&[name], b"a b\n", None);
        assert_eq!(mine.status, 2, "{name}: the status of the old key form");
        assert_eq!(
            String::from_utf8_lossy(&mine.words),
            format!("sort: {name} is not supported here\n"),
            "{name}: the words of the old key form"
        );
    }
}

/// A key of an order the release does not read is refused by the letter it names.
#[test]
fn a_key_of_an_order_the_release_does_not_read_is_refused_by_its_letter() {
    for letter in ["d", "f", "i", "g", "h", "M", "R", "V"] {
        let given = format!("1{letter}");
        let mine = ours(&["-k", &given], b"", None);
        assert_eq!(mine.status, 2, "{given}: the status of a refused key order");
        assert_eq!(
            String::from_utf8_lossy(&mine.words),
            format!("sort: -{letter} is not supported here\n"),
            "{given}: the words of a refused key order"
        );
    }
}

/// A wrong key definition is refused with the words of the reference, and a wrong separator too.
#[test]
fn a_wrong_key_or_separator_is_refused_with_the_words_of_the_reference() {
    for given in [
        "0", "1.0", ",2", "abc", "1,", "1,,2", "2.2-4", "1x", "2,0", "1,1x", "", "1.1.1",
    ] {
        check_words("key", &["-k", given]);
    }
    for given in ["", "ab", "12", "xy z"] {
        check_words("separator", &["-t", given]);
    }
}

/// One run of both programs, with the words and the status compared.
fn check_words(case: &str, args: &[&str]) {
    let mine = ours(args, b"a b\n", None);
    let hold = theirs(args, b"a b\n", None);
    assert_eq!(
        mine.status, hold.status,
        "{case} {args:?}: the status differs"
    );
    assert_eq!(
        mine.bytes, hold.bytes,
        "{case} {args:?}: the answer differs"
    );
    assert_eq!(
        mine.words(),
        hold.words(),
        "{case} {args:?}: the words differ"
    );
}

/// A file operand that cannot be read is refused with the words of the reference, and answers no part
/// of an answer.
#[test]
fn a_file_that_cannot_be_read_is_refused_with_the_words_of_the_reference() {
    let folder = common::Folder::new("unreadable");
    let good = folder.write("good.txt", b"b\na\n");
    let missing = "nope.txt".to_string();
    for (first, second) in [
        (good.clone(), missing.clone()),
        (missing.clone(), good.clone()),
    ] {
        let mine = ours(&[first.as_str(), second.as_str()], b"", Some(&folder));
        let hold = theirs(&[first.as_str(), second.as_str()], b"", Some(&folder));
        assert_eq!(mine.status, hold.status, "a missing file: the status");
        assert_eq!(mine.bytes, hold.bytes, "a missing file: the answer");
        assert_eq!(mine.words(), hold.words(), "a missing file: the words");
    }
    let folder2 = common::Folder::new("directory");
    std::fs::create_dir(folder2.path().join("adir")).expect("a folder of a run");
    let mine = ours(&["adir"], b"", Some(&folder2));
    let hold = theirs(&["adir"], b"", Some(&folder2));
    assert_eq!(mine.status, hold.status, "a folder operand: the status");
    assert_eq!(mine.bytes, hold.bytes, "a folder operand: the answer");
    assert_eq!(mine.words(), hold.words(), "a folder operand: the words");
}

/// The byte limit of the run: an input of the limit is answered, and an input one byte over it is
/// refused with the limit it passed.
#[test]
fn an_input_over_the_byte_limit_is_refused_and_one_under_it_is_answered() {
    let line = "abcdefghij";
    // Lines of 15 bytes and a newline fill the buffer exactly at the limit.
    let mut input = Vec::new();
    while input.len() + 16 <= common_limit() {
        for piece in line.bytes().chain(line.bytes()).take(15) {
            input.push(piece);
        }
        input.push(b'\n');
    }
    assert_eq!(input.len(), common_limit(), "the fill of the buffer");
    let mine = ours(&[], &input, None);
    assert_eq!(mine.status, 0, "an input of the limit");
    let hold = theirs(&[], &input, None);
    assert_eq!(mine.bytes, hold.bytes, "an input of the limit differs");

    input.extend_from_slice(b"x");
    let mine = ours(&[], &input, None);
    assert_eq!(mine.status, 2, "an input one byte over the limit");
    assert!(mine.bytes.is_empty(), "an input over the limit answered");
    assert_eq!(
        String::from_utf8_lossy(&mine.words),
        format!(
            "sort: input is too large: the limit is {} bytes\n",
            common_limit()
        ),
        "an input over the limit: the words"
    );
    assert_eq!(theirs(&[], &input, None).status, 0, "the reference read it");
}

/// The line limit of the run: an input of the limit is answered, and one line over it is refused with
/// the limit it passed.
#[test]
fn an_input_over_the_line_limit_is_refused_and_one_under_it_is_answered() {
    let mut input = Vec::new();
    for number in 0..common_lines() {
        input.push(b'0' + (number % 10) as u8);
        input.push(b'\n');
    }
    let mine = ours(&[], &input, None);
    assert_eq!(mine.status, 0, "an input of the line limit");
    let hold = theirs(&[], &input, None);
    assert_eq!(mine.bytes, hold.bytes, "an input of the line limit differs");

    input.extend_from_slice(b"5\n");
    let mine = ours(&[], &input, None);
    assert_eq!(mine.status, 2, "an input over the line limit");
    assert!(
        mine.bytes.is_empty(),
        "an input over the line limit answered"
    );
    assert_eq!(
        String::from_utf8_lossy(&mine.words),
        format!(
            "sort: input has too many lines: the limit is {} lines\n",
            common_lines()
        ),
        "an input over the line limit: the words"
    );
}

/// An input of very short lines that the line limit refuses is refused before an answer of any part of
/// it, which is what a run over a limit has to do.
#[test]
fn an_input_of_short_lines_over_the_line_limit_answers_no_part_of_an_answer() {
    let mut draw = Drawn::new(11);
    let mut input = Vec::new();
    for _ in 0..common_lines() + 4 {
        input.push(*b"abc".get(draw.below(3)).unwrap_or(&b'a'));
        input.push(b'\n');
    }
    let mine = ours(&["-u"], &input, None);
    assert_eq!(mine.status, 2, "the status of a refused input");
    assert!(mine.bytes.is_empty(), "a refused input answered");
}

/// The byte limit of the run, as the program under test names it.
fn common_limit() -> usize {
    4 << 20
}

/// The line limit of the run, as the program under test names it.
fn common_lines() -> usize {
    400_000
}

/// The name of the program under test, which the tests of the built assembly set to the program the
/// assembler made.
#[allow(dead_code)]
fn under_test() -> String {
    std::env::var(BIN).unwrap_or_else(|_| env!("CARGO_BIN_EXE_ssort-box").to_string())
}
