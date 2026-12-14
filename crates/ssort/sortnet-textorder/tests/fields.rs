//! `append_keys` writes the joined key whose byte order is the order the sort of uutils
//! gives the line for a list of `-k` keys with `-t`. Every run has the C locale, and the
//! tests take no other `sort` in its place.
//!
//! The test checks three orderings of the same lines, as `tests/uutils.rs` does. Without
//! options, uutils orders by (key, whole line), and a global `-r` reverses the whole-line
//! compare. With `-s` it orders by the key alone, stable. With `-u` it orders by the key,
//! stable, and keeps the first line of every run of equal keys. A command line that uutils
//! refuses is checked against the message and the status of the module instead.

#![cfg(target_os = "linux")]

use std::cmp::Ordering;
use std::ffi::{OsStr, OsString};
use std::io::{ErrorKind, Write};
use std::process::{Command, Stdio};

use sortnet_testkit::Rng;
use sortnet_textorder::fields::{
    Error, Global, Key, KeyPosition, LegacyPosition, Order, Run, append_keys,
    legacy_key_definition, legacy_position, parse_key, parse_keys, parse_separator,
    rewrite_legacy_arguments,
};

#[allow(dead_code, unreachable_pub)]
mod common;

use common::{Mode, joined, letter, report, split, uutils};

/// One command line of the order test: the flags of the whole command and the `-k`
/// definitions given with them.
struct Case {
    flags: Vec<&'static str>,
    definitions: Vec<String>,
}

/// `positions` returns the one-key definitions of the order test: a field number past the
/// last field of the drawn lines, character positions past the end of a field and of the
/// line, an end before the start, and `b` on the start of the key and on its end.
fn positions() -> [&'static str; 15] {
    [
        "1", "2", "3", "6", "1.2", "2.1", "1.1,2", "2,2", "2,3", "3,2", "1.5,1.2", "2.1,2.4",
        "6,1", "1b,2", "1,2b",
    ]
}

/// `short_positions` returns the positions of a key list that is checked on every
/// separator but the blank splitting of no `-t`.
fn short_positions() -> [&'static str; 8] {
    ["1", "2", "3", "1.2", "2,2", "2,3", "3,2", "1,2b"]
}

/// `letters` returns the option letters a key takes, with the empty one for a key that
/// takes the whole command over. `-V` is left out: its order has no key, and the test that
/// names it says so.
fn letters() -> [&'static str; 10] {
    ["", "b", "d", "f", "i", "n", "h", "M", "g", "r"]
}

/// `case` returns a command line of `flags` with one `-k` per entry of `definitions`.
fn case(flags: &[&'static str], definitions: &[String]) -> Case {
    Case {
        flags: flags.to_vec(),
        definitions: definitions.to_vec(),
    }
}

/// `owned` returns the definitions as owned text, for `case`.
fn owned(definitions: &[&str]) -> Vec<String> {
    definitions.iter().map(|text| (*text).to_string()).collect()
}

/// `key_lists` returns the definition lists of two keys and more: several keys, a key with
/// its own `-r` beside one without, `-b` on the start of a key and on its end, and keys
/// that name the same field twice.
fn key_lists() -> Vec<Vec<&'static str>> {
    vec![
        vec!["2,2", "1,1"],
        vec!["1,1", "2,2"],
        vec!["2n", "1"],
        vec!["1r", "2"],
        vec!["1b,2", "3"],
        vec!["1,2b", "1"],
        vec!["2,3", "1.1,1"],
        vec!["1", "1r"],
        vec!["3,1", "2,2"],
        vec!["1d", "1f"],
        vec!["1i", "2"],
        vec!["2,2r", "2,2"],
        vec!["1.1,1.1", "1"],
        vec!["4", "3", "2", "1"],
        vec!["2.2,2.4", "1.3", "3"],
        vec!["1M", "2n"],
        vec!["2h", "1b,2"],
        vec!["6", "6"],
    ]
}

/// `global_flags` returns the flag sets of the whole command the order test compares.
fn global_flags() -> Vec<&'static [&'static str]> {
    vec![
        &[],
        &["-b"],
        &["-d"],
        &["-f"],
        &["-i"],
        &["-n"],
        &["-h"],
        &["-M"],
        &["-r"],
        &["-b", "-r"],
        &["-f", "-b"],
        &["-s"],
        &["-u"],
    ]
}

/// `cases` returns the command lines the order test compares.
fn cases() -> Vec<Case> {
    let mut list: Vec<Case> = Vec::new();
    // One key with every option letter on every position, on the blank splitting.
    for letter in letters() {
        for position in positions() {
            let definition = format!("{position}{letter}");
            list.push(case(&[], std::slice::from_ref(&definition)));
        }
    }
    // One key with every option letter on a shorter set of positions, on every `-t`.
    for separator in ["-t,", "-t ", "-t\\0", "-t:"] {
        for letter in letters() {
            for position in short_positions() {
                let definition = format!("{position}{letter}");
                list.push(case(&[separator], std::slice::from_ref(&definition)));
            }
        }
    }
    // Several keys, with the options of the whole command beside them.
    for flags in global_flags() {
        for definitions in key_lists() {
            let definitions = owned(&definitions);
            list.push(case(flags, &definitions));
            for separator in ["-t,", "-t "] {
                let with_separator: Vec<&'static str> = std::iter::once(separator)
                    .chain(flags.iter().copied())
                    .collect();
                list.push(case(&with_separator, &definitions));
            }
        }
    }
    list
}

/// `global_of` returns the options of the whole command that `flags` name.
fn global_of(flags: &[&str]) -> Global {
    let mut global = Global::default();
    for &flag in flags {
        match flag {
            "-b" => global.ignore_leading_blanks = true,
            "-d" => global.dictionary = true,
            "-f" => global.ignore_case = true,
            "-i" => global.ignore_nonprinting = true,
            "-r" => global.reverse = true,
            "-n" => global.order = Order::Numeric,
            "-h" => global.order = Order::HumanNumeric,
            "-M" => global.order = Order::Month,
            _ => {}
        }
    }
    global
}

/// `separator_of` returns the separator the `-t` flag of `flags` names.
fn separator_of(flags: &[&str]) -> Result<Option<u8>, Error> {
    for &flag in flags {
        if let Some(argument) = flag.strip_prefix("-t") {
            return parse_separator(argument.as_bytes()).map(Some);
        }
    }
    Ok(None)
}

/// `edge_lines` returns one line for every case the keys of a field must not get wrong.
fn edge_lines() -> Vec<&'static [u8]> {
    vec![
        b"",
        b" ",
        b"\t",
        b" \t ",
        b"\t\t",
        b"a",
        b"a,",
        b",a",
        b",,",
        b",,a",
        b"a,,b",
        b"a,b,c",
        b",b,",
        b" a b",
        b"a  b",
        b"a\tb",
        b"a\t\tb",
        b"\ta",
        b"a ",
        b" a",
        b"a \t b \t c",
        b"a\tb\tc\td",
        b"1,2",
        b"10,2",
        b"9,10",
        b"-1,x",
        b"1.5,y",
        b"1 2",
        b"10 2",
        b"9 10",
        b" 1 ",
        b"\t-5",
        b"- 5",
        b"JAN,x",
        b"DEC,x",
        b"NOV,y",
        b"ja",
        b"xJAN",
        b"1K",
        b"9K",
        b"1k,x",
        b"0",
        b"00",
        b"\x00",
        b"a\x00b",
        b"a\x01b",
        b"\xff,",
        b"\x80",
        b"\x00,a",
        b"a\x00,b",
    ]
}

/// `drawn_lines` returns `count` lines from short alphabets, so that runs of equal keys
/// and empty fields are frequent.
fn drawn_lines(rng: &mut Rng, count: usize) -> Vec<Vec<u8>> {
    const ALPHABETS: [&[u8]; 9] = [
        b"ab",
        b"ab \t",
        b"ab,",
        b"ab\x00,",
        b"0 1",
        b"0.1 \t",
        b"JAne \t",
        b"KkM \t",
        b"\x01\x7f\xffab\t,",
    ];
    (0..count)
        .map(|_| {
            let alphabet = *rng.pick(&ALPHABETS);
            let length = rng.below(30);
            (0..length).map(|_| letter(rng, alphabet)).collect()
        })
        .collect()
}

/// `corpus` returns the lines one command line is checked on: three copies of every edge
/// line, so that runs of equal keys are frequent, and lines drawn by `rng`.
fn corpus(rng: &mut Rng) -> Vec<Vec<u8>> {
    let mut lines: Vec<Vec<u8>> = Vec::new();
    for _ in 0..3 {
        lines.extend(edge_lines().into_iter().map(<[u8]>::to_vec));
    }
    lines.extend(drawn_lines(rng, 700));
    lines
}

/// `fast_lexicographic` reports when uutils 0.10.0 takes the whole-line fast path of
/// `compare_by`, and it does for the same command lines as `can_use_fast_lexicographic` of
/// `sort.rs`: one key, that key the whole line, and none of the whole command's `-b -d -f
/// -i -n -h -M -g -V -R`. The fast path compares the raw lines and returns at once, so it
/// honors only the whole command's `-r`, never the `-r` of the key — the check of
/// `can_use_fast_lexicographic` leaves the `reverse` of the selector out. `-t` is left out
/// of the check too, so a separator does not keep the fast path away.
fn fast_lexicographic(keys: &[Key], global: &Global) -> bool {
    let [key] = keys else {
        return false;
    };
    key.order == Order::Bytes
        && key.to.is_none()
        && key.from.field == 1
        && key.from.char == 1
        && !key.from.ignore_blanks
        && !key.dictionary
        && !key.ignore_case
        && !key.ignore_nonprinting
        && global.order == Order::Bytes
        && !global.ignore_leading_blanks
        && !global.dictionary
        && !global.ignore_case
        && !global.ignore_nonprinting
}

/// `whole_line_float` returns the value `Line::create` of uutils 0.10.0 reads out of a
/// whole line for the whole command's `-n`, and which `compare_by` then puts before the
/// keys: the line without an ASCII letter, of valid UTF-8, without a `+` before its first
/// non-blank byte, and a number Rust reads as `f64`.
fn whole_line_float(line: &[u8]) -> Option<f64> {
    if line.iter().any(u8::is_ascii_alphabetic) {
        return None;
    }
    let text = std::str::from_utf8(line).ok()?;
    if text.trim_ascii_start().starts_with('+') {
        return None;
    }
    text.parse::<f64>().ok()
}

/// `keys_of` parses the definitions of `case`, and returns the separator with them.
fn keys_of(item: &Case) -> Result<(Vec<Key>, Option<u8>), Error> {
    let separator = separator_of(&item.flags)?;
    let definitions: Vec<&str> = item.definitions.iter().map(String::as_str).collect();
    parse_keys(&definitions, &global_of(&item.flags)).map(|keys| (keys, separator))
}

/// `expected` returns the lines in the order the joined keys put them under `mode`, joined
/// `comparator` returns the pair order uutils 0.10.0 puts on two lines of `lines` by index:
/// the joined keys of the module, with the whole-line last resort that uutils adds under
/// neither `-s` nor `-u`, and with the two whole-line fast paths of uutils 0.10.0 that
/// decide a pair before the keys are read.
/// `comparator` returns the pair order uutils 0.10.0 puts on two lines of `lines` by index:
/// the joined keys of the module, with the whole-line last resort that uutils leaves out
/// under `-s` or `-u`, and with the whole-line lexicographic path that decides a pair before
/// the keys are read.
fn comparator<'a>(
    keys: &[Key],
    global: &Global,
    separator: Option<u8>,
    lines: &'a [&'a [u8]],
    stable: bool,
    unique: bool,
) -> impl Fn(&usize, &usize) -> Ordering + Clone + 'a {
    let fast = fast_lexicographic(keys, global);
    let keys_run = Run::default();
    let joined_keys: Vec<Vec<u8>> = if fast {
        lines.iter().map(|line| (*line).to_vec()).collect()
    } else {
        lines
            .iter()
            .map(|line| {
                let mut key = Vec::new();
                append_keys(keys, line, separator, &keys_run, &mut key)
                    .expect("the test only builds keys of a buildable order");
                key
            })
            .collect()
    };
    let backward = global.reverse;
    let last_resort = !stable && !unique;
    move |a: &usize, b: &usize| -> Ordering {
        let reverse = |compare: Ordering| {
            if backward { compare.reverse() } else { compare }
        };
        if fast {
            return reverse(lines[*a].cmp(lines[*b]));
        }
        let compare = joined_keys[*a].cmp(&joined_keys[*b]);
        if compare != Ordering::Equal {
            compare
        } else if last_resort && lines[*a] != lines[*b] {
            reverse(lines[*a].cmp(lines[*b]))
        } else {
            compare
        }
    }
}

/// `expected` returns the lines in the order the comparator of uutils 0.10.0 puts them,
/// joined as output for it. The caller adds the last resort of the whole line and the global
/// `-r`, as the module doc states, and the whole-line lexicographic path of uutils 0.10.0 is
/// added here too, because it decides a pair before the keys are read.
fn expected(
    keys: &[Key],
    global: &Global,
    separator: Option<u8>,
    lines: &[&[u8]],
    stable: bool,
    unique: bool,
    terminator: u8,
) -> Vec<u8> {
    let compare = comparator(keys, global, separator, lines, stable, unique);
    let mut order: Vec<usize> = (0..lines.len()).collect();
    order.sort_by(|a, b| compare(a, b));
    let mut out = Vec::new();
    let mut previous: Option<usize> = None;
    for &index in &order {
        if unique && previous.is_some_and(|kept| compare(&kept, &index) == Ordering::Equal) {
            continue;
        }
        out.extend_from_slice(lines[index]);
        out.push(terminator);
        previous = Some(index);
    }
    out
}

/// `seed_of` returns the fixed seed of one command line.
fn seed_of(flags: &[&str], definitions: &[String]) -> u64 {
    let mut hash: u64 = 0x5EED_7734_9ABC_DEF0;
    for byte in flags.concat().as_bytes() {
        hash = hash.wrapping_mul(0x100_0000_01b3) ^ u64::from(*byte);
    }
    for byte in definitions.concat().as_bytes() {
        hash = hash.wrapping_mul(0x100_0000_01b3) ^ u64::from(*byte);
    }
    hash
}

/// `run` runs uutils with `arguments` over `input` in the C locale.
fn run<S: AsRef<OsStr>>(arguments: &[S], input: &[u8]) -> (Option<i32>, Vec<u8>, String) {
    let mut command = Command::new(uutils());
    command
        .args(arguments)
        .env("LC_ALL", "C")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = command.spawn().expect("uutils starts");
    // uutils may end on a command line it refuses before it reads, which closes the pipe.
    if let Err(error) = child
        .stdin
        .as_mut()
        .expect("the stdin pipe")
        .write_all(input)
    {
        assert_eq!(
            error.kind(),
            ErrorKind::BrokenPipe,
            "uutils reads the input: {error}"
        );
    }
    let output = child.wait_with_output().expect("uutils ends");
    (
        output.status.code(),
        output.stdout,
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

/// `message_of` returns the message uutils put after its program name, without the hint
/// that a usage error adds.
fn message_of(stderr: &str) -> String {
    // uutils names a message by the name it was called with, which is the last part of the
    // path the search returned, not the whole path. The hint behind the message names the
    // program by the key parser and by the separator parser differently: the key parser
    // writes the bare name, the separator parser the whole path it was started with.
    let path = uutils();
    let shown = path.file_name().unwrap_or_default();
    let prefix = format!("{}: ", shown.to_string_lossy());
    let rest = stderr
        .strip_prefix(prefix.as_str())
        .unwrap_or(stderr)
        .trim_end_matches('\n');
    let hint = |name: &str| format!("\nTry '{name} --help' for more information.");
    let bare = shown.to_string_lossy();
    let without_hint = rest
        .strip_suffix(hint(&path.display().to_string()).as_str())
        .or_else(|| rest.strip_suffix(hint(&bare).as_str()))
        .unwrap_or(rest);
    without_hint.to_string()
}

/// `arguments_of` returns the command line of one run.
fn arguments_of(item: &Case, mode: Mode, terminator: u8) -> Vec<&str> {
    let mut arguments: Vec<&str> = item.flags.clone();
    for definition in &item.definitions {
        arguments.push("-k");
        arguments.push(definition);
    }
    match mode {
        Mode::Default => {}
        Mode::Stable => arguments.push("-s"),
        Mode::Unique => arguments.push("-u"),
    }
    if terminator == 0 {
        arguments.push("-z");
    }
    arguments
}

/// `lines_of` returns the input bytes of one command line and the lines uutils sees in them,
/// for one terminator. The lines are the corpus drawn with the seed of the command line, and
/// for a command line with `-n` they hold at most one line that uutils reads as a plain
/// whole-line number. uutils 0.10.0 reads such a line as a number before it reads the keys at
/// all, and keeps that reading in `line_num_floats` of `sort.rs`; it orders two plain numbers
/// by their value while every other pair goes by the keys, which makes the comparator of
/// uutils itself intransitive as soon as the input holds two plain numbers and one line that
/// falls between them by key. The order those command lines come out in is then the order its
/// own sort algorithm happens to reach, not an order any key can give, so one plain number is
/// the most the input holds. The cap sits on the lines after the split, because a drawn line
/// that holds the terminator is two lines to uutils.
fn lines_of(item: &Case, terminator: u8) -> (Vec<u8>, Vec<Vec<u8>>) {
    let mut rng = Rng::new(seed_of(&item.flags, &item.definitions));
    let drawn = corpus(&mut rng);
    let first = joined(
        &drawn.iter().map(Vec::as_slice).collect::<Vec<&[u8]>>(),
        terminator,
    );
    let mut lines = split(&first, terminator)
        .iter()
        .map(|line| (*line).to_vec())
        .collect::<Vec<Vec<u8>>>();
    if global_of(&item.flags).order == Order::Numeric {
        let mut numbers = 0;
        lines.retain(|line| {
            if whole_line_float(line).is_none() {
                return true;
            }
            numbers += 1;
            numbers == 1
        });
    }
    let input = joined(
        &lines.iter().map(Vec::as_slice).collect::<Vec<&[u8]>>(),
        terminator,
    );
    (input, lines)
}

/// `check` compares one command line, one mode and one terminator with uutils: the output
/// bytes where uutils sorts, the message and the status where it refuses.
fn check(item: &Case, mode: Mode, terminator: u8) {
    let seed = seed_of(&item.flags, &item.definitions);
    let (input, owned) = lines_of(item, terminator);
    let lines: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();
    let arguments = arguments_of(item, mode, terminator);
    // The -s and -u of the case's own flags weigh on the comparator of uutils just as the
    // flag of the mode does: either of them leaves the last resort of the whole line out.
    let stable = mode == Mode::Stable || item.flags.contains(&"-s");
    let unique = mode == Mode::Unique || item.flags.contains(&"-u");
    let (status, stdout, stderr) = run(&arguments, &input);
    match keys_of(item) {
        Err(error) => {
            assert!(
                !status.is_some_and(|code| code == 0),
                "{arguments:?} sorted, but the module refused: {error}"
            );
            assert_eq!(status, Some(2), "{arguments:?} ended with another status");
            assert_eq!(message_of(&stderr), error.message(), "{arguments:?}");
        }
        Ok((keys, separator)) => {
            assert!(
                status.is_some_and(|code| code == 0),
                "{arguments:?} failed: {stderr}"
            );
            let wanted = expected(
                &keys,
                &global_of(&item.flags),
                separator,
                &lines,
                stable,
                unique,
                terminator,
            );
            if stdout != wanted {
                report(&arguments, seed, lines.len(), terminator, &stdout, &wanted);
            }
        }
    }
}

#[test]
fn the_default_order_is_the_joined_key_then_the_whole_line() {
    for item in &cases() {
        for terminator in [b'\n', 0] {
            check(item, Mode::Default, terminator);
        }
    }
}

#[test]
fn the_stable_order_is_the_joined_key_alone() {
    for item in &cases() {
        for terminator in [b'\n', 0] {
            check(item, Mode::Stable, terminator);
        }
    }
}

#[test]
fn the_unique_order_keeps_the_first_line_of_every_run_of_equal_keys() {
    for item in &cases() {
        for terminator in [b'\n', 0] {
            check(item, Mode::Unique, terminator);
        }
    }
}

/// `wrong_definitions` returns definitions uutils refuses, with the message it prints.
fn wrong_definitions() -> Vec<(&'static str, &'static str)> {
    vec![
        (
            "",
            "invalid number at field start: invalid count at start of ''",
        ),
        (
            "x",
            "invalid number at field start: invalid count at start of 'x'",
        ),
        (
            ".1",
            "invalid number at field start: invalid count at start of '.1'",
        ),
        ("0", "field number is zero: invalid field specification '0'"),
        (
            "0,1",
            "field number is zero: invalid field specification '0,1'",
        ),
        (
            "1,0",
            "field number is zero: invalid field specification '1,0'",
        ),
        (
            "1.",
            "invalid number after '.': invalid count at start of ''",
        ),
        (
            "1.x",
            "invalid number after '.': invalid count at start of 'x'",
        ),
        (
            "1..1",
            "invalid number after '.': invalid count at start of '.1'",
        ),
        (
            "1,",
            "invalid number after ',': invalid count at start of ''",
        ),
        (
            "1,x",
            "invalid number after ',': invalid count at start of 'x'",
        ),
        (
            "1 1",
            "stray character in field spec: invalid field specification '1 1'",
        ),
        (
            "1'x",
            "stray character in field spec: invalid field specification \"1'x\"",
        ),
        (
            "1\"x",
            "stray character in field spec: invalid field specification '1\"x'",
        ),
        (
            "1\\x",
            "stray character in field spec: invalid field specification '1\\x'",
        ),
        (
            "1\tx",
            "stray character in field spec: invalid field specification $'1\\tx'",
        ),
        (
            "1,x,y",
            "invalid number after ',': invalid count at start of 'x,y'",
        ),
        (
            "1.2.3",
            "stray character in field spec: invalid field specification '1.2.3'",
        ),
        (
            "1,2n3",
            "stray character in field spec: invalid field specification '1,2n3'",
        ),
    ]
}

#[test]
fn a_wrong_definition_gives_the_message_and_the_status_of_uutils() {
    for (definition, wanted) in wrong_definitions() {
        let (status, _stdout, stderr) = run(&["-k", definition], b"a\n");
        assert_eq!(status, Some(2), "-k {definition} ended with another status");
        assert_eq!(
            message_of(&stderr),
            wanted,
            "-k {definition} printed another message"
        );
        let error = parse_key(definition, &Global::default())
            .err()
            .unwrap_or_else(|| panic!("-k {definition} parsed in the module"));
        assert_eq!(error.message(), wanted, "-k {definition}");
    }
}

/// `wrong_separators` returns `-t` arguments uutils refuses, with its message.
fn wrong_separators() -> Vec<(&'static str, &'static str)> {
    vec![
        ("", "separator must be exactly one character long: ''"),
        ("ab", "separator must be exactly one character long: 'ab'"),
        (
            "\u{ff}",
            "separator must be exactly one character long: '\u{ff}'",
        ),
    ]
}

#[test]
fn a_wrong_separator_gives_the_message_and_the_status_of_uutils() {
    for (argument, wanted) in wrong_separators() {
        let (status, _stdout, stderr) = run(&["-t", argument, "-k", "1,1"], b"a\n");
        assert_eq!(status, Some(2), "-t {argument} ended with another status");
        assert_eq!(
            message_of(&stderr),
            wanted,
            "-t {argument} printed another message"
        );
        let error =
            parse_separator(argument.as_bytes()).expect_err("-t argument parsed in the module");
        assert_eq!(error.message(), wanted, "-t {argument}");
    }
}

#[test]
fn the_zero_byte_separator_of_the_two_character_argument_is_the_zero_byte() {
    assert_eq!(parse_separator(br"\0"), Ok(0));
    for (argument, wanted) in [(",", b','), (" ", b' '), (":", b':'), ("b", b'b')] {
        assert_eq!(parse_separator(argument.as_bytes()), Ok(wanted));
        let (status, _stdout, stderr) = run(&["-t", argument, "-k", "2,2"], b"b,1\na,2\n");
        assert_eq!(status, Some(0), "-t {argument} failed: {stderr}");
    }
}

#[test]
fn the_letter_v_names_the_one_order_that_has_no_key_of_its_own() {
    let key = parse_key("2V", &Global::default()).expect("the definition parses");
    assert_eq!(key.order, Order::Version);
    assert_eq!(key.options(&Run::default()), None);
    let error = append_keys(
        std::slice::from_ref(&key),
        b"a b",
        None,
        &Run::default(),
        &mut Vec::new(),
    )
    .expect_err("the order of -V is not transitive, so no key holds it");
    assert_eq!(error, Error::UnbuiltOrder(Order::Version));
    // uutils runs the definition, so the refusal of the key is the module's own.
    let (status, _stdout, stderr) = run(&["-k", "2V"], b"a b\nb a\n");
    assert_eq!(status, Some(0), "-k 2V failed: {stderr}");
}

#[test]
fn the_letters_g_and_r_name_an_order_whose_key_the_module_builds() {
    // uutils runs both, and the module gives both a key of their own: `-g` the key of the
    // decimal value, `-R` the rank of the group the selection is in.
    for (letter, order) in [('g', Order::GeneralNumeric), ('R', Order::Random)] {
        let definition = format!("2{letter}");
        let key = parse_key(&definition, &Global::default())
            .unwrap_or_else(|error| panic!("-k {definition} failed: {error}"));
        assert_eq!(key.order, order);
        assert!(
            key.options(&Run::default()).is_some(),
            "-k {definition} has no key"
        );
        let mut key_bytes = Vec::new();
        append_keys(
            std::slice::from_ref(&key),
            b"a b",
            None,
            &Run::default(),
            &mut key_bytes,
        )
        .unwrap_or_else(|error| panic!("-k {definition} builds no key: {error}"));
        assert!(!key_bytes.is_empty(), "-k {definition} built an empty key");
        let (status, _stdout, stderr) = run(&["-k", definition.as_str()], b"a b\nb a\n");
        assert_eq!(status, Some(0), "-k {definition} failed: {stderr}");
    }
}

#[test]
fn two_lines_of_one_random_key_group_built_of_their_selection_are_equal() {
    // The group of `-R` is what the filters leave of the selection, not the whole line:
    // `custom_str_cmp` of the reference decides which lines one group holds.
    let key = parse_key("1,1fR", &Global::default()).expect("the definition parses");
    let with_salt = Run {
        random_salt: [7; sortnet_textorder::SALT_LEN],
        ..Run::default()
    };
    let bytes_of = |line: &[u8]| {
        let mut key_bytes = Vec::new();
        append_keys(
            std::slice::from_ref(&key),
            line,
            None,
            &with_salt,
            &mut key_bytes,
        )
        .expect("a buildable order");
        key_bytes
    };
    assert_eq!(bytes_of(b"AB x"), bytes_of(b"ab y"), "one group, two keys");
    assert_ne!(bytes_of(b"AB x"), bytes_of(b"AC y"), "two groups, one key");
    // Another salt puts the same groups in another place.
    let other = Run {
        random_salt: [8; sortnet_textorder::SALT_LEN],
        ..Run::default()
    };
    let mut other_bytes = Vec::new();
    append_keys(
        std::slice::from_ref(&key),
        b"AB x",
        None,
        &other,
        &mut other_bytes,
    )
    .expect("a buildable order");
    assert_ne!(bytes_of(b"AB x"), other_bytes, "the salt weighs nothing");
}

#[test]
fn a_key_of_an_unbuilt_order_is_reported_before_the_line_is_read() {
    let keys = parse_keys(&["1", "2V"], &Global::default()).expect("both definitions parse");
    assert_eq!(keys[1].order, Order::Version);
    // The order is known from the key, so the caller never reads a line to find it out.
    assert!(
        keys[0].options(&Run::default()).is_some() && keys[1].options(&Run::default()).is_none()
    );
}

#[test]
fn the_joined_key_is_never_a_proper_prefix_of_another_joined_key() {
    let mut rng = Rng::new(0x0005_F1E1);
    let lines = drawn_lines(&mut rng, 400);
    let keys_run = Run::default();
    for definitions in key_lists() {
        let keys = parse_keys(&definitions, &Global::default()).expect("a valid key list");
        let mut keys_of_lines: Vec<Vec<u8>> = Vec::new();
        for separator in [None, Some(b','), Some(b' ')] {
            for line in &lines {
                let mut key = Vec::new();
                append_keys(&keys, line, separator, &keys_run, &mut key)
                    .expect("a buildable order");
                keys_of_lines.push(key);
            }
        }
        keys_of_lines.sort();
        keys_of_lines.dedup();
        for pair in keys_of_lines.windows(2) {
            assert!(
                !pair[1].starts_with(&pair[0][..]) || pair[0].len() == pair[1].len(),
                "a joined key is a proper prefix of the next for {definitions:?}"
            );
        }
    }
}

/// `legacy_pairs` returns argument pairs of the old form and the definition uutils builds.
fn legacy_pairs() -> Vec<(&'static str, Option<&'static str>, &'static str)> {
    vec![
        ("+1", None, "2"),
        ("+0", None, "1"),
        ("+1", Some("-1"), "2,1"),
        ("+1", Some("-2"), "2,2"),
        ("+0", Some("-0"), "1,1"),
        ("+1.2", None, "2.3"),
        ("+1.2", Some("-2.4"), "2.3,3.4"),
        ("+1b", None, "2b"),
        ("+1", Some("-1b"), "2,1b"),
        (
            "+1",
            Some("-1.18446744073709551615R"),
            "2,2.18446744073709551615R",
        ),
        (
            "+1",
            Some("-1.18446744073709551615"),
            "2,2.18446744073709551615",
        ),
        ("+18446744073709551615", None, "18446744073709551615"),
        ("+1", Some("-0.5"), "2,1.5"),
        ("+1", Some("-2x"), "2,2x"),
    ]
}

#[test]
fn the_old_form_translates_to_the_key_definition_of_uutils() {
    let input = b"b b b\na a b\na b a\n";
    for (from, to, wanted) in legacy_pairs() {
        let built = legacy_key_definition(from, to).expect("uutils reads this pair");
        assert_eq!(built, wanted, "{from} {to:?}");
        // uutils must agree with the translation: the same status, the same message and
        // the same order, except for `R`, which hashes with a fresh salt every run.
        let pair_arguments: Vec<&str> = match to {
            None => vec![from],
            Some(second) => vec![from, second],
        };
        let (pair_status, pair_stdout, pair_stderr) = run(&pair_arguments, input);
        let (key_status, key_stdout, key_stderr) = run(&["-k", &built], input);
        assert_eq!(pair_status, key_status, "{from} {to:?} is not -k {built}");
        assert_eq!(pair_stderr, key_stderr, "{from} {to:?} is not -k {built}");
        if !built.contains('R') {
            assert_eq!(pair_stdout, key_stdout, "{from} {to:?} is not -k {built}");
        }
    }
}

#[test]
fn the_saturating_end_of_the_old_form_names_a_key_of_the_random_order() {
    let built = legacy_key_definition("+1", Some("-1.18446744073709551615R"))
        .expect("uutils reads this pair");
    assert_eq!(built, "2,2.18446744073709551615R");
    let key = parse_key(&built, &Global::default()).expect("the definition parses");
    assert_eq!(key.from.field, 2);
    assert_eq!(
        key.to,
        Some(KeyPosition {
            field: 2,
            char: usize::MAX,
            ignore_blanks: false,
        })
    );
    assert_eq!(key.order, Order::Random);
    // uutils reads the pair and the definition alike: both run, and the random order is
    // hashed with a fresh salt in each run, so no line order can be compared here.
    let (pair_status, _stdout, pair_stderr) = run(&["+1", "-1.18446744073709551615R"], b"a b\n");
    let (key_status, _stdout, key_stderr) = run(&["-k", &built], b"a b\n");
    assert_eq!(pair_status, Some(0), "the pair failed: {pair_stderr}");
    assert_eq!(key_status, Some(0), "the definition failed: {key_stderr}");
}

#[test]
fn an_argument_the_old_form_does_not_read_stays_an_argument() {
    for (from, to) in [("+1", Some("-x")), ("+x", None), ("+", None), ("-1", None)] {
        assert_eq!(legacy_key_definition(from, to), None, "{from} {to:?}");
    }
    // The half that fails to parse is the reason, and it fails on its own too.
    for spec in ["x", "", ".1", "1.", "-1", "+1"] {
        assert_eq!(legacy_position(spec), None, "{spec}");
    }
    assert_eq!(
        legacy_position("1"),
        Some(LegacyPosition {
            field: 1,
            char: 0,
            options: String::new(),
        })
    );
    assert_eq!(
        legacy_position("2.3b"),
        Some(LegacyPosition {
            field: 2,
            char: 3,
            options: "b".to_string(),
        })
    );
    assert_eq!(
        legacy_position("4.0"),
        Some(LegacyPosition {
            field: 4,
            char: 0,
            options: String::new(),
        })
    );
}

/// `refused_letter_pairs` returns the pairs of option letters on a key that uutils refuses,
/// with the message it prints for them.
fn refused_letter_pairs() -> Vec<(&'static str, &'static str)> {
    vec![
        ("dn", "options '-dn' are incompatible"),
        ("Mn", "options '-Mn' are incompatible"),
        ("nV", "options '-nV' are incompatible"),
        ("nR", "options '-nR' are incompatible"),
        ("gV", "options '-gV' are incompatible"),
        ("gh", "options '-gh' are incompatible"),
    ]
}

#[test]
fn two_orders_that_exclude_each_other_on_a_key_give_the_message_of_uutils() {
    for (letters, wanted) in refused_letter_pairs() {
        // The pair on a key of its own, and the same pair spread over the two ends of a key.
        for definition in [format!("1{letters}"), format!("1,1{letters}")] {
            let (status, _stdout, stderr) = run(&["-k", definition.as_str()], b"a\n");
            assert_eq!(status, Some(2), "-k {definition} ended with another status");
            assert_eq!(
                message_of(&stderr),
                wanted,
                "-k {definition} printed another message"
            );
            let error = parse_key(&definition, &Global::default())
                .err()
                .unwrap_or_else(|| panic!("-k {definition} parsed in the module"));
            assert_eq!(error.message(), wanted, "-k {definition}");
        }
    }
}

#[test]
fn two_orders_that_exclude_each_other_on_the_whole_line_give_the_message_of_uutils() {
    // The whole command names one order, so the module holds only a pair of one order and
    // one filter here. The pairs of two orders are the business of the option parser of the
    // caller, and uutils_sort.rs of `ssort` compares those with uutils.
    let global = Global {
        order: Order::Numeric,
        dictionary: true,
        ..Global::default()
    };
    let (status, _stdout, stderr) = run(&["-d", "-n"], b"a\n");
    assert_eq!(status, Some(2), "-dn ended with another status");
    assert_eq!(
        message_of(&stderr),
        "options '-dn' are incompatible",
        "-dn printed another message"
    );
    let error = global
        .options(&Run::default())
        .expect_err("-dn parsed in the module");
    assert_eq!(error.message(), "options '-dn' are incompatible", "-dn");
}

/// `legacy_argument_pairs` returns the arguments of the old form with the arguments uutils
/// hands its option parser instead. A pair of the old form becomes the one word `-k` with its
/// definition pasted behind the letter, because an option that takes a value reads the word
/// behind it, and a second word would reach the parser as an operand of its own.
fn legacy_argument_pairs() -> Vec<(Vec<&'static str>, Vec<&'static str>)> {
    vec![
        // A start alone names a key with no end, and the argument behind it stays what it
        // is, because it is no end of a key.
        (vec!["+1"], vec!["-k2"]),
        (vec!["+1", "-x"], vec!["-k2", "-x"]),
        (vec!["+1", "file"], vec!["-k2", "file"]),
        (vec!["+1", "-2"], vec!["-k2,2"]),
        (vec!["+1.2", "-2.4"], vec!["-k2.3,3.4"]),
        (vec!["+0b"], vec!["-k1b"]),
        // An end that is no readable position leaves both arguments alone.
        (vec!["+1", "-2."], vec!["+1", "-2."]),
        // Behind `--` every argument is a file name.
        (vec!["--", "+1", "-2"], vec!["--", "+1", "-2"]),
        (vec!["+1", "--", "-2"], vec!["-k2", "--", "-2"]),
        // An argument that is no position of its own stays what it is.
        (vec!["+x"], vec!["+x"]),
        (vec!["+1x", "-2"], vec!["-k2x,2"]),
    ]
}

#[test]
fn the_old_form_becomes_the_key_arguments_that_uutils_hands_its_parser() {
    for (arguments, wanted) in legacy_argument_pairs() {
        let given: Vec<OsString> = arguments.iter().map(|arg| OsString::from(*arg)).collect();
        let found: Vec<String> = rewrite_legacy_arguments(given)
            .0
            .iter()
            .map(|arg| arg.to_string_lossy().into_owned())
            .collect();
        assert_eq!(found, wanted, "{arguments:?}");
    }
}

#[test]
fn the_old_form_and_the_rewritten_arguments_sort_the_same_lines() {
    let input = b"b b b\na a b\na b a\n";
    for (arguments, _) in legacy_argument_pairs() {
        // The walk stops at `--`, and uutils would read the file named `--` of no argument
        // list at all.
        if arguments.contains(&"--") {
            continue;
        }
        let given: Vec<OsString> = arguments.iter().map(|arg| OsString::from(*arg)).collect();
        let (rewritten, pairs) = rewrite_legacy_arguments(given);
        let shown: Vec<String> = rewritten
            .iter()
            .map(|arg| arg.to_string_lossy().into_owned())
            .collect();
        // The walk names a pair by the one word it wrote for it, which holds the letter `-k`
        // with the definition of the key pasted behind it.
        for pair in &pairs {
            let written = rewritten[pair.argument].to_string_lossy().into_owned();
            assert!(
                written.starts_with("-k") && written.len() > 2,
                "{arguments:?}: the pair at {} names {written}",
                pair.argument
            );
        }
        let (pair_status, pair_stdout, pair_stderr) = run(&arguments, input);
        let (key_status, key_stdout, key_stderr) = run(&rewritten, input);
        assert_eq!(pair_status, key_status, "{arguments:?} is not {shown:?}");
        assert_eq!(pair_stderr, key_stderr, "{arguments:?} is not {shown:?}");
        assert_eq!(pair_stdout, key_stdout, "{arguments:?} is not {shown:?}");
    }
}

/// The lines the three ordering checks compare over all command lines: every one of the 1172
/// command lines of `cases` runs its corpus under each of the three orderings and under both
/// terminators, around a thousand lines for each command line.
const LINES_COMPARED: usize = 7_013_100;

#[test]
fn the_count_of_command_lines_and_lines_compared_is_recorded() {
    let every = cases();
    let mut lines_in_all = 0;
    let mut least = usize::MAX;
    let mut most = 0;
    for item in &every {
        for terminator in [b'\n', 0] {
            let count = lines_of(item, terminator).1.len();
            least = least.min(count);
            most = most.max(count);
            lines_in_all += 3 * count;
        }
    }
    println!(
        "{} command lines of {least}..={most} lines each, {lines_in_all} lines compared in all",
        every.len()
    );
    assert_eq!(every.len(), 1172, "the command lines changed their count");
    assert_eq!(lines_in_all, LINES_COMPARED, "the corpus changed its size");
}
