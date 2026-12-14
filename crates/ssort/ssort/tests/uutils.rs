//! `ssort` writes the bytes of the `sort` of uutils and ends with its status (design
//! decision D30). Every run has the C locale. The tests need uutils on a Linux
//! system, and take no other `sort` in its place.

#![cfg(target_os = "linux")]

use std::fs::{self, File};
use std::io::{BufRead as _, BufReader, Write as _};
use std::process::{Command, Output, Stdio};

use sortnet_testkit::Rng;
use sortnet_textorder::{Compare, Options, SALT_LEN, append_key, salt_from_bytes};

#[allow(dead_code, unreachable_pub)]
mod common;

use common::{Program, locale_ready, ssort, uutils, words};

/// The folder of one test, with the runs that compare the two programs in it. The folder of
/// the files is the shared one, removed at its end.
struct Folder(common::Folder);

impl Folder {
    fn new(name: &str) -> Folder {
        Folder(common::Folder::new("uutils", name))
    }

    fn write(&self, name: &str, content: &[u8]) {
        self.0.write(name.as_bytes(), content);
    }

    fn read(&self, name: &str) -> Vec<u8> {
        self.0.bytes(name)
    }

    fn command(&self, program: &Program, arguments: &[&str]) -> Command {
        let mut command = program.command();
        command
            .args(arguments)
            .current_dir(self.0.path())
            .stdin(Stdio::null());
        command
    }

    /// `run` runs `program` in the folder.
    fn run(&self, program: &Program, arguments: &[&str]) -> Output {
        self.command(program, arguments).output().unwrap()
    }

    /// `run_in` runs `program` in the folder with `LC_ALL` set to `locale`.
    fn run_in(&self, program: &Program, arguments: &[&str], locale: &str) -> Output {
        let mut command = self.command(program, arguments);
        command.env("LC_ALL", locale);
        command.output().unwrap()
    }

    /// `same_output_in` runs uutils and `ssort` in `locale` on `arguments` and compares
    /// their bytes.
    fn same_output_in(&self, arguments: &[&str], locale: &str) {
        let reference = self.run_in(&uutils(), arguments, locale);
        let ours = self.run_in(&ssort(), arguments, locale);
        assert_eq!(
            ours.status.code(),
            reference.status.code(),
            "{locale} {arguments:?}: {}",
            String::from_utf8_lossy(&ours.stderr)
        );
        if ours.stdout != reference.stdout {
            let (want, got) = (lines_of(&reference.stdout), lines_of(&ours.stdout));
            let first = want
                .iter()
                .zip(&got)
                .position(|(a, b)| a != b)
                .unwrap_or_else(|| want.len().min(got.len()));
            let window = first.saturating_sub(3)..(first + 3).min(want.len());
            panic!(
                "{locale} {arguments:?}: line {first} of {}\n  uutils: {:?}\n  ssort:  {:?}",
                want.len(),
                &want[window.clone()],
                &got[window],
            );
        }
    }

    /// `same_words_in` runs uutils and `ssort` in `locale` and compares their words.
    fn same_words_in(&self, arguments: &[&str], locale: &str) {
        let reference = self.run_in(&uutils(), arguments, locale);
        let ours = self.run_in(&ssort(), arguments, locale);
        assert_eq!(
            ours.status.code(),
            reference.status.code(),
            "{locale} {arguments:?}: {}",
            String::from_utf8_lossy(&ours.stderr)
        );
        assert_eq!(words(&ours), words(&reference), "{locale} {arguments:?}");
    }

    /// `compare` runs uutils and `ssort` and returns both results, after a check
    /// that their statuses are equal.
    fn compare(&self, arguments: &[&str]) -> (Output, Output) {
        let reference = self.run(&uutils(), arguments);
        let ours = self.run(&ssort(), arguments);
        assert_eq!(
            ours.status.code(),
            reference.status.code(),
            "{arguments:?}: {}",
            String::from_utf8_lossy(&ours.stderr)
        );
        (reference, ours)
    }

    fn same_output(&self, arguments: &[&str]) {
        let (reference, ours) = self.compare(arguments);
        assert!(
            ours.stdout == reference.stdout,
            "{arguments:?}: another output"
        );
    }

    fn same_words(&self, arguments: &[&str]) {
        let (reference, ours) = self.compare(arguments);
        assert_eq!(words(&ours), words(&reference), "{arguments:?}");
    }

    /// `same_marking` runs uutils and `ssort` on `arguments` and compares everything that
    /// a `--debug` run answers: the bytes it writes, which hold the marking of every line,
    /// the notes it says, and the status it ends with.
    fn same_marking(&self, arguments: &[&str]) {
        let (reference, ours) = self.compare(arguments);
        if ours.stdout != reference.stdout {
            let (want, got) = (lines_of(&reference.stdout), lines_of(&ours.stdout));
            let first = want
                .iter()
                .zip(&got)
                .position(|(a, b)| a != b)
                .unwrap_or_else(|| want.len().min(got.len()));
            let window = first.saturating_sub(4)..(first + 4).min(want.len());
            panic!(
                "{arguments:?}: another marking from line {first} of {}\n  uutils: \
                 {:?}\n  ssort:  {:?}",
                want.len(),
                &want[window.clone()],
                &got[window],
            );
        }
        assert_eq!(
            words(&ours),
            words(&reference),
            "{arguments:?}: another note"
        );
    }

    /// `same_marked_lines` runs uutils and `ssort` on `arguments` and compares the lines
    /// each wrote as a set, for a run whose order the two programs may draw apart.
    fn same_marked_lines(&self, arguments: &[&str]) {
        let (reference, ours) = self.compare(arguments);
        let (mut want, mut got) = (lines_of(&reference.stdout), lines_of(&ours.stdout));
        want.sort();
        got.sort();
        assert_eq!(want, got, "{arguments:?}: another marking");
        assert_eq!(
            words(&ours),
            words(&reference),
            "{arguments:?}: another note"
        );
    }
}

/// `drawn` returns `count` lines of up to `length` bytes of `alphabet`.
fn drawn(rng: &mut Rng, count: usize, length: u64, alphabet: &[u8]) -> Vec<u8> {
    let mut text = Vec::new();
    for _ in 0..count {
        text.extend(sortnet_testkit::line(rng, alphabet, 0, length as usize));
        text.push(b'\n');
    }
    text
}

/// `inputs` returns the edge cases of a byte order, and texts that are long enough
/// for the sort on several threads.
fn inputs() -> Vec<(&'static str, Vec<u8>)> {
    let mut rng = Rng::new(0x5EED);
    let prefixes = (0..80)
        .rev()
        .flat_map(|length| format!("{}\n", "a".repeat(length % 40)).into_bytes())
        .collect();
    let long_prefix = (0..40_000)
        .flat_map(|_| format!("{}{}\n", "x".repeat(100), rng.below(1000)).into_bytes())
        .collect();
    vec![
        ("empty", Vec::new()),
        ("one", b"b".to_vec()),
        ("open-end", b"b\na".to_vec()),
        ("blank", b"\n\na\n\n".to_vec()),
        ("zero-bytes", b"a\0b\na\0a\na\n\0\n\0\0\na\0\n".to_vec()),
        ("line-ends", b"a \na\t\na\r\na\nA\n a\n".to_vec()),
        ("high-bytes", b"\x80\n\xff\n\x7f\n\xc3\xa9\ne\n".to_vec()),
        ("prefixes", prefixes),
        ("short", drawn(&mut rng, 100_000, 4, b"ab \t\x80\0")),
        (
            "long",
            drawn(&mut rng, 40_000, 60, b"abcdefghij 0123456789"),
        ),
        ("few", drawn(&mut rng, 40_000, 1, b"abc")),
        ("long-prefix", long_prefix),
    ]
}

#[test]
fn the_output_is_the_output_of_uutils() {
    let folder = Folder::new("output");
    let options: [&[&str]; 10] = [
        &[],
        &["-r"],
        &["-u"],
        &["-r", "-u"],
        &["-s"],
        &["--parallel=1"],
        &["--parallel=4"],
        &["-t", ","],
        &["-z"],
        &["-z", "-r", "-u"],
    ];
    for (name, content) in inputs() {
        folder.write(name, &content);
        for options in options {
            folder.same_output(&[options, &[name]].concat());
            // The output of uutils is an input that is already in order.
            let ordered = folder.run(&uutils(), &[options, &[name]].concat()).stdout;
            folder.write("ordered", &ordered);
            folder.same_output(&[options, &["ordered"]].concat());
            // The same with a few lines behind it that are not in order.
            let first = content.split_inclusive(|&byte| byte == b'\n').take(20);
            let nearly: Vec<u8> = ordered.iter().chain(first.flatten()).copied().collect();
            folder.write("nearly", &nearly);
            folder.same_output(&[options, &["nearly"]].concat());
        }
    }
}

/// `values` returns lines of numbers, sizes, month names and marks. The short
/// alphabets make many lines compare equal.
fn values() -> Vec<(&'static str, Vec<u8>)> {
    let mut rng = Rng::new(0x5EED);
    let months = ["jan", "FEB", "Mar", "dec", " apr", "ma", "x"];
    let named: Vec<u8> = (0..20_000)
        .flat_map(|_| {
            let month = *rng.pick(&months);
            let mut line = month.as_bytes().to_vec();
            line.extend(drawn(&mut rng, 1, 3, b"aA 1"));
            line
        })
        .collect();
    vec![
        ("numbers", drawn(&mut rng, 20_000, 8, b"0123456789.- K,M")),
        ("months", named),
        ("marks", drawn(&mut rng, 20_000, 6, b"aAbB _.\t\x01\x80\0")),
        ("few", drawn(&mut rng, 30, 3, b"01aA -")),
    ]
}

#[test]
fn every_order_of_a_whole_line_is_that_of_uutils() {
    let folder = Folder::new("orders");
    let orders: [&[&str]; 15] = [
        &["-n"],
        &["-h"],
        &["-M"],
        &["-f"],
        &["-d"],
        &["-i"],
        &["-b"],
        &["-d", "-f"],
        &["-b", "-i", "-f"],
        &["-n", "-b", "-f"],
        &["--sort=numeric"],
        &["--sort=h"],
        &["--sort=month"],
        &["-g"],
        &["--sort=general-numeric"],
    ];
    let others: [&[&str]; 7] = [
        &[],
        &["-r"],
        &["-s"],
        &["-u"],
        &["-r", "-s"],
        &["-r", "-u"],
        &["-z", "--parallel=1"],
    ];
    for (name, content) in values() {
        folder.write(name, &content);
        for order in orders {
            for other in others {
                let options = [order, other].concat();
                let sort = [&options[..], &[name]].concat();
                folder.same_output(&sort);
                // A check of the input, of the output of uutils, and of that
                // output with a few lines behind it that are not in order.
                let ordered = folder.run(&uutils(), &sort).stdout;
                let first = content.split_inclusive(|&byte| byte == b'\n').take(3);
                let nearly: Vec<u8> = ordered.iter().chain(first.flatten()).copied().collect();
                folder.write("ordered", &ordered);
                folder.write("nearly", &nearly);
                for file in [name, "ordered", "nearly"] {
                    folder.same_words(&[&options[..], &["-c", file]].concat());
                }
            }
        }
    }
}

/// The lines a key has something to say about: comma-separated records, columns of
/// blanks, sizes, month names and version numbers. The short alphabets make many lines
/// share the key of a field.
fn records() -> Vec<(&'static str, Vec<u8>)> {
    let mut rng = Rng::new(0xFE1D);
    vec![
        ("csv", drawn(&mut rng, 20_000, 12, b"ab,0123456789.")),
        ("columns", drawn(&mut rng, 20_000, 11, b"ab 0123456789.")),
        ("sizes", drawn(&mut rng, 20_000, 9, b" 0123456789KMGTk")),
        ("months", drawn(&mut rng, 20_000, 8, b" janFebAprcl")),
        ("versions", drawn(&mut rng, 20_000, 9, b".0123456789ab~")),
    ]
}

/// The orders a key names, of which the last reaches the compare of the selection instead
/// of a key: a `-V` key has no key of its own, and it is in a test of its own because its
/// order is not transitive.
const KEY_ORDERS: [&[&str]; 11] = [
    &["-k", "1"],
    &["-k", "2,2"],
    &["-k", "1,2"],
    &["-k", "2.2,2.4"],
    &["-k", "2b,2"],
    &["-k", "1,1n"],
    &["-k", "2,2n"],
    &["-k", "2,2h"],
    &["-k", "2,2M"],
    &["-k", "2,2g"],
    &["-k", "2,2n", "-k", "1,1"],
];

/// The options of the run that a key list has to keep working with. The `-n` of the whole
/// command is left out: see the test that keeps the difference of that order.
const KEY_OTHERS: [&[&str]; 7] = [
    &[],
    &["-s"],
    &["-u"],
    &["-r"],
    &["-r", "-s"],
    &["-z", "--parallel=1"],
    &["-t", ","],
];

/// A key list sorts by the selections its keys name, in every order a key can name: with
/// the last resort of the whole line under `-r`, `-u` and `-s`, with a stable sort, under
/// the zero terminator and on one thread. A check of an input in that order names no line
/// out of order, and a check of that order with a few lines behind it that do not belong
/// names the line uutils names.
#[test]
fn every_order_of_a_key_is_that_of_uutils() {
    let folder = Folder::new("keys");
    for (name, content) in records() {
        folder.write(name, &content);
        for order in KEY_ORDERS {
            for other in KEY_OTHERS {
                let options = [order, other].concat();
                let sort = [&options[..], &[name]].concat();
                folder.same_output_in(&sort, "C");
                let ordered = folder.run(&uutils(), &sort).stdout;
                let first = content.split_inclusive(|&byte| byte == b'\n').take(3);
                let nearly: Vec<u8> = ordered.iter().chain(first.flatten()).copied().collect();
                folder.write("ordered", &ordered);
                folder.write("nearly", &nearly);
                for file in [name, "ordered", "nearly"] {
                    // A check that names a line of one of the two corpora whose lines can
                    // be read as a number is kept apart in
                    // `a_check_names_a_line_by_the_bytes_it_holds_not_by_the_number_it_reads`,
                    // because the reference writes the number it reads instead of the line.
                    if matches!(name, "versions" | "sizes") {
                        continue;
                    }
                    for check in ["-c", "-C"] {
                        folder.same_words(&[&options[..], &[check], &[file]].concat());
                    }
                }
            }
        }
    }
}

/// The character `-t` names as the space between two fields: a punctuation character, a
/// blank, a tab, the two characters that name the zero byte, a byte that is no ASCII
/// letter, and a character that names no field at all.
#[test]
fn the_separator_of_a_key_is_that_of_uutils() {
    let folder = Folder::new("separator");
    let mut rng = Rng::new(0x7AB);
    folder.write("csv", &drawn(&mut rng, 5_000, 14, b"ab,; 0123"));
    for separator in [",", ";", " ", "\t", "\\0", "x", "\u{e9}"] {
        for key in ["1,1", "2,2", "2,2n", "2.2,2.2"] {
            folder.same_output(&["-t", separator, "-k", key, "csv"]);
        }
    }
    // A separator of another count of characters is answered before an input is read.
    for separator in ["", "ab", ",;"] {
        folder.compare(&["-t", separator, "-k", "1,1", "csv"]);
        folder.compare(&["-t", separator, "-k", "1,1", "no-such-file"]);
    }
}

/// The old form of the key arguments, which the reference rewrites into `-k` before it
/// reads its options: a start alone, a start and an end, a start with a column, and the
/// letters of an order and of a reverse behind a position. The end of the largest count is
/// read too, which is what an option parser that saw the `-1.…` of that argument would
/// refuse.
#[test]
fn the_old_form_of_a_key_is_that_of_uutils() {
    let folder = Folder::new("legacy");
    // The corpora whose lines can be read as a number are left out here: a check of the
    // whole line names such a line by the number it reads, which is kept apart in
    // `a_check_names_a_line_by_the_bytes_it_holds_not_by_the_number_it_reads`.
    for (name, content) in records()
        .into_iter()
        .filter(|(name, _)| *name != "versions" && *name != "sizes")
    {
        folder.write(name, &content);
        for form in [
            vec!["+0"],
            vec!["+1"],
            vec!["+1", "-2"],
            vec!["+0.3"],
            vec!["+1.2", "-2.3"],
            vec!["+1n"],
            vec!["+0b", "-1"],
            vec!["+1n", "-2n"],
            vec!["+1", "-1.18446744073709551615n"],
            vec!["+1b"],
            vec!["+0", "-3"],
            vec!["+2", "-1.2"],
            vec!["+1M"],
        ] {
            let arguments = [&form[..], &[name]].concat();
            let ordered = folder.run(&uutils(), &arguments).stdout;
            folder.write("ordered", &ordered);
            for file in [name, "ordered"] {
                let line = [&form[..], &[file]].concat();
                folder.same_output(&line);
                folder.same_words(&[&["-c"], &line[..]].concat());
            }
        }
        // The letters of `-R` name the order that has no key both programs share, so the
        // order of the groups is left free here as it is in the key runs.
        let arguments = vec!["+1", "-1.18446744073709551615R", name];
        let reference = folder.run(&uutils(), &arguments);
        let ours = folder.run(&ssort(), &arguments);
        assert_eq!(
            ours.status.code(),
            reference.status.code(),
            "{arguments:?}: another status"
        );
        check_grouped(&arguments, &reference.stdout, &ours.stdout);
    }
    // With `-t` the old form is no key at all, and the argument is the name of a file.
    folder.same_words(&["-t", ",", "+1", "csv"]);
}

/// A check names the line that stands out of order by the number that whole line reads as, which
/// is the way the reference names it: the line `.1e3` is named `100` and the line `.0` is named
/// `0`. A line that reads as no number from end to end is named by the bytes the file holds for
/// it, as `9a` is. The order makes no difference to the naming: a line of `.1e3` stands for `100`
/// under the byte order, under `-n`, under `-g` and under `-V` alike, because the number is the
/// one the whole line reads as, which both programs read with the `C` library and keep beside the
/// line. The status, the name of the file and the number of the line are those of the reference
/// too.
#[test]
fn a_check_names_the_line_by_the_number_the_whole_line_reads_as() {
    let folder = Folder::new("check-bytes");
    folder.write("floats", b"9\n.1e3\n1e3\n.0\n-0.5\n");
    folder.write("words", b"x\n9a\n");
    folder.write("ints", b"20\n9\n");
    for (arguments, wanted) in [
        (vec!["-c", "floats"], "100\n"),
        (vec!["-c", "-n", "floats"], "100\n"),
        (vec!["-c", "-g", "floats"], "0\n"),
        (vec!["-c", "-h", "floats"], "100\n"),
        (vec!["-c", "-V", "floats"], "100\n"),
        (vec!["-c", "+0", "floats"], "100\n"),
        (vec!["-c", "words"], "9a\n"),
        (vec!["-c", "-n", "ints"], "9\n"),
    ] {
        let ours = folder.run(&ssort(), &arguments);
        let reference = folder.run(&uutils(), &arguments);
        assert_eq!(
            ours.status.code(),
            reference.status.code(),
            "{arguments:?}: another status"
        );
        let ours = String::from_utf8(ours.stderr).unwrap();
        let reference = String::from_utf8(reference.stderr).unwrap();
        assert!(
            ours.ends_with(&format!("disorder: {wanted}")),
            "{arguments:?}: ssort named the line otherwise: {ours}"
        );
        assert!(
            reference.ends_with(&format!("disorder: {wanted}")),
            "{arguments:?}: the reference named the line otherwise: {reference}"
        );
        // The two programs have different names, so the words are compared behind the name.
        let head = |text: &str| -> String {
            let before = text.split("disorder: ").next().unwrap();
            before
                .split_once(": ")
                .map_or(before, |(_, words)| words)
                .to_string()
        };
        assert_eq!(
            head(&ours),
            head(&reference),
            "{arguments:?}: another name of the file or of the line"
        );
    }
}

/// The direction of one key that spans the whole line comes from the whole command, the way
/// the reference reads it. The reference takes its shortest way for a key of one selection that
/// spans the whole line and asks for nothing but bytes, and that way never looks at the letters
/// of the key: its `-k 1r` is its `-k 1`, and only a global `-r` turns it around. `ssort` reads
/// such a key as the whole line under the direction of the command, so the letter of a lone key
/// moves no line in either program. A key with an end of its own, such as `-k 1,1r`, is no such
/// shortest way, and there the letter of the key rules in both programs.
#[test]
fn a_key_of_the_reverse_order_of_the_whole_line_takes_its_direction_from_the_command() {
    let folder = Folder::new("key-reverse");
    folder.write("records", b"b,2\na,1\nc,3\n");
    let plain = folder.run(&uutils(), &["-k", "1", "records"]).stdout;
    let mut wanted: Vec<&[u8]> = plain.split_inclusive(|&byte| byte == b'\n').collect();
    wanted.reverse();
    let wanted: Vec<u8> = wanted.concat();
    // The two orders of the same keys are one apart, so the checks below mean something.
    assert_ne!(plain, wanted, "the keys of the input are already reversed");
    // The order of the keys, and the same order of a key that asks for the reverse it cannot
    // reach on its own: both programs keep the order the command gives, which is none here.
    folder.same_output(&["-k", "1", "records"]);
    folder.same_output(&["-k", "1r", "records"]);
    for program in [ssort(), uutils()] {
        assert_eq!(
            folder.run(&program, &["-k", "1r", "records"]).stdout,
            plain,
            "{program} reversed the whole-line key of a lone `r`"
        );
    }
    // A global `-r` is the direction the shortest way does read, so both turn around.
    folder.same_output(&["-r", "-k", "1r", "records"]);
    assert_eq!(
        folder.run(&ssort(), &["-r", "-k", "1r", "records"]).stdout,
        wanted,
        "ssort left a whole-line key standing under a global `-r`"
    );
    // A key with an end of its own is no shortest way: the letter of the key rules there.
    folder.same_output(&["-k", "1,1r", "records"]);
    assert_eq!(
        folder.run(&ssort(), &["-k", "1,1r", "records"]).stdout,
        wanted,
        "ssort left the key of -k 1,1r alone"
    );
}

/// The number of the whole line of `-n` of the whole command decides a pair of lines before a
/// key list does. The reference weighs every line as a number of the C language and asks that
/// weight before the first key of `-k`, and `ssort` keeps the same weight beside the keys of the
/// run. The order of the weight is no total order, so the order of the lines is held here for
/// the three lines of the input, which both programs answer the same way.
#[test]
fn the_number_order_of_the_whole_line_decides_before_the_keys_of_a_list() {
    let folder = Folder::new("whole-number");
    folder.write("decimals", b"1.9\n2.1\n0.5\n");
    let ours = folder
        .run(&ssort(), &["-n", "-t", ".", "-k", "2,2n", "decimals"])
        .stdout;
    let reference = folder
        .run(&uutils(), &["-n", "-t", ".", "-k", "2,2n", "decimals"])
        .stdout;
    // The keys alone answer another order than the number of the whole line does, so the two
    // orders say which of the weight and the keys decided the pair.
    let by_keys = folder
        .run(&uutils(), &["-t", ".", "-k", "2,2n", "decimals"])
        .stdout;
    let by_line = folder.run(&uutils(), &["-n", "decimals"]).stdout;
    assert_eq!(
        ours, reference,
        "ssort let the keys of the list answer a pair of two weighed lines"
    );
    assert_eq!(
        ours, by_line,
        "ssort did not sort by the number of the line"
    );
    assert_ne!(
        ours, by_keys,
        "the weight of the whole line decided nothing behind the keys"
    );
}

/// The order of `-R` of one key has no key that both programs share, so the order of the
/// groups is left free: the same lines have to come out, and lines equal to one another
/// have to stand next to one another, through the runs of `-S` and the merge of `-m`.
#[test]
fn a_random_key_order_keeps_its_lines_together_through_the_runs_and_the_merge() {
    let folder = Folder::new("key-random");
    folder.write("salt", b"the bytes the order is drawn from");
    let mut rng = Rng::new(0x4D4D);
    folder.write("many", &piled(&mut rng));
    for name in ["f0", "f1", "f2", "f3"] {
        let sorted = folder
            .run(&uutils(), &["-k", "2,2R", "--random-source=salt", name])
            .stdout;
        folder.write(name, &sorted);
    }
    for arguments in [
        vec!["-k", "2,2R", "--random-source=salt", "-S", "1", "many"],
        vec!["-k", "2,2R", "--random-source=salt", "-u", "many"],
        vec![
            "-k",
            "2,2R",
            "--random-source=salt",
            "-m",
            "f0",
            "f1",
            "f2",
            "f3",
        ],
    ] {
        let reference = folder.run(&uutils(), &arguments);
        let ours = folder.run(&ssort(), &arguments);
        assert_eq!(
            ours.status.code(),
            reference.status.code(),
            "{arguments:?}: another status"
        );
        check_grouped(&arguments, &reference.stdout, &ours.stdout);
    }
}

/// A key of the order of `-V` has no key that both programs share, because the version
/// order is the one order that a key cannot hold: it is not transitive, so it lives in a
/// compare of the two selections and not in the bytes of a key. The lines that that compare
/// does not tell apart therefore stand where the sort of each program puts them, and the
/// order of their groups is left free, which is the semantics of the order and not a
/// looseness of this test. The order of the whole command `-V`, which both programs do
/// share, is compared line for line beside it, and the lines that the key leaves
/// indistinguishable are the same lines in the same order in both outputs.
#[test]
fn a_key_of_the_version_order_leaves_the_places_of_its_lines_free() {
    let folder = Folder::new("version-key");
    let (name, content) = versions().into_iter().next().unwrap();
    folder.write(name, &content);
    folder.same_output(&["-V", name]);
    for arguments in [
        vec!["-b", "-k", "1,1V", "-u", name],
        vec!["-b", "-k", "1,1V", "-S", "1", name],
    ] {
        let reference = folder.run(&uutils(), &arguments);
        let ours = folder.run(&ssort(), &arguments);
        assert_eq!(
            ours.status.code(),
            reference.status.code(),
            "{arguments:?}: another status"
        );
        check_grouped(&arguments, &reference.stdout, &ours.stdout);
        assert_eq!(
            distinct(&ours.stdout),
            distinct(&reference.stdout),
            "{arguments:?}: the lines that the version key tells apart are not in the order \
             of the reference"
        );
    }
    // The same key through the merge of files that the reference sorted with it.
    for file in ["r0", "r1", "r2", "r3"] {
        let sorted = folder.run(&uutils(), &["-b", "-k", "1,1V", name]).stdout;
        folder.write(file, &sorted);
    }
    let arguments = vec!["-b", "-k", "1,1V", "-m", "r0", "r1", "r2", "r3"];
    let reference = folder.run(&uutils(), &arguments);
    let ours = folder.run(&ssort(), &arguments);
    assert_eq!(
        ours.status.code(),
        reference.status.code(),
        "{arguments:?}: another status"
    );
    check_grouped(&arguments, &reference.stdout, &ours.stdout);
}

/// The locales of the locale runs. `C`, `POSIX` and `C.UTF-8` are the C locale, the two
/// names without an encoding are the C locale of their letters, and `not.a.locale` is no
/// name at all.
///
/// A machine needs no system locale for these runs. The collation and the two bytes of a
/// number come from the ICU data that both programs carry, and the month names of `-M`
/// come from the C library, which answers the names of the C locale for a name the
/// system has no locale for, for both programs alike.
const LOCALES: [&str; 11] = [
    "C",
    "POSIX",
    "C.UTF-8",
    "en_US.UTF-8",
    "de_DE.UTF-8",
    "fr_FR.UTF-8",
    "sv_SE.UTF-8",
    "en_US",
    "de_DE",
    "sr_RS.UTF-8@latin",
    "not.a.locale",
];

/// The lines that tell the locales apart: accents written both ways, case, punctuation,
/// blanks, month names, bytes that are no UTF-8 text and zero bytes.
const LOCALE_LINES: &[&[u8]] = &[
    b"caf\xc3\xa9",
    b"cafe\xcc\x81",
    b"CAFE\xcc\x81",
    b"caf",
    b"CAFE\xcc\x81 ",
    b"cafe\xcc\x81 ",
    b"\xc3\xa4pfel",
    b"apfel",
    b"APFEL",
    b"\xc3\x84PFEL",
    b"\xc3\xa5ngstr\xc3\xb6m",
    b"angstrom",
    b"a",
    b"A",
    b"z",
    b"Z",
    b"\xc3\xb6",
    b"o",
    b"_a",
    b"-a",
    b"a-a",
    b"a.a",
    b"a,a",
    b"a a",
    b" a",
    b"a ",
    b"\ta",
    b"a\t",
    b"  a",
    b".",
    b",",
    b"_",
    b"a_b",
    b"fi\xef\xac\x81",
    b"fifile",
    b"\xc5\x81",
    b"L",
    b"\xc5\x82",
    b"l",
    b"1\xef\xbc\x81",
    b"1!",
    b"jan",
    b"JAN",
    b"janv.",
    b"janvier",
    b"juil.",
    b"juin",
    b"juli",
    b"jul",
    b"dez",
    b"dec",
    b"d\xc3\xa9c.",
    b"m\xc3\xa4r",
    b"mar",
    b"mai",
    b"mai 3",
    b"1\xe6\x9c\x88",
    b"10\xe6\x9c\x88",
    b"11\xe6\x9c\x88",
    b"2\xe6\x9c\x88",
    b"\xff",
    b"a\xffb",
    b"\x80",
    b"\xe9",
    b"\xc3",
    b"a\x00b",
    b"\x00",
    b"\x7f",
    b"",
];

/// The command lines of the locale runs, over every corpus that suits them. The last four
/// name a key, whose collation, two bytes of a number and month names the locale decides.
const LOCALE_OPTIONS: [&[&str]; 21] = [
    &[],
    &["-r"],
    &["-s"],
    &["-u"],
    &["-r", "-u"],
    &["-b"],
    &["-f"],
    &["-d"],
    &["-i"],
    &["-b", "-f", "-d", "-i"],
    &["-b", "-r"],
    &["-f", "-r", "-s"],
    &["-M"],
    &["-M", "-r"],
    &["-z"],
    &["-k", "1"],
    &["-b", "-k", "2,2"],
    &["-k", "1n"],
    &["-M", "-k", "1"],
    &["-b", "-k", "1,1n"],
    &["-k", "2,2n", "-r"],
];

/// `locale_inputs` returns the lines of the locales as input files, with drawn lines
/// behind them so that a run reaches the threads of the sort. The two files of numbers
/// are apart because uutils reads a line that the C library reads as a float its own
/// way; see `the_number_of_a_locale_is_the_number_its_own_reader_reads`.
fn locale_inputs() -> Vec<(&'static str, Vec<u8>)> {
    let mut rng = Rng::new(0x1C_A1E5);
    let alphabets: [&[u8]; 5] = [
        b"ab\xc3\x83\xc3\xa4\xc3\x84Aa \t_",
        b"0123456789,.",
        b"0123456789.KkM",
        b"JANdezjulmai \xc3\x84",
        b"aAbB\x80\xff\x00\t",
    ];
    let drawn = |rng: &mut Rng, count: usize, alphabets: &[&[u8]]| -> Vec<u8> {
        (0..count)
            .flat_map(|_| {
                let alphabet = *rng.pick(alphabets);
                let mut line = drawn(rng, 1, 24, alphabet);
                line.push(b'\n');
                line
            })
            .collect()
    };
    let whole = |rng: &mut Rng, count: usize| -> Vec<u8> {
        let mut text: Vec<u8> = LOCALE_LINES
            .iter()
            .flat_map(|line| [line.to_vec(), vec![b'\n']])
            .flatten()
            .collect();
        text.extend_from_slice(&drawn(rng, count, &alphabets));
        text
    };
    let text = whole(&mut rng, 400);
    let numbers = {
        let lines: [&[u8]; 12] = [
            b"1,5\n",
            b"2,25\n",
            b"-0,5\n",
            b"0,0\n",
            b"10\n",
            b"9\n",
            b"1000\n",
            b"007\n",
            b",5\n",
            b"-3\n",
            b"3,5\n",
            b"100,00\n",
        ];
        let mut text: Vec<u8> = lines.concat();
        // No point in the drawn lines: uutils reads a line that the C library reads as
        // a float with the point of the C locale, whatever the locale of the run says.
        let digits: [&[u8]; 3] = [b"0123456789,", b"0123456789KkM", b" -0123456789"];
        text.extend_from_slice(&drawn(&mut rng, 150, &digits));
        text
    };
    let months = {
        let lines: [&[u8]; 24] = [
            b"jan 3\n",
            b"JAN\n",
            b"feb\n",
            b"mar\n",
            b"M\xc3\x84R\n",
            b"apr\n",
            b"mai\n",
            b"MAI\n",
            b"jun\n",
            b"jul\n",
            b"juil.\n",
            b"juin\n",
            b"aug\n",
            b"sept.\n",
            b"okt.\n",
            b"oct\n",
            b"nov.\n",
            b"dec\n",
            b"dez\n",
            b"d\xc3\xa9c.\n",
            b"xJAN\n",
            b" jan\n",
            b"1\xe6\x9c\x88 3\n",
            b"11\xe6\x9c\x88\n",
        ];
        let mut text: Vec<u8> = lines.concat();
        text.extend_from_slice(&drawn(&mut rng, 100, &alphabets[3..4]));
        text
    };
    let zero_terminated = {
        let mut text: Vec<u8> = Vec::new();
        for line in LOCALE_LINES {
            text.extend_from_slice(line);
            text.push(0);
        }
        text.extend_from_slice(&drawn(&mut rng, 200, &alphabets));
        text
    };
    vec![
        ("collation", text.clone()),
        ("twice", text),
        ("numbers", numbers),
        ("months", months),
        ("zero-terminated", zero_terminated),
    ]
}

/// `versions` returns lines of names, numbers and file endings, which is the shape
/// `-V` reads. The short alphabets make many lines compare equal.
fn versions() -> Vec<(&'static str, Vec<u8>)> {
    let mut rng = Rng::new(0x5EED);
    let starts = ["", ".", " ", "0", "00", "..", "a", "b", "~", "ab"];
    let parts = ["a", "b", "ab", "0", "~"];
    let endings = ["", ".tar", ".tar.gz", ".gz", "~", ".9", ".9x", "."];
    vec![
        ("names", {
            (0..20_000)
                .flat_map(|_| {
                    let mut line = (*rng.pick(&starts)).as_bytes().to_vec();
                    line.extend(
                        format!(
                            "{}{}.{}{}",
                            *rng.pick(&parts),
                            rng.below(40),
                            rng.below(50),
                            *rng.pick(&endings)
                        )
                        .into_bytes(),
                    );
                    line.push(b'\n');
                    line
                })
                .collect()
        }),
        ("plain", drawn(&mut rng, 20_000, 8, b"ab 0123~")),
    ]
}

#[test]
fn the_version_order_of_a_whole_line_is_that_of_uutils() {
    let folder = Folder::new("version");
    let all: [&[&str]; 4] = [&["-V"], &["--sort=version"], &["-V", "-b"], &["-V", "-f"]];
    let endings: [&[&str]; 2] = [&["-V"], &["--sort=version"]];
    let others: [&[&str]; 7] = [
        &[],
        &["-r"],
        &["-s"],
        &["-u"],
        &["-r", "-s"],
        &["-r", "-u"],
        &["-z", "--parallel=1"],
    ];
    for (name, content) in versions() {
        // On a line with a file ending, `-b` moves the ending into the compare, which
        // is where the order of `-V` stops being transitive. The two orders that read
        // the whole line are compared there, and `-b` runs on the lines of `plain`.
        let orders: &[&[&str]] = if name == "names" {
            &endings[..]
        } else {
            &all[..]
        };
        folder.write(name, &content);
        for order in orders {
            for other in others {
                let options = [order, other].concat();
                let sort = [&options[..], &[name]].concat();
                folder.same_output(&sort);
                // A check of the input and of the input with a few lines behind it
                // that are not in order. The output of `-V` is left to its own test:
                // the order of `-V` is not transitive, so what is in order there
                // follows the sorting of the program that says so.
                let first = content.split_inclusive(|&byte| byte == b'\n').take(3);
                let nearly: Vec<u8> = content.iter().chain(first.flatten()).copied().collect();
                folder.write("nearly", &nearly);
                for file in [name, "nearly"] {
                    folder.same_words(&[&options[..], &["-c", file]].concat());
                }
            }
        }
    }
}

/// The random order of `-R` wins over the version order of `-V`, whatever the order of
/// the two letters on the command line. The reference draws the random order and says
/// that `-V` is ignored, so the bytes of one `--random-source` file give the same result
/// as `-R` alone, and the marking of `--debug` underlines the whole line the way the
/// random order reads it.
#[test]
fn the_random_order_of_a_whole_line_wins_over_the_version_order() {
    let folder = Folder::new("random-over-version");
    folder.write("salt", b"the bytes the order of -R is drawn from");
    // Every line names a version, and no two lines are the same, so that the two
    // programs have one order to agree on.
    let prefixes = ["a", "b1", "file", "v1.2"];
    let endings = ["tar", "gz", "tar.gz", ""];
    let names: Vec<String> = (0..80)
        .map(|count| format!("{}{}{}", prefixes[count % 4], count, endings[count % 4]))
        .collect();
    folder.write("names", names.join("\n").as_bytes());
    let drawn: [&[&str]; 2] = [&["-R", "-V"], &["-V", "-R"]];
    let random = folder.run(&ssort(), &["-R", "--random-source=salt", "names"]);
    assert!(random.status.success(), "{}", words(&random));
    for order in drawn {
        let arguments = [order, &["--random-source=salt"][..], &["names"]].concat();
        folder.same_output(&arguments);
        let marked = [order, &["--random-source=salt", "--debug"], &["names"]].concat();
        folder.same_marking(&marked);
        let ours = folder.run(&ssort(), &arguments);
        assert_eq!(
            ours.stdout, random.stdout,
            "{arguments:?}: the version order weighed beside the random order"
        );
    }
}

#[test]
fn the_version_sort_orders_what_it_sorts_at_every_thread_count() {
    let folder = Folder::new("version-threads");
    let content = versions().remove(0).1;
    folder.write("names", &content);
    // The count of threads sets how wide a run one thread merges, so two thread counts
    // merge another number of runs. The output of every one of them is in order by the
    // compare of `-V`, which the check of the same options reads.
    for threads in 1..=6 {
        let parallel = format!("--parallel={threads}");
        let sorted = folder.run(&ssort(), &["-V", &parallel, "names"]);
        assert!(sorted.status.success(), "{parallel}: {}", words(&sorted));
        let mut given: Vec<&[u8]> = lines_ended_by(&sorted.stdout, b'\n');
        let mut wanted: Vec<&[u8]> = lines_ended_by(&content, b'\n');
        given.sort_unstable();
        wanted.sort_unstable();
        assert_eq!(given, wanted, "{parallel}: -V lost or invented a line");
        folder.write("sorted", &sorted.stdout);
        let checked = folder.run(&ssort(), &["-V", &parallel, "-c", "sorted"]);
        assert!(checked.status.success(), "{parallel}: {}", words(&checked));
    }
}

/// `salt_of` returns the salt that `ssort` draws for the content of a
/// `--random-source` file.
fn salt_of(content: &[u8]) -> [u8; SALT_LEN] {
    salt_from_bytes(content)
}

/// `key_of` returns the key of `line` under the salt, which is what the lines of one
/// group of `-R` share.
fn key_of(salt: &[u8; SALT_LEN], line: &[u8]) -> Vec<u8> {
    let options = Options {
        compare: Compare::Random,
        random_salt: *salt,
        ..Options::default()
    };
    let mut key = Vec::new();
    append_key(&options, line, &mut key);
    key
}

/// `lines_ended_by` returns the lines of `text`, without their terminator. Text that
/// ends with its terminator has no empty line behind it, as no line has.
fn lines_ended_by(text: &[u8], terminator: u8) -> Vec<&[u8]> {
    let mut lines: Vec<&[u8]> = text.split(|&byte| byte == terminator).collect();
    if lines.last().is_some_and(|line| line.is_empty()) {
        lines.pop();
    }
    lines
}

#[test]
fn the_random_order_is_repeatable_and_keeps_the_lines_of_one_key_together() {
    let folder = Folder::new("random");
    let salt = b"the bytes of the source file, every run the same";
    let other = b"other bytes of another source file";
    for (name, content) in values() {
        folder.write(name, &content);
        folder.write("salt", salt);
        folder.write("other", other);
        let source = "--random-source=salt";
        let others: [&[&str]; 4] = [&[], &["-r"], &["-s"], &["-z"]];
        for options in others {
            // A `-z` run reads a copy of the corpus whose lines end in a zero byte, so
            // that it sorts lines and not one whole file. `marks` has lines with a zero
            // byte in them, which is no sequence of `-z` lines at all.
            let nul = options.contains(&"-z");
            if nul && name == "marks" {
                continue;
            }
            let file = if nul { "nul-lines" } else { name };
            let terminator = if nul { 0 } else { b'\n' };
            let text: Vec<u8> = if nul {
                content
                    .iter()
                    .map(|&byte| if byte == b'\n' { 0 } else { byte })
                    .collect()
            } else {
                content.clone()
            };
            folder.write(file, &text);
            let drawn = lines_ended_by(&text, terminator);
            let keys: Vec<Vec<u8>> = {
                let salt = salt_of(salt);
                drawn.iter().map(|line| key_of(&salt, line)).collect()
            };
            let mut expected: Vec<&[u8]> = drawn.clone();
            expected.sort_unstable();
            let arguments = [&["-R", source][..], options, &[file]].concat();
            let ours = folder.run(&ssort(), &arguments);
            assert!(ours.status.success(), "{arguments:?}: {}", words(&ours));
            let given = lines_ended_by(&ours.stdout, terminator);
            let mut sorted = given.clone();
            sorted.sort_unstable();
            assert_eq!(
                sorted, expected,
                "{arguments:?}: -R lost or invented a line"
            );
            // The lines of one key stand together, in the order the rank of the key
            // gives, which `-r` turns around. The same source file gives that order
            // again.
            let salt = salt_of(salt);
            let rank: Vec<Vec<u8>> = given.iter().map(|line| key_of(&salt, line)).collect();
            let rising = !options.contains(&"-r");
            for pair in rank.windows(2) {
                assert!(
                    if rising {
                        pair[0] <= pair[1]
                    } else {
                        pair[0] >= pair[1]
                    },
                    "{arguments:?}: the lines of one group stand apart"
                );
            }
            let again = folder.run(&ssort(), &arguments);
            assert_eq!(
                ours.stdout, again.stdout,
                "{arguments:?}: the same source file drew another order"
            );
            let arguments = [&["-R", "--random-source=other"][..], options, &[file]].concat();
            let changed = folder.run(&ssort(), &arguments);
            assert_ne!(
                ours.stdout, changed.stdout,
                "{arguments:?}: another source file gave the same order"
            );
            // `ssort` finds its own output in order.
            folder.write("drawn", &ours.stdout);
            let checked = folder.run(
                &ssort(),
                &[&["-R", "-c", source][..], options, &["drawn"]].concat(),
            );
            assert!(
                checked.status.success(),
                "{arguments:?}: {}",
                words(&checked)
            );
            // With `-u`, one line of every key stays, and no line of another key.
            let unique = folder.run(
                &ssort(),
                &[&["-R", "-u", source][..], options, &[file]].concat(),
            );
            assert!(unique.status.success(), "{}", words(&unique));
            let kept = lines_ended_by(&unique.stdout, terminator);
            let kept_keys: Vec<Vec<u8>> = kept.iter().map(|line| key_of(&salt, line)).collect();
            let mut distinct = kept_keys.clone();
            distinct.sort_unstable();
            distinct.dedup();
            assert_eq!(
                kept_keys.len(),
                distinct.len(),
                "{arguments:?}: -u kept two lines of one group"
            );
            let mut wanted = keys.clone();
            wanted.sort_unstable();
            wanted.dedup();
            assert_eq!(
                distinct, wanted,
                "{arguments:?}: -u dropped a group or invented one"
            );
        }
    }
}

/// The file of `--random-source` decides the order of `-R`: the same file gives the
/// same order in two runs, another file gives another order, and a run without `-R`
/// may name a file that is not there.
#[test]
fn the_source_file_of_the_random_order_decides_the_order() {
    let folder = Folder::new("random-source");
    folder.write(
        "a",
        &drawn(&mut Rng::new(0x5EED), 2_000, 8, b"ab 0123456789.tar~"),
    );
    folder.write("salt", b"the bytes of the first source file");
    folder.write("other", b"the bytes of the second source file");
    let first = folder.run(&ssort(), &["-R", "--random-source=salt", "a"]);
    let again = folder.run(&ssort(), &["-R", "--random-source=salt", "a"]);
    assert_eq!(
        first.stdout, again.stdout,
        "the same source file drew another order"
    );
    let changed = folder.run(&ssort(), &["-R", "--random-source=other", "a"]);
    assert_ne!(
        first.stdout, changed.stdout,
        "another source file gave the same order"
    );
    let plain = folder.run(&ssort(), &["--random-source=no-such-file", "a"]);
    assert!(plain.status.success(), "{}", words(&plain));
    let missing = folder.run(&ssort(), &["-R", "--random-source=no-such-file", "a"]);
    let reference = folder.run(&uutils(), &["-R", "--random-source=no-such-file", "a"]);
    assert_eq!(missing.status.code(), reference.status.code());
    assert_eq!(words(&missing), words(&reference));
}

/// The random order reads the bytes of the line and the bytes of the source file, and
/// nothing else: neither the collation nor the two bytes of a number stand in it. The
/// order one salt gives is therefore the order that salt gives in every locale, and the
/// groups of the reference hold the same lines in each of them.
#[test]
fn the_random_order_reads_nothing_of_the_locale() {
    let folder = Folder::new("random-locale");
    folder.write("salt", b"the bytes that draw the order");
    folder.write(
        "a",
        &drawn(&mut Rng::new(0x1a5e), 400, 12, b"0123456789.,eE+- \t"),
    );
    let arguments: [&str; 3] = ["-R", "--random-source=salt", "a"];
    let of_c = folder.run_in(&ssort(), &arguments, "C");
    for locale in ["en_US.UTF-8", "de_DE.UTF-8", "sv_SE.UTF-8"] {
        let ours = folder.run_in(&ssort(), &arguments, locale);
        assert!(ours.status.success(), "{locale}: {}", words(&ours));
        assert_eq!(
            of_c.stdout, ours.stdout,
            "{locale}: the locale drew another order"
        );
        let reference = folder.run_in(&uutils(), &arguments, locale);
        check_grouped(&arguments, &reference.stdout, &ours.stdout);
    }
}

#[test]
fn the_locale_of_a_run_is_the_locale_of_uutils() {
    let folder = Folder::new("locale");
    let inputs = locale_inputs();
    for (name, content) in &inputs {
        folder.write(name, content);
    }
    // What the machine holds of the tested names, which the run of a machine cannot
    // change: `-M` reads the month names of the system, so a name that is missing there
    // leaves both programs the English abbreviations of the C locale. The collation and
    // the two bytes of a number come from the ICU data that both programs carry, so
    // those two parts of every row of the matrix are tested on every machine.
    let held = system_locales();
    let (present, absent): (Vec<&str>, Vec<&str>) = LOCALES.iter().copied().partition(|name| {
        let base = name.split(['.', '@']).next().unwrap_or_default();
        held.iter().any(|held| held.eq_ignore_ascii_case(base))
    });
    println!("the system holds {present:?}, and lacks {absent:?}");
    for locale in LOCALES {
        for (name, content) in &inputs {
            // A file of numbers has no point as a decimal separator, which uutils
            // reads with the C library and not with the locale.
            let orders: [&[&str]; 8] = if *name == "numbers" {
                [
                    &["-n"],
                    &["-n", "-r"],
                    &["-n", "-b"],
                    &["-n", "-u"],
                    &["-g"],
                    &["-g", "-r"],
                    &["-g", "-b"],
                    &["-g", "-u"],
                ]
            } else {
                [
                    &["-M"],
                    &["-M", "-r"],
                    &["-M", "-s"],
                    &["-M", "-b"],
                    &["-M", "-u"],
                    &["-M", "-f"],
                    &["-V"],
                    &["-V", "-r"],
                ]
            };
            for options in LOCALE_OPTIONS.iter().copied().chain(orders) {
                let mut arguments: Vec<&str> = options.to_vec();
                arguments.push(name);
                folder.same_output_in(&arguments, locale);
                // A check of the file that uutils wrote, and of that file with three
                // lines behind it that are not in order.
                let ordered = folder.run_in(&uutils(), &arguments, locale).stdout;
                let nearly: Vec<u8> = ordered
                    .iter()
                    .chain(
                        content
                            .split_inclusive(|&byte| byte == b'\n')
                            .take(3)
                            .flatten(),
                    )
                    .copied()
                    .collect();
                folder.write("ordered", &ordered);
                folder.write("nearly", &nearly);
                for file in ["ordered", "nearly"] {
                    let mut check: Vec<&str> = vec!["-c"];
                    check.push(file);
                    // The words of a check of a file of numbers are compared too: the
                    // three orders that read a number out of each line name a disorder
                    // with the number of the whole line, which is what
                    // `a_check_of_a_number_names_the_number_of_the_line` holds.
                    folder.same_words_in(&check, locale);
                }
            }
        }
    }
}

/// One line of `the_number_of_a_locale_is_the_number_its_own_reader_reads`: the locale,
/// the lines of the input, and the order both programs give them.
type NumberReading = (&'static str, [&'static str; 2], [&'static str; 2]);

/// The number of a locale is the number that locale's own reader reads, and the whole line of
/// `-n` carries a number of the C language beside that reading. The reference keeps the weight of
/// every line of a `-n` run and asks the weight before the number of the line, so a line that
/// holds no letter of the ASCII alphabet and reads as a number of the C language stands where the
/// C reading puts it, whatever the locale writes between the two parts of a number. `ssort` keeps
/// the same weight, which is the answer of the eight pairs below. The weight names no order for a
/// whole file either: the three lines of the circle at the end of the test stand in another order
/// behind every other first line, so no key of `-k` holds the order of the three.
#[test]
fn the_number_of_a_locale_is_the_number_its_own_reader_reads() {
    let folder = Folder::new("number-reading");
    let cases: [NumberReading; 8] = [
        ("sv_SE.UTF-8", [".5", "0"], ["0", ".5"]),
        ("sv_SE.UTF-8", ["0", ".5"], ["0", ".5"]),
        ("fr_FR.UTF-8", [".5", "0"], ["0", ".5"]),
        ("fr_FR.UTF-8", ["0", ".5"], ["0", ".5"]),
        ("ru_RU.UTF-8", [".5", "0"], ["0", ".5"]),
        ("ru_RU.UTF-8", ["0", ".5"], ["0", ".5"]),
        ("de_DE.UTF-8", ["1.5", "9"], ["1.5", "9"]),
        ("de_DE.UTF-8", ["1.000", "2"], ["1.000", "2"]),
    ];
    for (locale, lines, wanted) in cases {
        folder.write("a", format!("{}\n", lines.join("\n")).as_bytes());
        let reference = folder.run_in(&uutils(), &["-n", "a"], locale);
        let run = folder.run_in(&ssort(), &["-n", "a"], locale);
        assert_eq!(
            lines_of(&reference.stdout),
            wanted,
            "{locale}: uutils read {lines:?} another way than the test says"
        );
        assert_eq!(
            lines_of(&run.stdout),
            wanted,
            "{locale}: ssort read {lines:?} another way than the locale reads the number, with \
             the weight of the whole line of `-n` beside that reading"
        );
    }
    // The circle: each pair on its own gives one order, and the three pairs together
    // give none, because the reading of a line depends on the line it meets. A file of
    // the three lines therefore comes out in another order behind another first line.
    for (pair, wanted) in [
        ("2\n2,0\n", ["2", "2,0"]),
        ("2,0\n1.9\n", ["2,0", "1.9"]),
        ("1.9\n2\n", ["1.9", "2"]),
    ] {
        folder.write("pair", pair.as_bytes());
        let reference = folder.run_in(&uutils(), &["-n", "pair"], "de_DE.UTF-8");
        assert_eq!(
            lines_of(&reference.stdout),
            wanted,
            "uutils orders {pair:?} in de_DE.UTF-8 another way"
        );
    }
    // The three lines of the circle stand in no order to one another: the weight of the whole
    // line of `-n` reads `1.9` as the number of the C language, where the number of the line
    // reads the two bytes of the locale, and the two readings put the same pair of lines in
    // another order each. Both programs therefore answer the walk of the own sort, another walk
    // behind another first line, and the walk of each program is pinned here byte for byte beside
    // the walk of the other. What both programs owe a caller is the three lines of the input.
    for (first, wanted, ours_wanted) in [
        ("2\n2,0\n1.9\n", ["2", "2,0", "1.9"], ["1.9", "2", "2,0"]),
        ("2,0\n1.9\n2\n", ["2,0", "1.9", "2"], ["2", "2,0", "1.9"]),
        ("1.9\n2\n2,0\n", ["1.9", "2", "2,0"], ["2,0", "1.9", "2"]),
    ] {
        folder.write("whole", first.as_bytes());
        let reference = folder.run_in(&uutils(), &["-n", "whole"], "de_DE.UTF-8");
        assert_eq!(
            lines_of(&reference.stdout),
            wanted,
            "uutils orders {first:?} in de_DE.UTF-8 another way"
        );
        let ours = folder.run_in(&ssort(), &["-n", "whole"], "de_DE.UTF-8");
        assert_eq!(
            lines_of(&ours.stdout),
            ours_wanted,
            "ssort orders {first:?} in de_DE.UTF-8 another way than the walk of the own sort"
        );
        let mut of_reference = lines_of(&reference.stdout);
        let mut of_ours = lines_of(&ours.stdout);
        of_reference.sort_unstable();
        of_ours.sort_unstable();
        assert_eq!(
            of_reference, of_ours,
            "the circle of {first:?} left another set of lines in one program than in the other"
        );
    }
}

/// The disorder note of a check of a number order names the number the whole line reads as,
/// in both programs. A line whose whole text reads as a number is named by that number, so the
/// sign, the leading zeros and the exponent of the text are gone; a line that reads as no
/// number, or whose text is an exact decimal, is named by its bytes, which is what a check of a
/// byte order does too.
#[test]
fn a_check_of_a_number_names_the_number_of_the_line() {
    let folder = Folder::new("check-words");
    let cases: [(&str, &str); 7] = [
        (
            "9920394643522768266,\n705212413592164215\n",
            "705212413592164200",
        ),
        ("99999999999999999999\n1e3\n", "1000"),
        ("1e30\n+3\n", "3"),
        ("1e30\n0000000000000000000000001\n", "1"),
        ("1e30\n1_000\n", "1_000"),
        (
            "1e30\n0.0000000000000000000000001\n",
            "0.0000000000000000000000001",
        ),
        ("1e30\n1e-400\n", "0"),
    ];
    for (content, named) in cases {
        folder.write("a", content.as_bytes());
        let reference = folder.run(&uutils(), &["-n", "-c", "a"]);
        let ours = folder.run(&ssort(), &["-n", "-c", "a"]);
        assert_eq!(reference.status.code(), Some(1), "{content:?}");
        assert_eq!(ours.status.code(), Some(1), "{content:?}");
        assert_eq!(
            words(&reference),
            format!("sort: a:2: disorder: {named}\n"),
            "uutils named another line than the number of it for {content:?}"
        );
        assert_eq!(
            words(&ours),
            format!("sort: a:2: disorder: {named}\n"),
            "ssort named another line than the number of it for {content:?}"
        );
    }
}

/// `system_locales` returns the name of every locale the system holds, without the part
/// behind the `.`. The month names that `-M` reads come from these, through the C
/// library, which answers the names of the C locale for a name that is missing.
fn system_locales() -> Vec<String> {
    common::system_locales()
        .iter()
        .map(|name| name.split('.').next().unwrap_or_default().to_string())
        .collect()
}

/// `lines_of` returns the lines of a program's output, for a report about them. The
/// empty piece behind the last terminator of the output is no line and is dropped.
fn lines_of(bytes: &[u8]) -> Vec<String> {
    let mut lines = bytes
        .split(|&byte| byte == b'\n')
        .map(|line| String::from_utf8_lossy(line).into_owned())
        .collect::<Vec<_>>();
    if lines.last().is_some_and(String::is_empty) {
        lines.pop();
    }
    lines
}

#[test]
fn a_check_names_the_line_uutils_names() {
    let folder = Folder::new("check");
    let options: [&[&str]; 9] = [
        &["-c"],
        &["-c", "-u"],
        &["-c", "-r"],
        &["-c", "-z"],
        &["-C"],
        &["--check-silent"],
        &["--check=q"],
        &["-c", "--check=silent"],
        &["--check=quiet", "-c"],
    ];
    for (name, content) in inputs() {
        folder.write(name, &content);
        let sorted = folder.run(&uutils(), &[name]).stdout;
        folder.write("sorted", &sorted);
        for options in options {
            for file in [name, "sorted"] {
                folder.same_words(&[options, &[file]].concat());
            }
        }
    }
}

#[test]
fn the_files_of_a_run_are_those_of_uutils() {
    let folder = Folder::new("files");
    folder.write("first", b"d\nb");
    folder.write("second", b"c\na\n");
    folder.write("list", b"first\0second\0");
    folder.write("open-list", b"first\0second");
    folder.same_output(&["first", "second"]);
    folder.same_output(&["first", "-", "second"]);
    folder.same_output(&["--files0-from=list"]);
    folder.same_output(&["--files0-from=open-list"]);

    folder.run(&uutils(), &["-o", "reference", "first", "second"]);
    folder.run(&ssort(), &["-o", "ours", "-o", "ours", "first", "second"]);
    assert_eq!(folder.read("ours"), folder.read("reference"));

    // The output file may be one of the input files.
    let (reference, second) = (folder.read("reference"), folder.read("second"));
    folder.write("again", &second);
    folder.run(&ssort(), &["-o", "again", "first", "again"]);
    assert_eq!(folder.read("again"), reference);
}

#[test]
fn a_failed_run_has_the_words_and_the_status_of_uutils() {
    let folder = Folder::new("words");
    folder.write("a", b"b\na\n");
    folder.write("none", b"");
    folder.write("empty-name", b"a\0\0");
    folder.write("dash-name", b"a\0-\0");
    let lines: [&[&str]; 31] = [
        &["-n", "-d", "a"],
        &["-n", "-i", "-f", "a"],
        &["-h", "-M", "a"],
        &["-d", "-i", "-n", "-h", "a"],
        &["--sort=numeric", "-d", "a"],
        &["-n", "-V", "a"],
        &["-g", "-n", "a"],
        &["-M", "-R", "a"],
        &["-n", "-d", "-c", "-C", "a"],
        &["-t", "ab", "a"],
        &["-t", "", "a"],
        &["-t", "x", "-t", "y", "a"],
        &["-t", "\\0", "a"],
        &["missing"],
        &["a", "missing"],
        &["."],
        &["-c", "missing"],
        &["-C", "missing"],
        &["-o", "no-folder/x", "a"],
        &["-o", "x", "-o", "y", "a"],
        &["-o", "/dev/full", "a"],
        &["-c", "a", "a"],
        &["-C", "a", "a"],
        &["-c", "-o", "x", "a"],
        &["-C", "-o", "x", "a"],
        &["-c", "-C", "a"],
        &["-C", "--check=quiet", "a"],
        &["--files0-from=none"],
        &["--files0-from=empty-name"],
        &["--files0-from=dash-name"],
        &["--files0-from=missing"],
    ];
    for line in lines {
        folder.same_words(line);
    }
    folder.same_words(&["--files0-from=a", "a"]);

    let full = |program| {
        let device = File::create("/dev/full").unwrap();
        let mut command = folder.command(program, &["a"]);
        command.stdout(device).output().unwrap()
    };
    let (reference, ours) = (full(&uutils()), full(&ssort()));
    assert_eq!(ours.status.code(), reference.status.code());
    assert_eq!(words(&ours), words(&reference));
}

/// The words of these errors come from `clap`, and only the status is that of
/// uutils.
#[test]
fn a_wrong_command_line_has_the_status_of_uutils() {
    let folder = Folder::new("status");
    folder.write("a", b"b\na\n");
    let lines: [&[&str]; 16] = [
        &["--nope"],
        &["-Q"],
        &["-y", "a"],
        &["-y0", "a"],
        &["--reverse=x", "a"],
        &["-o"],
        &["-t"],
        &["-k"],
        &["--sort"],
        &["--sort=bad", "a"],
        &["--check=bad", "a"],
        &["--check=", "a"],
        &["--parallel"],
        &["--parallel=0", "a"],
        &["--parallel=x", "a"],
        &["--files0-from"],
    ];
    for line in lines {
        folder.compare(line);
    }
}

/// The bytes of the lines the merge and the runs are made of: enough repeats that
/// `unique`, `-r` and a stable sort all have something to say about them.
const DRAWN: &[u8] = b"ab 0123456789";

/// The orders the merge and the runs are asked for, each of which `ssort` serves. The
/// files are sorted by uutils with the same options, so a merge of them is a merge of
/// lines that really are in that order.
const MERGE_ORDERS: [&[&str]; 12] = [
    &[],
    &["-r"],
    &["-u"],
    &["-r", "-u"],
    &["-n"],
    &["-b", "-d", "-f", "-i"],
    &["-g"],
    &["-g", "-r"],
    &["-V"],
    &["-V", "-s"],
    &["-k", "2,2n"],
    &["-b", "-k", "1,1V", "-k", "2,2n"],
];

/// `sorted_files` writes `count` files of drawn lines, each in the order `order` as
/// uutils makes that order, and returns their names.
fn sorted_files(folder: &Folder, rng: &mut Rng, order: &[&str], count: usize) -> Vec<String> {
    let mut names = Vec::new();
    for number in 0..count {
        let raw = format!("raw{number}");
        let name = format!("f{number}");
        folder.write(&raw, &drawn(rng, 300, 9, DRAWN));
        let sorted = folder
            .run(&uutils(), &[order, &[raw.as_str()]].concat())
            .stdout;
        folder.write(&name, &sorted);
        names.push(name);
    }
    names
}

/// `strs` returns the names as the arguments of a command line.
fn strs(names: &[String]) -> Vec<&str> {
    names.iter().map(String::as_str).collect()
}

/// A merge of sorted files goes through the merge of `sortnet-extsort` and its temporary
/// files, so it has to agree with uutils line for line: of one file, of two, of more files
/// than a batch opens at once, of files handed over out of their turn, and of `-o` naming
/// one of the inputs.
#[test]
fn a_merge_of_sorted_files_is_that_of_uutils() {
    let folder = Folder::new("merge");
    let mut rng = Rng::new(0x1515);
    let batches: [&[&str]; 3] = [&[], &["--batch-size=2"], &["--batch-size=3"]];
    for order in MERGE_ORDERS {
        let names = sorted_files(&folder, &mut rng, order, 40);
        let files = strs(&names);
        for count in [1, 2, 3, 40] {
            for batch in batches {
                folder.same_output(&[&["-m"][..], order, batch, &files[..count]].concat());
            }
        }
        // The inputs out of their turn: the next line is still the least of the lines the
        // inputs stand on, whichever input it stands in.
        let mut turned: Vec<&str> = files[..10].to_vec();
        turned.reverse();
        folder.same_output(&[&["-m"], order, &turned].concat());
        // The last line of a file may stand without its terminator.
        let whole = folder.read("f0");
        folder.write("open", &whole[..whole.len() - 1]);
        folder.same_output(&[&["-m"], order, &["f1", "open"]].concat());
    }

    // The file `-o` names may be one of the inputs: its lines are read before it is
    // written, which the merge does by a temporary file of its own.
    let mut rng = Rng::new(0x2b2b);
    let names = sorted_files(&folder, &mut rng, &[], 2);
    let other = strs(&names)[1].to_string();
    folder.write("theirs", &folder.read(&names[0]));
    folder.write("ours", &folder.read(&names[0]));
    let reference = folder.run(&uutils(), &["-m", "-o", "theirs", "theirs", &other]);
    let ours = folder.run(&ssort(), &["-m", "-o", "ours", "ours", &other]);
    assert_eq!(
        ours.status.code(),
        reference.status.code(),
        "-o of an input"
    );
    assert_eq!(
        folder.read("ours"),
        folder.read("theirs"),
        "-o of an input wrote another text"
    );
}

/// The reference reads the operands of a merge one after another with one reader, which ends
/// at the first read that fails. The operands before it gave the reader their first chunk of
/// bytes and nothing more, the operands behind it give nothing at all, and the words of the
/// read are said once those bytes were written. `ssort` reads every operand on a thread of
/// its own, so it has to stop each surviving operand where the reader of the reference stops
/// it: the first 8 KiB of its bytes, cut behind the last separator they hold. The lines of
/// nine bytes here make that chunk end a file in the middle of itself, where the whole of the
/// file would otherwise answer the same as the chunk of it.
#[test]
fn a_merge_over_an_operand_that_cannot_be_read_is_that_of_uutils() {
    let folder = Folder::new("merge-read");
    let lines = |from: u32, count: u32| -> Vec<u8> {
        let mut text = Vec::new();
        for number in from..from + count {
            text.extend_from_slice(format!("{number:08}\n").as_bytes());
        }
        text
    };
    folder.write("before", &lines(0, 1000));
    folder.write("behind", &lines(1000, 1000));
    fs::create_dir(folder.0.join("folder")).unwrap();
    for operands in [
        &["before", "folder", "behind"][..],
        &["folder", "before", "behind"][..],
        &["before", "behind", "folder"][..],
    ] {
        folder.same_output(&[&["-m"][..], operands].concat());
        folder.same_words(&[&["-m"][..], operands].concat());
    }
}

/// The writer that carries the result of a merge is the `BufWriter::new` of `into_write`,
/// which asks for its bytes once they fill its 8 KiB. A merge longer than that hears about a
/// write that cannot happen at the write and ends with its words; a merge that fits one
/// writer never asks, and ends in silence whatever the output cannot take.
#[test]
fn a_merge_whose_write_fails_is_that_of_uutils() {
    let folder = Folder::new("merge-write");
    let lines = |from: u32, count: u32| -> Vec<u8> {
        let mut text = Vec::new();
        for number in from..from + count {
            text.extend_from_slice(format!("{number:019}\n").as_bytes());
        }
        text
    };
    // Four hundred lines of twenty bytes fill two of these files with eight thousand bytes
    // apiece: merged, they stand over one writer of the reference.
    folder.write("long", &lines(0, 400));
    folder.write("more", &lines(400, 400));
    folder.write("short", &lines(0, 3));
    folder.write("little", &lines(3, 3));
    let full = |program: &Program, arguments: &[&str]| {
        let device = File::create("/dev/full").unwrap();
        let mut command = folder.command(program, arguments);
        command.stdout(device).output().unwrap()
    };
    for case in [&["-m", "long", "more"][..], &["-m", "short", "little"][..]] {
        let reference = full(&uutils(), case);
        let ours = full(&ssort(), case);
        assert_eq!(ours.status.code(), reference.status.code(), "{case:?}");
        assert_eq!(words(&ours), words(&reference), "{case:?}");
    }
}

/// `piled` returns a text of lines that is more than two runs of the least buffer, so that
/// a sort of it with `-S 1` ends in temporary files.
fn piled(rng: &mut Rng) -> Vec<u8> {
    drawn(rng, 30_000, 20, DRAWN)
}

/// A sort of more lines than two runs hold goes through the runs and the temporary files of
/// `sortnet-extsort`, and has to agree with uutils line for line, in every order `ssort`
/// serves, with a batch of two, with the zero terminator, and into the file of `-o`.
#[test]
fn a_sort_of_more_lines_than_a_run_holds_is_that_of_uutils() {
    let folder = Folder::new("external");
    let mut rng = Rng::new(0x3333);
    let orders: [&[&str]; 13] = [
        &[],
        &["-r"],
        &["-u"],
        &["-r", "-u"],
        &["-n"],
        &["-h"],
        &["-b", "-d", "-f", "-i"],
        &["-g"],
        &["-g", "-r"],
        &["-V"],
        &["-V", "-s"],
        &["-k", "2,2n"],
        &["-k", "1,1V", "-k", "2,2n", "-r"],
    ];
    let others: [&[&str]; 3] = [&[], &["--batch-size=2"], &["-z"]];
    for order in orders {
        for other in others {
            folder.write("many", &piled(&mut rng));
            let arguments = [order, &["-S", "1"][..], other, &["many"][..]].concat();
            folder.same_output(&arguments);
        }
        // The runs are merged into the file of `-o`.
        folder.write("many", &piled(&mut rng));
        folder.run(&uutils(), &["-S", "1", "-o", "theirs", "many"]);
        folder.run(&ssort(), &["-S", "1", "-o", "ours", "many"]);
        assert_eq!(
            folder.read("ours"),
            folder.read("theirs"),
            "{order:?}: the file of -o holds another text"
        );
    }

    // The temporary files of the runs go when the run ends, and `-T` names the folder they
    // are written to.
    let temporaries = folder.0.join("t");
    fs::create_dir_all(&temporaries).unwrap();
    folder.write("many", &piled(&mut rng));
    let reference = folder.run(&uutils(), &["-S", "1", "-T", "t", "many"]);
    let ours = folder.run(&ssort(), &["-S", "1", "-T", "t", "many"]);
    assert_eq!(ours.status.code(), reference.status.code(), "-T of a run");
    assert_eq!(ours.stdout, reference.stdout, "-T of a run");
    let left: Vec<String> = fs::read_dir(&temporaries)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert!(left.is_empty(), "temporary files left behind: {left:?}");
}

/// `distinct` returns the lines of `text` with the repeats of the line before them left
/// out, which is what an output of `-u` shows: the lines that the compare of a run does not
/// tell apart stand in the order the sort of the run gives them.
fn distinct(text: &[u8]) -> Vec<&[u8]> {
    let mut seen: Vec<&[u8]> = Vec::new();
    for line in text.split_inclusive(|&byte| byte == b'\n') {
        if seen.last() != Some(&line) {
            seen.push(line);
        }
    }
    seen
}

/// `lines_of_run` returns the lines of `text` in their order, without the terminator a
/// line ends with.
fn lines_of_run(text: &[u8]) -> Vec<&[u8]> {
    let mut lines: Vec<&[u8]> = text.split(|&byte| byte == b'\n').collect();
    if lines.last().is_some_and(|line| line.is_empty()) {
        lines.pop();
    }
    lines
}

/// `check_grouped` compares two results that leave the order of the groups free: the
/// same lines have to be there, and lines that are equal to one another have to stand
/// next to one another.
fn check_grouped(arguments: &[&str], reference: &[u8], ours: &[u8]) {
    let mut wanted = lines_of_run(reference);
    let mut given = lines_of_run(ours);
    wanted.sort_unstable();
    given.sort_unstable();
    assert_eq!(given, wanted, "{arguments:?}: another set of lines");
    let mut seen: Vec<&[u8]> = Vec::new();
    for line in lines_of_run(ours) {
        if seen.last() == Some(&line) {
            continue;
        }
        assert!(!seen.contains(&line), "{arguments:?}: equal lines apart");
        seen.push(line);
    }
}

/// The random order has no key both programs share, so the order of the groups is left
/// free. What `sortnet-extsort` has to hold under it is the shape of the order: the same
/// lines come out, and the lines one group holds stand together, through the merge of
/// `-m` and through the runs of `-S`.
#[test]
fn a_random_order_through_the_merge_and_the_runs_keeps_one_group_together() {
    let folder = Folder::new("external-random");
    folder.write("salt", b"the bytes the order is drawn from");
    let endings: [&[&str]; 2] = [&["many"], &["f0", "f1", "f2", "f3"]];
    let flags: [&[&str]; 4] = [&[], &["-r"], &["-u"], &["-s"]];
    let mut rng = Rng::new(0x4c4c);
    for flag in flags {
        for (end, merge) in [(endings[0], false), (endings[1], true)] {
            if merge {
                // Each file is put in the order the reference reads with this salt, so
                // that a merge of them is a merge of lines in that order.
                for name in end {
                    let sorted = folder.run(&uutils(), &["-R", "--random-source=salt", name]);
                    folder.write(name, &sorted.stdout);
                }
            } else {
                folder.write("many", &piled(&mut rng));
            }
            let mut arguments = flag.to_vec();
            arguments.extend(["-R", "--random-source=salt"]);
            if merge {
                arguments.push("-m");
            } else {
                // A run of a few lines each, so that the group of one line is cut
                // across the runs and the merge that follows them.
                arguments.extend(["-S", "1"]);
            }
            arguments.extend_from_slice(end);
            let reference = folder.run(&uutils(), &arguments);
            let ours = folder.run(&ssort(), &arguments);
            assert_eq!(
                ours.status.code(),
                reference.status.code(),
                "{arguments:?}: another status"
            );
            check_grouped(&arguments, &reference.stdout, &ours.stdout);
        }
    }
}

/// The temporary files of a run may be written by another program, which uutils calls with
/// the file behind it. `gzip` is the program of the facts file; a program that cannot be
/// started is no error at all, only a word, and the run goes on uncompressed.
#[test]
fn temporary_files_compressed_by_gzip_carry_the_same_lines() {
    let folder = Folder::new("compress");
    let mut rng = Rng::new(0x4c4c);
    folder.write("many", &piled(&mut rng));
    for arguments in [
        vec!["-S", "1", "--compress-program=gzip", "many"],
        vec![
            "-S",
            "1",
            "--compress-program=gzip",
            "--batch-size=2",
            "many",
        ],
        vec!["-S", "1", "--compress-program=gzip", "-u", "many"],
        vec!["-S", "1", "--compress-program=gzip", "-n", "many"],
    ] {
        folder.same_output(&arguments);
    }
    // A merge of temporary files that gzip wrote.
    let names = sorted_files(&folder, &mut rng, &[], 6);
    let files = strs(&names);
    folder.same_output(
        &[
            &["-m", "--compress-program=gzip", "--batch-size=2"][..],
            &files,
        ]
        .concat(),
    );
    // A program that is not there is no error: uutils says one line and compresses nothing.
    folder.same_words(&["-S", "1", "--compress-program=gsuch-nope", "many"]);
    folder.same_words(&["-S", "1", "--compress-program=/etc", "many"]);
}

/// The errors of the facts file, over an input large enough to be sorted in runs: the size
/// of a run, the size of a batch, the folder of the temporary files, and the program that
/// compresses them. The words of `-m` name no input, which is what uutils does there too.
#[test]
fn the_errors_of_a_run_over_temporary_files_are_those_of_uutils() {
    use std::os::unix::fs::PermissionsExt as _;

    let folder = Folder::new("errors");
    let mut rng = Rng::new(0x5b5b);
    folder.write("a", b"d\nb\na\n");
    folder.write("many", &piled(&mut rng));
    let shut = folder.0.join("shut");
    fs::create_dir(&shut).unwrap();
    fs::set_permissions(&shut, fs::Permissions::from_mode(0o500)).unwrap();

    let lines: &[&[&str]] = &[
        &["-S", "abc", "a"],
        &["-S", "", "a"],
        &["-S", "1x", "a"],
        &["-S", "1024B", "a"],
        &["-S", "1Y", "a"],
        &["-S", "0", "a"],
        &["-S", "10%", "a"],
        &["-S", "1", "-o", "no-folder/x", "many"],
        &["--batch-size=0", "a"],
        &["--batch-size=1", "a"],
        &["--batch-size=abc", "a"],
        &["--batch-size=18446744073709551616", "a"],
        &["--batch-size=1000000", "a"],
        &["-S", "1", "-T", "/no/such/dir", "many"],
        &["-S", "1", "-T", "shut", "many"],
        &["-S", "1", "-T", "a", "many"],
        &["-S", "1", "-T", "/", "many"],
        &["-S", "1", "-T", "", "many"],
        &["-T", "/no/such/dir", "a"],
        &["-S", "1", "--compress-program=gsuch-nope", "many"],
        &["-S", "1", "--compress-program=shut", "many"],
        &[
            "-m",
            "--compress-program=gsuch-nope",
            "--batch-size=2",
            "a",
            "a",
        ],
        &["-m", "-T", "/no/such/dir", "--batch-size=2", "a", "a"],
        &["-m", "-T", "shut", "--batch-size=2", "a", "a"],
        &["-m", "missing"],
        &["-m", "a", "missing"],
        &["-m", "."],
        &["-m", "-o", "no-folder/x", "a"],
        &["-m", "-c", "a"],
    ];
    for line in lines {
        folder.same_words(line);
    }
    fs::set_permissions(&shut, fs::Permissions::from_mode(0o700)).unwrap();
}

/// `ended_by` runs `program` over a pipe that stays open, so that the run cannot answer the
/// lines and only the signal ends it, sends `signal` once the run has written a temporary
/// file, and returns its status. The folder of temporaries has to be empty afterwards.
fn ended_by(folder: &Folder, program: &Program, signal: &str, text: &[u8]) -> Option<i32> {
    let temporaries = folder.0.join("t");
    let mut child = folder
        .command(program, &["-S", "1", "-T", "t", "-o", "out", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    // The write end of the pipe stays held: the run waits for lines, with its temporary
    // files made, until the signal comes.
    let mut pipe = child.stdin.take().unwrap();
    pipe.write_all(text).unwrap();
    pipe.flush().unwrap();
    let mut waited = 0;
    while fs::read_dir(&temporaries).unwrap().next().is_none() {
        assert!(waited < 10_000, "{signal}: the run made no temporary file");
        std::thread::sleep(std::time::Duration::from_millis(5));
        waited += 5;
    }
    let sent = Command::new("kill")
        .args([signal, &child.id().to_string()])
        .status()
        .unwrap();
    assert!(sent.success(), "{signal}: the signal could not be sent");
    let status = child.wait().unwrap();
    drop(pipe);
    let left: Vec<String> = fs::read_dir(&temporaries)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert!(left.is_empty(), "{signal}: {left:?} left behind");
    status.code()
}

/// A run of temporary files that a signal ends leaves no temporary file behind and ends with
/// the status uutils ends with, which is 2 for `SIGHUP`, `SIGINT` and `SIGTERM`. The input
/// comes over a pipe that the test holds open, so that it is the signal and not the last
/// line that ends the run.
#[test]
fn a_signal_leaves_no_temporary_file_and_ends_with_the_status_of_uutils() {
    let mut rng = Rng::new(0x6a6a);
    let text = piled(&mut rng);
    for signal in ["-HUP", "-INT", "-TERM"] {
        for program in [uutils(), ssort()] {
            let folder = Folder::new(&format!("signal{}", &signal[1..]));
            fs::create_dir_all(folder.0.join("t")).unwrap();
            let code = ended_by(&folder, &program, signal, &text);
            assert_eq!(code, Some(2), "{signal} of a run of temporary files");
        }
    }
}

/// A name with a blank or a character a shell would read goes between quotes in the words of
/// a run, and a name with a control character or no text at all goes between them with its
/// escape codes. The `sort` of uutils writes its words with the same rules, from the same
/// crate, so the two programs put the same quotes around the same name.
#[test]
fn a_name_a_shell_would_read_is_quoted_the_way_uutils_quotes_it() {
    let folder = Folder::new("quoting");
    folder.write("a", b"b\na\n");
    folder.write("list", b"a\0");
    folder.write("out of order", b"a\nb\nx\nb\n");
    // The names of files that are not there at all, in the shapes the quoting rules know: a
    // blank, a shell character, a control character, a start character, and text no shell
    // would read back as it stands.
    let names: [&str; 15] = [
        "two words",
        "quote'd",
        "tab\there",
        "new\nline",
        "#hash",
        "~tilde",
        "!bang",
        "star*sk",
        "[brack]",
        "$dollar",
        "semi;colon",
        "pipe|pipe",
        "(paren)",
        "\u{a0}nbsp",
        "\u{2800}braille",
    ];
    for name in names {
        folder.same_words(&[name]);
    }
    // A list, a line out of order, and a file that cannot be made.
    folder.same_words(&["--files0-from", "two words"]);
    folder.same_words(&["-c", "out of order"]);
    folder.same_words(&["-o", "no folder/x", "a"]);
    // Where uutils quotes whatever the name holds: before an operand, a separator, and the
    // value of an option.
    folder.same_words(&["--files0-from=list", "an operand"]);
    folder.same_words(&["-t", "a b", "a"]);
    folder.same_words(&["-S", "1 x", "a"]);
    // The name of the last run is no text at all: the list holds only its bytes.
    folder.write("bytes", b"\xff x\0");
    folder.same_words(&["--files0-from=bytes"]);
}

/// The file of `--files0-from` that cannot be read stands in the words of the run, so that
/// the words say which file the run could not read rather than only what went wrong.
#[test]
fn an_unreadable_list_of_names_names_the_list() {
    use std::os::unix::fs::PermissionsExt as _;

    let folder = Folder::new("list");
    folder.write("a", b"b\na\n");
    folder.write("shut", b"a\0");
    folder.write("a list", b"a\0");
    fs::create_dir(folder.0.join("a dir")).unwrap();
    let shut = folder.0.join("shut");
    fs::set_permissions(&shut, fs::Permissions::from_mode(0o000)).unwrap();
    let lines: [&[&str]; 5] = [
        &["--files0-from", "."],
        &["--files0-from", "shut"],
        &["--files0-from", "a dir"],
        &["--files0-from", "a list"],
        &["--files0-from", "no-folder/list"],
    ];
    for line in lines {
        folder.same_words(line);
    }
    fs::set_permissions(&shut, fs::Permissions::from_mode(0o600)).unwrap();
}

/// Every input is looked at before a line of any of them is read, so a run over inputs that
/// all fail names the first one that cannot be opened and not the one it came upon first.
/// `/proc/self/mem` opens and gives an error on the read, while `shut` cannot be opened at
/// all: only the check of every input can tell the two apart before any reading starts.
#[test]
fn every_input_is_looked_at_before_a_line_of_any_is_read() {
    use std::os::unix::fs::PermissionsExt as _;

    let folder = Folder::new("looked-at");
    folder.write("shut", b"");
    let shut = folder.0.join("shut");
    fs::set_permissions(&shut, fs::Permissions::from_mode(0o000)).unwrap();
    let lines: [&[&str]; 6] = [
        &["/proc/self/mem", "shut"],
        &["shut", "/proc/self/mem"],
        &["-S", "1", "/proc/self/mem", "shut"],
        &["-m", "/proc/self/mem", "shut"],
        &[".", "nonexistent_file"],
        &["-m", ".", "nonexistent_file"],
    ];
    for line in lines {
        folder.same_words(line);
    }
    fs::set_permissions(&shut, fs::Permissions::from_mode(0o600)).unwrap();
}

/// The file of `-o` is made before the sort begins and emptied only behind the first bytes
/// written. A run that fails while it reads therefore still leaves the file it was given, and
/// `-o` may name one of the inputs.
#[test]
fn the_file_of_the_output_is_made_before_the_sort() {
    let folder = Folder::new("made-first");
    folder.write("a", b"b\na\n");
    folder.write("b", b"c\nb\n");
    folder.write("sorted", b"a\nb\nc\n");

    // Whether the file of `-o` stands after a run that could not finish, and what is in it.
    let left = |program: &Program, line: &[&str]| {
        let _ = fs::remove_file(folder.0.join("out"));
        folder.run(program, line);
        fs::read(folder.0.join("out")).ok()
    };
    let lines: [&[&str]; 4] = [
        &["-o", "out", "/proc/self/mem"],
        &["-o", "out", "missing"],
        &["-o", "out", "/proc/self/mem", "-S", "1"],
        &["-o", "out", "a"],
    ];
    for line in lines {
        assert_eq!(
            left(&ssort(), line),
            left(&uutils(), line),
            "{line:?}: the file of the output"
        );
    }

    let a: &[u8] = b"b\na\n";
    let b: &[u8] = b"c\nb\n";
    let sorted: &[u8] = b"a\nb\nc\n";
    let cases: [(&[&str], &str, &[u8]); 6] = [
        (&["-o", "a", "a"], "a", a),
        (&["-o", "a", "a", "b"], "a", a),
        (&["-o", "a", "b", "a"], "a", a),
        (&["-o", "a", "a", "-S", "1"], "a", a),
        (
            &["-m", "-o", "sorted", "sorted", "sorted"],
            "sorted",
            sorted,
        ),
        (
            &["-m", "-u", "-o", "sorted", "sorted", "sorted"],
            "sorted",
            sorted,
        ),
    ];
    for (line, name, pristine) in cases {
        folder.write(name, pristine);
        folder.write("b", b);
        folder.run(&uutils(), line);
        let want = folder.read(name);
        folder.write(name, pristine);
        folder.write("b", b);
        folder.run(&ssort(), line);
        assert_eq!(folder.read(name), want, "{line:?}: -o naming an input");
    }
}

/// A result of no byte leaves the bytes that stood in the file of `-o` standing, and a merge
/// writes the file it was given even then. `ssort` answers as uutils does on every one of
/// these command lines.
#[test]
fn an_input_of_no_line_leaves_the_file_of_o_as_it_stood() {
    let folder = Folder::new("emptied");
    folder.write("empty", b"");
    let lines: [&[&str]; 4] = [
        &["-o", "out", "empty"],
        &["-o", "out", "empty", "-S", "1"],
        &["-o", "out", "empty", "-u"],
        &["-m", "-o", "out", "empty"],
    ];
    for line in lines {
        folder.write("out", b"keep me\nand me\n");
        folder.run(&uutils(), line);
        let want = folder.read("out");
        folder.write("out", b"keep me\nand me\n");
        folder.run(&ssort(), line);
        assert_eq!(
            folder.read("out"),
            want,
            "{line:?}: the file of -o of a run of no line"
        );
    }

    // A file of `-o` that is not there yet is made.
    let made = |program: &Program| {
        let _ = fs::remove_file(folder.0.join("new"));
        folder.run(program, &["-o", "new", "empty"]);
        fs::read(folder.0.join("new")).ok()
    };
    assert_eq!(made(&ssort()), made(&uutils()), "-o of a run of no line");
}

/// `status_number` returns the number a shell reports for `ended`: its exit status, or 128
/// plus the number of the signal that ended the run.
fn status_number(ended: &Output) -> i32 {
    use std::os::unix::process::ExitStatusExt as _;

    ended
        .status
        .code()
        .unwrap_or_else(|| 128 + ended.status.signal().unwrap_or_default())
}

/// `cut_off` runs `program` on `arguments` with its standard output going to a pipe whose
/// reader takes the first line and goes away, and returns the number the run ended with and
/// its words. The input has to be more than the pipe holds, so that the run is still writing
/// when the reader has gone.
fn cut_off(folder: &Folder, program: &Program, arguments: &[&str]) -> (i32, String) {
    let mut child = folder
        .command(program, arguments)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut first = String::new();
    {
        let pipe = child.stdout.take().unwrap();
        BufReader::new(pipe).read_line(&mut first).unwrap();
    }
    assert!(!first.is_empty(), "{arguments:?}: the reader got no line");
    let ended = child.wait_with_output().unwrap();
    (status_number(&ended), words(&ended))
}

/// A run whose standard output goes away after one line ends the same way whether it sorts in
/// memory, writes temporary files, or merges: by `SIGPIPE`, with no words of its own.
#[test]
fn a_standard_output_that_goes_away_early_gives_the_status_of_uutils() {
    let folder = Folder::new("closed-output");
    let mut rng = Rng::new(0x5151);
    folder.write("many", &piled(&mut rng));
    folder.write("s1", &folder.run(&uutils(), &["many"]).stdout);
    let mut other = Rng::new(0x5252);
    folder.write("raw", &piled(&mut other));
    folder.write("s2", &folder.run(&uutils(), &["raw"]).stdout);

    let lines: [&[&str]; 4] = [
        &["many"],
        &["-S", "1", "many"],
        &["-m", "s1", "s2"],
        &["-S", "1", "-m", "s1", "s2"],
    ];
    for line in lines {
        let (reference, words_of_reference) = cut_off(&folder, &uutils(), line);
        let (ours, words_of_ours) = cut_off(&folder, &ssort(), line);
        assert_eq!(
            ours, reference,
            "{line:?}: the end of a run whose standard output went away"
        );
        assert_eq!(words_of_ours, words_of_reference, "{line:?}");
    }
}

/// The write of `-o` answers for its own broken pipe, whatever program compresses the
/// temporary files. An output that a reader left is a write that took no bytes, and the
/// compress program stayed where it was: the run names the write and says nothing of the
/// program, as the reference does when `SIGPIPE` ends it.
#[test]
fn a_broken_pipe_of_the_output_of_dash_o_names_no_compress_program() {
    let folder = Folder::new("closed-output-of-o");
    let mut rng = Rng::new(0x5153);
    folder.write("many", &piled(&mut rng));
    let spilled: [&[&str]; 2] = [&["-S", "1"], &["-S", "1", "--compress-program=gzip"]];
    for spill in spilled {
        let arguments = [spill, &["-o", "/dev/stdout", "many"]].concat();
        let (reference, words_of_reference) = cut_off(&folder, &uutils(), &arguments);
        let (ours, words_of_ours) = cut_off(&folder, &ssort(), &arguments);
        assert_eq!(
            ours, reference,
            "{arguments:?}: the end of a run whose output pipe went away"
        );
        assert_eq!(
            words_of_ours, words_of_reference,
            "{arguments:?}: another word for a broken output pipe"
        );
    }
}

/// Every order and every key option `ssort` serves, marked under `--debug`. The marking is
/// the part of the line that decided between two lines, so a run of the byte order marks the
/// selection of each key, a run of an order that reads a number marks the number it read,
/// and a last-resort compare of the whole line adds one line of underlines of its own.
#[test]
fn the_debug_marking_names_the_part_of_the_line_that_decided() {
    let folder = Folder::new("debug-marks");
    folder.write("words", b"x 3 y\nx 12 y\nq 3 y\n");
    folder.write("months", b"FEB\nJANZ\n\nJAN\n");
    folder.write("empty", b"\n");
    folder.write("tabs", b"a\tb\0c\n");
    folder.write("blanks", b"  1\n1\n");
    let lines: [&[&str]; 33] = [
        &["--debug", "words"],
        &["--debug", "-r", "words"],
        &["--debug", "-s", "words"],
        &["--debug", "-u", "words"],
        &["--debug", "-b", "blanks"],
        &["--debug", "-d", "words"],
        &["--debug", "-f", "words"],
        &["--debug", "-i", "words"],
        &["--debug", "-n", "words"],
        &["--debug", "-h", "words"],
        &["--debug", "-g", "words"],
        &["--debug", "-V", "words"],
        &["--debug", "-M", "months"],
        &["--debug", "-k", "2", "words"],
        &["--debug", "-k", "2,2", "words"],
        &["--debug", "-k", "2.2,2.2", "words"],
        &["--debug", "-k", "1.2", "words"],
        &["--debug", "-k", "2n", "words"],
        &["--debug", "-k", "2h", "words"],
        &["--debug", "-k", "2g", "words"],
        &["--debug", "-k", "2V", "words"],
        &["--debug", "-k", "1M", "months"],
        &["--debug", "-k", "2,2M", "months"],
        &["--debug", "-k", "2b,2", "words"],
        &["--debug", "-k", "2,2", "-k", "1,1", "words"],
        &["--debug", "-k", "2n", "-b", "words"],
        &["--debug", "-k", "2,2", "-r", "words"],
        &["--debug", "-t", " ", "-k", "2,2", "words"],
        &["--debug", "-k", "9,9", "words"],
        &["--debug", "-k", "2,1", "words"],
        &["--debug", "empty"],
        &["--debug", "-k", "2,2", "empty"],
        &["--debug", "-k", "2,2", "tabs"],
    ];
    for line in lines {
        folder.same_marking(line);
    }
    // The tab of a line is written as `>`, and the zero byte of a marked part is not counted.
    folder.same_marking(&["--debug", "tabs"]);
    folder.same_marking(&["--debug", "-b", "-k", "1.2", "blanks"]);
    // The marking follows the order that `-t` gives the fields, and the notes that come with
    // a separator that a number also reads.
    folder.same_marking(&["--debug", "-n", "-t", ",", "words"]);
    folder.same_marking(&["--debug", "-n", "-t", ".", "words"]);
    folder.same_marking(&["--debug", "-n", "-t", "-", "words"]);
    folder.same_marking(&["--debug", "-n", "-t", "+", "words"]);
}

/// The same marking in a locale that orders text by more than the bytes, so that the note on
/// the sorting rules has words in it. A machine without the locale runs no part of it.
#[test]
fn the_debug_marking_names_the_order_of_the_text_of_the_locale() {
    let folder = Folder::new("debug-marks-locale");
    folder.write("words", b"x 3 y\nx 12 y\nA b\na B\n");
    folder.write("num", b"2,5\n2.4\n1 000\n");
    let lines: [&[&str]; 8] = [
        &["--debug", "words"],
        &["--debug", "-k", "2,2", "words"],
        &["--debug", "-k", "1,1", "words"],
        &["--debug", "-n", "num"],
        &["--debug", "-k", "1,1n", "num"],
        &["--debug", "-g", "num"],
        &["--debug", "-h", "num"],
        &["--debug", "-b", "-k", "2,2n", "num"],
    ];
    for line in lines {
        folder.same_marking_in(line, "C");
        folder.same_marking_in(line, "C.UTF-8");
        if locale_ready("en_US.UTF-8") {
            folder.same_marking_in(line, "en_US.UTF-8");
        }
        if locale_ready("de_DE.UTF-8") {
            folder.same_marking_in(line, "de_DE.UTF-8");
        }
    }
}

/// `--debug` of a run that writes a file: the reference puts the marking into the file of
/// `-o` and not onto the terminal beside it.
#[test]
fn the_debug_marking_goes_into_the_file_that_dash_o_names() {
    let folder = Folder::new("debug-out");
    folder.write("words", b"x 3 y\nx 12 y\n");
    folder.run(&uutils(), &["--debug", "-o", "theirs", "words"]);
    folder.run(&ssort(), &["--debug", "-o", "ours", "words"]);
    assert_eq!(folder.read("ours"), folder.read("theirs"));
    // The notes still go to standard error, where they stood without `-o`.
    let (reference, ours) = folder.compare(&["--debug", "-o", "ours", "words"]);
    assert_eq!(words(&ours), words(&reference));
    assert!(ours.stdout.is_empty(), "the marking goes to the file");
}

/// `--debug` of a check: the notes are said, and no line is marked, because nothing is
/// written. The status of the line out of order is the one uutils ends with.
#[test]
fn the_debug_check_says_the_notes_and_marks_no_line() {
    let folder = Folder::new("debug-check");
    folder.write("sorted", b"1\n2\n3\n");
    folder.write("rough", b"1\n3\n2\n");
    for line in [
        &["--debug", "-c", "sorted"][..],
        &["--debug", "-C", "sorted"],
        &["--debug", "-c", "rough"],
        &["--debug", "-c", "-n", "rough"],
        &["--debug", "-c", "-u", "sorted"],
        &["--debug", "-c", "-k", "1,1", "sorted"],
        &["--debug", "-c", "-n", "sorted"],
    ] {
        folder.same_marking(line);
    }
}

/// `--debug` of a merge: the merged lines carry their marking, as the reference has them.
#[test]
fn the_debug_marking_stand_under_the_merged_lines() {
    let folder = Folder::new("debug-merge");
    folder.write("one", b"1\n3\n5\n");
    folder.write("two", b"2\n4\n6\n");
    folder.write("keys", b"a 1\na 3\n");
    folder.write("more", b"b 2\nb 4\n");
    for line in [
        &["--debug", "-m", "one", "two"][..],
        &["--debug", "-m", "-n", "one", "two"],
        &["--debug", "-m", "-k", "2,2", "keys", "more"],
        &["--debug", "-m", "one"],
        &["--debug", "-m", "-u", "one", "two"],
    ] {
        folder.same_marking(line);
    }
}

/// `--debug` of a run over the memory budget: the lines carry their marking as they leave,
/// and a chunk written to a temporary file holds the lines alone. The reference writes the
/// marking into the files it merges, so a run of it that needs a second merge pass reads its
/// own marking back as lines; `ssort` keeps the pieces of a `--debug` in memory and never
/// marks a chunk. The files here stay within the merge batch of the reference, where both
/// answer the same.
#[test]
fn the_debug_marking_outlives_a_small_memory_budget() {
    let folder = Folder::new("debug-budget");
    let mut rng = Rng::new(0x4d4d);
    folder.write("some", &drawn(&mut rng, 200, 20, DRAWN));
    for line in [
        &["--debug", "-S", "1", "some"][..],
        &["--debug", "-S", "1", "-k", "1,1", "some"],
        &["--debug", "-S", "1", "-n", "some"],
        &["--debug", "-S", "1", "some", "some"],
        &["--debug", "some"],
    ] {
        folder.same_marking(line);
    }
}

/// `--debug` of zero-terminated lines: the reference ends every line of its marking with a
/// line feed, although the lines themselves go out with zero bytes.
#[test]
fn the_debug_marking_of_zero_terminated_lines_ends_with_a_line_feed() {
    let folder = Folder::new("debug-zero");
    folder.write("zero", &[b'2', 0, b'1', 0, b'3', 0]);
    folder.write("words", b"x 3 y\0x 12 y\0");
    folder.same_marking(&["--debug", "-z", "zero"]);
    folder.same_marking(&["--debug", "-z", "-k", "2,2", "words"]);
    folder.same_marking(&["--debug", "-z", "-n", "zero"]);
    folder.same_marking(&["--debug", "-z", "-c", "zero"]);
}

/// `--debug` of the random order: the lines that two programs draw apart may come in another
/// order, but every line is marked whole by the last-resort compare alone, and the notes are
/// those of uutils.
#[test]
fn the_debug_marking_of_the_random_order_marks_every_line_whole() {
    let folder = Folder::new("debug-random");
    folder.write("words", b"x 3 y\nx 12 y\nq 3 y\n");
    folder.same_marked_lines(&["--debug", "-R", "--random-source=/dev/zero", "words"]);
    folder.same_marked_lines(&[
        "--debug",
        "-R",
        "--random-source=/dev/zero",
        "-k",
        "2n",
        "words",
    ]);
}

impl Folder {
    /// `same_marking_in` runs both programs with `LC_ALL` set to `locale` and compares
    /// their bytes, their notes and their status.
    fn same_marking_in(&self, arguments: &[&str], locale: &str) {
        let reference = self.run_in(&uutils(), arguments, locale);
        let ours = self.run_in(&ssort(), arguments, locale);
        assert_eq!(
            ours.status.code(),
            reference.status.code(),
            "{locale} {arguments:?}: uutils {}, ssort {}",
            String::from_utf8_lossy(&reference.stderr),
            String::from_utf8_lossy(&ours.stderr),
        );
        assert!(
            ours.stdout == reference.stdout,
            "{locale} {arguments:?}: another marking\n  uutils: {:?}\n  ssort:  {:?}",
            String::from_utf8_lossy(&reference.stdout),
            String::from_utf8_lossy(&ours.stdout),
        );
        assert_eq!(
            words(&ours),
            words(&reference),
            "{locale} {arguments:?}: another note"
        );
    }
}
