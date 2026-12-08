//! Every test of `tests/by-util/test_sort.rs` of uutils coreutils (`sort` 0.10.0, commit
//! 28b6856d, MIT licence) ported to run both the `sort` of uutils and `ssort` on one
//! command line. The input files are those of uutils, under
//! `tests/fixtures/uutils/` (`LICENSE` there holds the MIT licence of uutils).
//!
//! Each test keeps its name from uutils, so a reader finds the original. Each runs both
//! programs in a folder of its own, with a cleared environment, and compares the status,
//! the standard output, the files the run writes and the words on standard error. The
//! live run of uutils is the expected result; no `.expected` file is read, and an input
//! that uutils keeps as a `.expected` file is made by running uutils.
//!
//! A test where `ssort` answers otherwise than the `sort` of uutils is in `DIFFERS`,
//! with a line that says how; there the harness asks that it still differs. The words of
//! a wrong command line come from `clap`, so such a line compares its status only. A
//! difference that is a French wording of the reference is marked as one, because a
//! reference whose build embedded no French catalog of uutils has no such wording to
//! differ in.
//!
//! The tests that two live runs cannot show hold their own `#[test]` function and say
//! in a comment what they leave out.

#![cfg(target_os = "linux")]

use std::env;
use std::fmt::Write as _;
use std::process::Stdio;

#[allow(dead_code, unreachable_pub)]
mod common;

use common::{Case, Expect, command, fixture, folder, ssort, uutils};

/// How the difference a test holds depends on the language that the reference answers in.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Language {
    /// The difference stands whatever language the reference answers in.
    Either,
    /// The difference is a wording that uutils holds in French, so it stands only where the
    /// build of the reference embedded the French catalog of uutils.
    French,
}

/// The tests where `ssort` gives another result than the `sort` of uutils, with the
/// difference and the language it needs. A test here has to hold a command line that still
/// differs.
const DIFFERS: &[(&str, &str, Language)] = &[
    (
        "test_clap_localization_help_message",
        "the help text is written for `ssort`, and `clap` words it in English only",
        Language::Either,
    ),
    (
        "test_clap_localization_invalid_value",
        "`ssort` writes its messages in English only, and uutils has them in French too",
        Language::French,
    ),
    (
        "test_color_environment_variables",
        "the help text is written for `ssort`, and `clap` colors it another way",
        Language::Either,
    ),
    (
        "test_help_colors_disabled",
        "the help text is written for `ssort`, and `clap` colors it another way",
        Language::Either,
    ),
    (
        "test_help_colors_enabled",
        "the help text is written for `ssort`, and `clap` colors it another way",
        Language::Either,
    ),
    (
        "test_no_error_for_version",
        "the banner names `ssort` and its version, not the `sort` of uutils",
        Language::Either,
    ),
];

/// `verify` compares every command line of `test`, as `DIFFERS` says for it.
fn verify(test: &str, cases: &[Case]) {
    let note = match DIFFERS.iter().find(|(name, ..)| *name == test) {
        None => None,
        Some(&(_, note, Language::Either)) => Some(note),
        // A wording the reference does not hold cannot be a difference between the two
        // programs, so where the reference answers in English the test asks the result of
        // uutils for every command line, as a test outside `DIFFERS` does.
        Some(&(_, note, Language::French)) if common::reference_answers_in_french() => Some(note),
        Some(&(_, _, Language::French)) => None,
    };
    common::check(test, note, cases);
}

/// `uutils_test` makes one test of the table below, named as in `test_sort.rs`.
macro_rules! uutils_test {
    ($name:ident, $cases:expr) => {
        #[test]
        fn $name() {
            verify(stringify!($name), &$cases);
        }
    };
}

/// `helper` returns the runs of `test_helper` of uutils: the file with each command line
/// of `lines`, and each of them again with `--debug`.
fn helper(file: &str, lines: &[&str]) -> Vec<Case> {
    let mut cases = Vec::new();
    for line in lines {
        let mut words = vec![format!("{file}.txt")];
        words.extend(line.split_whitespace().map(str::to_string));
        cases.push(Case::owned(&words));
        words.push(String::from("--debug"));
        cases.push(Case::owned(&words));
    }
    cases
}

/// `numbered` returns `input` with the number of each line before it, as
/// `debug_key_annotation_output` of uutils writes it.
fn numbered(input: &str) -> String {
    let mut text = String::new();
    for (index, line) in input.split_terminator('\n').enumerate() {
        writeln!(text, "{}\t{line}", index + 1).unwrap();
    }
    text
}

/// The name of the file that holds the output of uutils for `multiple_files1.txt` and
/// `multiple_files2.txt`, which uutils keeps as `multiple_files.expected`.
const MULTIPLE_FILES: &str = "multiple_files.sorted";

/// The arguments that write that file.
const MULTIPLE_FILES_ARGS: &[&str] = &["-n", "multiple_files1.txt", "multiple_files2.txt"];

/// The name of the file that holds the output of uutils for `default_unsorted_ints.txt`,
/// which uutils keeps as `default_unsorted_ints.expected`.
const UNSORTED_INTS: &str = "default_unsorted_ints.sorted";

/// The name of the file that holds the output of uutils for `zero-terminated.txt`, which
/// uutils keeps as `zero-terminated.expected`.
const ZERO_TERMINATED: &str = "zero-terminated.sorted";

/// `locale_of` returns the first candidate that the `locale` program knows, with the
/// thousands separator it reports, as `test_human_numeric_blank_thousands_sep_locale`
/// of uutils asks the system.
fn locale_of(candidates: &[&str]) -> Option<(String, String)> {
    candidates.iter().find_map(|candidate| {
        let output = std::process::Command::new("locale")
            .arg("thousands_sep")
            .env("LC_ALL", candidate)
            .output()
            .ok()?;
        let separator = String::from_utf8_lossy(&output.stdout)
            .trim_end_matches(['\n', '\r'])
            .to_string();
        let known = output.status.success()
            && !separator.is_empty()
            && separator.chars().count() == 1
            && separator.chars().all(char::is_whitespace);
        known.then(|| (candidate.to_string(), separator))
    })
}

uutils_test!(test_buffer_sizes, {
    let mut cases = Vec::new();
    for size in ["0", "50K", "50k", "1M", "100M", "0%", "10%", "1000G", "10T"] {
        cases.push(Case::line(&["-n", "-S", size, "ext_sort.txt"]));
    }
    cases
});

uutils_test!(
    test_invalid_buffer_size,
    [
        Case::line(&["-S", "asd"]),
        Case::line(&["-S", "100f"]),
        Case::line(&["-S", "0x123%"]),
        Case::line(&["-n", "-S", "1Y", "ext_sort.txt"]),
    ]
);

uutils_test!(
    test_legacy_plus_minus_accepts_when_modern_posix2,
    [Case::line(&[&format!("+0.{}R", usize::MAX), "input.txt"])
        .file(b"input.txt", b"aa\nbb\n")
        .var("_POSIX2_VERSION", "200809")]
);

uutils_test!(
    test_legacy_plus_minus_accepts_with_size_max,
    [
        Case::line(&["+1", &format!("-1.{}R", usize::MAX), "input.txt"])
            .file(b"input.txt", b"aa\nbb\n")
            .var("_POSIX2_VERSION", "200809")
    ]
);

uutils_test!(
    test_ext_sort_stable,
    [Case::line(&[
        "-n",
        "--stable",
        "-S",
        "0M",
        "ext_stable.txt"
    ])]
);

uutils_test!(
    test_ext_sort_zero_terminated,
    [Case::line(&["-z", "-S", "10K", "zero-terminated.txt"])]
);

uutils_test!(
    test_months_whitespace,
    helper(
        "months-whitespace",
        &[
            "-M",
            "--month-sort",
            "--sort=month",
            "--sort=mont",
            "--sort=m"
        ]
    )
);

uutils_test!(
    test_version_empty_lines,
    helper("version-empty-lines", &["-V", "--version-sort"])
);

uutils_test!(
    test_parallel_invalid,
    [
        Case::line(&["--parallel=0"]).expect(Expect::Status),
        Case::line(&["--parallel=NaN"]).expect(Expect::Status),
    ]
);

uutils_test!(test_version_sort_unstable, {
    let numbers = "0.1\n0.02\n0.2\n0.002\n0.3\n";
    ["--sort=version", "--sort=versio", "--sort=v"]
        .into_iter()
        .map(|order| Case::text(&[order], numbers))
        .collect::<Vec<_>>()
});

uutils_test!(
    test_version_sort_stable,
    [Case::text(
        &["--stable", "--sort=version"],
        "0.1\n0.02\n0.2\n0.002\n0.3\n"
    )]
);

uutils_test!(
    test_ignore_case_orders_punctuation_after_letters,
    [Case::text(&["-f"], "A\na\n_\n")]
);

uutils_test!(
    test_ignore_case_unique_orders_punctuation_after_letters,
    [Case::text(&["-fu"], "a\n_\n")]
);

uutils_test!(
    test_human_numeric_whitespace,
    helper(
        "human-numeric-whitespace",
        &[
            "-h",
            "--human-numeric-sort",
            "--sort=human-numeric",
            "--sort=human-numeri",
            "--sort=human",
            "--sort=h",
        ]
    )
);

uutils_test!(
    test_ext_sort_as64_bailout,
    [Case::line(&[
        "-g",
        "-S 5K",
        "multiple_decimals_general.txt"
    ])]
);

uutils_test!(
    test_multiple_decimals_general,
    helper(
        "multiple_decimals_general",
        &[
            "-g",
            "--general-numeric-sort",
            "--sort=general-numeric",
            "--sort=general-numeri",
            "--sort=general",
            "--sort=g",
        ]
    )
);

uutils_test!(
    test_multiple_decimals_numeric,
    helper(
        "multiple_decimals_numeric",
        &["-n", "--numeric-sort", "--sort=numeric", "--sort=n"]
    )
);

uutils_test!(
    test_multiple_groupings_numeric,
    helper(
        "multiple_groupings_numeric",
        &["-n", "--numeric-sort", "--sort=numeric", "--sort=n"]
    )
);

uutils_test!(
    test_numeric_with_trailing_invalid_chars,
    helper(
        "numeric_trailing_chars",
        &["-n", "--numeric-sort", "--sort=numeric"]
    )
);

uutils_test!(
    test_numeric_sort_rejects_leading_plus_sign,
    [Case::text(&["-n"], "+1\n+10\n+2\n")]
);

uutils_test!(
    test_check_zero_terminated_failure,
    [Case::line(&["-z", "-c", "zero-terminated.txt"])]
);

uutils_test!(
    test_check_zero_terminated_success,
    [Case::line(&["-z", "-c", ZERO_TERMINATED])
        .made(ZERO_TERMINATED, &["-z", "zero-terminated.txt"])]
);

uutils_test!(
    test_random_shuffle_len,
    [Case::line(&["-R", UNSORTED_INTS])
        .made(UNSORTED_INTS, &["default_unsorted_ints.txt"])
        .expect(Expect::Grouped)]
);

uutils_test!(
    test_random_shuffle_contains_all_lines,
    [Case::line(&["-R", UNSORTED_INTS])
        .made(UNSORTED_INTS, &["default_unsorted_ints.txt"])
        .expect(Expect::Grouped)]
);

uutils_test!(test_random_shuffle_two_runs_not_the_same, {
    let mut cases = Vec::new();
    for order in ["-R", "-k1,1R"] {
        cases.push(
            Case::line(&[order, UNSORTED_INTS])
                .made(UNSORTED_INTS, &["default_unsorted_ints.txt"])
                .expect(Expect::Grouped),
        );
    }
    cases
});

uutils_test!(
    test_random_ignore_case,
    [Case::text(&["-fR"], "ABC\nABc\nAbC\nAbc\naBC\naBc\nabC\nabc\n").expect(Expect::Grouped)]
);

uutils_test!(
    test_numeric_floats_and_ints,
    helper(
        "numeric_floats_and_ints",
        &["-n", "--numeric-sort", "--sort=numeric"]
    )
);

uutils_test!(
    test_numeric_floats,
    helper(
        "numeric_floats",
        &["-n", "--numeric-sort", "--sort=numeric"]
    )
);

uutils_test!(
    test_numeric_floats_with_nan,
    helper(
        "numeric_floats_with_nan",
        &["-n", "--numeric-sort", "--sort=numeric"]
    )
);

uutils_test!(
    test_numeric_unfixed_floats,
    helper(
        "numeric_unfixed_floats",
        &["-n", "--numeric-sort", "--sort=numeric"]
    )
);

uutils_test!(
    test_numeric_fixed_floats,
    helper(
        "numeric_fixed_floats",
        &["-n", "--numeric-sort", "--sort=numeric"]
    )
);

uutils_test!(
    test_numeric_unsorted_ints,
    helper(
        "numeric_unsorted_ints",
        &["-n", "--numeric-sort", "--sort=numeric"]
    )
);

uutils_test!(
    test_human_block_sizes,
    helper(
        "human_block_sizes",
        &["-h", "--human-numeric-sort", "--sort=human-numeric"]
    )
);

uutils_test!(
    test_month_default,
    helper("month_default", &["-M", "--month-sort", "--sort=month"])
);

uutils_test!(test_month_stable, helper("month_stable", &["-Ms"]));

uutils_test!(
    test_default_unsorted_ints,
    helper("default_unsorted_ints", &[""])
);

uutils_test!(
    test_numeric_unique_ints,
    helper("numeric_unsorted_ints_unique", &["-nu"])
);

uutils_test!(test_version, helper("version", &["-V"]));

uutils_test!(test_ignore_case, helper("ignore_case", &["-f"]));

uutils_test!(test_dictionary_order, helper("dictionary_order", &["-d"]));

uutils_test!(
    test_dictionary_order2,
    [Case::text(&["-d"], "a👦🏻aa\tb\naaaa\tb")]
);

uutils_test!(
    test_non_printing_chars,
    [Case::text(&["-i"], "a👦🏻aa\naaaa")]
);

uutils_test!(test_exponents_general, helper("exponents_general", &["-g"]));

uutils_test!(
    test_exponents_positive_general,
    [Case::text(&["-g"], "1\n2e3\n1e-5")]
);

uutils_test!(
    test_exponents_positive_numeric,
    helper(
        "exponents-positive-numeric",
        &["-n", "--numeric-sort", "--sort=numeric"]
    )
);

uutils_test!(test_months_dedup, helper("months-dedup", &["-Mu"]));

uutils_test!(
    test_mixed_floats_ints_chars_numeric,
    helper(
        "mixed_floats_ints_chars_numeric",
        &["-n", "--numeric-sort", "--sort=numeric"]
    )
);

uutils_test!(
    test_mixed_floats_ints_chars_numeric_unique,
    helper("mixed_floats_ints_chars_numeric_unique", &["-nu"])
);

uutils_test!(test_words_unique, helper("words_unique", &["-u"]));

uutils_test!(test_numeric_unique, helper("numeric_unique", &["-nu"]));

uutils_test!(
    test_mixed_floats_ints_chars_numeric_reverse,
    helper("mixed_floats_ints_chars_numeric_unique_reverse", &["-nur"])
);

uutils_test!(
    test_mixed_floats_ints_chars_numeric_stable,
    helper("mixed_floats_ints_chars_numeric_stable", &["-ns"])
);

uutils_test!(test_numeric_floats_and_ints2, {
    let numbers = "1.444\n8.013\n1\n-8\n1.04\n-1";
    ["-n", "--numeric-sort"]
        .into_iter()
        .map(|param| Case::text(&[param], numbers))
        .collect::<Vec<_>>()
});

uutils_test!(test_numeric_floats2, {
    let numbers = "1.444\n8.013\n1.58590\n-8.90880\n1.040000000\n-.05";
    ["-n", "--numeric-sort"]
        .into_iter()
        .map(|param| Case::text(&[param], numbers))
        .collect::<Vec<_>>()
});

uutils_test!(
    test_numeric_floats_with_nan2,
    helper(
        "numeric-floats-with-nan2",
        &["-n", "--numeric-sort", "--sort=numeric"]
    )
);

uutils_test!(test_human_block_sizes2, {
    let sizes = "8981K\n909991M\n-8T\n21G\n0.8M";
    ["-h", "--human-numeric-sort", "--sort=human-numeric"]
        .into_iter()
        .map(|param| Case::text(&[param], sizes))
        .collect::<Vec<_>>()
});

uutils_test!(
    test_human_numeric_zero_stable,
    [Case::text(&["-hs"], "0M\n0K\n-0K\n-P\n-0M\n")]
);

uutils_test!(test_month_default2, {
    let months = "JAn\nMAY\n000may\nJun\nFeb";
    ["-M", "--month-sort", "--sort=month"]
        .into_iter()
        .map(|param| Case::text(&[param], months))
        .collect::<Vec<_>>()
});

uutils_test!(
    test_month_sort_french_locale,
    [Case::text(
        &["-M"],
        "mai\ndéc.\njanv.\njuin\nfévr.\nmars\navril\njuil.\naoût\nsept.\noct.\nnov.\n"
    )
    .var("LC_ALL", "fr_FR.UTF-8")]
);

uutils_test!(
    test_month_sort_hungarian_locale,
    [Case::text(
        &["-M"],
        "máj\ndec\njan\njún\nfebr\nmárc\nápr\njúl\naug\nszept\nokt\nnov\n"
    )
    .var("LC_ALL", "hu_HU.UTF-8")]
);

uutils_test!(
    test_month_sort_french_embedded_blanks,
    [Case::text(&["-M"], "juin\nav   ril\nmars\n").var("LC_ALL", "fr_FR.UTF-8")]
);

uutils_test!(
    test_month_sort_japanese_locale,
    [Case::text(
        &["-M"],
        "5月\n12月\n1月\n6月\n2月\n3月\n4月\n7月\n8月\n9月\n10月\n11月\n"
    )
    .var("LC_ALL", "ja_JP.UTF-8")]
);

uutils_test!(
    test_default_unsorted_ints2,
    [Case::text(&[], "9\n1909888\n000\n1\n2")]
);

uutils_test!(
    test_numeric_unique_ints2,
    [Case::text(&["-nu"], "9\n9\n8\n1\n")]
);

uutils_test!(test_keys_open_ended, helper("keys_open_ended", &["-k 2.3"]));

uutils_test!(
    test_keys_closed_range,
    helper("keys_closed_range", &["-k 2.2,2.2"])
);

uutils_test!(
    test_keys_multiple_ranges,
    helper("keys_multiple_ranges", &["-k 2,2 -k 3,3"])
);

uutils_test!(
    test_keys_no_field_match,
    helper("keys_no_field_match", &["-k 4,4"])
);

uutils_test!(
    test_keys_no_char_match,
    helper("keys_no_char_match", &["-k 1.2"])
);

uutils_test!(
    test_keys_custom_separator,
    helper("keys_custom_separator", &["-k 2.2,2.2 -t x"])
);

uutils_test!(test_keys_invalid_field, [Case::line(&["-k", "1."])]);

uutils_test!(
    test_keys_invalid_field_option,
    [Case::line(&["-k", "1.1x"])]
);

uutils_test!(test_keys_invalid_field_zero, [Case::line(&["-k", "0.1"])]);

uutils_test!(test_keys_invalid_char_zero, [Case::line(&["-k", "1.0"])]);

uutils_test!(
    test_keys_invalid_number_formats,
    [
        Case::line(&["-k", "0"]),
        Case::line(&["-k", "2.,3"]),
        Case::line(&["-k", "2,"]),
        Case::line(&["-k", "1.1,-k0"]),
    ]
);

uutils_test!(
    test_incompatible_options,
    [
        Case::line(&["-hn"]),
        Case::line(&["-in"]),
        Case::line(&["-nR"]),
        Case::line(&["-dfgiMnR"]),
        Case::line(&["--sort=random", "-n"]),
        Case::line(&["-c", "-o", "out"]),
        Case::line(&["-C", "-o", "out"]),
        Case::line(&["-c", "-C"]),
    ]
);

uutils_test!(test_keys_with_options, {
    let lines = "aa 3 cc\ndd 1 ff\ngg 2 cc\n";
    [
        ["-k", "2,2n"].as_slice(),
        ["-k", "2n,2"].as_slice(),
        ["-k", "2,2", "-n"].as_slice(),
    ]
    .into_iter()
    .map(|param| Case::text(param, lines))
    .collect::<Vec<_>>()
});

uutils_test!(test_keys_with_options_blanks_start, {
    let lines = "aa   3 cc\ndd  1 ff\ngg         2 cc\n";
    [["-k", "2b,2"].as_slice(), ["-k", "2,2", "-b"].as_slice()]
        .into_iter()
        .map(|param| Case::text(param, lines))
        .collect::<Vec<_>>()
});

uutils_test!(
    test_keys_blanks_with_char_idx,
    helper("keys_blanks", &["-k 1.2b"])
);

uutils_test!(
    test_keys_with_options_blanks_end,
    [Case::text(&["-k", "1,2.1b", "-s"], "a  b\na b\na   b\n")]
);

uutils_test!(
    test_keys_stable,
    [Case::text(&["-k", "1,2.1", "-s"], "a  b\na b\na   b\n")]
);

uutils_test!(
    test_keys_empty_match,
    [Case::text(&["-k", "1,1", "-t", "a"], "a a a a\naaaa\n")]
);

uutils_test!(
    test_keys_negative_size_match,
    helper("keys_negative_size", &["-k 3,1"])
);

uutils_test!(
    test_keys_ignore_flag,
    helper("keys_ignore_flag", &["-k 1n -b"])
);

uutils_test!(
    test_does_not_inherit_key_settings,
    [Case::text(&["-k", "1b", "-n"], " 1\n2\n   10\n")]
);

uutils_test!(
    test_inherits_key_settings,
    [Case::text(&["-k", "1", "-n"], " 1\n2\n   10\n")]
);

uutils_test!(test_zero_terminated, helper("zero-terminated", &["-z"]));

uutils_test!(
    test_multiple_files,
    [Case::line(&[
        "-n",
        "multiple_files1.txt",
        "multiple_files2.txt"
    ])]
);

uutils_test!(
    test_merge_interleaved,
    [Case::line(&[
        "-m",
        "merge_ints_interleaved_1.txt",
        "merge_ints_interleaved_2.txt",
        "merge_ints_interleaved_3.txt"
    ])]
);

uutils_test!(test_merge_preserves_long_lines, {
    let mut input = String::new();
    for value in ["a", "b", "c"] {
        writeln!(input, "{}", value.repeat(32_000)).unwrap();
    }
    [Case::line(&["-m", "long-lines.txt"]).file(b"long-lines.txt", input.as_bytes())]
});

uutils_test!(test_merge_write_error_does_not_panic, {
    let input: String = (0..100_000).map(|line| format!("{line:06}\n")).collect();
    [Case::line(&["-m", "a.txt", "b.txt"])
        .file(b"a.txt", input.as_bytes())
        .file(b"b.txt", input.as_bytes())
        .dev_full()]
});

uutils_test!(
    test_merge_unique,
    [Case::line(&[
        "-m",
        "--unique",
        "merge_ints_interleaved_1.txt",
        "merge_ints_interleaved_2.txt",
        "merge_ints_interleaved_3.txt",
        "merge_ints_interleaved_3.txt",
        "merge_ints_interleaved_2.txt",
        "merge_ints_interleaved_1.txt"
    ])]
);

uutils_test!(
    test_merge_stable,
    [Case::line(&[
        "-m",
        "--stable",
        "-n",
        "merge_stable_1.txt",
        "merge_stable_2.txt"
    ])]
);

uutils_test!(
    test_merge_reversed,
    [Case::line(&[
        "-m",
        "--reverse",
        "merge_ints_reversed_1.txt",
        "merge_ints_reversed_2.txt",
        "merge_ints_reversed_3.txt"
    ])]
);

uutils_test!(test_pipe, [Case::text(&[], "one\ntwo\nfour")]);

uutils_test!(test_check, {
    let mut cases = Vec::new();
    for diagnose in [
        "-c",
        "--check",
        "--check=diagnose-first",
        "--check=diagnose",
        "--check=d",
    ] {
        cases.push(Case::line(&[
            diagnose,
            "check_fail.txt",
            "--buffer-size=10b",
        ]));
        cases.push(
            Case::line(&[diagnose, MULTIPLE_FILES]).made(MULTIPLE_FILES, MULTIPLE_FILES_ARGS),
        );
    }
    cases
});

uutils_test!(test_check_silent, {
    let mut cases = Vec::new();
    for silent in [
        "-C",
        "--check=silent",
        "--check=quiet",
        "--check=silen",
        "--check=quie",
        "--check=s",
        "--check=q",
    ] {
        cases.push(Case::line(&[silent, "check_fail.txt"]));
        cases.push(Case::line(&[silent, "empty.txt"]));
    }
    cases
});

uutils_test!(test_check_stops_early_without_panicking, {
    let mut input = "c\n".repeat(20_000);
    input.push_str("a\n");
    input.push_str(&"c\n".repeat(20_000));
    [Case::line(&["-c", "--buffer-size=1K", "disorder.txt"])
        .file(b"disorder.txt", input.as_bytes())]
});

uutils_test!(test_check_unique, [Case::text(&["-c", "-u"], "A\nA\n")]);

uutils_test!(test_check_unique_combined, [Case::text(&["-cu"], "A\nA\n")]);

uutils_test!(test_dictionary_and_nonprinting_conflicts, {
    let mut cases = Vec::new();
    for restricted in ["d", "i"] {
        for conflicting in ["n", "h", "g", "M"] {
            cases.push(Case::line(&[&format!("-{restricted}{conflicting}")]));
            cases.push(Case::line(&[
                &format!("-{restricted}"),
                "-k",
                &format!("1,1{conflicting}"),
            ]));
            cases.push(Case::line(&[
                "-k",
                &format!("1{restricted},1{conflicting}"),
            ]));
        }
    }
    cases
});

uutils_test!(
    test_trailing_separator,
    [Case::text(&["-t", "x", "-k", "1,1"], "aax\naaa\n")]
);

uutils_test!(test_nonexistent_file, [Case::line(&["nonexistent.txt"])]);

uutils_test!(
    test_blanks,
    helper("blanks", &["-b", "--ignore-leading-blanks"])
);

uutils_test!(
    sort_multiple,
    [Case::line(&[
        "no_trailing_newline1.txt",
        "no_trailing_newline2.txt"
    ])]
);

uutils_test!(sort_empty_chunk, [Case::text(&["-S", "40b"], "a\na\n")]);

uutils_test!(
    test_compress,
    [Case::line(&[
        "ext_sort.txt",
        "-n",
        "--compress-program",
        "gzip",
        "-S",
        "10"
    ])]
);

uutils_test!(
    test_compress_merge,
    [Case::line(&[
        "--compress-program",
        "gzip",
        "-S",
        "10",
        "--batch-size=2",
        "-m",
        "--unique",
        "merge_ints_interleaved_1.txt",
        "merge_ints_interleaved_2.txt",
        "merge_ints_interleaved_3.txt",
        "merge_ints_interleaved_3.txt",
        "merge_ints_interleaved_2.txt",
        "merge_ints_interleaved_1.txt"
    ])]
);

uutils_test!(
    test_compress_fail,
    [Case::line(&[
        "ext_sort.txt",
        "-n",
        "--compress-program",
        "nonexistent-program",
        "-S",
        "10"
    ])]
);

uutils_test!(
    test_merge_batches,
    [Case::line(&["ext_sort.txt", "-n", "-S", "150b"])]
);

uutils_test!(
    test_batch_size_invalid,
    [
        Case::line(&["--batch-size=0"]),
        Case::line(&["-m", "--batch-size=a"])
    ]
);

uutils_test!(
    test_batch_size_too_large,
    [Case::line(&["--batch-size=18446744073709551616"])]
);

uutils_test!(
    test_merge_batch_size,
    [Case::line(&[
        "--batch-size=2",
        "-m",
        "--unique",
        "merge_ints_interleaved_1.txt",
        "merge_ints_interleaved_2.txt",
        "merge_ints_interleaved_3.txt",
        "merge_ints_interleaved_3.txt",
        "merge_ints_interleaved_2.txt",
        "merge_ints_interleaved_1.txt"
    ])]
);

// The file-descriptor limit that uutils sets with the `rlimit` crate is left out: it is
// the limit of the uutils process, which `ssort` leaves at the value the system gave it.
// The merge of the test runs at the batch of `--batch-size=2` either way.
uutils_test!(
    test_merge_batch_size_with_limit,
    [Case::line(&[
        "--batch-size=2",
        "-m",
        "--unique",
        "merge_ints_interleaved_1.txt",
        "merge_ints_interleaved_2.txt",
        "merge_ints_interleaved_3.txt",
        "merge_ints_interleaved_3.txt",
        "merge_ints_interleaved_2.txt",
        "merge_ints_interleaved_1.txt"
    ])]
);

// The closed pipe is reproduced as a standard output that is gone before the run ends.
// The status that each program ends with is not compared: whether the write that fails
// comes before or after the pipe closes is a race. What is compared is that neither
// program writes words on standard error.
#[test]
fn test_sigpipe_panic() {
    for program in [&ssort(), &uutils()] {
        let folder = folder("test_sigpipe_panic", "closed");
        folder.write(b"ext_sort.txt", &fixture("ext_sort.txt"));
        let mut child = command(program, &["ext_sort.txt"], folder.path())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        drop(child.stdout.take());
        let output = child.wait_with_output().unwrap();
        assert!(
            output.stderr.is_empty(),
            "{program} wrote words after a closed pipe: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

uutils_test!(test_conflict_check_out, {
    let mut cases = Vec::new();
    for check in ["-c=silent", "-c=quiet", "-c=diagnose-first", "-c", "-C"] {
        cases.push(Case::line(&[check, "-o=/dev/null"]));
    }
    cases
});

uutils_test!(
    test_key_takes_one_arg,
    [Case::line(&["-k", "2.3", "keys_open_ended.txt"])]
);

uutils_test!(
    test_verifies_out_file,
    [
        Case::text(&["-o", "nonexistent_dir/nonexistent_file"], ""),
        Case::text(&["-o", "nonexistent_dir/nonexistent_file"], "some input"),
    ]
);

uutils_test!(
    test_verifies_files_after_keys,
    [Case::line(&[
        "-o",
        "nonexistent_dir/nonexistent_file",
        "-k",
        "0",
        "nonexistent_dir/input_file"
    ])]
);

// `/dev/random` of the uutils test is an input of no end, which one program reads before
// the other has looked at its operand. A folder takes its place: it is there to be seen
// and never ends.
uutils_test!(
    test_verifies_input_files,
    [Case::line(&[".", "nonexistent_file"])]
);

uutils_test!(
    test_separator_null,
    [Case::bytes(
        &["-k1,1", "-k3,3", "-t", "\\0"],
        b"z\0a\0b\nz\0b\0a\na\0z\0z\n"
    )]
);

uutils_test!(
    test_output_is_input,
    [Case::line(&["-m", "-u", "-o", "file", "file", "file", "file"]).file(b"file", b"a\nb\nc\n")]
);

uutils_test!(
    test_output_device,
    [Case::text(&["-o", "/dev/null"], "input")]
);

uutils_test!(test_merge_empty_input, [Case::line(&["-m", "empty.txt"])]);

uutils_test!(test_no_error_for_version, [Case::line(&["--version"])]);

uutils_test!(
    test_wrong_args_exit_code,
    [Case::line(&["--misspelled"]).expect(Expect::Status)]
);

// The signal of the uutils test is left out, because the harness of these tests waits for
// each program to end on its own. The input is big enough that both programs write
// temporary files, and the folder `tmp_dir` is left empty by the run that ends well, which
// is what `a_killed_run_leaves_no_temporary_file` checks for a run that does not end well.
uutils_test!(test_tmp_files_deleted_on_sigint, {
    let input: String = (0..100_000).map(|number| format!("{number}\n")).collect();
    [Case::line(&[
        "big_file_to_sort.txt",
        "--buffer-size=1",
        "--temporary-directory=tmp_dir",
    ])
    .file(b"big_file_to_sort.txt", input.as_bytes())]
});

uutils_test!(
    test_same_sort_mode_twice,
    [Case::line(&["-k", "2n,2n", "empty.txt"])]
);

uutils_test!(test_args_override, [Case::text(&["-f", "-f"], "foo")]);

uutils_test!(
    test_k_overflow,
    [Case::text(&["-k", "18446744073709551616"], "2\n1\n")]
);

uutils_test!(test_human_blocks_r_and_q, [Case::text(&["-h"], "1Q\n1R\n")]);

uutils_test!(test_args_check_conflict, [Case::line(&["-c", "-C"])]);

uutils_test!(
    test_failed_write_is_reported,
    [Case::text(&[], "hello").dev_full()]
);

uutils_test!(
    test_multiple_output_files,
    [Case::line(&["-o", "foo", "-o", "bar"])]
);

uutils_test!(
    test_duplicate_output_files_allowed,
    [Case::text(&["-o", "foo", "-o", "foo"], "")]
);

uutils_test!(
    test_output_file_with_leading_dash,
    [
        Case::text(&["--output", "--dash-file"], "banana\napple\ncherry\n"),
        Case::text(&["-o", "--another-dash-file"], "zebra\nxray\nyak\n"),
    ]
);

uutils_test!(
    test_files0_from_extra_arg,
    [Case::line(&["--files0-from", "-", "foo"])]
);

uutils_test!(
    test_files0_from_missing,
    [Case::line(&["--files0-from", "missing_file"])]
);

uutils_test!(
    test_files0_from_minus_in_stdin,
    [Case::text(&["--files0-from", "-"], "-")]
);

uutils_test!(
    test_files0_from_empty,
    [Case::line(&["--files0-from", "file"]).file(b"file", b"")]
);

uutils_test!(
    test_files0_from_non_utf8_name,
    [Case::bytes(&["--files0-from", "-"], b"\xff")]
);

uutils_test!(
    test_files0_read_error,
    [Case::line(&["--files0-from", "."])]
);

uutils_test!(
    test_files0_from_empty_non_regular,
    [Case::line(&["--files0-from", "/dev/null"])]
);

uutils_test!(
    test_files0_from_nul,
    [Case::bytes(&["--files0-from", "-"], b"\0")]
);

uutils_test!(
    test_files0_from_nul2,
    [Case::bytes(&["--files0-from", "-"], b"\0\0")]
);

uutils_test!(
    test_files0_from_1,
    [Case::text(&["--files0-from", "-"], "file").file(b"file", b"a")]
);

uutils_test!(
    test_files0_from_1a,
    [Case::bytes(&["--files0-from", "-"], b"file\0").file(b"file", b"a")]
);

uutils_test!(
    test_files0_from_2,
    [Case::bytes(&["--files0-from", "-"], b"file\0file").file(b"file", b"a")]
);

uutils_test!(
    test_files0_from_2a,
    [Case::bytes(&["--files0-from", "-"], b"file\0file\0").file(b"file", b"a")]
);

uutils_test!(
    test_files0_from_non_utf8,
    [Case::line(&["--files0-from", "list0"])
        .file(b"a\xffb", b"20\n10\n")
        .file(b"list0", b"a\xffb\0")]
);

uutils_test!(
    test_files0_from_zero_length,
    [Case::bytes(&["--files0-from", "-"], b"g\0\0b\0\0")]
);

uutils_test!(
    test_g_float,
    [Case::text(
        &["-g"],
        "0\n-3.3621031431120935063e-4932\n3.3621031431120935063e-4932\n"
    )]
);

uutils_test!(test_g_float_locale_decimal_separator, {
    let mut cases = Vec::new();
    if let Some(locale) = known_locale("LOCALE_FR_UTF8") {
        cases.push(Case::text(&["-g", "--stable"], "1,9\n1,10\n").var("LC_ALL", &locale));
        cases.push(Case::text(&["-g", "--stable"], "1.9\n1.10\n").var("LC_ALL", &locale));
    }
    // Without the locale of uutils, the lines are sorted in the C order, where the
    // comma is no decimal point.
    cases.push(Case::text(&["-g", "--stable"], "1,9\n1,10\n").var("LC_ALL", "C"));
    cases
});

uutils_test!(test_human_numeric_blank_thousands_sep_locale, {
    // The thousands separator that the system reports for the locale of uutils, or a
    // blank, which `sort` of uutils reads as a thousands separator too.
    let (locale, separator) =
        locale_of(&["sv_SE.UTF-8", "sv_SE"]).unwrap_or_else(|| ("C".to_string(), " ".to_string()));
    let line1 = format!("1 1k 1 M 4{separator}003 1M");
    let line2 = format!("2k 2M 2 k 4{separator}002 2");
    let line3 = format!("3M 3 3 G 4{separator}001 3k");
    let input = format!("{line1}\n{line2}\n{line3}\n");
    ["1", "2", "3", "5"]
        .into_iter()
        .map(|key| {
            Case::line(&["-h", "-k", key, "blank-thousands.txt"])
                .file(b"blank-thousands.txt", input.as_bytes())
                .var("LC_ALL", &locale)
        })
        .collect::<Vec<_>>()
});

uutils_test!(
    test_g_misc,
    [Case::text(&["-g"], "1\n100\n90\n'a\n85hello\n")]
);

uutils_test!(
    test_g_arbitrary,
    [Case::text(
        &["-g"],
        "3\n3.000000000000000000000000000000000000000000000000000000000000000004\n\
             0.3000000000000000000000000000000000000000000000000000000000000000002e1\n\
             0.03000000000000000000000000000000000000000000000000000000000000000003e2\n\
             0.003000000000000000000000000000000000000000000000000000000000000000001e3\n\
             10\n10.000000000000004\n1.0000000000000002e1\n0.10000000000000003e2\n\
             0.010000000000000001e3"
    )]
);

uutils_test!(
    test_g_float_hex,
    [Case::text(&["-g"], "0x123\n0x0\n0x2p10\n0x9p-10\n")]
);

uutils_test!(
    test_french_translations,
    [Case::line(&["--invalid-arg"])
        .var("LANG", "fr_FR.UTF-8")
        .var("LC_ALL", "fr_FR.UTF-8")
        .expect(Expect::Status)]
);

uutils_test!(test_argument_suggestion, {
    let mut cases = Vec::new();
    for locale in ["en_US.UTF-8", "fr_FR.UTF-8"] {
        cases.push(
            Case::line(&["--revrse"])
                .var("LANG", locale)
                .var("LC_ALL", locale)
                .expect(Expect::Status),
        );
    }
    cases
});

uutils_test!(test_clap_localization_unknown_argument, {
    let mut cases = Vec::new();
    for locale in ["en_US.UTF-8", "fr_FR.UTF-8"] {
        cases.push(
            Case::line(&["--unknown-option"])
                .var("LANG", locale)
                .var("LC_ALL", locale)
                .expect(Expect::Status),
        );
    }
    cases
});

uutils_test!(test_clap_localization_help_message, {
    let mut cases = Vec::new();
    for locale in ["en_US.UTF-8", "fr_FR.UTF-8"] {
        cases.push(
            Case::line(&["--help"])
                .var("LANG", locale)
                .var("LC_ALL", locale),
        );
    }
    cases
});

uutils_test!(
    test_clap_localization_missing_required_argument,
    [Case::line(&["-k"])
        .var("LC_ALL", "en_US.UTF-8")
        .expect(Expect::Status)]
);

uutils_test!(test_clap_localization_invalid_value, {
    let mut cases = Vec::new();
    for locale in ["en_US.UTF-8", "fr_FR.UTF-8"] {
        cases.push(
            Case::line(&["-k", "invalid"])
                .var("LANG", locale)
                .var("LC_ALL", locale),
        );
    }
    cases
});

uutils_test!(test_help_colors_enabled, {
    let mut cases = Vec::new();
    for locale in ["en_US.UTF-8", "fr_FR.UTF-8"] {
        cases.push(
            Case::line(&["--help"])
                .var("LANG", locale)
                .var("LC_ALL", locale)
                .var("CLICOLOR_FORCE", "1"),
        );
    }
    cases
});

uutils_test!(test_help_colors_disabled, {
    let mut cases = Vec::new();
    for locale in ["en_US.UTF-8", "fr_FR.UTF-8"] {
        cases.push(
            Case::line(&["--help"])
                .var("LANG", locale)
                .var("LC_ALL", locale)
                .var("NO_COLOR", "1"),
        );
    }
    cases
});

uutils_test!(test_error_colors_enabled, {
    let mut cases = Vec::new();
    for locale in ["en_US.UTF-8", "fr_FR.UTF-8"] {
        cases.push(
            Case::line(&["--numerc"])
                .var("LANG", locale)
                .var("LC_ALL", locale)
                .var("CLICOLOR_FORCE", "1")
                .expect(Expect::Status),
        );
    }
    cases
});

uutils_test!(test_error_colors_disabled, {
    let mut cases = Vec::new();
    for locale in ["en_US.UTF-8", "fr_FR.UTF-8"] {
        cases.push(
            Case::line(&["--numerc"])
                .var("LANG", locale)
                .var("LC_ALL", locale)
                .var("NO_COLOR", "1")
                .expect(Expect::Status),
        );
    }
    cases
});

uutils_test!(test_argument_suggestion_colors_enabled, {
    let mut cases = Vec::new();
    for locale in ["en_US.UTF-8", "fr_FR.UTF-8"] {
        cases.push(
            Case::line(&["--revrse"])
                .var("LANG", locale)
                .var("LC_ALL", locale)
                .var("CLICOLOR_FORCE", "1")
                .expect(Expect::Status),
        );
    }
    cases
});

uutils_test!(test_debug_key_annotations, {
    let numbers = "1\n\n44\n33\n2\n";
    let months = "FEB\n\nJAN\n";
    let mut cases = Vec::new();
    for mode in ["n", "h", "g"] {
        cases.push(Case::text(
            &["-s", &format!("-k2{mode}"), "--debug"],
            numbers,
        ));
        cases.push(Case::text(
            &["-s", &format!("-k1.3{mode}"), "--debug"],
            numbers,
        ));
        cases.push(Case::text(
            &["-s", &format!("-k1{mode}"), "--debug"],
            numbers,
        ));
    }
    cases.push(Case::text(
        &["-s", "-k2g", "--debug"],
        &numbered("2\n\n1\n"),
    ));
    cases.push(Case::text(&["-s", "-k1M", "--debug"], months));
    cases.push(Case::text(&["-s", "-k2,2M", "--debug"], months));
    cases.push(Case::text(&["-s", "-k1M", "--debug"], "FEB\nJAZZ\n\nJAN\n"));
    cases.push(Case::text(
        &["-s", "-k2,2M", "--debug"],
        &numbered("FEB\nJAZZ\n\nJAN\n"),
    ));
    cases.push(Case::text(&["-s", "-k1M", "--debug"], "FEB\nJANZ\n\nJAN\n"));
    cases.push(Case::text(
        &["-s", "-k2,2M", "--debug"],
        &numbered("FEB\nJANZ\n\nJAN\n"),
    ));
    cases.push(Case::text(
        &["-s", "-g", "--debug"],
        " 1.2ignore\n 1.1e4ignore\n",
    ));
    cases.push(Case::text(&["-s", "-d", "--debug"], "\tb\n\t\ta\n"));
    cases.push(Case::text(&["-s", "-k2,2", "--debug"], "a\n\n"));
    cases.push(Case::text(&["-s", "-k1", "--debug"], "b\na\n"));
    cases.push(Case::text(
        &["-s", "--debug", "-k1,1h"],
        "-0\n1\n-2\n--Mi-1\n-3\n-0\n",
    ));
    cases.push(Case::text(&["-b", "--debug"], " 1\n1\n"));
    cases.push(Case::text(&["-s", "-b", "--debug"], " 1\n1\n"));
    cases.push(Case::text(&["--debug"], " 1\n1\n"));
    cases.push(Case::text(&["-s", "-k1n", "--debug"], "2,5\n2.4\n"));
    cases.push(Case::text(&["-s", "-k1n", "--debug"], "2.,,3\n2.4\n"));
    cases.push(Case::text(&["-s", "-k1n", "--debug"], "2,,3\n2.4\n"));
    cases.push(Case::bytes(&["-s", "-n", "-z", "--debug"], b"1a\x002b\x00"));
    cases.push(Case::bytes(&["-s", "-k2b,2", "--debug"], b"\0\ta\n"));
    cases.push(Case::text(
        &["-s", "-k2.4b,2.3n", "--debug"],
        "A\tchr10\nB\tchr1\n",
    ));
    cases.push(Case::text(&["-s", "-k1.2b", "--debug"], "1 2\n1 3\n"));
    cases
});

// The probe of uutils asks the `sort` of uutils what its locale says about a decimal
// point; without an answer the test has no expected result and stays empty.
uutils_test!(test_debug_key_annotations_locale, {
    let input = "   1²---++3   1,234  Mi\n";
    // The C run of uutils needs no locale, so it is there on every machine.
    let mut cases = vec![Case::text(&["--debug", "-k2g", "-k1b,1"], input).var("LC_ALL", "C")];
    if let Some(locale) = known_locale("LOCALE_FR_UTF8") {
        let probe = folder("test_debug_key_annotations_locale", "probe");
        let said = command(&uutils(), &["-g", "--debug", "/dev/null"], probe.path())
            .env("LC_NUMERIC", &locale)
            .env("LC_MESSAGES", "C")
            .output()
            .is_ok_and(|output| {
                String::from_utf8_lossy(&output.stderr)
                    .contains("numbers use .*,.* as a decimal point")
            });
        if said {
            cases.push(Case::text(&["--debug", "-k2g", "-k1b,1"], input).var("LC_ALL", &locale));
            cases.push(
                Case::text(
                    &[
                        "--debug", "-k1,1n", "-k1,1g", "-k1,1h", "-k2,2n", "-k2,2g", "-k2,2h",
                        "-k3,3n", "-k3,3g", "-k3,3h",
                    ],
                    "+1234 1234Gi 1,234M\n",
                )
                .var("LC_ALL", &locale),
            );
        }
    }
    cases
});

// The note that names the `-k` definition to write in place of a pair of the old
// `+POS1 [-POS2]` form: its words, the stream it goes to, its place among the other notes,
// and the command lines that call it forth. Every line runs both programs in a folder of
// its own and compares the bytes of both, as the reference writes them.
uutils_test!(
    the_note_of_the_old_key_form_names_the_definition_to_write_in_its_place,
    {
        let input = b"b\na\n";
        let mut cases = Vec::new();
        for line in [
            vec!["+0", "-1"],
            vec!["+1"],
            vec!["+0"],
            vec!["+0.5"],
            vec!["+0n"],
            vec!["+0n", "-1"],
            vec!["+2", "-1"],
            vec!["+1.2", "-2.3"],
            vec!["+0", "-1", "+1", "-2"],
            vec!["+1", "-2", "-k", "3,3", "+4", "-5"],
            vec!["-k", "1,1", "+0", "-1"],
            vec!["+0", "-1", "-k", "1,1"],
            vec!["--key=2,2", "+0", "-1"],
            vec!["+0n", "-k", "1,1"],
            vec!["+0", "-1", "-k", "3,1"],
            vec!["+0", "-"],
            vec!["+0", "-1", "--"],
            vec!["-b", "+0", "-1"],
            vec!["-n", "+0", "-1"],
            vec!["-s", "+0", "-1"],
            vec!["-u", "+0", "-1"],
            vec!["-r", "+0", "-1"],
            vec!["+0", "-1", "-t", "."],
        ] {
            let mut words: Vec<String> = vec![String::from("--debug")];
            words.extend(line.iter().map(|word| (*word).to_string()));
            words.push(String::from("input.txt"));
            cases.push(Case::owned(&words).file(b"input.txt", input));
            cases.push(Case::owned(&words[1..]).file(b"input.txt", input));
        }
        cases.push(
            Case::line(&["--debug", "+0", "-1", "input.txt"])
                .file(b"input.txt", input)
                .var("_POSIX2_VERSION", "200809"),
        );
        // A modern year leaves the old form unread, and both programs end with the words of
        // `clap` for the argument behind the start.
        cases.push(
            Case::line(&["--debug", "+0", "-1", "input.txt"])
                .file(b"input.txt", input)
                .var("_POSIX2_VERSION", "200112")
                .expect(Expect::Status),
        );
        cases
    }
);

uutils_test!(
    test_color_environment_variables,
    [
        Case::line(&["--help"])
            .var("LANG", "en_US.UTF-8")
            .var("CLICOLOR_FORCE", "1"),
        Case::line(&["--help"])
            .var("LANG", "en_US.UTF-8")
            .var("NO_COLOR", "1"),
        Case::line(&["--help"])
            .var("LANG", "en_US.UTF-8")
            .var("NO_COLOR", "1")
            .var("CLICOLOR_FORCE", "1"),
    ]
);

uutils_test!(
    test_start_buffer,
    [Case::line(&["b", "a"])
        .file(b"b", &[b'b'; 8_000])
        .file(b"a", b"aaa")]
);

uutils_test!(
    test_locale_collation_c_locale,
    [Case::text(&[], "é\ne\nE\na\nA\nz\n").var("LC_ALL", "C")]
);

uutils_test!(
    test_locale_collation_utf8,
    [Case::text(&[], "z\né\ne\na\n").var("LC_ALL", "fr_FR.UTF-8")]
);

uutils_test!(
    test_locale_interleaved_en_us_utf8,
    [Case::text(&[], "a\nA\nb\nB\n").var("LC_ALL", "en_US.UTF-8")]
);

uutils_test!(
    test_locale_c_byte_order,
    [Case::text(&[], "a\nA\nb\nB\n").var("LC_ALL", "C")]
);

uutils_test!(
    test_locale_posix_byte_order,
    [Case::text(&[], "a\nA\nb\nB\n").var("LC_ALL", "POSIX")]
);

uutils_test!(
    test_locale_with_ignore_case_flag,
    [Case::text(&["-f"], "a\nA\nb\nB\n").var("LC_ALL", "en_US.UTF-8")]
);

uutils_test!(
    test_locale_complex_utf8_sorting,
    [
        Case::text(&[], "zebra\nApple\napple\nBanana\nbanana\nZebra\n")
            .var("LC_ALL", "en_US.UTF-8")
    ]
);

uutils_test!(
    test_locale_posix_sort_debug_message,
    [Case::text(&["--debug"], "a\nA\nb\nB\n").var("LC_ALL", "C")]
);

uutils_test!(
    test_locale_utf8_sort_debug_message,
    [Case::text(&["--debug"], "a\nA\nb\nB\n").var("LC_ALL", "en_US.UTF-8")]
);

uutils_test!(
    test_failed_to_set_locale_debug_message,
    [Case::text(&["--debug"], "a\nA\nb\nB\n").var("LC_ALL", "not-valid-locale")]
);

uutils_test!(
    test_locale_utf8_with_key_field,
    [Case::text(
        &["-k3"],
        "a b 5433 down data path1 path2 path3 path4 path5\n\
             c d 5435 down data path1 path2 path3 path4 path5\n\
             e f 5436 down data path1 path2 path3 path4 path5\n"
    )
    .var("LANG", "en_US.utf8")]
);

uutils_test!(
    test_consistent_sorting_with_i18n_collate,
    [
        Case::line(&[
            "fix_i18n_collate_inconsistency_1.txt",
            "fix_i18n_collate_inconsistency_2.txt"
        ])
        .var("LC_ALL", "en_US.UTF-8"),
        Case::line(&[
            "fix_i18n_collate_inconsistency_1.txt",
            "fix_i18n_collate_inconsistency_2.txt"
        ])
        .var("LC_ALL", "C"),
    ]
);

uutils_test!(test_sort_locale_punctuation, {
    /// One run of an input: the locale to sort in and the arguments of that run.
    type Runs = &'static [(&'static str, &'static [&'static str])];
    const NO_OPTION: [&str; 0] = [];
    const UNIQUE: [&str; 1] = ["-u"];
    const RUNS: [(&str, Runs); 3] = [
        (
            "file10\nfile-10\n",
            &[("en_US.UTF-8", &NO_OPTION), ("C", &NO_OPTION)],
        ),
        (
            "EU\nE.U\nE-U\n",
            &[
                ("en_US.UTF-8", &UNIQUE),
                ("C", &UNIQUE),
                ("en_US.UTF-8", &["-u", "-k1,1"]),
                ("en_US.UTF-8", &["-s", "-k1,1"]),
            ],
        ),
        (
            "domain.com\n*.domain.com\ndomain.com\n",
            &[("en_US.UTF-8", &UNIQUE), ("C", &UNIQUE)],
        ),
    ];
    let mut cases = Vec::new();
    for (input, runs) in RUNS {
        for (locale, args) in runs {
            cases.push(Case::text(args, input).var("LC_ALL", locale));
        }
    }
    cases
});

/// `known_locale` returns the value that the environment gives for `variable`, when it
/// names a locale to sort in.
fn known_locale(variable: &str) -> Option<String> {
    env::var(variable).ok().filter(|value| value != "none")
}
