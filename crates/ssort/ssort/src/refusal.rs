//! The report of a command line that the option parser refuses.
//!
//! The reference words this report with code of its own: `uucore` 0.10.0 holds one arm per kind
//! of `clap` failure in `src/lib/mods/clap_localization.rs`, and the words of the arms stand in
//! `locales/en-US.ftl` (MIT licence). The arms name the kind of the wrong word, the option the
//! word stands on, and the words that option accepts. `ssort` words the same report with the code
//! below so that no byte of it follows the release of `clap` that the program links, the way no
//! byte of the reference follows the release of `clap` that `uucore` was built against.
//!
//! Three arms read what `clap` renders, because the reference reads what `clap` renders there: the
//! arm for a wrong count of values writes the whole render, the arm for a tip without a suggested
//! argument takes the tip lines out of the render, and the arm for a kind that the reference gives
//! no arm takes the first line out of the render. The bytes of the three arms follow the release
//! of `clap` of the program that writes the report.
//!
//! The usage line of the report starts with the name of the program. The words behind the name of
//! the program are the words of the usage line of the reference. The help screen of `ssort` takes
//! the usage line from the constant `USAGE` of `cli.rs` as well.

use std::error::Error as _;
use std::io::{self, Write};

use clap::error::Error as Refusal;
use clap::error::{ContextKind, ErrorKind};

/// The word before the first line of a refusal.
const ERROR_WORD: &str = "error";

/// The word before a tip of a refusal.
const TIP_WORD: &str = "tip";

/// The word before the usage line of a refusal.
const USAGE_WORD: &str = "Usage";

/// The last line of a refusal, pointing at the help screen.
const HELP_HINT: &str = "For more information, try '--help'.";

/// The heading of the list of words that a refused option accepts.
const POSSIBLE_VALUES: &str = "possible values";

/// The whole report of a word that names no option, where `clap` named no word either.
const NO_NAME: &str = "unexpected argument";

/// The status of a refusal, other than of an option value that no parser reads.
const REFUSED: u8 = 2;

/// The status of a refusal of an option value that no parser reads.
const BAD_VALUE: u8 = 1;

/// `report` writes the refusal of `error` on standard error and returns the status the run ends
/// with. A refusal of a value that no parser reads ends with [`BAD_VALUE`], every other refusal
/// with [`REFUSED`], and a request for the help screen or the version ends with 0 after the screen
/// went to standard output.
#[allow(
    clippy::wildcard_enum_match_arm,
    reason = "`clap` marks the kinds non-exhaustive, so the arm of the kinds with no arm of the \
              reference needs the wildcard beside the kinds named here"
)]
pub(crate) fn report(error: &Refusal) -> u8 {
    match error.kind() {
        ErrorKind::DisplayHelp | ErrorKind::DisplayVersion => {
            let _ = error.print();
            0
        }
        ErrorKind::UnknownArgument => {
            unknown_argument(error);
            REFUSED
        }
        ErrorKind::InvalidValue | ErrorKind::ValueValidation => invalid_value(error),
        ErrorKind::MissingRequiredArgument => {
            missing_required(error);
            REFUSED
        }
        ErrorKind::TooFewValues | ErrorKind::TooManyValues | ErrorKind::WrongNumberOfValues => {
            write(error.render().to_string().as_bytes());
            REFUSED
        }
        // The kinds with no arm of the reference, named so that the reading of each one can be
        // checked against the arms of the reference.
        ErrorKind::InvalidSubcommand
        | ErrorKind::NoEquals
        | ErrorKind::ArgumentConflict
        | ErrorKind::MissingSubcommand
        | ErrorKind::InvalidUtf8
        | ErrorKind::DisplayHelpOnMissingArgumentOrSubcommand
        | ErrorKind::Io
        | ErrorKind::Format
        | _ => {
            generic(error);
            REFUSED
        }
    }
}

/// `unknown_argument` writes the refusal of a word that names no option: the word, a tip about a
/// similar word, the usage line, and the help hint.
fn unknown_argument(error: &Refusal) {
    let Some(argument) = error.get(ContextKind::InvalidArg) else {
        write_line(&format!("{ERROR_WORD}: {NO_NAME}"));
        return;
    };
    let argument = argument.to_string();
    let mut report = format!(
        "{ERROR_WORD}: unexpected argument '{}' found\n\n",
        named(&argument)
    );
    match error.get(ContextKind::SuggestedArg) {
        Some(suggestion) => {
            let suggestion = named(&similar_argument(&argument, &suggestion.to_string()));
            report.push_str(&format!(
                "{TIP_WORD}: a similar argument exists: '{suggestion}'\n\n"
            ));
        }
        None => tips(error, &mut report),
    }
    report.push_str(&format!(
        "{USAGE_WORD}: {}\n\n{HELP_HINT}\n",
        crate::cli::USAGE
    ));
    write(report.as_bytes());
}

/// `similar_argument` returns the argument that the reference names in a tip about a similar
/// argument, for the refused word `argument` and the argument `clap_argument` that `clap` names.
///
/// `clap` scores the long names in the order in which `ssort` defines the options, and that order
/// also orders the help screen of `ssort`. The reference defines the options in another order. Where
/// two names score alike, the name that stands last in the definitions wins, so `similar_argument`
/// scores the refused word over the order of the reference. `clap` scores the refused word without
/// the two leading dashes and without a value behind an `=`, and `argument` holds the word in that
/// form. Where no name of [`LONG_NAMES`] reaches [`SIMILAR_LOW`], `clap` reached no name either, and
/// `similar_argument` returns `clap_argument` unchanged.
fn similar_argument(argument: &str, clap_argument: &str) -> String {
    match argument.strip_prefix("--").and_then(similar_name) {
        Some(name) => format!("--{name}"),
        None => clap_argument.to_owned(),
    }
}

/// The long names of the reference, in the order in which `uu_app` of `uu_sort` 0.10.0 defines the
/// options: the two names of the screens first, then the word of an order, the six flags of an
/// order, and the rest. The order decides which name a tip about a similar argument names, because
/// the name that stands last in the definitions of a program wins a tie of equal scores.
const LONG_NAMES: &[&str] = &[
    "help",
    "version",
    "sort",
    "human-numeric-sort",
    "month-sort",
    "numeric-sort",
    "general-numeric-sort",
    "version-sort",
    "random-sort",
    "random-source",
    "dictionary-order",
    "merge",
    "check",
    "check-silent",
    "ignore-case",
    "ignore-nonprinting",
    "ignore-leading-blanks",
    "output",
    "reverse",
    "stable",
    "unique",
    "key",
    "field-separator",
    "zero-terminated",
    "parallel",
    "buffer-size",
    "temporary-directory",
    "compress-program",
    "batch-size",
    "files0-from",
    "debug",
];

/// The score above which a long name counts as similar to a wrong word, which is the count that
/// `clap` holds in `did_you_mean`.
const SIMILAR_LOW: f64 = 0.7;

/// `similar_name` returns the long name of [`LONG_NAMES`] that is similar to the wrong word `word`.
fn similar_name(word: &str) -> Option<&'static str> {
    similar_in(LONG_NAMES, word)
}

/// `similar_in` returns the name of `names` that scores best against the wrong word `word`, or None
/// where no name scores above [`SIMILAR_LOW`]. Where several names score alike, the name that stands
/// last in `names` wins, because `clap` puts a name of an equal score behind the names already in
/// the list of `clap` and reads the suggestion from the end of the list.
fn similar_in<'a>(names: &[&'a str], word: &str) -> Option<&'a str> {
    let letters: Vec<char> = word.chars().collect();
    let mut best: Option<(f64, &'a str)> = None;
    for name in names {
        let score = jaro(&letters, name);
        if score > SIMILAR_LOW && best.is_none_or(|(top, _)| score >= top) {
            best = Some((score, name));
        }
    }
    best.map(|(_, name)| name)
}

/// `jaro` returns the Jaro similarity of the letters of `word` and of the letters of `name`, which
/// is the score that `clap` gives a wrong word against a long name.
///
/// A letter of `word` and a letter of `name` count as one match when both letters are equal, when
/// the two places differ by less than half the length of the longer word, rounded down, and when
/// no other match took either letter. A transposition is a pair of matched letters that stand in
/// the opposite order in the two words, and the count of transpositions is half the count of
/// matched places that hold different letters. The score is the mean of three parts: the count of
/// matches over the length of `word`, the count of matches over the length of `name`, and one
/// minus the count of transpositions over the count of matches.
fn jaro(word: &[char], name: &str) -> f64 {
    let name: Vec<char> = name.chars().collect();
    let (word_len, name_len) = (word.len(), name.len());
    if word_len == 0 && name_len == 0 {
        return 1.0;
    }
    if word_len == 0 || name_len == 0 {
        return 0.0;
    }
    let reach = (word_len.max(name_len) / 2).saturating_sub(1);
    let mut word_matched = vec![false; word_len];
    let mut name_matched = vec![false; name_len];
    let mut matches = 0_usize;
    for (place, letter) in word.iter().enumerate() {
        let first = place.saturating_sub(reach);
        let last = (place + reach + 1).min(name_len);
        for candidate in first..last {
            if *letter == name[candidate] && !name_matched[candidate] {
                word_matched[place] = true;
                name_matched[candidate] = true;
                matches += 1;
                break;
            }
        }
    }
    if matches == 0 {
        return 0.0;
    }
    let mut transpositions = 0_usize;
    let mut next = 0_usize;
    for (place, matched) in word_matched.iter().enumerate() {
        if !matched {
            continue;
        }
        while next < name_len {
            let candidate = next;
            next += 1;
            if !name_matched[candidate] {
                continue;
            }
            if name[candidate] != word[place] {
                transpositions += 1;
            }
            break;
        }
    }
    let transpositions = transpositions / 2;
    ((matches as f64 / word_len as f64)
        + (matches as f64 / name_len as f64)
        + ((matches - transpositions) as f64 / matches as f64))
        / 3.0
}

/// `tips` writes the tip lines of the render of `error`, which is what the reference does where
/// `clap` suggested no similar argument. A tip about a similar argument never comes from here: the
/// arm of a suggested argument words that tip on its own, without the two blanks of an indent.
fn tips(error: &Refusal, report: &mut String) {
    for line in error.render().to_string().lines() {
        let trimmed = line.trim_start();
        if !trimmed.starts_with("tip:") || trimmed.contains("similar argument") {
            continue;
        }
        let colon = trimmed.find(':').unwrap_or_default();
        report.push_str(&format!("  {TIP_WORD}{}\n\n", &trimmed[colon..]));
    }
}

/// `invalid_value` writes the refusal of a value that the parser of an option refuses, or the
/// absence of a word behind an option that asks for one, and returns the status of the run.
fn invalid_value(error: &Refusal) -> u8 {
    let argument = error.get(ContextKind::InvalidArg);
    let value = error.get(ContextKind::InvalidValue);
    if let (Some(argument), Some(value)) = (argument, value) {
        let option = named(&argument.to_string());
        let words = value.to_string();
        let mut report = match words.is_empty() {
            true => {
                format!("{ERROR_WORD}: a value is required for '{option}' but none was supplied\n")
            }
            false => match error.source() {
                Some(source) if error.kind() == ErrorKind::ValueValidation => format!(
                    "{ERROR_WORD}: invalid value '{}' for '{option}': {source}\n",
                    named(&words)
                ),
                _ => format!(
                    "{ERROR_WORD}: invalid value '{}' for '{option}'\n",
                    named(&words)
                ),
            },
        };
        if error.kind() == ErrorKind::InvalidValue
            && let Some(list) = error.get(ContextKind::ValidValue)
        {
            let list = list.to_string();
            if !list.is_empty() {
                report.push_str(&format!("\n  [{POSSIBLE_VALUES}: {list}]\n"));
            }
        }
        report.push_str(&format!("\n{HELP_HINT}\n"));
        write(report.as_bytes());
    } else {
        write_line(&format!("{ERROR_WORD}: {}", error.render()));
    }
    if error.kind() == ErrorKind::InvalidValue {
        BAD_VALUE
    } else {
        REFUSED
    }
}

/// `missing_required` writes the refusal of an option that the command line left out: the first
/// line, the words of every option that was asked for, an empty line, and the usage lines behind
/// the word `Usage`. The options of `ssort` are all optional, so no command line reaches here.
fn missing_required(error: &Refusal) {
    let rendered = error.render().to_string();
    let lines: Vec<&str> = rendered.lines().collect();
    let asked = format!("{ERROR_WORD}: the following required arguments were not provided:");
    let followed = lines.first().is_some_and(|first| **first == asked);
    if !followed {
        write(error.render().to_string().as_bytes());
        return;
    }
    let mut report = format!("{asked}\n");
    for line in lines.iter().skip(1) {
        if line.starts_with("  ") {
            report.push_str(&format!("{line}\n"));
        } else if line.starts_with("Usage:") || line.starts_with("For more information") {
            break;
        }
    }
    report.push('\n');
    for line in lines.iter().skip_while(|line| !line.starts_with("Usage:")) {
        match line.starts_with(HELP_HINT) {
            true => report.push_str(&format!("{HELP_HINT}\n")),
            false => report.push_str(&format!("{line}\n")),
        }
    }
    write(report.as_bytes());
}

/// `generic` writes the first line of the render of `error` behind the word of a refusal, and the
/// help hint behind an empty line. The reference words an arm of `clap` that has no arm of its own
/// that way.
fn generic(error: &Refusal) {
    let rendered = error.render().to_string();
    match rendered.lines().next() {
        Some(line) => match line.find(':') {
            Some(colon) => {
                write_line(&format!("{ERROR_WORD}{}", &line[colon..]));
                write(format!("\n{HELP_HINT}\n").as_bytes());
            }
            None => write_line(line),
        },
        None => write(error.render().to_string().as_bytes()),
    }
}

/// `named` returns `word` as the reference writes it inside a refusal: a word that reads as a
/// number from end to end stands as the number nearest to it that an address holds, because the
/// reference hands every word of a refusal to its message formatter, and that formatter reads a
/// number out of the word and writes the number back. A word of digits behind an optional sign is
/// read as a whole number first, which knows no negative zero, so `-0` stands as `0` and `-0.0`
/// keeps its sign. Any other word keeps its bytes.
fn named(word: &str) -> String {
    let number = match word.parse::<i64>() {
        Ok(whole) => whole as f64,
        Err(_) => match word.parse::<f64>() {
            Ok(number) => number,
            Err(_) => return word.to_string(),
        },
    };
    format!("{number}")
}

/// `write_line` writes `words` and the newline after them on standard error.
fn write_line(words: &str) {
    write(format!("{words}\n").as_bytes());
}

/// `write` puts `bytes` on standard error. A run that writes nothing anywhere has nowhere to put
/// the report, and the status of the run already says that the command line was refused.
fn write(bytes: &[u8]) {
    let mut error = io::stderr();
    let _ = error.write_all(bytes);
    let _ = error.flush();
}

#[cfg(test)]
mod tests {
    use super::{LONG_NAMES, named, similar_in};
    use clap::error::{ContextKind, ErrorKind};
    use clap::{Arg, ArgAction, Command, CommandFactory};

    /// `tip_from` returns what the parser of `command` answers to the wrong word `word`. The
    /// answer is `None` where the parser took the word as a name of an option, or refused the word
    /// as something other than an unknown argument. Otherwise the answer is the argument of the tip
    /// about a similar argument, or `Some(None)` where the parser named no argument.
    fn tip_from(command: Command, word: &str) -> Option<Option<String>> {
        match command.try_get_matches_from(["sort", &format!("--{word}")]) {
            Err(error) if error.kind() == ErrorKind::UnknownArgument => Some(
                error
                    .get(ContextKind::SuggestedArg)
                    .map(ToString::to_string),
            ),
            _ => None,
        }
    }

    /// `clap_tip` returns what `clap` answers to the wrong word `word` when the long names of
    /// `names` stand in that order, over flags that take no word.
    fn clap_tip(names: &[&'static str], word: &str) -> Option<Option<String>> {
        let mut command = Command::new("sort")
            .disable_help_flag(true)
            .disable_version_flag(true);
        for name in names {
            command = command.arg(Arg::new(*name).long(*name).action(ArgAction::SetTrue));
        }
        tip_from(command, word)
    }

    /// `probe_words` returns the wrong words to score: every start of one and of two letters over
    /// the letters `a` to `z` and the dash, every start of every long name of the reference, every
    /// long name with one letter taken out, with one letter doubled, and with one letter changed
    /// to the first letter of the alphabet that the name does not hold there.
    fn probe_words() -> Vec<String> {
        let mut words: Vec<String> = Vec::new();
        let mut letters: Vec<char> = ('a'..='z').collect();
        letters.push('-');
        for &first in &letters {
            words.push(first.to_string());
            for &second in &letters {
                words.push(format!("{first}{second}"));
            }
        }
        for name in LONG_NAMES {
            let letters: Vec<char> = name.chars().collect();
            for end in 1..=letters.len() {
                words.push(letters[..end].iter().collect());
            }
            for at in 0..letters.len() {
                // One letter taken out.
                words.push(
                    letters
                        .iter()
                        .enumerate()
                        .filter(|(each, _)| *each != at)
                        .map(|(_, letter)| *letter)
                        .collect(),
                );
                // One letter doubled.
                let mut doubled = letters.clone();
                doubled.insert(at, letters[at]);
                words.push(doubled.into_iter().collect());
                // One letter changed.
                let other = first_other_letter(letters[at]);
                words.push(
                    letters
                        .iter()
                        .enumerate()
                        .map(|(each, letter)| if each == at { other } else { *letter })
                        .collect(),
                );
            }
        }
        words.sort();
        words.dedup();
        words
    }

    /// `first_other_letter` returns the first letter of the alphabet that stands not at `letter`.
    fn first_other_letter(letter: char) -> char {
        ('a'..='z').find(|&other| other != letter).unwrap_or('a')
    }

    /// `held_names` returns the long names of `ssort` in the order of the fields of `Cli`, which
    /// also orders the help screen.
    fn held_names() -> Vec<String> {
        crate::cli::Cli::command()
            .get_arguments()
            .filter_map(|argument| argument.get_long().map(str::to_string))
            .collect()
    }

    #[test]
    fn the_score_over_the_names_of_the_reference_is_the_score_clap_keeps() {
        let names: Vec<&str> = LONG_NAMES.to_vec();
        let mut compared = 0;
        for word in probe_words() {
            let Some(suggested) = clap_tip(&names, &word) else {
                continue;
            };
            compared += 1;
            let scored = similar_in(&names, &word).map(|name| format!("--{name}"));
            assert_eq!(
                scored.as_deref(),
                suggested.as_deref(),
                "the tip of the wrong word {word:?} over the names of the reference"
            );
        }
        assert!(compared > 1_000, "only {compared} words were compared");
    }

    #[test]
    fn the_score_over_the_names_of_ssort_is_the_score_clap_keeps_for_the_order_of_the_fields() {
        let order = held_names();
        let names: Vec<&str> = order.iter().map(String::as_str).collect();
        assert_eq!(
            names.len(),
            LONG_NAMES.len(),
            "`ssort` holds the same long names as the reference"
        );
        let mut compared = 0;
        for word in probe_words() {
            let suggested = tip_from(crate::cli::Cli::command(), &word);
            let Some(suggested) = suggested else {
                continue;
            };
            compared += 1;
            let scored = similar_in(&names, &word).map(|name| format!("--{name}"));
            assert_eq!(
                scored.as_deref(),
                suggested.as_deref(),
                "the tip of the wrong word {word:?} over the names of `ssort`"
            );
        }
        assert!(compared > 1_000, "only {compared} words were compared");
    }

    #[test]
    fn the_order_of_the_definitions_decides_the_name_of_a_tip() {
        // `reverse` and `version` score alike against a word of one letter, and the two orders
        // stand the two names apart: the reference defines `version` before `reverse`, and the
        // fields of `Cli` define `version` behind every other name.
        let word = "r";
        let order = held_names();
        let held: Vec<&str> = order.iter().map(String::as_str).collect();
        assert_eq!(similar_in(LONG_NAMES, word), Some("reverse"));
        assert_eq!(similar_in(&held, word), Some("version"));
    }

    #[test]
    fn a_word_that_is_a_number_stands_as_the_number_it_reads_as() {
        for (word, number) in [
            ("1234567", "1234567"),
            ("007", "7"),
            ("-0", "0"),
            ("+5", "5"),
            ("1.50", "1.5"),
            ("1e3", "1000"),
            ("1e-3", "0.001"),
            ("-0.0", "-0"),
            ("0", "0"),
            ("1e400", "inf"),
            ("nan", "NaN"),
        ] {
            assert_eq!(named(word), number, "{word}");
        }
    }

    #[test]
    fn a_word_that_is_no_number_keeps_its_bytes() {
        for word in [
            "",
            " ",
            "0x10",
            "1_000",
            "-y",
            "--nope",
            "--sort <sort>",
            "1e",
            ".",
        ] {
            assert_eq!(named(word), word, "{word:?}");
        }
    }
}
