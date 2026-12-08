//! The command line of `ssort`: the options of the `sort` of uutils (design decision
//! D30).
//!
//! `-h` and `-V` name orders, so help and version have their long forms only. The
//! help texts are written for this program. The definitions of `--check`,
//! `--check-silent`, `--output`, `--field-separator` and `--parallel` follow
//! `uu_app` of `uu_sort` 0.10.0 (`src/sort.rs`, commit 28b6856d, MIT licence).

use std::ffi::{OsStr, OsString};

use clap::builder::{PossibleValue, PossibleValuesParser, TypedValueParser};
use clap::error::{ContextKind, ContextValue, ErrorKind};
use clap::{Arg, ArgAction, Command, Parser};
use sortnet_textorder::fields::{
    ModeFlags, Order, incompatible_message, ordering_incompatible, parse_separator,
};

/// The help heading of the options that say how two lines compare.
const ORDERING: &str = "Ordering options";

/// `words` returns a parser that takes each of `words` and every start of it. The
/// words of one option differ in their first letter.
fn words(words: &'static [&'static str]) -> PossibleValuesParser {
    PossibleValuesParser::new(
        words
            .iter()
            .map(|&word| PossibleValue::new(word).aliases((1..word.len()).map(|end| &word[..end]))),
    )
}

/// The count of the sorts that run at once, which the word of no byte does not give.
///
/// The count is read out of the word behind `--parallel`. A word of no byte holds no count, and
/// the parser of a number has one thing to say about that: it holds no digit. The reference says
/// what a run says of an option that stands without any word at all, that a value was asked for
/// and none was supplied, and this parser answers the same way. Every other word is read by the
/// parser of a count of an address, with the same range of its own.
///
/// The two answers of the reference fall apart on the status alone: an option standing without a
/// word ends the run with 1, and a word of no byte with 2, which is the status of a word that is
/// no count. [`no_word_for_a_count`] tells the two apart for `main`, the mark of the second
/// standing in the words of the refusal without being one of the words a run shows.
#[derive(Clone, Debug)]
struct ThreadCount;

/// The mark of a refusal of a word of no byte behind the option that asks for a count.
const NO_WORD_FOR_A_COUNT: &str = "no word for a count";

/// `no_word_for_a_count` answers whether `error` is the refusal of a word of no byte behind the
/// option that asks for a count, which ends the run with the status of `main` for a word that is
/// no count rather than with the status for an option that stands without a word.
pub(crate) fn no_word_for_a_count(error: &clap::Error) -> bool {
    matches!(
        error.get(ContextKind::Custom),
        Some(ContextValue::String(word)) if word == NO_WORD_FOR_A_COUNT
    )
}

impl TypedValueParser for ThreadCount {
    type Value = u64;

    fn parse_ref(
        &self,
        command: &Command,
        argument: Option<&Arg>,
        value: &OsStr,
    ) -> Result<u64, clap::Error> {
        if value.is_empty() {
            let mut words = clap::Error::new(ErrorKind::InvalidValue).with_cmd(command);
            words.insert(
                ContextKind::InvalidValue,
                ContextValue::String(String::new()),
            );
            words.insert(
                ContextKind::Custom,
                ContextValue::String(NO_WORD_FOR_A_COUNT.to_string()),
            );
            if let Some(argument) = argument {
                words.insert(
                    ContextKind::InvalidArg,
                    ContextValue::String(argument.to_string()),
                );
            }
            return Err(words);
        }
        clap::value_parser!(u64)
            .range(1..)
            .parse_ref(command, argument, value)
    }
}

/// Write the sorted concatenation of all FILEs to standard output
///
/// With no FILE, or when FILE is -, read standard input.
#[derive(Parser, Debug)]
#[command(
    name = "ssort",
    version,
    styles = sortnet_cli::styles(),
    disable_help_flag = true,
    disable_version_flag = true,
    infer_long_args = true,
    args_override_self = true,
    override_usage = "ssort [OPTION]... [FILE]...\n       ssort [OPTION]... --files0-from=F"
)]
pub(crate) struct Cli {
    /// Skip the blanks at the start of a key
    #[arg(short = 'b', long, help_heading = ORDERING)]
    pub(crate) ignore_leading_blanks: bool,
    /// Compare blanks, letters and digits only
    #[arg(short = 'd', long, help_heading = ORDERING)]
    pub(crate) dictionary_order: bool,
    /// Compare lower case letters as upper case letters
    #[arg(short = 'f', long, help_heading = ORDERING)]
    pub(crate) ignore_case: bool,
    /// Compare numbers, with signs, decimals and exponents
    #[arg(short = 'g', long, help_heading = ORDERING)]
    pub(crate) general_numeric_sort: bool,
    /// Compare printable characters only
    #[arg(short = 'i', long, help_heading = ORDERING)]
    pub(crate) ignore_nonprinting: bool,
    /// Compare month names: unknown < JAN < ... < DEC
    #[arg(short = 'M', long, help_heading = ORDERING)]
    pub(crate) month_sort: bool,
    /// Compare sizes with a suffix, such as 2K and 1G
    #[arg(short = 'h', long, help_heading = ORDERING)]
    pub(crate) human_numeric_sort: bool,
    /// Compare whole and decimal numbers
    #[arg(short = 'n', long, help_heading = ORDERING)]
    pub(crate) numeric_sort: bool,
    /// Shuffle the lines, with equal keys together
    #[arg(short = 'R', long, help_heading = ORDERING)]
    pub(crate) random_sort: bool,
    /// Take the random bytes of -R from FILE
    #[arg(long, value_name = "FILE", help_heading = ORDERING)]
    pub(crate) random_source: Option<OsString>,
    /// Write the result in reverse order
    #[arg(short = 'r', long, help_heading = ORDERING)]
    pub(crate) reverse: bool,
    /// Name the order by a word
    #[arg(
        long,
        help_heading = ORDERING,
        value_name = "sort",
        value_parser = words(&["general-numeric", "human-numeric", "month", "numeric", "version", "random"])
    )]
    pub(crate) sort: Option<String>,
    /// Compare version numbers inside text
    #[arg(short = 'V', long, help_heading = ORDERING)]
    pub(crate) version_sort: bool,

    /// Merge at most NMERGE files at once
    #[arg(long, value_name = "N_MERGE")]
    pub(crate) batch_size: Option<String>,
    /// Check that the input is sorted. Report the first line out of order, or
    /// nothing with `quiet` or `silent`
    #[arg(
        short = 'c',
        long,
        require_equals = true,
        num_args = 0..,
        action = ArgAction::Set,
        value_name = "check",
        value_parser = words(&["silent", "quiet", "diagnose-first"])
    )]
    pub(crate) check: Option<Vec<String>>,
    /// Check that the input is sorted, and report nothing
    #[arg(short = 'C', long)]
    pub(crate) check_silent: bool,
    /// Compress temporary files with PROG, and read them with PROG -d
    #[arg(long, value_name = "PROG")]
    pub(crate) compress_program: Option<String>,
    /// Mark the part of each line that is compared
    #[arg(long)]
    pub(crate) debug: bool,
    /// Read the file names, each ended by a zero byte, from F
    #[arg(long, value_name = "NUL_FILE")]
    pub(crate) files0_from: Option<OsString>,
    /// Compare a part of the line: F[.C][OPTS][,F[.C][OPTS]]
    #[arg(short = 'k', long = "key", value_name = "key", action = ArgAction::Append, num_args = 1)]
    pub(crate) keys: Vec<String>,
    /// Merge files that are sorted already
    #[arg(short = 'm', long)]
    pub(crate) merge: bool,
    /// Write the result to FILE
    #[arg(
        short = 'o',
        long = "output",
        value_name = "FILENAME",
        num_args = 1,
        allow_hyphen_values = true,
        action = ArgAction::Append
    )]
    pub(crate) outputs: Vec<OsString>,
    /// Keep the input order of lines with equal keys
    #[arg(short = 's', long)]
    pub(crate) stable: bool,
    /// The memory one part of the input is sorted in; without it the inputs and the
    /// memory of the machine name the size
    #[arg(short = 'S', long, value_name = "SIZE")]
    pub(crate) buffer_size: Option<String>,
    /// The character between two fields
    #[arg(short = 't', long, value_name = "field-separator")]
    pub(crate) field_separator: Option<OsString>,
    /// A folder for temporary files
    #[arg(short = 'T', long = "temporary-directory", value_name = "DIR", action = ArgAction::Append)]
    pub(crate) temporary_directories: Vec<OsString>,
    /// The count of sorts that run at once
    #[arg(long, value_name = "NUM_THREADS", value_parser = ThreadCount)]
    pub(crate) parallel: Option<u64>,
    /// Write only the first of lines with equal keys
    #[arg(short = 'u', long)]
    pub(crate) unique: bool,
    /// Lines end with a zero byte, not with a newline
    #[arg(short = 'z', long)]
    pub(crate) zero_terminated: bool,
    /// Print this help
    #[arg(long, action = ArgAction::Help)]
    help: Option<bool>,
    /// Print the version
    #[arg(long, action = ArgAction::Version)]
    version: Option<bool>,
    /// The files to sort
    #[arg(value_name = "FILE")]
    pub(crate) files: Vec<OsString>,
}

impl Cli {
    /// `modes` returns the orders by a value that the line asks for, the letters of the
    /// whole command and the word of `--sort` behind them.
    pub(crate) fn modes(&self) -> ModeFlags {
        // Any start of a word names it, and the words differ in their first letter.
        let word = self.sort.as_deref().and_then(|word| word.chars().next());
        ModeFlags {
            general_numeric: self.general_numeric_sort || word == Some('g'),
            human_numeric: self.human_numeric_sort || word == Some('h'),
            month: self.month_sort || word == Some('m'),
            numeric: self.numeric_sort || word == Some('n'),
            version: self.version_sort || word == Some('v'),
            random: self.random_sort || word == Some('r'),
        }
    }

    /// `order` returns the order of the whole command, which a key without an option letter
    /// of its own takes over. The first order of the list of [`ModeFlags::to_order`] wins,
    /// as in the reference.
    pub(crate) fn order(&self) -> Order {
        self.modes().to_order()
    }

    /// `terminator` returns the byte that ends a line: the zero byte with `-z`, the newline
    /// without it.
    pub(crate) fn terminator(&self) -> u8 {
        if self.zero_terminated { 0 } else { b'\n' }
    }

    /// `separator_byte` returns the byte that `-t` names, or None for the blank splitting of
    /// no `-t`. `separator_problem` has to say nothing wrong with the argument first.
    pub(crate) fn separator_byte(&self) -> Option<u8> {
        self.field_separator
            .as_deref()
            .and_then(|argument| parse_separator(argument.as_encoded_bytes()).ok())
    }

    /// `separator_problem` returns the words the reference has for the argument of `-t`, or
    /// None when the argument is one byte of text. The two characters `\0` name the zero
    /// byte, as the reference reads them.
    pub(crate) fn separator_problem(&self) -> Option<String> {
        self.field_separator.as_deref().and_then(|argument| {
            parse_separator(argument.as_encoded_bytes())
                .err()
                .map(|error| error.message().to_string())
        })
    }

    /// `incompatible` returns the message uutils has for ordering options that exclude
    /// each other, or None when the options of the whole command stand together. It
    /// follows `ordering_incompatible` of uutils, which leaves a line with `-k` to the
    /// checks of the keys.
    pub(crate) fn incompatible(&self) -> Option<String> {
        let modes = self.modes();
        if self.keys.is_empty()
            && ordering_incompatible(&modes, self.dictionary_order, self.ignore_nonprinting)
        {
            return Some(incompatible_message(
                &modes,
                self.dictionary_order,
                self.ignore_case,
                self.ignore_nonprinting,
            ));
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;
    use clap::error::ErrorKind;

    #[test]
    fn the_command_line_is_consistent() {
        Cli::command().debug_assert();
    }

    #[test]
    fn short_letters_mean_what_they_mean_in_uutils_sort() {
        let line = Cli::try_parse_from(["sort", "-hV", "a", "-r", "--rev", "-r"]).unwrap();
        assert!(line.human_numeric_sort && line.version_sort && line.reverse);
        assert_eq!(line.files, [OsString::from("a")]);
    }

    #[test]
    fn the_last_check_option_counts() {
        let check = |line: &[&str]| Cli::try_parse_from(line).unwrap().check;
        let word = |word: &str| Some(vec![word.to_string()]);
        assert_eq!(check(&["sort"]), None);
        assert_eq!(check(&["sort", "-c", "a"]), Some(vec![]));
        assert_eq!(check(&["sort", "-c", "--check=q"]), word("q"));
        assert_eq!(check(&["sort", "--check=quiet", "-c"]), Some(vec![]));
    }

    #[test]
    fn a_missing_or_unknown_value_is_an_invalid_value() {
        let kind = |option| Cli::try_parse_from(["sort", option]).unwrap_err().kind();
        for option in [
            "-o",
            "-t",
            "-k",
            "--sort",
            "--sort=bad",
            "--check=bad",
            "--check=",
            "--parallel",
        ] {
            assert_eq!(kind(option), ErrorKind::InvalidValue, "{option}");
        }
        for option in [
            "--nope",
            "-y",
            "--reverse=x",
            "--parallel=0",
            "--parallel=x",
        ] {
            assert_ne!(kind(option), ErrorKind::InvalidValue, "{option}");
        }
    }
}
