//! The command line the benchmark programs share: the `--filter` pattern that picks
//! the rows a run times, the `--repetitions` count, the `--seed` value of the random
//! input, and the words a run prints when the line does not parse. Every program of
//! this crate includes this module beside its own, and adds the options it has of its
//! own.
//!
//! `--filter` takes the value that [`Filter`] of `sortnet_cli` reads, so the pattern
//! means the same thing in every program of the project.
//!
//! `--seed` takes the seed of the random input, as a decimal number or a hexadecimal
//! one that starts with `0x`. A run without the option draws from `SEED`, so two runs of
//! one command draw the same input (`docs/design-rules.md` rules 12 and 13).

use std::process::ExitCode;

use sortnet_cli::Filter;
use sortnet_testkit::timing::{SEED, seed_of};

/// The settings every benchmark program reads from the command line.
#[derive(Debug)]
pub(crate) struct Args {
    /// The rows whose name the pattern matches are timed. `None` times every row.
    pub(crate) filter: Option<Filter>,
    /// How many independent repetitions of a row the timing takes.
    pub(crate) repetitions: usize,
    /// The seed the run draws its random input from.
    pub(crate) seed: u64,
}

impl Args {
    /// `parse` reads `--filter`, `--repetitions` and `--seed` from `args`, the command
    /// line words after the program name. A line that names none of them leaves
    /// `repetitions` repetitions of every row, a run that times every row, and the
    /// seed every run starts from. Each option takes a value, so a word that names an
    /// option with nothing after it is an unknown argument. A program with options of
    /// its own reads the line through [`Args::parse_with`], so this one is unused in
    /// that binary.
    #[allow(dead_code, reason = "a program of its own parses its whole line")]
    pub(crate) fn parse(
        args: impl Iterator<Item = String>,
        repetitions: usize,
    ) -> Result<Args, String> {
        Args::parse_with(args, repetitions, &mut |_, _| None)
    }

    /// `parse_with` is [`Args::parse`] for a program with options of its own. `extra`
    /// receives each word that the shared loop does not name, together with the word
    /// after it (`None` at the end of the line). It answers `None` for a word that
    /// names no option of that program, `Some(Err(..))` for a value that option cannot
    /// read, and `Some(Ok(()))` once it has taken the word. The loop always takes the
    /// word after the one it reads, so an option that has no value has to come last in
    /// the line.
    pub(crate) fn parse_with(
        args: impl Iterator<Item = String>,
        repetitions: usize,
        extra: &mut impl FnMut(&str, Option<String>) -> Option<Result<(), String>>,
    ) -> Result<Args, String> {
        let mut settings = Args {
            filter: None,
            repetitions,
            seed: SEED,
        };
        let mut args = args;
        while let Some(arg) = args.next() {
            let value = args.next();
            match (arg.as_str(), value) {
                ("--filter", Some(text)) => settings.filter = Some(Filter::new(&text)?),
                ("--repetitions", Some(text)) => match text.parse() {
                    Ok(count) if count > 0 => settings.repetitions = count,
                    _ => {
                        return Err(format!("--repetitions takes a positive number, not {text}"));
                    }
                },
                ("--seed", Some(text)) => settings.seed = seed_of("--seed", &text)?,
                (other, value) => match extra(other, value) {
                    None => return Err(format!("unknown argument {other}")),
                    Some(Err(problem)) => return Err(problem),
                    Some(Ok(())) => {}
                },
            }
        }
        Ok(settings)
    }

    /// `selects` tells whether the row `name` is timed in this run.
    pub(crate) fn selects(&self, name: &str) -> bool {
        self.filter
            .as_ref()
            .is_none_or(|filter| filter.selects(name))
    }
}

/// `usage` prints the `problem` with the run, the `label` the program prints its rows
/// under, and the `options` that program takes. It returns the code of a failed run.
pub(crate) fn usage(problem: &str, label: &str, options: &str) -> ExitCode {
    eprintln!("{label}: {problem}\nusage: {options}");
    ExitCode::FAILURE
}

/// `span` reads `text`, the value `A-B` of `option`, as the closed range from `A` to `B`.
/// Both ends are included, and the range must run upward and stop at `last` or below it.
/// It returns the words that say what is wrong with a value it cannot read.
#[allow(dead_code, reason = "only the main program and kvwindow read a range")]
pub(crate) fn span(option: &str, text: &str, last: usize) -> Result<(usize, usize), String> {
    let (low, high) = text.split_once('-').ok_or_else(|| {
        format!("{option} takes A-B, two numbers with a dash between them, not {text}")
    })?;
    match (low.parse(), high.parse()) {
        (Ok(low), Ok(high)) if low <= high && high <= last => Ok((low, high)),
        _ => Err(format!("{option} takes 0 to {last} as A-B, not {text}")),
    }
}

#[cfg(test)]
/// `names_that_do_not_select_themselves` returns the names of `names` that a run
/// cannot reach by typing the name itself. `--filter` reads a row name as a regular
/// expression, and a name that holds a regular expression character need not match
/// itself, so the run that should time that one row times nothing.
pub(crate) fn names_that_do_not_select_themselves(names: &[&str]) -> Vec<String> {
    names
        .iter()
        .filter(|name| !Filter::new(name).is_ok_and(|filter| filter.selects(name)))
        .map(|name| (*name).to_string())
        .collect()
}
