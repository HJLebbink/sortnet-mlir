//! The command line the benchmark programs share: the `--filter` pattern that picks
//! the rows a run times, the `--repetitions` count, and the `--seed` value of the random
//! input. A program with options beside the shared options flattens
//! [`crate::args::Args`] into the `clap` parser of the program.
//!
//! `--filter` takes the value that [`sortnet_cli::Filter`] of `sortnet_cli` reads, so every
//! program of the project reads a pattern alike.
//!
//! `--seed` takes the seed of the random input, as a decimal number or a hexadecimal
//! number that starts with `0x`. A run without the option draws from `SEED`, so two
//! runs of one command draw an identical input (`docs/design-rules.md` rules 12 and
//! 13).

use clap::builder::RangedU64ValueParser;
use sortnet_cli::Filter;
use sortnet_testkit::timing::{SEED, seed_of};

/// The settings every benchmark program reads from the command line.
#[derive(Debug, clap::Parser)]
pub struct Args {
    /// Time only the rows whose name the regular expression matches.
    #[arg(long, value_parser = Filter::new)]
    pub filter: Option<Filter>,
    /// The independent repetitions of a row, a positive number. Without the option, a program
    /// takes the default count of the program.
    // [`Args::repeat`] turns the count of the line into `repetitions`.
    #[arg(long = "repetitions", value_name = "N", value_parser = positive())]
    pub asked: Option<usize>,
    /// How many independent repetitions of a row the timing takes.
    #[arg(skip)]
    pub repetitions: usize,
    /// The seed of the random input, in decimal or in hexadecimal behind `0x`.
    #[arg(long, default_value_t = SEED, value_parser = |text: &str| seed_of("--seed", text))]
    pub seed: u64,
}

impl Args {
    /// `repeat` sets the repetitions of a row: the count of the line, or `count` when the
    /// line names none.
    pub fn repeat(mut self, count: usize) -> Args {
        self.repetitions = self.asked.unwrap_or(count);
        self
    }

    /// `selects` tells whether the run times the row `name`.
    pub fn selects(&self, name: &str) -> bool {
        self.filter
            .as_ref()
            .is_none_or(|filter| filter.selects(name))
    }
}

/// `positive` reads a count of one or more, such as the repetitions of a row.
pub fn positive() -> RangedU64ValueParser<usize> {
    RangedU64ValueParser::new().range(1..)
}

/// `span` reads `text`, the value `A-B` of `option`, as the closed range from `A` to `B`.
/// The range includes both ends, runs upward, and stops at `last` or below. `span`
/// returns the words that say what is wrong with a value `span` cannot read.
pub fn span(option: &str, text: &str, last: usize) -> Result<(usize, usize), String> {
    let (low, high) = text.split_once('-').ok_or_else(|| {
        format!("{option} takes A-B, two numbers with a dash between them, not {text}")
    })?;
    match (low.parse(), high.parse()) {
        (Ok(low), Ok(high)) if low <= high && high <= last => Ok((low, high)),
        _ => Err(format!("{option} takes 0 to {last} as A-B, not {text}")),
    }
}

/// `names_that_do_not_select_themselves` returns the names of `names` that a run
/// cannot reach by typing the name. `--filter` reads a row name as a regular
/// expression, and a name that holds a regular expression character need not match
/// the literal name, so a run meant for one row can time nothing. The tests of every
/// program check the row names of the program with the function.
pub fn names_that_do_not_select_themselves(names: &[&str]) -> Vec<String> {
    names
        .iter()
        .filter(|name| !Filter::new(name).is_ok_and(|filter| filter.selects(name)))
        .map(|name| (*name).to_string())
        .collect()
}
