//! What the command line programs of the project share: the colors of their help
//! text, of their errors and of their results, and the `--filter` option that picks
//! the rows a run times.
//!
//! `clap` and `anstream` write these colors on a terminal only. A pipe, a file and
//! a run with `NO_COLOR` get plain text.

use anstyle::{AnsiColor, Color, Style};
use clap::builder::Styles;
use regex::{Regex, RegexBuilder};

/// `Filter` is the `--filter` option of a benchmark or a generation run: a
/// case-insensitive regular expression that matches anywhere in a row name. A name
/// in plain words is such an expression, and such a name matches every name that
/// holds the plain words, so `--filter u32_16` picks the rows of that size and
/// `--filter '^sort_u.*_asc$'` picks one row of one family.
#[derive(Clone, Debug)]
pub struct Filter(Regex);

/// `FilterError` names why the text of a `--filter` option is not a usable regular
/// expression.
#[derive(Debug, thiserror::Error)]
pub enum FilterError {
    /// The text of the option is not a regular expression. The words of the
    /// expression compiler say which part of the text it rejected.
    #[error("--filter is not a valid regular expression: {0}")]
    Pattern(#[from] regex::Error),
}

impl Filter {
    /// `new` compiles the `--filter` argument `text`, and returns the words that say
    /// what is wrong with a value that no regular expression is.
    pub fn new(text: &str) -> Result<Filter, FilterError> {
        let pattern = RegexBuilder::new(text).case_insensitive(true).build()?;
        Ok(Filter(pattern))
    }

    /// `selects` tells whether the row `name` is timed under this filter.
    pub fn selects(&self, name: &str) -> bool {
        self.0.is_match(name)
    }
}

/// A heading of a help text or of a table.
pub const HEADING: Style = hue(AnsiColor::Green).bold();

/// A word the reader types, such as an option or a command.
pub const LITERAL: Style = hue(AnsiColor::Cyan).bold();

/// A value the reader supplies.
pub const PLACEHOLDER: Style = hue(AnsiColor::Yellow);

/// A result that is as wanted.
pub const GOOD: Style = hue(AnsiColor::Green);

/// A mistake or a failure.
pub const ERROR: Style = hue(AnsiColor::Red).bold();

/// `hue` returns the style that writes in `color`.
const fn hue(color: AnsiColor) -> Style {
    Style::new().fg_color(Some(Color::Ansi(color)))
}

/// `styles` returns the colors `clap` writes a help text and a parse error in.
pub fn styles() -> Styles {
    Styles::styled()
        .header(HEADING)
        .usage(HEADING)
        .literal(LITERAL)
        .placeholder(PLACEHOLDER)
        .error(ERROR)
        .valid(GOOD)
        .invalid(PLACEHOLDER.bold())
}
