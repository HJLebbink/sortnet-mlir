//! What a run reports: the table on the terminal and the rows of the CSV file.

use std::fmt::Write as _;

use sortnet_cli::{BAD, CLOSE, ERROR, GOOD, HEADING, Style};

use crate::program::Role;

/// The first line of the CSV file.
pub(crate) const CSV_HEADER: &str =
    "workload,options,locale,threads,lines,seeds,rounds,program,version,seconds,result";

/// How the output of a program compares with the output of uutils.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Verdict {
    /// The output of uutils itself.
    Reference,
    /// As good as the output of uutils.
    Same,
    /// Another output.
    Differs,
    /// The program ended with another exit status.
    Failed,
}

impl Verdict {
    /// `name` returns the word the CSV file holds for the verdict.
    pub(crate) fn name(self) -> &'static str {
        match self {
            Verdict::Reference => "reference",
            Verdict::Same => "same",
            Verdict::Differs => "differs",
            Verdict::Failed => "failed",
        }
    }
}

/// The time and the verdict of one program on one row.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Measurement {
    pub(crate) role: Role,
    /// The time of one input of a row, averaged over the inputs. A program that
    /// failed has no time.
    pub(crate) seconds: Option<f64>,
    pub(crate) verdict: Verdict,
}

impl Measurement {
    /// `right` tells whether the output of the program is the wanted one.
    pub(crate) fn right(&self) -> bool {
        matches!(self.verdict, Verdict::Reference | Verdict::Same)
    }
}

/// How a time of `ssort` compares with the time of uutils (rule 4 of design decision
/// D30).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Standing {
    Faster,
    /// Not faster, and at most the accepted share above.
    Par,
    Slower,
}

/// `standing` compares the time `seconds` with the time `other`, where a time at
/// most `par` percent above `other` is at par.
pub(crate) fn standing(seconds: f64, other: f64, par: u32) -> Standing {
    if seconds < other {
        Standing::Faster
    } else if seconds <= other * (1.0 + f64::from(par) / 100.0) {
        Standing::Par
    } else {
        Standing::Slower
    }
}

/// `seconds_of` returns the time of the program `role` on a row.
pub(crate) fn seconds_of(role: Role, measurements: &[Measurement]) -> Option<f64> {
    measurements
        .iter()
        .find(|measurement| measurement.role == role)
        .and_then(|measurement| measurement.seconds)
}

/// The column widths of the table.
const WORKLOAD: usize = 20;
const LOCALE: usize = 12;
const THREADS: usize = 8;
const TIME: usize = 11;
const CHANGE: usize = 18;

/// `change` says how the time `seconds` compares with the time `baseline`.
pub(crate) fn change(seconds: f64, baseline: f64) -> String {
    let percent = ((seconds - baseline) / baseline * 100.0).round() as i64;
    if percent < 0 {
        format!("{} % less", -percent)
    } else if percent > 0 {
        format!("{percent} % more")
    } else {
        "equal".to_string()
    }
}

/// `painted` returns `text` padded to `width` columns and written in `style`.
fn painted(text: &str, width: usize, style: Style) -> String {
    format!("{style}{text:>width$}{style:#}")
}

/// `heading` returns the first line of the table of a run of the programs `roles`.
pub(crate) fn heading(roles: &[Role]) -> String {
    let mut line = format!(
        "{:WORKLOAD$}{:LOCALE$}{:>THREADS$}",
        "workload", "locale", "threads"
    );
    for role in roles {
        let _ = write!(line, "{:>TIME$}", role.name());
    }
    if roles.contains(&Role::Ssort) {
        let _ = write!(line, "{:>CHANGE$}", "ssort vs uutils");
    }
    format!("{HEADING}{line}{HEADING:#}")
}

/// `row` returns the line of the table for one workload, locale and thread count.
/// The color of the comparison says whether `ssort` is faster than uutils, at par
/// or slower.
pub(crate) fn row(
    workload: &str,
    locale: &str,
    threads: &str,
    measurements: &[Measurement],
    par: u32,
) -> String {
    let mut line = format!("{workload:WORKLOAD$}{locale:LOCALE$}{threads:>THREADS$}");
    for measurement in measurements {
        match measurement.seconds {
            Some(seconds) => {
                let _ = write!(line, "{:>TIME$}", format!("{:.1} ms", seconds * 1000.0));
            }
            None => line.push_str(&painted("failed", TIME, ERROR)),
        }
    }
    let Some(ours) = measurements.iter().find(|m| m.role == Role::Ssort) else {
        return line;
    };
    match (ours.seconds, seconds_of(Role::Uutils, measurements)) {
        (Some(seconds), Some(other)) => {
            let style = match standing(seconds, other, par) {
                Standing::Faster => GOOD,
                Standing::Par => CLOSE,
                Standing::Slower => BAD,
            };
            line.push_str(&painted(&change(seconds, other), CHANGE, style));
        }
        _ => line.push_str(&painted("no time", CHANGE, ERROR)),
    }
    if ours.verdict == Verdict::Differs {
        let _ = write!(line, "{ERROR}  ssort output differs{ERROR:#}");
    }
    line
}

/// `quoted` returns `text` as one CSV field.
fn quoted(text: &str) -> String {
    format!("\"{}\"", text.replace('"', "\"\""))
}

/// The settings of a run that every CSV row repeats.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Settings {
    pub(crate) lines: usize,
    pub(crate) seeds: u32,
    pub(crate) rounds: u32,
}

/// `csv_row` returns the CSV line of one program on one row.
pub(crate) fn csv_row(
    workload: &str,
    options: &str,
    locale: &str,
    threads: &str,
    settings: Settings,
    measurement: Measurement,
    version: &str,
) -> String {
    let Settings {
        lines,
        seeds,
        rounds,
    } = settings;
    let seconds = measurement
        .seconds
        .map_or_else(String::new, |value| format!("{value:.6}"));
    format!(
        "{workload},{},{},{threads},{lines},{seeds},{rounds},{},{},{seconds},{}",
        quoted(options),
        quoted(locale),
        measurement.role.name(),
        quoted(version),
        measurement.verdict.name()
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_csv_columns_stay() {
        assert_eq!(
            CSV_HEADER,
            "workload,options,locale,threads,lines,seeds,rounds,program,version,seconds,result"
        );
        let measurement = Measurement {
            role: Role::Uutils,
            seconds: Some(0.25),
            verdict: Verdict::Reference,
        };
        let settings = Settings {
            lines: 10,
            seeds: 1,
            rounds: 2,
        };
        assert_eq!(
            csv_row("fields", "-t ,", "C", "1", settings, measurement, "sort 0"),
            "fields,\"-t ,\",\"C\",1,10,1,2,uutils,\"sort 0\",0.250000,reference"
        );
    }

    #[test]
    fn a_change_names_less_or_more_time() {
        assert_eq!(change(0.5, 1.0), "50 % less");
        assert_eq!(change(1.25, 1.0), "25 % more");
        assert_eq!(change(1.0, 1.0), "equal");
    }

    #[test]
    fn a_time_at_most_the_accepted_share_above_is_at_par() {
        assert_eq!(standing(0.9, 1.0, 5), Standing::Faster);
        assert_eq!(standing(1.0, 1.0, 5), Standing::Par);
        assert_eq!(standing(1.04, 1.0, 5), Standing::Par);
        assert_eq!(standing(1.06, 1.0, 5), Standing::Slower);
    }

    #[test]
    fn only_a_run_with_ssort_has_a_comparison() {
        assert!(!heading(&[Role::Uutils]).contains(" vs "));
        assert!(heading(&[Role::Uutils, Role::Ssort]).contains("ssort vs uutils"));
    }
}
