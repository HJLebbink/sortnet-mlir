//! What one drawn run keeps: the counts of the differences it found, the reports it prints,
//! and the split of the cases over the workers of the run.
//!
//! A worker returns the findings of its own cases as [`Report`] values, and the parts come
//! back in worker order, so the lines of a report stand in the order of the cases.

use std::collections::BTreeMap;

use sortnet_strsort::lines::map_parts;

use super::args_of;

/// The differences one locale of one run came up with, each read as the rule of the file reads
/// it. A file whose rule knows no known difference prints no known count.
#[derive(Clone, Copy, Default)]
pub struct Counts {
    /// The differences `ssort` has to answer for.
    pub hard: usize,
    /// The differences the rule of the file accepts, the words both programs wrote on a failure
    /// among them.
    pub soft: usize,
    /// The differences a table of the file, or the README, names.
    pub known: usize,
}

/// How one reported difference of a drawn case counts.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    /// `ssort` has to answer for the difference.
    Hard,
    /// The rule of the file accepts the difference: the words both programs wrote on a failure,
    /// or the words of a check of an open order, which no run writes twice.
    Soft,
    /// Both programs refused the same word of the same option, each in the sentence that the
    /// argument parser of its own program words. The two sentences cannot agree, so the
    /// difference stands in no count.
    Accepted,
    /// The difference is the one a table of the file, or the README, names, the program that is
    /// wrong named there.
    Known,
}

/// One difference a worker found for one case of one locale.
pub struct Report {
    /// The locale the run compared.
    pub locale: &'static str,
    /// The word the kind of the difference is reported under.
    pub kind: &'static str,
    /// How the difference counts.
    pub verdict: Verdict,
    /// The wording a soft finding differs in, which a run prints once with the count of the
    /// findings that share it.
    pub shape: Option<String>,
    /// The note of the table row that names the difference.
    pub note: Option<&'static str>,
    /// The line the run prints for the finding.
    pub line: String,
}

/// The count of reports a run prints for each way a difference counts. A run counts every
/// finding and prints the first ones of each kind, so a report of thousands of cases stays
/// readable.
#[derive(Clone, Copy, Default)]
pub struct Budget {
    /// Reports of a hard difference.
    pub hard: usize,
    /// Reports of a soft difference.
    pub soft: usize,
    /// Reports of a difference a table names.
    pub known: usize,
}

/// What one run of a draw found.
#[derive(Default)]
pub struct Tally {
    kinds: BTreeMap<&'static str, usize>,
    locales: BTreeMap<&'static str, Counts>,
    limits: BTreeMap<String, usize>,
    hard_reports: Vec<String>,
    soft_reports: Vec<String>,
    known_reports: Vec<String>,
    soft_shapes: BTreeMap<String, usize>,
    soft_first: BTreeMap<String, String>,
    known_prints: BTreeMap<&'static str, usize>,
    hard: usize,
    soft: usize,
    accepted: usize,
    knowns: usize,
    budget: Budget,
}

impl Tally {
    /// `new` returns a tally that compared nothing and prints `budget` reports of each way a
    /// difference counts.
    pub fn new(budget: Budget) -> Tally {
        Tally {
            budget,
            ..Tally::default()
        }
    }

    /// `count` records one reported difference: its kind, its total, the total of its locale,
    /// the wording of a soft difference, and its report while the run has room for it.
    pub fn count(&mut self, found: Report) {
        let Report {
            locale,
            kind,
            verdict,
            shape,
            note,
            line,
        } = found;
        *self.kinds.entry(kind).or_insert(0) += 1;
        let counts = self.locales.entry(locale).or_default();
        match verdict {
            Verdict::Hard => {
                self.hard += 1;
                counts.hard += 1;
                if self.hard_reports.len() < self.budget.hard {
                    self.hard_reports.push(line);
                }
            }
            Verdict::Soft => {
                self.soft += 1;
                counts.soft += 1;
                if let Some(shape) = shape {
                    *self.soft_shapes.entry(shape.clone()).or_insert(0) += 1;
                    self.soft_first
                        .entry(shape)
                        .or_insert_with(|| args_of(&line));
                }
                if self.soft_reports.len() < self.budget.soft {
                    self.soft_reports.push(line);
                }
            }
            Verdict::Accepted => {
                self.accepted += 1;
            }
            Verdict::Known => {
                self.knowns += 1;
                counts.known += 1;
                if let Some(note) = note {
                    *self.known_prints.entry(note).or_insert(0) += 1;
                }
                if self.known_reports.len() < self.budget.known {
                    self.known_reports.push(line);
                }
            }
        }
    }

    /// `note_limit` records one hard difference of `limit`, for a run that draws a size limit
    /// per case and wants to know which limit of the table it reached.
    pub fn note_limit(&mut self, limit: &str) {
        *self.limits.entry(limit.to_string()).or_insert(0) += 1;
    }

    /// `hard` returns the count of differences `ssort` has to answer for.
    pub fn hard(&self) -> usize {
        self.hard
    }

    /// `soft` returns the count of differences the rule of the file accepts.
    pub fn soft(&self) -> usize {
        self.soft
    }

    /// `accepted` returns the count of differences that stand in no count because both programs
    /// refused the same word in the sentence of their own argument parser.
    pub fn accepted(&self) -> usize {
        self.accepted
    }

    /// `knowns` returns the count of differences a table of the file, or the README, names.
    pub fn knowns(&self) -> usize {
        self.knowns
    }

    /// `counts` returns the counts one locale came up with.
    pub fn counts(&self, locale: &str) -> Counts {
        self.locales.get(locale).copied().unwrap_or_default()
    }

    /// `print_locales` prints the hard and soft count of every locale of the run, so that a
    /// locale that alone shows a difference is never hidden by the totals of a run.
    pub fn print_locales(&self, test: &str, locales: &[&'static str]) {
        for locale in locales {
            let counts = self.counts(locale);
            println!(
                "{test}: {locale}: {} hard and {} soft differences",
                counts.hard, counts.soft
            );
        }
    }

    /// `print_kinds` prints how often each kind of difference stood.
    pub fn print_kinds(&self, test: &str) {
        for (kind, count) in &self.kinds {
            println!("{test}: {count} differences of kind {kind}");
        }
    }

    /// `print_soft_shapes` prints every wording of a soft difference with the count of the
    /// findings that share it, and the command line of the first case of that wording, so that
    /// a wording of a run that printed no report of its own can still be read back to a command
    /// line. `noun` is the word the file uses for one such wording.
    pub fn print_soft_shapes(&self, test: &str, noun: &str) {
        for (shape, count) in &self.soft_shapes {
            println!("{test}: {count} soft findings of one {noun}: {shape}");
            if let Some(args) = self.soft_first.get(shape) {
                println!("{test}: first case of that {noun}: {args}");
            }
        }
    }

    /// `print_known` prints the first reports of the differences a table names, and how often
    /// each note of that table stood. `noun` completes the line that counts one note: one file
    /// writes "known differences", another "differences of the known table".
    pub fn print_known(&self, test: &str, noun: &str) {
        for line in &self.known_reports {
            println!("{line}");
        }
        for (note, count) in &self.known_prints {
            println!("{test}: {count} {noun}: {note}");
        }
    }

    /// `print_limits` prints the hard differences of every size limit the draw reached.
    pub fn print_limits(&self, test: &str) {
        for (limit, count) in &self.limits {
            println!("{test}: {count} hard differences at {limit}");
        }
    }

    /// `print_reports` prints the reports of the run: the hard ones first, because those are
    /// the ones a reader has to act on.
    pub fn print_reports(&self) {
        for line in self
            .hard_reports
            .iter()
            .chain(self.soft_reports.iter())
            .chain(self.known_reports.iter())
        {
            println!("{line}");
        }
    }
}

/// `on_workers` runs `run_case` on the cases `0..cases`, spread over `workers` threads, and
/// returns the findings of all of them in the order of the cases.
///
/// The chunk of one worker follows the chunk of the one before it, and the parts come back in
/// worker order, so the count of workers changes nothing a report prints. The case of index `i`
/// is a pure function of the seed and `i`, so a reported case repeats whatever the count of
/// cases and of workers of the run was.
///
/// One file returns the [`Report`] of every difference of a case, another a report with what the
/// run needs beside it to count the case its own way, which is why the finding type is a
/// parameter.
pub fn on_workers<Found, Run>(cases: usize, workers: usize, run_case: Run) -> Vec<Found>
where
    Found: Send,
    Run: Fn(usize) -> Vec<Found> + Sync,
{
    let workers = workers.min(cases.max(1));
    let chunk = cases.div_ceil(workers);
    let groups: Vec<Vec<usize>> = (0..workers)
        .map(|worker| {
            let from = (worker * chunk).min(cases);
            (from..(from + chunk).min(cases)).collect()
        })
        .collect();
    map_parts(&groups, |group| {
        group
            .iter()
            .flat_map(|&index| run_case(index))
            .collect::<Vec<Found>>()
    })
    .into_iter()
    .flatten()
    .collect()
}
