//! The progress line of a long run: the work the run is busy with, the units the
//! run has finished, and the units the run holds.
//!
//! A counter writes to standard error, because the commands write results and
//! file names to standard output. On a terminal a counter rewrites one line in
//! place: every line starts with a carriage return, so the next count takes the
//! place of the last count. In a log, where a carriage return would pile the lines
//! up, a counter writes one line per quarter of the run, so a reader of a build log
//! still sees the run move.

use std::io::{IsTerminal as _, Write as _, stderr};
use std::sync::atomic::{AtomicUsize, Ordering};

/// Where the counter writes, which decides how the counter writes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Sink {
    /// Rewrite one line in place, on a terminal.
    Terminal,
    /// Write one line per quarter of the run, for a log.
    Log,
    /// Write nothing, for a quiet run.
    Off,
}

/// One phase of a run: `total` units of work, counted as the worker threads
/// finish the units. The count is atomic because the lowering of the sort functions
/// runs on several threads, which share one counter (docs/design-rules.md rule 8).
pub(crate) struct Progress {
    /// The work of the phase, in the words of the line: `lowering 10/2102`.
    label: &'static str,
    total: usize,
    done: AtomicUsize,
    sink: Sink,
}

impl Progress {
    /// `new` returns a counter for the `total` units of a phase named `label`.
    /// A quiet run counts nothing to show, and a phase with no units has nothing
    /// to show, so a quiet run and an empty phase both write nothing at all.
    pub(crate) fn new(label: &'static str, total: usize, quiet: bool) -> Self {
        let sink = match (quiet, total, stderr().is_terminal()) {
            (true, ..) => Sink::Off,
            (false, 0, _) => Sink::Off,
            (false, _, true) => Sink::Terminal,
            (false, _, false) => Sink::Log,
        };
        Self {
            label,
            total,
            done: AtomicUsize::new(0),
            sink,
        }
    }

    /// `tick` records one finished unit and writes the line that shows the unit. The
    /// line goes out in one write, so two threads of a parallel run cannot leave
    /// half a count between the parts of another count.
    pub(crate) fn tick(&self) {
        let done = self.done.fetch_add(1, Ordering::Relaxed) + 1;
        self.write(draw(self.sink, self.label, done, self.total));
    }

    /// `finish` closes the line a counter left open on a terminal, so the message
    /// that follows starts below the closed line rather than behind the last count.
    /// Call `finish` whether or not the phase came to an end: a run that fails
    /// midway has an open line too.
    pub(crate) fn finish(&self) {
        if self.sink != Sink::Terminal || self.done.load(Ordering::Relaxed) == 0 {
            return;
        }
        self.write("\n".to_string());
    }

    /// `write` puts `line` on standard error. A counter that cannot write is not
    /// worth an error of the counter, because the counted run is what matters, and
    /// the counted run reports the failures of the counted run.
    fn write(&self, line: String) {
        if line.is_empty() {
            return;
        }
        let mut out = stderr().lock();
        let _ = out.write_all(line.as_bytes()).and_then(|()| out.flush());
    }
}

/// `draw` returns what the counter writes when `done` of `total` units are
/// finished, or an empty string for a step that shows nothing. The line names the
/// phase and gives the count against the total, as in `lowering 10/2102`.
fn draw(sink: Sink, label: &str, done: usize, total: usize) -> String {
    match sink {
        Sink::Off => String::new(),
        Sink::Terminal => format!("\r{label} {done}/{total}"),
        // A log keeps the quarters: a line for every quarter the count crosses,
        // and one for the last unit. A run of four units therefore writes four
        // lines, and one of a thousand writes four too.
        Sink::Log if quarter(done, total) != quarter(done.saturating_sub(1), total) => {
            format!("{label} {done}/{total}\n")
        }
        Sink::Log => String::new(),
    }
}

/// `quarter` returns which quarter of the run `done` units of `total` reach: 0
/// before the first, 4 when the run is through.
fn quarter(done: usize, total: usize) -> usize {
    done.saturating_mul(4) / total.max(1)
}

#[cfg(test)]
mod tests {
    use super::{Progress, Sink, draw, quarter};

    /// On a terminal the line names the phase and gives the count against the
    /// total, behind a carriage return that takes the place of the last line.
    #[test]
    fn the_terminal_line_names_the_phase_the_count_and_the_total() {
        assert_eq!(
            draw(Sink::Terminal, "lowering", 10, 2102),
            "\rlowering 10/2102"
        );
    }

    /// A log writes a line at each quarter and at the end, and stays silent in
    /// between, so a build log of a long run holds four lines and not two
    /// thousand.
    #[test]
    fn a_log_writes_one_line_per_quarter() {
        let lines: Vec<usize> = (1..=8)
            .filter(|&done| !draw(Sink::Log, "lowering", done, 8).is_empty())
            .collect();
        assert_eq!(lines, [2, 4, 6, 8]);
    }

    /// The last unit always writes, whatever the total, so a log of a finished
    /// run says so even when the quarters fall between the units of the run.
    #[test]
    fn the_last_unit_always_writes_a_line() {
        for total in [1, 2, 3, 5, 7, 2102] {
            assert!(
                !draw(Sink::Log, "lowering", total, total).is_empty(),
                "total {total} writes no line for its last unit"
            );
        }
    }

    /// A quiet run writes nothing, on a terminal and in a log alike.
    #[test]
    fn a_quiet_counter_writes_nothing() {
        assert_eq!(draw(Sink::Off, "lowering", 10, 2102), "");
        assert_eq!(draw(Sink::Off, "lowering", 2102, 2102), "");
    }

    /// A phase with no units is not a run of one quarter: nothing is counted, so
    /// nothing is shown, and no count divides by zero.
    #[test]
    fn an_empty_phase_writes_nothing() {
        assert_eq!(quarter(0, 0), 0);
        assert_eq!(Progress::new("lowering", 0, false).sink, Sink::Off);
        assert_eq!(Progress::new("lowering", 2102, true).sink, Sink::Off);
    }
}
