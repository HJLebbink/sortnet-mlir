//! Runs `llvm-mca` on one listing and reads the cycles per call out of the report
//! of the tool (design decision D9). The cycles show what the instruction counts
//! cannot: how well the code fills the machine. The cycles are a model of repeated
//! calls on the CPU that the caller's `-mcpu=` names, which `llc` only tunes for,
//! not a measured time.

use crate::toolchain::Toolchain;

/// `cycles_per_call` runs `llvm-mca` on `listing` with `args` and returns the cycles
/// that the model gives for one call. Pass the raw `llc` output, not a cleaned
/// listing: `llvm-mca` needs the `.intel_syntax noprefix` line that
/// [`crate::listing::clean`] removes, and `llvm-mca` rejects a listing without the
/// line.
pub(crate) fn cycles_per_call(
    toolchain: &Toolchain,
    args: &[&str],
    listing: &str,
) -> Result<f64, String> {
    let report = toolchain.run("llvm-mca", args, listing.as_bytes())?;
    cycles_in_report(&report)
}

/// `cycles_in_report` returns the "Total Cycles" of an `llvm-mca` report divided by
/// the "Iterations" of the report. The report, not the request, gives the iterations,
/// because `llvm-mca` runs fewer iterations when a listing is long enough to fill the
/// buffer of the tool. A missing or malformed line is an error, so a row is never a
/// silent zero.
fn cycles_in_report(report: &str) -> Result<f64, String> {
    let cycles = value(report, "Total Cycles:")?;
    let iterations = value(report, "Iterations:")?;
    if iterations == 0.0 {
        return Err("the llvm-mca report models no iteration at all".to_string());
    }
    Ok(cycles / iterations)
}

/// `value` returns the number that follows `label` on the first report line
/// that starts with the label, such as `Total Cycles:      138745`.
fn value(report: &str, label: &str) -> Result<f64, String> {
    let line = report
        .lines()
        .find(|line| line.starts_with(label))
        .ok_or_else(|| format!("the llvm-mca report has no \"{label}\" line"))?;
    line[label.len()..]
        .trim()
        .parse::<f64>()
        .map_err(|_| format!("the llvm-mca \"{label}\" line holds no number: {line}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The summary of the report `llvm-mca` gives for the AVX-512 listing of
    /// `sortnet_sort_u64_128_asc`, as the tool printed the report.
    const U64_128: &str = "Iterations:        100
Instructions:      250800
Total Cycles:      138745
Total uOps:        263800

Dispatch Width:    6
uOps Per Cycle:    1.90
IPC:               1.81
Block RThroughput: 1380.0
";

    /// One call costs the total cycles divided by the iterations modelled.
    #[test]
    fn total_cycles_divided_by_the_iterations_is_the_cost_of_one_call() {
        assert_eq!(cycles_in_report(U64_128), Ok(1387.45));
    }

    /// `llvm-mca` may run fewer iterations than asked for, and the division
    /// uses the iterations that the report says the tool ran.
    #[test]
    fn the_iterations_the_report_ran_are_the_ones_divided_by() {
        let report = "Iterations:        3\nTotal Cycles:      21\n";
        assert_eq!(cycles_in_report(report), Ok(7.0));
    }

    /// A report without the cycles says nothing, so the parse is an error and not a
    /// zero.
    #[test]
    fn a_report_without_total_cycles_fails() {
        let report = "Iterations:        100\nInstructions:      250800\n";
        assert!(cycles_in_report(report).is_err());
    }

    /// A report without the iterations cannot be turned into a cost per call.
    #[test]
    fn a_report_without_iterations_fails() {
        let report = "Instructions:      250800\nTotal Cycles:      138745\n";
        assert!(cycles_in_report(report).is_err());
    }

    /// A line that holds text where the number belongs is an error, because
    /// such a report comes from a tool that did not understand the listing.
    #[test]
    fn a_cycles_line_without_a_number_fails() {
        let report = "Iterations:        100\nTotal Cycles:      not a number\n";
        assert!(cycles_in_report(report).is_err());
    }

    /// The summary of a listing that holds no instruction models nothing, so
    /// the answer is an error rather than a call that costs no cycle.
    #[test]
    fn a_report_that_models_no_iteration_fails() {
        let report = "Iterations:        0\nTotal Cycles:      0\n";
        assert!(cycles_in_report(report).is_err());
    }
}
