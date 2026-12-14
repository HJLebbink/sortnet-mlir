//! The timing step of `cargo xtask gen --dynamic-select` (design decision D22).
//!
//! [`files`] makes a listing of every candidate, where the listing renames the
//! candidate to a link name of the candidate's own. [`files`] also makes the list
//! of candidates that the program `crates/tools/sortnet-select` reads. The
//! generator writes both texts into `generated/select/`. [`time`] then builds the
//! timing program, runs the timing program on one core, and reads the fastest time
//! per call of each candidate. The timing program times only the feature sets that
//! the processor has.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

use crate::bench;
use crate::generation::TimingRow;
use crate::listing;

/// The package of the timing program.
const PACKAGE: &str = "sortnet-select";

/// The columns that the timing program prints, in printed order.
const HEADER: &str = "function,feature_set,candidate,min_ns";

/// `time` returns the fastest time per call of each candidate, in
/// nanoseconds, for every entry of `rows` that the processor runs, by the
/// index of the entry. The generator has written the files of [`files`].
pub(crate) fn time(root: &Path, rows: &[TimingRow]) -> Result<BTreeMap<usize, Vec<f64>>, String> {
    bench::build_release(root, PACKAGE, &[])?;
    let output = bench::run_pinned(root, PACKAGE, &[])?;
    parse(&output, rows)
}

/// `link_name` returns the name of candidate `index` of `symbol` at the
/// feature set `feature_set` in the timing program. The name differs from every
/// name that the crate `sortnet-mlir` defines, because the names of the crate end
/// in the crate version.
fn link_name(symbol: &str, feature_set: &str, index: usize) -> String {
    format!("{symbol}_{feature_set}_candidate{index}")
}

/// `files` returns the text of `candidates.s`, every candidate listing renamed
/// to the link name of the candidate, and of `candidates.rs`, one row of the macro
/// `candidates!` per function and feature set. A row names the function, the feature set,
/// the capability token of the feature set, the element type, the length, the order
/// and the link names. The timing program runs on the machine that ran the
/// generator, so the listings take the lines of that machine's object format, as
/// the build script of a feature set crate does for the target of the crate (design
/// decision D6). The listings of `llc` are COFF, and a program that the ELF assembler
/// builds takes neither the `.seh_` lines of Windows unwind information nor the
/// COFF line that opens a function in a section of the function's own.
pub(crate) fn files(rows: &[TimingRow]) -> (String, String) {
    let mut listings = String::new();
    let mut list = String::from("candidates! {\n");
    let coff = cfg!(windows);
    for (function, build) in rows {
        let symbol = &function.symbol;
        let feature_set = build.feature_set;
        let links: Vec<String> = (0..build.built.len())
            .map(|index| link_name(symbol, feature_set.name, index))
            .collect();
        for (built, link) in build.built.iter().zip(&links) {
            for line in listing::clean(&built.raw, symbol, link).lines() {
                if !coff {
                    if let Some(section) = listing::elf_section(line) {
                        listings.push_str(&section);
                        continue;
                    }
                    if line.trim_start().starts_with(".seh_") {
                        continue;
                    }
                }
                listings.push_str(line);
                listings.push('\n');
            }
        }
        // Writing to a String cannot fail.
        let _ = writeln!(
            list,
            "    {symbol}, {}, {}, {}, {}, {:?}, [{}];",
            feature_set.name,
            feature_set.token,
            function.element.name(),
            function.length(),
            function.order,
            links.join(", ")
        );
    }
    list.push_str("}\n");
    (listings, list)
}

/// `parse` reads the output of the timing program. Each function and feature set
/// must list all of the candidates of the row, in order.
fn parse(output: &str, rows: &[TimingRow]) -> Result<BTreeMap<usize, Vec<f64>>, String> {
    let index: BTreeMap<(&str, &str), usize> = rows
        .iter()
        .enumerate()
        .map(|(at, (function, build))| ((function.symbol.as_str(), build.feature_set.name), at))
        .collect();
    let mut lines = output.lines();
    if lines.next() != Some(HEADER) {
        return Err(format!(
            "the timing program did not start with the line {HEADER}"
        ));
    }
    let mut times: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
    for line in lines {
        let problem = |what: &str| format!("the timing program printed {what}: {line}");
        let fields: Vec<&str> = line.split(',').collect();
        let [function, feature_set, candidate, ns] = fields.as_slice() else {
            return Err(problem("a line without four columns"));
        };
        let &row = index
            .get(&(*function, *feature_set))
            .ok_or_else(|| problem("a function it was not given"))?;
        let entry = times.entry(row).or_default();
        if candidate.parse() != Ok(entry.len()) {
            return Err(problem("a candidate out of order"));
        }
        entry.push(ns.parse().map_err(|_| problem("no time"))?);
    }
    if let Some((&row, _)) = times
        .iter()
        .find(|&(&row, list)| list.len() != rows[row].1.built.len())
    {
        let (function, build) = rows[row];
        return Err(format!(
            "the timing program left out candidates of {} at {}",
            function.symbol, build.feature_set.name
        ));
    }
    Ok(times)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::{Function, Order};
    use crate::generation::FeatureSetBuild;

    /// A function of 2 values, descending, for the rows of the tests.
    fn function() -> Function {
        crate::catalog::two(Order::Descending)
    }

    /// Without rows the list is the empty macro call that the timing program
    /// compiles when nothing is timed.
    #[test]
    fn no_rows_make_an_empty_list() {
        assert_eq!(
            files(&[]),
            (String::new(), "candidates! {\n}\n".to_string())
        );
    }

    /// Each candidate listing defines the link name of the candidate, and the list
    /// names the function, the feature set, the token of the feature set, the
    /// element type, the length, the order and the link names, in the form the macro
    /// `candidates!` of `crates/tools/sortnet-select` takes (`docs/design-rules.md`
    /// rule 9).
    #[test]
    fn every_candidate_gets_a_name_of_its_own() {
        let function = function();
        let listing = "sortnet_lower_two_u32_desc:\n\tret\n";
        let (avx2, variants) = crate::fixtures::at_feature_set(&function, "avx2");
        let build = FeatureSetBuild::of_listings(avx2, &variants[0], &[listing, listing]);
        let (listings, list) = files(&[(&function, &build)]);
        assert!(listings.contains("sortnet_lower_two_u32_desc_avx2_candidate0:\n"));
        assert!(listings.contains("sortnet_lower_two_u32_desc_avx2_candidate1:\n"));
        assert_eq!(
            list,
            "candidates! {\n    sortnet_lower_two_u32_desc, avx2, Avx2, u32, 2, Descending, \
             [sortnet_lower_two_u32_desc_avx2_candidate0, sortnet_lower_two_u32_desc_avx2_candidate1];\n}\n"
        );
    }

    /// The output gives each timed function the times of the function in candidate
    /// order. An output that leaves out a candidate, lists candidates out of order,
    /// or names a function that the rows do not hold cannot be trusted.
    #[test]
    fn the_output_gives_every_candidate_in_order() {
        let function = function();
        let (avx2, variants) = crate::fixtures::at_feature_set(&function, "avx2");
        let build = FeatureSetBuild::of_listings(avx2, &variants[0], &["a", "b"]);
        let rows = [(&function, &build)];
        let output = |lines: &str| format!("function,feature_set,candidate,min_ns\n{lines}");
        let row = |candidate: usize, ns: &str| {
            format!("sortnet_lower_two_u32_desc,avx2,{candidate},{ns}\n")
        };
        let times = parse(&output(&(row(0, "9.500") + &row(1, "7.250"))), &rows).unwrap();
        assert_eq!(times[&0], [9.5, 7.25]);
        assert!(parse(&output(""), &rows).unwrap().is_empty());
        assert!(parse(&output(&row(0, "9.500")), &rows).is_err());
        assert!(parse(&output(&row(1, "9.500")), &rows).is_err());
        assert!(parse(&output(&row(0, "9.500")), &[]).is_err());
        assert!(parse("", &rows).is_err());
    }
}
