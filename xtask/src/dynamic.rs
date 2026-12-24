//! The timing step of `cargo xtask search` (design decision D22).
//!
//! [`files`] makes a listing of every candidate of every form the run times, where the
//! listing renames the candidate to a link name of the candidate's own. [`files`] also
//! makes the list of candidates that the program `crates/tools/sortnet-select` reads.
//! The search writes both texts into `generated/select/`, and `cargo xtask gen` keeps the
//! two files empty. [`time`] then builds the timing program in several layouts, runs the
//! builds in turns on one core, and reads the time per call of each candidate. The program
//! times only the feature sets that the processor has, and only the rows that the form of
//! its call can make.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

use sortnet_testkit::timing;

use crate::bench::{self, Layouts};
use crate::build_script;
use crate::generation::TimingRow;
use crate::listing;

/// The package of the timing program.
const PACKAGE: &str = "sortnet-select";

/// The columns that the timing program prints, in printed order. The `row` column is the
/// index of the timed listing within the rows of one function, feature set and form, the
/// order [`crate::generation::FeatureSetBuild::timed_rows`] writes.
const HEADER: &str = "function,feature_set,form,row,min_ns";

/// `time` returns the time per call of each candidate, in nanoseconds, for every entry of
/// `rows` that the processor runs, by the index of the entry. The search command has
/// written the files of [`files`]. The timing program runs in several layouts and several
/// processes (design decision D9), and the time of a candidate is the middle of the times
/// of the processes. `core` names the logical processor of the timing program, as
/// [`crate::bench::run_pinned`] takes the number.
pub(crate) fn time(
    root: &Path,
    rows: &[TimingRow],
    core: Option<u32>,
) -> Result<BTreeMap<usize, Vec<f64>>, String> {
    let layouts = Layouts::build(root, &crate::target_dir(root), PACKAGE, PACKAGE, &[])?;
    let processes = bench::in_turns(&layouts.programs, |program, turn| {
        let seed = ["--seed".to_string(), turn.seed.to_string()];
        parse(&bench::run_pinned(root, program, &seed, core)?, rows)
    })?;
    Ok(middles(&processes))
}

/// `middles` returns the times of the first of `processes`, each replaced by the middle of
/// the times that the processes give the candidate. [`parse`] holds every process to the
/// rows of the run, so the processes hold equal keys and lists of equal lengths.
fn middles(processes: &[BTreeMap<usize, Vec<f64>>]) -> BTreeMap<usize, Vec<f64>> {
    let mut times = processes.first().cloned().unwrap_or_default();
    for (index, list) in &mut times {
        for (candidate, time) in list.iter_mut().enumerate() {
            let mut every: Vec<f64> = processes
                .iter()
                .map(|process| process[index][candidate])
                .collect();
            every.sort_by(f64::total_cmp);
            *time = timing::middle(&every);
        }
    }
    times
}

/// `build` builds the release of the timing program of the package `sortnet-select`,
/// which assembles the candidate listings that [`files`] wrote into
/// `generated/select/`. A run that times nothing still calls this, to answer whether the
/// candidates of the run assemble and link beside the program.
pub(crate) fn build(root: &Path) -> Result<(), String> {
    bench::build_release(root, PACKAGE, &[])
}

/// `files` returns the text of `candidates.s`, every candidate listing renamed to the
/// link name of the candidate, and of `candidates.rs`, one row of the macro `candidates!`
/// per function, feature set and form. A row names the function, the feature set, the
/// form, the capability token of the feature set, the element type, the type of a carried
/// value or `none`, the length, the order, the two parts of the form that splits an array,
/// and the link names. The type of a carried value says that a listing of the key-value
/// family of design decision D18 takes the values that stand beside the keys, and `none`
/// says that a value sort takes the one array of its caller. The timing program runs on
/// the machine that ran the generator, so the listings take the lines of that machine's
/// object format, as the build script of a feature set crate does for the target of the
/// crate (design decision D6). The listings of `llc` are COFF, and a program that the ELF
/// assembler builds takes neither the `.seh_` lines of Windows unwind information nor the
/// COFF line that opens a function in a section of the function's own.
pub(crate) fn files(rows: &[TimingRow]) -> (String, String) {
    let mut listings = String::new();
    let mut list = String::from("candidates! {\n");
    let coff = cfg!(windows);
    for (function, build, form) in rows {
        let symbol = &function.symbol;
        let feature_set = build.feature_set;
        let (front, _) = function.front().unwrap_or((0, 0));
        // The timing program builds for the baseline CPU of the target, so a feature set
        // such as SVE2 asks the assembler for the extension of the feature set, as the
        // build script of the crate of the feature set does.
        let extension = build_script::arch_extension(feature_set).unwrap_or_default();
        let mut links = Vec::new();
        for row in build.timed_rows(*form) {
            // One listing at three alignments is three functions of one assembly, so the
            // alignment is part of the name. A name of the crate `sortnet-mlir` ends in the
            // crate version, so no name of the crate equals a name of a candidate.
            let link = format!(
                "{symbol}_{}_{}_c{}_{}_a{}",
                feature_set.name,
                form.name(),
                row.candidate,
                row.method.word(),
                row.align.word()
            );
            let built = &build.form(*form)[row.candidate];
            let listing = built
                .listings
                .iter()
                .find(|listing| listing.method == row.method)
                .expect("a timed row names a listing of its candidate");
            listings.push_str(&extension);
            // The x86 listings are COFF, the object format of the Windows build of the
            // timing program, and the Arm listings are ELF.
            let text = listing::clean_for(
                &listing.raw,
                &built.name,
                &link,
                feature_set.arch,
                row.align,
            );
            let unwind = |line: &&str| line.trim_start().starts_with(".seh_");
            for line in text.lines().filter(|line| coff || !unwind(line)) {
                let section = if coff {
                    None
                } else {
                    listing::elf_section(line)
                };
                listings.push_str(section.as_deref().unwrap_or(line));
                listings.push('\n');
            }
            links.push(link);
        }
        // Writing to a String cannot fail. The type of a carried value stands between the
        // type of a key and the length, or `none` stands there for a value sort, which
        // takes the one array of a caller.
        let carried = function.carried().map_or("none", |carried| carried.name());
        let _ = writeln!(
            list,
            "    {symbol}, {}, {}, {}, {}, {carried}, {}, {:?}, {front}, [{}];",
            feature_set.name,
            form.name(),
            feature_set.token,
            function.element().name(),
            function.length(),
            function.order,
            links.join(", ")
        );
    }
    list.push_str("}\n");
    (listings, list)
}

/// `parse` reads the output of the timing program. Each function, feature set and form
/// must list all of the rows of the run, in order.
fn parse(output: &str, rows: &[TimingRow]) -> Result<BTreeMap<usize, Vec<f64>>, String> {
    let mut index = BTreeMap::new();
    for (at, (function, build, form)) in rows.iter().enumerate() {
        let key = (
            function.symbol.as_str(),
            build.feature_set.name,
            form.name(),
        );
        index.insert(key, at);
    }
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
        let [function, feature_set, form, row, ns] = fields.as_slice() else {
            return Err(problem("a line without five columns"));
        };
        let &at = index
            .get(&(*function, *feature_set, *form))
            .ok_or_else(|| problem("a function it was not given"))?;
        let entry = times.entry(at).or_default();
        if (*row).parse() != Ok(entry.len()) {
            return Err(problem("a row out of order"));
        }
        let ns = ns.parse().map_err(|_| problem("no time"))?;
        entry.push(ns);
    }
    for (&at, list) in &times {
        let (function, build, form) = rows[at];
        if list.len() != build.timed_rows(form).len() {
            return Err(format!(
                "the timing program left out listings of {} at {} in the {} form",
                function.symbol,
                build.feature_set.name,
                form.name()
            ));
        }
    }
    Ok(times)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::{Form, Order, two};
    use crate::fixtures::{at_feature_set, find, key_values};
    use crate::generation::FeatureSetBuild;
    use crate::listing::Align;

    /// Without rows the list is the empty macro call that the timing program
    /// compiles when nothing is timed.
    #[test]
    fn no_rows_make_an_empty_list() {
        assert_eq!(
            files(&[]),
            (String::new(), "candidates! {\n}\n".to_string())
        );
    }

    /// Every listing of a candidate stands under one name per alignment, and the line above
    /// the name asks the assembler for the alignment that the name carries, which is what the
    /// timing of design decision D22 compares. The list names the function, the feature set,
    /// the form, the token of the feature set, the type of a key, the type of a carried value
    /// or `none`, the length, the order, the first part of the form that splits an array, and
    /// the names of the listings, as the macro `candidates!` of `crates/tools/sortnet-select`
    /// takes a row (`docs/design-rules.md` rule 9).
    #[test]
    fn every_timed_listing_gets_a_name_of_its_own() {
        for (function, name, row) in [
            (
                &two(Order::Descending),
                "avx2",
                "sortnet_lower_two_u32_desc, avx2, aligned, Avx2, u32, none, 2, Descending, 0",
            ),
            (
                find(key_values(), "sortnet_kv_i32_u32_32_asc"),
                "neon",
                "sortnet_kv_i32_u32_32_asc, neon, aligned, Neon, i32, u32, 32, Ascending, 16",
            ),
        ] {
            let symbol = &function.symbol;
            let listing = format!("{symbol}:\n\tret\n");
            let (feature_set, variants) = at_feature_set(function, name);
            let mut build =
                FeatureSetBuild::of_listings(feature_set, &variants[0], &[&listing, &listing]);
            for built in build.forms.get_mut(Form::Aligned) {
                built.name = symbol.clone();
            }
            let (listings, list) = files(&[(function, &build, Form::Aligned)]);
            let mut links = Vec::new();
            for candidate in 0..2 {
                for align in Align::ALL {
                    let word = align.word();
                    let link = format!("{symbol}_{name}_aligned_c{candidate}_plain_a{word}");
                    let opened = format!("{}\n{link}:\n", align.directive());
                    assert!(listings.contains(&opened), "{opened}{listings}");
                    links.push(link);
                }
            }
            let links = links.join(", ");
            assert_eq!(list, format!("candidates! {{\n    {row}, [{links}];\n}}\n"));
        }
    }

    /// The time of a candidate is the middle over the processes, so one slow process moves
    /// no candidate.
    #[test]
    fn one_slow_process_moves_no_candidate() {
        let process = |first: f64, second: f64| BTreeMap::from([(3, vec![first, second])]);
        let processes = [process(5.0, 7.0), process(50.0, 70.0), process(5.2, 6.8)];
        assert_eq!(middles(&processes), process(5.2, 7.0));
        assert!(middles(&[]).is_empty());
    }

    /// The output gives each timed function the times of the listings of the function in
    /// the order of [`FeatureSetBuild::timed_rows`], which holds two listings at three
    /// alignments here. An output that leaves out a listing, lists listings out of order, or
    /// names a function that the rows do not hold cannot be trusted.
    #[test]
    fn the_output_gives_every_listing_in_order() {
        let function = two(Order::Descending);
        let (avx2, variants) = at_feature_set(&function, "avx2");
        let build = FeatureSetBuild::of_listings(avx2, &variants[0], &["a", "b"]);
        let rows = [(&function, &build, Form::Aligned)];
        let output = |rows: &[usize]| {
            let mut text = "function,feature_set,form,row,min_ns\n".to_string();
            for row in rows {
                text += &format!("sortnet_lower_two_u32_desc,avx2,aligned,{row},9.500\n");
            }
            text
        };
        let times = parse(&output(&[0, 1, 2, 3, 4, 5]), &rows).unwrap();
        assert_eq!(times, BTreeMap::from([(0, vec![9.5; 6])]));
        assert!(parse(&output(&[]), &rows).unwrap().is_empty());
        for wrong in [&[0, 1, 2, 3, 4][..], &[1, 0, 2, 3, 4, 5]] {
            assert!(parse(&output(wrong), &rows).is_err(), "{wrong:?}");
        }
        assert!(parse(&output(&[0]), &[]).is_err());
        assert!(parse("", &rows).is_err());
    }
}
