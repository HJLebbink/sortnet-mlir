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
use crate::catalog::Form;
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
    let processes = bench::in_turns(layouts.programs(), |program, turn| {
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

/// `link_name` returns the name of the candidate `candidate` of `symbol` at the feature
/// set `feature_set`, in the form `form`, written by the ordering method `method` and
/// asked to stand at the alignment `align`. The name differs from every name that the
/// crate `sortnet-mlir` defines, because the names of the crate end in the crate version.
/// The three asks of one listing are three functions of one assembly, so the ask is part
/// of the name: the same code at two starts would else be one name for two timings.
fn link_name(
    symbol: &str,
    feature_set: &str,
    form: Form,
    candidate: usize,
    method: &str,
    align: listing::Align,
) -> String {
    format!(
        "{symbol}_{feature_set}_{}_c{candidate}_{method}_a{}",
        form.name(),
        align.word()
    )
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
        let timed = build.timed_rows(*form);
        let (front, _) = function.front().unwrap_or((0, 0));
        let links: Vec<String> = timed
            .iter()
            .map(|row| {
                link_name(
                    symbol,
                    feature_set.name,
                    *form,
                    row.candidate,
                    row.method.word(),
                    row.align,
                )
            })
            .collect();
        // The timing program builds for the baseline CPU of the target, so a feature set
        // such as SVE2 asks the assembler for the extension of the feature set, as the
        // build script of the crate of the feature set does.
        let extension = build_script::arch_extension(feature_set).unwrap_or_default();
        for (row, link) in timed.iter().zip(&links) {
            let built = &build.form(*form)[row.candidate];
            let listing = built
                .listings
                .iter()
                .find(|listing| listing.method == row.method)
                .expect("a timed row names a listing of its candidate");
            listings.push_str(&extension);
            // The x86 listings are COFF, the object format of the Windows build of the
            // timing program, and the Arm listings are ELF.
            let text =
                listing::clean_for(&listing.raw, &built.name, link, feature_set.arch, row.align);
            for line in text.lines() {
                if !coff {
                    if let Some(section) = listing::elf_section(line) {
                        listings.push_str(&section);
                        listings.push('\n');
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
    let index: BTreeMap<(&str, &str, &str), usize> = rows
        .iter()
        .enumerate()
        .map(|(at, (function, build, form))| {
            (
                (
                    function.symbol.as_str(),
                    build.feature_set.name,
                    form.name(),
                ),
                at,
            )
        })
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

    /// Every timed listing of a candidate defines one link name per ask of the listing, and
    /// the list names the function, the feature set, the form, the token of the feature
    /// set, the element type, `none` for the type of a carried value, the length, the order,
    /// the two parts of the form that splits an array, and the link names, in the form the
    /// macro `candidates!` of `crates/tools/sortnet-select` takes (`docs/design-rules.md`
    /// rule 9).
    #[test]
    fn every_timed_listing_gets_a_name_of_its_own() {
        let function = function();
        let listing = "sortnet_lower_two_u32_desc:\n\tret\n";
        let (avx2, variants) = crate::fixtures::at_feature_set(&function, "avx2");
        let build = FeatureSetBuild::of_named_listings(
            avx2,
            &variants[0],
            "sortnet_lower_two_u32_desc",
            &[listing, listing],
        );
        let (listings, list) = files(&[(&function, &build, Form::Aligned)]);
        for candidate in ["c0", "c1"] {
            for ask in ["a64", "a32", "a16"] {
                let name =
                    format!("sortnet_lower_two_u32_desc_avx2_aligned_{candidate}_plain_{ask}");
                assert!(
                    listings.contains(&format!("{name}:\n")),
                    "the listing of the candidate at the {ask} ask names itself {name}: \
                     {listings}"
                );
            }
        }
        assert_eq!(
            list,
            "candidates! {\n    sortnet_lower_two_u32_desc, avx2, aligned, Avx2, u32, none, 2, \
             Descending, 0, [sortnet_lower_two_u32_desc_avx2_aligned_c0_plain_a64, \
             sortnet_lower_two_u32_desc_avx2_aligned_c0_plain_a32, \
             sortnet_lower_two_u32_desc_avx2_aligned_c0_plain_a16, \
             sortnet_lower_two_u32_desc_avx2_aligned_c1_plain_a64, \
             sortnet_lower_two_u32_desc_avx2_aligned_c1_plain_a32, \
             sortnet_lower_two_u32_desc_avx2_aligned_c1_plain_a16];\n}\n"
        );
    }

    /// The three names of one listing are the same code at three starts: the line above the
    /// label of each asks the assembler for the start that the name carries, which is what
    /// the timing of design decision D22 compares.
    #[test]
    fn the_three_names_of_a_listing_ask_three_starts() {
        let function = function();
        let listing = "sortnet_lower_two_u32_desc:\n\tret\n";
        let (avx2, variants) = crate::fixtures::at_feature_set(&function, "avx2");
        let build = FeatureSetBuild::of_named_listings(
            avx2,
            &variants[0],
            "sortnet_lower_two_u32_desc",
            &[listing],
        );
        let (listings, _) = files(&[(&function, &build, Form::Aligned)]);
        for align in listing::Align::ALL {
            let asked = format!(
                "sortnet_lower_two_u32_desc_avx2_aligned_c0_plain_a{}:\n",
                align.word()
            );
            let at = listings
                .find(&asked)
                .unwrap_or_else(|| panic!("no listing at the {} ask: {listings}", align.word()));
            let above = listings[..at]
                .lines()
                .next_back()
                .expect("a label stands below a line");
            assert_eq!(above, align.directive());
        }
    }

    /// A row of the key-value family of design decision D18 names the type of a carried value
    /// beside the type of a key, which is the word that lets the timing program take the two
    /// arrays of the caller instead of the one array of a value sort (`docs/design-rules.md`
    /// rule 9).
    #[test]
    fn a_key_value_row_names_the_type_of_a_carried_value() {
        let function = crate::fixtures::key_values()
            .iter()
            .find(|function| function.symbol == "sortnet_kv_i32_u32_32_asc")
            .expect("the family holds the key-value function of 32 keys of i32 and values of u32");
        let (neon, variants) = crate::fixtures::at_feature_set(function, "neon");
        let build = FeatureSetBuild::of_named_listings(
            neon,
            &variants[0],
            "sortnet_kv_i32_u32_32_asc_neon",
            &["a", "b"],
        );
        let (_, list) = files(&[(function, &build, Form::Aligned)]);
        assert_eq!(
            list,
            "candidates! {\n    sortnet_kv_i32_u32_32_asc, neon, aligned, Neon, i32, u32, 32, \
             Ascending, 16, [sortnet_kv_i32_u32_32_asc_neon_aligned_c0_plain_a64, \
             sortnet_kv_i32_u32_32_asc_neon_aligned_c0_plain_a32, \
             sortnet_kv_i32_u32_32_asc_neon_aligned_c0_plain_a16, \
             sortnet_kv_i32_u32_32_asc_neon_aligned_c1_plain_a64, \
             sortnet_kv_i32_u32_32_asc_neon_aligned_c1_plain_a32, \
             sortnet_kv_i32_u32_32_asc_neon_aligned_c1_plain_a16];\n}\n"
        );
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
    /// the order of [`FeatureSetBuild::timed_rows`], which holds the three asks of every
    /// listing. An output that leaves out a listing, lists listings out of order, or names a
    /// function that the rows do not hold cannot be trusted.
    #[test]
    fn the_output_gives_every_listing_in_order() {
        let function = function();
        let (avx2, variants) = crate::fixtures::at_feature_set(&function, "avx2");
        let build = FeatureSetBuild::of_listings(avx2, &variants[0], &["a", "b"]);
        let rows = [(&function, &build, Form::Aligned)];
        let output = |lines: &str| format!("function,feature_set,form,row,min_ns\n{lines}");
        let row =
            |row: usize, ns: &str| format!("sortnet_lower_two_u32_desc,avx2,aligned,{row},{ns}\n");
        // The two listings of the candidate list, each of them at every ask of the timing.
        let every = build.timed_rows(Form::Aligned).len();
        assert_eq!(every, 2 * listing::Align::ALL.len());
        let full: String = (0..every).map(|at| row(at, "9.500")).collect();
        let times = parse(&output(&full), &rows).unwrap();
        assert_eq!(times[&0], vec![9.5; every]);
        assert!(parse(&output(""), &rows).unwrap().is_empty());
        let short: String = (0..every - 1).map(|at| row(at, "9.500")).collect();
        assert!(
            parse(&output(&short), &rows).is_err(),
            "a program that leaves a listing out timed too little"
        );
        let ahead: String = std::iter::once(row(1, "9.500"))
            .chain((0..every).map(|at| row(at, "9.500")))
            .collect();
        assert!(
            parse(&output(&ahead), &rows).is_err(),
            "the rows of a function follow one another"
        );
        assert!(parse(&output(&row(0, "9.500")), &[]).is_err());
        assert!(parse("", &rows).is_err());
    }
}
