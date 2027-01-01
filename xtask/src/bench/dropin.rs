//! `cargo xtask bench --dropin` times the drop-in sort beside Rust's sort and the vector
//! library of the processor, on the rows that the section "Speed" of `README.md` shows
//! (design decision D9).
//!
//! The program `longsort` of `crates/tools/sortnet-bench` times the rows. The command builds
//! the program in several layouts, runs the builds in turns for each row of [`ROWS`], each
//! process pinned to one logical processor (module [`super::layouts`]), and stores the rows
//! in `bench/results/<cpu>-dropin.csv` beside the commit of the timed code. The section
//! "Speed" then shows one table for each processor of [`PROCESSORS`] whose file stands in
//! `bench/results/`.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use sortnet_testkit::columns::{long_times, printed_rows, stored_rows};
use sortnet_testkit::timing::mean_and_sd;

use super::{
    Alignment, Layouts, RESULTS_DIR, RUST_SORT, VQSORT, XSS_SORT, markdown_table, measured_table,
};

/// The rows of the tables, in the order of the tables, each as the element type, the count
/// of values, and the shape of the input, in the words of the options of `longsort`: random input of the two
/// integer widths from a short slice to a long one, two sizes of a float type, and the
/// sorted and the nearly sorted input of short slices, where a sort that reads the order
/// of the input first gains or loses most. Rust's sort reads 16 sorted values faster than
/// the drop-in sort, and the row of that input stands in the tables too.
const ROWS: [(&str, u32, &str); 13] = [
    ("u32", 16, "random"),
    ("u32", 128, "random"),
    ("u32", 1_000, "random"),
    ("u32", 1_000_000, "random"),
    ("u64", 16, "random"),
    ("u64", 128, "random"),
    ("u64", 1_000, "random"),
    ("u64", 1_000_000, "random"),
    ("f64", 128, "random"),
    ("f64", 1_000_000, "random"),
    ("u32", 16, "sorted"),
    ("u32", 128, "sorted"),
    ("u32", 128, "nearly-sorted"),
];

/// The implementation `longsort` names the drop-in sort with.
const DROP_IN: &str = "dropin";

/// The processors whose tables the section "Speed" shows, by the name of the results file
/// of the processor, beside the `implementation` column of the vector library of the
/// architecture and the name of the library as a reader knows the library. The section
/// shows the processors that the project is timed on, whatever machine writes the section.
const PROCESSORS: [(&str, &str, &str); 2] = [
    ("xeon-w5-2455x", XSS_SORT, "x86-simd-sort"),
    ("cortex-x925", VQSORT, "Highway VQSort"),
];

/// The columns of a results file of the drop-in sort: the columns that `longsort` prints,
/// then the commit of the timed code, the release of LLVM that generated the code, the
/// processor of the run, and the processes behind the times. A results file names no date:
/// the commit says which code a time belongs to.
const STORED: [&str; 16] = [
    "element",
    "size",
    "shape",
    "implementation",
    "order",
    "min_ns",
    "median_ns",
    "mean_ns",
    "sd_ns",
    "spread",
    "ns_per_value",
    "note",
    "commit",
    "llvm",
    "cpu",
    "processes",
];

/// The count of columns that `longsort` prints. The facts of the run follow.
const PRINTED: usize = STORED.len() - 4;

/// The columns that name the measurement of a row. A new row with the values of the key
/// columns of a stored row replaces the stored row.
const KEY: [&str; 5] = ["element", "size", "shape", "implementation", "order"];

/// The rows of a results file by the values of the columns of [`KEY`].
type Results = BTreeMap<Vec<String>, Vec<String>>;

/// The facts of a run that a stored row carries beside the printed columns, in the order
/// of the columns of [`STORED`]. The count of processes follows the facts.
pub(super) struct Facts {
    pub(super) commit: String,
    pub(super) llvm: String,
    pub(super) cpu: String,
}

/// `run` times every row of [`ROWS`] with `repetitions` timed blocks in each process, stores
/// the rows in the results file of the processor, and returns the path of that file
/// relative to `root`.
pub(super) fn run(root: &Path, repetitions: u32, facts: &Facts) -> Result<String, String> {
    let target = crate::target_dir(root);
    let light = ["--no-default-features"];
    let layouts = Layouts::build(root, &target, "sortnet-bench", "longsort", &light)?;
    let processes = super::in_turns(&layouts.programs, |program, turn| {
        let mut printed = Vec::new();
        for row in ROWS {
            let options = options(row, repetitions, turn);
            let text = super::run_pinned(root, program, &options, None)?;
            printed.extend(printed_rows(&text, &STORED[..PRINTED])?);
        }
        Ok(printed)
    })?;
    let mut measured = Vec::new();
    for (mut row, report) in super::over_processes(&processes)? {
        if let Some(report) = report {
            let size = field(&row, "size").parse().unwrap_or(1);
            let note = if report.unsteady() {
                "not measured"
            } else {
                ""
            };
            let times = long_times(&report, size, note);
            row.splice(KEY.len().., times.split(',').map(str::to_string));
        }
        row.extend([facts.commit.clone(), facts.llvm.clone(), facts.cpu.clone()]);
        row.push(super::PROCESSES.to_string());
        measured.push(row);
    }
    let relative = results_file(&super::file_name(&facts.cpu));
    super::store(root, &relative, &STORED, |row| Ok(key(row)), measured)?;
    Ok(relative)
}

/// `options` returns the command line of `longsort` that times `row` in the process `turn`.
fn options(row: (&str, u32, &str), repetitions: u32, turn: super::Turn) -> Vec<String> {
    let (element, size, shape) = row;
    [
        ("--types", element.to_string()),
        ("--sizes", size.to_string()),
        ("--shapes", shape.to_string()),
        ("--orders", "ascending".to_string()),
        ("--repetitions", repetitions.to_string()),
        ("--seed", turn.seed.to_string()),
        ("--stack-offset", turn.stack.to_string()),
    ]
    .into_iter()
    .flat_map(|(option, value)| [option.to_string(), value])
    .collect()
}

/// `results_file` returns the path of the results file of the drop-in sort of the
/// processor whose results file of the plain sorts is named `name`.
fn results_file(name: &str) -> String {
    format!("{RESULTS_DIR}/{name}-dropin.csv")
}

/// `field` returns the value of `column` in `row`, a row in the order of [`STORED`].
fn field<'a>(row: &'a [String], column: &str) -> &'a str {
    let place = STORED
        .iter()
        .position(|name| *name == column)
        .expect("every column a caller names stands in STORED");
    &row[place]
}

/// `key` returns the values of the columns of [`KEY`] in `row`.
fn key(row: &[String]) -> Vec<String> {
    KEY.iter()
        .map(|column| field(row, column).to_string())
        .collect()
}

/// `parse_results` reads a results file of the drop-in sort. The header line has to name
/// the columns of [`STORED`].
fn parse_results(text: &str) -> Result<Results, String> {
    super::by_key(stored_rows(text, &STORED)?, |row| Ok(key(row)))
}

/// `readme_tables` returns one table for every processor of [`PROCESSORS`] whose results
/// file of the drop-in sort stands below `root` and holds a time of a row of [`ROWS`],
/// in that order. A results file that does not exist adds no table.
pub(super) fn readme_tables(root: &Path) -> Result<Vec<String>, String> {
    let mut tables = Vec::new();
    for (name, library, library_title) in PROCESSORS {
        let source = results_file(name);
        let Ok(text) = std::fs::read_to_string(root.join(&source)) else {
            continue;
        };
        let results = parse_results(&text).map_err(|e| format!("{source}: {e}"))?;
        tables.extend(readme_table(&results, &source, library, library_title));
    }
    Ok(tables)
}

/// `readme_table` returns the text of one table of `README.md`: a heading that names the
/// library, the processor, the commit of the timed code, the results file, and one line
/// for each row of [`ROWS`] with the mean and the standard deviation of the three sorts.
/// The library stands beside the drop-in sort, because the library is the sort that the
/// drop-in sort has to beat, and Rust's sort stands last. A time that `results` lacks
/// shows as `-`, and a file that holds no time of a row gives no table at all.
fn readme_table(
    results: &Results,
    source: &str,
    library: &str,
    library_title: &str,
) -> Option<String> {
    let mut cpus = BTreeSet::new();
    let mut commits = BTreeSet::new();
    let mut lines = Vec::new();
    for (element, size, shape) in ROWS {
        let times = [DROP_IN, library, RUST_SORT].map(|implementation| {
            let key = [
                element,
                &size.to_string(),
                shape,
                implementation,
                "ascending",
            ]
            .map(str::to_string)
            .to_vec();
            let stored = results.get(&key)?;
            let mean = field(stored, "mean_ns").parse::<f64>().ok()?;
            let sd = field(stored, "sd_ns").parse::<f64>().ok()?;
            cpus.insert(field(stored, "cpu").to_string());
            commits.insert(format!("`{}`", field(stored, "commit")));
            Some((mean, sd))
        });
        let mut cells = vec![
            format!("`{element}`"),
            grouped(size),
            shape.replace('-', " "),
        ];
        cells.extend(in_one_unit(times));
        lines.push(cells);
    }
    let columns = [
        ("Type", Alignment::Left),
        ("Values", Alignment::Right),
        ("Input", Alignment::Left),
        ("sortnet-mlir `sort_unstable`", Alignment::Right),
        (library_title, Alignment::Right),
        ("Rust `sort_unstable`", Alignment::Right),
    ];
    let title = format!("The drop-in sort against {library_title} and Rust's sort");
    let table = markdown_table(&columns, &lines);
    measured_table(&title, &cpus, &commits, source, &table)
}

/// `grouped` returns `count` with a comma between every group of three digits, as in
/// `1,000,000`.
fn grouped(count: u32) -> String {
    let digits = count.to_string();
    let mut text = String::new();
    for (place, digit) in digits.chars().enumerate() {
        if place > 0 && (digits.len() - place).is_multiple_of(3) {
            text.push(',');
        }
        text.push(digit);
    }
    text
}

/// `in_one_unit` returns the cells of the three times of one row, each the mean and the
/// standard deviation of the repetitions, with the unit behind each time. The three cells
/// of a row share one unit, the unit that writes the fastest mean with at most four digits
/// before the point, so the three times of a row compare at a glance. A time the row lacks
/// shows as `-`.
fn in_one_unit(times: [Option<(f64, f64)>; 3]) -> [String; 3] {
    let fastest = times
        .iter()
        .flatten()
        .map(|&(mean, _)| mean)
        .fold(f64::INFINITY, f64::min);
    let (scale, unit) = if fastest >= 1e7 {
        (1e6, "ms")
    } else if fastest >= 1e4 {
        (1e3, "µs")
    } else {
        (1.0, "ns")
    };
    times.map(|time| match time {
        Some((mean, sd)) => format!("{} {unit}", mean_and_sd(mean / scale, sd / scale)),
        None => "-".to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A count of values reads with a comma between the groups of three digits, which is
    /// how the text of the section "Speed" writes a count.
    #[test]
    fn a_count_reads_with_a_comma_between_groups_of_three_digits() {
        assert_eq!(grouped(16), "16");
        assert_eq!(grouped(1_000), "1,000");
        assert_eq!(grouped(1_000_000), "1,000,000");
    }

    /// The three cells of one row share the unit of the fastest time, so a row of a short
    /// slice reads in nanoseconds and a row of a million values in milliseconds.
    #[test]
    fn the_cells_of_a_row_share_the_unit_of_the_fastest_time() {
        assert_eq!(
            in_one_unit([Some((5.071, 0.012)), Some((9.5, 0.1)), None]),
            ["5.07 ± 0.01 ns", "9.50 ± 0.10 ns", "-"]
        );
        assert_eq!(
            in_one_unit([
                Some((2.0e7, 1.0e5)),
                Some((3.0e7, 2.0e5)),
                Some((9.0e6, 1.0e4))
            ]),
            [
                "20000.00 ± 100.00 µs",
                "30000.00 ± 200.00 µs",
                "9000.00 ± 10.00 µs"
            ]
        );
        assert_eq!(
            in_one_unit([
                Some((2.0e7, 1.0e5)),
                Some((3.0e7, 2.0e5)),
                Some((1.5e7, 1.0e4))
            ]),
            ["20.00 ± 0.10 ms", "30.00 ± 0.20 ms", "15.00 ± 0.01 ms"]
        );
    }

    /// The columns that name a row and the fastest time stand in front, in the places where
    /// `over_processes` of the parent module reads the name and the time of a row.
    #[test]
    fn the_name_and_the_time_of_a_row_stand_in_front() {
        assert_eq!(STORED[..KEY.len()], KEY);
        assert_eq!(STORED[KEY.len()], "min_ns");
        assert_eq!(KEY.len(), sortnet_testkit::columns::KEY.len());
    }

    /// Each process gets a seed and a place of the stack of the process, in the words of the
    /// options of `longsort`.
    #[test]
    fn a_process_gets_the_seed_and_the_stack_of_the_turn() {
        let turn = super::super::Turn { seed: 7, stack: 64 };
        assert_eq!(
            options(("u32", 16, "random"), 5, turn).join(" "),
            "--types u32 --sizes 16 --shapes random --orders ascending --repetitions 5 \
             --seed 7 --stack-offset 64"
        );
    }

    /// A row that `longsort` printed comes back in the order of the stored columns, whatever
    /// order `longsort` prints the columns in.
    #[test]
    fn a_printed_row_comes_back_in_the_order_of_the_stored_columns() {
        let printed = "size,element,shape,implementation,order,min_ns,median_ns,mean_ns,sd_ns,\
                       spread,ns_per_value,note\n\
                       16,u32,random,dropin,ascending,5.00,5.10,5.20,0.05,1.02,0.313,\n";
        let rows = printed_rows(printed, &STORED[..PRINTED]).expect("a header line and one row");
        assert_eq!(
            rows,
            [[
                "u32",
                "16",
                "random",
                "dropin",
                "ascending",
                "5.00",
                "5.10",
                "5.20",
                "0.05",
                "1.02",
                "0.313",
                "",
            ]
            .map(str::to_string)
            .to_vec()]
        );
    }

    /// A stored file reads back to the rows the file was written from, so a run that
    /// changes no time writes byte-identical text again.
    #[test]
    fn a_results_file_reads_back_to_the_rows_of_the_file() {
        let row = "u32,16,random,dropin,ascending,5.00,5.10,5.20,0.05,1.02,0.313,,abc,23.1.7,\
                   Cortex-X925,16";
        let text = format!("{}\n{row}\n", STORED.join(","));
        let results = parse_results(&text).expect("the written file reads back");
        assert_eq!(
            sortnet_testkit::columns::stored_text(&STORED, results.values()),
            text
        );
    }

    /// The README of the crate repeats the rows of the drop-in sort from the README of the
    /// repository, so a new run may not change one of the two files alone.
    #[test]
    fn the_readme_of_the_crate_repeats_rows_of_the_readme_of_the_repository() {
        let read = |path: &str| {
            crate::files::read_file(&crate::fixtures::root().join(path))
                .unwrap_or_else(|e| panic!("{e}"))
        };
        let repository = read("README.md");
        let known: Vec<&str> = repository.lines().collect();
        let of_the_crate = read("crates/sort-functions/sortnet-mlir/README.md");
        let timed: Vec<&str> = of_the_crate
            .lines()
            .filter(|line| line.starts_with("| `") && line.contains('±'))
            .collect();
        assert!(!timed.is_empty(), "the README of the crate shows no time");
        for row in timed {
            assert!(known.contains(&row), "README.md holds no row {row}");
        }
    }
}
