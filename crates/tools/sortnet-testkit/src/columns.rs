//! The columns of the CSV that the benchmark program prints and `cargo xtask bench`
//! stores. The two programs share the list through this crate because neither can depend
//! on the other: `cargo xtask bench` builds the benchmark program, and that build needs
//! the lists `cargo xtask gen` has written.
//!
//! A column has one name, [`Column::name`], and two lists say who writes which of them.
//! [`MEASURED`] is what a run times and the line it prints, and [`STORED`] is the file of
//! rows, which adds the columns of [`RUN_FACTS`] that describe the run itself. A
//! reader asks for the field of a row by its column and never by its place, so
//! a column that joins the lists moves the header and the reader together, and the printed
//! table cannot keep its headings over the times of another column (rule 9 of
//! `docs/design-rules.md`).

use crate::timing::Report;

/// One column of the benchmark CSV.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Column {
    /// The element type of the array a row sorts.
    Element,
    /// The count of values of that array.
    Size,
    /// The order the row sorts in.
    Order,
    /// The code the row timed, named by the CPU feature set whose listing it calls.
    Implementation,
    /// The mode the row was timed in.
    Mode,
    /// The fastest time of the row, in nanoseconds. [`Column::Processes`] tells whether a
    /// time of the row belongs to one repetition or to one process.
    MinNs,
    /// The middle time of the row.
    MedianNs,
    /// The mean of the times of the row.
    MeanNs,
    /// The sample standard deviation of the times of the row.
    SdNs,
    /// The commit the run was built from.
    Commit,
    /// The LLVM release that lowered the listings the run timed.
    Llvm,
    /// The processor that ran the timing.
    Cpu,
    /// The date of the run.
    Date,
    /// The processes behind the four times of a stored row. One process gives the times of
    /// the repetitions, and several processes give one time each, the fastest repetition of
    /// the process.
    Processes,
}

impl Column {
    /// `name` returns the text the header line holds for the column.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Element => "element",
            Self::Size => "size",
            Self::Order => "order",
            Self::Implementation => "implementation",
            Self::Mode => "mode",
            Self::MinNs => "min_ns",
            Self::MedianNs => "median_ns",
            Self::MeanNs => "mean_ns",
            Self::SdNs => "sd_ns",
            Self::Commit => "commit",
            Self::Llvm => "llvm",
            Self::Cpu => "cpu",
            Self::Date => "date",
            Self::Processes => "processes",
        }
    }
}

/// The columns that a run measures, in the order of the printed line: five columns that name
/// a row, then the four times of the row. A results file adds the columns of [`RUN_FACTS`].
pub const MEASURED: [Column; 9] = [
    Column::Element,
    Column::Size,
    Column::Order,
    Column::Implementation,
    Column::Mode,
    Column::MinNs,
    Column::MedianNs,
    Column::MeanNs,
    Column::SdNs,
];

/// The columns of a results file: the columns of [`MEASURED`], then the columns of
/// [`RUN_FACTS`] that describe the run.
pub const STORED: [Column; MEASURED.len() + RUN_FACTS.len()] = {
    let mut stored = [Column::Element; MEASURED.len() + RUN_FACTS.len()];
    let mut at = 0;
    while at < MEASURED.len() {
        stored[at] = MEASURED[at];
        at += 1;
    }
    while at < stored.len() {
        stored[at] = RUN_FACTS[at - MEASURED.len()];
        at += 1;
    }
    stored
};

/// The columns that identify a measurement. A results file holds one row for each set of
/// them, and a second row of the same set takes the place of the first.
pub const KEY: [Column; 5] = [
    Column::Element,
    Column::Size,
    Column::Order,
    Column::Implementation,
    Column::Mode,
];

/// The columns that describe a run rather than a measurement, in the order a results file
/// holds them after those of [`MEASURED`]. `cargo xtask bench` writes them; the program it
/// runs prints none of them.
pub const RUN_FACTS: [Column; 5] = [
    Column::Commit,
    Column::Llvm,
    Column::Cpu,
    Column::Date,
    Column::Processes,
];

/// `header` returns the comma-joined header line of `columns`.
pub fn header(columns: &[Column]) -> String {
    columns
        .iter()
        .map(|column| column.name())
        .collect::<Vec<_>>()
        .join(",")
}

/// `names` returns the names of `columns`, as [`printed_rows`] and [`stored_rows`] take
/// the names.
pub fn names<const N: usize>(columns: &[Column; N]) -> [&'static str; N] {
    columns.map(Column::name)
}

/// `printed_rows` reads a table that a timing program printed: a header line, then one line
/// for each row. Each row comes back with the columns `wanted`, in that order. The columns
/// are found by the names in the header line, so a column that a program moves cannot come
/// to stand under the heading of another column (rule 9 of `docs/design-rules.md`).
pub fn printed_rows(text: &str, wanted: &[&str]) -> Result<Vec<Vec<String>>, String> {
    let mut lines = text.lines();
    let header: Vec<&str> = lines
        .next()
        .ok_or("the timing program printed nothing")?
        .split(',')
        .collect();
    let places = wanted
        .iter()
        .map(|column| {
            header
                .iter()
                .position(|name| name == column)
                .ok_or(format!("the timing program printed no column {column}"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    lines
        .map(|line| {
            let fields: Vec<&str> = line.split(',').collect();
            if fields.len() != header.len() {
                return Err(format!("the timing program printed a broken row: {line}"));
            }
            Ok(places.iter().map(|&at| fields[at].to_string()).collect())
        })
        .collect()
}

/// `stored_rows` reads a results file. The header line has to name exactly `columns`, so a
/// reader never takes a column for another column.
pub fn stored_rows(text: &str, columns: &[&str]) -> Result<Vec<Vec<String>>, String> {
    let mut lines = text.lines();
    let header = lines.next().unwrap_or_default();
    let wanted = columns.join(",");
    if header != wanted {
        return Err(format!(
            "the header line is {header:?}, not {wanted:?}. Rename the file, so that a new one starts."
        ));
    }
    lines
        .map(|line| {
            let row: Vec<String> = line.split(',').map(str::to_string).collect();
            if row.len() == columns.len() {
                Ok(row)
            } else {
                Err(format!(
                    "a row has {} columns, not {}: {line}",
                    row.len(),
                    columns.len()
                ))
            }
        })
        .collect()
}

/// `stored_text` returns the text of a results file of `columns` that holds `rows`.
pub fn stored_text<'a>(
    columns: &[&str],
    rows: impl IntoIterator<Item = &'a Vec<String>>,
) -> String {
    let mut text = columns.join(",") + "\n";
    for row in rows {
        text.push_str(&row.join(","));
        text.push('\n');
    }
    text
}

/// `position` returns the place of `column` in the list `order`, and `None` while that
/// list holds no such column.
pub fn position(order: &[Column], column: Column) -> Option<usize> {
    order.iter().position(|&here| here == column)
}

/// `field` returns the field of `row` that holds `column`, where `row` holds the columns
/// of `order` in that order. It answers `None` for a list that names no such column and
/// for a row too short to hold it, which is how a reader reports a file whose columns
/// moved rather than reading the time of another column.
pub fn field<'a>(row: &'a [String], order: &[Column], column: Column) -> Option<&'a str> {
    position(order, column).and_then(|at| row.get(at).map(String::as_str))
}

/// `listing_implementation` returns the `implementation` column of a row that times the
/// listing of the CPU feature set named `feature_set`: the word the generated lists carry
/// for that feature set, after the name of the program that prints the row.
pub fn listing_implementation(feature_set: &str) -> String {
    format!("sortnet-{feature_set}")
}

/// `printed_row` returns the line a run prints for one measured row: the five columns that
/// name it, then the four times of `report`, in the order of [`MEASURED`]. The header of the
/// run comes from the same list, so a run cannot fill its line in another order than the one
/// its headings name.
pub fn printed_row(
    element: &str,
    size: usize,
    order: &str,
    implementation: &str,
    mode: &str,
    report: &Report,
) -> String {
    let times = times(report).join(",");
    format!("{element},{size},{order},{implementation},{mode},{times}")
}

/// `times` returns the last four columns of [`MEASURED`] for `report`.
pub fn times(report: &Report) -> [String; 4] {
    [report.fastest, report.middle, report.mean, report.sd].map(|time| format!("{time:.3}"))
}

/// `long_times` returns the last seven columns of a row of the programs `longsort` and
/// `kvlongsort`: the fastest and the middle time, the mean and the standard deviation, the
/// spread, the fastest time per value of the `count` values of the row, and `note`. The
/// times keep two decimals, because a sort of 16 values takes a few nanoseconds.
pub fn long_times(report: &Report, count: u32, note: &str) -> String {
    format!(
        "{:.2},{:.2},{:.2},{:.2},{:.2},{:.3},{note}",
        report.fastest,
        report.middle,
        report.mean,
        report.sd,
        report.spread,
        report.fastest / f64::from(count),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The line a run prints holds the nine columns of a measured row, in the order that
    /// `bench/README.md` explains and a spreadsheet reads.
    #[test]
    fn the_printed_columns_are_those_of_a_measured_row() {
        assert_eq!(
            header(&MEASURED),
            "element,size,order,implementation,mode,min_ns,median_ns,mean_ns,sd_ns"
        );
    }

    /// The line of a results file holds the measured columns and the columns that describe
    /// the run. A file that starts with another line is of an older set of columns, and
    /// `cargo xtask bench` says so rather than read it.
    #[test]
    fn the_stored_columns_are_those_of_a_results_file() {
        assert_eq!(
            header(&STORED),
            "element,size,order,implementation,mode,min_ns,median_ns,mean_ns,sd_ns,\
             commit,llvm,cpu,date,processes"
        );
    }

    /// A results file keeps the measured columns first and in the order a run prints
    /// them, so the run that stores a row copies its line and adds the facts of the run.
    #[test]
    fn the_measured_columns_stand_at_the_front_of_a_results_file() {
        assert_eq!(&MEASURED[..], &STORED[..MEASURED.len()]);
        assert_eq!(&RUN_FACTS[..], &STORED[MEASURED.len()..]);
    }

    /// The columns that identify a measurement are the first columns of a row, and the
    /// row of a run is keyed by them alone.
    #[test]
    fn the_key_columns_are_the_first_columns_of_a_row() {
        assert_eq!(&KEY[..], &STORED[..KEY.len()]);
        assert!(KEY.len() < MEASURED.len());
    }

    /// No column stands twice in a list, so a reader that looks one up cannot find it at
    /// two places of one row.
    #[test]
    fn no_column_stands_twice_in_a_list() {
        for columns in [&MEASURED[..], &STORED[..], &KEY[..], &RUN_FACTS[..]] {
            for (at, column) in columns.iter().enumerate() {
                assert!(!columns[..at].contains(column), "{column:?} stands twice");
            }
        }
    }

    /// A field is found by its column: a row read against the list it was written for
    /// gives its own time, and the same row read against a list that names no such column
    /// gives nothing.
    #[test]
    fn a_field_is_found_by_its_column() {
        let row = (0..STORED.len())
            .map(|at| at.to_string())
            .collect::<Vec<String>>();
        assert_eq!(field(&row, &STORED, Column::MinNs), Some("5"));
        assert_eq!(field(&row, &STORED, Column::Date), Some("12"));
        assert_eq!(field(&row, &KEY, Column::MinNs), None);
        assert_eq!(field(&row[..3], &STORED, Column::MinNs), None);
    }

    /// The name of a listing row is the word of its CPU feature set after the name of the
    /// program, which is how the printed table matches a column with the rows of that
    /// feature set.
    #[test]
    fn a_listing_row_names_its_feature_set_after_the_program() {
        assert_eq!(listing_implementation("avx512"), "sortnet-avx512");
    }

    /// The line a run prints holds one field for every column of [`MEASURED`], and a reader
    /// that looks a field up by its column finds the value the row was built with, so the
    /// headings of a run cannot stand over the times of another column (rule 9).
    #[test]
    fn a_printed_row_holds_one_field_for_every_measured_column() {
        let report = Report {
            fastest: 1.5,
            middle: 2.5,
            mean: 3.5,
            sd: 4.5,
            spread: 3.0,
        };
        let line = printed_row("u32", 16, "ascending", "sortnet-avx512", "latency", &report);
        let row = line.split(',').map(str::to_string).collect::<Vec<String>>();
        assert_eq!(row.len(), MEASURED.len(), "{line}");
        for (column, wanted) in [
            (Column::Element, "u32"),
            (Column::Size, "16"),
            (Column::Order, "ascending"),
            (Column::Implementation, "sortnet-avx512"),
            (Column::Mode, "latency"),
            (Column::MinNs, "1.500"),
            (Column::MedianNs, "2.500"),
            (Column::MeanNs, "3.500"),
            (Column::SdNs, "4.500"),
        ] {
            assert_eq!(field(&row, &MEASURED, column), Some(wanted), "{column:?}");
        }
    }
}
