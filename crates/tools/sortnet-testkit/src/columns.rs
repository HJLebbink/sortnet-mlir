//! The columns of the CSV that the benchmark program prints and `cargo xtask bench`
//! stores. The two programs share the list through the crate because neither can depend
//! on the other: `cargo xtask bench` builds the benchmark program, and that build needs
//! the lists `cargo xtask gen` has written.
//!
//! A column has one name, [`Column::name`], and two lists say who writes which of the columns.
//! [`MEASURED`] is what a run times and the line that the run prints, and [`STORED`] is the
//! file of rows, which adds the columns of [`RUN_FACTS`] that describe the run itself. A
//! reader asks for the field of a row by the column of the field and never by the place of the
//! field, so a column that joins the lists moves the header and the reader together, and the
//! printed table cannot keep the heading of one column over the times of another column
//! (rule 9 of `docs/design-rules.md`).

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
    /// The code the row timed, named by the CPU feature set of the listing that the row calls.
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

/// The columns of a results file: the columns of [`MEASURED`], then the columns of
/// [`RUN_FACTS`] that describe the run.
pub const STORED: [Column; 14] = [
    Column::Element,
    Column::Size,
    Column::Order,
    Column::Implementation,
    Column::Mode,
    Column::MinNs,
    Column::MedianNs,
    Column::MeanNs,
    Column::SdNs,
    Column::Commit,
    Column::Llvm,
    Column::Cpu,
    Column::Date,
    Column::Processes,
];

/// The columns that a run measures, in the order of the printed line: the five columns of
/// [`KEY`], then the four times of the row.
pub const MEASURED: [Column; 9] = *STORED.first_chunk().unwrap();

/// The columns that identify a measurement. A results file holds one row for each set of
/// the columns, and a second row of an equal set takes the place of the first.
pub const KEY: [Column; 5] = *STORED.first_chunk().unwrap();

/// The columns that describe a run rather than a measurement. `cargo xtask bench` writes
/// the columns; the program that `bench` runs prints none of the columns.
pub const RUN_FACTS: [Column; 5] = *STORED.last_chunk().unwrap();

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
/// of `order` in that order. `field` answers `None` for a list that names no such column
/// and for a row too short to hold the column, which is how a reader reports a file whose
/// columns moved rather than reading the time of another column.
pub fn field<'a>(row: &'a [String], order: &[Column], column: Column) -> Option<&'a str> {
    position(order, column).and_then(|at| row.get(at).map(String::as_str))
}

/// `listing_implementation` returns the `implementation` column of a row that times the
/// listing of the CPU feature set named `feature_set`: the word the generated lists carry
/// for that feature set, after the name of the program that prints the row.
pub fn listing_implementation(feature_set: &str) -> String {
    format!("sortnet-{feature_set}")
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

    /// `the_columns_stand_in_the_order_of_a_results_file` checks the nine columns of a measured
    /// row in the order that `bench/README.md` explains and a spreadsheet reads, and the columns
    /// that describe the run. A file that starts with another line is of another set of columns,
    /// and `cargo xtask bench` says so rather than read the file.
    #[test]
    fn the_columns_stand_in_the_order_of_a_results_file() {
        let key = "element,size,order,implementation,mode";
        let measured = format!("{key},min_ns,median_ns,mean_ns,sd_ns");
        let facts = "commit,llvm,cpu,date,processes";
        assert_eq!(header(&KEY), key);
        assert_eq!(header(&MEASURED), measured);
        assert_eq!(header(&RUN_FACTS), facts);
        assert_eq!(header(&STORED), format!("{measured},{facts}"));
    }

    /// `a_field_is_found_by_its_column` checks that a field is found by the column of the field.
    /// A row read against the list used to write the row gives the time of the row, and the same
    /// row read against a list that names no such column gives nothing.
    #[test]
    fn a_field_is_found_by_its_column() {
        let row: Vec<String> = (0..STORED.len()).map(|at| at.to_string()).collect();
        assert_eq!(field(&row, &STORED, Column::MinNs), Some("5"));
        assert_eq!(field(&row, &STORED, Column::Date), Some("12"));
        assert_eq!(field(&row, &KEY, Column::MinNs), None);
        assert_eq!(field(&row[..3], &STORED, Column::MinNs), None);
    }

    /// `a_listing_row_names_its_feature_set_after_the_program` checks that the name of a listing
    /// row is the word of the CPU feature set of the row after the name of the program, which is
    /// how the printed table matches a column with the rows of the feature set.
    #[test]
    fn a_listing_row_names_its_feature_set_after_the_program() {
        assert_eq!(listing_implementation("avx512"), "sortnet-avx512");
    }

    /// The four times stand in the order of the last four columns of [`MEASURED`].
    #[test]
    fn the_times_stand_in_the_order_of_the_measured_columns() {
        let report = Report {
            fastest: 1.5,
            middle: 2.5,
            mean: 3.5,
            sd: 4.5,
            spread: 3.0,
        };
        assert_eq!(header(&MEASURED[5..]), "min_ns,median_ns,mean_ns,sd_ns");
        assert_eq!(times(&report), ["1.500", "2.500", "3.500", "4.500"]);
    }
}
