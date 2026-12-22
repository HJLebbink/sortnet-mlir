//! `trips` records the memory trips of the plain ascending sorts, which show what the
//! order pass of design decision D5 saves.
//!
//! A memory trip is a value that the code stores to memory because the registers
//! are full, or the load that brings such a value back. `cargo xtask gen` lowers
//! every listing with the order of the machine scheduler of LLVM and with the
//! order that `--sortnet-order-for-registers` chose, and keeps the candidate with
//! the fewest trips (design decision D5). The run writes both counts of every
//! plain ascending aligned sort of an element type of [`ELEMENTS`] to
//! [`MEMORY_TRIPS_MD`], for the work on the generator. A test reads the table and
//! fails when a kept listing makes more trips than the order of LLVM.

use std::fmt::Write as _;

use crate::catalog::{self, Element, Form, Order};
use crate::generation::{Comment, FEATURE_SETS, banner};

/// The table of memory trips, relative to the repository root.
pub(crate) const MEMORY_TRIPS_MD: &str = "generated/memory-trips.md";

/// The element types whose sorts the table records.
const ELEMENTS: [Element; 2] = [Element::U32, Element::U64];

/// The text between the banner of [`MEMORY_TRIPS_MD`] and its table.
const TABLE_INTRO: &str = "\n\
     # Memory trips\n\
     \n\
     The file holds the memory trips of every plain ascending aligned sort of\n\
     `u32` and `u64`. A memory trip is a store that full registers force, or the\n\
     load that brings the stored value back. `llc` marks a trip with a comment\n\
     that ends in \"Spill\" or \"Reload\". The generator counts the Spill and\n\
     Reload lines (design decision D5).\n\
     \n\
     The \"Trips with the order of LLVM\" column counts the listing that `llc`\n\
     writes before any order pass ran. The scheduler of `llc` picks the order of\n\
     the operations. The \"Trips of the kept listing\" column counts the listing\n\
     that the run keeps. The run lowers four orderings of the candidate network it\n\
     keeps, named by design decision D5: the order of LLVM, the order of the order\n\
     pass, that order with the machine scheduler off, and that order with the\n\
     option `overlap` on. The kept listing is one of them. The first of them is the\n\
     listing with the order of LLVM. The second column therefore never holds more\n\
     trips than the first column.\n\
     \n";

/// The header line and the separator line of the table of [`MEMORY_TRIPS_MD`].
const TABLE_HEAD: &str = "| Element | FeatureSet | Size | Trips with the order of LLVM \
     | Trips of the kept listing |\n\
     | ------- | ---------- | ---: | ---------------------------: \
     | ----------------------: |\n";

/// The memory trips of one plain ascending aligned sort at one CPU feature set.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Row {
    /// The element type of the array that the sort orders.
    pub(crate) element: Element,
    /// The title of the CPU feature set whose listing the row counts.
    pub(crate) feature_set: &'static str,
    /// The count of values that the sort orders.
    pub(crate) size: u16,
    /// The trips of the listing that `llc` writes from the code that the order pass of
    /// design decision D5 leaves alone.
    pub(crate) trips_of_llvm: usize,
    /// The trips of the listing that the run keeps, which never exceeds
    /// [`Row::trips_of_llvm`] because the first listing stands among the candidates of
    /// design decision D5.
    pub(crate) trips: usize,
}

/// `row_of` returns the trips row of the aligned listing `listing`, or `None` for a
/// listing that the table leaves out. Only the plain ascending sort of
/// an element type of [`ELEMENTS`] has a row, and only where the run wrote the listing
/// of the feature set itself: a feature set whose bindings call the listing of another
/// feature set has no listing of its own to show (design decision D23). The row of a
/// feature set that runs the listing of another feature set under its own name counts
/// the trips of that other listing, because that listing is the code the feature set
/// runs (design decision D27).
pub(crate) fn row_of(
    listing: &catalog::ListingId,
    ships: bool,
    trips_of_llvm: usize,
    trips: usize,
) -> Option<Row> {
    let catalog::ListingKind::Sort { element, length } = listing.kind else {
        return None;
    };
    let of_shown_type = ELEMENTS.contains(&element);
    if !ships
        || listing.form != Form::Aligned
        || listing.order != Order::Ascending
        || !of_shown_type
    {
        return None;
    }
    Some(Row {
        element,
        feature_set: listing.feature_set.title,
        size: length,
        trips_of_llvm,
        trips,
    })
}

/// `table` returns the text of [`MEMORY_TRIPS_MD`]: the banner, the explanation of a
/// trip, and one row per listing. The rows follow the element type, then the CPU
/// feature set in the order of [`FEATURE_SETS`], then the count of values, so that one
/// set of listings gives one file (`docs/design-rules.md` rule 8).
pub(crate) fn table(rows: &[Row]) -> String {
    let mut text = banner(Comment::Html, None) + TABLE_INTRO + TABLE_HEAD;
    for row in ordered(rows) {
        // Writing to a String cannot fail.
        let _ = writeln!(
            text,
            "| `{}` | {} | {} | {} | {} |",
            row.element.name(),
            row.feature_set,
            row.size,
            row.trips_of_llvm,
            row.trips,
        );
    }
    text
}

/// `ordered` returns `rows` in the order of the table: the element type of
/// [`ELEMENTS`], then the CPU feature set of [`FEATURE_SETS`], then the count of
/// values.
fn ordered(rows: &[Row]) -> Vec<&Row> {
    let mut ordered = rows.iter().collect::<Vec<&Row>>();
    ordered.sort_by_key(|row| rank(row));
    ordered
}

/// `rank` returns the place of `row` in the order of [`ordered`]: the place of the
/// element type in [`ELEMENTS`], the place of the CPU feature set in [`FEATURE_SETS`],
/// and the count of values.
fn rank(row: &Row) -> (usize, usize, u16) {
    let element = ELEMENTS
        .iter()
        .position(|kept| *kept == row.element)
        .expect("a trips row names an element type of the table");
    let feature_set = FEATURE_SETS
        .iter()
        .position(|feature_set| feature_set.title == row.feature_set)
        .expect("a trips row names the title of a CPU feature set");
    (element, feature_set, row.size)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::{ListingId, ListingKind};
    use crate::generation::FeatureSet;

    /// The cells of a row of [`MEMORY_TRIPS_MD`]: the element type, the CPU feature set,
    /// the count of values, and the two counts of trips. A row line splits on `|` into
    /// the five cells with an empty piece in front of the first and behind the last, so the
    /// first cell of a row is `1` (`docs/design-rules.md` rule 9).
    const ELEMENT_COLUMN: usize = 1;
    const FEATURE_SET_COLUMN: usize = 2;
    const SIZE_COLUMN: usize = 3;
    const LLVM_COLUMN: usize = 4;
    const KEPT_COLUMN: usize = 5;
    const ROW_CELLS: usize = 5;

    /// `rows_of_table` returns the rows of the table in `text`, the text that [`table`]
    /// wrote. A line that is no row of the table is skipped, so only the table needs to
    /// stand in the file. A row that names no element type, no CPU feature set, or no
    /// number is no row, so a reader of an edited file takes no line of prose for a
    /// listing.
    fn rows_of_table(text: &str) -> Vec<Row> {
        let mut rows = Vec::new();
        for line in text.lines().filter(|line| line.starts_with("| `")) {
            let cells: Vec<&str> = line.split('|').map(str::trim).collect();
            if cells.len() != ROW_CELLS + 2 {
                continue;
            }
            let element = Element::ALL
                .iter()
                .copied()
                .find(|element| element.name() == cells[ELEMENT_COLUMN].trim_matches('`'));
            let feature_set = FEATURE_SETS
                .iter()
                .find(|feature_set| feature_set.title == cells[FEATURE_SET_COLUMN])
                .map(|feature_set| feature_set.title);
            let (Ok(size), Ok(trips_of_llvm), Ok(trips)) = (
                cells[SIZE_COLUMN].parse::<u16>(),
                cells[LLVM_COLUMN].parse::<usize>(),
                cells[KEPT_COLUMN].parse::<usize>(),
            ) else {
                continue;
            };
            let (Some(element), Some(feature_set)) = (element, feature_set) else {
                continue;
            };
            rows.push(Row {
                element,
                feature_set,
                size,
                trips_of_llvm,
                trips,
            });
        }
        rows
    }

    /// The AVX-512 row of `size`, with the two counts of trips.
    fn row(element: Element, feature_set: &FeatureSet, size: u16, llvm: usize, kept: usize) -> Row {
        Row {
            element,
            feature_set: feature_set.title,
            size,
            trips_of_llvm: llvm,
            trips: kept,
        }
    }

    /// `set_of` returns the CPU feature set named `name`.
    fn set_of(name: &str) -> &'static FeatureSet {
        FEATURE_SETS
            .iter()
            .find(|feature_set| feature_set.name == name)
            .expect("the named CPU feature set exists")
    }

    /// `aligned_sort` returns the aligned listing of an ascending sort of `element` and
    /// `length` values at `feature_set`.
    fn aligned_sort(element: Element, length: u16, feature_set: &'static FeatureSet) -> ListingId {
        ListingId {
            kind: ListingKind::Sort { element, length },
            order: Order::Ascending,
            form: Form::Aligned,
            feature_set,
        }
    }

    /// The rows that the run writes: two sizes at AVX-512, one at AVX2, and one of
    /// `u64`, out of the order of the table.
    fn rows() -> Vec<Row> {
        let avx512 = set_of("avx512");
        let avx2 = set_of("avx2");
        vec![
            row(Element::U64, avx2, 512, 2_310, 1_980),
            row(Element::U32, avx512, 128, 12, 6),
            row(Element::U32, avx2, 512, 1_228, 300),
            row(Element::U32, avx512, 512, 629, 100),
        ]
    }

    /// The table holds one row per listing, in the order of the element type, the CPU
    /// feature set, and the size, and the separator line has the cells of the header
    /// (`docs/design-rules.md` rule 9).
    #[test]
    fn the_trips_table_holds_one_row_per_listing_in_a_fixed_order() {
        let text = table(&rows());
        let listing: Vec<&str> = text
            .lines()
            .filter(|line| line.starts_with("| `"))
            .collect();
        assert_eq!(
            listing,
            [
                "| `u32` | AVX-512 | 128 | 12 | 6 |",
                "| `u32` | AVX-512 | 512 | 629 | 100 |",
                "| `u32` | AVX2 | 512 | 1228 | 300 |",
                "| `u64` | AVX2 | 512 | 2310 | 1980 |",
            ]
        );
        let head: Vec<&str> = text
            .lines()
            .filter(|line| line.starts_with("| Element"))
            .collect();
        assert_eq!(
            head[0].matches('|').count(),
            listing[0].matches('|').count()
        );
    }

    /// Reading the table back gives the rows that [`table`] was handed, in the order of
    /// the table, so a check of the trips can read the file alone.
    #[test]
    fn every_row_of_the_trips_table_reads_back() {
        let mut expected = rows();
        expected.sort_by_key(rank);
        assert_eq!(rows_of_table(&table(&rows())), expected);
    }

    /// A line that is no row of the table, and a row that names no element type, no CPU
    /// feature set, or no number, answer with no row.
    #[test]
    fn a_line_that_is_no_row_of_the_trips_table_answers_with_no_row() {
        assert!(rows_of_table("The \"Spill\" column counts `u32` listings.\n").is_empty());
        assert!(rows_of_table("| `u32` | AVX-512 | x | 1 | 1 |\n").is_empty());
        assert!(rows_of_table("| `zz` | AVX-512 | 32 | 1 | 1 |\n").is_empty());
        assert!(rows_of_table("| `u32` | PPC | 32 | 1 | 1 |\n").is_empty());
        assert!(rows_of_table("| `u32` | AVX-512 | 32 | 1 |\n").is_empty());
    }

    /// Only the plain ascending aligned sort of an element type of [`ELEMENTS`] has a
    /// row: the run writes no row for another family, another order, another form, an
    /// element type of no table, or a feature set with no listing of its own.
    #[test]
    fn only_a_plain_ascending_aligned_sort_of_a_shown_type_has_a_row() {
        let avx512 = set_of("avx512");
        let listing = aligned_sort(Element::U32, 128, avx512);
        assert!(row_of(&listing, true, 12, 6).is_some());
        let descending = ListingId {
            order: Order::Descending,
            ..listing.clone()
        };
        assert!(row_of(&descending, true, 12, 6).is_none());
        let multi = ListingId {
            form: Form::Multi,
            ..listing.clone()
        };
        assert!(row_of(&multi, true, 12, 6).is_none());
        let f32_sort = aligned_sort(Element::F32, 128, avx512);
        assert!(row_of(&f32_sort, true, 12, 6).is_none());
        let selected = ListingId {
            kind: ListingKind::TopK {
                element: Element::U32,
                length: 128,
                k: 8,
            },
            ..listing.clone()
        };
        assert!(row_of(&selected, true, 12, 6).is_none());
        assert!(row_of(&listing, false, 12, 6).is_none());
    }

    /// The order pass never costs a trip: the kept listing of a row makes as few trips
    /// as the listing with the order of LLVM, because the second listing stands among
    /// the candidates of design decision D5.
    #[test]
    fn no_kept_listing_makes_more_trips_than_the_order_of_llvm() {
        let root = crate::fixtures::root();
        let table = crate::files::read_file(&root.join(MEMORY_TRIPS_MD))
            .unwrap_or_else(|e| panic!("cargo xtask gen wrote no memory trips table: {e}"));
        for row in rows_of_table(&table) {
            assert!(
                row.trips <= row.trips_of_llvm,
                "{} of {} at {} makes {} trips against {} with the order of LLVM",
                row.element.name(),
                row.feature_set,
                row.size,
                row.trips,
                row.trips_of_llvm,
            );
        }
    }
}
