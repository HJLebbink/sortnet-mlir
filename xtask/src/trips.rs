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

/// The text between the banner of [`MEMORY_TRIPS_MD`] and the table of the file.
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
     that the run keeps. The run lowers four orderings of the kept candidate\n\
     network, named by design decision D5: the order of LLVM, the order of the order\n\
     pass, that order with the machine scheduler off, and that order with the\n\
     option `overlap` on. The kept listing has one of the four orderings, and the\n\
     listing with the order of LLVM takes part in the choice. The second column\n\
     therefore never holds more trips than the first column.\n\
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

/// `row_of` returns the trips row of the aligned listing `listing`, or `None` for a listing that
/// the table leaves out. Only the plain ascending sort of an element type of [`ELEMENTS`] has a
/// row, and only where the run wrote the listing of the feature set itself: a feature set whose
/// bindings call the listing of another feature set has no listing to show (design decision D23). A
/// feature set that ships the listing of another feature set has a row with the trips of that other
/// listing, because that listing is the code the feature set runs (design decision D27).
pub(crate) fn row_of(
    listing: &catalog::ListingId,
    ships: bool,
    trips_of_llvm: usize,
    trips: usize,
) -> Option<Row> {
    let catalog::ListingKind::Sort { element, length } = listing.kind else {
        return None;
    };
    let shown = ships
        && listing.form == Form::Aligned
        && listing.order == Order::Ascending
        && ELEMENTS.contains(&element);
    shown.then_some(Row {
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
    let mut rows: Vec<&Row> = rows.iter().collect();
    rows.sort_by_key(|row| rank(row));
    for row in rows {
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

/// `rank` returns the place of `row` in the table: the place of the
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

    /// The table holds one row per listing, in the order of the element type, the CPU
    /// feature set, and the size, below a header line and a separator line of as many cells
    /// (`docs/design-rules.md` rule 9).
    #[test]
    fn the_trips_table_holds_one_row_per_listing_in_a_fixed_order() {
        let row = |element, name, size, trips_of_llvm, trips| Row {
            element,
            feature_set: FeatureSet::row(name).title,
            size,
            trips_of_llvm,
            trips,
        };
        let text = table(&[
            row(Element::U64, "avx512", 512, 2_310, 1_980),
            row(Element::U32, "avx512", 128, 12, 6),
            row(Element::U32, "avx2", 512, 1_228, 300),
            row(Element::U32, "avx512", 512, 629, 100),
        ]);
        let lines: Vec<&str> = text.lines().filter(|line| line.starts_with('|')).collect();
        assert_eq!(
            lines[2..],
            [
                "| `u32` | AVX-512 | 128 | 12 | 6 |",
                "| `u32` | AVX-512 | 512 | 629 | 100 |",
                "| `u32` | AVX2 | 512 | 1228 | 300 |",
                "| `u64` | AVX-512 | 512 | 2310 | 1980 |",
            ]
        );
        for line in lines {
            assert_eq!(line.matches('|').count(), 6, "{line}");
        }
    }

    /// Only the plain ascending aligned sort of an element type of [`ELEMENTS`] has a row: the run
    /// writes no row for another family, another order, another form, an element type of no table,
    /// or a feature set that ships no listing of the function.
    #[test]
    fn only_a_plain_ascending_aligned_sort_of_a_shown_type_has_a_row() {
        let avx512 = FeatureSet::row("avx512");
        let listing = aligned_sort(Element::U32, 128, avx512);
        let has_row = |listing: &ListingId, ships| row_of(listing, ships, 12, 6).is_some();
        assert!(has_row(&listing, true));
        assert!(!has_row(&listing, false));
        assert!(!has_row(&aligned_sort(Element::F32, 128, avx512), true));
        let (element, length, k) = (Element::U32, 128, 8);
        let mut others = vec![listing.clone(); 3];
        others[0].order = Order::Descending;
        others[1].form = Form::Multi;
        others[2].kind = ListingKind::TopK { element, length, k };
        assert!(others.iter().all(|other| !has_row(other, true)));
    }

    /// The order pass never costs a trip: the kept listing of a row makes as few trips
    /// as the listing with the order of LLVM, because the second listing stands among
    /// the candidates of design decision D5.
    #[test]
    fn no_kept_listing_makes_more_trips_than_the_order_of_llvm() {
        let root = crate::fixtures::root();
        let table = crate::files::read_file(&root.join(MEMORY_TRIPS_MD))
            .unwrap_or_else(|e| panic!("cargo xtask gen wrote no memory trips table: {e}"));
        let mut rows = 0;
        for line in table.lines().filter(|line| line.starts_with("| `")) {
            let cells = line.trim_matches('|').split('|').skip(3);
            let trips: Vec<usize> = cells.map(|cell| cell.trim().parse().unwrap()).collect();
            assert!(trips[1] <= trips[0], "{line}");
            rows += 1;
        }
        assert!(rows > 0, "the table holds no row");
    }
}
