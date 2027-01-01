//! The rows of `--lengths`: the drop-in sort of design decision D21 at a length the run
//! names, beside Rust's sort and the vector library of the architecture.
//!
//! `cargo xtask bench` times the drop-in sort at the generated sizes alone. The release
//! rule of design decision D25 compares two sorts at every length, and the drop-in sort
//! picks a size for a length, so a length between two sizes pays for the padding of the
//! larger one. The rows answer what the stored rows cannot: where, between the sizes,
//! does the drop-in sort lose?
//!
//! A row sorts the first `length` values of an aligned array with enough values for the
//! length.
//! The places behind the values are never read: the drop-in sort stops at the length, as
//! the bounds of the other two sorts do.

use sortnet_mlir::SortElement;
use sortnet_testkit::timing::Mode;
use sortnet_testkit::{Element, Order};

use super::Bench;
use crate::library::Sorts;

/// The longest length a run reaches. Above the largest generated size the drop-in sort
/// splits the slice around pivots and finishes the parts with the generated sorts, and counts
/// a slice of `u8` or `i8`, and the rows say what the routes cost.
pub(crate) const MAX_LENGTH: usize = 640;

/// `walk` times every length of `span` of every element type of [`TYPES`]. One type
/// follows the other, so a stopped run leaves the earlier types complete.
pub(crate) fn walk(bench: &mut Bench, span: (usize, usize)) {
    for &(element, rows) in TYPES {
        for length in span.0..=span.1 {
            eprintln!("{element} {length}");
            rows(bench, element, length);
        }
    }
}

/// The rows of one length of one element type: the walk that picks the array size a length
/// fits in and writes the row of every sort that answers that length.
type Rows = fn(&mut Bench, &str, usize);

/// `TYPES` holds every element type the drop-in sort takes, with the rows of one length of the
/// type. A type that has no masked listing of the AVX-512 feature set answers with Rust's sort
/// under the name of the drop-in sort, and a test of the module refuses the table then.
const TYPES: &[(&str, Rows)] = &[
    ("u8", at_size::<u8>),
    ("i8", at_size::<i8>),
    ("u16", at_size::<u16>),
    ("i16", at_size::<i16>),
    ("u32", at_size::<u32>),
    ("i32", at_size::<i32>),
    ("u64", at_size::<u64>),
    ("i64", at_size::<i64>),
    ("f32", at_size::<f32>),
    ("f64", at_size::<f64>),
];

/// `at_size` times the rows of one length of `T` on the smallest array size of the run
/// that holds `length`.
///
/// The size of an array sets how many arrays a timed block holds, not how many bytes the
/// block keeps warm: the timer takes the count from the size of one array to fill 256 KiB.
/// So one size serves a block of lengths, and the list leaves out sizes such as 24 and 48.
fn at_size<T: Element + SortElement + Sorts>(bench: &mut Bench, element: &str, length: usize) {
    match length {
        0..=16 => rows::<T, 16>(bench, element, length),
        17..=32 => rows::<T, 32>(bench, element, length),
        33..=64 => rows::<T, 64>(bench, element, length),
        65..=128 => rows::<T, 128>(bench, element, length),
        129..=256 => rows::<T, 256>(bench, element, length),
        257..=512 => rows::<T, 512>(bench, element, length),
        _ => rows::<T, MAX_LENGTH>(bench, element, length),
    }
}

/// `rows` times the three sorts of the first `length` values of an array of `N` of `T`.
/// `element` is the word the `element` column holds. The drop-in sort has a throughput row
/// alone, for the reason that [`Bench::measure_rust`] gives.
fn rows<T, const N: usize>(bench: &mut Bench, element: &str, length: usize)
where
    T: Element + SortElement + Sorts,
{
    bench.measure::<T, N>(
        element,
        length,
        "sortnet-sort",
        Order::Ascending,
        Mode::Throughput,
        |values| sortnet_mlir::sort_unstable_with_order(&mut values.0[..length], Order::Ascending),
    );
    bench.measure_rust::<T, N>(element, length);
    bench.measure_library::<T, N>(element, length);
}

#[cfg(test)]
mod tests {
    use super::TYPES;

    /// Every type of the sweep has a masked listing in the list of the drop-in sort that
    /// `cargo xtask gen` wrote. Without one a type answers with Rust's sort under the name
    /// of the drop-in sort, and the run reports a win that is Rust's.
    #[test]
    fn every_type_of_the_sweep_has_a_drop_in_listing() {
        let list = include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../generated/rust/drop_in_functions.rs"
        ));
        for &(element, _) in TYPES {
            let column = format!(", {element}, ");
            assert!(
                list.lines()
                    .any(|line| line.starts_with("    sort_") && line.contains(&column)),
                "{element} has no masked listing, so its rows name a sort that is not there"
            );
        }
    }
}
