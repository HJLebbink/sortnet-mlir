//! The rows of `--lengths`: the drop-in sort of design decision D21 at a length the run
//! names, beside the two sorts that answer the same slice.
//!
//! `cargo xtask bench` times the drop-in sort at the generated sizes alone. The release
//! rule of design decision D25 compares two sorts at every length, and the drop-in sort
//! picks a size for a length and moves the values of that length with a mask, so a length
//! between two sizes pays for the padding of the larger one. These rows answer what the
//! stored rows cannot: where, between the sizes, does the drop-in sort lose?
//!
//! A row sorts the first `length` values of an aligned array of the size that holds them.
//! The places behind the values are never read: the mask of the drop-in listing stops at
//! the length, as the bounds of Rust's sort and of the library of Intel do.

use sortnet_mlir::SortElement;
use sortnet_testkit::timing::Mode;
use sortnet_testkit::{Element, Order};

use crate::{Bench, FeatureSets};

/// The longest length a run reaches. Above the largest generated size the drop-in sort
/// splits the slice with AVX-512 compress stores and finishes its parts with the generated
/// sorts, and counts a slice of `u8` or `i8`, and the rows say what those routes cost.
pub(crate) const MAX_LENGTH: usize = 640;

/// The third sort of a row: Intel's library, which `build.rs` compiles on x86-64 alone.
/// The row of that library is therefore written where the element type is a name and not a
/// type parameter, and a target that builds no x86 listing writes no row.
trait Library {
    /// `library_rows` times Intel's library at the first `length` values of an array of
    /// `N` of `Self`, in both modes, where the library sorts the type and the token of the
    /// run covers its build.
    fn library_rows<const N: usize>(
        bench: &mut Bench,
        feature_sets: &FeatureSets,
        element: &str,
        length: usize,
    );
}

#[cfg(sortnet_asm_x86)]
impl<T: Element + SortElement + crate::xss::XssElement> Library for T {
    fn library_rows<const N: usize>(
        bench: &mut Bench,
        feature_sets: &FeatureSets,
        element: &str,
        length: usize,
    ) {
        let Some(xss) = feature_sets.xss else {
            return;
        };
        if !<Self as crate::xss::XssElement>::supported(xss) {
            return;
        }
        for mode in [Mode::Throughput, Mode::Latency] {
            bench.measure::<Self, N>(
                element,
                length,
                "x86-simd-sort",
                Order::Ascending,
                mode,
                |values| <Self as crate::xss::XssElement>::sort(xss, &mut values.0[..length]),
            );
        }
    }
}

#[cfg(not(sortnet_asm_x86))]
impl<T: Element + SortElement> Library for T {
    fn library_rows<const N: usize>(
        _bench: &mut Bench,
        _feature_sets: &FeatureSets,
        _element: &str,
        _length: usize,
    ) {
    }
}

/// `walk` times every length of `span` of every element type of [`TYPES`]. One type
/// follows the other, so a run that is stopped leaves the types before it complete.
pub(crate) fn walk(bench: &mut Bench, feature_sets: &FeatureSets, span: (usize, usize)) {
    for &(element, rows) in TYPES {
        for length in span.0..=span.1 {
            eprintln!("{element} {length}");
            rows(bench, feature_sets, element, length);
        }
    }
}

/// The rows of one length of one element type: the walk that picks the array size a length
/// fits in and writes the row of every sort that answers that length.
type Rows = fn(&mut Bench, &FeatureSets, &str, usize);

/// Every element type the drop-in sort takes, with the rows of one length of it. A type
/// that has no masked listing of the AVX-512 feature set answers with Rust's sort under
/// the name of the drop-in sort, and a test of this module refuses the table then.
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
/// block keeps warm: the timer takes the count from the size of one array to fill 256 KiB,
/// and an aligned array is rounded up to whole blocks of 64 bytes, so the arrays of `u32`
/// at 2, 4, 8, 12 and 16 values are one block wide and those at 17 to 32 values are two.
///
/// The run of `--lengths 1-70 --filter u32` set this list against the list that held a size
/// for every block of lengths, which is 2, 4, 8, 12, 16, 24, 32, 48, 64, 128, 256, 512 and
/// 640, and so gave up the six sizes 2, 4, 8, 12, 24 and 48. The 180 rows of a given-up
/// size moved by a median of 2.1 % and the 170 rows that kept their size by 2.6 %, while
/// the two runs of one binary moved a single row by as much as 36 %. No row asked for the
/// size it had given up, so one size serves a block of lengths.
fn at_size<T>(bench: &mut Bench, feature_sets: &FeatureSets, element: &str, length: usize)
where
    T: Element + SortElement + Library,
{
    match length {
        0..=16 => rows::<T, 16>(bench, feature_sets, element, length),
        17..=32 => rows::<T, 32>(bench, feature_sets, element, length),
        33..=64 => rows::<T, 64>(bench, feature_sets, element, length),
        65..=128 => rows::<T, 128>(bench, feature_sets, element, length),
        129..=256 => rows::<T, 256>(bench, feature_sets, element, length),
        257..=512 => rows::<T, 512>(bench, feature_sets, element, length),
        _ => rows::<T, MAX_LENGTH>(bench, feature_sets, element, length),
    }
}

/// `rows` times the drop-in sort and Rust's sort of the first `length` values of an array
/// of `N` of `T`. `element` is the word the `element` column holds.
fn rows<T, const N: usize>(
    bench: &mut Bench,
    feature_sets: &FeatureSets,
    element: &str,
    length: usize,
) where
    T: Element + SortElement + Library,
{
    #[cfg(sortnet_asm_x86)]
    if feature_sets.avx512.is_some() {
        // The drop-in sort takes the AVX-512 listings alone, so on a target that assembles
        // no x86 listing it answers with Rust's sort and would repeat the Rust row under
        // the name of the drop-in sort.
        for mode in [Mode::Throughput, Mode::Latency] {
            bench.measure::<T, N>(
                element,
                length,
                "sortnet-sort",
                Order::Ascending,
                mode,
                |values| {
                    sortnet_mlir::sort(&mut values.0[..length], sortnet_mlir::Order::Ascending);
                },
            );
        }
    }
    // Rust's sort is timed in the throughput mode alone: its time depends on the input,
    // and the latency mode sorts an array the call before already left sorted.
    bench.measure::<T, N>(
        element,
        length,
        "rust-sort_unstable",
        Order::Ascending,
        Mode::Throughput,
        |values| {
            <T as Element>::reference(&mut values.0[..length]);
        },
    );
    T::library_rows::<N>(bench, feature_sets, element, length);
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
