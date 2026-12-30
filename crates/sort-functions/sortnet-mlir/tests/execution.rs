//! Every generated sort function, at every CPU feature set of that function that the
//! processor of the machine has, returns exactly what the sort of the standard
//! library returns: `sort_unstable` for the integers, sorting by `total_cmp` for the
//! 32 and 64-bit floats, and the total order of `Ord` for the two 16-bit floats (design
//! decision D3). The inputs are every input of 0s and 1s up to 16 values, edge
//! values, and random values. The generated list names the feature sets of each
//! function, which differ by element type: only the AVX-512 FP16 and AVX10.2
//! feature sets compare the two 16-bit floats, and the processor of the machine may lack
//! either. The two Arm feature sets run on AArch64 Linux.
//!
//! The `multi` module adds the multi form of every function (design decision
//! D17). The form sorts `count` arrays at a stride. The last array ends at the last committed
//! byte of a room of pages, so a listing that loads a whole block past the array stops the run
//! on the reserved page behind, and no byte beside the arrays may change.
//!
//! The checks take slices and the length of an array as a value. A check that was generic over
//! the length would be compiled for each of the 346 pairs of a type and a length, which takes
//! more than 3 GB of memory.

use sortnet_mlir::{Aligned, BF16, F16, N64};
use sortnet_testkit::guard::{Edge, Pages};
use sortnet_testkit::timing::SEED;
use sortnet_testkit::{Element, Order, Rng, Shapes, agree, drawn, each_draw, expected};

/// Random inputs per function and kind of draw.
const RANDOM_INPUTS: usize = 3_000;
/// The kinds of input that the checks run.
const SHAPES: Shapes = Shapes {
    edges: true,
    kept_in_front: None,
    zero_one: true,
};
/// Random inputs per function, array count and stride of the multi form. The
/// multi tests repeat every layout for every function and feature set, so the multi tests
/// draw far fewer inputs than the single-array checks do.
const MULTI_INPUTS: usize = 40;
/// The most values of 16 bytes.
const MOST_PADS: usize = 16;
/// The array counts of the multi form, zero included: the multi of none must
/// touch nothing.
const MULTI_COUNTS: [usize; 3] = [0, 1, 5];

/// The sort function of one CPU feature set, on the values of one array or of one multi.
type Sort<T> = Box<dyn Fn(&mut [T])>;
/// The multi method that takes the values of a strided multi, which works out the count
/// of arrays from the number of values and the stride.
type StridedSort<T> = Box<dyn Fn(&mut [T], usize)>;

/// The three multi methods of one function at one CPU feature set (design decision
/// D17). Each method sorts one set of arrays, laid out the way the name of the method
/// says: one array after another, one aligned array each, or one array at every
/// `stride`th value.
struct Multi<T> {
    back_to_back: Sort<T>,
    aligned: Sort<T>,
    strided: StridedSort<T>,
}

/// The byte that fills a room of pages before a call.
const FILL: u8 = 0xa5;

/// `in_aligned` hands the values of `values` to `sort` in aligned arrays of `N` values, and
/// brings the answers back. The last array ends at the last committed byte of a room of pages.
/// A listing loads whole blocks, and the padding of an array holds the bytes behind the values.
fn in_aligned<T: Copy, const N: usize>(
    values: &mut [T],
    sort: impl FnOnce(&mut [Aligned<[T; N]>]),
) {
    let (arrays, _) = values.as_chunks_mut::<N>();
    let mut pages = Pages::reserve_beside::<Aligned<[T; N]>>(arrays.len(), Edge::End);
    let aligned = pages.slice_at::<Aligned<[T; N]>>(arrays.len(), Edge::End);
    for (array, slot) in arrays.iter().zip(&mut *aligned) {
        slot.0 = *array;
    }
    sort(aligned);
    for (array, sorted) in arrays.iter_mut().zip(aligned) {
        *array = sorted.0;
    }
}

/// `run` runs one function of `n` values at every feature set that the processor has, on every
/// kind of input, and compares each result with the reference sort. `offer_at!` reports a feature
/// set that only another machine has, such as AVX10.2 for a `bf16` sort.
fn run<T: Element>(name: &str, n: usize, order: Order, feature_sets: &[(&str, Sort<T>)]) {
    if feature_sets.is_empty() {
        return;
    }
    each_draw::<T>(&mut Rng::new(SEED), n, RANDOM_INPUTS, &SHAPES, |input| {
        let expected = expected(&input.values, order);
        for (feature_set, sort) in feature_sets {
            let mut values = input.values.clone();
            sort(&mut values);
            assert!(
                agree(&values, &expected),
                "{name} at {feature_set}, {} input (seed {SEED:#X}):\n\
                 input    {:?}\nresult   {values:?}\nexpected {expected:?}",
                input.kind,
                input.values,
            );
        }
    });
}

/// `sort_functions!` makes one test per generated function, over the CPU feature sets
/// of that function, which the line names, because the sets differ by
/// element type: only two of the sets compare the two 16-bit floats. A missing feature set is
/// reported, because the listing of the feature set then goes untested here. The table of
/// `sortnet_testkit::offer_at` names the token of each word, and a listing assembles on the
/// target of the instruction set alone (`docs/design-rules.md` rule 10). The last word says
/// whether the drop-in sort has the masked listing of the function; the row of that question
/// belongs to the `dropin` test, not to the checks here.
macro_rules! sort_functions {
    ($($method:ident, $ty:ty, $n:literal, $order:ident, [$($feature_set:ident),* $(,)?], $drop_in:ident;)*) => {$(
        #[test]
        fn $method() {
            // A function whose listings all stand on the other architecture leaves the vector
            // unmutated.
            #[allow(unused_mut)]
            let mut feature_sets: Vec<(&str, Sort<$ty>)> = Vec::new();
            $(sortnet_testkit::offer_at!(
                $feature_set, into feature_sets, report stringify!($method),
                |token, name| (name, Box::new(move |values: &mut [$ty]| {
                    let mut array = Aligned(*values.first_chunk::<$n>().expect("one array"));
                    token.$method(&mut array);
                    values.copy_from_slice(&array.0);
                }))
            );)*
            run(stringify!($method), $n, Order::$order, &feature_sets);
        }
    )*};
}

/// `push_multi_feature_sets!` adds one entry of `feature_sets` per CPU feature set of the function
/// that the processor of the machine runs, each holding the three multi methods of one
/// function. The generated list names the feature sets (see [`sort_functions!`]).
macro_rules! push_multi_feature_sets {
    ($feature_sets:ident, $back:ident, $aligned:ident, $strided:ident, $ty:ty, $n:literal, [$($feature_set:ident),* $(,)?]) => {
        $(sortnet_testkit::offer_at!(
            $feature_set, into $feature_sets, report stringify!($back),
            |token, name| (name, Multi {
                back_to_back: Box::new(move |values: &mut [$ty]| {
                    token.$back(values.as_chunks_mut::<$n>().0);
                }),
                aligned: Box::new(move |values: &mut [$ty]| {
                    in_aligned::<$ty, $n>(values, |arrays| token.$aligned(arrays));
                }),
                strided: Box::new(move |values, stride| token.$strided(values, stride)),
            })
        );)*
    };
}

/// `run_multi` checks the three multi methods of one function of `n` values, at every array
/// count of [`MULTI_COUNTS`] and, for the strided method, at a stride equal to the length of
/// an array and at one larger, which puts the arrays both back to back and apart.
fn run_multi<T: Element>(name: &str, n: usize, order: Order, feature_sets: &[(&str, Multi<T>)]) {
    let mut rng = Rng::new(SEED);
    let longest = MULTI_COUNTS[2] * (n + 1) + n + MOST_PADS;
    let mut pages = Pages::reserve_beside::<T>(longest, Edge::End);
    for count in MULTI_COUNTS {
        for stride in [n, n + 1] {
            for input in 0..MULTI_INPUTS {
                // Behind every second multi stand 16 bytes, so one of two multis starts off a
                // 64-byte boundary.
                let pads = input % 2 * (16 / size_of::<T>());
                let arrays: Vec<Vec<T>> =
                    (0..count).map(|_| drawn(&mut rng, n, T::random)).collect();
                let multi = Arrays::new(&arrays, n, order);
                for (feature_set, methods) in feature_sets {
                    let name = format!("{name} at {feature_set}");
                    let mut check = |form: &str, stride, room, sort: &dyn Fn(&mut [T])| {
                        multi.check(&format!("{name} {form}"), stride, room, sort, &mut pages);
                    };
                    check("back to back", n, (count * n, pads), &methods.back_to_back);
                    check("aligned", n, (count * n, pads), &methods.aligned);
                    // The method works out the count of arrays from the length of the slice. The
                    // longest slice of a count ends one value before the end of one more array,
                    // and the shortest slice ends with the last array.
                    let strided = |values: &mut [T]| (methods.strided)(values, stride);
                    let longest = count * stride + (n - 1);
                    check("strided", stride, (longest, pads), &strided);
                    if count > 0 {
                        let shortest = (count - 1) * stride + n;
                        check("strided to the end", stride, (shortest, 0), &strided);
                    }
                }
            }
        }
    }
}

/// `Arrays` holds the arrays of one multi and the answers of the reference sort.
struct Arrays<'a, T> {
    arrays: &'a [Vec<T>],
    wanted: Vec<Vec<T>>,
    /// The values of one array.
    n: usize,
}

impl<T: Element> Arrays<'_, T> {
    fn new(arrays: &[Vec<T>], n: usize, order: Order) -> Arrays<'_, T> {
        let wanted = arrays.iter().map(|array| expected(array, order)).collect();
        Arrays { arrays, wanted, n }
    }

    /// `check` lays the arrays `stride` values apart at the end of the room of `pages`, with
    /// `pads` values behind the multi, hands `sort` the `span` values from the
    /// first array on, and compares every array with the reference sort. No byte that belongs
    /// to no array may change: the bytes in front of the first array, between the arrays, and
    /// after the last array all count.
    fn check(
        &self,
        what: &str,
        stride: usize,
        (span, pads): (usize, usize),
        sort: impl Fn(&mut [T]),
        pages: &mut Pages,
    ) {
        pages.fill(FILL);
        let values = &mut pages.slice_at::<T>(span + pads, Edge::End)[..span];
        for (index, array) in self.arrays.iter().enumerate() {
            values[index * stride..][..self.n].copy_from_slice(array);
        }
        sort(values);
        let mut written = Vec::new();
        for (index, (array, want)) in self.arrays.iter().zip(&self.wanted).enumerate() {
            let got = &values[index * stride..][..self.n];
            assert!(
                agree(got, want),
                "{what} sorts the multi the wrong way (seed {SEED:#X}):\n\
                 array  {array:?}\nresult {got:?}\nwant   {want:?}",
            );
            let addresses = got.as_ptr_range();
            written.push(addresses.start.addr()..addresses.end.addr());
        }
        let moved = pages.untouched_outside(&written, FILL);
        assert_eq!(
            moved, None,
            "{what}: a byte, which belongs to no array, changed (seed {SEED:#X})"
        );
    }
}

/// `multi_functions!` makes one test per generated multi function, over the CPU
/// feature sets of that function, which the line names. A missing feature set is reported,
/// because the listing of the feature set then goes untested here.
macro_rules! multi_functions {
    ($($back:ident, $aligned:ident, $strided:ident, $ty:ty, $n:literal, $order:ident, [$($feature_set:ident),* $(,)?];)*) => {$(
        #[test]
        fn $back() {
            // The vector stays unmutated as in [`sort_functions!`].
            #[allow(unused_mut)]
            let mut feature_sets: Vec<(&str, Multi<$ty>)> = Vec::new();
            push_multi_feature_sets!(feature_sets, $back, $aligned, $strided, $ty, $n, [$($feature_set),*]);
            run_multi(stringify!($back), $n, Order::$order, &feature_sets);
        }
    )*};
}

include!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../generated/rust/sort_functions.rs"
));

/// The multi form of design decision D17, one test per function, the names of the
/// tests being the names of the back-to-back methods.
mod multi {
    use super::*;

    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../../generated/rust/multi_functions.rs"
    ));
}

/// A stride with no room for an array would overlap two arrays, so the strided
/// method refuses the stride instead of sorting one set of values twice over.
#[test]
#[should_panic(expected = "has no room for an array of 16 values")]
fn a_stride_with_no_room_for_an_array_panics() {
    let mut feature_sets: Vec<(&str, Multi<u32>)> = Vec::new();
    push_multi_feature_sets!(
        feature_sets,
        sort_u32_16_asc_multi,
        sort_u32_16_asc_multi_aligned,
        sort_u32_16_asc_multi_strided,
        u32,
        16,
        [avx512, avx2, sse42, neon, sve2]
    );
    let (_, methods) = feature_sets
        .first()
        .expect("this processor runs the multi form at some feature set");
    let mut values = [0_u32; 40];
    (methods.strided)(&mut values, 8);
}

/// The guard values have teeth: a function that sorts every array right and
/// writes one value outside the arrays anyway fails the check of the guards.
#[test]
#[should_panic(expected = "which belongs to no array")]
fn a_multi_that_writes_past_its_last_array_is_caught() {
    let mut rng = Rng::new(SEED);
    let arrays = [(); 2].map(|()| drawn(&mut rng, 4, <u32 as Element>::random));
    let stride = 5;
    let sort = |values: &mut [u32]| {
        // Sort both arrays the way the check expects, then write one value past the last array.
        for start in [0, stride] {
            <u32 as Element>::reference(&mut values[start..start + 4]);
        }
        let last = values.len() - 1;
        values[last] = values[last].wrapping_add(1);
    };
    let multi = Arrays::new(&arrays, 4, Order::Ascending);
    let mut pages = Pages::reserve();
    multi.check("a multi", stride, (2 * stride + 3, 0), sort, &mut pages);
}
