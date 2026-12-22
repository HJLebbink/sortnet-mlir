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
//! D17). The form sorts `count` arrays at a stride, with guard values between the
//! arrays and after the last one that must not change, in storage that starts
//! off a 64-byte boundary.
//!
//! The checks take slices and the length of an array as a value. A check that was generic over
//! the length would be compiled for each of the 346 pairs of a type and a length, which takes
//! more than 3 GB of memory.

use std::ops::Range;

use sortnet_mlir::Aligned;
use sortnet_mlir::{BF16, F16};
use sortnet_testkit::guard::first_moved;
use sortnet_testkit::timing::SEED;
use sortnet_testkit::{Element, Order, Rng, agree, expected};

/// Random inputs per function and kind of draw.
const RANDOM_INPUTS: usize = 3_000;
/// Up to `MAX_EXHAUSTIVE` values, a test tries every input of 0s and 1s.
const MAX_EXHAUSTIVE: usize = 16;
/// Random inputs per function, array count and stride of the multi form. The
/// multi tests repeat every layout for every function and feature set, so the multi tests
/// draw far fewer inputs than the single-array checks do.
const MULTI_INPUTS: usize = 40;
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
    /// The values hold one array more than the method sorts, as a guard.
    aligned: Sort<T>,
    strided: StridedSort<T>,
}

/// `in_aligned` hands the values of `values` to `sort` in aligned arrays of `N` values, and
/// brings the answers back.
fn in_aligned<T: Copy, const N: usize>(
    values: &mut [T],
    sort: impl FnOnce(&mut [Aligned<[T; N]>]),
) {
    let (arrays, _) = values.as_chunks_mut::<N>();
    let mut aligned: Vec<Aligned<[T; N]>> = arrays.iter().map(|array| Aligned(*array)).collect();
    sort(&mut aligned);
    for (array, sorted) in arrays.iter_mut().zip(&aligned) {
        *array = sorted.0;
    }
}

/// `check` runs every feature set on `input` and compares each result with the
/// reference sort.
fn check<T: Element>(name: &str, order: Order, feature_sets: &[(&str, Sort<T>)], input: &[T]) {
    let expected = expected(input, order);
    for (feature_set, sort) in feature_sets {
        let mut values = input.to_vec();
        sort(&mut values);
        assert!(
            agree(&values, &expected),
            "{name} at {feature_set} (seed {SEED:#X}):\n\
             input    {input:?}\nresult   {values:?}\nexpected {expected:?}",
        );
    }
}

/// `run` checks one function of `n` values on every kind of input. A function of no feature
/// set that the processor of the machine has is reported and passes: the listing of the
/// function needs a CPU that only another machine has, such as a `bf16` sort without AVX10.2.
/// The names of the feature sets come from the generated list, so an unknown name is a
/// compile error, and a test of `xtask` checks that list against the catalog.
fn run<T: Element>(name: &str, n: usize, order: Order, feature_sets: &[(&str, Sort<T>)]) {
    if feature_sets.is_empty() {
        eprintln!("{name}: this processor runs none of its feature sets, so the check is skipped");
        return;
    }
    let check = |input: Vec<T>| check(name, order, feature_sets, &input);
    let mut rng = Rng::new(SEED);
    if n <= MAX_EXHAUSTIVE {
        for bits in 0..(1_u32 << n) {
            check((0..n).map(|p| T::zero_one((bits >> p) & 1 == 1)).collect());
        }
    } else {
        for _ in 0..RANDOM_INPUTS {
            let threshold = rng.next_u64() % (n as u64 + 1);
            let mut draw = |_| T::zero_one(rng.next_u64() % (n as u64) < threshold);
            check((0..n).map(&mut draw).collect());
        }
    }
    let edges = T::edges();
    for start in 0..edges.len() {
        for step in [1, 7] {
            check(
                (0..n)
                    .map(|p| edges[(start + p * step) % edges.len()])
                    .collect(),
            );
        }
    }
    for _ in 0..RANDOM_INPUTS {
        check((0..n).map(|_| T::random(&mut rng)).collect());
        check((0..n).map(|_| T::small(&mut rng)).collect());
    }
}

/// `push_feature_sets!` adds one entry of `feature_sets` per CPU feature set of the
/// function that the processor of the machine runs, each holding the `$method` sort. The
/// generated list names the feature sets of the function, because the sets differ by
/// element type: only two of the sets
/// compare the two 16-bit floats. The table of `sortnet_testkit::offer_at` names the token
/// of each word, and an instruction set offers the methods of the instruction set on the
/// target of that instruction set only, because
/// `global_asm!` assembles a listing of the other set nowhere
/// (`docs/design-rules.md` rule 10).
macro_rules! push_feature_sets {
    ($feature_sets:ident, $method:ident, $ty:ty, $n:literal, [$($feature_set:ident),* $(,)?]) => {
        $(sortnet_testkit::offer_at!(
            $feature_set, into $feature_sets, report stringify!($method),
            |token, name| (name, Box::new(move |values: &mut [$ty]| {
                in_aligned::<$ty, $n>(values, |arrays| token.$method(&mut arrays[0]));
            }))
        );)*
    };
}

/// `sort_functions!` makes one test per generated function, over the CPU feature sets
/// of that function, which the line names. A missing feature set is reported, because
/// the listing of the feature set then goes untested here. The last word says whether the
/// drop-in
/// sort has the masked listing of the function; the row of that question belongs to the
/// `dropin` test, not to the checks here.
macro_rules! sort_functions {
    ($($method:ident, $ty:ty, $n:literal, $order:ident, [$($feature_set:ident),* $(,)?], $drop_in:ident;)*) => {$(
        #[test]
        fn $method() {
            // The x86 arms of `push_feature_sets!` expand to nothing on AArch64
            // Linux, so a function whose listings stand at x86 feature sets alone
            // leaves the vector unmutated there.
            #[allow(unused_mut)]
            let mut feature_sets: Vec<(&str, Sort<$ty>)> = Vec::new();
            push_feature_sets!(feature_sets, $method, $ty, $n, [$($feature_set),*]);
            if feature_sets.is_empty() {
                eprintln!(
                    "{}: this processor runs none of [{}] feature sets, so the check is skipped",
                    stringify!($method),
                    stringify!($($feature_set),*),
                );
                return;
            }
            run::<$ty>(stringify!($method), $n, Order::$order, &feature_sets);
        }
    )*};
}

/// `push_multi_feature_sets!` adds one entry of `feature_sets` per CPU feature set of the function
/// that the processor of the machine runs, each holding the three multi methods of one
/// function. The generated list names the feature sets (see [`push_feature_sets!`]).
macro_rules! push_multi_feature_sets {
    ($feature_sets:ident, $back:ident, $aligned:ident, $strided:ident, $ty:ty, $n:literal, [$($feature_set:ident),* $(,)?]) => {
        $(sortnet_testkit::offer_at!(
            $feature_set, into $feature_sets, report stringify!($back),
            |token, name| (name, Multi {
                back_to_back: Box::new(move |values: &mut [$ty]| {
                    token.$back(values.as_chunks_mut::<$n>().0);
                }),
                aligned: Box::new(move |values: &mut [$ty]| {
                    in_aligned::<$ty, $n>(values, |arrays| {
                        let (_guard, multi) = arrays.split_last_mut().expect("a guard array");
                        token.$aligned(multi);
                    });
                }),
                strided: Box::new(move |values, stride| token.$strided(values, stride)),
            })
        );)*
    };
}

/// `run_multi` checks the three multi methods of one function of `n` values, at every array
/// count of [`MULTI_COUNTS`] and, for the strided method, at a stride equal to the length of
/// an array and at one larger, which puts the arrays both back to back and apart. A function
/// of no feature set that the processor of the machine has is reported and passes, as in
/// [`run`].
fn run_multi<T: Element>(name: &str, n: usize, order: Order, feature_sets: &[(&str, Multi<T>)]) {
    if feature_sets.is_empty() {
        eprintln!("{name}: this processor runs none of its feature sets, so the check is skipped");
        return;
    }
    let mut rng = Rng::new(SEED);
    for count in MULTI_COUNTS {
        for stride in [n, n + 1] {
            for _ in 0..MULTI_INPUTS {
                let arrays: Vec<Vec<T>> = (0..count)
                    .map(|_| (0..n).map(|_| T::random(&mut rng)).collect())
                    .collect();
                let multi = Arrays::new(&arrays, n, order);
                for (feature_set, methods) in feature_sets {
                    let name = format!("{name} at {feature_set}");
                    // The aligned method gets one array more than it sorts. The slice of the
                    // strided method ends one value before the end of one more array, so the
                    // count that the method works out is the count drawn here.
                    let sort = &methods.back_to_back;
                    multi.check(
                        &format!("{name} back to back"),
                        n,
                        count * n,
                        sort,
                        &mut rng,
                    );
                    let sort = &methods.aligned;
                    multi.check(
                        &format!("{name} aligned"),
                        n,
                        (count + 1) * n,
                        sort,
                        &mut rng,
                    );
                    let sort = |values: &mut [T]| (methods.strided)(values, stride);
                    let span = count * stride + (n - 1);
                    multi.check(&format!("{name} strided"), stride, span, sort, &mut rng);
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

    /// `check` lays the arrays `stride` values apart, hands `sort` the `span` values from the
    /// first array on, and compares every array with the reference sort. No value that belongs
    /// to no array may change: the values in front of the first array, between the arrays, and
    /// after the last array all count.
    fn check(
        &self,
        what: &str,
        stride: usize,
        span: usize,
        sort: impl Fn(&mut [T]),
        rng: &mut Rng,
    ) {
        let (mut values, front) = storage(span, rng);
        let places: Vec<Range<usize>> = (0..self.arrays.len())
            .map(|index| front + index * stride..front + index * stride + self.n)
            .collect();
        for (place, array) in places.iter().zip(self.arrays) {
            values[place.clone()].copy_from_slice(array);
        }
        let before = values.clone();
        sort(&mut values[front..front + span]);
        for ((place, array), want) in places.iter().zip(self.arrays).zip(&self.wanted) {
            let got = &values[place.clone()];
            assert!(
                agree(got, want),
                "{what} sorts the multi the wrong way (seed {SEED:#X}):\n\
                 array  {array:?}\nresult {got:?}\nwant   {want:?}",
            );
        }
        if let Some(at) = first_moved(&before, &values, &places) {
            panic!(
                "{what} (seed {SEED:#X}): value {at}, which belongs to no array, changed from \
                 {:?} to {:?}",
                before[at], values[at],
            );
        }
    }
}

/// `storage` returns a vector of more than `len` random values and the number of values that
/// stand in front of the multi. The multi starts so many values into the vector,
/// at a multiple of sixteen bytes, because a value of the multi is never moved
/// by less than that, and at the first such start that misses a 64-byte
/// boundary, which is the storage the multi form has to sort.
fn storage<T: Element>(len: usize, rng: &mut Rng) -> (Vec<T>, usize) {
    let values_per_step = 16 / std::mem::size_of::<T>();
    let mut values: Vec<T> = (0..len + 4 * values_per_step)
        .map(|_| T::random(rng))
        .collect();
    let base = values.as_mut_ptr() as usize;
    let front = (1..=4)
        .map(|step| step * values_per_step)
        .find(|&skip| !(base + skip * std::mem::size_of::<T>()).is_multiple_of(64))
        .expect("one start of four steps of sixteen bytes misses the 64-byte boundary");
    (values, front)
}

/// `multi_functions!` makes one test per generated multi function, over the CPU
/// feature sets of that function, which the line names. A missing feature set is reported,
/// because the listing of the feature set then goes untested here.
macro_rules! multi_functions {
    ($($back:ident, $aligned:ident, $strided:ident, $ty:ty, $n:literal, $order:ident, [$($feature_set:ident),* $(,)?];)*) => {$(
        #[test]
        fn $back() {
            // The x86 arms of `push_multi_feature_sets!` expand to nothing on
            // AArch64 Linux, so a function whose listings stand at x86 feature
            // sets alone leaves the vector unmutated there.
            #[allow(unused_mut)]
            let mut feature_sets: Vec<(&str, Multi<$ty>)> = Vec::new();
            push_multi_feature_sets!(feature_sets, $back, $aligned, $strided, $ty, $n, [$($feature_set),*]);
            run_multi::<$ty>(stringify!($back), $n, Order::$order, &feature_sets);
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
    let arrays: Vec<Vec<u32>> = (0..2)
        .map(|_| (0..4).map(|_| <u32 as Element>::random(&mut rng)).collect())
        .collect();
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
    multi.check(
        "a multi that writes past its last array",
        stride,
        2 * stride + 3,
        sort,
        &mut rng,
    );
}
