//! Every generated sort function, at every CPU feature set of that function that the
//! processor of the machine has, returns exactly what the sort of the standard
//! library returns: `sort_unstable`
//! for the integers, sorting by `total_cmp` for the 32 and 64-bit floats, and the
//! total order of `Ord` for the two 16-bit floats (design
//! decision D3). The inputs are every input of 0s and 1s up to 16 values, edge
//! values, and random values. The generated list names the feature sets of each
//! function, which differ by element type: only the AVX-512 FP16 and AVX10.2
//! feature sets compare the two 16-bit floats, and the processor of the machine may lack
//! either. The
//! two Arm feature sets run on AArch64 Linux.
//!
//! The `multi` module adds the multi form of every function (design decision
//! D17). The form sorts `count` arrays at a stride, with guard values between the
//! arrays and after the last one that must not change, in storage that starts
//! off a 64-byte boundary.

use std::ops::Range;

use sortnet_mlir::Aligned;
use sortnet_mlir::{BF16, F16};
use sortnet_testkit::guard::first_moved;
use sortnet_testkit::timing::SEED;
use sortnet_testkit::{Element, Order, Rng, expected};

/// Random inputs per function and kind of draw.
const RANDOM_INPUTS: usize = 3_000;
/// Up to `MAX_EXHAUSTIVE` values, a test tries every input of 0s and 1s.
const MAX_EXHAUSTIVE: usize = 16;
/// Random inputs per function, array count and stride of the multi form. The
/// multi tests repeat every layout for every function and feature set, so the multi tests
/// draw
/// far fewer inputs than the single-array checks do.
const MULTI_INPUTS: usize = 40;
/// The array counts of the multi form, zero included: the multi of none must
/// touch nothing.
const MULTI_COUNTS: [usize; 3] = [0, 1, 5];

/// The sort function of one CPU feature set.
type Sort<T, const N: usize> = Box<dyn Fn(&mut Aligned<[T; N]>)>;
/// The multi method that takes the arrays one after another.
type BackToBack<T, const N: usize> = dyn Fn(&mut [[T; N]]);
/// The multi method that takes one aligned array each.
type AlignedSort<T, const N: usize> = dyn Fn(&mut [Aligned<[T; N]>]);
/// The multi method that takes the values of a strided multi, which works out the count
/// of arrays from the number of values and the stride.
type StridedSort<T> = dyn Fn(&mut [T], usize);

/// The three multi methods of one function at one CPU feature set (design decision
/// D17). Each method sorts one set of arrays, laid out the way the name of the method
/// says: one array
/// after another, one aligned array each, or one array at every `stride`th
/// value.
struct Multi<T, const N: usize> {
    /// The method that takes the arrays one after another.
    back_to_back: Box<BackToBack<T, N>>,
    /// The method that takes one aligned array each.
    aligned: Box<AlignedSort<T, N>>,
    /// The method that takes the values of a strided multi, which works out the count of
    /// arrays from the number of values and the stride.
    strided: Box<StridedSort<T>>,
}

/// One check of the multi form, described for the message of an assertion of the check.
#[derive(Clone, Copy)]
struct Case<'a> {
    /// The multi function under test.
    name: &'a str,
    /// The CPU feature set that runs the check.
    feature_set: &'a str,
    /// The layout the check puts the arrays in.
    form: &'a str,
    /// The order the function sorts in.
    order: Order,
    /// The seed of the random inputs, for repeating a failed run.
    seed: u64,
}

/// `case_of` is `case` of another layout of one multi.
fn case_of<'a>(case: Case<'a>, form: &'a str) -> Case<'a> {
    Case { form, ..case }
}

impl Case<'_> {
    /// `message` is the head of the message of an assertion of the check.
    fn message(&self) -> String {
        format!(
            "{} at {} sorts the multi {} the wrong way (seed {:#X})",
            self.name, self.feature_set, self.form, self.seed
        )
    }
}

/// `check` runs every feature set on `input` and compares each result with the
/// reference sort.
fn check<T: Element, const N: usize>(
    name: &str,
    order: Order,
    feature_sets: &[(&str, Sort<T, N>)],
    input: [T; N],
) {
    let expected = expected(&input, order);
    for (feature_set, sort) in feature_sets {
        let mut values = Aligned(input);
        sort(&mut values);
        let same = values.0.iter().zip(&expected).all(|(&a, &b)| T::same(a, b));
        assert!(
            same,
            "{name} at {feature_set} (seed {SEED:#X}):\ninput    {input:?}\nresult   {:?}\nexpected {expected:?}",
            values.0
        );
    }
}

/// `run` checks one function on every kind of input. A function of no feature set that
/// the processor of the machine has is reported and passes: the listing of the function
/// needs a CPU that only another machine has, such as a `bf16` sort without AVX10.2. The
/// names of the feature sets come from the generated list, so an unknown name is a
/// compile error, and a test of `xtask` checks that list against the catalog.
fn run<T: Element, const N: usize>(name: &str, order: Order, feature_sets: &[(&str, Sort<T, N>)]) {
    if feature_sets.is_empty() {
        eprintln!("{name}: this processor runs none of its feature sets, so the check is skipped");
        return;
    }
    let mut rng = Rng::new(SEED);
    if N <= MAX_EXHAUSTIVE {
        for bits in 0..(1_u32 << N) {
            let input = std::array::from_fn(|p| T::zero_one((bits >> p) & 1 == 1));
            check(name, order, feature_sets, input);
        }
    } else {
        for _ in 0..RANDOM_INPUTS {
            // A different density of 1s for each input, so that inputs with
            // few 1s and with few 0s occur.
            let threshold = rng.next_u64() % (N as u64 + 1);
            let input =
                std::array::from_fn(|_| T::zero_one(rng.next_u64() % (N as u64) < threshold));
            check(name, order, feature_sets, input);
        }
    }
    let edges = T::edges();
    for start in 0..edges.len() {
        let input = std::array::from_fn(|p| edges[(start + p) % edges.len()]);
        check(name, order, feature_sets, input);
        let input = std::array::from_fn(|p| edges[(start + p * 7) % edges.len()]);
        check(name, order, feature_sets, input);
    }
    for _ in 0..RANDOM_INPUTS {
        let input = std::array::from_fn(|_| T::random(&mut rng));
        check(name, order, feature_sets, input);
        let input = std::array::from_fn(|_| T::small(&mut rng));
        check(name, order, feature_sets, input);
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
    ($feature_sets:ident, $method:ident, [$($feature_set:ident),* $(,)?]) => {
        $(sortnet_testkit::offer_at!(
            $feature_set, into $feature_sets, report stringify!($method),
            |token, name| (name, Box::new(move |v| token.$method(v)))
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
            let mut feature_sets: Vec<(&str, Sort<$ty, $n>)> = Vec::new();
            push_feature_sets!(feature_sets, $method, [$($feature_set),*]);
            if feature_sets.is_empty() {
                eprintln!(
                    "{}: this processor runs none of [{}] feature sets, so the check is skipped",
                    stringify!($method),
                    stringify!($($feature_set),*),
                );
                return;
            }
            run::<$ty, $n>(stringify!($method), Order::$order, &feature_sets);
        }
    )*};
}

/// `push_multi_feature_sets!` adds one entry of `feature_sets` per CPU feature set of the function
/// that the processor of the machine runs, each holding the three multi methods of one
/// function. The generated list names the feature sets (see [`push_feature_sets!`]).
macro_rules! push_multi_feature_sets {
    ($feature_sets:ident, $back:ident, $aligned:ident, $strided:ident, [$($feature_set:ident),* $(,)?]) => {
        $(sortnet_testkit::offer_at!(
            $feature_set, into $feature_sets, report stringify!($back),
            |token, name| (name, Multi {
                back_to_back: Box::new(move |v| token.$back(v)),
                aligned: Box::new(move |v| token.$aligned(v)),
                strided: Box::new(move |v, s| token.$strided(v, s)),
            })
        );)*
    };
}

/// `run_multi` checks the three multi methods of one function, at every array
/// count of [`MULTI_COUNTS`] and at a stride equal to the length of an array and
/// at one larger, which puts the arrays both back to back and apart. A function of
/// no feature set that the processor of the machine has is reported and passes, as in
/// [`run`].
fn run_multi<T: Element + 'static, const N: usize>(
    name: &str,
    order: Order,
    feature_sets: &[(&str, Multi<T, N>)],
) {
    if feature_sets.is_empty() {
        eprintln!("{name}: this processor runs none of its feature sets, so the check is skipped");
        return;
    }
    let mut rng = Rng::new(SEED);
    for count in MULTI_COUNTS {
        for stride in [N, N + 1] {
            for _ in 0..MULTI_INPUTS {
                let mut arrays: Vec<[T; N]> = Vec::with_capacity(count);
                for _ in 0..count {
                    arrays.push(std::array::from_fn(|_| T::random(&mut rng)));
                }
                for (feature_set, methods) in feature_sets {
                    let case = Case {
                        name,
                        feature_set,
                        form: "",
                        order,
                        seed: SEED,
                    };
                    check_back_to_back(
                        case_of(case, "back to back"),
                        &methods.back_to_back,
                        &arrays,
                        &mut rng,
                    );
                    check_aligned(
                        case_of(case, "aligned"),
                        &methods.aligned,
                        &arrays,
                        &mut rng,
                    );
                    check_strided(
                        case_of(case, "strided"),
                        &methods.strided,
                        &arrays,
                        stride,
                        &mut rng,
                    );
                }
            }
        }
    }
}

/// `storage` returns a vector of `len` random values and the number of values that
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

/// `placed` writes `arrays` into `values` at `front` values of the vector, one every
/// `stride`th value, and returns the values from before the write, which are the
/// guards every check reads back afterwards.
fn placed<T: Element, const N: usize>(
    values: &mut [T],
    arrays: &[[T; N]],
    front: usize,
    stride: usize,
) -> Vec<T> {
    for (index, array) in arrays.iter().enumerate() {
        values[front + index * stride..][..N].copy_from_slice(array);
    }
    values.to_vec()
}

/// `check_sorted` compares every array of the multi, read out of `values` at the stride
/// of the multi, with the reference sort.
fn check_sorted<T: Element, const N: usize>(
    case: Case,
    arrays: &[[T; N]],
    values: &[T],
    front: usize,
    stride: usize,
) {
    for (index, array) in arrays.iter().enumerate() {
        let start = front + index * stride;
        let want = expected(array, case.order);
        let got = &values[start..start + N];
        let same = got.iter().zip(&want).all(|(&a, &b)| T::same(a, b));
        assert!(
            same,
            "{}:\narray  {array:?}\nresult {got:?}\nwant   {want:?}",
            case.message(),
        );
    }
}

/// `check_untouched` compares every value of `values` that holds no array of the
/// multi with the value drawn before the call, so that a function that writes
/// outside the arrays that the function sorts cannot pass. The values in front of the
/// first array, the values between the arrays, and the values after the last array all
/// count.
fn check_untouched<T: Element>(
    case: Case,
    values: &[T],
    before: &[T],
    front: usize,
    stride: usize,
    count: usize,
    n: usize,
) {
    // The places the multi owns: the first `n` values of each of the `count` arrays
    // that stand `stride` apart behind `front`.
    let written: Vec<Range<usize>> = (0..count)
        .map(|index| {
            let start = front + index * stride;
            start..start + n
        })
        .collect();
    let Some(offset) = first_moved(before, values, &written) else {
        return;
    };
    let (was, got) = (before[offset], values[offset]);
    panic!(
        "{}: value {offset}, which belongs to no array, changed from {was:?} to {got:?}",
        case.message(),
    );
}

/// `check_back_to_back` runs the method that takes the arrays one after another.
fn check_back_to_back<T: Element, const N: usize>(
    case: Case,
    sort: &BackToBack<T, N>,
    arrays: &[[T; N]],
    rng: &mut Rng,
) {
    let (mut values, front) = storage(arrays.len() * N, rng);
    let before = placed(&mut values, arrays, front, N);
    {
        let (multi, _) = values[front..front + arrays.len() * N].as_chunks_mut::<N>();
        sort(multi);
    }
    check_sorted(case, arrays, &values, front, N);
    check_untouched(case, &values, &before, front, N, arrays.len(), N);
}

/// `check_aligned` runs the method that takes one aligned array each. The
/// aligned layout cannot start off a 64-byte boundary, which is what makes the aligned
/// form aligned; the off-boundary storage is the check of the other two forms. One
/// array more than the multi holds stands after the multi, where an array that writes
/// past the end of the array would land.
fn check_aligned<T: Element, const N: usize>(
    case: Case,
    sort: &AlignedSort<T, N>,
    arrays: &[[T; N]],
    rng: &mut Rng,
) {
    let mut values: Vec<Aligned<[T; N]>> = (0..arrays.len() + 1)
        .map(|_| Aligned(std::array::from_fn(|_| T::random(rng))))
        .collect();
    for (index, array) in arrays.iter().enumerate() {
        values[index].0 = *array;
    }
    let before = values.clone();
    sort(&mut values[..arrays.len()]);
    for (index, array) in arrays.iter().enumerate() {
        let want = expected(array, case.order);
        let got = &values[index].0;
        let same = got.iter().zip(&want).all(|(&a, &b)| T::same(a, b));
        assert!(
            same,
            "{}:\narray  {array:?}\nresult {got:?}\nwant   {want:?}",
            case.message(),
        );
    }
    let guard = &values[arrays.len()].0;
    let same = guard
        .iter()
        .zip(&before[arrays.len()].0)
        .all(|(&a, &b)| T::same(a, b));
    assert!(
        same,
        "{}: the array after the last one of the multi changed",
        case.message(),
    );
}

/// `check_strided` runs the method that takes the values of a strided multi,
/// which counts the arrays from the number of values and the stride. The slice given to
/// the method holds exactly `count * stride + (n - 1)` values, so the last array ends
/// one value before the end of the slice and the count that the function works out is the
/// count drawn here. What stands behind the slice is a guard too.
fn check_strided<T: Element, const N: usize>(
    case: Case,
    sort: &StridedSort<T>,
    arrays: &[[T; N]],
    stride: usize,
    rng: &mut Rng,
) {
    let span = arrays.len() * stride + (N - 1);
    let (mut values, front) = storage(span, rng);
    let before = placed(&mut values, arrays, front, stride);
    sort(&mut values[front..front + span], stride);
    check_sorted(case, arrays, &values, front, stride);
    check_untouched(case, &values, &before, front, stride, arrays.len(), N);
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
            let mut feature_sets: Vec<(&str, Multi<$ty, $n>)> = Vec::new();
            push_multi_feature_sets!(feature_sets, $back, $aligned, $strided, [$($feature_set),*]);
            run_multi::<$ty, $n>(stringify!($back), Order::$order, &feature_sets);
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
    let mut feature_sets: Vec<(&str, Multi<u32, 16>)> = Vec::new();
    push_multi_feature_sets!(
        feature_sets,
        sort_u32_16_asc_multi,
        sort_u32_16_asc_multi_aligned,
        sort_u32_16_asc_multi_strided,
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
    let case = Case {
        name: "a multi that writes past its last array",
        feature_set: "the test",
        form: "strided",
        order: Order::Ascending,
        seed: 0,
    };
    let mut rng = Rng::new(0);
    let arrays: Vec<[u32; 4]> = (0..2)
        .map(|_| std::array::from_fn(|_| <u32 as Element>::random(&mut rng)))
        .collect();
    let stride = 5;
    check_strided(
        case,
        &|values: &mut [u32], stride| {
            // Sort both arrays the way the check expects, then write one value
            // past the last array.
            for start in [0, stride] {
                <u32 as Element>::reference(&mut values[start..start + 4]);
            }
            let last = values.len() - 1;
            values[last] = values[last].wrapping_add(1);
        },
        &arrays,
        stride,
        &mut rng,
    );
}
