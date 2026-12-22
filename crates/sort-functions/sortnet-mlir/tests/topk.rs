//! Every generated top-k function of design decision D24 hands back the values that
//! the reference sort keeps at one end of the sort. A function takes one aligned
//! array read-only and writes the `k` answers of the function into an array of the
//! caller's own, in any order. The check sorts the answer and compares the answer
//! with the `k` values that the reference holds at the end of the sort that the
//! function names. The largest form of a shape
//! answers with the `k` largest of the input. The smallest form applies that
//! network with every compare the other way round and answers with the `k` smallest.
//! One shape has a listing per CPU feature set of the family that pays for the
//! listing, and the generated list names the feature sets, so one set of checks runs the
//! listing of each feature set ([`push_topk_feature_sets!`]).
//!
//! The inputs are the edge values of the type, an
//! input where one value fills the array, an input in order, the reverse of an input,
//! an input whose `k` answers all stand in the first register, a random input, and a
//! small random input. The edge values carry the quiet NaNs and both zeros for the
//! floats, which the order of `total_cmp` puts above every number and below the
//! negatives (design decision D3), and the smallest and largest number for the
//! integers.
//!
//! Two further checks hold the promise of the form beyond the answer: the function
//! leaves the array that the function reads exactly as the caller left the array, and
//! writes nothing outside the `k` values given to the function, which the guard values
//! around the answer catch.
//!
//! Five tests run the largest listing of a shape through the reference of the
//! smallest family: one over each shape that the family grew by at the AVX-512
//! feature set, and three over the shapes new to one feature set of design decision
//! D6. The five tests show that the two ends answer differently and that the check of
//! the smallest forms tells the two forms apart.
//!
//! The pointer form, the multi form, and the tests that name one AVX-512 listing are
//! built only where the `Avx512` import is built. The two forms stand at the AVX-512
//! feature set alone (`topk_masked_at!`), and an AArch64 Linux build
//! assembles no x86 listing, so an Arm build keeps neither form. Every other test
//! asks each CPU feature set of the shape whether the processor of the machine runs
//! the listing of the feature set, which is how the NEON and SVE2 listings of design
//! decision D23 get checked on an Arm machine.
//!
//! The last test runs the checks again on two counts that the family table holds no row
//! for: the 4 largest and the 16 largest of 64 `u32`. `cargo xtask gen` builds the
//! two listings beside the family, and the two show that `k` reaches the network
//! builder, the listing and the method of the token as one parameter.

use sortnet_mlir::Aligned;
#[cfg(not(sortnet_asm_arm))]
use sortnet_mlir::Avx512;
#[cfg(not(sortnet_asm_arm))]
use sortnet_testkit::edge_input;
use sortnet_testkit::guard::Guarded;
#[cfg(not(sortnet_asm_arm))]
use sortnet_testkit::guard::{GUARDS, first_moved};
use sortnet_testkit::timing::SEED;
use sortnet_testkit::{
    Element, End, Input, Order, RANDOM_INPUTS, Rng, Shapes, expected, inputs, keeps, kept,
};
#[cfg(not(sortnet_asm_arm))]
use std::ops::Range;

/// Random inputs per function and per length of the pointer form. The form runs at
/// five lengths of a shape, so the draws of one shape are the multiple of that.
#[cfg(not(sortnet_asm_arm))]
const POINTER_RANDOM_INPUTS: usize = 30;
/// The counts of arrays the multi form runs at, zero included: a multi of none has
/// no answer to write and no byte to read (design decision D17).
#[cfg(not(sortnet_asm_arm))]
const MULTI_COUNTS: [usize; 3] = [0, 1, 3];
/// Random arrays per function, count and stride of the multi form.
#[cfg(not(sortnet_asm_arm))]
const MULTI_RANDOM_INPUTS: usize = 20;

/// The kinds of input the checks of the top-k family run. The answers of the shape
/// stand at the front of one input, which is where a network that reads only the
/// registers answers wrong.
const fn shapes(end: End, kept: usize) -> Shapes {
    Shapes {
        edges: true,
        kept_in_front: Some((end, kept)),
        zero_one: false,
    }
}

/// The top-k method of one function, which answers with the `K` values that the end
/// of the order of the method holds in a plain sort of the `N` values of the array.
type TopK<T, const N: usize, const K: usize> = Box<dyn Fn(&Aligned<[T; N]>, &mut [T; K])>;

/// `check` runs `top` on one input and compares the answer with the values that the
/// reference sort keeps at `end`. The answer sits between guard values, so a
/// function that writes past the guard shows up as a changed guard too.
fn check<T: Element, const N: usize, const K: usize>(
    name: &str,
    top: &TopK<T, N, K>,
    input: &Input<T, N>,
    end: End,
    seed: u64,
) {
    let Input {
        values: input,
        kind,
        zero_one: _,
    } = *input;
    let wanted = kept::<T, K>(&input, end);
    // The memory of the answer, with a guard of the type of the answer on each side. A
    // write outside the `K` answers shows up as a guard that changed.
    let mut buffer = Guarded::<T>::new(&mut Rng::new(seed), K);
    let values = Aligned(input);
    top(&values, buffer.answers::<K>());
    let answer = *buffer.answers::<K>();
    assert!(
        buffer.first_moved().is_none(),
        "{name} wrote outside the {K} values it is given, on the {kind} input \
         (seed {seed:#X}):\ninput {input:?}\nmemory {:?}",
        buffer.memory(),
    );
    assert!(
        keeps(&answer, &wanted),
        "{name} keeps the wrong values on the {kind} input (seed {seed:#X}):\n\
         input  {input:?}\nanswer {:?}\nwanted {wanted:?}",
        expected(&answer, Order::Ascending),
    );
    assert!(
        values
            .0
            .iter()
            .zip(&input)
            .all(|(&there, &here)| T::same(there, here)),
        "{name} wrote into the array it only reads, on the {kind} input \
         (seed {seed:#X}):\ninput  {input:?}\nafter  {:?}",
        values.0,
    );
}

/// `run` checks one shape on every kind of input, at every feature set of the line
/// that the processor of the machine runs. Each listing gets an aligned copy of the
/// input and guard memory set aside for the listing, which `check` builds per input;
/// a listing that wrote past one of the arrays of the listing would change the memory
/// of the run of the listing.
fn run<T: Element, const N: usize, const K: usize>(
    name: &str,
    end: End,
    functions: &[(&str, TopK<T, N, K>)],
) {
    let seed = SEED;
    let mut rng = Rng::new(seed);
    let inputs = inputs::<T, N>(&mut rng, RANDOM_INPUTS, name, &shapes(end, K));
    for (which, top) in functions {
        let label = format!("{name} at {which}");
        for input in &inputs {
            check(&label, top, input, end, seed);
        }
    }
}

/// `push_topk_feature_sets!` adds one entry of `functions` per CPU feature set of
/// the shape that the processor of the machine runs, each holding the listing of that
/// feature set
/// of the shape. The generated list names the feature sets, the way the sort checks
/// name the listings of the sort
/// (`crates/sort-functions/sortnet-mlir/tests/execution.rs`). The family has no drop-in or multi
/// form, so one method per feature set is all a shape has; the two Arm ones share a
/// function, and the `Sve2` token runs the NEON listing wherever the choice of design
/// decision D23 kept only that one.
macro_rules! push_topk_feature_sets {
    ($functions:ident, $method:ident, $ty:ty, $n:literal, $kept:literal, [$($feature_set:ident),* $(,)?]) => {
        $(sortnet_testkit::offer_at!(
            $feature_set, into $functions, report stringify!($method),
            |token, name| (
                name,
                Box::new(move |values: &Aligned<[$ty; $n]>,
                             out: &mut [$ty; $kept]| {
                    token.$method(values, out)
                }) as TopK<$ty, $n, $kept>,
            )
        );)*
    };
}

/// `topk_functions_at!` makes one test per generated function of the top-k family that
/// answers with the `K` values of `$end`, the end of the order that the listing keeps.
/// The line names the method of the
/// function, the type of the values, the length of the array, the count of values that
/// the function hands back, and the CPU feature sets that hold a listing of the
/// function, which
/// is every feature set of the family whose instructions compare the type and whose
/// registers pay for the shape ([`push_topk_feature_sets!`]). A missing feature set is
/// reported, because the listing of the feature set then goes untested here.
macro_rules! topk_functions_at {
    ($end:ident, $($method:ident, $ty:ty, $n:literal, $kept:literal, [$($feature_set:ident),* $(,)?];)*) => {$(
        #[test]
        fn $method() {
            // The Arm arms of `push_topk_feature_sets!` expand to nothing on a
            // target that is not AArch64 Linux, so a shape the Arm feature sets
            // hold alone leaves the vector unmutated there.
            #[allow(unused_mut)]
            let mut functions: Vec<(&str, TopK<$ty, $n, $kept>)> = Vec::new();
            push_topk_feature_sets!(functions, $method, $ty, $n, $kept, [$($feature_set),*]);
            if functions.is_empty() {
                eprintln!(
                    "{}: this processor runs none of [{}] feature sets, so the check is skipped",
                    stringify!($method),
                    stringify!($($feature_set),*),
                );
                return;
            }
            run::<$ty, $n, $kept>(stringify!($method), End::$end, &functions);
        }
    )*};
}

/// `topk_functions!` makes the tests of [`topk_functions_at!`] for the family that
/// answers with the largest values.
macro_rules! topk_functions {
    ($($line:tt)*) => {
        topk_functions_at!(Largest, $($line)*);
    };
}

/// `topk_smallest_functions!` makes the tests of [`topk_functions_at!`] for the family
/// that answers with the smallest values. The check compares the answer with the `K`
/// smallest of a plain sort of the input.
macro_rules! topk_smallest_functions {
    ($($line:tt)*) => {
        topk_functions_at!(Smallest, $($line)*);
    };
}

include!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../generated/rust/topk_functions.rs"
));

include!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../generated/rust/topk_smallest_functions.rs"
));

/// The two forms of one shape take the answers of the two forms from opposite ends of
/// the order, so the check of the smallest forms has to fail a function that kept the
/// largest. The wrong version here is the largest listing of the shape of 32 `u32`
/// values answering with 8, which the family holds in both forms: on an input whose two
/// ends hold different values, the answer of the wrong version is not the `K` smallest
/// of a plain sort, and a run of the check over such inputs catches every wrong answer.
#[cfg(not(sortnet_asm_arm))]
#[test]
fn a_function_that_kept_the_largest_values_fails_the_check_of_the_smallest_forms() {
    sortnet_testkit::with_token!(
        Avx512 as "AVX-512",
        report "the check of the smallest forms is not run at that feature set",
        otherwise {},
        |token| {
            const N: usize = 32;
            const K: usize = 8;
            let seed = SEED;
            let mut rng = Rng::new(seed);
            let mut passed = 0;
            let mut checked = 0;
            for _ in 0..1_000 {
                let values: [u32; N] = std::array::from_fn(|_| u32::random(&mut rng));
                let mut sorted = values;
                u32::reference(&mut sorted);
                let largest = kept::<u32, K>(&sorted, End::Largest);
                let smallest = kept::<u32, K>(&sorted, End::Smallest);
                // One kind of input that both ends answer alike: the values of the input
                // are all equal, so the sort keeps equal values at either end and no
                // check can tell the two forms apart on the input.
                if largest
                    .iter()
                    .zip(&smallest)
                    .all(|(&a, &b)| u32::same(a, b))
                {
                    continue;
                }
                checked += 1;
                let mut answer = [0_u32; K];
                token.topk_u32_32_k8(&Aligned(values), &mut answer);
                passed += usize::from(keeps(&answer, &smallest));
            }
            assert!(
                checked > 0,
                "every one of the 1_000 random inputs of 32 u32 values answered the two ends \
                 of the order alike, so the run tested nothing (seed {seed:#X})"
            );
            assert_eq!(
                passed, 0,
                "the largest listing of the shape passed the check of the smallest forms on \
                 {passed} of its {checked} inputs, so that check does not tell the two ends \
                 apart (seed {seed:#X})"
            );
        }
    );
}

/// `reject_the_other_end` fails when no `what` of `name` told the two ends of the
/// order apart, or when the listing of one end answered as the other end on any input.
/// `checked` counts the inputs that told the two ends apart and `passed` the inputs
/// that the wrong listing answered rightly.
fn reject_the_other_end(what: &str, name: &str, checked: usize, passed: usize, seed: u64) {
    assert!(
        checked > 0,
        "no {what} of {name} told the two ends apart, so nothing was tested (seed {seed})"
    );
    assert_eq!(
        passed, 0,
        "{name} passed the check of the other end {passed} times, {checked} tested \
         (seed {seed})"
    );
}

/// `the_other_end_is_rejected` runs `largest`, the largest listing of one shape,
/// through the reference of the smallest forms over random inputs whose two ends
/// hold different values, and fails when the listing answers with the `K` smallest
/// on any input. The largest listing of a shape is the wrong version of the
/// smallest form, which makes the run a check of the check. An input whose two ends
/// hold equal values says nothing: no check can tell the two forms apart on such an
/// input.
fn the_other_end_is_rejected<T: Element, const N: usize, const K: usize>(
    name: &str,
    largest: &TopK<T, N, K>,
) {
    // Random inputs per shape.
    const INPUTS: usize = 1_000;
    let seed = SEED;
    let mut rng = Rng::new(seed);
    let mut passed = 0;
    let mut checked = 0;
    for _ in 0..INPUTS {
        let values: [T; N] = std::array::from_fn(|_| T::random(&mut rng));
        let mut sorted = values;
        T::reference(&mut sorted);
        let smallest = kept::<T, K>(&sorted, End::Smallest);
        if kept::<T, K>(&sorted, End::Largest)
            .iter()
            .zip(&smallest)
            .all(|(&a, &b)| T::same(a, b))
        {
            continue;
        }
        checked += 1;
        // The answers start as random values of the type, because an array of random
        // values may not be built from a parameter. The function writes every answer.
        let mut answer: [T; K] = std::array::from_fn(|_| T::random(&mut rng));
        largest(&Aligned(values), &mut answer);
        passed += usize::from(keeps(&answer, &smallest));
    }
    reject_the_other_end("input", name, checked, passed, seed);
}

/// The largest listing of a shape is a deliberately wrong version of the smallest
/// form of the shape, and the check of the smallest forms has to reject the wrong
/// version: on an input
/// whose two ends hold different values, the answer of the largest listing is not
/// the `K` smallest of a plain sort. The shapes here are the shapes that the family
/// grew by, the two counts of `k` beside 8, a new 8-bit width, a new 16-bit one, and the
/// widest array of the family.
#[cfg(not(sortnet_asm_arm))]
#[test]
fn the_largest_form_of_each_new_shape_fails_the_check_of_its_smallest_form() {
    sortnet_testkit::with_token!(
        Avx512 as "AVX-512",
        report "the check of the two ends is not run at that feature set",
        otherwise {},
        |token| {
            let u32_128_k4: TopK<u32, 128, 4> =
                Box::new(move |values, out| token.topk_u32_128_k4(values, out));
            the_other_end_is_rejected("topk_u32_128_k4", &u32_128_k4);
            let u32_512_k16: TopK<u32, 512, 16> =
                Box::new(move |values, out| token.topk_u32_512_k16(values, out));
            the_other_end_is_rejected("topk_u32_512_k16", &u32_512_k16);
            let u8_128_k8: TopK<u8, 128, 8> =
                Box::new(move |values, out| token.topk_u8_128_k8(values, out));
            the_other_end_is_rejected("topk_u8_128_k8", &u8_128_k8);
            let i16_256_k8: TopK<i16, 256, 8> =
                Box::new(move |values, out| token.topk_i16_256_k8(values, out));
            the_other_end_is_rejected("topk_i16_256_k8", &i16_256_k8);
            let u8_2048_k16: TopK<u8, 2048, 16> =
                Box::new(move |values, out| token.topk_u8_2048_k16(values, out));
            the_other_end_is_rejected("topk_u8_2048_k16", &u8_2048_k16);
        }
    );
}

/// The check of the two ends again at one CPU feature set of the family that design
/// decision D24 did not build, for every feature set that the family stands at beside
/// the AVX-512 one ([`push_topk_feature_sets!`]). The shapes are the two smallest of
/// the feature set, the wider of the two the widest that the register counts of the feature
/// set pay for,
/// and the two are new functions of no other feature set: at the AVX2 feature set the 8
/// largest of 64 `u32` in two registers and of 32 in four, at the SSE4.2 feature set
/// the 8 largest of 32 `u8` and of 32 `u16`, at the two Arm feature sets the 4 largest
/// of 128 `u8` and of 32 `u32`, which the `Sve2` token answers with the NEON listing
/// of (design decision D23).
macro_rules! topk_other_end_at {
    ($name:ident, $which:literal,
      [ $( [ $($feature_set:ident),* ], $method:ident, $ty:ty, $n:literal, $kept:literal ),*
        $(,)? ]) => {
        #[test]
        fn $name() {
            $(
                // The Arm arms of `push_topk_feature_sets!` expand to nothing on a
                // target that is not AArch64 Linux, which leaves the vector of the
                // two Arm shapes unmutated there.
                #[allow(unused_mut)]
                let mut largest: Vec<(&str, TopK<$ty, $n, $kept>)> = Vec::new();
                push_topk_feature_sets!(largest, $method, $ty, $n, $kept, [$($feature_set),*]);
                if largest.is_empty() {
                    eprintln!(
                        "{}: this processor runs no {} listing, so the check of the two \
                         ends is skipped",
                        stringify!($method),
                        $which,
                    );
                }
                for (feature_set, listing) in &largest {
                    let label = format!("{} at {feature_set}", stringify!($method));
                    the_other_end_is_rejected(&label, listing);
                }
            )*
        }
    };
}

topk_other_end_at!(
    the_largest_form_of_each_new_shape_at_avx2_fails_the_check_of_its_smallest_form,
    "AVX2",
    [
        [avx2],
        topk_u8_64_k8,
        u8,
        64,
        8,
        [avx2],
        topk_u32_32_k8,
        u32,
        32,
        8
    ]
);

topk_other_end_at!(
    the_largest_form_of_each_new_shape_at_sse42_fails_the_check_of_its_smallest_form,
    "SSE4.2",
    [
        [sse42],
        topk_u8_32_k8,
        u8,
        32,
        8,
        [sse42],
        topk_u16_32_k8,
        u16,
        32,
        8
    ]
);

topk_other_end_at!(
    the_largest_form_of_each_new_shape_at_the_arm_feature_sets_fails_the_check_of_its_smallest_form,
    "Arm",
    [
        [neon, sve2],
        topk_u8_128_k4,
        u8,
        128,
        4,
        [neon, sve2],
        topk_u32_32_k4,
        u32,
        32,
        4
    ]
);

/// The 4 largest and the 16 largest of 64 `u32` answer with what a plain sort of the
/// identical input keeps behind the two counts. `xtask/src/catalog/families.rs` names the two shapes
/// in `TOPK_CHECKS`, and `cargo xtask gen` lowers and binds the two beside the family.
/// The two are rows of no family table, so the test below is the only place that calls
/// the two. The counts reach the selection network of design decision D24, the listing
/// of the network and the method of the token through one `k` that a row of the
/// family takes, and a `k` that reached only part of that path would answer with the
/// wrong values (design decision D24).
#[cfg(not(sortnet_asm_arm))]
#[test]
fn a_count_outside_the_family_table_answers_the_largest_values_of_its_array() {
    sortnet_testkit::with_token!(
        Avx512 as "AVX-512",
        report "the check of the parameter is not run at that feature set",
        otherwise {},
        |token| {
            let four: TopK<u32, 64, 4> =
                Box::new(move |values, out| token.topk_u32_64_k4(values, out));
            run::<u32, 64, 4>("topk_u32_64_k4", End::Largest, &[("AVX-512", four)]);
            let sixteen: TopK<u32, 64, 16> =
                Box::new(move |values, out| token.topk_u32_64_k16(values, out));
            run::<u32, 64, 16>("topk_u32_64_k16", End::Largest, &[("AVX-512", sixteen)]);
        }
    );
}

/// The pointer form of one shape, which answers with the `K` values that the end of the
/// order of the listing holds in the first `length` values of the slice of the caller.
/// The listing reads exactly the
/// `length` values under a mask, which is the promise the guard-page checks of
/// `crates/sort-functions/sortnet-mlir/tests/multi_guard.rs` hold (design decisions D21 and D4).
#[cfg(not(sortnet_asm_arm))]
type TopKPtr<T, const K: usize> = Box<dyn Fn(&[T], &mut [T; K])>;

/// `TopKMulti` calls the multi method of one shape, which answers with `K` values
/// per array of `N` values, both sides back to back.
#[cfg(not(sortnet_asm_arm))]
type TopKMulti<T, const N: usize, const K: usize> = Box<dyn Fn(&[[T; N]], &mut [[T; K]])>;

/// `TopKAligned` calls the multi method of one shape that takes one aligned object
/// per array.
#[cfg(not(sortnet_asm_arm))]
type TopKAligned<T, const N: usize, const K: usize> =
    Box<dyn Fn(&[Aligned<[T; N]>], &mut [[T; K]])>;

/// `TopKStrided` calls the strided multi method of one shape: the values of `count`
/// arrays stand `in_stride` apart, the answers of `count` arrays stand `out_stride`
/// apart.
#[cfg(not(sortnet_asm_arm))]
type TopKStrided<T, const K: usize> = Box<dyn Fn(&[T], usize, &mut [T], usize)>;

/// The three methods of the multi form of one shape at one CPU feature set
/// (design decision D17): the arrays back to back, one aligned object each, and the
/// values of a strided multi, and the answers of the strided multi, which stand at a
/// stride set for the answers.
#[cfg(not(sortnet_asm_arm))]
struct Multi<T, const N: usize, const K: usize> {
    /// The token the methods belong to, in words.
    feature_set: &'static str,
    /// The method that takes the arrays back to back and the answers back to back.
    back_to_back: TopKMulti<T, N, K>,
    /// The method that takes one aligned object per array.
    aligned: TopKAligned<T, N, K>,
    /// The method that takes the values of a strided multi and the values of the
    /// strided answers beside the values of the multi.
    strided: TopKStrided<T, K>,
}

/// `pointer_lengths` returns the counts of values the pointer form of a shape of `n`
/// values and `k` answers is asked for. Twice the count of answers is the smallest
/// the family promises an answer for, and the count beside the largest of the row is
/// where a mask one lane too wide shows up.
#[cfg(not(sortnet_asm_arm))]
fn pointer_lengths(n: usize, k: usize) -> Vec<usize> {
    let floor = 2 * k;
    let mut lengths: Vec<usize> = [floor, floor + 1, n / 2, n - 1, n]
        .into_iter()
        .filter(|&length| (floor..=n).contains(&length))
        .collect();
    lengths.sort_unstable();
    lengths.dedup();
    lengths
}

/// `pointer_inputs` returns the inputs of one length: the edge values of the type
/// rotated and spread, an input in order and the reverse of an input, and the random
/// draws of the run. The inputs are the inputs of the aligned form cut down to
/// `length` values, which is what lets the two forms answer one shape from one draw.
#[cfg(not(sortnet_asm_arm))]
fn pointer_inputs<T: Element, const N: usize>(
    length: usize,
    rng: &mut Rng,
) -> Vec<(Vec<T>, &'static str)> {
    let edges = T::edges();
    let mut inputs = Vec::new();
    for start in 0..edges.len() {
        inputs.push((edge_input(length, start, 1), "rotated edge"));
        inputs.push((edge_input(length, start, 7), "spread edge"));
    }
    for &value in &edges {
        inputs.push((vec![value; length], "repeated edge"));
    }
    let whole: Vec<T> = (0..N).map(|_| T::ordinary(rng)).collect();
    let mut sorted = whole.clone();
    T::reference(&mut sorted);
    inputs.push((sorted[..length].to_vec(), "sorted"));
    let mut reversed = sorted.clone();
    reversed[..length].reverse();
    inputs.push((reversed[..length].to_vec(), "reversed"));
    for _ in 0..POINTER_RANDOM_INPUTS {
        inputs.push(((0..length).map(|_| T::random(rng)).collect(), "random"));
        inputs.push(((0..length).map(|_| T::small(rng)).collect(), "small random"));
    }
    inputs
}

/// `check_pointer` runs the masked listing of one function over the values given to the
/// listing and compares the answer with what the reference sort of the values
/// keeps at `end`. The answer sits between guard values, and the array that the function
/// reads is a copy set aside for the check, so a listing that wrote beside the answers or
/// into the values that the listing only reads is caught here too.
#[cfg(not(sortnet_asm_arm))]
fn check_pointer<T, const K: usize>(
    name: &str,
    kind: &str,
    top: &TopKPtr<T, K>,
    values: &[T],
    end: End,
    seed: u64,
) where
    T: Element,
{
    let wanted = kept::<T, K>(values, end);
    // The memory of the answer, with a guard of the type of the answer on each side.
    let mut buffer = Guarded::<T>::new(&mut Rng::new(seed), K);
    // The caller's slice, which the listing reads and may not write into.
    let mut values = values.to_vec();
    let before = values.clone();
    top(&mut values, buffer.answers::<K>());
    let answer = *buffer.answers::<K>();
    assert!(
        buffer.first_moved().is_none(),
        "{name} wrote outside the {K} values it is given, on the {kind} input of {} \
         values (seed {seed:#X}):\ninput {values:?}",
        values.len(),
    );
    assert!(
        values
            .iter()
            .zip(&before)
            .all(|(&there, &here)| T::same(there, here)),
        "{name} wrote into the values it only reads, on the {kind} input of {} values \
         (seed {seed:#X}):\ninput  {before:?}\nafter  {values:?}",
        values.len(),
    );
    assert!(
        keeps(&answer, &wanted),
        "{name} keeps the wrong values on the {kind} input of {} values \
         (seed {seed:#X}):\ninput  {before:?}\nanswer {:?}\nwanted {wanted:?}",
        values.len(),
        expected(&answer, Order::Ascending),
    );
}

/// `run_pointer` checks the pointer form of one shape at every length that the form takes
/// every kind of input of that length.
#[cfg(not(sortnet_asm_arm))]
fn run_pointer<T, const N: usize, const K: usize>(name: &str, end: End, top: &TopKPtr<T, K>)
where
    T: Element,
{
    let seed = SEED;
    let mut rng = Rng::new(seed);
    for length in pointer_lengths(N, K) {
        for (values, kind) in pointer_inputs::<T, N>(length, &mut rng) {
            check_pointer(name, kind, top, &values, end, seed);
        }
    }
}

/// `check_answers` compares the `count` answers that stand in `answers`, `stride`
/// values apart, with what the reference sort keeps at `end` of the array each answer
/// belongs to.
#[cfg(not(sortnet_asm_arm))]
fn check_answers<T, const K: usize>(
    name: &str,
    form: &str,
    arrays: &[&[T]],
    answers: &[T],
    stride: usize,
    end: End,
    seed: u64,
) where
    T: Element,
{
    for (index, array) in arrays.iter().enumerate() {
        let wanted = kept::<T, K>(array, end);
        let start = index * stride;
        let answer = answers
            .get(start..start + K)
            .unwrap_or_else(|| panic!("{name} at {form}: no answer {index} of the multi"));
        assert!(
            keeps(answer, &wanted),
            "{name} at {form} keeps the wrong values for array {index} of the multi \
             (seed {seed:#X}):\ninput  {array:?}\nanswer {:?}\nwanted {wanted:?}",
            expected(answer, Order::Ascending),
        );
    }
}

/// `check_untouched` compares the values of `after` that stand outside the `count`
/// answers of `K` values at `stride`, or outside the arrays of a multi a method only
/// reads, with what `before` holds there, which is where a function that wrote beside
/// the answers of the function shows up.
#[cfg(not(sortnet_asm_arm))]
fn check_untouched<T: Element>(
    name: &str,
    form: &str,
    before: &[T],
    after: &[T],
    written: &[Range<usize>],
    what: &str,
    seed: u64,
) {
    let Some(index) = first_moved(before, after, written) else {
        return;
    };
    panic!(
        "{name} at {form} wrote into {what} at {index}, which it is given to read alone \
         (seed {seed:#X}):\nbefore {before:?}\nafter  {after:?}",
    );
}

/// `run_multi` checks the three methods of the multi form of one shape at every count
/// of arrays of [`MULTI_COUNTS`] and at two strides: every answer against the
/// reference of the array behind the answer, the arrays that the form reads left as the
/// caller left the arrays, and
/// nothing written beside an answer (design decision D17).
#[cfg(not(sortnet_asm_arm))]
fn run_multi<T, const N: usize, const K: usize>(name: &str, end: End, methods: &Multi<T, N, K>)
where
    T: Element,
{
    let seed = SEED;
    let mut rng = Rng::new(seed);
    for count in MULTI_COUNTS {
        let drawn: Vec<[T; N]> = (0..count)
            .map(|_| std::array::from_fn(|_| T::random(&mut rng)))
            .collect();
        let arrays: Vec<&[T]> = drawn.iter().map(|array| &array[..]).collect();
        // The spans of `memory` a method is given to write: `count` runs of `width`
        // values, `stride` apart, starting `offset` values into the buffer.
        let spans = |stride: usize, offset: usize, width: usize| -> Vec<Range<usize>> {
            (0..count)
                .map(|index| {
                    let start = offset + index * stride;
                    start..start + width
                })
                .collect()
        };
        for _ in 0..MULTI_RANDOM_INPUTS {
            // The arrays back to back, and the answers back to back.
            let values = drawn.clone();
            let mut buffer = Guarded::<T>::new(&mut rng, count * K);
            let before = buffer.memory().to_vec();
            (methods.back_to_back)(&values, buffer.windows::<K>(count));
            let changed = values
                .iter()
                .flatten()
                .zip(drawn.iter().flatten())
                .any(|(&there, &here)| !T::same(there, here));
            assert!(
                !changed,
                "{} at {} wrote into the arrays it only reads (seed {seed:#X})",
                name, methods.feature_set,
            );
            check_answers::<T, K>(
                name,
                "back to back",
                &arrays,
                buffer.between(),
                K,
                end,
                seed,
            );
            check_untouched(
                name,
                "back to back",
                &before,
                buffer.memory(),
                &spans(K, GUARDS, K),
                "a value beside the answers",
                seed,
            );

            // One aligned object per array, whose padding is the caller's own.
            let aligned: Vec<Aligned<[T; N]>> = drawn.iter().map(|array| Aligned(*array)).collect();
            let mut buffer = Guarded::<T>::new(&mut rng, count * K);
            let before = buffer.memory().to_vec();
            (methods.aligned)(&aligned, buffer.windows::<K>(count));
            check_answers::<T, K>(name, "aligned", &arrays, buffer.between(), K, end, seed);
            check_untouched(
                name,
                "aligned",
                &before,
                buffer.memory(),
                &spans(K, GUARDS, K),
                "a value beside the answers",
                seed,
            );
        }
        // The strided method takes both layouts from the caller, so the stride of
        // the arrays and the stride of the answers are the method's own to be asked
        // about. The method counts the arrays from the room that the caller gives,
        // which is why the two spans here hold exactly `count` of each.
        for stride in [N, N + 2] {
            let out_stride = K + 1;
            for _ in 0..MULTI_RANDOM_INPUTS {
                let values = if count == 0 {
                    Vec::new()
                } else {
                    let mut values: Vec<T> = (0..(count - 1) * stride + N)
                        .map(|_| T::random(&mut rng))
                        .collect();
                    for (index, array) in drawn.iter().enumerate() {
                        values[index * stride..index * stride + N].copy_from_slice(array);
                    }
                    values
                };
                let before_values = values.clone();
                let answers = if count == 0 {
                    Vec::new()
                } else {
                    (0..(count - 1) * out_stride + K)
                        .map(|_| T::random(&mut rng))
                        .collect::<Vec<T>>()
                };
                let before_answers = answers.clone();
                let mut answers = answers;
                (methods.strided)(&values, stride, &mut answers, out_stride);
                check_untouched(
                    name,
                    "strided",
                    &before_values,
                    &values,
                    &spans(stride, 0, N),
                    "a value of the multi",
                    seed,
                );
                check_answers::<T, K>(name, "strided", &arrays, &answers, out_stride, end, seed);
                check_untouched(
                    name,
                    "strided",
                    &before_answers,
                    &answers,
                    &spans(out_stride, 0, K),
                    "a value beside the answers",
                    seed,
                );
            }
        }
    }
}

/// `topk_masked_at!` stands in a line of either list below and refuses a CPU feature
/// set beside the feature set that has a masked move, which is the only feature set
/// that either form of the family stands at (design decisions D21 and D17).
#[cfg(not(sortnet_asm_arm))]
macro_rules! topk_masked_at {
    (avx512) => {};
    ($other:ident) => {
        compile_error!(
            "a form of the top-k family stands at the AVX-512 feature set alone, whose \
             masked move the pointer form reads"
        );
    };
}

/// `topk_end!` returns the end of the order a line of either list answers from: the
/// largest form of a shape carries no order marker, and the smallest form carries the
/// word of [`Order`] in the name of the form ([`topk_smallest_functions!`]).
#[cfg(not(sortnet_asm_arm))]
macro_rules! topk_end {
    (Ascending) => {
        End::Largest
    };
    (Descending) => {
        End::Smallest
    };
}

/// `topk_pointer_functions!` makes one test per generated pointer form of the top-k
/// family of design decision D21, over every length the form takes and every kind of
/// input of that length. The line names the method of the form, the type of the
/// values of the form, the largest count of values that the form reads, the count of
/// values that the form hands back, the end of the order that the answers of the form
/// come from, and the CPU feature set of the masked
/// listing ([`topk_masked_at!`]).
macro_rules! topk_pointer_functions {
    ($($method:ident, $ty:ty, $n:literal, $kept:literal, $order:ident,
      [$($feature_set:ident),* $(,)?];)*) => {$(
        #[cfg(not(sortnet_asm_arm))]
        #[test]
        fn $method() {
            $(topk_masked_at!($feature_set);)*
            sortnet_testkit::with_token!(
                Avx512 as "AVX-512",
                report "is not run at its feature set" for stringify!($method),
                otherwise {},
                |token| {
                    let top: TopKPtr<$ty, $kept> =
                        Box::new(move |values, out| token.$method(values, out));
                    run_pointer::<$ty, $n, $kept>(stringify!($method), topk_end!($order), &top);
                }
            );
        }
    )*};
}

/// `topk_multi_functions!` makes one test per generated multi form of the top-k family
/// of design decision D17, running the three methods of the form at every count of arrays
/// and at two
/// strides. The line names the three methods, the type of the values, the length of an
/// array, the count of values each answer holds, the end of the order the answers come
/// from, and the CPU feature set of the listing ([`topk_masked_at!`]).
macro_rules! topk_multi_functions {
    ($($back:ident, $aligned:ident, $strided:ident, $ty:ty, $n:literal, $kept:literal,
      $order:ident, [$($feature_set:ident),* $(,)?];)*) => {$(
        #[cfg(not(sortnet_asm_arm))]
        #[test]
        fn $back() {
            $(topk_masked_at!($feature_set);)*
            sortnet_testkit::with_token!(
                Avx512 as "AVX-512",
                report "is not run at its feature set" for stringify!($back),
                otherwise {},
                |token| {
                    let methods: Multi<$ty, $n, $kept> = Multi {
                        feature_set: "AVX-512",
                        back_to_back: Box::new(move |values, out| token.$back(values, out)),
                        aligned: Box::new(move |values, out| token.$aligned(values, out)),
                        strided: Box::new(move |values, stride, out, out_stride| {
                            token.$strided(values, stride, out, out_stride)
                        }),
                    };
                    run_multi::<$ty, $n, $kept>(stringify!($back), topk_end!($order), &methods);
                }
            );
        }
    )*};
}

include!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../generated/rust/topk_pointer_functions.rs"
));

include!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../generated/rust/topk_multi_functions.rs"
));

/// `the_other_end_of_the_pointer_is_rejected` runs the masked listing that answers with
/// the largest values of a shape through the reference of the smallest forms, over
/// random inputs whose two ends hold different values, and fails when the listing
/// answers with the `K` smallest on any input. The largest listing of a shape is the
/// deliberately wrong version of the smallest form of the shape, and the run is the check of that
/// check (design decisions D24 and D21).
#[cfg(not(sortnet_asm_arm))]
fn the_other_end_of_the_pointer_is_rejected<T, const K: usize>(
    name: &str,
    length: usize,
    largest: &TopKPtr<T, K>,
) where
    T: Element,
{
    // Random inputs per shape.
    const INPUTS: usize = 1_000;
    let seed = SEED;
    let mut rng = Rng::new(seed);
    let mut passed = 0;
    let mut checked = 0;
    for _ in 0..INPUTS {
        let values: Vec<T> = (0..length).map(|_| T::random(&mut rng)).collect();
        let smallest = kept::<T, K>(&values, End::Smallest);
        if kept::<T, K>(&values, End::Largest)
            .iter()
            .zip(&smallest)
            .all(|(&a, &b)| T::same(a, b))
        {
            continue;
        }
        checked += 1;
        let mut answer: [T; K] = std::array::from_fn(|_| T::random(&mut rng));
        largest(&values, &mut answer);
        passed += usize::from(keeps(&answer, &smallest));
    }
    reject_the_other_end("input", name, checked, passed, seed);
}

/// The masked listing of a shape that answers with the largest values is the wrong
/// version of the smallest form of the shape, and the pointer check has to reject the
/// wrong version. The shapes
/// are the two counts of `k` beside 8 and the widest array of one of the types.
#[cfg(not(sortnet_asm_arm))]
#[test]
fn the_largest_pointer_form_of_each_shape_fails_the_check_of_its_smallest_form() {
    sortnet_testkit::with_token!(
        Avx512 as "AVX-512",
        report "the check of the two ends is not run at that feature set",
        otherwise {},
        |token| {
            let four: TopKPtr<u32, 4> =
                Box::new(move |values, out| token.topk_u32_128_k4_ptr(values, out));
            the_other_end_of_the_pointer_is_rejected("topk_u32_128_k4_ptr", 128, &four);
            let sixteen: TopKPtr<u32, 16> =
                Box::new(move |values, out| token.topk_u32_512_k16_ptr(values, out));
            the_other_end_of_the_pointer_is_rejected("topk_u32_512_k16_ptr", 512, &sixteen);
            let widest: TopKPtr<u8, 16> =
                Box::new(move |values, out| token.topk_u8_2048_k16_ptr(values, out));
            the_other_end_of_the_pointer_is_rejected("topk_u8_2048_k16_ptr", 2_048, &widest);
        }
    );
}

/// `the_other_end_of_the_multi_is_rejected` runs the three methods of the multi form
/// that answers with the largest values of a shape through the reference of the
/// smallest forms, over random multis whose two ends hold different values.
#[cfg(not(sortnet_asm_arm))]
fn the_other_end_of_the_multi_is_rejected<T, const N: usize, const K: usize>(
    name: &str,
    methods: &Multi<T, N, K>,
) where
    T: Element,
{
    // Random arrays per shape, at the counts of one and of three.
    const INPUTS: usize = 300;
    let seed = SEED;
    let mut rng = Rng::new(seed);
    let mut passed = 0;
    let mut checked = 0;
    for count in MULTI_COUNTS {
        if count == 0 {
            continue;
        }
        for _ in 0..INPUTS {
            let drawn: Vec<[T; N]> = (0..count)
                .map(|_| std::array::from_fn(|_| T::random(&mut rng)))
                .collect();
            let smallest: Vec<Vec<T>> = drawn
                .iter()
                .map(|array| kept::<T, K>(array, End::Smallest))
                .collect();
            if drawn.iter().zip(&smallest).all(|(array, smallest)| {
                kept::<T, K>(array, End::Largest)
                    .iter()
                    .zip(smallest)
                    .all(|(&there, &here)| T::same(there, here))
            }) {
                continue;
            }
            checked += count;
            let mut answer: Vec<[T; K]> = (0..count)
                .map(|_| std::array::from_fn(|_| T::random(&mut rng)))
                .collect();
            (methods.back_to_back)(&drawn, &mut answer);
            for (answer, want) in answer.iter().zip(&smallest) {
                passed += usize::from(keeps(answer, want));
            }
        }
    }
    reject_the_other_end("multi", name, checked, passed, seed);
}

/// The multi listing of a shape that answers with the largest values is the wrong
/// version of the smallest form of the shape, and the check of the multi form has to
/// reject the wrong version.
#[cfg(not(sortnet_asm_arm))]
#[test]
fn the_largest_multi_form_of_each_shape_fails_the_check_of_its_smallest_form() {
    sortnet_testkit::with_token!(
        Avx512 as "AVX-512",
        report "the check of the two ends is not run at that feature set",
        otherwise {},
        |token| {
            let four: Multi<u32, 128, 4> = Multi {
                feature_set: "AVX-512",
                back_to_back: Box::new(move |values, out| token.topk_u32_128_k4_multi(values, out)),
                aligned: Box::new(move |values, out| {
                    token.topk_u32_128_k4_multi_aligned(values, out)
                }),
                strided: Box::new(move |values, stride, out, out_stride| {
                    token.topk_u32_128_k4_multi_strided(values, stride, out, out_stride)
                }),
            };
            the_other_end_of_the_multi_is_rejected("topk_u32_128_k4_multi", &four);
        }
    );
}

/// The strided method refuses a stride with no room for an array, because two arrays
/// would then share one run of values, and a stride with no room for an answer, because
/// two answers would then be written over one another.
#[cfg(not(sortnet_asm_arm))]
#[test]
#[should_panic(expected = "has no room for an array of 128 values")]
fn a_multi_stride_with_no_room_for_an_array_panics() {
    sortnet_testkit::with_token!(
        Avx512 as "AVX-512",
        report "the strided method is not run at that feature set",
        otherwise {},
        |token| {
            let values = [0_u32; 200];
            let mut out = [0_u32; 200];
            token.topk_u32_128_k4_multi_strided(&values, 64, &mut out, 4);
        }
    );
}

/// The pointer form refuses more values than the listing was built for, which no read
/// of the listing reaches and no answer could be taken from.
#[cfg(not(sortnet_asm_arm))]
#[test]
#[should_panic(expected = "takes at most 128 values")]
fn a_pointer_form_asked_for_more_values_than_its_listing_holds_panics() {
    sortnet_testkit::with_token!(
        Avx512 as "AVX-512",
        report "the pointer form is not run at that feature set",
        otherwise {},
        |token| {
            let values = [0_u32; 200];
            let mut out = [0_u32; 4];
            token.topk_u32_128_k4_ptr(&values, &mut out);
        }
    );
}
