//! Every generated function of the merge family answers with the values that a plain sort
//! keeps after the two sorted arrays are laid end to end. A function takes two sorted
//! arrays with an equal count of values each, reads both arrays, and writes the merged
//! values into an array owned by the caller, whose length the type of the array fixes. All
//! three arrays start at a 64-byte boundary, which the type of each array promises (design
//! decision D6). The two arrays need no order between the arrays: either array may hold the
//! smaller values, and the network of the family merges two sorted parts rather than
//! sorting the whole input, which is where the cheapness comes from. A function of the
//! ascending end asks for two ascending arrays and answers with the ascending merge; the
//! descending end asks for two descending arrays and answers with the descending merge, the
//! network with every compare taken the other way round (design decision D3).
//!
//! The inputs are every pair of sorted halves of 0s and 1s up to 8 values in each array,
//! the edge values of the type, one value filling both arrays, random values, and the two
//! inputs the family exists for: an answer that crosses from one array to the other at every
//! step, and two arrays whose values do not overlap at all. Every random input comes from
//! the one seeded generator, and every assertion names the seed (`docs/design-rules.md`
//! rule 12).
//!
//! Three further checks hold the promise of the form beyond the answer. Neither of the two
//! arrays a function reads changes. Each of the three arrays ends at the last committed byte
//! of a room of pages, so an access past an array stops the run on the reserved page behind.
//! No byte in front of the answer array changes.

use sortnet_mlir::Aligned;
use sortnet_testkit::guard::Pages;
use sortnet_testkit::timing::SEED;
use sortnet_testkit::{Element, Order, Rng, agree, drawn, edge_input, expected, sorted};

/// Random inputs per function and kind of draw.
const RANDOM_INPUTS: usize = 1_000;
/// Pairs of sorted halves of 0s and 1s per function above the exhaustive size, where
/// every pair of the two counts would be too many to walk.
const ZERO_ONE_INPUTS: usize = 600;
/// Inputs of each of the two shapes the family exists for.
const SHAPE_INPUTS: usize = 100;
/// `MAX_EXHAUSTIVE` is the largest count of values in each of the two arrays for which a
/// check takes every pair of sorted halves of 0s and 1s. The pairs cover the whole zero-one
/// principle of a merge: a sorted part of 0s and 1s is some 0s followed by some 1s, so the count
/// of 1s alone determines the part (`crates/tools/sortnet-network/src/check.rs`).
const MAX_EXHAUSTIVE: usize = 8;

/// `Merge` is the merge function of one CPU feature set: the function reads the `HALF`
/// values of each of the two arrays and writes the `LENGTH` merged values into the third.
type Merge<T, const HALF: usize, const LENGTH: usize> =
    Box<dyn Fn(&Aligned<[T; HALF]>, &Aligned<[T; HALF]>, &mut Aligned<[T; LENGTH]>)>;

/// `inputs` returns the pairs of sorted halves that a merge in `order` is checked on, each
/// with a name.
fn inputs<T: Element, const HALF: usize>(order: Order) -> Vec<(&'static str, [[T; HALF]; 2])> {
    let mut rng = Rng::new(SEED);
    let mut inputs = Vec::new();
    // The 1s of a sorted half stand at the end for the ascending order and at the start for
    // the descending order.
    let zero_one = |ones: usize| -> [T; HALF] {
        std::array::from_fn(|place| match order {
            Order::Ascending => T::zero_one(HALF - place <= ones),
            Order::Descending => T::zero_one(place < ones),
        })
    };
    if HALF <= MAX_EXHAUSTIVE {
        for ones in 0..(HALF + 1).pow(2) {
            let halves = [ones / (HALF + 1), ones % (HALF + 1)];
            inputs.push(("0 and 1", halves.map(zero_one)));
        }
    } else {
        for _ in 0..ZERO_ONE_INPUTS {
            let halves = [(); 2].map(|()| zero_one(rng.below(HALF + 1)));
            inputs.push(("0 and 1", halves));
        }
    }
    let split = |run: &[T]| -> [[T; HALF]; 2] {
        let halves = run.as_chunks().0;
        [halves[0], halves[1]]
    };
    let edges = T::edges();
    for (start, &edge) in edges.iter().enumerate() {
        inputs.push(("one value", [[edge; HALF]; 2]));
        for stride in [1, 7] {
            let run = expected(&edge_input::<T>(2 * HALF, start, stride), order);
            inputs.push(("edge values", split(&run)));
        }
    }
    for _ in 0..SHAPE_INPUTS {
        let run = expected(&drawn(&mut rng, 2 * HALF, T::ordinary), order);
        inputs.push(("no overlap", split(&run)));
        let dealt = [0, 1].map(|first| std::array::from_fn(|place| run[2 * place + first]));
        inputs.push(("an answer that crosses at every step", dealt));
    }
    for _ in 0..RANDOM_INPUTS {
        for draw in [T::random, T::small] {
            inputs.push(("random", [(); 2].map(|()| sorted(&mut rng, order, draw))));
        }
    }
    inputs
}

/// `run` checks one merge function on every kind of input at every feature set of `merges`.
/// `offer_at!` reports a feature set that the processor does not have.
fn run<T: Element, const HALF: usize, const LENGTH: usize>(
    name: &str,
    order: Order,
    merges: &[(&str, Merge<T, HALF, LENGTH>)],
) {
    /// The byte in front of the answer. No edge value of the family is made of the byte.
    const FILL: u8 = 0xa5;
    const { assert!(LENGTH == 2 * HALF) };
    if merges.is_empty() {
        return;
    }
    let [mut firsts, mut seconds, mut answers] = [(); 3].map(|()| Pages::reserve());
    for (kind, halves) in inputs::<T, HALF>(order) {
        let wanted = expected(halves.as_flattened(), order);
        for (feature_set, merge) in merges {
            answers.fill(FILL);
            let written = answers.block_start::<Aligned<[T; LENGTH]>>()..answers.writable_end();
            let first = firsts.at_the_end::<Aligned<[T; HALF]>>();
            let second = seconds.at_the_end::<Aligned<[T; HALF]>>();
            let answer = answers.at_the_end::<Aligned<[T; LENGTH]>>();
            (first.0, second.0) = (halves[0], halves[1]);
            merge(first, second, answer);
            let left = agree(&first.0, &halves[0]) && agree(&second.0, &halves[1]);
            assert!(
                left && agree(&answer.0, &wanted),
                "{name} at {feature_set}, {kind}, arrays left alone {left} (seed {SEED:#X}):\n\
                 halves  {halves:?}\nresult  {:?}\nwanted  {wanted:?}",
                answer.0,
            );
            let beside = answers.untouched_outside(std::slice::from_ref(&written), FILL);
            assert_eq!(
                beside, None,
                "{name} at {feature_set} wrote beside the answer"
            );
        }
    }
}

/// `merge_functions!` makes one test per function of the merge family, over the CPU
/// feature sets of that function, which the line names. A line names the method, the
/// element type, the count of values of each of the two arrays the function reads, the
/// count of values of the answer array of the caller, the end of the order of all three,
/// and the feature sets that build the function. The table of `sortnet_testkit::offer_at`
/// names the token of each word (`docs/design-rules.md` rule 10).
macro_rules! merge_functions {
    ($($method:ident, $ty:ty, $half:literal, $length:literal, $order:ident, [$($feature_set:ident),* $(,)?];)*) => {$(
        #[test]
        fn $method() {
            let mut merges: Vec<(&str, Merge<$ty, $half, $length>)> = Vec::new();
            $(sortnet_testkit::offer_at!(
                $feature_set, into merges, report stringify!($method),
                |token, name| (name, Box::new(move |first, second, out| {
                    token.$method(first, second, out)
                }))
            );)*
            run(stringify!($method), Order::$order, &merges);
        }
    )*};
}

include!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../generated/rust/merge_functions.rs"
));

/// The check accepts a right merge, and refuses a merge that reads one array twice, a merge
/// that answers in the other order, and a merge that lays the arrays end to end.
#[test]
fn the_check_refuses_a_wrong_merge() {
    let passes = |merge: fn([u32; 8], [u32; 8]) -> Vec<u32>| {
        let merge: Merge<u32, 8, 16> = Box::new(move |first, second, out| {
            out.0.copy_from_slice(&merge(first.0, second.0));
        });
        let run = || run("a merge", Order::Ascending, &[("no feature set", merge)]);
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)).is_ok()
    };
    assert!(passes(|a, b| expected(&[a, b].concat(), Order::Ascending)));
    assert!(!passes(|a, _| expected(&[a, a].concat(), Order::Ascending)));
    assert!(!passes(|a, b| expected(
        &[a, b].concat(),
        Order::Descending
    )));
    assert!(!passes(|a, b| [a, b].concat()));
}
