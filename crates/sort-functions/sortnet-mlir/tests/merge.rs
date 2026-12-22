//! Every generated function of the merge family answers with exactly what a plain sort
//! of the two arrays it reads, laid end to end, keeps. A
//! function takes two sorted arrays of the same count of values each, reads both, and
//! writes their merged values into an array of its caller's own, whose length its type
//! fixes. All three arrays start at a 64-byte boundary, which the type of each of them
//! promises (design decision D6). The two arrays need no order between them: either of them
//! may hold the smaller values, and the network of the family merges two sorted parts
//! rather than sorting the whole it is handed, which is where its cheapness comes from. A
//! function of the ascending end asks for two ascending arrays and answers with their
//! ascending merge; the descending end asks for two descending arrays and answers with
//! their descending merge, the same network with every compare taken the other way round
//! (design decision D3).
//!
//! The inputs are every pair of sorted halves of 0s and 1s up to 8 values in each array,
//! the edge values of the type, one value filling both arrays, random values, and the
//! three inputs the family exists for: an answer that crosses from one array to the other
//! at every step, two arrays whose values do not overlap at all, and two arrays laid out
//! so that a function reading the wrong one of them twice cannot answer rightly. Every
//! random input comes from the one seeded generator, and every assertion names its seed
//! (`docs/design-rules.md` rule 12).
//!
//! Two further checks hold the promise of the form beyond the answer: neither of the two
//! arrays a function reads changes, and nothing outside the answer array does either,
//! which the guard values around it catch.
//!
//! The last check is a parameter check between two families: on every pair of sorted
//! halves of 0s and 1s of 8 values each, the merge of two parts of 8 answers exactly what
//! the sort of 16 answers for the 16 values laid end to end. A merge network that is
//! merely a sort network in disguise passes every other check of this file, and this one
//! names the sort of the same 16 values, at the same feature set, on the same inputs, so
//! the two have to agree where the family claims to be the cheaper way round.

use sortnet_mlir::Aligned;
use sortnet_network::{MergeNetwork, Network, Pair};
use sortnet_testkit::timing::SEED;
use sortnet_testkit::{Element, Order, Rng, drawn, edge_input, expected, sorted};
use std::num::NonZeroU16;

/// Random inputs per function and kind of draw.
const RANDOM_INPUTS: usize = 1_000;
/// Pairs of sorted halves of 0s and 1s per function above the exhaustive size, where
/// every pair of the two counts would be too many to walk.
const ZERO_ONE_INPUTS: usize = 600;
/// Inputs of each of the two shapes the family exists for: an answer that crosses both
/// arrays, and two arrays whose values do not overlap.
const SHAPE_INPUTS: usize = 100;
/// Up to this count of values in each of its two arrays, a check takes every pair of
/// sorted halves of 0s and 1s, which is the whole of the zero-one principle of a merge: a
/// sorted part of 0s and 1s is some 0s followed by some 1s, so its count of 1s alone says
/// what it is (`crates/tools/sortnet-network/src/check.rs`).
const MAX_EXHAUSTIVE: usize = 8;
/// The byte every canary byte around the answer array holds. No value of any type of the
/// family is made of it alone, except one whose bytes are that pattern, which no edge
/// value of the family is.
const CANARY: u8 = 0xa5;
/// The count of canary bytes on each side of the answer array, wide enough that a whole
/// vector move beside the answer reaches one.
const CANARY_BYTES: usize = 64;

/// The answer array of one call, with the bytes around it. The array is an aligned object
/// beside the two the function reads, as the method's type asks for. The blocks of bytes
/// on either side of it hold [`CANARY`] before a call and have to hold it afterwards,
/// which catches a move that reaches beside the answer.
#[repr(C, align(64))]
struct Answer<T, const LENGTH: usize> {
    /// The canary bytes before the answer.
    before: [u8; CANARY_BYTES],
    /// The array the function writes its merged values to.
    out: Aligned<[T; LENGTH]>,
    /// The canary bytes after the answer.
    after: [u8; CANARY_BYTES],
}

impl<T: Copy, const LENGTH: usize> Answer<T, LENGTH> {
    /// `new` returns an answer array filled with `fill` and [`CANARY`] bytes around it.
    fn new(fill: T) -> Self {
        Self {
            before: [CANARY; CANARY_BYTES],
            out: Aligned(std::array::from_fn(|_| fill)),
            after: [CANARY; CANARY_BYTES],
        }
    }

    /// `untouched` tells whether every canary byte around the answer still holds
    /// [`CANARY`], which is what a function that writes no byte beside its answer leaves.
    fn untouched(&self) -> bool {
        self.before
            .iter()
            .chain(self.after.iter())
            .all(|&byte| byte == CANARY)
    }
}

/// The merge function of one CPU feature set: it reads the `HALF` values of each of the
/// two arrays and writes the `LENGTH` merged values into `out`, `LENGTH` being twice
/// `HALF`, which the line of the generated list states for both. All three arrays stand
/// at a 64-byte boundary, as the method's type asks for.
type Merge<T, const HALF: usize, const LENGTH: usize> =
    Box<dyn Fn(&Aligned<[T; HALF]>, &Aligned<[T; HALF]>, &mut Aligned<[T; LENGTH]>)>;

/// The two methods of the parameter check: the merge of two parts of 8 `u32` and the sort
/// of 16 of them, kept by one closure so that the check walks the feature sets of both in
/// one loop.
type MergeAndSort = Box<
    dyn Fn(
        &Aligned<[u32; 8]>,
        &Aligned<[u32; 8]>,
        &mut Aligned<[u32; 16]>,
        &mut Aligned<[u32; 16]>,
    ),
>;

/// `run` checks one merge function on every kind of input. A function of no feature set
/// this processor has is reported and passes: its listing needs a CPU that only another
/// machine has.
fn run<T: Element, const HALF: usize, const LENGTH: usize>(
    name: &str,
    order: Order,
    merges: &[(&str, Merge<T, HALF, LENGTH>)],
) {
    if merges.is_empty() {
        eprintln!("{name}: this processor runs none of its feature sets, so the check is skipped");
        return;
    }
    assert_eq!(
        LENGTH,
        HALF * 2,
        "{name} reads two arrays of {HALF} values and answers with {LENGTH} of them",
    );
    let mut rng = Rng::new(SEED);
    let checks = Checks {
        name,
        order,
        merges,
        edges: T::edges(),
    };
    // Every pair of sorted halves of 0s and 1s, which for a merge is the whole of the
    // zero-one principle. Above the exhaustive size the two counts are drawn instead,
    // since a sorted half of 0s and 1s is one of only `HALF + 1` shapes.
    if HALF <= MAX_EXHAUSTIVE {
        for left in 0..=HALF {
            for right in 0..=HALF {
                let (first, second) = zero_one::<T, HALF>(left, right, order);
                checks.check(first, second, "every pair of sorted halves of 0s and 1s");
            }
        }
    } else {
        for _ in 0..ZERO_ONE_INPUTS {
            let left = usize::try_from(rng.next_u64() % (HALF as u64 + 1)).unwrap_or(HALF);
            let right = usize::try_from(rng.next_u64() % (HALF as u64 + 1)).unwrap_or(HALF);
            let (first, second) = zero_one::<T, HALF>(left, right, order);
            checks.check(first, second, "a pair of sorted halves of 0s and 1s");
        }
    }
    // One value filling both arrays, for every edge value of the type, where a compare
    // that reads the wrong lane answers with a value the caller never handed over.
    for &edge in &checks.edges {
        let both = [edge; HALF];
        checks.check(both, both, "one value filling both arrays");
    }
    // The edge values of the type, as one sorted run dealt out to the two arrays, so that
    // every edge value of the type stands in both of them.
    for start in 0..checks.edges.len() {
        for stride in [1, 7] {
            let run = expected(&edge_input::<T>(LENGTH, start, stride), order);
            let (first, second) = split::<T, HALF>(&run);
            checks.check(first, second, "the edge values of the type");
        }
    }
    // The two shapes of the family, on values that every sort orders the same way.
    for _ in 0..SHAPE_INPUTS {
        // The answer crossing from one array to the other at every step: one sorted run
        // dealt alternately to the two arrays, so that the answer leaves one array, then
        // the other, every which way.
        let run = expected(&drawn(&mut rng, LENGTH, T::ordinary), order);
        let (first, second) = deal::<T, HALF>(&run);
        checks.check(
            first,
            second,
            "an answer that crosses both arrays at every step",
        );
        // Two arrays whose values do not overlap: everything of the first one stands on
        // one side of everything of the second, which is where a merge that keeps its
        // answer in the shape of one of its arrays shows itself.
        let (first, second) = split::<T, HALF>(&run);
        checks.check(first, second, "two arrays whose values do not overlap");
        // The two arrays hold different values at their first position, so a function
        // that read one of them twice, or that wrote its answer from one of them alone,
        // cannot answer rightly on this pair.
        assert!(
            !T::same(first[0], second[0]),
            "{name}: the non-overlapping input drew the same value into both arrays at \
             their first position, where the check needs the two to differ \
             (seed {SEED:#X})",
        );
    }
    // Random halves, each sorted on its own, which is the shape a caller hands the family:
    // two arrays whose values stand wherever two sorts left them.
    for _ in 0..RANDOM_INPUTS {
        let (first, second) = (
            sorted::<T, HALF>(&mut rng, order, T::random),
            sorted::<T, HALF>(&mut rng, order, T::random),
        );
        checks.check(first, second, "two random arrays");
        let (first, second) = (
            sorted::<T, HALF>(&mut rng, order, T::small),
            sorted::<T, HALF>(&mut rng, order, T::small),
        );
        checks.check(
            first,
            second,
            "two small random arrays, where equal values are common",
        );
    }
}

/// `zero_one` returns the two sorted halves of 0s and 1s that hold `left` and `right` 1s.
/// The 1s of a sorted half stand at its end for the ascending end of the order and at its
/// start for the descending one.
fn zero_one<T: Element, const HALF: usize>(
    left: usize,
    right: usize,
    order: Order,
) -> ([T; HALF], [T; HALF]) {
    let run = |ones: usize| -> [T; HALF] {
        let mut half = std::array::from_fn(|place| T::zero_one(HALF - place <= ones));
        if let Order::Descending = order {
            half.reverse();
        }
        half
    };
    (run(left), run(right))
}

/// `split` returns the two halves of a sorted run of `2 * HALF` values: its first half and
/// its second half, which are two sorted arrays whose values do not overlap.
fn split<T: Element, const HALF: usize>(run: &[T]) -> ([T; HALF], [T; HALF]) {
    (
        run[..HALF]
            .try_into()
            .expect("a run of the family holds two arrays of the count it reads"),
        run[HALF..]
            .try_into()
            .expect("a run of the family holds two arrays of the count it reads"),
    )
}

/// `deal` returns the two arrays a sorted run of `2 * HALF` values makes when its values
/// go to them alternately. Each array keeps the order of the run and so is sorted, while
/// the answer of the merge leaves one and then the other at every step.
fn deal<T: Element, const HALF: usize>(run: &[T]) -> ([T; HALF], [T; HALF]) {
    (
        std::array::from_fn(|place| run[place * 2]),
        std::array::from_fn(|place| run[place * 2 + 1]),
    )
}

/// `Checks` holds what every input of one merge function is measured against: the
/// merge of each CPU feature set that runs here, the order and the edge values of the
/// type. An input of a check adds its two sorted halves and the name of its kind.
struct Checks<'a, T, const HALF: usize, const LENGTH: usize> {
    /// The name of the function under check, which opens every assertion message.
    name: &'a str,
    /// The order the two arrays arrive in and the merged values leave in.
    order: Order,
    /// The merge of each CPU feature set of the function that this processor runs.
    merges: &'a [(&'a str, Merge<T, HALF, LENGTH>)],
    /// The edge values of the type. The first of them that no answer is made of alone
    /// fills the answer array before a call, and their count bounds the two runs of
    /// edge values dealt out to the arrays.
    edges: Vec<T>,
}

impl<T: Element, const HALF: usize, const LENGTH: usize> Checks<'_, T, HALF, LENGTH> {
    /// `check` runs every feature set on two sorted halves and compares the answer
    /// with the reference sort of the values laid end to end. It holds too that
    /// neither of the two arrays the function reads changed, and that no byte beside
    /// the answer array did either.
    fn check(&self, first: [T; HALF], second: [T; HALF], kind: &str) {
        let name = self.name;
        let joined: Vec<T> = first.iter().chain(second.iter()).copied().collect();
        let want = expected(&joined, self.order);
        // The value the answer is filled with before a call, chosen so that no answer of
        // this input is made of it alone: a function that wrote nothing then fails
        // instead of answering rightly out of the fill of its own output array.
        let fill = self
            .edges
            .iter()
            .copied()
            .find(|edge| !want.iter().all(|value| T::same(*edge, *value)))
            .expect("every value of this answer is the one edge value of the type");
        for (feature_set, merge) in self.merges {
            let (read_first, read_second) = (Aligned(first), Aligned(second));
            let mut answer = Answer::<T, LENGTH>::new(fill);
            merge(&read_first, &read_second, &mut answer.out);
            let out = &answer.out.0;
            let same = out
                .iter()
                .zip(&want)
                .all(|(&got, &want)| T::same(got, want));
            assert!(
                same,
                "{name} at {feature_set} merges {kind} the wrong way round \
                 (seed {SEED:#X}):\nfirst   {first:?}\nsecond  {second:?}\nresult  \
                 {out:?}\nwant    {want:?}",
            );
            assert!(
                answer.untouched(),
                "{name} at {feature_set} wrote a byte beside the answer array of a {kind} \
                 input (seed {SEED:#X}): the answer holds {out:?}",
            );
            for (side, array, drawn) in [
                ("first", &read_first.0, first),
                ("second", &read_second.0, second),
            ] {
                let moved = array
                    .iter()
                    .zip(drawn.iter())
                    .any(|(&got, &drawn)| !T::same(got, drawn));
                assert!(
                    !moved,
                    "{name} at {feature_set} wrote into the {side} array it only reads \
                     (seed {SEED:#X}):\ncaller  {drawn:?}",
                );
            }
        }
    }
}

/// `push_merge_feature_sets!` adds one entry of `merges` per CPU feature set of the
/// function that this processor runs, each holding the `$method` merge. The generated list
/// names those feature sets, so an unknown one is a compile error, and a test of `xtask`
/// checks that list against the catalog. The table of `sortnet_testkit::offer_at` names the
/// token of each word, and an instruction set offers its methods on its own target only
/// (`docs/design-rules.md` rule 10).
macro_rules! push_merge_feature_sets {
    ($merges:ident, $method:ident, [$($feature_set:ident),* $(,)?]) => {
        $(sortnet_testkit::offer_at!(
            $feature_set, into $merges, report stringify!($method),
            |token, name| (name, Box::new(move |first, second, out| {
                token.$method(first, second, out)
            }))
        );)*
    };
}

/// `merge_functions!` makes one test per function of the merge family, over the CPU
/// feature sets of that function, which the line names. A line names the method, the
/// element type, the count of values of each of the two arrays the function reads, the
/// count of values of the answer array of the caller, the end of the order of all three,
/// and the feature sets that build the function.
macro_rules! merge_functions {
    ($($method:ident, $ty:ty, $half:literal, $length:literal, $order:ident, [$($feature_set:ident),* $(,)?];)*) => {$(
        #[test]
        fn $method() {
            let mut merges: Vec<(&str, Merge<$ty, $half, $length>)> = Vec::new();
            push_merge_feature_sets!(merges, $method, [$($feature_set),*]);
            run::<$ty, $half, $length>(stringify!($method), Order::$order, &merges);
        }
    )*};
}

include!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../generated/rust/merge_functions.rs"
));

/// `Merge8` is the merge method of one capability token of the shape the parameter check
/// runs: it reads the two arrays of 8 `u32` and writes their 16 merged values.
type Merge8<Tok> = fn(Tok, &Aligned<[u32; 8]>, &Aligned<[u32; 8]>, &mut Aligned<[u32; 16]>);

/// The sort method of one capability token of the same shape: it sorts the 16 values of
/// one aligned array in place.
type Sort16<Tok> = fn(Tok, &mut Aligned<[u32; 16]>);

/// `pair` returns the closure of the two methods of one capability token: it merges the
/// two arrays into `merged` and sorts the same 16 values, laid end to end, into `sorted`.
fn pair<Tok: Copy + 'static>(token: Tok, merge: Merge8<Tok>, sort: Sort16<Tok>) -> MergeAndSort {
    Box::new(move |first, second, merged, sorted| {
        merge(token, first, second, merged);
        let mut joined = Aligned(std::array::from_fn(|place| {
            if place < 8 {
                first.0[place]
            } else {
                second.0[place - 8]
            }
        }));
        sort(token, &mut joined);
        *sorted = joined;
    })
}

/// `push_pairs!` adds the pair of the two named methods of one capability token, at every
/// CPU feature set named at the end that this processor has. The table of
/// `sortnet_testkit::offer_at` names the token of each word.
macro_rules! push_pairs {
    ($pairs:ident, $merge:ident, $sort:ident, [$($feature_set:ident),* $(,)?]) => {
        $(sortnet_testkit::offer_at!(
            $feature_set, into $pairs, |token, name| (name, pair(
                token,
                |cpu, first, second, out| cpu.$merge(first, second, out),
                |cpu, values| cpu.$sort(values),
            ))
        );)*
    };
}

/// The parameter check between the two families: on every pair of sorted halves of 0s and
/// 1s of 8 values each, which is the whole of what a merge of two parts of 8 has to be
/// right about, `merge_u32_8x8` answers exactly what `sort_u32_16` answers for the 16
/// values laid end to end, at the same feature set. Both ends of the order are asked.
#[test]
fn the_merge_of_two_parts_of_8_answers_as_the_sort_of_16() {
    let mut ascending = Vec::new();
    push_pairs!(
        ascending,
        merge_u32_8x8_asc,
        sort_u32_16_asc,
        [avx512, avx2, sse42, neon, sve2]
    );
    let mut descending = Vec::new();
    push_pairs!(
        descending,
        merge_u32_8x8_desc,
        sort_u32_16_desc,
        [avx512, avx2, sse42, neon, sve2]
    );
    for (pairs, order) in [
        (&ascending, Order::Ascending),
        (&descending, Order::Descending),
    ] {
        if pairs.is_empty() {
            eprintln!(
                "the merge of two parts of 8 and the sort of 16: this processor runs none of \
                 their feature sets, so the check is skipped"
            );
            continue;
        }
        for left in 0..=8_usize {
            for right in 0..=8_usize {
                let (first, second) = zero_one::<u32, 8>(left, right, order);
                for (feature_set, both) in pairs {
                    let mut merged = Aligned([0_u32; 16]);
                    let mut sorted = Aligned([0_u32; 16]);
                    both(&Aligned(first), &Aligned(second), &mut merged, &mut sorted);
                    let same = merged.0.iter().zip(&sorted.0).all(|(&a, &b)| a == b);
                    assert!(
                        same,
                        "merge_u32_8x8 of the {order:?} end at {feature_set} answers \
                         differently than sort_u32_16 does for the same 16 values of 0s and \
                         1s (seed {SEED:#X}):\nfirst  {first:?}\nsecond {second:?}\n\
                         merged {:?}\nsorted {:?}",
                        merged.0, sorted.0,
                    );
                }
            }
        }
    }
}

/// `mirrored` returns the network `network` becomes when the places of its second half are
/// counted from the other end of that half, which is the network of the family read as if
/// the second of the two arrays it merges ran the other way round. The two checks that call
/// it hold that the checks of the family refuse such a network and such a function.
fn mirrored(network: &Network, half: usize) -> Network {
    let mirror = |place: u16| -> u16 {
        let place = usize::from(place);
        if place < half {
            place
        } else {
            // The second half mirrored around its own middle, which keeps every place of
            // it inside the half and keeps the two halves apart.
            3 * half - 1 - place
        }
        .try_into()
        .expect("a place of a network mirrors onto another place of it")
    };
    let layers: Vec<Vec<Pair>> = network
        .layers()
        .iter()
        .map(|layer| {
            layer
                .pairs()
                .iter()
                .map(|pair| {
                    let (first, second) = (mirror(pair.lo()), mirror(pair.hi()));
                    Pair::new(first.min(second), first.max(second))
                        .expect("mirroring keeps the two places of a pair apart")
                })
                .collect()
        })
        .collect();
    Network::new(network.inputs(), layers)
        .expect("the mirrored network compares each of its places once a layer")
}

/// The check of every pair of sorted halves refuses a network that merges as if its second
/// half ran the other way round. On the 81 pairs of sorted halves of 0s and 1s of 8 values
/// each, the proved network of the family answers rightly everywhere, and its mirrored
/// self, which is what a listing that read its second array the wrong way round applies,
/// leaves a pair the check catches. The two networks differ, so the answer of a listing
/// cannot be the answer of a merge that read the halves differently.
#[test]
fn sorted_halves_refuse_a_network_that_reads_its_second_half_the_other_way_round() {
    const HALF: usize = 8;
    let part = NonZeroU16::new(HALF as u16).expect("two parts of 8 values are never empty");
    let merge = MergeNetwork::batcher(part, part).expect("the merge of two parts of 8 proves");
    let right = merge.network();
    let wrong = mirrored(right, HALF);
    assert_ne!(
        right, &wrong,
        "mirroring the second half of the merge network changed nothing, which makes the \
         check below say nothing about a merge that read its second half the other way round",
    );
    let mut refused = 0;
    for left in 0..=HALF {
        for second in 0..=HALF {
            let (first, other) = zero_one::<u32, HALF>(left, second, Order::Ascending);
            let joined: Vec<u32> = first.iter().chain(other.iter()).copied().collect();
            let want = expected(&joined, Order::Ascending);
            let mut merged = joined.clone();
            right.apply(&mut merged);
            assert!(
                merged.iter().zip(&want).all(|(&got, &want)| got == want),
                "the merge of two parts of 8 values leaves the pair of halves with {left} and \
                 {second} 1s wrongly merged:\ngot  {merged:?}\nwant {want:?}",
            );
            let mut read_the_other_way = joined;
            wrong.apply(&mut read_the_other_way);
            if !read_the_other_way
                .iter()
                .zip(&want)
                .all(|(&got, &want)| got == want)
            {
                refused += 1;
            }
        }
    }
    assert!(
        refused > 0,
        "the network that merges as if its second half ran the other way round answers \
         rightly on all 81 pairs of sorted halves of 0s and 1s of 8 values each, where the \
         check of every pair of sorted halves needs a pair it gets wrong before it can \
         refuse such a listing",
    );
}

/// The check of every pair of sorted halves refuses the descending end written as the
/// ascending one with its two arrays exchanged. On the 81 pairs of sorted descending halves
/// of 0s and 1s of 8 values each, `merge_u32_8x8_desc` answers what the reference sort of
/// the 16 values answers, at every CPU feature set of the function, and the ascending
/// listing handed the same two arrays with their roles exchanged leaves a pair that the
/// check catches.
#[test]
fn sorted_halves_refuse_the_ascending_listing_swapped_for_the_descending_end() {
    let mut ascending: Vec<(&str, Merge<u32, 8, 16>)> = Vec::new();
    push_merge_feature_sets!(
        ascending,
        merge_u32_8x8_asc,
        [avx512, avx2, sse42, neon, sve2]
    );
    let mut descending: Vec<(&str, Merge<u32, 8, 16>)> = Vec::new();
    push_merge_feature_sets!(
        descending,
        merge_u32_8x8_desc,
        [avx512, avx2, sse42, neon, sve2]
    );
    if ascending.is_empty() || descending.is_empty() {
        eprintln!(
            "no CPU feature set of the merge of two parts of 8 stands on this processor, so \
             the check of the two ends is skipped"
        );
        return;
    }
    for (feature_set, ascending) in &ascending {
        let (_, descending) = descending
            .iter()
            .find(|(other, _)| other == feature_set)
            .expect("the two lists of the check name the same feature sets");
        let mut refused = 0;
        for left in 0..=8_usize {
            for right in 0..=8_usize {
                let (first, second) = zero_one::<u32, 8>(left, right, Order::Descending);
                let want = expected(&[first, second].concat(), Order::Descending);
                let mut merged = Aligned([0_u32; 16]);
                descending(&Aligned(first), &Aligned(second), &mut merged);
                assert!(
                    merged.0.iter().zip(&want).all(|(&got, &want)| got == want),
                    "merge_u32_8x8_desc of the descending end at {feature_set} answers \
                     differently than the reference sort does for the same 16 values of 0s \
                     and 1s (seed {SEED:#X}):\nfirst  {first:?}\nsecond {second:?}\n\
                     merged {:?}\nwant   {want:?}",
                    merged.0,
                );
                let mut swapped = Aligned([0_u32; 16]);
                ascending(&Aligned(second), &Aligned(first), &mut swapped);
                if !swapped.0.iter().zip(&want).all(|(&got, &want)| got == want) {
                    refused += 1;
                }
            }
        }
        assert!(
            refused > 0,
            "merge_u32_8x8_asc handed the two arrays of the descending end with their roles \
             exchanged answers rightly on all 81 pairs of sorted halves of 0s and 1s of 8 \
             values each at {feature_set}, where the check of every pair of sorted halves \
             needs a pair it gets wrong before it can refuse such a function \
             (seed {SEED:#X})",
        );
    }
}
