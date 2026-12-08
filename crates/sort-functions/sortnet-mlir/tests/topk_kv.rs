//! Every generated function of the top-k family that carries values answers with
//! the keys a plain sort keeps at one end of it, beside the values that entered at
//! those positions (design decisions D24 and D18). A function takes an array of keys
//! and the array beside it, reads both, and writes the `k` keys of its end into an
//! array of their own and their values into a second one, in any order. The largest
//! form of a shape answers with its `k` largest keys. The smallest form applies the
//! same network with every compare taken the other way round and answers with its `k`
//! smallest, the way the plain top-k family answers at both ends of the order. The
//! checks hand the second array the positions `0 .. length - 1`, so an answer names
//! the source of every key it holds, and they ask three things of it: the keys are
//! what a plain sort of the same input keeps at that end, no position answers twice,
//! and every value names the position whose key stands beside it. A value type of the
//! family counts every position of its array, which is what lets an answer name one.
//!
//! The inputs are the edge values of the type, an input where one value fills the
//! array, an input in order, its reverse, an input whose `k` answers all stand in
//! the first register, a random input, a small random input, whose few values make
//! equal keys common, and every input of 0s and 1s up to the length an exhaustive
//! sweep covers, with random inputs of the same shape above it. Equal keys at the
//! border of the `k` are where a carried value goes missing: either of the tied
//! elements may answer there, and the check accepts any choice as long as every value
//! came from beside its own key.
//!
//! Two further checks hold the promise of the form beyond the answer: a function
//! leaves both arrays it reads exactly as its caller left them, and it writes
//! nothing outside the `k` keys and the `k` values it is given, which the guard
//! values around them catch.
//!
//! The largest listing of a shape is the deliberately wrong version of its own
//! smallest form. The check of the smallest forms has to reject it on every input
//! whose two ends answer differently, which the two forms of each new shape of the
//! family are asked of it.
//!
//! The last checks run the same three questions on a carried move that decides each
//! position of a pair on its own, and expect an answer of no. One runs it on the
//! shape the family started with and one on each new shape of a key type, a value
//! type, a `k`, and the smallest form.
//!
//! The family stands at the AVX-512 feature set alone, so an AArch64 Linux build has
//! no listing of it to run, and this file builds no test there.

#![cfg(not(sortnet_asm_arm))]

use sortnet_mlir::{Aligned, Avx512};
use sortnet_network::Network;
use sortnet_testkit::carried::{indices, positions};
use sortnet_testkit::data::network;
use sortnet_testkit::guard::Guarded;
use sortnet_testkit::key::KeyDomain;
use sortnet_testkit::timing::SEED;
use sortnet_testkit::{Element, End, Input, RANDOM_INPUTS, Rng, Shapes, inputs, keeps, kept};

/// The kinds of input the checks of the carried top-k family run. The answers of the
/// shape stand at the front of one input, which is where a network that reads only the
/// registers it kept answers wrong, and the equal keys of the inputs of 0s and 1s are
/// where a carried value parts from its own key.
const fn shapes(end: End, kept: usize) -> Shapes {
    Shapes {
        edges: true,
        kept_in_front: Some((end, kept)),
        zero_one: true,
    }
}

/// The method of one function: it reads `N` keys and the `N` values beside them
/// and writes the `KEPT` keys of its end into `out`, beside their values in
/// `out_carried`.
type TopKKeyValue<K, V, const N: usize, const KEPT: usize> =
    Box<dyn Fn(&Aligned<[K; N]>, &Aligned<[V; N]>, &mut [K; KEPT], &mut [V; KEPT])>;

/// `keeps_the_keys` tells whether `keys_out` is the multiset the reference sort of
/// `keys_in` answers with at `end`, compared bit for bit after both are sorted. Equal
/// keys at the border of the answer leave open which of the tied elements answers
/// there, and a check of the keys alone cannot see the difference.
fn keeps_the_keys<K: Element, const N: usize, const KEPT: usize>(
    keys_in: &[K; N],
    keys_out: &[K; KEPT],
    end: End,
) -> bool {
    keeps(keys_out, &kept::<K, KEPT>(keys_in, end))
}

/// `keeps_the_pair` tells whether one answer keeps the pair of design decisions D24
/// and D18: the keys are what the reference sort answers with at `end`, every value
/// names a position of the array, no position answers twice, and the key a value
/// names is the key it stands beside. Equal keys at the border of the answer leave
/// open which of the tied elements answers, and this accepts either.
fn keeps_the_pair<K: Element, const N: usize, const KEPT: usize>(
    keys_in: &[K; N],
    keys_out: &[K; KEPT],
    values: &[usize],
    end: End,
) -> bool {
    if !keeps_the_keys(keys_in, keys_out, end) {
        return false;
    }
    if values.len() != KEPT {
        return false;
    }
    let mut answered = vec![false; N];
    for (&from, &key) in values.iter().zip(keys_out) {
        let (Some(entered), Some(never)) = (keys_in.get(from), answered.get_mut(from)) else {
            return false;
        };
        if *never || !K::same(*entered, key) {
            return false;
        }
        *never = true;
    }
    true
}

/// `check` runs one function on one input of `end` and asks the three questions of
/// the module header, beside the two promises of the form: the arrays it reads keep
/// what the caller left there, and the memory beside the two answers keeps its
/// guards.
fn check<K, V, const N: usize, const KEPT: usize>(
    name: &str,
    top: &TopKKeyValue<K, V, N, KEPT>,
    input: &Input<K, N>,
    end: End,
    seed: u64,
) where
    K: Element,
    V: Element + TryFrom<usize> + TryInto<usize>,
{
    let Input {
        values: keys_in,
        kind,
        zero_one: _,
    } = *input;
    // The memory of both answers, each with a guard of the same type on either side.
    let mut rng = Rng::new(seed);
    let mut keys_out = Guarded::<K>::new(&mut rng, KEPT);
    let mut values_out = Guarded::<V>::new(&mut rng, KEPT);
    let keys = Aligned(keys_in);
    let values = Aligned(indices::<V, N>());
    let entered = values.0;
    top(
        &keys,
        &values,
        keys_out.answers::<KEPT>(),
        values_out.answers::<KEPT>(),
    );
    let answer_keys = *keys_out.answers::<KEPT>();
    let answer_carried = *values_out.answers::<KEPT>();
    assert!(
        keys_out.first_moved().is_none(),
        "{name} wrote outside the {KEPT} keys it is given, on the {kind} input \
         (seed {seed:#X}):\nanswer memory {:?}",
        keys_out.memory(),
    );
    assert!(
        values_out.first_moved().is_none(),
        "{name} wrote outside the {KEPT} values it is given, on the {kind} input \
         (seed {seed:#X}):\nanswer memory {:?}",
        values_out.memory(),
    );
    let answered = positions(&answer_carried);
    assert!(
        keeps_the_pair(&keys_in, &answer_keys, &answered, end),
        "{name} keeps the wrong keys, or does not keep every value beside its own key, on \
         the {kind} input (seed {seed:#X}):\nkeys in    {keys_in:?}\nkeys out   \
         {answer_keys:?}\nvalues out {answered:?}",
    );
    assert!(
        keys.0
            .iter()
            .zip(&keys_in)
            .all(|(&there, &here)| K::same(there, here))
            && values
                .0
                .iter()
                .zip(&entered)
                .all(|(&there, &here)| V::same(there, here)),
        "{name} wrote into an array it only reads, on the {kind} input \
         (seed {seed:#X}):\nkeys in {keys_in:?}\nafter   {:?}\nvalues  {:?}",
        keys.0,
        values.0,
    );
}

/// `run` checks one function of `end` on every kind of input. A function whose
/// feature set this processor does not have is reported and passes, the way the sort
/// checks report it (`crates/sort-functions/sortnet-mlir/tests/execution.rs`).
fn run<K, V, const N: usize, const KEPT: usize>(
    name: &str,
    top: &TopKKeyValue<K, V, N, KEPT>,
    end: End,
) where
    K: Element,
    V: Element + TryFrom<usize> + TryInto<usize>,
{
    assert!(
        KEPT <= N,
        "{name} answers with {KEPT} values of an array of {N} keys"
    );
    // The values the checks hand in are the positions, so the value type has to
    // count them, which `indices` of every input would else panic on.
    indices::<V, N>();
    let seed = SEED;
    let mut rng = Rng::new(seed);
    let inputs = inputs::<K, N>(&mut rng, RANDOM_INPUTS, name, &shapes(end, KEPT));
    for input in &inputs {
        check(name, top, input, end, seed);
    }
}

/// `per_position` moves the keys and the carried positions of `keys_in` the way a
/// lowering that asks each position of a pair on its own would, in `end`, and hands
/// back the last `KEPT` of them, which is what the store of the family gives its
/// caller in both forms. The move over the whole array is the one the key-value
/// family checks (`sortnet_testkit::carried::per_position`), and the two forms of a
/// shape answer at the two ends of the order.
fn per_position<K: KeyDomain, const N: usize, const KEPT: usize>(
    network: &Network,
    keys_in: &[K; N],
    end: End,
) -> ([K; KEPT], [usize; KEPT]) {
    let (held, carried) = sortnet_testkit::carried::per_position(network, keys_in, end.order());
    let first = N - KEPT;
    (
        held[first..]
            .to_vec()
            .try_into()
            .expect("the answer holds the keys it keeps"),
        carried[first..]
            .to_vec()
            .try_into()
            .expect("the answer holds the values it keeps"),
    )
}

/// `carried` returns what the rule of design decision D18 leaves: the network of `end`
/// applied to `keys` with the positions beside them, one decision covering both
/// positions of every pair, read at the last `KEPT` positions. This is the answer the
/// listings have to give. The network compares the keys of design decision D3 a float
/// key becomes, and the position a value holds names where both its key and its value
/// entered.
fn carried<K: KeyDomain, const N: usize, const KEPT: usize>(
    network: &Network,
    keys_in: &[K; N],
    end: End,
) -> ([K; KEPT], Vec<usize>) {
    let mut keys: Vec<K::Key> = keys_in.iter().map(|&key| key.key()).collect();
    let mut positions: Vec<usize> = (0..N).collect();
    network.apply_carried(&mut keys, &mut positions, end.order());
    let first = N - KEPT;
    (
        positions[first..]
            .iter()
            .map(|&from| keys_in[from])
            .collect::<Vec<_>>()
            .try_into()
            .expect("the answer holds the keys it keeps"),
        positions[first..].to_vec(),
    )
}

/// The rule of design decision D18 is what the listings keep, so a move that decides
/// each position of a pair on its own must fail the very check the family runs. The
/// network is the one the smallest shape of the family applies, 16 keys in two
/// registers of 8, and the answer is the 8 positions the store hands the caller.
/// The correct rule, the one decision per pair of [`Network::apply_carried`], keeps
/// every value beside its own key on every input of 0s and 1s and on the inputs that
/// hold one key alone; the wrong move loses a value on those inputs, which is why
/// none of them passes.
#[test]
fn the_pair_check_rejects_a_carried_move_that_decides_each_position_on_its_own() {
    let network = network("select(data/sort-008.txt,2,8)");
    assert_eq!(
        network.inputs(),
        16,
        "the smallest shape of the family is 16 keys"
    );
    let wrong = |keys: &[u64; 16]| {
        let (keys_out, values) = per_position::<u64, 16, 8>(&network, keys, End::Largest);
        keeps_the_pair(keys, &keys_out, &values, End::Largest)
    };
    // What the wrong move does to the keys alone, which the check of the keys accepts.
    let wrong_keys = |keys: &[u64; 16]| {
        let (keys_out, _) = per_position::<u64, 16, 8>(&network, keys, End::Largest);
        keeps_the_keys(keys, &keys_out, End::Largest)
    };
    // Every input of 0s and 1s, where every compare is of two keys of the same two
    // values, so the border of the answer often sits between two equal keys.
    let all: usize = 1 << 16;
    let (mut caught, mut keys_kept) = (0, 0);
    for bits in 0..(1_u64 << 16) {
        let keys: [u64; 16] = std::array::from_fn(|at| u64::from(bits >> at & 1 == 1));
        let (keys_out, values) = carried::<u64, 16, 8>(&network, &keys, End::Largest);
        assert!(
            keeps_the_pair(&keys, &keys_out, &values, End::Largest),
            "the one decision per pair does not keep every value beside its own key on \
             the input of 0s and 1s {bits:#016b}"
        );
        caught += usize::from(wrong(&keys));
        keys_kept += usize::from(wrong_keys(&keys));
    }
    assert_eq!(
        keys_kept,
        all,
        "the move that decides each position on its own answers the wrong keys on {} of \
         its {all} inputs of 0s and 1s, so the check of the values alone does not hold \
         the whole promise",
        all - keys_kept,
    );
    assert_eq!(
        caught, 0,
        "a carried move that decides each position of a pair on its own passes the check of \
         the family on {caught} of its {all} inputs of 0s and 1s",
    );
    // An input of one key filling the array: no compare has to move anything, so
    // every one of them is a compare of two equal keys, which is where the wrong
    // move copies a value over its own.
    for key in [0_u64, 1, u64::MAX, u64::MAX / 3] {
        let keys = [key; 16];
        let (keys_out, values) = carried::<u64, 16, 8>(&network, &keys, End::Largest);
        assert!(
            keeps_the_pair(&keys, &keys_out, &values, End::Largest),
            "the one decision per pair does not keep every value beside its own key on \
             the input where {key} fills the array"
        );
        assert!(
            !wrong(&keys),
            "the move that decides each position on its own passes the check on the input \
             where {key} fills the array"
        );
    }
}

/// `topk_kv_form!` makes one test per generated function of the family that answers
/// at `end`. The line names its method, the type of its keys, the type of its values,
/// the length of the two arrays it reads, the number of values it hands back, the
/// network its listing applies, and its CPU feature set, which the catalog gives every
/// function of the family as the AVX-512 feature set. `form` names the end for a
/// message, and `suffix` is the word the method of that form carries behind the count
/// of answers: none for the largest form and `_desc` for the smallest, which is what
/// tells the two lists apart.
macro_rules! topk_kv_form {
    ($end:expr, $form:literal, $suffix:literal;
     $($method:ident, $key:ty, $value:ty, $n:literal, $kept:literal, $spec:literal,
      [$($feature_set:ident),* $(,)?];)*) => {$(
        #[test]
        fn $method() {
            let feature_sets = [$(stringify!($feature_set)),*];
            assert_eq!(
                feature_sets,
                ["avx512"],
                "{} belongs to the one feature set of the family",
                stringify!($method),
            );
            sortnet_testkit::with_token!(
                Avx512 as "AVX-512",
                report "is not run at that feature set" for stringify!($method),
                otherwise {},
                |token| {
                    // The largest form of a shape carries no order marker, and the
                    // smallest form names its order behind the count of answers, the
                    // way the plain top-k family names it. The count of answers stands
                    // between the size of the arrays and that marker.
                    let counted = stringify!($method).strip_suffix($suffix).unwrap_or_else(|| {
                        panic!(
                            "{} of the {} form names no {}",
                            stringify!($method),
                            $form,
                            $suffix,
                        )
                    });
                    assert!(
                        counted.ends_with(&format!("_k{}", $kept)),
                        "{} names the count of values it answers with, as the family promises",
                        stringify!($method),
                    );
                    // The line names the network the kept listing applies (design decision
                    // D22), so the checks and the listing are read to be the same network.
                    let network = network($spec);
                    assert_eq!(
                        usize::from(network.inputs()),
                        $n,
                        "{} applies a network of {} inputs to an array of {}",
                        stringify!($method),
                        network.inputs(),
                        $n,
                    );
                    let top: TopKKeyValue<$key, $value, $n, $kept> =
                        Box::new(move |keys, values, out, out_carried| {
                            token.$method(keys, values, out, out_carried)
                        });
                    run::<$key, $value, $n, $kept>(stringify!($method), &top, $end);
                }
            );
        }
    )*};
}

/// `topk_kv_functions!` makes one test per generated function of the family that
/// answers with its `k` largest keys. See [`topk_kv_form!`] for the fields of a line.
macro_rules! topk_kv_functions {
    ($($line:tt)*) => {
        topk_kv_form! { End::Largest, "largest", ""; $($line)* }
    };
}

/// `topk_kv_smallest_functions!` makes one test per generated function of the family
/// that answers with its `k` smallest keys, from the same line shape as
/// [`topk_kv_functions!`]. The check compares the answer with the `k` smallest of a
/// plain sort of the input.
macro_rules! topk_kv_smallest_functions {
    ($($line:tt)*) => {
        topk_kv_form! { End::Smallest, "smallest", "_desc"; $($line)* }
    };
}

include!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../generated/rust/topk_kv_functions.rs"
));

include!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../generated/rust/topk_kv_smallest_functions.rs"
));

/// `the_ends_answer_for_their_own_end` asks one shape the checks of both forms of a new axis, on
/// inputs where the two ends answer differently. The network of the largest form hands back the
/// keys of its end and the positions they entered at, and the network of the smallest form hands
/// back those of its end: each passes the pair check of its own end and fails the check of the
/// other, which is what makes one form the deliberately wrong version of the other.
fn the_ends_answer_for_their_own_end<K, const N: usize, const KEPT: usize>(spec: &str)
where
    K: KeyDomain + PartialEq,
{
    let network = network(spec);
    assert_eq!(
        usize::from(network.inputs()),
        N,
        "{spec} is no network of {N} inputs"
    );
    let mut rng = Rng::new(7001);
    let (mut checked, mut agreed) = (0, 0);
    for _ in 0..1_000 {
        let keys: [K; N] = std::array::from_fn(|_| K::small(&mut rng));
        let (largest, largest_positions) = carried::<K, N, KEPT>(&network, &keys, End::Largest);
        let (smallest, smallest_positions) = carried::<K, N, KEPT>(&network, &keys, End::Smallest);
        // An input whose two ends answer with the same keys hands the same positions to both,
        // and cannot tell the two forms apart.
        if largest == smallest {
            continue;
        }
        checked += 1;
        let its_own = keeps_the_pair(&keys, &largest, &largest_positions, End::Largest)
            && keeps_the_pair(&keys, &smallest, &smallest_positions, End::Smallest);
        let the_wrong_pair = keeps_the_pair(&keys, &largest, &smallest_positions, End::Largest)
            || keeps_the_pair(&keys, &smallest, &largest_positions, End::Smallest);
        agreed += usize::from(its_own && !the_wrong_pair);
    }
    assert!(
        checked > 0,
        "{spec}: none of its inputs tells the two ends apart"
    );
    assert_eq!(
        agreed,
        checked,
        "{spec}: {} of its {checked} inputs where the two ends answer differently are kept by \
         their own end, or are kept by the wrong end as well",
        checked - agreed
    );
}

/// `the_carried_move_rejects_the_wrong_rule` runs one shape against the move that decides each
/// position of a pair on its own, the wrong version of the one decision per pair of design decision
/// D18. The inputs are arrays of one key filling the array, where every compare of the network
/// compares two equal keys, and both ends of the order are asked of the same network.
fn the_carried_move_rejects_the_wrong_rule<K, const N: usize, const KEPT: usize>(spec: &str)
where
    K: KeyDomain + PartialEq,
{
    let network = network(spec);
    assert_eq!(
        usize::from(network.inputs()),
        N,
        "{spec} is no network of {N} inputs"
    );
    let mut rng = Rng::new(7001);
    let samples: Vec<K> = (0..4).map(|_| K::small(&mut rng)).collect();
    let mut ties: Vec<[K; N]> = samples.iter().map(|&key| [key; N]).collect();
    for pair in samples.windows(2) {
        ties.push(std::array::from_fn(|_| {
            if rng.next_u64() & 1 == 0 {
                pair[0]
            } else {
                pair[1]
            }
        }));
    }
    let wide: Vec<[K; N]> = (0..8)
        .map(|_| std::array::from_fn(|_| K::small(&mut rng)))
        .chain(samples.iter().map(|&key| [key; N]))
        .collect();
    for keys in wide.iter().chain(ties.iter()) {
        for end in [End::Largest, End::Smallest] {
            let (keys_out, positions) = carried::<K, N, KEPT>(&network, keys, end);
            assert!(
                keeps_the_pair(keys, &keys_out, &positions, end),
                "{spec} does not keep every value beside its own key at the {} end on an \
                 input of {N} keys:\nkeys {keys:?}",
                end.word(),
            );
        }
    }
    // A move that decides each position of a pair on its own answers the keys right and loses a
    // value where two keys are equal, so it is the inputs of equal keys that must reject it.
    let (mut tried, mut caught) = (0, 0);
    let mut keys_kept = 0;
    for keys in &ties {
        for end in [End::Largest, End::Smallest] {
            tried += 1;
            let (keys_out, positions) = per_position::<K, N, KEPT>(&network, keys, end);
            keys_kept += usize::from(keeps_the_keys(keys, &keys_out, end));
            caught += usize::from(keeps_the_pair(keys, &keys_out, &positions, end));
        }
    }
    assert_eq!(
        keys_kept,
        tried,
        "{spec}: the move that decides each position of a pair on its own answers the keys wrong \
         on {} of its {tried} inputs of equal keys, so it is caught by the check of the keys and \
         the check of the values is not the one that holds the promise",
        tried - keys_kept,
    );
    assert_eq!(
        caught, 0,
        "{spec}: a carried move that decides each position of a pair on its own passes the check \
         of the family on {caught} of its {tried} inputs of equal keys",
    );
}

/// The new axes of the family that answers beside its values: the integer keys of the key-value
/// family that the plain top-k family does not have, the two float keys, and both ends of the
/// order. Each shape is checked at both ends on inputs where the ends answer differently, and each
/// end is the wrong version of the other.
#[test]
fn the_two_ends_of_every_new_shape_answer_for_their_own_end() {
    the_ends_answer_for_their_own_end::<u32, 128, 4>("select(data/sort-004.txt,8,16)");
    the_ends_answer_for_their_own_end::<u32, 512, 16>("select(data/sort-016.txt,32,16)");
    the_ends_answer_for_their_own_end::<u8, 256, 8>("select(data/sort-008.txt,4,64)");
    the_ends_answer_for_their_own_end::<u8, 2048, 16>("select(data/sort-016.txt,32,64)");
    the_ends_answer_for_their_own_end::<u16, 1024, 16>("select(data/sort-016.txt,32,32)");
    the_ends_answer_for_their_own_end::<i16, 1024, 16>("select(data/sort-016.txt,32,32)");
    the_ends_answer_for_their_own_end::<f32, 128, 8>("select(data/sort-008.txt,8,16)");
    the_ends_answer_for_their_own_end::<f64, 256, 8>("select(data/sort-008.txt,32,8)");
}

/// The one decision per pair of design decision D18, asked of every new shape at both ends of the
/// order: the network keeps every value beside the key it entered with, and the move that decides
/// each position of a pair on its own is rejected on the inputs where keys are equal (design
/// decisions D24 and D18).
#[test]
fn the_carried_move_of_every_new_shape_is_the_one_decision_per_pair() {
    the_carried_move_rejects_the_wrong_rule::<u32, 128, 4>("select(data/sort-004.txt,8,16)");
    the_carried_move_rejects_the_wrong_rule::<u32, 512, 16>("select(data/sort-016.txt,32,16)");
    the_carried_move_rejects_the_wrong_rule::<u8, 256, 8>("select(data/sort-008.txt,4,64)");
    the_carried_move_rejects_the_wrong_rule::<u8, 2048, 16>("select(data/sort-016.txt,32,64)");
    the_carried_move_rejects_the_wrong_rule::<u16, 1024, 16>("select(data/sort-016.txt,32,32)");
    the_carried_move_rejects_the_wrong_rule::<i16, 1024, 16>("select(data/sort-016.txt,32,32)");
    the_carried_move_rejects_the_wrong_rule::<f32, 128, 8>("select(data/sort-008.txt,8,16)");
    the_carried_move_rejects_the_wrong_rule::<f64, 256, 8>("select(data/sort-008.txt,32,8)");
}
