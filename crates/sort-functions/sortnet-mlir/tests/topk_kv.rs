//! Every generated function of the top-k family that carries values answers with the keys
//! that a plain sort keeps at one end of the input, beside the values that entered at the
//! positions (design decisions D24 and D18). A function takes an array of keys and the array
//! beside the keys, reads both arrays, and writes the `k` keys of the end into an array of
//! their own and the values into a second one, in any order. The largest form of a shape
//! answers with the `k` largest keys. The smallest form applies the network with every
//! compare taken the other way round and answers with the `k` smallest keys, the way the
//! plain top-k family answers at both ends of the order. The checks hand the second array
//! the positions `0 .. length - 1`, so an answer names the source of every key the answer
//! holds. The checks ask three things of the answer: the keys are what a plain sort of the
//! input keeps at that end, no position answers twice, and every value names the position
//! whose key stands beside the value. A value type of the family counts every position of
//! the array, which is what lets an answer name one position.
//!
//! The inputs are the edge values of the type, an input where one value fills the array, an
//! input in order, the reverse order, an input whose `k` answers all stand in the first
//! register, a random input, a small random input whose few values make equal keys common,
//! and every input of 0s and 1s up to the length an exhaustive sweep covers, with random
//! inputs of that shape above the exhaustive length. Equal keys at the border of the `k` are
//! where a carried value goes missing: either of the tied elements may answer there, and the
//! check accepts any choice as long as every value came from beside the key of the value.
//!
//! Two further checks hold the promise of the form beyond the answer: a function leaves both
//! arrays exactly as the caller left the arrays, and the function writes nothing outside the
//! `k` keys and the `k` values given to the function, which the guard values around the
//! arrays catch.
//!
//! The family stands at the AVX-512 feature set alone, so an AArch64 Linux build has no
//! listing of the family to run, and the file builds no test there.

#![cfg(sortnet_asm_x86)]

use sortnet_mlir::{Aligned, Avx512};
use sortnet_testkit::carried::{indices, kept_every_pair, per_position, positions};
use sortnet_testkit::data::network;
use sortnet_testkit::guard::Guarded;
use sortnet_testkit::key::KeyDomain;
use sortnet_testkit::timing::SEED;
use sortnet_testkit::{
    Element, End, RANDOM_INPUTS, Rng, Shapes, agree, inputs, keeps, kept, zero_one,
};

/// The method of one function, which reads `N` keys and the `N` values beside the keys, and
/// writes the `KEPT` keys of one end with the values of the keys.
type TopKKeyValue<K, V, const N: usize, const KEPT: usize> =
    dyn Fn(&Aligned<[K; N]>, &Aligned<[V; N]>, &mut [K; KEPT], &mut [V; KEPT]);

/// `keeps_the_pair` tells whether one answer keeps the pair of design decisions D24
/// and D18: the keys are what the reference sort of `keys_in` answers with at `end`, every
/// value names a position of the array, no position answers twice, and the key a value
/// names is the key beside the value. Equal keys at the border of the answer leave open
/// which of the tied elements answers, and the check accepts either element.
fn keeps_the_pair<K: Element, const KEPT: usize>(
    keys_in: &[K],
    keys: &[K; KEPT],
    values: &[usize],
    end: End,
) -> bool {
    keeps(keys, &kept::<K, KEPT>(keys_in, end))
        && values.len() == KEPT
        && kept_every_pair(keys_in, keys, None, values.iter().copied())
}

/// `run` checks one function of `end` on every kind of input. The answers of the
/// shape stand at the front of one input, which is where a network that reads only the
/// kept registers answers wrong.
fn run<K, V, const N: usize, const KEPT: usize>(
    name: &str,
    end: End,
    top: &TopKKeyValue<K, V, N, KEPT>,
) where
    K: Element,
    V: Element + TryFrom<usize> + TryInto<usize>,
{
    let shapes = Shapes {
        edges: true,
        kept_in_front: Some((end, KEPT)),
        zero_one: true,
    };
    let entered = indices::<V, N>();
    let mut rng = Rng::new(SEED);
    for input in inputs::<K, N>(&mut rng, RANDOM_INPUTS, &shapes) {
        let (keys, values) = (Aligned(input.values), Aligned(entered));
        let mut keys_out = Guarded::<K>::new(&mut rng, KEPT);
        let mut values_out = Guarded::<V>::new(&mut rng, KEPT);
        top(&keys, &values, keys_out.answers(), values_out.answers());
        let what = format!(
            "{name} on the {} input (seed {SEED:#X}):\nkeys in    {:?}\nkeys out   {:?}\n\
             values out {:?}",
            input.kind,
            input.values,
            keys_out.between(),
            values_out.between(),
        );
        let moved = [keys_out.first_moved(), values_out.first_moved()];
        assert_eq!(moved, [None; 2], "a write beside an answer: {what}");
        let left = agree(&keys.0, &input.values) && agree(&values.0, &entered);
        assert!(left, "a write into an array of the caller: {what}");
        let from = positions(values_out.answers::<KEPT>());
        let right = keeps_the_pair(&input.values, keys_out.answers::<KEPT>(), &from, end);
        assert!(right, "the wrong pairs: {what}");
    }
}

/// `topk_kv_form!` makes one test per generated function of the family that answers
/// at `end`. The line names the method, the type of the keys, the type of the values,
/// the length of the two input arrays, the number of answers, the network the listing
/// applies, and the CPU feature set. A function of another feature set
/// matches no line. The method of the smallest form carries `$suffix` behind the count of
/// answers.
macro_rules! topk_kv_form {
    ($end:expr, $suffix:literal;
     $($method:ident, $key:ty, $value:ty, $n:literal, $kept:literal, $spec:literal, [avx512];)*) => {$(
        #[test]
        fn $method() {
            let name = stringify!($method);
            let ending = concat!("_k", $kept, $suffix);
            assert!(name.ends_with(ending), "{name} does not end in {ending}");
            assert_eq!(network($spec).inputs(), $n, "the network of {name}");
            let Some(token) = Avx512::detect() else {
                eprintln!("no AVX-512: {name} is not run at that feature set");
                return;
            };
            run::<$key, $value, $n, $kept>(name, $end, &move |keys, values, out, out_carried| {
                token.$method(keys, values, out, out_carried)
            });
        }
    )*};
}

/// `topk_kv_functions!` makes one test per generated function of the family that
/// answers with the `k` largest keys. See [`topk_kv_form!`] for the fields of a line.
macro_rules! topk_kv_functions {
    ($($line:tt)*) => {
        topk_kv_form! { End::Largest, ""; $($line)* }
    };
}

/// `topk_kv_smallest_functions!` makes one test per generated function of the family
/// that answers with the `k` smallest keys, from the line shape of
/// [`topk_kv_functions!`].
macro_rules! topk_kv_smallest_functions {
    ($($line:tt)*) => {
        topk_kv_form! { End::Smallest, "_desc"; $($line)* }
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

/// The rule of design decision D18, one decision per pair, keeps every value beside the key of the
/// value at both ends of the order, and the answer of one end fails the check of the other end
/// unless both ends hold equal keys. A move that decides each position of a pair alone answers with
/// the right keys and loses a value where two keys are equal, so the check refuses the move on
/// every input of 0s and 1s of the smallest shape, and on every input that one key fills.
#[test]
fn the_pair_check_rejects_the_other_end_and_a_move_that_decides_each_position() {
    fn rejects<K: KeyDomain, const N: usize, const KEPT: usize>(
        spec: &str,
        inputs: impl Iterator<Item = [K; N]>,
    ) {
        let network = network(spec);
        for keys in inputs {
            for (end, other) in [(End::Largest, End::Smallest), (End::Smallest, End::Largest)] {
                let mut from: Vec<usize> = (0..N).collect();
                network.apply_carried(&mut keys.map(K::key), &mut from, end.order());
                let from = &from[N - KEPT..];
                let answer = std::array::from_fn(|at| keys[from[at]]);
                assert!(
                    keeps_the_pair::<K, KEPT>(&keys, &answer, from, end),
                    "{keys:?}"
                );
                let wanted = kept::<K, KEPT>(&keys, end);
                let equal = agree(&wanted, &kept::<K, KEPT>(&keys, other));
                assert_eq!(
                    keeps_the_pair(&keys, &answer, from, other),
                    equal,
                    "{keys:?}"
                );

                let (moved, from) = per_position(&network, &keys, end.order());
                let answer = *moved
                    .last_chunk::<KEPT>()
                    .expect("the array holds the answer");
                assert!(keeps(&answer, &wanted), "{keys:?}");
                let kept = keeps_the_pair(&keys, &answer, &from[N - KEPT..], end);
                assert!(!kept, "the check passes a move per position on {keys:?}");
            }
        }
    }
    let every = (0..1 << 16).map(zero_one::<u64, 16>);
    rejects::<u64, 16, 8>("select(data/sort-008.txt,2,8)", every);
    let filled = f32::edges().into_iter().map(|key| [key; 128]);
    rejects::<f32, 128, 8>("select(data/sort-008.txt,8,16)", filled);
    let filled = u8::edges().into_iter().map(|key| [key; 2_048]);
    rejects::<u8, 2_048, 16>("select(data/sort-016.txt,32,64)", filled);
}
