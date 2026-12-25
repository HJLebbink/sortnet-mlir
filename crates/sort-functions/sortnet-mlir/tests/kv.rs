//! Every generated key-value function of design decision D18 keeps each carried value beside the
//! key of the value. A function takes an array of keys and an array of carried values, sorts the
//! keys, and moves every carried value exactly as the key beside the value moves. The checks hand
//! the carried array the positions `0 .. length - 1`, so the result names the source of every
//! sorted key. The checks ask three things of the result: the keys come out as the reference sort
//! leaves the keys, every position answers once, and the key at a position is the key that entered
//! at the position that the carried value beside the key names.
//!
//! The inputs are every input of 0s and 1s up to 16 keys, an input where one key fills the
//! array, an input in order, the reverse order, and random input, with many equal keys in
//! half of the random input. Equal keys are where a carried value goes missing. Where the
//! source of a sorted key is forced, the checks also compare the carried vector with
//! [`Network::apply_carried`] of the very network the listing applies: that is the rule of
//! design decision D18, which decides a pair once for both positions of the pair. Keys that
//! all differ force the source at any length, and keys of 0s and 1s force the source where
//! one register holds the array.
//!
//! The keys a listing compares are integers. A float key reaches the integer keys through
//! the map of design decision D3, which the stage-1 text of the listing writes around
//! `sortnet.apply`: the bits of a value become a signed integer of an equal width, the
//! network sorts the signed integers, and the map turns the signed integers back. A carried
//! value takes no part in that map, and the reference sort of a float array is
//! `sort_unstable_by` of `total_cmp`, the order that map gives. The checks hand
//! [`Network::apply_carried`] the keys of a listing as the listing sees the keys, and compare
//! two keys by their bits, so that `0.0` never counts as the equal of `-0.0` and a NaN keeps
//! the payload that entered with the NaN.
//!
//! A function of the family stands at every CPU feature set that builds the key and holds
//! the count: AVX-512 at each of the five counts, and AVX2, SSE4.2, NEON and SVE2 at the
//! three that fit their registers (design decision D18). The line of the list names the
//! feature sets, each with the network that the listing applies, and the test of a function
//! runs the function at every feature set the processor has. The two Arm feature sets run
//! on AArch64 Linux.
//!
//! The last check runs the three questions on a carried move that decides each position of
//! a pair alone, and expects an answer of no.

use sortnet_mlir::Aligned;
use sortnet_network::{Network, Order};
use sortnet_testkit::carried::{indices, kept_every_pair, per_position, positions};
use sortnet_testkit::data::network;
use sortnet_testkit::key::KeyDomain;
use sortnet_testkit::timing::SEED;
use sortnet_testkit::{
    Element, Input, RANDOM_INPUTS, Rng, Shapes, agree, expected, inputs, zero_one,
};

/// `SHAPES` holds the input kinds for the checks of the key-value family. The equal keys of
/// the exhaustive 0-and-1 sweep are where a carried value parts from the key of the value.
const SHAPES: Shapes = Shapes {
    edges: false,
    kept_in_front: None,
    zero_one: true,
};

/// The method of one listing: the keys and the carried values.
type Sort<K, C, const N: usize> = Box<dyn Fn(&mut Aligned<[K; N]>, &mut Aligned<[C; N]>)>;

/// `Listing` is one listing of a key-value function. A function of the family stands at
/// every feature set that builds the key and holds the count, and the model of a feature
/// set picks the candidate network of the feature set, so the network travels with the
/// listing that applies the network (design decisions D18 and D22).
struct Listing<K, C, const N: usize> {
    /// `feature_set` is the feature set, as the message of an assertion names the feature set.
    feature_set: &'static str,
    /// The width of one register of the feature set, in bits.
    register_bits: usize,
    /// The method of that feature set's token.
    sort: Sort<K, C, N>,
    /// The network the listing applies.
    network: Network,
}

/// `check` runs one listing on one input and asks the three questions of the
/// module header, in `order`. `forced` says whether the keys force the source of a sorted key
/// at any length: a sorted array holds each of the keys once, so exactly one
/// entered key can stand at each position.
fn check<K, C, const N: usize>(
    name: &str,
    order: Order,
    listing: &Listing<K, C, N>,
    input: &Input<K, N>,
    (wanted_keys, forced): (&[K], bool),
) where
    K: KeyDomain,
    C: Element + TryFrom<usize> + TryInto<usize>,
{
    let mut keys = Aligned(input.values);
    let mut carried = Aligned(indices::<C, N>());
    (listing.sort)(&mut keys, &mut carried);
    let entered = positions(&carried.0);
    let what = || {
        format!(
            "{name} at {} on the {} input (seed {SEED:#X}):\nkeys in  {:?}\nkeys out {:?}\n\
             carried  {entered:?}",
            listing.feature_set, input.kind, input.values, keys.0
        )
    };
    let kept = kept_every_pair(
        &input.values,
        wanted_keys,
        Some(&keys.0),
        entered.iter().copied(),
    );
    assert!(kept, "a carried value left its own key: {}", what());
    // Keys of 0 and 1 leave `apply_carried` one answer only where
    // the network's positions are the positions of the array, which is where one
    // register of the feature set holds the array; with several registers the lane order
    // that design decision D5 tracks sits between the two, and equal keys may part
    // differently.
    let one_register = 8 * size_of::<[K; N]>() <= listing.register_bits;
    if forced || (input.zero_one && one_register) {
        let mut moved = input.values.map(K::key);
        let mut wanted: Vec<usize> = (0..N).collect();
        listing
            .network
            .apply_carried(&mut moved, &mut wanted, order);
        assert_eq!(
            entered,
            wanted,
            "the network moves them otherwise: {}",
            what()
        );
    }
}

/// `run` checks one function on every kind of input in `order`. `offer_at!` reports a
/// feature set that the processor does not have.
fn run<K, C, const N: usize>(name: &str, order: Order, listings: &[Listing<K, C, N>])
where
    K: KeyDomain,
    C: Element + TryFrom<usize> + TryInto<usize>,
{
    for listing in listings {
        let inputs = usize::from(listing.network.inputs());
        assert_eq!(
            inputs, N,
            "the network of {name} at {}",
            listing.feature_set
        );
    }
    for input in inputs::<K, N>(&mut Rng::new(SEED), RANDOM_INPUTS, &SHAPES) {
        let wanted = expected(&input.values, order);
        let forced = wanted.windows(2).all(|pair| !K::same(pair[0], pair[1]));
        for listing in listings {
            check(name, order, listing, &input, (&wanted, forced));
        }
    }
}

/// The rule of design decision D18 is what the listings keep, so a move that decides
/// each position of a pair alone must fail the very check the listings run.
/// Every input of 0s and 1s of a 16-position network holds equal keys, and a
/// compare of two equal keys is where such a move loses a carried value, so the check rejects
/// every input. The three networks are the networks the family lowers at that width:
/// the network of `data/`, the bitonic sorter of one register, and the matrix
/// network of two registers. The keys come out in the right order, so only the carried vector
/// can show the fault.
#[test]
fn the_zero_one_check_rejects_a_carried_move_that_decides_each_position_on_its_own() {
    fn rejects<K: KeyDomain>(network: &Network, order: Order) {
        for bits in 0..1 << 16 {
            let keys = zero_one::<K, 16>(bits);
            let (keys_out, carried) = per_position::<K, 16>(network, &keys, order);
            let wanted = expected(&keys, order);
            assert!(agree(&keys_out, &wanted), "{bits:#b} {order:?}");
            let kept = kept_every_pair(&keys, &wanted, Some(&keys_out), carried);
            assert!(
                !kept,
                "the input {bits:#b} keeps every carried value, {order:?}"
            );
        }
    }
    for spec in [
        "file(data/sort-016.txt)",
        "matrix(bitonic,1,16)",
        "matrix(data/sort-002.txt,2,8)",
    ] {
        for order in [Order::Ascending, Order::Descending] {
            rejects::<u32>(&network(spec), order);
            rejects::<f32>(&network(spec), order);
            rejects::<u8>(&network(spec), order);
            rejects::<i8>(&network(spec), order);
        }
    }
}

/// The key of a float is the map of design decision D3 that the stage-1 text of a
/// listing writes around `sortnet.apply`. A listing compares keys and never a float,
/// so the checks hand the keys of a listing to the very network of the listing. Two properties
/// make the map sound: the order of the keys is the order the reference sort of `total_cmp`
/// leaves the values in, and two values share a key only when their bits are equal, which
/// keeps `0.0` apart from `-0.0` and every NaN payload apart from the others.
#[test]
fn the_key_of_a_float_orders_its_values_as_the_reference_sort_orders_them() {
    fn agrees<T: KeyDomain>(rng: &mut Rng) {
        let mut values = T::edges();
        values.extend((0..2_000).map(|_| T::random(rng)));
        let mut by_key = values.clone();
        by_key.sort_by_key(|&value| value.key());
        let sorted = agree(&by_key, &expected(&values, Order::Ascending));
        assert!(sorted, "sorted by key {by_key:?}");
        for (at, &a) in values.iter().enumerate() {
            for &b in &values[at + 1..] {
                assert_eq!(a.key() == b.key(), T::same(a, b), "{a:?} and {b:?}");
            }
        }
    }
    let mut rng = Rng::new(SEED);
    agrees::<f32>(&mut rng);
    agrees::<f64>(&mut rng);
}

/// `kv_functions!` makes one test per generated key-value function. The line names
/// the method, the type of the keys, the type of the carried values, the length of
/// the two arrays, the order of the sort, and the CPU feature sets that build the function,
/// each with the network the listing applies (`xtask/src/bindings/lists.rs`). The table of
/// `sortnet_testkit::offer_at` names the token of each word and the width of one register,
/// which is the width that the feature set lowers with
/// (`xtask/src/generation/feature_sets.rs`).
macro_rules! kv_functions {
    ($($method:ident, $key:ty, $carried:ty, $n:literal, $order:ident,
      [$($feature_set:ident $spec:literal),* $(,)?];)*) => {$(
        #[test]
        fn $method() {
            // A function whose listings all stand on the other architecture leaves the vector
            // unmutated.
            #[allow(unused_mut)]
            let mut listings: Vec<Listing<$key, $carried, $n>> = Vec::new();
            $(sortnet_testkit::offer_at!(
                $feature_set, into listings, report stringify!($method),
                |token, feature_set, register_bits| Listing {
                    feature_set,
                    register_bits,
                    sort: Box::new(move |keys, carried| token.$method(keys, carried)),
                    network: network($spec),
                }
            );)*
            run(stringify!($method), Order::$order, &listings);
        }
    )*};
}

/// `kv_float_functions!` makes the same test per generated key-value function of design
/// decision D18 that sorts float keys. The two lists do not share one name because
/// the benchmark reads each list alone.
macro_rules! kv_float_functions {
    ($($line:tt)*) => {
        kv_functions!($($line)*);
    };
}

include!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../generated/rust/kv_functions.rs"
));

include!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../generated/rust/kv_float_functions.rs"
));
