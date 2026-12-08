//! Every generated key-value function of design decision D18 keeps each carried
//! value beside its own key. A function takes an array of keys and an array of
//! carried values, sorts the keys, and moves every carried value exactly as the
//! key beside it moves. The checks hand the carried array the positions
//! `0 .. length - 1`, so the result names the source of every sorted key, and
//! they ask three things of it: the keys come out as the reference sort leaves
//! them, every position answers once, and the key at a position is the key that
//! entered beside the position it names.
//!
//! A function sorts ascending or descending, and the line of its list names which.
//! The reference of a descending check is the ascending answer reversed
//! (`sortnet_testkit::expected`), and [`Network::apply_carried`] decides each pair
//! with the compares of that order.
//!
//! The inputs are every input of 0s and 1s up to 16 keys, an input where one key
//! fills the array, an input in order and its reverse, and random input, with
//! many equal keys in half of it. Equal keys are where a carried value goes
//! missing. Where the source of a sorted key is forced, the checks also compare
//! the carried vector with [`Network::apply_carried`] of the very network the
//! listing applies: that is the rule of design decision D18, which decides a pair
//! once for both of its positions. Keys that all differ force it at any length,
//! and keys of 0s and 1s force it where one register holds the array.
//!
//! The keys a listing compares are integers. A float key reaches them through the
//! map of design decision D3, which the stage-1 text of the listing writes around
//! `sortnet.apply`: the bits of a value become a signed integer of the same width,
//! the network sorts those, and the same map turns them back. A carried value takes
//! no part in that map, and the reference sort of a float array is
//! `sort_unstable_by` of `total_cmp`, the order that map gives. The checks hand
//! [`Network::apply_carried`] the keys of a listing as that listing sees them, and
//! compare two keys by their bits, so that `0.0` never counts as the equal of `-0.0`
//! and a NaN keeps the payload it entered with. The family
//! reaches these checks in two lists, one for the functions that sort integer keys
//! and one for those that sort float keys, and one macro builds the test of every
//! line of both.
//!
//! A function of the family stands at every CPU feature set that builds its key and
//! holds its count: AVX-512 at each of the five counts, and AVX2, SSE4.2, NEON and
//! SVE2 at the three that fit their registers (design decision D18). The line of the
//! list names those feature sets, each with the network its own listing applies, and
//! the test of a function runs it at every one of them this processor has. The two
//! Arm feature sets run on AArch64 Linux.
//!
//! The last checks run the same three questions on a carried move that decides
//! each position of a pair on its own, and expect an answer of no. They run it in
//! each order and on the 8-bit keys of the family, because the move decides a pair
//! with the compares of the order it copies.

use sortnet_mlir::Aligned;
use sortnet_network::{Network, Order};
use sortnet_testkit::carried::{indices, per_position, positions};
use sortnet_testkit::data::network;
use sortnet_testkit::key::KeyDomain;
use sortnet_testkit::timing::SEED;
use sortnet_testkit::{Element, Input, RANDOM_INPUTS, Rng, Shapes, expected, inputs, zero_one};

/// The kinds of input the checks of the key-value family run. The equal keys of the
/// exhaustive 0-and-1 sweep are where a carried value parts from its own.
const SHAPES: Shapes = Shapes {
    edges: false,
    kept_in_front: None,
    zero_one: true,
};

/// The carried value and the key of one listing, as `check` hands them to a sort.
type Sort<K, C, const N: usize> = Box<dyn Fn(&mut Aligned<[K; N]>, &mut Aligned<[C; N]>)>;

/// One listing of a key-value function: the CPU feature set that runs it, the width
/// of one register there, the method to call, and the network its listing applies. A
/// function of the family stands at every feature set that builds its key and holds
/// its count, and the model of a feature set picks its own candidate network, so the
/// network travels with the listing that applies it (design decisions D18 and D22).
struct Listing<K, C, const N: usize> {
    /// The feature set, as the message of an assertion names it.
    feature_set: &'static str,
    /// The width of one register of the feature set, in bits.
    register_bits: u16,
    /// The method of that feature set's token.
    sort: Sort<K, C, N>,
    /// The network the listing applies.
    network: Network,
}

/// `key_check_values` returns the values the check of the key map runs on: every edge
/// value of the type, which holds NaN of both signs with several payloads, both
/// infinities, both zeros, the subnormals and the largest and smallest finite values,
/// beside `draws` random ones from the whole range.
fn key_check_values<T: Element>(draws: usize, rng: &mut Rng) -> Vec<T> {
    let mut values = T::edges();
    values.extend((0..draws).map(|_| T::random(rng)));
    values
}

/// `holds_the_promise` tells whether one result of a key-value function keeps the
/// promise of design decision D18: the keys are what the reference sort of `order`
/// leaves, the carried positions each answer once, and the key at a position
/// entered beside the position the carried vector holds there.
fn holds_the_promise<K: Element, const N: usize>(
    keys_in: &[K; N],
    keys_out: &[K; N],
    carried: &[usize],
    order: Order,
) -> bool {
    let wanted = expected(keys_in, order);
    if !keys_out
        .iter()
        .zip(&wanted)
        .all(|(&there, &here)| K::same(there, here))
    {
        return false;
    }
    let mut answered = vec![false; N];
    for (at, &from) in carried.iter().enumerate() {
        let (Some(entered), Some(never)) = (keys_in.get(from), answered.get_mut(from)) else {
            return false;
        };
        if *never || !K::same(*entered, keys_out[at]) {
            return false;
        }
        *never = true;
    }
    true
}

/// `check` runs one listing on one input and asks the three questions of the
/// module header, in `order`. Where the source of a sorted key is forced, it also
/// compares the carried vector with [`Network::apply_carried`] of the network that
/// listing applies, the rule of design decision D18 applied layer by layer.
fn check<K, C, const N: usize>(
    name: &str,
    order: Order,
    listing: &Listing<K, C, N>,
    input: &Input<K, N>,
) where
    K: KeyDomain,
    C: Element + TryFrom<usize> + TryInto<usize>,
{
    let Input {
        values: keys_in,
        kind,
        zero_one,
    } = *input;
    let Listing {
        feature_set,
        register_bits,
        sort,
        network,
    } = listing;
    let mut keys = Aligned(keys_in);
    let mut carried = Aligned(indices::<C, N>());
    sort(&mut keys, &mut carried);
    let entered = positions(&carried.0);
    assert!(
        holds_the_promise(&keys_in, &keys.0, &entered, order),
        "{name} at {feature_set} does not keep every carried value beside its own key on \
         the {kind} input (seed {SEED:#X}):\nkeys in  {keys_in:?}\nkeys out \
         {:?}\ncarried  {entered:?}",
        keys.0,
    );
    // `apply_carried` is the answer only where the rule leaves one. Distinct keys
    // leave one at any length: a sorted array holds each key once, so exactly one
    // entered key can stand at each position. Keys of 0 and 1 leave one only where
    // the network's positions are the positions of the array, which is where one
    // register of the feature set holds it; with several registers the lane order
    // that design decision D5 tracks sits between the two, and equal keys may part
    // differently.
    if !(distinct(&keys_in) || (zero_one && one_register::<K, N>(*register_bits))) {
        return;
    }
    let mut wanted_keys: [K::Key; N] = keys_in.map(K::key);
    let mut wanted: Vec<usize> = (0..N).collect();
    network.apply_carried(&mut wanted_keys, &mut wanted, order);
    assert!(
        entered == wanted,
        "{name} at {feature_set} moves the carried values the wrong way on the {kind} \
         input (seed {SEED:#X}):\nkeys in  {keys_in:?}\ncarried {entered:?}\nwanted \
         {wanted:?}",
    );
}

/// `wrong_carried` is the family's deliberate-wrongness check: it runs one listing on
/// an input of 0s and 1s and compares the carried vector with the rule of design
/// decision D18. That answer is forced only where one register of the feature set
/// holds the array — with several registers, the placement that design decision D5
/// tracks sits between the two — and only where the rule moves a value at all, since
/// a rule that left the vector where it started is what any listing prints. Where
/// both hold, a listing that carried its values by another rule cannot stand here.
fn wrong_carried<K, C, const N: usize>(
    name: &str,
    order: Order,
    listing: &Listing<K, C, N>,
    input: &Input<K, N>,
) where
    K: KeyDomain,
    C: Element + TryFrom<usize> + TryInto<usize>,
{
    let Listing {
        feature_set,
        register_bits,
        sort,
        network,
    } = listing;
    if !input.zero_one || !one_register::<K, N>(*register_bits) {
        return;
    }
    let mut keys = Aligned(input.values);
    let mut carried = Aligned(indices::<C, N>());
    sort(&mut keys, &mut carried);
    let mut wanted_keys = input.values.map(K::key);
    let mut wanted: Vec<usize> = (0..N).collect();
    network.apply_carried(&mut wanted_keys, &mut wanted, order);
    if wanted == (0..N).collect::<Vec<_>>() {
        return;
    }
    let got = positions(&carried.0);
    assert!(
        got == wanted,
        "{name} at {feature_set} carries its values the wrong way on the 0 and 1 input",
    );
}

/// `distinct` tells whether the input holds every key once, which is where the
/// entered key that stands at a sorted position is forced.
fn distinct<K: Element, const N: usize>(keys: &[K; N]) -> bool {
    let mut sorted = *keys;
    K::reference(&mut sorted);
    sorted.windows(2).all(|pair| !K::same(pair[0], pair[1]))
}

/// `one_register` tells whether one register of `register_bits` bits holds `N` keys
/// of `K`, which is where the lanes of a listing are the positions of its array.
fn one_register<K, const N: usize>(register_bits: u16) -> bool {
    N * std::mem::size_of::<K>() * 8 <= usize::from(register_bits)
}

/// `run` checks one function on every kind of input in `order`. A function whose
/// feature set this processor does not have is reported and passes, the way the
/// sort checks report it (`crates/sort-functions/sortnet-mlir/tests/execution.rs`).
fn run<K, C, const N: usize>(name: &str, order: Order, listings: &[Listing<K, C, N>])
where
    K: KeyDomain,
    C: Element + TryFrom<usize> + TryInto<usize>,
{
    for listing in listings {
        assert_eq!(
            usize::from(listing.network.inputs()),
            N,
            "{name} at {} sorts {N} keys with a network of {} inputs",
            listing.feature_set,
            listing.network.inputs(),
        );
    }
    let mut rng = Rng::new(SEED);
    let inputs = inputs::<K, N>(&mut rng, RANDOM_INPUTS, name, &SHAPES);
    for listing in listings {
        for input in &inputs {
            check(name, order, listing, input);
        }
        for input in inputs.iter().filter(|input| input.zero_one) {
            wrong_carried(name, order, listing, input);
        }
    }
}

/// The three networks the wrong-version checks run: the network of `data/`, the
/// bitonic sorter of one register, and the matrix network of two registers, each of
/// 16 positions, which is where a check of 0s and 1s runs every input.
fn wrong_version_networks() -> [(&'static str, Network); 3] {
    [
        ("data/sort-016.txt", network("file(data/sort-016.txt)")),
        ("the bitonic sorter", network("matrix(bitonic,1,16)")),
        (
            "the matrix of two registers",
            network("matrix(data/sort-002.txt,2,8)"),
        ),
    ]
}

/// `rejects_a_carried_move` asks that no input of 0s and 1s of `network` passes the
/// check of `order` once every position of a pair decides its own move. Every one of
/// those inputs holds a pair of equal keys, and a compare of two of them is where
/// such a move loses a carried value, so none of them passes. The rule of design
/// decision D18 is what the listings keep, so a lowering that decided each position
/// on its own has to fail the very check the listings run.
fn rejects_a_carried_move<T: KeyDomain>(shape: &str, network: &Network, order: Order) {
    for bits in 0..(1_u128 << 16) {
        let keys = zero_one::<T, 16>(bits);
        let (keys_out, carried) = per_position::<T, 16>(network, &keys, order);
        assert!(
            !holds_the_promise(&keys, &keys_out, &carried, order),
            "{shape} keeps every carried value beside its own key even though each \
             position decided its own move, on the input of 0s and 1s {bits:#064b}"
        );
    }
}

/// The rule of design decision D18 is what the listings keep, so a move that decides
/// each position of a pair on its own must fail the very check the listings run.
/// Every input of 0s and 1s of a 16-position network holds equal keys, and a
/// compare of two of them is where such a move loses a carried value, so none of
/// them passes. The three networks are the ones the family lowers at that width:
/// the network of `data/`, the bitonic sorter of one register, and the matrix
/// network of two registers. Each input runs on `u32` keys and on `f32` keys, the
/// two types the checks hand a function of that width.
#[test]
fn the_zero_one_check_rejects_a_carried_move_that_decides_each_position_on_its_own() {
    for (shape, network) in wrong_version_networks() {
        assert_eq!(network.inputs(), 16, "{shape} is a network of 16 positions");
        rejects_a_carried_move::<u32>(shape, &network, Order::Ascending);
        rejects_a_carried_move::<f32>(shape, &network, Order::Ascending);
    }
}

/// The same rule for the descending listings of the family: the wrong version
/// decides each position with the compares of the descending order, so its keys come
/// out as a descending sort leaves them and only the carried vector can show the
/// fault. `u32` and `f32` keys run it, the two types the ascending check of the same
/// networks hands a listing of that width.
#[test]
fn the_zero_one_check_rejects_a_descending_carried_move_that_decides_each_position_on_its_own() {
    for (shape, network) in wrong_version_networks() {
        assert_eq!(network.inputs(), 16, "{shape} is a network of 16 positions");
        rejects_a_carried_move::<u32>(shape, &network, Order::Descending);
        rejects_a_carried_move::<f32>(shape, &network, Order::Descending);
    }
}

/// The same rule for the 8-bit keys of the family, in both orders. A `u8` key holds
/// its 0s and 1s in the low bits of a byte and an `i8` in those of a signed byte,
/// and the two orders decide a pair with the compares of the other, so all four
/// combinations have to lose a carried value on every input of 0s and 1s.
#[test]
fn the_zero_one_check_rejects_a_carried_move_of_eight_bit_keys_that_decides_each_position_on_its_own()
 {
    for (shape, network) in wrong_version_networks() {
        assert_eq!(network.inputs(), 16, "{shape} is a network of 16 positions");
        for order in [Order::Ascending, Order::Descending] {
            rejects_a_carried_move::<u8>(shape, &network, order);
            rejects_a_carried_move::<i8>(shape, &network, order);
        }
    }
}

/// The key of a float is the map of design decision D3 that the stage-1 text of a
/// listing writes around `sortnet.apply`. A listing compares keys and never a float,
/// so the checks hand the very network of a listing its keys. Two things make that
/// sound: the order of the keys is the order the reference sort of `total_cmp` leaves
/// its values in, and two values share a key only when their bits are equal, which
/// keeps `0.0` apart from `-0.0` and every NaN payload apart from the others.
#[test]
fn the_key_of_a_float_orders_its_values_as_the_reference_sort_orders_them() {
    fn agrees<T: KeyDomain>(name: &str, values: &[T]) {
        let mut by_key = values.to_vec();
        by_key.sort_by_key(|&value| value.key());
        let mut wanted = values.to_vec();
        T::reference(&mut wanted);
        assert!(
            by_key
                .iter()
                .zip(&wanted)
                .all(|(&there, &here)| T::same(there, here)),
            "{name}: its values sorted by key are not what the reference sort leaves them:\n\
             by key {by_key:?}\nwanted {wanted:?}",
        );
        for (at, &a) in values.iter().enumerate() {
            for &b in &values[at + 1..] {
                assert_eq!(
                    a.key() == b.key(),
                    T::same(a, b),
                    "{name}: the keys of {a:?} and {b:?} call them equal, their bits do not",
                );
            }
        }
    }
    let mut rng = Rng::new(SEED);
    agrees("f32", &key_check_values::<f32>(2_000, &mut rng));
    agrees("f64", &key_check_values::<f64>(2_000, &mut rng));
}

/// `push_kv_listings!` adds one entry of `listings` per CPU feature set of the
/// function that this processor runs, each holding the `$method` sort of that feature
/// set's token and the network its own listing applies. The generated line names the
/// feature sets of the function (`xtask/src/bindings.rs`). The table of
/// `sortnet_testkit::offer_at` names the token of each word and the width of one of its
/// registers, which is the width that feature set lowers with
/// (`xtask/src/generation.rs`).
macro_rules! push_kv_listings {
    ($listings:ident, $method:ident, $key:ty, $carried:ty, $n:literal,
     [$($feature_set:ident $spec:literal),* $(,)?]) => {
        $(sortnet_testkit::offer_at!(
            $feature_set, into $listings, report stringify!($method),
            |token, name, register_bits| Listing {
                feature_set: name,
                register_bits,
                sort: Box::new(move |keys, carried| {
                    token.$method(keys, carried)
                }),
                network: network($spec),
            }
        );)*
    };
}

/// `kv_functions!` makes one test per generated key-value function. The line names
/// its method, the type of its keys, the type of its carried values, the length of
/// the two arrays, the order it sorts in, and the CPU feature sets that build it,
/// each with the network its listing applies. The test runs the function at every one
/// of those feature sets the processor has, as the checks of a plain sort do
/// (`crates/sort-functions/sortnet-mlir/tests/execution.rs`).
macro_rules! kv_functions {
    ($($method:ident, $key:ty, $carried:ty, $n:literal, $order:ident,
      [$($feature_set:ident $spec:literal),* $(,)?];)*) => {$(
        #[test]
        fn $method() {
            // The x86 arms of `push_kv_listings!` expand to nothing on AArch64
            // Linux, so a key whose listings stand at x86 feature sets alone
            // leaves the vector unmutated there.
            #[allow(unused_mut)]
            let mut listings: Vec<Listing<$key, $carried, $n>> = Vec::new();
            push_kv_listings!(listings, $method, $key, $carried, $n, [$($feature_set $spec),*]);
            if listings.is_empty() {
                eprintln!(
                    "{}: this processor runs none of [{}] feature sets, so the check is \
                     skipped",
                    stringify!($method),
                    stringify!($($feature_set),*),
                );
                return;
            }
            run::<$key, $carried, $n>(stringify!($method), Order::$order, &listings);
        }
    )*};
}

/// `kv_float_functions!` makes the same test per generated key-value function of design
/// decision D18 that sorts float keys. The two lists do not share one macro because
/// they do not share one reader: the benchmark reads the list of integer keys alone,
/// since the row it builds beside a listing sorts `(key, value)` pairs with Rust,
/// which needs keys that are `Ord`. Every line of both lists asks the same three
/// questions of the same `run`.
macro_rules! kv_float_functions {
    ($($method:ident, $key:ty, $carried:ty, $n:literal, $order:ident,
      [$($feature_set:ident $spec:literal),* $(,)?];)*) => {
        kv_functions! {
            $($method, $key, $carried, $n, $order, [$($feature_set $spec),*];)*
        }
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
