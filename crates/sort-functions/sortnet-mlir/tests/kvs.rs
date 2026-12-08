//! Every generated stable key-value function of design decision D18 keeps the values of
//! equal keys in the order they entered in. A function takes an array of keys and an
//! array of values, sorts the keys, and moves every value to the position its key
//! takes. The listing packs the key and the position of each pair into one wider word
//! and sorts the words, so a tie between two equal keys is broken by their positions,
//! which is what a carried key-value sort leaves free (design decision D18).
//!
//! The checks ask four questions of a run that carries the positions
//! `0 .. length - 1`: the keys come out as the reference sort leaves them, every
//! position answers once, so that no value is lost or doubled, the key that stands at a
//! position is the key that left the input at the position the array names there, and
//! the positions of equal keys rise in the order they entered in. A second check hands
//! the array
//! beside the keys random values instead of positions and compares both arrays with
//! the stable reference of the same input, value for value. The two cover every pair,
//! because a carried type that counts the positions of its array holds them all, and
//! the random values reach a pair whose type is too narrow to name one.
//!
//! A function sorts ascending or descending, and the two orders keep the same promise:
//! ties leave in input order in both of them. The descending answer is therefore the
//! ascending answer reversed, with the values of each run of equal keys turned back to
//! the front. One test compares the two listings of a pair on the same input.
//!
//! The inputs are every input of 0s and 1s up to 16 keys, an input where one key fills
//! the array, an input in order and its reverse, and random input, half of it drawn
//! from a few values so that ties are common. Equal keys are where a stable move goes
//! wrong: an unordered move loses a value there and turns a tie around there.
//!
//! The keys a listing compares are integers. A float key reaches them through the map
//! of design decision D3, which the stage-1 text of the listing writes around
//! `sortnet.apply`, and a value takes no part in that map. The reference sort of a
//! float array is `sort_unstable_by` of `total_cmp`, and two values count as equal only
//! when their bits are equal, which keeps `0.0` apart from `-0.0` and every NaN payload
//! apart from the others.
//!
//! A function of the family stands at every CPU feature set that builds its key, the
//! wider type its pack needs, and its count: AVX-512 at each of the five counts, and
//! AVX2, SSE4.2, NEON and SVE2 at the three that fit their registers. The line of the
//! list names those feature sets, and the test of a function runs it at every one of
//! them this processor has, each with the token that proves the processor runs it
//! (`sortnet_testkit::offer_at`). The two Arm feature sets run on AArch64 Linux.
//! Each test prints the feature sets it ran, so that a run of this
//! file says which listings this machine left untested.

use sortnet_mlir::Aligned;
use sortnet_network::Order;
use sortnet_testkit::carried::{indices, positions};
use sortnet_testkit::timing::SEED;
use sortnet_testkit::{Element, Input, RANDOM_INPUTS, Rng, Shapes, expected, inputs};

/// The kinds of input the stability checks run. The exhaustive 0-and-1 sweep is where
/// a tie is as common as it gets, which is where a stable move turns a value around or
/// loses one.
const SHAPES: Shapes = Shapes {
    edges: false,
    kept_in_front: None,
    zero_one: true,
};

/// The sort of one order of one listing.
type Sort<K, C, const N: usize> = Box<dyn Fn(&mut Aligned<[K; N]>, &mut Aligned<[C; N]>)>;

/// One listing of a stable key-value function: the CPU feature set that runs it and the
/// two methods of its token, which the list of the family names side by side because a
/// macro cannot word one method name out of another.
struct Listing<K, C, const N: usize> {
    /// The feature set, as the message of an assertion names it.
    feature_set: &'static str,
    /// The ascending method of that feature set's token.
    ascending: Sort<K, C, N>,
    /// The descending method of that feature set's token.
    descending: Sort<K, C, N>,
}

/// `keeps_the_stable_promise` is the reading of one result that asks the four questions
/// of the module header of a run whose carried array holds positions: the keys are what
/// the reference sort of `order` leaves, every position of the array answers once, the
/// key that left the position a carried index names is the key that stands there, and
/// the positions of equal keys rise in the order they entered in.
fn keeps_the_stable_promise<K: Element, const N: usize>(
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
    for &from in carried {
        let Some(never) = answered.get_mut(from) else {
            return false;
        };
        if *never {
            return false;
        }
        *never = true;
    }
    for (at, &from) in carried.iter().enumerate() {
        // A position that answers once says the move read every lane once, and this
        // says it read the lane the position names: the key that stands here left the
        // input at that position.
        let Some(&entered) = keys_in.get(from) else {
            return false;
        };
        if !K::same(entered, keys_out[at]) {
            return false;
        }
    }
    groups(keys_out)
        .iter()
        .all(|&(from, to)| carried[from..to].windows(2).all(|pair| pair[0] < pair[1]))
}

/// `groups` returns the ranges of equal keys of an array the reference sort has ordered,
/// each as the first position of the run and one past its last.
fn groups<K: Element>(keys: &[K]) -> Vec<(usize, usize)> {
    let mut runs = Vec::new();
    let mut from = 0;
    while from < keys.len() {
        let mut to = from + 1;
        while to < keys.len() && K::same(keys[from], keys[to]) {
            to += 1;
        }
        runs.push((from, to));
        from = to;
    }
    runs
}

/// `stable_reference` returns what a stable sort of `keys_in` in `order` leaves at every
/// position of both arrays: the keys as the reference sort leaves them, and beside each
/// one the value of the entered key that stands there, the values of a run of equal keys
/// following the order they entered in.
fn stable_reference<K: Element, C: Copy, const N: usize>(
    keys_in: &[K; N],
    values_in: &[C; N],
    order: Order,
) -> (Vec<K>, Vec<C>) {
    let wanted = expected(keys_in, order);
    let mut values = Vec::with_capacity(N);
    for (from, to) in groups(&wanted) {
        let entered: Vec<usize> = (0..N)
            .filter(|&at| K::same(keys_in[at], wanted[from]))
            .collect();
        // The sorted keys are the entered keys reordered, so every entered key answers
        // to exactly one position of exactly one run.
        assert_eq!(
            entered.len(),
            to - from,
            "a run of the sorted keys holds no entered key"
        );
        values.extend(entered.iter().map(|&at| values_in[at]));
    }
    (wanted, values)
}

/// `keys_and_values` runs one listing on one input and reads both arrays back.
fn keys_and_values<K, C, const N: usize>(
    sort: &Sort<K, C, N>,
    keys_in: &[K; N],
    values_in: &[C; N],
) -> ([K; N], [C; N])
where
    K: Element,
    C: Element,
{
    let mut keys = Aligned(*keys_in);
    let mut values = Aligned(*values_in);
    sort(&mut keys, &mut values);
    (keys.0, values.0)
}

/// `check_positions` runs one listing on one input with the positions beside its keys
/// and asks the three questions of the module header.
fn check_positions<K, C, const N: usize>(
    name: &str,
    order: Order,
    feature_set: &str,
    sort: &Sort<K, C, N>,
    input: &Input<K, N>,
) where
    K: Element,
    C: Element + TryFrom<usize> + TryInto<usize>,
{
    let (keys, values) = keys_and_values(sort, &input.values, &indices::<C, N>());
    let entered = positions(&values);
    assert!(
        keeps_the_stable_promise(&input.values, &keys, &entered, order),
        "{name} at {feature_set} does not keep the values of equal keys in the order \
         they entered in on the {} input (seed {SEED:#X}):\nkeys in  {:?}\nkeys out \
         {:?}\ncarried  {entered:?}",
        input.kind,
        input.values,
        keys,
    );
}

/// `check_values` runs one listing on one input whose values are its own and compares
/// both arrays with [`stable_reference`], value for value.
fn check_values<K, C, const N: usize>(
    name: &str,
    order: Order,
    feature_set: &str,
    sort: &Sort<K, C, N>,
    input: &Input<K, N>,
    values_in: &[C; N],
) where
    K: Element,
    C: Element,
{
    let (keys, values) = keys_and_values(sort, &input.values, values_in);
    let (wanted_keys, wanted_values) = stable_reference(&input.values, values_in, order);
    assert!(
        keys.iter()
            .zip(&wanted_keys)
            .all(|(&there, &here)| K::same(there, here)),
        "{name} at {feature_set} does not leave the keys as a stable sort of the {} input \
         (seed {SEED:#X}):\nkeys in   {:?}\nkeys out  {:?}\nwanted    {wanted_keys:?}",
        input.kind,
        input.values,
        keys,
    );
    assert!(
        values
            .iter()
            .zip(&wanted_values)
            .all(|(&there, &here)| C::same(there, here)),
        "{name} at {feature_set} does not move the values of the {} input the way a stable \
         sort moves them (seed {SEED:#X}):\nkeys in    {:?}\nvalues in  {:?}\nvalues \
         out {values:?}\nwanted     {wanted_values:?}",
        input.kind,
        input.values,
        values_in,
    );
}

/// `check_orders` runs the two listings of one pair on the same input and asks that the
/// descending answer be the ascending answer reversed, with every run of equal keys
/// turned back to the order its values entered in. Stability is the promise at both ends
/// of the order, so a descending listing that reversed its ties fails here.
fn check_orders<K, C, const N: usize>(
    name: &str,
    listing: &Listing<K, C, N>,
    input: &Input<K, N>,
    values_in: &[C; N],
) where
    K: Element,
    C: Element,
{
    let (up_keys, up_values) = keys_and_values(&listing.ascending, &input.values, values_in);
    let (down_keys, down_values) = keys_and_values(&listing.descending, &input.values, values_in);
    let mut wanted_keys = up_keys;
    let mut wanted_values = up_values;
    wanted_keys.reverse();
    wanted_values.reverse();
    for (from, to) in groups(&wanted_keys) {
        wanted_keys[from..to].reverse();
        wanted_values[from..to].reverse();
    }
    assert!(
        down_keys
            .iter()
            .zip(&wanted_keys)
            .all(|(&there, &here)| K::same(there, here))
            && down_values
                .iter()
                .zip(&wanted_values)
                .all(|(&there, &here)| C::same(there, here)),
        "{name} at {} does not sort the {} input as its ascending listing does with the \
         ties kept in input order (seed {SEED:#X}):\nkeys up     {up_keys:?}\nvalues \
         up    {up_values:?}\nkeys down   {down_keys:?}\nvalues down {down_values:?}\n\
         wanted    {wanted_keys:?}, {wanted_values:?}",
        listing.feature_set,
        input.kind,
    );
}

/// `run` checks one stable key-value function at every listing of `listings`, in both
/// orders and on every kind of input, and prints what it ran. A function whose feature
/// set this processor does not have is reported by `offer_at!` and left out here, the
/// way the sort checks report it (`crates/sort-functions/sortnet-mlir/tests/execution.rs`).
fn run<K, C, const N: usize>(name: &str, listings: &[Listing<K, C, N>])
where
    K: Element,
    C: Element + TryFrom<usize> + TryInto<usize>,
{
    let mut rng = Rng::new(SEED);
    let inputs = inputs::<K, N>(&mut rng, RANDOM_INPUTS, name, &SHAPES);
    // The values of a second pass over the inputs, drawn once per function so that a
    // failure names the array that lost a value.
    let drawn: Vec<[C; N]> = (0..inputs.len())
        .map(|_| [(); N].map(|()| C::random(&mut rng)))
        .collect();
    for listing in listings {
        let orders = [
            (Order::Ascending, &listing.ascending),
            (Order::Descending, &listing.descending),
        ];
        for (at, input) in inputs.iter().enumerate() {
            for &(order, sort) in &orders {
                check_positions(name, order, listing.feature_set, sort, input);
                check_values(name, order, listing.feature_set, sort, input, &drawn[at]);
            }
        }
        for (at, input) in inputs.iter().enumerate() {
            check_orders(name, listing, input, &drawn[at]);
        }
        eprintln!(
            "{name}: {} ran {} inputs in both orders",
            listing.feature_set,
            inputs.len(),
        );
    }
}

/// `push_kvs_listings!` adds one entry of `listings` per CPU feature set of the function
/// that this processor runs, each holding the two methods of that feature set's token.
/// The generated line names the feature sets of the function (`xtask/src/bindings.rs`),
/// and the table of `sortnet_testkit::offer_at` names the token of each word
/// (`crates/tools/sortnet-testkit/src/offer.rs`).
macro_rules! push_kvs_listings {
    ($listings:ident, $up:ident, $down:ident, $key:ty, $carried:ty, $n:literal,
     [$($feature_set:ident),* $(,)?]) => {
        $(sortnet_testkit::offer_at!(
            $feature_set, into $listings, report stringify!($up),
            |token, name| Listing {
                feature_set: name,
                ascending: Box::new(move |keys, values| token.$up(keys, values)),
                descending: Box::new(move |keys, values| token.$down(keys, values)),
            }
        );)*
    };
}

/// One line of the generated list, as the macro below keeps it for the check that counts
/// the lines.
struct Line {
    /// The ascending method of the pair and count.
    up: &'static str,
    /// The descending method of the same pair and count.
    down: &'static str,
    /// The type of a key.
    key: &'static str,
    /// The type of a value.
    value: &'static str,
    /// The count of keys of the two arrays.
    length: usize,
    /// The CPU feature sets that build the function.
    feature_sets: &'static [&'static str],
}

/// `kvs_functions!` makes one test per generated stable key-value function of design
/// decision D18, and keeps the lines beside them in [`LINES`] for
/// [`the_stable_checks_read_every_packable_pair_at_every_count`]. The line names the two
/// methods of the pair and count, the type of its keys, the type of its values, the
/// length of the two arrays, and the CPU feature sets that build it. The test runs the
/// function at every one of those feature sets the processor has, as the checks of a plain
/// sort do (`crates/sort-functions/sortnet-mlir/tests/execution.rs`).
macro_rules! kvs_functions {
    ($($up:ident, $down:ident, $key:ty, $carried:ty, $n:literal,
      [$($feature_set:ident),* $(,)?];)*) => {
        /// Every line the generated file holds, kept as the macro expands them.
        const LINES: &[Line] = &[$(
            Line {
                up: stringify!($up),
                down: stringify!($down),
                key: stringify!($key),
                value: stringify!($carried),
                length: $n,
                feature_sets: &[$(stringify!($feature_set)),*],
            },
        )*];
        $(
        #[test]
        fn $up() {
            // The x86 arms of `push_kvs_listings!` expand to nothing on AArch64 Linux,
            // so a key whose listings stand at x86 feature sets alone leaves the vector
            // unmutated there.
            #[allow(unused_mut)]
            let mut listings: Vec<Listing<$key, $carried, $n>> = Vec::new();
            push_kvs_listings!(listings, $up, $down, $key, $carried, $n, [$($feature_set),*]);
            if listings.is_empty() {
                eprintln!(
                    "{}: this processor runs none of [{}] feature sets, so the check is \
                     skipped",
                    stringify!($up),
                    stringify!($($feature_set),*),
                );
                return;
            }
            run::<$key, $carried, $n>(stringify!($up), &listings);
        }
    )*};
}

/// `the_stable_checks_read_every_packable_pair_at_every_count` guards the list that the
/// checks of the family walk. A test is made per line, so a line that goes missing takes
/// its test with it and nothing reports that the family lost a function: the checks would
/// pass on what is left. The catalog builds one function of every packable pair of key and
/// value type at every count and in both orders (`xtask/src/catalog.rs`), and a function
/// stands at the CPU feature sets that build its key, the word its pack needs and its
/// count. Every pair builds at the AVX-512 feature set, whose table holds all five counts;
/// the four feature sets below it hold the three counts that fit their registers, and no
/// pair reaches the two feature sets that exist for a 16-bit float each
/// (design decisions D18, D6, D23 and D25).
#[test]
fn the_stable_checks_read_every_packable_pair_at_every_count() {
    const PAIRS: [(&str, &str); 12] = [
        ("u8", "u8"),
        ("u8", "u16"),
        ("i8", "u8"),
        ("i8", "u16"),
        ("u16", "u16"),
        ("i16", "u16"),
        ("u32", "u8"),
        ("u32", "u32"),
        ("i32", "u8"),
        ("i32", "u32"),
        ("f32", "u8"),
        ("f32", "u32"),
    ];
    const COUNTS: [usize; 5] = [16, 32, 64, 128, 256];
    const WIDE: &[&str] = &["avx512", "avx2", "sse42", "neon", "sve2"];
    const AVX512: &[&str] = &["avx512"];
    let mut read = 0;
    for &(key, value) in &PAIRS {
        for &length in &COUNTS {
            let mut found = LINES
                .iter()
                .filter(|line| line.key == key && line.value == value && line.length == length);
            let line = found.next().unwrap_or_else(|| {
                panic!(
                    "{key} keys with {value} values at {length} keys stands in no line of \
                     the list, so the stability checks read no function of the pair",
                )
            });
            assert!(
                found.next().is_none(),
                "{key} keys with {value} values at {length} keys stands in more than one \
                 line of the list, so the pair is read twice and a count of the family \
                 twice over",
            );
            assert_eq!(
                line.down,
                format!("{}_desc", line.up),
                "{} of {} keys with {} values names no descending twin",
                line.up,
                length,
                value,
            );
            let wanted: &[&str] = if length <= 64 { WIDE } else { AVX512 };
            assert_eq!(
                line.feature_sets, wanted,
                "{} of {key} keys with {} values does not stand at the feature sets that \
                 build the pair and hold {length} keys",
                line.up, value,
            );
            read += 1;
        }
    }
    assert_eq!(
        LINES.len(),
        read,
        "the stability checks read {} lines, not the {} the family builds",
        LINES.len(),
        read,
    );
}

include!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../generated/rust/kvs_functions.rs"
));
