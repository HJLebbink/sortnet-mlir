//! Every generated stable key-value function of design decision D18 keeps the values of
//! equal keys in the order the values entered in. A function takes an array of keys and an
//! array of values, sorts the keys, and moves every value to the position of the key. The
//! listing packs the key and the position of each pair into one wider word and sorts the
//! words, so the positions break a tie between two equal keys.
//!
//! One check decides a run: the two arrays equal the answer of a stable sort of the same
//! input, value for value. Each function answers for two arrays of values. The positions
//! `0 .. length - 1` show a lost value, a doubled value and a tie in the wrong order. Random
//! values use every bit of the type, and the positions do not.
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
use sortnet_testkit::carried::indices;
use sortnet_testkit::key::KeyDomain;
use sortnet_testkit::timing::SEED;
use sortnet_testkit::{Element, Input, RANDOM_INPUTS, Rng, Shapes, expected, inputs};
use std::cmp::Reverse;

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

/// `stable_reference` returns the answer of a stable sort of `keys_in` in `order`: the keys as
/// the reference sort leaves the keys, and beside each key the value that entered with the key.
/// The values of equal keys follow the order the values entered in.
fn stable_reference<K: KeyDomain, C: Copy, const N: usize>(
    keys_in: &[K; N],
    values_in: &[C; N],
    order: Order,
) -> (Vec<K>, Vec<C>) {
    let mut places: Vec<usize> = (0..N).collect();
    match order {
        Order::Ascending => places.sort_by_key(|&at| keys_in[at].key()),
        Order::Descending => places.sort_by_key(|&at| Reverse(keys_in[at].key())),
    }
    let values = places.iter().map(|&at| values_in[at]).collect();
    (expected(keys_in, order), values)
}

/// `check` runs one listing on one input and compares both arrays with `wanted`, the answer of
/// [`stable_reference`].
fn check<K: Element, C: Element, const N: usize>(
    what: &str,
    sort: &Sort<K, C, N>,
    input: &Input<K, N>,
    values_in: &[C; N],
    wanted: &(Vec<K>, Vec<C>),
) {
    let mut keys = Aligned(input.values);
    let mut values = Aligned(*values_in);
    sort(&mut keys, &mut values);
    let (keys, values) = (keys.0, values.0);
    let same = keys.iter().zip(&wanted.0).all(|(&a, &b)| K::same(a, b))
        && values.iter().zip(&wanted.1).all(|(&a, &b)| C::same(a, b));
    assert!(
        same,
        "{what} does not answer as a stable sort of the {} input (seed {SEED:#X}):\n\
         keys in    {:?}\nvalues in  {values_in:?}\nkeys out   {keys:?}\nvalues out {values:?}\n\
         wanted     {:?}\n           {:?}",
        input.kind, input.values, wanted.0, wanted.1,
    );
}

/// `run` checks one stable key-value function at every listing of `listings`, in both
/// orders and on every kind of input, and prints what it ran. A function whose feature
/// set this processor does not have is reported by `offer_at!` and left out here, the
/// way the sort checks report it (`crates/sort-functions/sortnet-mlir/tests/execution.rs`).
fn run<K, C, const N: usize>(name: &str, listings: &[Listing<K, C, N>])
where
    K: KeyDomain,
    C: Element + TryFrom<usize>,
{
    let mut rng = Rng::new(SEED);
    let inputs = inputs::<K, N>(&mut rng, RANDOM_INPUTS, name, &SHAPES);
    for input in &inputs {
        let drawn = [(); N].map(|()| C::random(&mut rng));
        for values_in in [&indices::<C, N>(), &drawn] {
            for order in [Order::Ascending, Order::Descending] {
                let wanted = stable_reference(&input.values, values_in, order);
                for listing in listings {
                    let sort = match order {
                        Order::Ascending => &listing.ascending,
                        Order::Descending => &listing.descending,
                    };
                    let what = format!("{name} {order:?} at {}", listing.feature_set);
                    check(&what, sort, input, values_in, &wanted);
                }
            }
        }
    }
    for listing in listings {
        eprintln!(
            "{name}: {} ran {} inputs in both orders",
            listing.feature_set,
            inputs.len(),
        );
    }
}

/// `push_kvs_listings!` adds one entry of `listings` per CPU feature set of the function
/// that this processor runs, each holding the two methods of that feature set's token.
/// The generated line names the feature sets of the function (`xtask/src/bindings/lists.rs`),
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
/// value type at every count and in both orders (`xtask/src/catalog/families.rs`), and a function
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
