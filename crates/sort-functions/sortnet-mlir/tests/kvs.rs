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
//! the array, an input in order, the reverse order, and random input, with half of the
//! random input drawn from a few values so that ties are common. Equal keys are where a
//! stable move goes wrong: an unordered move loses a value there and turns a tie around
//! there.
//!
//! The keys a listing compares are integers. A float key reaches the integer keys through
//! the map of design decision D3, which the stage-1 text of the listing writes around
//! `sortnet.apply`, and a value takes no part in that map. The reference sort of a float
//! array is `sort_unstable_by` of `total_cmp`, and two values count as equal only when
//! their bits are equal, which keeps `0.0` apart from `-0.0` and every NaN payload apart
//! from the others.
//!
//! A function of the family stands at every CPU feature set that builds the key, the wider
//! type that the pack needs, and the count: AVX-512 at each of the five counts, and AVX2,
//! SSE4.2, NEON and SVE2 at the three that fit their registers. The line of the list names
//! the feature sets, and the test of a function runs the function at every feature set the
//! processor has, each with the token that proves the processor runs the feature set
//! (`sortnet_testkit::offer_at`), which reports the feature sets that the processor lacks.
//! The two Arm feature sets run on AArch64 Linux.

use std::cmp::Reverse;

use sortnet_mlir::Aligned;
use sortnet_testkit::carried::indices;
use sortnet_testkit::key::KeyDomain;
use sortnet_testkit::timing::SEED;
use sortnet_testkit::{Element, Order, RANDOM_INPUTS, Rng, Shapes, agree, expected, inputs};

/// `SHAPES` holds the input kinds for the stability checks. The exhaustive 0-and-1 sweep is
/// where a tie is as common as a tie can be, which is where a stable move turns a value
/// around or loses one.
const SHAPES: Shapes = Shapes {
    edges: false,
    kept_in_front: None,
    zero_one: true,
};

/// The sort of one order of one listing.
type Sort<K, C, const N: usize> = Box<dyn Fn(&mut Aligned<[K; N]>, &mut Aligned<[C; N]>)>;

/// `stable_reference` returns the answer of a stable sort of `keys_in` in `order`: the keys as
/// the reference sort leaves the keys, and beside each key the value that entered with the key.
/// The values of equal keys follow the order the values entered in.
fn stable_reference<K: KeyDomain, C: Copy>(
    keys_in: &[K],
    values_in: &[C],
    order: Order,
) -> (Vec<K>, Vec<C>) {
    let mut places: Vec<usize> = (0..keys_in.len()).collect();
    match order {
        Order::Ascending => places.sort_by_key(|&at| keys_in[at].key()),
        Order::Descending => places.sort_by_key(|&at| Reverse(keys_in[at].key())),
    }
    let values = places.iter().map(|&at| values_in[at]).collect();
    (expected(keys_in, order), values)
}

/// `run` checks one stable key-value function on every kind of input, in both orders and at
/// every listing of `listings`: the CPU feature set, and the ascending and the descending
/// method of the token.
fn run<K, C, const N: usize>(name: &str, listings: &[(&str, [Sort<K, C, N>; 2])])
where
    K: KeyDomain,
    C: Element + TryFrom<usize>,
{
    let mut rng = Rng::new(SEED);
    for input in inputs::<K, N>(&mut rng, RANDOM_INPUTS, &SHAPES) {
        let drawn = [(); N].map(|()| C::random(&mut rng));
        for values_in in [indices::<C, N>(), drawn] {
            for (at, order) in [Order::Ascending, Order::Descending]
                .into_iter()
                .enumerate()
            {
                let wanted = stable_reference(&input.values, &values_in, order);
                for (feature_set, sorts) in listings {
                    let (mut keys, mut values) = (Aligned(input.values), Aligned(values_in));
                    sorts[at](&mut keys, &mut values);
                    assert!(
                        agree(&keys.0, &wanted.0) && agree(&values.0, &wanted.1),
                        "{name} {order:?} at {feature_set} does not answer as a stable sort of \
                         the {} input (seed {SEED:#X}):\nkeys in    {:?}\nvalues in  \
                         {values_in:?}\nkeys out   {:?}\nvalues out {:?}\nwanted     {wanted:?}",
                        input.kind,
                        input.values,
                        keys.0,
                        values.0,
                    );
                }
            }
        }
    }
}

/// `kvs_functions!` makes one test per generated stable key-value function of design
/// decision D18. The line names the two methods of the pair and count, the type of the keys,
/// the type of the values, the length of the two arrays, and the CPU feature sets that build
/// the function (`xtask/src/bindings/lists.rs`). The test runs the function at every feature
/// set of the line that the processor has.
macro_rules! kvs_functions {
    ($($up:ident, $down:ident, $key:ty, $carried:ty, $n:literal,
      [$($feature_set:ident),* $(,)?];)*) => {$(
        #[test]
        fn $up() {
            // A function whose listings all stand on the other architecture leaves the vector
            // unmutated.
            #[allow(unused_mut)]
            let mut listings: Vec<(&str, [Sort<$key, $carried, $n>; 2])> = Vec::new();
            $(sortnet_testkit::offer_at!(
                $feature_set, into listings, report stringify!($up),
                |token, name| (name, [
                    Box::new(move |keys, values| token.$up(keys, values)),
                    Box::new(move |keys, values| token.$down(keys, values)),
                ])
            );)*
            run(stringify!($up), &listings);
        }
    )*};
}

/// `the_list_names_every_packable_pair_at_every_count` guards the list that the
/// checks of the family walk. A test is made per line, so a line that goes missing takes
/// the test along and nothing reports that the family lost a function. The catalog builds
/// one function of every packable pair of key and value type at every count and in both
/// orders (`xtask/src/catalog/families.rs`). Every pair builds at the AVX-512 feature set,
/// whose table holds all five counts, and the four narrower feature sets hold the three
/// counts that fit the registers (design decisions D18, D6, D23 and D25).
#[test]
fn the_list_names_every_packable_pair_at_every_count() {
    let list = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../../generated/rust/kvs_functions.rs"
    ));
    let mut wanted = Vec::new();
    for pair in [
        "u8 u8", "u8 u16", "i8 u8", "i8 u16", "u16 u16", "i16 u16", "u32 u8", "u32 u32", "i32 u8",
        "i32 u32", "f32 u8", "f32 u32",
    ] {
        let (key, value) = pair.split_once(' ').expect("a pair is two types");
        for count in [16, 32, 64, 128, 256] {
            let up = format!("sort_kvs_{key}_{value}_{count}");
            let below = if count <= 64 {
                ", avx2, sse42, neon, sve2"
            } else {
                ""
            };
            wanted.push(format!(
                "{up}, {up}_desc, {key}, {value}, {count}, [avx512{below}];"
            ));
        }
    }
    let mut read: Vec<&str> = list.lines().map(str::trim).collect();
    read.retain(|line| line.starts_with("sort_"));
    read.sort_unstable();
    wanted.sort_unstable();
    assert_eq!(read, wanted);
}

include!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../generated/rust/kvs_functions.rs"
));
