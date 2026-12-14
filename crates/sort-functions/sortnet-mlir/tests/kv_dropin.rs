//! The key-value drop-in sort of design decision D21 sorts a pair of slices and keeps every
//! pair: the keys come out as Rust's sort leaves the keys, and every key stands beside the value
//! that entered beside the key, whatever the key holds.
//!
//! Six pairs of types, both orders, every length from 0 to 300, and seven kinds of key. Two of
//! the kinds hold the key that a masked read fills a lane behind the count with, which a caller
//! cannot tell apart from a pair of the caller's own (design decision D21), so the two kinds
//! stand laid out on purpose rather than left to a draw that happens to give the key. Two more
//! start the pair in one key, and two more hand the sort a pair that already stands in the
//! order that the check asks for or in the opposite order. Past the 256 pairs of the largest
//! generated size of the key-value family the
//! split rounds of the long-list sort take the pair
//! (`crates/sort-functions/sortnet-mlir/src/qsort.rs`), so the
//! lengths of the rounds are checked one by one from 257 to 1,100 and at four counts past
//! 1,100; on a processor without AVX-512 the lengths go to Rust's sort of the pairs.
//!
//! Two questions decide a pass. The keys answer the first: the keys equal what the reference
//! sort of the order leaves, which gives the floats the order of `total_cmp` (design decision
//! D3). The pairs answer the second: the multiset of `(key, value)` pairs that leaves equals the
//! multiset that entered, counted by the bits of both. An answer that gave one key the value
//! of another does not pass, and neither does an answer that left a filled pair in place of a
//! pair that the caller handed over.

use std::collections::HashMap;

use sortnet_mlir::{KvElement, Order, sort_kv, sort_kv_unstable};
use sortnet_testkit::carried::{holds_the_pairs, places};
use sortnet_testkit::key::PaddingKey;
use sortnet_testkit::timing::SEED;
use sortnet_testkit::{Element, Order as Wanted, Rng, expected};

/// The largest length a check of the pairs sorts, past the 256 pairs of the largest generated
/// size, so the lengths that go to Rust's sort are checked too.
const MAX_LENGTH: usize = 300;
/// The first count of pairs the key-value family does not cover, so the first count the split
/// rounds of the long-list sort take.
const PAST_THE_FAMILY: usize = 257;
/// The largest length of the every-length check of the split rounds.
const LONG_MAX_LENGTH: usize = 1_100;
/// The lengths past the every-length check that a check still sorts, because a pair of the
/// lengths costs a sort of the length's own.
const LARGE_LENGTHS: [usize; 4] = [1_024, 4_096, 8_192, 65_536];
/// The largest length the guard of the two slices stands behind.
#[cfg(sortnet_asm_x86)]
const GUARDED_MAX_LENGTH: usize = 256;
/// The counts of pairs a guarded check of the split rounds stands between two page guards.
#[cfg(sortnet_asm_x86)]
const GUARDED_LONG_LENGTHS: [usize; 5] = [257, 300, 513, 1_000, 1_100];

/// Random inputs per pair, order, length and kind of key. A long pair costs more to sort and
/// shows a lost pair sooner, so the long lengths draw fewer inputs.
fn draws(length: usize) -> usize {
    match length {
        0..=32 => 8,
        33..=128 => 4,
        _ => 2,
    }
}

/// The kinds of key a check lays in a pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    /// Every key drawn from the whole range of the type.
    Any,
    /// A few values, so that equal keys are common.
    Few,
    /// The key that a masked read fills a lane behind the count with, in every place.
    AllAtTheLimit,
    /// That key in every other place, and a key drawn from the whole range between.
    LimitHereAndThere,
    /// One key drawn from the whole range, in every place.
    AllEqual,
    /// The key that the answer ends at in every place but the last, which holds the key that
    /// sorts
    /// first of the keys. The split rounds have to stop on a part of nothing but copies of the
    /// key
    /// that the answer ends at, and the rounds must not stop on the part that holds the other
    /// key. Only the x86 tests
    /// draw the kind.
    #[cfg(sortnet_asm_x86)]
    OneKeyBesideCopies,
    /// Keys already in the order the check asks for, which is the best case of a split.
    Sorted,
    /// The keys of the check in the opposite order, which is the worst case of a split that
    /// takes the first key as the pivot.
    Reversed,
}

/// Every kind of key, in the order that a check lays the kinds.
const KINDS: [Kind; 7] = [
    Kind::Any,
    Kind::Few,
    Kind::AllAtTheLimit,
    Kind::LimitHereAndThere,
    Kind::AllEqual,
    Kind::Sorted,
    Kind::Reversed,
];

/// The kinds that a check of the long lengths lays, which leaves out the two kinds that share
/// the keys of the two kinds with another kind of every shorter length, to keep a pair of
/// 65,536
/// pairs affordable.
const LONG_KINDS: [Kind; 5] = [
    Kind::Any,
    Kind::Few,
    Kind::AllAtTheLimit,
    Kind::AllEqual,
    Kind::Sorted,
];

impl Kind {
    /// `word` names the kind of keys in the message of an assertion.
    fn word(self) -> &'static str {
        match self {
            Kind::Any => "random keys",
            Kind::Few => "a few distinct keys",
            Kind::AllAtTheLimit => "every key the limit key",
            Kind::LimitHereAndThere => "the limit key at random places",
            Kind::AllEqual => "every key one key",
            #[cfg(sortnet_asm_x86)]
            Kind::OneKeyBesideCopies => "one key beside the copies of the key the answer ends at",
            Kind::Sorted => "keys already sorted",
            Kind::Reversed => "keys in the other order",
        }
    }
}

/// `wanted_order` names `order` in the words of [`sortnet_testkit::expected`], which is the
/// reference sort the keys of a pair are compared with.
fn wanted_order(order: Order) -> Wanted {
    match order {
        Order::Ascending => Wanted::Ascending,
        Order::Descending => Wanted::Descending,
    }
}

/// `keys_of` returns `length` keys of `kind`, drawing what the kind leaves open from `rng`,
/// the single seeded generator of rule 12. The limit key is the key that a masked read fills a
/// lane
/// behind the count with, which a pair of the caller at that key cannot be told apart from:
/// the limit of the masked form of design decision D21.
fn keys_of<Key: PaddingKey>(kind: Kind, length: usize, order: Order, rng: &mut Rng) -> Vec<Key> {
    let mut equal: Option<Key> = None;
    // The key that the answer of `order` ends at, and the key that sorts first of the keys: the
    // two ends of the order, which the kind of copies holds beside the first key.
    #[cfg(sortnet_asm_x86)]
    let (last, first) = match order {
        Order::Ascending => (
            Key::behind(Wanted::Ascending),
            Key::behind(Wanted::Descending),
        ),
        Order::Descending => (
            Key::behind(Wanted::Descending),
            Key::behind(Wanted::Ascending),
        ),
    };
    let limit = Key::behind(wanted_order(order));
    let mut keys: Vec<Key> = (0..length)
        .map(|at| match kind {
            Kind::Any => Key::random(rng),
            Kind::Few => Key::small(rng),
            Kind::AllAtTheLimit => limit,
            Kind::LimitHereAndThere => {
                if at.is_multiple_of(2) {
                    limit
                } else {
                    Key::random(rng)
                }
            }
            // The single key of the kind is drawn once, so that every place holds what the
            // answer has to leave in the place.
            Kind::AllEqual => *equal.get_or_insert_with(|| Key::random(rng)),
            #[cfg(sortnet_asm_x86)]
            Kind::OneKeyBesideCopies => {
                if at + 1 == length {
                    first
                } else {
                    last
                }
            }
            Kind::Sorted | Kind::Reversed => Key::random(rng),
        })
        .collect();
    if matches!(kind, Kind::Sorted | Kind::Reversed) {
        // A check asks for a single order, so the keys that are already in the order need no
        // work, and
        // the keys of the opposite order are the keys read backwards.
        keys = expected(&keys, wanted_order(order));
        if kind == Kind::Reversed {
            keys.reverse();
        }
    }
    keys
}

/// `bits` is the bits of a key or of a value as far as the bits reach into 64 bits. Two pairs
/// count as one when the two values of a pair hold equal bits, which is what the order of
/// `total_cmp` promises of a float key (design decision D3).
trait Bits: Copy {
    /// `bits` returns the bits of `self`.
    fn bits(self) -> u64;
}

macro_rules! bits_of {
    ($($ty:ty => $convert:expr),* $(,)?) => {$(
        impl Bits for $ty {
            fn bits(self) -> u64 {
                let of: fn(Self) -> u64 = $convert;
                of(self)
            }
        }
    )*};
}

bits_of! {
    u32 => |value: u32| u64::from(value),
    i32 => |value: i32| u64::from(value as u32),
    f32 => |value: f32| u64::from(value.to_bits()),
    u64 => |value: u64| value,
    i64 => |value: i64| value as u64,
    f64 => |value: f64| value.to_bits(),
}

/// `pairs_of` returns the pairs of the two slices, in the order that the two slices stand.
fn pairs_of<Key: Copy, Value: Copy>(keys: &[Key], values: &[Value]) -> Vec<(Key, Value)> {
    keys.iter()
        .zip(values)
        .map(|(&key, &value)| (key, value))
        .collect()
}

/// `counted` returns how often each pair of `pairs` stands in `pairs`, keyed by the bits of the
/// key and of the value of a pair.
fn counted<Key: Bits, Value: Bits>(pairs: &[(Key, Value)]) -> HashMap<(u64, u64), usize> {
    let mut counts: HashMap<(u64, u64), usize> = HashMap::new();
    for &(key, value) in pairs {
        *counts.entry((key.bits(), value.bits())).or_default() += 1;
    }
    counts
}

/// `answer` is the two slices a check sorted, beside what entered the two slices, which the
/// message of
/// an assertion prints when one of the two questions is answered wrong.
struct Answer<'a, Key: Copy, Value: Copy> {
    keys_in: &'a [Key],
    values_in: &'a [Value],
    keys: &'a [Key],
    values: &'a [Value],
}

impl<Key: Element + Bits, Value: Element + Bits> Answer<'_, Key, Value> {
    /// `keys_are_wanted` asks the first question: the keys left behind are what the reference
    /// sort of `order` leaves.
    fn keys_are_wanted(&self, wanted: &[Key]) -> bool {
        self.keys.len() == wanted.len()
            && self
                .keys
                .iter()
                .zip(wanted)
                .all(|(&there, &here)| Key::same(there, here))
    }

    /// `pairs_are_the_ones_entered` asks the second: the multiset of pairs that left equals
    /// `entered`, the multiset that entered.
    fn pairs_are_the_ones_entered(&self, entered: &HashMap<(u64, u64), usize>) -> bool {
        counted(&pairs_of(self.keys, self.values)) == *entered
    }

    /// `tell` stops the run with the message that names the question `what` answered wrong.
    /// `wanted` is what the reference sort leaves of the keys that entered, and `entered` the
    /// multiset of the pairs that entered.
    fn tell(&self, wanted: &[Key], entered: &HashMap<(u64, u64), usize>, what: &str) {
        assert!(
            self.keys_are_wanted(wanted),
            "{what} does not sort the keys of {} pairs (seed {SEED:#X}):\n\
             keys in    {:?}\nkeys out   {:?}\nkeys wanted {wanted:?}",
            self.keys_in.len(),
            self.keys_in,
            self.keys,
        );
        assert!(
            self.pairs_are_the_ones_entered(entered),
            "{what} does not keep every value beside its own key over {} pairs \
             (seed {SEED:#X}):\nkeys in    {:?}\nvalues in  {:?}\nkeys out   {:?}\n\
             values out {:?}",
            self.keys_in.len(),
            self.keys_in,
            self.values_in,
            self.keys,
            self.values,
        );
    }
}

/// `check` sorts one pair of slices in `order` with [`sort_kv`], and with
/// [`sort_kv_unstable`] in the ascending direction, which owes an equal answer, and asks the
/// two questions of the two sorts. `wanted` is what the reference sort of `order` leaves of
/// `keys_in`.
fn check<Key>(keys_in: &[Key], values_in: &[Key::Value], wanted: &[Key], order: Order, what: &str)
where
    Key: PaddingKey + KvElement + Bits,
    Key::Value: Element + Bits,
{
    let entered = counted(&pairs_of(keys_in, values_in));
    let mut keys = keys_in.to_vec();
    let mut values = values_in.to_vec();
    sort_kv(&mut keys, &mut values, order);
    Answer {
        keys_in,
        values_in,
        keys: &keys,
        values: &values,
    }
    .tell(wanted, &entered, what);
    if order == Order::Ascending {
        let mut keys = keys_in.to_vec();
        let mut values = values_in.to_vec();
        sort_kv_unstable(&mut keys, &mut values);
        Answer {
            keys_in,
            values_in,
            keys: &keys,
            values: &values,
        }
        .tell(
            wanted,
            &entered,
            &what.replace("sort_kv", "sort_kv_unstable"),
        );
    }
}

/// `over_the_values_of` checks the pair of `keys_in` beside the values that name the places
/// the keys entered at, and `draws` times beside values drawn from the whole range of the value
/// type, which may hold one value at several places and the greatest of the values at any
/// place.
fn over_the_values_of<Key>(keys_in: &[Key], order: Order, kind: Kind, draws: usize, rng: &mut Rng)
where
    Key: PaddingKey + KvElement + Bits,
    Key::Value: Element + Bits + TryFrom<usize>,
{
    let length = keys_in.len();
    let wanted = expected(keys_in, wanted_order(order));
    // The pair as an argsort: the value of each place names the place, so an answer
    // that moved a value off the key of the value answers with one place twice, and an answer
    // that let a
    // filled pair in answers with a place no key entered at.
    let places_in = places::<Key::Value>(length);
    check(
        keys_in,
        &places_in,
        &wanted,
        order,
        &format!("sort_kv of the places, {}", kind.word()),
    );
    for _ in 0..draws {
        let values_in: Vec<Key::Value> = (0..length).map(|_| Key::Value::random(rng)).collect();
        check(
            keys_in,
            &values_in,
            &wanted,
            order,
            &format!("sort_kv of drawn values, {}", kind.word()),
        );
    }
}

/// `run` checks one pair of types in one order over every length, each length over every kind
/// of key, and each kind of key with the values of the pair holding the source places of the
/// keys and with values drawn from the whole range of the value type.
fn run<Key>(order: Order)
where
    Key: PaddingKey + KvElement + Bits,
    Key::Value: Element + Bits + TryFrom<usize>,
{
    let mut rng = Rng::new(SEED);
    for length in 0..=MAX_LENGTH {
        for &kind in &KINDS {
            let keys_in: Vec<Key> = keys_of(kind, length, order, &mut rng);
            over_the_values_of(&keys_in, order, kind, draws(length), &mut rng);
        }
    }
}

/// How many pairs of slices a check of the long lengths lays at one length. A long pair costs
/// more to sort and shows a lost pair sooner, so the longest lengths stand alone.
fn long_draws(length: usize) -> usize {
    match length {
        PAST_THE_FAMILY..=384 => 2,
        _ => 1,
    }
}

/// `run_long` checks one pair of types in one order over every count of pairs past the largest
/// size of the key-value family, which the split rounds of the long-list sort take, and over the
/// lengths past that check which a sort of the length's own still affords. The two questions
/// are
/// the questions of every shorter length: the keys come out as the reference sort leaves the
/// keys, and the
/// multiset of pairs that leaves is the multiset that entered.
fn run_long<Key>(order: Order)
where
    Key: PaddingKey + KvElement + Bits,
    Key::Value: Element + Bits + TryFrom<usize>,
{
    let mut rng = Rng::new(SEED);
    let lengths = (PAST_THE_FAMILY..=LONG_MAX_LENGTH).chain(LARGE_LENGTHS);
    for length in lengths {
        let kinds: &[Kind] = if length > LONG_MAX_LENGTH {
            &LONG_KINDS
        } else {
            &KINDS
        };
        for &kind in kinds {
            let keys_in: Vec<Key> = keys_of(kind, length, order, &mut rng);
            over_the_values_of(&keys_in, order, kind, long_draws(length), &mut rng);
        }
    }
}

/// `per_pair!` writes one test per pair of types, each running every length, every kind of key
/// and both orders over the `run` of the caller. The name of each test names the pair of types,
/// so a
/// failing test names the pair that failed.
macro_rules! per_pair {
    ($run:ident => $($test:ident, $key:ty, $value:ty;)*) => {$(
        #[test]
        fn $test() {
            for order in [Order::Ascending, Order::Descending] {
                $run::<$key>(order);
            }
        }
    )*};
}

per_pair! {
    run =>
    the_key_value_drop_in_sort_keeps_every_pair_of_u32_keys_and_u32_values, u32, u32;
    the_key_value_drop_in_sort_keeps_every_pair_of_i32_keys_and_u32_values, i32, u32;
    the_key_value_drop_in_sort_keeps_every_pair_of_f32_keys_and_u32_values, f32, u32;
    the_key_value_drop_in_sort_keeps_every_pair_of_u64_keys_and_u64_values, u64, u64;
    the_key_value_drop_in_sort_keeps_every_pair_of_i64_keys_and_u64_values, i64, u64;
    the_key_value_drop_in_sort_keeps_every_pair_of_f64_keys_and_u64_values, f64, u64;
}

// The counts of pairs above the largest size of the key-value family run the split rounds of
// the long-list sort, which owe an equal pair of answers: `run_long` asks the two answers of
// every length from
// 257 pairs to 1,100, and of the four lengths past 1,100.
per_pair! {
    run_long =>
    the_long_key_value_sort_keeps_every_pair_of_u32_keys_and_u32_values, u32, u32;
    the_long_key_value_sort_keeps_every_pair_of_i32_keys_and_u32_values, i32, u32;
    the_long_key_value_sort_keeps_every_pair_of_f32_keys_and_u32_values, f32, u32;
    the_long_key_value_sort_keeps_every_pair_of_u64_keys_and_u64_values, u64, u64;
    the_long_key_value_sort_keeps_every_pair_of_i64_keys_and_u64_values, i64, u64;
    the_long_key_value_sort_keeps_every_pair_of_f64_keys_and_u64_values, f64, u64;
}

// Two codes cover the counts of pairs that the largest listing of the key-value family reaches
// and the split rounds of the long-list sort reach: the masked listing of 256 pairs, and one
// split followed by the listings of the two parts that the split leaves. For the three pairs
// whose value is
// 64 bits wide the rounds sort the shorter counts of a window in less time and the longer
// counts in more, so each of the three pairs names the count that the window of the pair stops
// at. `docs/research-kv.md` holds
// the runs of both routes that put the three counts where the counts stand. The checks below
// pin
// the three counts, because a count moved by one pair hands a whole stretch of pairs to other
// code.

/// The largest count of pairs that a generated listing of the key-value family holds.
const LARGEST_LISTING: usize = PAST_THE_FAMILY - 1;
/// The largest count of pairs that a listing narrower than [`LARGEST_LISTING`] holds. A pair of
/// the count or a shorter count goes to the listing of the size that holds the pair, which does
/// less
/// work than the listing of 256 pairs does, so the two routes of a pair never meet there.
const LARGEST_NARROW_LISTING: usize = 128;

/// The largest count of pairs that the split rounds sort in less time than the listing of 256
/// pairs does, for `u64` keys beside `u64` values.
const U64_PAIR_WINDOW: usize = 232;
/// The count of the window for `i64` keys beside `u64` values.
const I64_PAIR_WINDOW: usize = 232;
/// The count of the window for `f64` keys beside `u64` values.
const F64_PAIR_WINDOW: usize = 232;

/// Every pair of the drop-in sort beside the window that the types of the pair name.
const WINDOWS: [(&str, usize); 6] = [
    ("u32 keys of u32 values", u32::ROUNDS_LARGEST),
    ("i32 keys of u32 values", i32::ROUNDS_LARGEST),
    ("f32 keys of u32 values", f32::ROUNDS_LARGEST),
    ("u64 keys of u64 values", U64_PAIR_WINDOW),
    ("i64 keys of u64 values", I64_PAIR_WINDOW),
    ("f64 keys of u64 values", F64_PAIR_WINDOW),
];

/// The window that the library gives each of the six pairs is the window of the measured times,
/// and the
/// three pairs with a 32-bit value still name none: over every count that the listing of 256
/// pairs covers, neither route leads the other by more than the noise of a pinned run.
#[test]
fn the_window_of_every_pair_of_types_is_the_count_the_two_routes_measured() {
    assert_eq!(
        [
            ("u32 keys of u32 values", u32::ROUNDS_LARGEST),
            ("i32 keys of u32 values", i32::ROUNDS_LARGEST),
            ("f32 keys of u32 values", f32::ROUNDS_LARGEST),
            ("u64 keys of u64 values", u64::ROUNDS_LARGEST),
            ("i64 keys of u64 values", i64::ROUNDS_LARGEST),
            ("f64 keys of u64 values", f64::ROUNDS_LARGEST),
        ],
        WINDOWS,
        "the library routes a pair to other code than the runs of docs/research-kv.md measured"
    );
}

/// A window reaches no count that the rounds cannot finish: the window starts above the largest
/// count that a
/// narrower listing holds, where the rounds split the pair once and every part has a listing of
/// the part's own, and the window stops at or before the largest count of the family. A pair
/// that names no
/// window names zero, which is past every count that the listing of 256 pairs is asked to sort.
#[test]
fn a_window_leaves_both_routes_a_count_of_pairs_to_sort() {
    for (pair, window) in WINDOWS {
        assert!(
            window == 0 || (LARGEST_NARROW_LISTING + 1..=LARGEST_LISTING).contains(&window),
            "{pair} hands its pairs to the split rounds from {} pairs to {window} pairs, which \
             is no window the two routes can share: the rounds need every part of a split within \
             the {LARGEST_LISTING} pairs the largest listing holds, and above \
             {LARGEST_NARROW_LISTING} pairs begins the stretch the listing of 256 pairs covers",
            LARGEST_NARROW_LISTING + 1,
        );
    }
}

/// A pair of one pair, and an empty pair, keep what the pair holds in both orders, and a sort
/// of the two would leave nothing to sort.
#[test]
fn a_pair_shorter_than_two_pairs_keeps_what_it_holds() {
    let mut rng = Rng::new(SEED);
    for order in [Order::Ascending, Order::Descending] {
        let single = u32::random(&mut rng);
        let mut keys = vec![single];
        let mut values = vec![u32::MAX];
        sort_kv(&mut keys, &mut values, order);
        assert!(
            keys == [single] && values == [u32::MAX],
            "sort_kv of one pair changed it (seed {SEED:#X}): {keys:?} {values:?}"
        );
        let mut keys: Vec<u32> = Vec::new();
        let mut values: Vec<u32> = Vec::new();
        sort_kv(&mut keys, &mut values, order);
        assert!(
            keys.is_empty() && values.is_empty(),
            "sort_kv wrote into an empty pair (seed {SEED:#X})"
        );
    }
}

/// `sort_kv` of two slices of a different count panics, because a value that stands beside no
/// key has nowhere to go, and a key with no value beside the key would take a value from
/// nowhere.
#[test]
#[should_panic(expected = "the two slices hold the same count of pairs")]
fn a_pair_whose_two_slices_differ_in_length_panics() {
    let mut keys = [1_u32, 2, 3];
    let mut values = [7_u32, 8];
    sort_kv(&mut keys, &mut values, Order::Ascending);
}

/// The descending answer of a pair is the ascending answer of the pair read backwards, pairs
/// included.
#[test]
fn the_descending_answer_of_a_pair_is_its_ascending_answer_reversed() {
    let mut rng = Rng::new(SEED);
    for length in [0, 1, 2, 3, 7, 16, 17, 64, 128, 256, 300] {
        let keys_in: Vec<u64> = (0..length).map(|_| u64::small(&mut rng)).collect();
        let values_in: Vec<u64> = places::<u64>(length)
            .into_iter()
            .map(|at| at ^ 0x5A5A_5A5A_5A5A_5A5A)
            .collect();
        let mut up_keys = keys_in.clone();
        let mut up_values = values_in.clone();
        sort_kv(&mut up_keys, &mut up_values, Order::Ascending);
        let mut down_keys = keys_in.clone();
        let mut down_values = values_in.clone();
        sort_kv(&mut down_keys, &mut down_values, Order::Descending);
        let mut reversed = pairs_of(&down_keys, &down_values);
        reversed.reverse();
        assert_eq!(
            counted(&pairs_of(&up_keys, &up_values)),
            counted(&reversed),
            "the descending answer of {length} pairs is not the ascending one reversed \
             (seed {SEED:#X})"
        );
    }
}

/// The value of each place of an argsort names the place that the key of the value entered at,
/// which is what
/// an argsort answers: the check reads every value back as a place and asks whether the key
/// that entered at the place is the key that the answer leaves at the place, once for each
/// place.
#[test]
fn the_values_of_a_pair_name_the_source_of_their_own_keys() {
    let mut rng = Rng::new(SEED);
    for order in [Order::Ascending, Order::Descending] {
        for length in [0, 1, 2, 7, 16, 17, 64, 100, 128, 200, 256, 300] {
            let keys_in: Vec<i64> = (0..length).map(|_| i64::small(&mut rng)).collect();
            let values_in = places::<u64>(length);
            let mut keys = keys_in.clone();
            let mut values = values_in.clone();
            sort_kv(&mut keys, &mut values, order);
            assert!(
                holds_the_pairs(&keys_in, &keys, &values, wanted_order(order)),
                "the values of a pair of {length} in the {order:?} order do not name the \
                 places their own keys entered at, once each (seed {SEED:#X}):\n\
                 keys in  {keys_in:?}\nkeys out {keys:?}\nvalues   {values:?}"
            );
        }
    }
}

// The guard behind each of the two slices: a slice ends at the last byte the OS committed, so
// a read beside the slice reaches a page that nothing committed, and a write beside the slice
// leaves a byte of
// the fill behind. The check of a read is that the check of the file finishes, which an assert
// cannot
// say for an access that should never have happened
// (`crates/sort-functions/sortnet-mlir/tests/kv_forms.rs`, which
// lays the pair against a guard in that way).

#[cfg(sortnet_asm_x86)]
mod edge_of_the_pair {
    use super::*;
    use sortnet_testkit::guard::{Edge, Pages};

    /// The byte that the fill leaves in every byte of the committed page that the slice does not
    /// own, and that no sort writes: a byte that a sort wrote stands out from the fill, and a
    /// byte of the fill answers for the pair.
    const FILL: u8 = 0xA5;

    /// The six key types of the key-value drop-in sort, listed once. Each `every_pair!` call
    /// applies one check of the module to the pair of each of the six key types.
    macro_rules! every_pair {
        ($check:ident $(, $argument:expr)*) => {
            $check::<u32>($($argument),*);
            $check::<i32>($($argument),*);
            $check::<f32>($($argument),*);
            $check::<u64>($($argument),*);
            $check::<i64>($($argument),*);
            $check::<f64>($($argument),*);
        };
    }

    /// `guarded` reserves one room for each of the two slices of `length` pairs of one pair of
    /// types, with a reserved page at `edge` of each room, and sorts a pair of every kind of
    /// keys of
    /// `kinds` in both orders there, each slice standing against the edge.
    fn guarded<Key>(length: usize, edge: Edge, kinds: &[Kind])
    where
        Key: PaddingKey + KvElement + Bits,
        Key::Value: Element + Bits,
    {
        let mut keys_guard = Pages::reserve_beside::<Key>(length, edge);
        let mut values_guard = Pages::reserve_beside::<Key::Value>(length, edge);
        for order in [Order::Ascending, Order::Descending] {
            for &kind in kinds {
                sort_in_rooms::<Key>(
                    &mut keys_guard,
                    &mut values_guard,
                    edge,
                    length,
                    order,
                    kind,
                );
            }
        }
    }

    /// `sort_in_rooms` places the `length` pairs of one pair of types so that `edge` of each of
    /// the two slices stands against the reserved page of the room of the slice, sorts the pair,
    /// and
    /// asks the two questions of the answer beside the single question of the fill: no byte
    /// outside the slice holds anything but the byte that the fill left in the byte.
    fn sort_in_rooms<Key>(
        keys_guard: &mut Pages,
        values_guard: &mut Pages,
        edge: Edge,
        length: usize,
        order: Order,
        kind: Kind,
    ) where
        Key: PaddingKey + KvElement + Bits,
        Key::Value: Element + Bits,
    {
        let mut rng = Rng::new(SEED);
        let keys_in: Vec<Key> = keys_of(kind, length, order, &mut rng);
        let values_in: Vec<Key::Value> =
            (0..length).map(|_| Key::Value::random(&mut rng)).collect();
        keys_guard.fill(FILL);
        values_guard.fill(FILL);
        // Each slice of the pair stands against the reserved page of the guard of the slice, so
        // the slice has no committed byte at the edge where the slice is laid. The fill is read
        // one byte at a time,
        // so a byte that the sort wrote beside the count of the slice stands out whatever width
        // the type of the
        // slice has.
        let keys = keys_guard.slice_at::<Key>(length, edge);
        let values = values_guard.slice_at::<Key::Value>(length, edge);
        keys.copy_from_slice(&keys_in);
        values.copy_from_slice(&values_in);
        sort_kv(keys, values, order);
        Answer {
            keys_in: &keys_in,
            values_in: &values_in,
            keys,
            values,
        }
        .tell(
            &expected(&keys_in, wanted_order(order)),
            &counted(&pairs_of(&keys_in, &values_in)),
            &format!(
                "the key-value drop-in sort of a pair ending at the last committed byte, {}",
                kind.word()
            ),
        );
        let keys_at = keys.as_ptr().addr();
        let values_at = values.as_ptr().addr();
        let keys_written = keys_at..keys_at + length * std::mem::size_of::<Key>();
        let values_written = values_at..values_at + length * std::mem::size_of::<Key::Value>();
        let outside = [
            keys_guard.untouched_outside::<u8>(std::slice::from_ref(&keys_written), FILL),
            values_guard.untouched_outside::<u8>(std::slice::from_ref(&values_written), FILL),
        ];
        assert!(
            outside.iter().all(Option::is_none),
            "the key-value drop-in sort wrote where its caller owns no place ({length} pairs \
             of {}, {kind:?}): the keys at byte {:?} of their page, the values at byte {:?} of \
             theirs",
            std::any::type_name::<Key>(),
            outside[0],
            outside[1],
        );
    }

    /// Every length from 0 to 256 pairs, of every pair of types the drop-in sort takes, in both
    /// orders, over the kind of keys that fills the pair with the limit key and the kind that
    /// scatters the keys across the range. No read and no write reaches a byte beside the two
    /// slices, so the run
    /// finishes and every key still comes out in the order that the reference sort leaves the
    /// key.
    #[test]
    fn no_sort_of_the_key_value_drop_in_reaches_a_byte_beside_the_pair() {
        for length in 0..=GUARDED_MAX_LENGTH {
            every_pair!(
                guarded,
                length,
                Edge::End,
                &[Kind::AllAtTheLimit, Kind::LimitHereAndThere]
            );
        }
    }

    /// The counts of pairs that the split rounds of the long-list sort take, each count so that
    /// both of the two slices end at the last committed byte of the guard of the slice. No read
    /// and no
    /// write of a round, and no read and no write of the listing that finishes the part of the
    /// round,
    /// reaches a byte beside either slice, so the run finishes and every key still comes out in
    /// the order that the reference sort leaves the key.
    #[test]
    fn no_long_key_value_sort_reaches_a_byte_beside_either_slice() {
        for length in GUARDED_LONG_LENGTHS {
            every_pair!(
                guarded,
                length,
                Edge::End,
                &[Kind::AllAtTheLimit, Kind::LimitHereAndThere, Kind::AllEqual]
            );
        }
    }

    /// The counts of pairs that a check of the two routes of a pair stands at: the largest count
    /// that the
    /// listing of 128 pairs still holds and the first count past the count, which the listing
    /// of 256
    /// pairs takes; the two counts beside the count that a pair hands back from the split rounds
    /// to
    /// the listing; and the first count that the rounds take alone, past the largest listing.
    fn counts_of_the_routes(window: usize) -> Vec<usize> {
        let mut counts = vec![
            LARGEST_NARROW_LISTING,
            LARGEST_NARROW_LISTING + 1,
            window - 1,
            window,
            window + 1,
            PAST_THE_FAMILY - 1,
            PAST_THE_FAMILY,
        ];
        counts.sort_unstable();
        counts.dedup();
        counts
    }

    /// The three pairs whose value is 64 bits wide hand a window of counts to the split rounds
    /// of the long-list sort and leave the rest of the counts that the listing of 256 pairs
    /// covers to the listing. Every count on either side of the two handovers is therefore
    /// checked as carefully as the lengths of the library: with the kind of keys that
    /// fills the pair with the key that sorts last and the kind that scatters the keys, in both
    /// orders, and with each of the two slices laid against a reserved page at the end of the
    /// slice and at
    /// the start of the slice. A window one pair wider or narrower changes which of the two
    /// codes
    /// answers for
    /// a count, and neither code may reach a byte beside a pair or lose a pair.
    #[test]
    fn the_pair_at_the_count_where_a_route_changes_keeps_every_pair_and_stays_inside_its_own() {
        at_the_counts_of_the_routes::<u64>();
        at_the_counts_of_the_routes::<i64>();
        at_the_counts_of_the_routes::<f64>();
    }

    /// `at_the_counts_of_the_routes` runs the check of the two routes over one pair of types:
    /// every count of [`counts_of_the_routes`] of the window of the pair, against both edges.
    fn at_the_counts_of_the_routes<Key>()
    where
        Key: PaddingKey + KvElement + Bits,
        Key::Value: Element + Bits,
    {
        for edge in [Edge::End, Edge::Start] {
            for count in counts_of_the_routes(Key::ROUNDS_LARGEST) {
                guarded::<Key>(count, edge, &[Kind::AllAtTheLimit, Kind::LimitHereAndThere]);
            }
        }
    }

    /// The counts of pairs that the split rounds take, of the three pairs whose key is 32 or 64
    /// bits wide, in both orders, with the keys all the key that the answer ends at but for
    /// the key that sorts first of the keys at the back of the pair, and with the keys all one
    /// key
    /// drawn from the whole range: the rounds stop on the part of copies of one key and do
    /// not stop on the part that holds the other key, so every pair still comes out in the order
    /// that the reference sort leaves the pair. Each of the two slices stands against a reserved
    /// page at
    /// the edge where the slice is laid, so a read of a part that walked past the end of the
    /// part
    /// would change
    /// a byte of the fill or fault on the page.
    #[test]
    fn the_rounds_of_a_pair_stop_on_a_part_of_one_key_and_nowhere_else() {
        let mut counts = GUARDED_LONG_LENGTHS.to_vec();
        counts.extend(counts_of_the_routes(u64::ROUNDS_LARGEST));
        counts.extend(counts_of_the_routes(i64::ROUNDS_LARGEST));
        counts.extend(counts_of_the_routes(f64::ROUNDS_LARGEST));
        counts.sort_unstable();
        counts.dedup();
        for edge in [Edge::End, Edge::Start] {
            for &count in counts.iter() {
                every_pair!(
                    guarded,
                    count,
                    edge,
                    &[Kind::OneKeyBesideCopies, Kind::AllEqual]
                );
            }
        }
    }
}
