//! The key-value drop-in sort of design decision D21 sorts a pair of slices and keeps every
//! pair: the keys come out as Rust's sort leaves the keys, and every key stands beside the value
//! that entered beside the key, whatever the key holds.
//!
//! The checks take every pair of types, both orders, every length from 0 to 1,100 and four
//! lengths above. Past the 256 pairs of the largest generated size of the key-value family the
//! split rounds of the long-list sort take the pair
//! (`crates/sort-functions/sortnet-mlir/src/qsort.rs`). On a processor without AVX-512 the
//! lengths go to the sorts of the `pairs` module or to Rust's sort of the pairs.
//!
//! Two questions decide a pass. The keys answer the first: the keys equal what the reference
//! sort of the order leaves, which gives the floats the order of `total_cmp` (design decision
//! D3). The pairs answer the second: the multiset of `(key, value)` pairs that leaves equals the
//! multiset that entered, counted by the bits of both. A masked read fills a lane behind the
//! count with the key that sorts last beside the greatest value, so some inputs hold such pairs
//! at many places.
//!
//! Each of the two slices also stands against both edges of a room of committed pages, as in
//! `crates/sort-functions/sortnet-mlir/tests/dropin.rs`.

use sortnet_mlir::{KvElement, KvKey, Order, sort_kv_unstable, sort_kv_unstable_with_order};
use sortnet_testkit::carried::places;
use sortnet_testkit::guard::{Edge, Pages};
use sortnet_testkit::key::{KeyDomain, PaddingKey};
use sortnet_testkit::timing::SEED;
use sortnet_testkit::{Element, Rng, agree, drawn, expected, misleading_shapes, shapes};

/// The longest length of the check of every length.
const LONGEST: usize = 1_100;
/// The lengths past [`LONGEST`] that the check still sorts.
const LARGE_LENGTHS: [usize; 4] = [2_048, 4_096, 8_192, 65_536];

/// `assert_kept` asks the two questions of the module of one answer. `entered` holds the keys
/// and the values that entered.
fn assert_kept<Key: KeyDomain, Value: Element + Ord>(
    what: &str,
    entered: (&[Key], &[Value]),
    order: Order,
    (keys, values): (&[Key], &[Value]),
) {
    // `KeyDomain::key` gives two values of a type one integer only when the bits are equal.
    let counted = |keys: &[Key], values: &[Value]| {
        let pairs = keys.iter().map(|key| key.key()).zip(values.iter().copied());
        let mut pairs: Vec<(Key::Key, Value)> = pairs.collect();
        pairs.sort_unstable();
        pairs
    };
    let sorted = agree(keys, &expected(entered.0, order));
    assert!(
        sorted && counted(keys, values) == counted(entered.0, entered.1),
        "{} pairs, {what}, {order:?}, keys sorted {sorted} (seed {SEED:#X}):\n\
         entered {entered:?}\nkeys    {keys:?}\nvalues  {values:?}",
        keys.len(),
    );
}

/// `check` sorts one pair of slices in both orders at both edges of `rooms`, and with
/// [`sort_kv_unstable`] in memory of the caller, and asks the two questions of every answer. No
/// byte beside the slices may change.
fn check<Key, Value>(
    what: &str,
    keys: &[Key],
    values: &[Value],
    rooms: &mut [(Edge, [Pages; 2]); 2],
) where
    Key: KeyDomain + KvElement<Value>,
    Value: Element + Ord,
{
    const FILL: u8 = 0xA5;
    let entered = (keys, values);
    for (edge, [key_pages, value_pages]) in rooms {
        for order in [Order::Ascending, Order::Descending] {
            key_pages.fill(FILL);
            value_pages.fill(FILL);
            let (key_pages, value_pages) = (&mut *key_pages, &mut *value_pages);
            let keys = key_pages.slice_at::<Key>(keys.len(), *edge);
            let values = value_pages.slice_at::<Value>(keys.len(), *edge);
            keys.copy_from_slice(entered.0);
            values.copy_from_slice(entered.1);
            sort_kv_unstable_with_order(keys, values, order);
            assert_kept(what, entered, order, (keys, values));
            let written = [
                keys.as_ptr_range().start.addr()..keys.as_ptr_range().end.addr(),
                values.as_ptr_range().start.addr()..values.as_ptr_range().end.addr(),
            ];
            let count = keys.len();
            let beside =
                [key_pages, value_pages].map(|pages| pages.untouched_outside(&written, FILL));
            assert_eq!(
                beside, [None; 2],
                "a byte beside {count} pairs changed, {what}, {order:?}"
            );
        }
    }
    let (mut keys, mut values) = (keys.to_vec(), values.to_vec());
    sort_kv_unstable(&mut keys, &mut values);
    assert_kept(what, entered, Order::Ascending, (&keys, &values));
}

/// `run` checks one pair of types over every length and every shape of the keys, beside the
/// values that name the places the keys entered at, and beside values of which half are the
/// greatest value. The shapes that mislead a sort stand at every length up to 300, which holds
/// every count of the key-value family, and at every seventh length above.
fn run<Key, Value>()
where
    Key: KeyDomain + PaddingKey + KvElement<Value>,
    Value: Element + Ord + TryFrom<usize>,
{
    let mut rng = Rng::new(SEED);
    let greatest = expected(&Value::edges(), Order::Descending)[0];
    for length in (0..=LONGEST).chain(LARGE_LENGTHS) {
        let mut inputs = shapes::<Key>(&mut rng, length);
        if length <= 300 || length.is_multiple_of(7) {
            inputs.extend(misleading_shapes(&mut rng, length));
        }
        let mut rooms = [Edge::End, Edge::Start].map(|edge| {
            let keys = Pages::reserve_beside::<Key>(length, edge);
            (edge, [keys, Pages::reserve_beside::<Value>(length, edge)])
        });
        let places = places::<Value>(length);
        for (shape, keys) in inputs {
            check(&format!("{shape} keys, places"), &keys, &places, &mut rooms);
            let mut values = drawn(&mut rng, length, Value::random);
            for value in values
                .iter_mut()
                .filter(|_| rng.next_u64().is_multiple_of(2))
            {
                *value = greatest;
            }
            check(&format!("{shape} keys, values"), &keys, &values, &mut rooms);
        }
    }
}

/// `every_pair!` writes one test per pair of types, so a failing test names the two types. Each
/// module holds one key type, and each test of the module one type of the values.
macro_rules! every_pair {
    ($($key:ident)*) => {$(
        mod $key {
            every_pair! { $key; u32 i32 u64 i64 usize isize }
        }
    )*};
    ($key:ident; $($value:ident)*) => {$(
        #[test]
        fn $value() {
            super::run::<$key, $value>();
        }
    )*};
}
every_pair! { u32 i32 f32 u64 i64 f64 usize isize }

/// A program that compiles with one version of the crate compiles with every later version
/// that adds a value type (design decision D21). Rust gives a number without a type the value
/// type of a single impl, and `i32` where a key type has more than one integer value type. So
/// every key type has more than one, and the values below are `i32` in every version.
#[test]
fn values_without_a_type_are_i32() {
    macro_rules! check {
        ($($keys:expr),*) => {$(
            let mut values = [30, 10, 20];
            sort_kv_unstable(&mut $keys, &mut values);
            assert_eq!(values, [10, 20, 30]);
            assert_eq!(std::any::type_name_of_val(&values), "[i32; 3]");
        )*};
    }
    check!(
        [3_u32, 1, 2],
        [3_f32, 1.0, 2.0],
        [3_u64, 1, 2],
        [3_usize, 1, 2],
        [3.0, 1.0, 2.0]
    );
}

/// A generic function names the pair of types, and needs no other bound.
#[test]
fn a_generic_function_sorts_every_pair_of_types() {
    fn sorted<Key: KvElement<Value>, Value>(
        mut keys: Vec<Key>,
        mut values: Vec<Value>,
    ) -> Vec<Value> {
        sort_kv_unstable_with_order(&mut keys, &mut values, Order::Descending);
        values
    }
    assert_eq!(
        sorted(vec![1.5_f32, -2.0, 7.0], vec![0_u32, 1, 2]),
        [2, 0, 1]
    );
    assert_eq!(sorted(vec![5_i64, 9, -1], vec![-5_i64, -9, 1]), [-9, -5, 1]);
}

/// The window of a pair of types is the largest count of pairs that the split rounds sort in
/// less time than the listing of 256 pairs does. A window starts above 128 pairs, the largest
/// count of a narrower listing. `docs/research-kv.md` holds the runs of both routes, and a pair
/// with a 32-bit key has no window. A count moved by one pair hands a whole stretch of pairs to
/// other code, so the counts are pinned here.
#[test]
fn the_window_of_every_pair_of_types_is_the_count_the_two_routes_measured() {
    let of_32_bits = [
        u32::ROUNDS_LARGEST,
        i32::ROUNDS_LARGEST,
        f32::ROUNDS_LARGEST,
    ];
    let of_64_bits = [
        u64::ROUNDS_LARGEST,
        i64::ROUNDS_LARGEST,
        f64::ROUNDS_LARGEST,
    ];
    assert_eq!((of_32_bits, of_64_bits), ([0; 3], [232; 3]));
}

/// `sort_kv_unstable_with_order` of two slices of a different count panics, because a value that stands beside no
/// key has nowhere to go, and a key with no value beside the key would take a value from
/// nowhere.
#[test]
#[should_panic(expected = "the two slices hold the same count of pairs")]
fn a_pair_whose_two_slices_differ_in_length_panics() {
    sort_kv_unstable_with_order(&mut [1_u32, 2, 3], &mut [7_u32, 8], Order::Ascending);
}
