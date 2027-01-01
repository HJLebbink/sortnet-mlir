//! The key-value drop-in sort of design decision D21: [`sort_kv_unstable_with_order`] and
//! [`sort_kv_unstable`] take a slice of keys and the slice of values that stand
//! beside the keys, and sort the two slices together so that every key keeps the
//! value that entered beside the key. A caller of the two functions needs to know
//! neither the generated sizes nor the 64-byte alignment of design decision D6.
//!
//! A call of 2 pairs runs one compare-exchange over the two slices, which writes
//! both places of the compare. A longer call goes to the generated masked key-value
//! sort of the smallest generated size that holds the pairs, when the processor has
//! AVX-512. The masked listing reads and writes exactly the pairs of the caller
//! under a mask of the count of the caller, so neither slice needs a copy into an
//! aligned array, and no place beside the pairs is read or written (design decision
//! D4). A call above the largest size of that family goes to the split rounds of the
//! long-list sort, which move a value under the mask of the caller and into the
//! place that the key of the value takes. A part of at most 256 pairs goes back to
//! the masked listing above, which keeps every pair. A call on a processor without
//! AVX-512 goes to the generated key-value sorts of AVX2, SSE4.2, SVE2 or NEON,
//! and the `split` module divides a longer call into
//! parts for the generated sorts. The `pairs` module holds the counts of pairs of the
//! route. Every other call goes to Rust's sort of the pairs, which the crate copies into
//! a temporary vector.
//!
//! A masked listing does the work of the size of the listing whatever the count of
//! pairs the mask holds, while the split rounds cost what the split pairs cost. A
//! count just above the largest size a narrower listing holds is therefore a count
//! the rounds sort more cheaply, because the rounds hand every leftover part to the
//! listing of the size that holds the part. Where that spans the counts of one pair
//! of types, [`KvKey::ROUNDS_LARGEST`] names the largest such count, measured
//! one constant per pair, and [`sort_kv_unstable_with_order`] asks the rounds before the listing of 256
//! pairs.
//!
//! The masked read fills every lane behind the count with the key that sorts last
//! in the requested order, beside the greatest value of the value type (design
//! decision D21). A pair of the caller at that key holds every bit such a lane
//! holds, so the listing cannot tell the pair apart from the lane and may leave the
//! pair with the value such a lane holds. [`keep_the_pairs`] is the step that answers
//! for the pair: the contract of the drop-in sort keeps every pair whatever the key
//! of the pair, where the contract of the listing alone does not.

#[cfg(sortnet_asm_x86)]
use crate::Avx512;

use crate::dropin::Order;
#[cfg(sortnet_asm_x86)]
use crate::dropin::avx512;
use crate::raw::view::{Bits, SignedWord, Word, as_words, view};

/// `sort_kv_unstable` sorts `keys` in place in ascending order, and moves the value of `values`
/// that entered beside each key with the key.
///
/// The keys come back as [`sort_unstable`] returns the keys, so float keys follow the order of
/// `total_cmp`. The sort is unstable: pairs with equal keys can come back in any order. Values of
/// the width of the keys sort in the least time.
///
/// # Panics
///
/// The function panics when the two slices differ in length.
///
/// # Examples
///
/// ```
/// let mut prices = [2.5f32, -1.0, 7.0];
/// let mut ids = [10u64, 11, 12];
/// sortnet_mlir::sort_kv_unstable(&mut prices, &mut ids);
/// assert_eq!(prices, [-1.0, 2.5, 7.0]);
/// assert_eq!(ids, [11, 10, 12]);
/// ```
///
/// [`sort_unstable`]: crate::sort_unstable
pub fn sort_kv_unstable<Key: KvElement<Value>, Value>(keys: &mut [Key], values: &mut [Value]) {
    sort_kv_unstable_with_order(keys, values, Order::Ascending);
}

/// `sort_kv_unstable_with_order` is [`sort_kv_unstable`] with the order as an argument.
///
/// # Panics
///
/// The function panics when the two slices differ in length.
///
/// # Examples
///
/// ```
/// use sortnet_mlir::{Order, sort_kv_unstable_with_order};
///
/// let mut keys = [3u64, 1, 4, 2];
/// let mut values = [30u64, 10, 40, 20];
/// sort_kv_unstable_with_order(&mut keys, &mut values, Order::Descending);
/// assert_eq!(keys, [4, 3, 2, 1]);
/// assert_eq!(values, [40, 30, 20, 10]);
/// ```
pub fn sort_kv_unstable_with_order<Key: KvElement<Value>, Value>(
    keys: &mut [Key],
    values: &mut [Value],
    order: Order,
) {
    Key::sort_pairs_of(keys, values, order);
}

/// `KvElement` names the pairs of types that [`sort_kv_unstable`] and
/// [`sort_kv_unstable_with_order`] sort: a key type implements `KvElement<Value>` for each type
/// `Value` of the values beside the keys.
///
/// The keys are `u32`, `i32`, `f32`, `u64`, `i64`, `f64`, `usize` or `isize`. Every key type takes
/// `u32`, `i32`, `u64`, `i64`, `usize` and `isize` values. A later version can add a pair of types,
/// and every program that compiles with one version still compiles then. The trait is sealed, so a
/// program cannot add a pair.
///
/// # Examples
///
/// ```
/// use sortnet_mlir::{KvElement, sort_kv_unstable};
///
/// /// Returns the positions of the keys in ascending order of the keys, and sorts the keys.
/// fn argsort<Key: KvElement<usize>>(keys: &mut [Key]) -> Vec<usize> {
///     let mut positions: Vec<usize> = (0..keys.len()).collect();
///     sort_kv_unstable(keys, &mut positions);
///     positions
/// }
///
/// assert_eq!(argsort(&mut [30i32, 10, 20]), [1, 2, 0]);
/// ```
#[diagnostic::on_unimplemented(
    message = "the key-value sorts take no `{Value}` values beside `{Self}` keys",
    note = "a key is a `u32`, `i32`, `f32`, `u64`, `i64`, `f64`, `usize` or `isize`, and a value is a `u32`, `i32`, `u64`, `i64`, `usize` or `isize`"
)]
pub trait KvElement<Value>: Copy + private::SortsPairs<Value> {}

/// `room!` declares `$room`, a slice of `$count` values of the type `$ty`. A short slice stands on
/// the stack, in an array that is not much longer, because the array is filled with zeros first.
macro_rules! room {
    ($room:ident, $ty:ty, $count:expr) => {
        let (mut short, mut middle, mut long, mut heap);
        let $room: &mut [$ty] = match $count {
            0..=8 => {
                short = [<$ty>::default(); 8];
                &mut short[..$count]
            }
            9..=32 => {
                middle = [<$ty>::default(); 32];
                &mut middle[..$count]
            }
            33..=256 => {
                long = [<$ty>::default(); 256];
                &mut long[..$count]
            }
            _ => {
                heap = vec![<$ty>::default(); $count];
                &mut heap
            }
        };
    };
}

/// `sort_any` is [`sort_kv_unstable_with_order`] for a key type of the generated key-value sorts
/// and any integer type of the values. A generated sort moves a value of the width of the key, and
/// never compares a value. So values of that width run the generated sort directly, and
/// [`sort_mixed`] sorts the values of the other width.
#[inline]
fn sort_any<Key, Value>(keys: &mut [Key], values: &mut [Value], order: Order)
where
    Key: KvKey<Value: Bits>,
    Value: Bits,
{
    match view(values) {
        Some(values) => sort_all(keys, values, order),
        None => sort_mixed(keys, values, order),
    }
}

/// `sort_mixed` sorts keys beside values of another width than the keys have. Narrow values take
/// the width of the keys while the sort runs. Beside wide values, the sort moves the places of the
/// pairs, and each value then moves to the place that the key of the value took.
fn sort_mixed<Key, Value>(keys: &mut [Key], values: &mut [Value], order: Order)
where
    Key: KvKey<Value: Bits>,
    Value: Bits,
{
    assert_pairs(keys.len(), values.len());
    let count = keys.len();
    if count < 2 {
        return;
    }
    if count == 2 {
        compare_exchange(keys, values, order);
        return;
    }
    if size_of::<Value>() < size_of::<Key::Value>() {
        room!(wide, Key::Value, count);
        for (wide, value) in wide.iter_mut().zip(&*values) {
            *wide = Bits::narrow(value.widen());
        }
        sort_all(keys, wide, order);
        for (value, wide) in values.iter_mut().zip(&*wide) {
            *value = Bits::narrow(wide.widen());
        }
        return;
    }
    if u32::try_from(count).is_err() {
        // A place above the range of `u32` has no room beside a key of 32 bits.
        sort_pairs(keys, values, order, Key::ordered_by);
        return;
    }
    room!(places, Key::Value, count);
    for (at, place) in places.iter_mut().enumerate() {
        *place = Bits::narrow(at as u64);
    }
    sort_all(keys, places, order);
    room!(entered, Value, count);
    entered.copy_from_slice(values);
    for (value, place) in values.iter_mut().zip(&*places) {
        *value = entered[place.widen() as usize];
    }
}

/// `sort_all` is [`sort_kv_unstable_with_order`] for a pair of types of the generated key-value
/// sorts.
#[inline]
fn sort_all<Key: KvKey>(keys: &mut [Key], values: &mut [Key::Value], order: Order) {
    assert_pairs(keys.len(), values.len());
    if keys.len() < 2 {
        return;
    }
    if keys.len() == 2 {
        compare_exchange(keys, values, order);
        return;
    }
    #[cfg(sortnet_padded)]
    if Key::sort_few_pairs(keys, values, order) {
        return;
    }
    Key::sort_many_pairs(keys, values, order);
}

/// `assert_pairs` stops a call whose two slices hold a different count of values.
#[inline]
fn assert_pairs(keys: usize, values: usize) {
    assert_eq!(
        keys, values,
        "a value stands beside its own key, so the two slices hold the same count of pairs"
    );
}

/// `compare_exchange` puts the two pairs of a call in order: the pair whose key sorts
/// first in `order` goes to place 0, beside the value that entered beside that key,
/// and the other pair goes to place 1. The step reads both places and writes both
/// places whatever the two keys say, so no answer of the compare steers a read or a
/// write. The answer picks an index into the two pairs of a copy. A select between the
/// two float keys took 2.4 times as long on random keys, and an index does not. The
/// step reads and writes nothing beside the pairs and allocates nothing. No lane
/// stands in for a pair, so a pair at the key that sorts last keeps the value that
/// entered beside that pair without [`keep_the_pairs`].
fn compare_exchange<Key: KvKey, Value: Copy>(keys: &mut [Key], values: &mut [Value], order: Order) {
    let stands = if cfg!(sortnet_asm_x86) {
        match order {
            Order::Ascending => Key::ordered_by(&keys[0], &keys[1]).is_le(),
            Order::Descending => Key::ordered_by(&keys[0], &keys[1]).is_ge(),
        }
    } else {
        Key::stands_before(&keys[0], &keys[1], order)
    };
    let (key_pair, value_pair) = ([keys[0], keys[1]], [values[0], values[1]]);
    let first = usize::from(!stands);
    keys[0] = key_pair[first];
    keys[1] = key_pair[first ^ 1];
    values[0] = value_pair[first];
    values[1] = value_pair[first ^ 1];
}

/// `keep_the_pairs` sorts the pairs with the masked generated listing in `listing`
/// and gives back to every pair at the key that sorts last the value that entered
/// beside that key. `cpu` proves that the processor runs that listing, and the read of
/// the keys below reaches the instructions of that token.
///
/// The masked read fills every lane behind the count with that key beside the
/// greatest value of the value type, so a filled lane holds every bit of a pair of
/// the caller at that key (design decision D21). The listing sorts every key alike,
/// and the pairs at the key that sorts last end up behind every other pair, in the
/// last places of what the listing writes back. A last place holds a pair of the
/// caller or a lane the read filled, and nothing else tells the pair apart from the
/// lane. The loop below keeps the values that entered beside the last keys, in the
/// order the pair holds the values, in the array `scratch` returns. The dispatcher of
/// a size gives room in the array for every pair that the listing of the size sorts.
/// Writing the kept values back over the last places moves no key, because a key
/// there already sorts last, and leaves the pairs at that key the values that entered
/// beside a pair of the caller. The sort is unstable, so the pairs of equal keys may
/// part in any order.
///
/// A pair of the caller at that key is rare: of the four billion keys of a `u32`,
/// one key is the key that sorts last. The step therefore reads the keys for that key
/// first, and where no key holds the key, the listing alone sorted the pair and
/// nothing was saved.
#[cfg(sortnet_asm_x86)]
pub(crate) fn keep_the_pairs<Key, Value, const ROOM: usize, Scratch, Listing>(
    cpu: Avx512,
    keys: &mut [Key],
    values: &mut [Value],
    order: Order,
    scratch: Scratch,
    listing: Listing,
) where
    Key: KvKey<Value = Value>,
    Value: Copy,
    Scratch: FnOnce() -> [Value; ROOM],
    Listing: FnOnce(&mut [Key], &mut [Value]),
{
    let last = Key::last_key(order);
    let holds = crate::raw::avx512::any_key_holds(cpu, keys, &last);
    if !holds {
        listing(keys, values);
        return;
    }
    let mut saved = scratch();
    let mut kept = 0;
    for (at, key) in keys.iter().enumerate() {
        if Key::ordered_by(key, &last).is_eq() {
            saved[kept] = values[at];
            kept += 1;
        }
    }
    listing(keys, values);
    let first = values.len() - kept;
    values[first..].copy_from_slice(&saved[..kept]);
}

/// `KvKey` is a key type of the generated key-value sorts, with the unsigned integer type of
/// the value beside each key. The trait holds the routes of a sort of the pair of types, and the
/// list of the pairs comes from `cargo xtask gen`. The tests and the benchmark programs of the
/// repository read the trait. A package keeps the trait private, and no code of a package for Arm
/// reads the window and the last key.
#[cfg_attr(sortnet_packaged, allow(dead_code, unreachable_pub))]
pub trait KvKey: KvElement<<Self as KvKey>::Value> {
    /// `Value` is the type of the value that stands beside a key.
    type Value: Copy;

    /// `ROUNDS_LARGEST` is the largest count of pairs of the pair of types that the
    /// split rounds of the long-list sort sort faster than the masked generated listing
    /// that holds the pairs. Zero names a pair of types whose listing is the route at
    /// every count of the family, which is the case [`sort_kv_unstable_with_order`] measures (`qsort`,
    /// `kv_dispatch::SECOND_LARGEST_KV_GENERATED`).
    #[doc(hidden)]
    const ROUNDS_LARGEST: usize;

    /// `ordered_by` returns the order of `a` and `b` as the generated key-value sorts
    /// compare the two values, which is the order of `total_cmp` for a float key
    /// (design decision D3). Two values of a float type are one key only when the bits
    /// of the two values are equal, so `0.0` and `-0.0` hold separate places, and so
    /// does every NaN payload.
    #[doc(hidden)]
    fn ordered_by(a: &Self, b: &Self) -> std::cmp::Ordering;

    /// `stands_before` returns whether the pair whose key is `a` stands before the pair
    /// whose key is `b` in `order`. The answer joins the compare of the two keys and the
    /// requested order into one bool, so a compare-exchange selects with the bool without
    /// materializing a separate `Ordering`. Every impl answers from the typed compare
    /// of the pair, inline.
    #[doc(hidden)]
    fn stands_before(a: &Self, b: &Self, order: Order) -> bool;

    /// `last_key` returns the key that sorts last in `order`: the key a masked read puts
    /// into every lane behind the count of pairs (design decision D21).
    #[doc(hidden)]
    fn last_key(order: Order) -> Self;

    /// `sort_reference` sorts the two slices the way Rust's sort of `(key, value)` pairs
    /// does, with the result reversed for a descending order.
    #[doc(hidden)]
    fn sort_reference(keys: &mut [Self], values: &mut [Self::Value], order: Order);

    /// `sort_padded_pairs` sorts the two slices with the generated key-value sorts of a CPU
    /// feature set without a masked move and returns whether a generated sort ran: SVE2 or
    /// NEON on Arm, AVX2 or SSE4.2 on x86-64.
    #[cfg(sortnet_padded)]
    #[doc(hidden)]
    fn sort_padded_pairs(keys: &mut [Self], values: &mut [Self::Value], order: Order) -> bool;

    /// `sort_generated` sorts the pairs with the generated masked key-value listing of
    /// the size that holds the pairs, and returns whether the listing sorted the pairs.
    /// `keys` has at least two places.
    #[cfg(sortnet_asm_x86)]
    #[doc(hidden)]
    fn sort_generated(
        cpu: Avx512,
        keys: &mut [Self],
        values: &mut [Self::Value],
        order: Order,
    ) -> bool;

    /// `sort_long_pairs` sorts the two slices with the split rounds of the long-list
    /// sort and the generated key-value listings of the parts, and returns whether the
    /// rounds sorted the pairs. `window` is the largest count of pairs the rounds take
    /// for the pair of types, which [`sort_kv_unstable_with_order`] passes as [`Self::ROUNDS_LARGEST`]: the
    /// rounds answer either for the window of pairs above the second largest size of
    /// [`Self::sort_generated`], or for every count above the largest size of the
    /// key-value family, which the listing declines. The key type is a type a compress
    /// instruction reaches, which every key type of the list is.
    #[cfg(sortnet_asm_x86)]
    #[doc(hidden)]
    fn sort_long_pairs(
        cpu: Avx512,
        keys: &mut [Self],
        values: &mut [Self::Value],
        order: Order,
        window: usize,
    ) -> bool;

    /// `sort_few_pairs` sorts from 3 to 8 pairs in registers and returns whether the function sorted
    /// the pairs (the `short` module). With AVX-512, a masked listing sorts 8 pairs in less time.
    #[cfg(sortnet_padded)]
    #[doc(hidden)]
    fn sort_few_pairs(keys: &mut [Self], values: &mut [Self::Value], order: Order) -> bool;

    /// `sort_many_pairs` sorts more than 8 pairs: with the functions of the best CPU feature
    /// set that the processor has, or with Rust's sort.
    #[doc(hidden)]
    fn sort_many_pairs(keys: &mut [Self], values: &mut [Self::Value], order: Order);
}

mod private {
    /// `SortsPairs` keeps [`super::KvElement`] to the pairs of types that the crate sorts.
    pub trait SortsPairs<Value>: Sized {
        /// `sort_pairs_of` is [`super::sort_kv_unstable_with_order`] for one pair of types.
        fn sort_pairs_of(keys: &mut [Self], values: &mut [Value], order: super::Order);
    }
}

/// `sort_pairs` sorts the two slices by the keys of the slices with Rust's own
/// unstable sort, moving every value exactly as the key beside the value moves. The
/// pairs live in a vector of the pairs while the sort runs, which is what design
/// decision D21 asks of the pairs that the generated code does not sort.
fn sort_pairs<Key, Value, Compare>(
    keys: &mut [Key],
    values: &mut [Value],
    order: Order,
    mut compare: Compare,
) where
    Key: Copy,
    Value: Copy,
    Compare: FnMut(&Key, &Key) -> std::cmp::Ordering,
{
    let mut pairs: Vec<(Key, Value)> = keys.iter().copied().zip(values.iter().copied()).collect();
    pairs.sort_unstable_by(|a, b| compare(&a.0, &b.0));
    if let Order::Descending = order {
        pairs.reverse();
    }
    for (at, (key, value)) in pairs.into_iter().enumerate() {
        keys[at] = key;
        values[at] = value;
    }
}

/// `ROUNDS_LARGEST_64` is the largest count of pairs with a 64-bit key that the split
/// rounds of the long-list sort sort faster than the masked listing of 256 pairs that
/// holds the pairs. One listing of one size does the
/// work of the size of the listing whatever the count of pairs of the caller, while the
/// rounds cost what the split pairs cost. The pairs with a 32-bit key keep the listing at
/// every count of the family: there the split rounds are no more than 5 % cheaper, and
/// a route change would trade one answer for another of equal time. Measured on the
/// Intel Xeon w5-2455X for the keys `u64`, `i64` and `f64`, one process pinned to one
/// logical processor, the fastest of three runs of 31 timed blocks of rows drawn as
/// `crates/tools/sortnet-bench/src/kv.rs` draws the rows
/// (`crates/tools/sortnet-bench/src/bin/kvwindow.rs`).
#[cfg_attr(sortnet_packaged, allow(dead_code))]
const ROUNDS_LARGEST_64: usize = 232;

/// `every_value!` writes the [`KvElement`] impls of one key type, one for each type of the values.
/// `$keys` is the function that returns the keys as keys of a generated key-value sort.
macro_rules! every_value {
    ($key:ty, $keys:expr) => {
        every_value! { $key, $keys; u32 i32 u64 i64 usize isize }
    };
    ($key:ty, $keys:expr; $($value:ty)*) => {$(
        impl KvElement<$value> for $key {}
        impl private::SortsPairs<$value> for $key {
            #[inline]
            fn sort_pairs_of(keys: &mut [Self], values: &mut [$value], order: Order) {
                sort_any($keys(keys), values, order);
            }
        }
    )*};
}
every_value! { usize, as_words::<usize, Word> }
every_value! { isize, as_words::<isize, SignedWord> }

/// `sort_kv_pairs!` writes the [`KvKey`] impl of one pair of types, and the [`KvElement`]
/// impls of the key type. The [`KvKey`] impl holds the dispatcher of the generated sizes of
/// the pair, the compare that orders the keys of the pair, and the two keys that sort last.
/// `cargo xtask gen` writes the call below into `generated/rust/kv_dispatch_stub.rs`, one line per pair of
/// the key-value drop-in sort, each beside that dispatcher, so a pair cannot join the library
/// here and be missing from the dispatchers there (design decision D21).
macro_rules! sort_kv_pairs {
    ($($key:tt, $value:tt => $dispatch:ident, $compare:expr, $asc:expr, $desc:expr),* $(,)?) => {$(
        impl KvKey for $key {
            type Value = $value;

            const ROUNDS_LARGEST: usize = if size_of::<$key>() == 8 {
                ROUNDS_LARGEST_64
            } else {
                0
            };

            fn ordered_by(a: &Self, b: &Self) -> std::cmp::Ordering {
                let compare: fn(&Self, &Self) -> std::cmp::Ordering = $compare;
                compare(a, b)
            }

            #[inline(always)]
            fn stands_before(a: &Self, b: &Self, order: Order) -> bool {
                match order {
                    Order::Ascending => ($compare)(a, b).is_le(),
                    Order::Descending => ($compare)(a, b).is_ge(),
                }
            }

            fn last_key(order: Order) -> Self {
                match order {
                    Order::Ascending => $asc,
                    Order::Descending => $desc,
                }
            }

            fn sort_reference(keys: &mut [Self], values: &mut [Self::Value], order: Order) {
                sort_pairs(keys, values, order, $compare);
            }

            #[cfg(sortnet_padded)]
            fn sort_padded_pairs(
                keys: &mut [Self],
                values: &mut [Self::Value],
                order: Order,
            ) -> bool {
                crate::pairs::sort_kv(keys, values, order)
            }

            #[cfg(sortnet_asm_x86)]
            fn sort_generated(
                cpu: Avx512,
                keys: &mut [Self],
                values: &mut [Self::Value],
                order: Order,
            ) -> bool {
                kv_dispatch::$dispatch(cpu, keys, values, order)
            }

            #[cfg(sortnet_asm_x86)]
            fn sort_long_pairs(
                cpu: Avx512,
                keys: &mut [Self],
                values: &mut [Self::Value],
                order: Order,
                window: usize,
            ) -> bool {
                crate::qsort::sort_pairs(cpu, keys, values, order, window)
            }

            #[cfg(sortnet_padded)]
            #[inline(always)]
            fn sort_few_pairs(keys: &mut [Self], values: &mut [Self::Value], order: Order) -> bool {
                #[cfg(sortnet_asm_x86)]
                if keys.len() == crate::short::LONGEST
                    && let Some(cpu) = avx512()
                {
                    return Self::sort_generated(cpu, keys, values, order);
                }
                crate::short::sort_few(keys, values, order)
            }

            #[inline(never)]
            fn sort_many_pairs(keys: &mut [Self], values: &mut [Self::Value], order: Order) {
                #[cfg(sortnet_asm_x86)]
                if let Some(cpu) = avx512() {
                    if crate::order::settle(cpu, keys, values, order) {
                        return;
                    }
                    // The rounds are asked first where the rounds can beat a listing: inside
                    // the window of a pair, and on two different keys.
                    if keys.len() > crate::qsort::LISTED
                        && Self::sort_long_pairs(cpu, keys, values, order, Self::ROUNDS_LARGEST)
                    {
                        return;
                    }
                    if Self::sort_generated(cpu, keys, values, order) {
                        return;
                    }
                }
                #[cfg(sortnet_padded)]
                if Self::sort_padded_pairs(keys, values, order) {
                    return;
                }
                Self::sort_reference(keys, values, order);
            }
        }

        every_value! { $key, std::convert::identity }
    )*};
}

include!(concat!(env!("OUT_DIR"), "/kv_dispatch_stub.rs"));

/// The dispatcher that `cargo xtask gen` writes holds the generated sizes of the
/// key-value family: one function per pair of types picks, for every count of pairs,
/// the smallest generated size that holds the pairs, and one function per pair and
/// size sorts the two slices with the masked form of the generated key-value function
/// of that size. The masked form of a size is the method of the AVX-512 token that
/// sorts a pair of slices, which only the processor of that feature set runs. The
/// split rounds of the long-list sort finish a part of pairs through the dispatcher
/// too, because the dispatcher is what keeps every pair (`qsort`).
#[cfg(sortnet_asm_x86)]
pub(crate) mod kv_dispatch {
    include!(concat!(env!("OUT_DIR"), "/kv_dispatch.rs"));
}
