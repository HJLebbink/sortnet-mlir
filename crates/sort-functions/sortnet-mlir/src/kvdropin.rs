//! The key-value drop-in sort of design decision D21: [`sort_kv`] and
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
//! AVX-512 goes to Rust's sort of the pairs, which the crate builds into a temporary
//! vector.
//!
//! A masked listing does the work of the size of the listing whatever the count of
//! pairs the mask holds, while the split rounds cost what the split pairs cost. A
//! count just above the largest size a narrower listing holds is therefore a count
//! the rounds sort more cheaply, because the rounds hand every leftover part to the
//! listing of the size that holds the part. Where that spans the counts of one pair
//! of types, [`KvElement::ROUNDS_LARGEST`] names the largest such count, measured
//! one constant per pair, and [`sort_kv`] asks the rounds before the listing of 256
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
use sortnet_mlir_avx512::Avx512;

use crate::dropin::Order;
#[cfg(sortnet_asm_x86)]
use crate::dropin::avx512;

/// `sort_kv_unstable` sorts `keys` in place in ascending order and moves the value
/// of `values` that entered beside each key. The result equals what sorting the
/// `(key, value)` pairs with `sort_unstable_by_key` returns for the integers, and
/// what sorting the pairs with a compare of `total_cmp` returns for the floats
/// (design decision D3).
///
/// # Panics
///
/// The function panics when the two slices hold a different count of pairs.
pub fn sort_kv_unstable<Key: KvElement>(keys: &mut [Key], values: &mut [Key::Value]) {
    sort_kv(keys, values, Order::Ascending);
}

/// `sort_kv` sorts `keys` in place in `order` and moves the value of `values` that
/// entered beside each key. A descending result is the ascending result reversed.
///
/// # Panics
///
/// The function panics when the two slices hold a different count of pairs.
pub fn sort_kv<Key: KvElement>(keys: &mut [Key], values: &mut [Key::Value], order: Order) {
    assert_eq!(
        keys.len(),
        values.len(),
        "a value stands beside its own key, so the two slices hold the same count of pairs"
    );
    if keys.len() < 2 {
        return;
    }
    if keys.len() == 2 {
        compare_exchange(keys, values, order);
        return;
    }
    #[cfg(sortnet_asm_x86)]
    if let Some(cpu) = avx512() {
        // The ordered read and the rounds are asked for first. Inside the window of a
        // pair the listing of 256 pairs is the route the rounds beat, so the listing
        // must not get the pair first. Both are asked only above the largest count a
        // narrower listing holds, which is where the ordered read and the rounds can
        // answer at all; a shorter call reaches the listing without a call of the
        // ordered read or the rounds.
        if keys.len() > kv_dispatch::SECOND_LARGEST_KV_GENERATED
            && (Key::sort_ordered_pairs(cpu, keys, values, order)
                || Key::sort_long_pairs(cpu, keys, values, order, Key::ROUNDS_LARGEST))
        {
            return;
        }
        if Key::sort_generated(cpu, keys, values, order) {
            return;
        }
    }
    Key::sort_reference(keys, values, order);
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
fn compare_exchange<Key: KvElement>(keys: &mut [Key], values: &mut [Key::Value], order: Order) {
    let stands = match order {
        Order::Ascending => Key::ordered_by(&keys[0], &keys[1]).is_le(),
        Order::Descending => Key::ordered_by(&keys[0], &keys[1]).is_ge(),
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
    Key: KvElement<Value = Value>,
    Value: Copy,
    Scratch: FnOnce() -> [Value; ROOM],
    Listing: FnOnce(&mut [Key], &mut [Value]),
{
    let last = Key::last_key(order);
    let holds = keyscan::any_key_holds(cpu, keys, &last);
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

/// The compare of the keys against the key that sorts last, in the AVX-512 form of
/// the instruction that compares two integers of one width at once. The compare reads
/// a whole register of keys where fewer keys remain than the register holds, under a
/// mask of the count read, so the compare reaches no byte behind the pair, as the
/// masked read of the listing does not.
#[cfg(sortnet_asm_x86)]
#[allow(
    unsafe_code,
    reason = "the compare is an AVX-512 instruction, as the listings are"
)]
mod keyscan {
    use sortnet_mlir_avx512::Avx512;
    use std::arch::x86_64::{
        __m512i, __mmask8, __mmask16, _mm512_cmpeq_epi32_mask, _mm512_cmpeq_epi64_mask,
        _mm512_loadu_si512, _mm512_maskz_loadu_epi32, _mm512_maskz_loadu_epi64, _mm512_set1_epi32,
        _mm512_set1_epi64,
    };

    use crate::kvdropin::KvElement;

    /// The lane count of one register for the keys of a `u32`, an `i32` or an `f32`.
    /// The keys of a `u64`, an `i64` or an `f64` take half the lane count.
    const LANES_32: usize = 16;
    const LANES_64: usize = 8;

    /// `any_key_holds` returns whether any key of `keys` holds the bits of `last`,
    /// which the keys of the width of the key type carry. Two keys hold equal bits only
    /// when the order that the generated listing compares the keys with calls the keys
    /// equal, which the integer key of design decision D3 gives a float type as well, so
    /// the answer says whether a pair of the caller could be mistaken for a lane the
    /// masked read filled. `token` is the proof that the processor runs the compare,
    /// which is why the door above the instruction needs no `unsafe` block.
    pub(super) fn any_key_holds<Key: KvElement>(token: Avx512, keys: &[Key], last: &Key) -> bool {
        // SAFETY: `token` proves that the processor runs AVX-512F, and `Key` is one of
        // the six key types of the pair list, so four or eight bytes of plain data.
        unsafe { scan(token, keys, last) }
    }

    /// # Safety
    ///
    /// `token` proves that the processor runs AVX-512F, and `Key` is one of the six
    /// key types of the pair list, so four or eight bytes of plain data.
    #[target_feature(enable = "avx512f")]
    unsafe fn scan<Key: KvElement>(token: Avx512, keys: &[Key], last: &Key) -> bool {
        let _ = token;
        let at = keys.as_ptr().cast::<u8>();
        let count = keys.len();
        // The two widths compare the bits of the keys with one instruction each, and
        // both widths walk the keys in one order: whole registers first, then one
        // masked read.
        macro_rules! scan_width {
            ($lanes:expr, $bytes:literal, $int:ty, $mask:ty, $set1:path, $equal:path, $load:path) => {
                // SAFETY: the token of the caller proves the instructions, and every
                // read below stays inside the keys of the slice.
                unsafe {
                    let needle = $set1(std::ptr::read_unaligned(
                        std::ptr::from_ref(last).cast::<$int>(),
                    ));
                    let mut done = 0;
                    while done + $lanes <= count {
                        let block = _mm512_loadu_si512(at.add(done * $bytes).cast::<__m512i>());
                        if $equal(block, needle) != 0 {
                            return true;
                        }
                        done += $lanes;
                    }
                    let left = count - done;
                    if left != 0 {
                        let mask = ((1u32 << left) - 1) as $mask;
                        let block = $load(mask, at.add(done * $bytes).cast::<$int>());
                        return $equal(block, needle) & mask != 0;
                    }
                    false
                }
            };
        }
        if std::mem::size_of::<Key>() == 4 {
            scan_width!(
                LANES_32,
                4,
                i32,
                __mmask16,
                _mm512_set1_epi32,
                _mm512_cmpeq_epi32_mask,
                _mm512_maskz_loadu_epi32
            )
        } else {
            scan_width!(
                LANES_64,
                8,
                i64,
                __mmask8,
                _mm512_set1_epi64,
                _mm512_cmpeq_epi64_mask,
                _mm512_maskz_loadu_epi64
            )
        }
    }
}

/// `KvElement` is the key type of [`sort_kv`] and [`sort_kv_unstable`], with the type
/// of the value beside each key of the key type. The trait is sealed, so a program
/// cannot add a pair to the list `cargo xtask gen` writes.
pub trait KvElement: Copy + private::Sealed {
    /// `Value` is the type of the value that stands beside a key.
    type Value: Copy;

    /// `ROUNDS_LARGEST` is the largest count of pairs of the pair of types that the
    /// split rounds of the long-list sort sort faster than the masked generated listing
    /// that holds the pairs. Zero names a pair of types whose listing is the route at
    /// every count of the family, which is the case [`sort_kv`] measures (`qsort`,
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

    /// `last_key` returns the key that sorts last in `order`: the key a masked read puts
    /// into every lane behind the count of pairs (design decision D21).
    #[doc(hidden)]
    fn last_key(order: Order) -> Self;

    /// `sort_reference` sorts the two slices the way Rust's sort of `(key, value)` pairs
    /// does, with the result reversed for a descending order.
    #[doc(hidden)]
    fn sort_reference(keys: &mut [Self], values: &mut [Self::Value], order: Order);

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
    /// for the pair of types, which [`sort_kv`] passes as [`Self::ROUNDS_LARGEST`]: the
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

    /// `sort_ordered_pairs` sorts the two slices with the guard of the `ordered`
    /// module, which reads the keys once and reports whether the keys already read in
    /// `order` or in the opposite order, moving every value with the key that entered
    /// beside the value. The guard declines when a generated key-value listing holds
    /// the pairs, and when the keys stand in neither order, which leaves the split
    /// rounds to take the pairs.
    #[cfg(sortnet_asm_x86)]
    #[doc(hidden)]
    fn sort_ordered_pairs(
        cpu: Avx512,
        keys: &mut [Self],
        values: &mut [Self::Value],
        order: Order,
    ) -> bool;
}

mod private {
    /// `Sealed` keeps [`super::KvElement`] to the pairs that the generated key-value sorts
    /// cover.
    pub trait Sealed {}
}

/// `sort_pairs` sorts the two slices by the keys of the slices with Rust's own
/// unstable sort, moving every value exactly as the key beside the value moves. The
/// pairs live in a vector of the pairs while the sort runs, which is what design
/// decision D21 asks of a pair the generated code does not reach: above the largest
/// size of the generated code, and on a processor without AVX-512.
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

/// `KV_U64_U64_ROUNDS_LARGEST` is the largest count of `u64`/`u64` pairs that the split
/// rounds of the long-list sort sort faster than the masked listing of 256 pairs that
/// holds the pairs. Of the six pairs of the key-value drop-in sort, the three pairs
/// whose value is of the width of the key of the pair and 64 bits wide are the only
/// pairs for which the listing is the slower route. One listing of one size does the
/// work of the size of the listing whatever the count of pairs of the caller, while the
/// rounds cost what the split pairs cost. The `u32`-valued pairs keep the listing at
/// every count of the family: there the split rounds are no more than 5 % cheaper, and
/// a route change would trade one answer for another of equal time. Measured on the
/// Intel Xeon w5-2455X, one process pinned to one logical processor, the fastest of
/// three runs of 31 timed blocks of rows drawn as
/// `crates/tools/sortnet-bench/src/kv.rs` draws the rows
/// (`crates/tools/sortnet-bench/src/bin/kvwindow.rs`).
const KV_U64_U64_ROUNDS_LARGEST: usize = 232;

/// `KV_I64_U64_ROUNDS_LARGEST` is the window of the `i64`/`u64` pair, measured as
/// [`KV_U64_U64_ROUNDS_LARGEST`] is measured.
const KV_I64_U64_ROUNDS_LARGEST: usize = 232;

/// `KV_F64_U64_ROUNDS_LARGEST` is the window of the `f64`/`u64` pair, measured as
/// [`KV_U64_U64_ROUNDS_LARGEST`] is measured.
const KV_F64_U64_ROUNDS_LARGEST: usize = 232;

/// `kv_rounds_largest!` gives the window of one pair of types: the largest count of
/// pairs that the split rounds of the long-list sort sort faster than the masked
/// listing of 256 pairs. A pair of types that is not named has no window, because the
/// listing of the pair is the cheaper route at every count of the family. The value of
/// a pair of the library is of the width of the key of the pair, so the key names the
/// pair.
macro_rules! kv_rounds_largest {
    (u64) => {
        KV_U64_U64_ROUNDS_LARGEST
    };
    (i64) => {
        KV_I64_U64_ROUNDS_LARGEST
    };
    (f64) => {
        KV_F64_U64_ROUNDS_LARGEST
    };
    ($other:tt) => {
        0
    };
}

/// `sort_kv_pairs!` writes the [`KvElement`] impl of one pair of types: the dispatcher
/// of the generated sizes of the pair, the compare that orders the keys of the pair,
/// and the two keys that sort last. `cargo xtask gen` writes the call below into
/// `generated/rust/kv_dispatch_stub.rs`, one line per pair of the key-value drop-in
/// sort, each beside that dispatcher, so a pair cannot join the library here and be
/// missing from the dispatchers there (design decision D21).
macro_rules! sort_kv_pairs {
    ($($key:tt, $value:tt => $dispatch:ident, $compare:expr, $asc:expr, $desc:expr),* $(,)?) => {$(
        impl KvElement for $key {
            type Value = $value;

            const ROUNDS_LARGEST: usize = kv_rounds_largest!($key);

            fn ordered_by(a: &Self, b: &Self) -> std::cmp::Ordering {
                let compare: fn(&Self, &Self) -> std::cmp::Ordering = $compare;
                compare(a, b)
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

            #[cfg(sortnet_asm_x86)]
            fn sort_ordered_pairs(
                cpu: Avx512,
                keys: &mut [Self],
                values: &mut [Self::Value],
                order: Order,
            ) -> bool {
                crate::ordered::sort_pairs(cpu, keys, values, order)
            }
        }

        impl private::Sealed for $key {}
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
