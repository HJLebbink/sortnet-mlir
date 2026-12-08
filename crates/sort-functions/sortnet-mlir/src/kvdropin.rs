//! The key-value drop-in sort of design decision D21: [`sort_kv`] and
//! [`sort_kv_unstable`] take a slice of keys and the slice of values that stand
//! beside them, and sort the two together so that every key keeps the value that
//! entered beside it. A caller of them needs to know neither the generated sizes
//! nor the 64-byte alignment of design decision D6.
//!
//! A call of 2 pairs runs one compare-exchange over the two slices, which writes both
//! places of the compare. A longer call goes
//! to the generated masked key-value sort of the smallest generated size that holds
//! its pairs, when the processor has AVX-512. That sort reads and writes exactly the
//! pairs of the caller under a mask of their own count, so neither slice needs a copy
//! into an aligned array, and no place beside them is read or written (design decision
//! D4). A call above the largest size of that family goes to the split rounds of the
//! long-list sort, which move a value under the same mask, and to the same place, as its
//! own key; a part of at most 256 pairs goes back to the masked listing above, which
//! keeps every pair. A call on a processor without AVX-512 goes to Rust's sort of the
//! pairs, which the crate builds into a temporary vector.
//!
//! A masked listing does the same work whatever the count of pairs it is masked to, while the
//! split rounds cost what the pairs they split cost. A count just above the largest size a
//! narrower listing holds is therefore one the rounds sort more cheaply, because they hand every
//! part they leave to the listing of the size that holds it. Where that spans the counts of a pair
//! of types, [`KvElement::ROUNDS_LARGEST`] names the largest of them, measured one constant per
//! pair, and the rounds are asked for before the listing of 256 pairs.
//!
//! The masked read fills every lane behind the count with the key that sorts last
//! in the requested order, beside the greatest value of the value type (design
//! decision D21). A pair of the caller at that key holds every bit such a lane
//! holds, so the listing cannot tell the two apart and may leave the pair with the
//! value such a lane holds. [`keep_the_pairs`] is the step that answers for it: the
//! contract of the drop-in sort keeps every pair whatever its key, where the
//! contract of the listing alone does not.

#[cfg(sortnet_asm_x86)]
use sortnet_mlir_avx512::Avx512;

use crate::dropin::Order;
#[cfg(sortnet_asm_x86)]
use crate::dropin::avx512;

/// `sort_kv_unstable` sorts `keys` in place in ascending order and moves the value
/// of `values` that entered beside each of them. It returns what sorting the
/// `(key, value)` pairs with `sort_unstable_by_key` returns for the integers, and
/// what it returns for a compare of `total_cmp` for the floats (design decision D3).
///
/// # Panics
///
/// When the two slices hold a different count of pairs.
pub fn sort_kv_unstable<Key: KvElement>(keys: &mut [Key], values: &mut [Key::Value]) {
    sort_kv(keys, values, Order::Ascending);
}

/// `sort_kv` sorts `keys` in place in `order` and moves the value of `values` that
/// entered beside each of them. A descending result is the ascending one reversed.
///
/// # Panics
///
/// When the two slices hold a different count of pairs.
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
        // The ordered read and the rounds are asked for first: inside the window of a pair the
        // listing of 256 pairs is the route the rounds beat, so the listing must not be given
        // the pair first. Both are asked only above the largest count a narrower listing holds,
        // which is where they can answer at all; a shorter call reaches the listing without a
        // call of its own.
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

/// `compare_exchange` puts the two pairs of a call in order: the pair whose key sorts first in
/// `order` goes to place 0, beside the value that entered beside it, and the other pair to
/// place 1. It reads both places and writes both of them whatever the two keys say, so no
/// answer of the compare steers a read or a write. The answer picks an index into the two
/// pairs of a copy. A select between the two float keys took 2.4 times as long on random
/// keys, and an index does not. It reads and writes nothing beside the pairs
/// and allocates nothing. No lane stands in for a pair, so a pair at the key that sorts last
/// keeps its own value without [`keep_the_pairs`].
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
/// beside it. `cpu` proves that this processor runs that listing, and the read of the
/// keys below reaches the instructions of the same token.
///
/// The masked read fills every lane behind the count with that key beside the
/// greatest value of the value type, so a lane it filled holds every bit of a pair
/// of the caller at that key (design decision D21). The listing sorts the keys of all
/// of them alike, and the pairs at the key that sorts last end up behind every other
/// pair, in the last places of what the listing writes back. Those places hold a
/// pair of the caller or a lane the read filled, and nothing else tells the two
/// apart. The loop below keeps the values that entered beside those keys, in the
/// order the pair holds them, in the array `scratch` returns, which the dispatcher
/// of a size gives room for every pair its listing sorts. Writing them back over
/// the last places moves no key, because a key there already sorts last, and leaves
/// the pairs at that key the values that entered beside one of them. The sort is
/// unstable, so the pairs of equal keys may part in any order.
///
/// A pair of the caller at that key is rare: of the four billion keys of a `u32`,
/// one is it. The keys are therefore read for it first, and where none of them
/// holds it, the listing alone sorted the pair and nothing was saved.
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
/// the instruction that compares two integers of one width at once. The compare
/// reads a whole register of keys where one remains, under a mask of its own count,
/// so it reaches no byte behind the pair, as the masked read of the listing does
/// not.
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

    /// The keys of a `u32`, an `i32` or an `f32`, and the lanes of one register of
    /// them. The keys of a `u64`, an `i64` or an `f64` take half of it.
    const LANES_32: usize = 16;
    const LANES_64: usize = 8;

    /// `any_key_holds` returns whether any key of `keys` holds the bits of `last`,
    /// which the keys of their own width carry. Two keys hold the same bits only when
    /// the order the generated listing compares them with calls them equal, which the
    /// integer key of design decision D3 gives a float type as well, so the answer says
    /// whether a pair of the caller could be mistaken for a lane the masked read
    /// filled. `token` is the proof that this processor runs the compare, which is why
    /// the door above the instruction needs no `unsafe` block.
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
        // The two widths compare the bits of their keys with one instruction each, and
        // walk the keys the same way: whole registers first, then one masked read.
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

/// `KvElement` is the key type of [`sort_kv`] and [`sort_kv_unstable`], with the type of
/// the value beside each of its keys. The trait is sealed, so a program cannot add a pair
/// to the list `cargo xtask gen` writes.
pub trait KvElement: Copy + private::Sealed {
    /// `Value` is the type of the value that stands beside a key.
    type Value: Copy;

    /// `ROUNDS_LARGEST` is the largest count of pairs of this pair of types that the split rounds
    /// of the long-list sort sort faster than the masked generated listing that holds them. Zero
    /// names a pair whose listing is the route at every count of the family, which is the case
    /// [`sort_kv`] measures (`qsort`, `kv_dispatch::SECOND_LARGEST_KV_GENERATED`).
    #[doc(hidden)]
    const ROUNDS_LARGEST: usize;

    /// `ordered_by` returns the order of `a` and `b` as the generated key-value sorts
    /// compare them, which is the order of `total_cmp` for a float key (design decision
    /// D3). Two values of a float type are one key only when their bits are equal, so
    /// `0.0` and `-0.0` hold separate places, and so does every NaN payload.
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

    /// `sort_generated` sorts the pairs with the generated masked key-value listing of the
    /// size that holds them, and returns whether it sorted them. `keys` has at least two
    /// places.
    #[cfg(sortnet_asm_x86)]
    #[doc(hidden)]
    fn sort_generated(
        cpu: Avx512,
        keys: &mut [Self],
        values: &mut [Self::Value],
        order: Order,
    ) -> bool;

    /// `sort_long_pairs` sorts the two slices with the split rounds of the long-list sort
    /// and the generated key-value listings of its parts, and returns whether it sorted
    /// them. `window` is the largest count of pairs the rounds take for this pair of types,
    /// which [`sort_kv`] gives them as [`Self::ROUNDS_LARGEST`]: they answer either for that
    /// window of pairs above [`Self::sort_generated`]'s second largest size, or for every count
    /// above the largest size of the key-value family, which that listing declines. The key type
    /// is one a compress instruction reaches, which every key type of this list is.
    #[cfg(sortnet_asm_x86)]
    #[doc(hidden)]
    fn sort_long_pairs(
        cpu: Avx512,
        keys: &mut [Self],
        values: &mut [Self::Value],
        order: Order,
        window: usize,
    ) -> bool;

    /// `sort_ordered_pairs` sorts the two slices with the guard of the `ordered` module,
    /// which reads the keys once and returns whether they already read in `order` or in
    /// the opposite order, moving every value with the key that entered beside it. It
    /// answers that it did not when a generated key-value listing holds the pairs, and
    /// when the keys stand in neither order, which leaves the split rounds to take them.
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

/// `sort_pairs` sorts the two slices by their keys with Rust's own unstable sort, moving
/// every value exactly as the key beside it moves. The pairs live in a vector of their own
/// while the sort runs, which is what design decision D21 asks of a pair the generated code
/// does not reach: above its largest size, and on a processor without AVX-512.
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

/// `KV_U64_U64_ROUNDS_LARGEST` is the largest count of `u64`/`u64` pairs that the split rounds of
/// the long-list sort sort faster than the masked listing of 256 pairs that holds them. Of the six
/// pairs of the key-value drop-in sort, the three whose value is of the width of its key and 64
/// bits wide are the only ones for which that listing is the slower route, because a listing of
/// one size does the work of its size whatever the count of pairs of the caller, while the rounds
/// cost what the pairs they split cost. The `u32`-valued pairs keep the listing at every count of
/// the family: there the split rounds are no more than 5 % cheaper, and a route change would trade
/// one answer for another of the same time. Measured on the Xeon w5-2455X, one process pinned to
/// one logical processor, the fastest of three runs of 31 timed blocks of rows drawn as
/// `crates/tools/sortnet-bench/src/kv.rs` draws them (`crates/tools/sortnet-bench/src/bin/kvwindow.rs`).
const KV_U64_U64_ROUNDS_LARGEST: usize = 232;

/// `KV_I64_U64_ROUNDS_LARGEST` is the window of the `i64`/`u64` pair, measured the way
/// [`KV_U64_U64_ROUNDS_LARGEST`] was.
const KV_I64_U64_ROUNDS_LARGEST: usize = 232;

/// `KV_F64_U64_ROUNDS_LARGEST` is the window of the `f64`/`u64` pair, measured the way
/// [`KV_U64_U64_ROUNDS_LARGEST`] was.
const KV_F64_U64_ROUNDS_LARGEST: usize = 232;

/// `kv_rounds_largest!` gives the window of one pair of types: the largest count of pairs that
/// the split rounds of the long-list sort sort faster than the masked listing of 256 pairs. A pair
/// that is not named has no window, because its listing is the cheaper route at every count of the
/// family. The value of a pair of this library is of the width of its key, so the key names the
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

/// `sort_kv_pairs!` writes the [`KvElement`] impl of one pair of types: the dispatcher of
/// its generated sizes, the compare that orders its keys, and the two keys that sort last.
/// `cargo xtask gen` writes the call below into `generated/rust/kv_dispatch_stub.rs`, one
/// line per pair of the key-value drop-in sort, each beside that dispatcher, so a pair
/// cannot join the library here and be missing from the dispatchers there (design decision
/// D21).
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

/// The dispatcher that `cargo xtask gen` writes, which holds the generated sizes of the
/// key-value family: one function per pair of types picks, for every count of pairs, the
/// smallest generated size that holds them, and one per pair and size sorts the two slices
/// with the masked form of that size's generated key-value function. The masked form of a
/// size is the method of the AVX-512 token that sorts a pair of slices, which only the
/// processor of that feature set runs. The split rounds of the long-list sort finish a part
/// of pairs through this dispatcher too, because it is what keeps every pair (`qsort`).
#[cfg(sortnet_asm_x86)]
pub(crate) mod kv_dispatch {
    include!(concat!(env!("OUT_DIR"), "/kv_dispatch.rs"));
}
