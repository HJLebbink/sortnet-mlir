//! The ordered guard of the drop-in sort of design decision D21: a long slice often
//! already reads in the order its caller asked for, or in the opposite order, and one
//! pass over it says which. The pass compares every value with the one after it, so a
//! slice that needs no such compare left to right is sorted by the guard where it
//! stands, and a slice that needs it right to left is sorted by one reversal of the
//! slice. Any other slice goes to the sort the caller would have reached for anyway,
//! and the guard leaves it after the first register it has read.
//!
//! The pass reads one register of values and a second register moved forward by one
//! value, so both registers hold whole values of the slice and no byte beside the slice
//! is read (design decision D4). It reads every value of the slice once and writes
//! nothing, which is less than one round of the split rounds costs, and it is the only
//! pass a slice that arrives in order needs.
//!
//! The float types are read on the keys of design decision D3, the same keys the split
//! rounds compare, so the guard asks the same question about two neighbors as the sort
//! it stands in front of.

#![allow(unsafe_code, reason = "the guard reads the slice with AVX-512 loads")]

use std::arch::x86_64::*;

use sortnet_mlir_avx512::Avx512;

use crate::dropin::{LARGEST_GENERATED, Order};
use crate::kvdropin::kv_dispatch::LARGEST_KV_GENERATED;
use crate::qsort::{map, map64};

/// `Arrangement` is how the values of a slice stand against the order its caller asked
/// for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Arrangement {
    /// They read in that order already.
    Ordered,
    /// They read in the opposite order, so one reversal of the slice is the whole sort.
    Reversed,
    /// Neither order holds, so only a sort orders them.
    Neither,
}

/// `Ordered` is the element type of the guard: the type whose values one pass over the
/// slice reads. Only the ten types of the drop-in sort have a pass, and
/// [`SortElement`](crate::dropin::SortElement) is sealed, so a program cannot add one.
pub(crate) trait Ordered: Copy {
    /// `walk` reads `values` once and returns how they stand against `order`. The slice
    /// holds more values than one register of the type holds, and `token` proves that
    /// the processor runs the AVX-512 instructions of the walk.
    fn walk(token: Avx512, values: &[Self], order: Order) -> Arrangement;
}

/// `verdict` returns how the two counts of broken pairs stand against `order`. A count
/// holds the places where a value sorted above, or below, the value after it. The
/// direction the caller asked for wins over the other one, so a slice of equal values
/// stays where it stands.
fn verdict(order: Order, broken_up: u64, broken_down: u64) -> Arrangement {
    let (asked, opposite) = match order {
        Order::Ascending => (broken_up, broken_down),
        Order::Descending => (broken_down, broken_up),
    };
    if asked == 0 {
        Arrangement::Ordered
    } else if opposite == 0 {
        Arrangement::Reversed
    } else {
        Arrangement::Neither
    }
}

/// `same_bits` is the key of a register of integers, which are read on their own bits.
fn same_bits(bits: __m512i) -> __m512i {
    bits
}

/// `keys_f32` returns the keys of design decision D3 of a register of `f32` values, the
/// keys the split rounds compare and the keys the guard compares.
#[target_feature(enable = "avx512f")]
fn keys_f32(bits: __m512i) -> __m512i {
    // SAFETY: the attribute of this function says that its body is AVX-512F code, and
    // the token that every caller of the guard holds proves that the processor runs it.
    unsafe { map(bits) }
}

/// `keys_f64` is [`keys_f32`] over the 64 bits of a register of `f64` values.
#[target_feature(enable = "avx512f")]
fn keys_f64(bits: __m512i) -> __m512i {
    // SAFETY: as for [`keys_f32`].
    unsafe { map64(bits) }
}

/// `guard!` writes the pass of one element type: the walk that reads the slice, and the
/// [`Ordered`] impl that hands it out.
///
/// - `$ty` is the element type and `$lanes` its values per register.
/// - `$key` returns the key of a register, which are its own bits for an integer and the
///   mapping of design decision D3 for a float, and `$gt` and `$lt` are the two signed or
///   unsigned compares of that key.
/// - Every function of every type enables AVX-512BW, which the AVX-512 token of the
///   caller proves and which the compares of 8 and 16 bits need.
macro_rules! guard {
    ($walk:ident, $ty:ty, $lanes:expr, $key:path, $gt:path, $lt:path) => {
        #[doc = concat!(
            "`", stringify!($walk), "` reads `values` once and returns how they stand against \
             `order`. The register of pairs it reads at one time holds `$lanes` values, and \
             the walk ends the slice with the last whole register of pairs, which reads a \
             few of them twice and leaves no pair unread."
        )]
        #[target_feature(enable = "avx512f", enable = "avx512bw")]
        unsafe fn $walk(values: &[$ty], order: Order) -> Arrangement {
            debug_assert!(
                values.len() > $lanes,
                "the slice holds a whole register of pairs"
            );
            let base = values.as_ptr();
            let last = values.len() - $lanes;
            let mut broken_up = 0u64;
            let mut broken_down = 0u64;
            let mut done = 0;
            // The two registers of a pair of neighbors: the second starts one value
            // later than the first, and both stay inside the slice, because the walk ends
            // a register of values before its end. `broken_up` gathers the places where
            // the value `low` holds sorts above the value `high` holds one place later,
            // and `broken_down` the places where it sorts below it.
            while done < last {
                // SAFETY: the attribute of this function says that its body is AVX-512
                // code, and the token that every caller of the guard holds proves that the
                // processor runs it. Both reads reach values of the slice alone.
                let (low, high) = unsafe {
                    (
                        _mm512_loadu_si512(base.add(done).cast::<__m512i>()),
                        _mm512_loadu_si512(base.add(done + 1).cast::<__m512i>()),
                    )
                };
                broken_up |= $gt($key(low), $key(high)) as u64;
                broken_down |= $lt($key(low), $key(high)) as u64;
                if broken_up != 0 && broken_down != 0 {
                    // Neither order can hold any more, so the sort takes the slice.
                    return Arrangement::Neither;
                }
                done += $lanes;
            }
            // The pairs the loop left are the last `$lanes` of the slice, read again from
            // where a whole register of them still stands inside it.
            let tail = last - 1;
            // SAFETY: the slice holds more values than one register, so `tail` is a place
            // of it, and both reads reach values of the slice alone.
            let (low, high) = unsafe {
                (
                    _mm512_loadu_si512(base.add(tail).cast::<__m512i>()),
                    _mm512_loadu_si512(base.add(tail + 1).cast::<__m512i>()),
                )
            };
            broken_up |= $gt($key(low), $key(high)) as u64;
            broken_down |= $lt($key(low), $key(high)) as u64;
            verdict(order, broken_up, broken_down)
        }

        impl Ordered for $ty {
            fn walk(token: Avx512, values: &[Self], order: Order) -> Arrangement {
                // The token is the proof of the call, not an argument.
                let _ = token;
                // SAFETY: the token proves that the processor runs the instructions of
                // the walk of this type.
                unsafe { $walk(values, order) }
            }
        }
    };
}

guard!(
    walk_u8,
    u8,
    64,
    same_bits,
    _mm512_cmpgt_epu8_mask,
    _mm512_cmplt_epu8_mask
);
guard!(
    walk_i8,
    i8,
    64,
    same_bits,
    _mm512_cmpgt_epi8_mask,
    _mm512_cmplt_epi8_mask
);
guard!(
    walk_u16,
    u16,
    32,
    same_bits,
    _mm512_cmpgt_epu16_mask,
    _mm512_cmplt_epu16_mask
);
guard!(
    walk_i16,
    i16,
    32,
    same_bits,
    _mm512_cmpgt_epi16_mask,
    _mm512_cmplt_epi16_mask
);
guard!(
    walk_u32,
    u32,
    16,
    same_bits,
    _mm512_cmpgt_epu32_mask,
    _mm512_cmplt_epu32_mask
);
guard!(
    walk_i32,
    i32,
    16,
    same_bits,
    _mm512_cmpgt_epi32_mask,
    _mm512_cmplt_epi32_mask
);
guard!(
    walk_f32,
    f32,
    16,
    keys_f32,
    _mm512_cmpgt_epi32_mask,
    _mm512_cmplt_epi32_mask
);
guard!(
    walk_u64,
    u64,
    8,
    same_bits,
    _mm512_cmpgt_epu64_mask,
    _mm512_cmplt_epu64_mask
);
guard!(
    walk_i64,
    i64,
    8,
    same_bits,
    _mm512_cmpgt_epi64_mask,
    _mm512_cmplt_epi64_mask
);
guard!(
    walk_f64,
    f64,
    8,
    keys_f64,
    _mm512_cmpgt_epi64_mask,
    _mm512_cmplt_epi64_mask
);

/// `sort` sorts `values` in `order` when they already read in that order or in the
/// opposite one, and returns whether it sorted them. It answers that it did not for a
/// slice a generated listing holds, and for values that stand in no such order.
pub(crate) fn sort<T: Ordered>(token: Avx512, values: &mut [T], order: Order) -> bool {
    if values.len() <= LARGEST_GENERATED {
        return false;
    }
    match T::walk(token, values, order) {
        Arrangement::Ordered => true,
        Arrangement::Reversed => {
            values.reverse();
            true
        }
        Arrangement::Neither => false,
    }
}

/// `sort_pairs` is [`sort`] for the keys of a key-value call: the guard reads the keys
/// alone, and a reversal moves every value with the key that entered beside it. It
/// answers that it did not for a count of pairs a generated key-value listing holds.
pub(crate) fn sort_pairs<T: Ordered, Value: Copy>(
    token: Avx512,
    keys: &mut [T],
    values: &mut [Value],
    order: Order,
) -> bool {
    if keys.len() <= LARGEST_KV_GENERATED {
        return false;
    }
    match T::walk(token, keys, order) {
        Arrangement::Ordered => true,
        Arrangement::Reversed => {
            keys.reverse();
            values.reverse();
            true
        }
        Arrangement::Neither => false,
    }
}
