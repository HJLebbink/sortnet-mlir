//! The compares of the first neighbors of a slice in the registers of AVX-512, for the check of
//! the `order` module (design decision D21). The compiler compares unsigned keys one by one, with
//! seven times the instructions, so the compares are written with intrinsics. The compares
//! themselves stand in the `raw` module, which holds the masked loads of the two registers.

use crate::Avx512;
use crate::dropin::Order;
use crate::order::{NEIGHBORS, stands};
use crate::raw::either;
use crate::split::Split;

/// The most neighbors that the check compares before the first jump.
const FIRST: usize = 16;

/// `Neighbors` is an element type whose neighbors AVX-512 compares.
pub(crate) trait Neighbors: Split {
    /// `compare` compares each key of a place of the first `first` places, for `first` below
    /// [`FIRST`] and short of the last place of `keys`, which the one caller holds: the mask of a
    /// step reads the keys of the places of the step alone, so a count that reaches past the last
    /// place would read a key outside the slice. The first result holds the places whose key is
    /// above the key behind, and the second result holds the places whose key is below the key
    /// behind. A float that is a NaN, or a zero beside a zero of the other sign, may stand in both
    /// results. The token `token` proves that the processor has the feature set of the compares.
    fn compare(token: Avx512, keys: &[Self::Key], first: usize) -> (u16, u16);
}

/// `order_of` returns the order in which `keys`, the keys of two or more elements of `T`, stand.
/// The compares of the first [`FIRST`] neighbors, in both directions, end in one jump. A random
/// slice and a slice that is nearly in order both fail there, so the processor predicts the jump. A
/// jump behind fewer compares would let a part of the slices pass that are nearly in order, and a
/// wrong guess of the processor takes more time than the compares. The token `token` proves the
/// feature set of the compares.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
pub(crate) fn order_of<T: Neighbors>(token: Avx512, keys: &[T::Key]) -> Option<Order> {
    let first = keys.len().saturating_sub(1).min(FIRST);
    let (above, below) = T::compare(token, keys, first);
    let (rises, falls) = (above == 0, below == 0);
    if !either(rises, falls) {
        return None;
    }
    // A short rest starts among the compared neighbors, so `stands` reads whole registers.
    let rest = if keys.len() <= first + 1 {
        &[]
    } else {
        &keys[first.min(keys.len() - 1 - NEIGHBORS)..]
    };
    if rises && stands(rest, |front, back| T::turn(front) <= T::turn(back)) {
        Some(Order::Ascending)
    } else if falls && stands(rest, |front, back| T::turn(front) >= T::turn(back)) {
        Some(Order::Descending)
    } else {
        None
    }
}
