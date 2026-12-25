//! The carried positions of an argsort input.
//!
//! A check of the key-value family or of the top-k family has an array beside the keys of the
//! check. The check hands the positions `0 .. length - 1` for the array, so the answer names the
//! source of every key that the answer keeps. [`indices`] builds the input in the carried type of
//! the function, and [`positions`] reads the positions of an answer back. The carried type counts
//! every position of the array beside the keys, which is what lets an answer name one position, and
//! the two functions stop on a type that does not count the positions. [`position`] and
//! [`position_of`] are two steps on one value, for a caller that holds the positions in an array of
//! the caller.
//! [`holds_the_pairs`] reads a whole answer of such an input back against the promise of design
//! decision D18, and [`kept_every_pair`] reads the answer back against keys that the caller has
//! sorted already.
//!
//! [`per_position`] is the deliberate wrong version of the carried move: [`per_position`] asks each
//! position of a pair separately, which is the rule that the listings must not keep (design
//! decision D18). A check runs [`per_position`] and expects the answer of [`per_position`] to fail
//! the check of the real listing.

use sortnet_network::{Network, Order};

use crate::key::KeyDomain;
use crate::{Element, agree, expected};

/// `position` returns `at` as a carried value. Every carried type of a family holds the
/// positions of the arrays beside the keys of the family.
pub fn position<C: TryFrom<usize>>(at: usize) -> C {
    C::try_from(at)
        .ok()
        .expect("the carried type counts every position of the array")
}

/// `position_of` returns the position of the array that a carried value names.
pub fn position_of<C: TryInto<usize>>(value: C) -> usize {
    value
        .try_into()
        .ok()
        .expect("a carried value is a position of the array")
}

/// `indices` returns the positions of an array of `N` values as the carried array of the values,
/// which is the argsort input: the answer then names, at every position, where the key of the
/// position came from.
pub fn indices<C: TryFrom<usize>, const N: usize>() -> [C; N] {
    std::array::from_fn(|at| position(at))
}

/// `places` returns the positions of `count` values as the carried array of the values, for a
/// check whose length the caller of the check hands over rather than fixes.
pub fn places<C: TryFrom<usize>>(count: usize) -> Vec<C> {
    (0..count).map(|at| position(at)).collect()
}

/// `positions` returns the positions that the values of a carried array name, which is how
/// a check reads the carried array of an answer back.
pub fn positions<C: Copy + TryInto<usize>, const N: usize>(carried: &[C; N]) -> Vec<usize> {
    carried.iter().map(|&value| position_of(value)).collect()
}

/// `holds_the_pairs` tells whether one result keeps the promise of design decision D18:
/// the keys are what the reference sort of `order` leaves, each place of the input
/// answers once, and the key at a place entered beside the place that the carried vector
/// holds there. The carried array is the one that the caller handed over, the argsort of the
/// pair, so a place of the carried array names the source of the sorted key beside the place.
pub fn holds_the_pairs<K: Element, C: Element + TryFrom<usize>>(
    keys_in: &[K],
    keys_out: &[K],
    carried: &[C],
    order: Order,
) -> bool {
    // The places of the pair, as the carried type holds the places. A carried value names the
    // source of the carried value by holding one of the places, and no place of the array stands
    // for another value.
    let sources = places::<C>(keys_in.len());
    let entered = carried.iter().map(|&place| {
        sources
            .iter()
            .position(|&here| C::same(here, place))
            .unwrap_or(usize::MAX)
    });
    carried.len() == keys_in.len()
        && kept_every_pair(keys_in, &expected(keys_in, order), Some(keys_out), entered)
}

/// `kept_every_pair` tells whether one answer keeps every pair of `keys_in`. `wanted` holds
/// the keys that the answer owes, in the order that the caller of the answer asks for.
/// `keys_out` holds the keys of the answer, or is `None` for an answer that leaves the keys of
/// the answer alone, as an argsort does. `entered` names, for every place of the answer, the place
/// of `keys_in` from which the key came. Every place of the input must answer once, and the key
/// that entered there must be the key that `wanted` holds at the place of the answer.
/// Equal keys may part in any order, so the check asks which key a place names, never which copy
/// of the key. A benchmark row hands over `wanted` because the row checks many rows against one
/// reference sort.
pub fn kept_every_pair<K: Element>(
    keys_in: &[K],
    wanted: &[K],
    keys_out: Option<&[K]>,
    entered: impl IntoIterator<Item = usize>,
) -> bool {
    if !keys_out.is_none_or(|keys_out| agree(keys_out, wanted)) {
        return false;
    }
    let mut answered = vec![false; keys_in.len()];
    for (at, from) in entered.into_iter().enumerate() {
        let (Some(&key), Some(never), Some(&owed)) =
            (keys_in.get(from), answered.get_mut(from), wanted.get(at))
        else {
            return false;
        };
        if *never || !K::same(key, owed) {
            return false;
        }
        *never = true;
    }
    true
}

/// `per_position` moves the keys and the carried positions the way a lowering that asks each
/// position of a pair separately would, in `order`. A position takes the key of the partner
/// position when the key of the partner position sits where the key of the position belongs:
/// ascending, `lo` asks whether the key of the position stands above the key of the partner
/// position, and `hi` asks whether the key of the position sits at or below the key of the partner
/// position. Descending asks the two questions the other way round. The two answers agree on every
/// unequal pair. On a pair of equal keys, one of the two positions takes the value of the partner
/// of the position, so the value is copied over and gone, and no later layer brings the value back.
/// The keys still come out in the order that the network sorts, which is why only the carried
/// vector shows the fault (design decision D18).
pub fn per_position<K: KeyDomain, const N: usize>(
    network: &Network,
    keys_in: &[K; N],
    order: Order,
) -> ([K; N], [usize; N]) {
    let mut held = *keys_in;
    let mut carried: [usize; N] = std::array::from_fn(|at| at);
    for pair in network.compares() {
        let (lo, hi) = (usize::from(pair.lo()), usize::from(pair.hi()));
        let (lower, higher) = ((held[lo], carried[lo]), (held[hi], carried[hi]));
        let (low, high) = (lower.0.key(), higher.0.key());
        let (lo_moves, hi_moves) = match order {
            Order::Ascending => (low > high, high <= low),
            Order::Descending => (low < high, high >= low),
        };
        if lo_moves {
            (held[lo], carried[lo]) = higher;
        }
        if hi_moves {
            (held[hi], carried[hi]) = lower;
        }
    }
    (held, carried)
}
