//! The carried positions of an argsort input.
//!
//! A check of the key-value family or of the top-k family hands the array beside its
//! keys the positions `0 .. length - 1`, so the answer names the source of every key it
//! keeps. [`indices`] builds that input in the carried type of the function, and
//! [`positions`] reads one back. The carried type counts every position of the array it
//! is carried beside, which is what lets an answer name one, and the two functions stop
//! on a type that does not. [`position`] and [`position_of`] are the same two steps on
//! one value, for a caller that holds its positions in an array of its own.
//! [`holds_the_pairs`] reads a whole answer of such an input back against the promise of
//! design decision D18, and [`kept_every_pair`] does the same against keys its caller has
//! sorted already.
//!
//! [`per_position`] is the deliberate wrong version of the carried move: it asks each
//! position of a pair on its own, which is the rule the listings must not keep (design
//! decision D18). A check runs it and expects its answer to fail the check of the real
//! listing.

use sortnet_network::{Network, Order};

use crate::key::KeyDomain;
use crate::{Element, expected};

/// `position` returns `at` as a carried value. Every carried type of a family holds the
/// positions of the arrays it is carried beside.
pub fn position<C: TryFrom<usize>>(at: usize) -> C {
    C::try_from(at)
        .ok()
        .expect("the carried type counts every position of the array")
}

/// `position_of` returns a carried value as the position of the array it names.
pub fn position_of<C: TryInto<usize>>(value: C) -> usize {
    value
        .try_into()
        .ok()
        .expect("a carried value is a position of the array")
}

/// `indices` returns the positions of an array of `N` values as its carried array, which
/// is the argsort input: the answer then names, at every position, where its key came
/// from.
pub fn indices<C: TryFrom<usize>, const N: usize>() -> [C; N] {
    std::array::from_fn(|at| position(at))
}

/// `places` returns the positions of `count` values as their carried array, for a check
/// whose length its caller hands over rather than fixes.
pub fn places<C: TryFrom<usize>>(count: usize) -> Vec<C> {
    (0..count).map(|at| position(at)).collect()
}

/// `positions` returns the values of a carried array as the positions they hold, which
/// is how a check reads them back.
pub fn positions<C: Copy + TryInto<usize>, const N: usize>(carried: &[C; N]) -> Vec<usize> {
    carried.iter().map(|&value| position_of(value)).collect()
}

/// `holds_the_pairs` tells whether one result keeps the promise of design decision D18:
/// the keys are what the reference sort of `order` leaves, each place of the input
/// answers once, and the key at a place entered beside the place the carried vector
/// holds there. The carried array is the one the caller handed over, the argsort of the
/// pair, so a place of it names the source of the sorted key beside it.
pub fn holds_the_pairs<K: Element, C: Element + TryFrom<usize>>(
    keys_in: &[K],
    keys_out: &[K],
    carried: &[C],
    order: Order,
) -> bool {
    if carried.len() != keys_out.len() || keys_in.len() != keys_out.len() {
        return false;
    }
    let wanted = expected(keys_in, order);
    if !keys_out
        .iter()
        .zip(&wanted)
        .all(|(&there, &here)| K::same(there, here))
    {
        return false;
    }
    // The places of the pair, as the carried type holds them. A carried value names its
    // source by holding one of these, and two of them answer to the same place.
    let sources = places::<C>(keys_in.len());
    let mut answered = vec![false; keys_in.len()];
    for (at, place) in carried.iter().enumerate() {
        let Some(from) = sources.iter().position(|&here| C::same(here, *place)) else {
            return false;
        };
        if answered[from] || !K::same(keys_in[from], keys_out[at]) {
            return false;
        }
        answered[from] = true;
    }
    true
}

/// `kept_every_pair` tells whether one answer keeps every pair of `keys_in`. `wanted` holds
/// the keys the answer owes, in the order its caller asks for. `keys_out` holds the keys of
/// the answer, or is `None` for an answer that leaves its keys alone, as an argsort does.
/// `entered` names, for every place of the answer, the place of `keys_in` its key entered at.
/// Every place of the input must answer once, and the key that entered there must be the key
/// `wanted` holds at the place of the answer. Equal keys may part in any order, so the check
/// asks which key a place names, never which copy of it. A benchmark row hands over `wanted`
/// because it checks many rows against one reference sort.
pub fn kept_every_pair<K: Element>(
    keys_in: &[K],
    wanted: &[K],
    keys_out: Option<&[K]>,
    entered: impl IntoIterator<Item = usize>,
) -> bool {
    let same = |there: &[K]| {
        there
            .iter()
            .zip(wanted)
            .all(|(&there, &here)| K::same(there, here))
    };
    if !keys_out.is_none_or(same) {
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

/// `per_position` moves the keys and the carried positions the way a lowering that asks
/// each position of a pair on its own would, in `order`. A position takes its partner's
/// key when that key sits where its own belongs: ascending, `lo` asks whether its key
/// stands above the partner's and `hi` whether the partner's sits at or below its own,
/// and descending asks the two the other way round. The two answers agree on every
/// unequal pair. On a pair of equal keys one of the two takes the partner's value, so
/// that value is copied over and gone, and no later layer brings it back. The keys still
/// come out in the order the network sorts, which is why only the carried vector shows
/// the fault (design decision D18).
pub fn per_position<K: KeyDomain, const N: usize>(
    network: &Network,
    keys_in: &[K; N],
    order: Order,
) -> ([K; N], [usize; N]) {
    let mut keys: [K::Key; N] = std::array::from_fn(|at| keys_in[at].key());
    let mut held = *keys_in;
    let mut carried: [usize; N] = std::array::from_fn(|at| at);
    for layer in network.layers() {
        let before = keys;
        let from = carried;
        let from_held = held;
        let (mut after, mut after_held, mut after_carried) = (before, held, from);
        for pair in layer.pairs() {
            let (lo, hi) = (usize::from(pair.lo()), usize::from(pair.hi()));
            let (lo_moves, hi_moves) = match order {
                Order::Ascending => (before[lo] > before[hi], before[hi] <= before[lo]),
                Order::Descending => (before[lo] < before[hi], before[hi] >= before[lo]),
            };
            if lo_moves {
                (after[lo], after_held[lo], after_carried[lo]) =
                    (before[hi], from_held[hi], from[hi]);
            }
            if hi_moves {
                (after[hi], after_held[hi], after_carried[hi]) =
                    (before[lo], from_held[lo], from[lo]);
            }
        }
        (keys, held, carried) = (after, after_held, after_carried);
    }
    (held, carried)
}
