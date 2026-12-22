//! Batcher's odd-even merge: one network that joins two sorted parts of any
//! two sizes into one sorted run (`docs/design-rules.md`
//! rule 1).
//!
//! The recursion takes two parts of any two sizes, not two halves of a power
//! of two. The 1st, 3rd, 5th and
//! further items of one part, and those of the other part, are two smaller
//! sorted parts, and the 2nd, 4th, 6th and further items of both are two more.
//! Merging each of those two pairs leaves the whole input sorted except at
//! alternate positions, and one pass of compares between the neighbours there
//! finishes it.

use std::num::NonZeroU16;

use crate::error::NetworkError;
use crate::kinds::MergeNetwork;
use crate::network::{Network, Pair};

impl MergeNetwork {
    /// `batcher` returns the odd-even merge network of two sorted parts: the
    /// first `left` inputs, and the `right` inputs after them. Every pair of
    /// sizes works, because the recursion only halves the parts until one of
    /// them is empty, which needs no compare, or both hold a single input.
    ///
    /// The network goes to `MergeNetwork::prove`, which tests every input of
    /// 0s and 1s whose two parts are sorted: `(left + 1) * (right + 1)`
    /// inputs, so a pair of any sizes is checked and not sampled. It fails
    /// when the parts together would have more than 65535 inputs, or when the
    /// proof finds an input that the network leaves unsorted. The proof is the
    /// slow part of the call, and its cost grows with both sizes.
    pub fn batcher(left: NonZeroU16, right: NonZeroU16) -> Result<MergeNetwork, NetworkError> {
        let (left, right) = (left.get(), right.get());
        let inputs = left.checked_add(right).ok_or(NetworkError::TooWide)?;
        let slots: Vec<u16> = (0..inputs).collect();
        let mut compares = Vec::new();
        odd_even_merge(&mut compares, &slots, usize::from(left));
        let network = Network::from_compares(inputs, compares)?;
        MergeNetwork::prove(network, left).map_err(NetworkError::from)
    }
}

/// `odd_even_merge` appends the compares that join the sorted part
/// `slots[..left]` with the sorted part `slots[left..]`. The positions of both
/// parts are ascending, and every position of the first part is below every
/// position of the second.
///
/// The two sub-merges come first and the clean-up pass last, so
/// `Network::from_compares` groups the compares into as few layers as the
/// merge has: the layers of the two halves, and the clean-up after them.
fn odd_even_merge(compares: &mut Vec<Pair>, slots: &[u16], left: usize) {
    let right = slots.len() - left;
    // A part that is empty needs nothing: what is left is already sorted.
    if left == 0 || right == 0 {
        return;
    }
    if left == 1 && right == 1 {
        compares.push(pair(slots[0], slots[1]));
        return;
    }
    // The odd items of both parts keep their order within each part, so they
    // are two sorted parts again, and so are the even items.
    let mut odd: Vec<u16> = slots[..left].iter().step_by(2).copied().collect();
    odd.extend(slots[left..].iter().step_by(2).copied());
    let mut even: Vec<u16> = slots[..left].iter().skip(1).step_by(2).copied().collect();
    even.extend(slots[left..].iter().skip(1).step_by(2).copied());
    odd_even_merge(compares, &odd, left.div_ceil(2));
    odd_even_merge(compares, &even, left / 2);
    // The clean-up pass: the 2nd item with the 3rd, the 4th with the 5th, and
    // so on, which is where such a merge can still hold a larger value first.
    for neighbours in slots[1..].chunks(2) {
        if let [low, high] = neighbours {
            compares.push(pair(*low, *high));
        }
    }
}

/// `pair` builds the pair of two positions that a compare-exchange joins, the
/// smaller value going to `low`. The positions of a part ascend, and the first
/// part lies wholly below the second, so `low` is always below `high`.
fn pair(low: u16, high: u16) -> Pair {
    Pair::new(low, high).expect("the items of a merge are named in ascending order of position")
}
