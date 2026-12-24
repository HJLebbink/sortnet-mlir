//! The two arrays of one call of a key-value sort, drawn the way every key-value row of
//! the crate draws the pairs: beside each key stands the position that the key entered at,
//! which is the argsort input of design decision D18. The key-value rows of `sortnet-bench`
//! and the rows of `kvwindow` both draw the pairs here, so a row of either program sorts
//! pairs of one shape.

use sortnet_mlir::Aligned;
#[cfg(sortnet_asm_x86)]
use sortnet_mlir::KvElement;
use sortnet_testkit::carried::indices;
#[cfg(sortnet_asm_x86)]
use sortnet_testkit::key::KeyDomain;
use sortnet_testkit::{Element, Rng};

#[cfg(sortnet_asm_x86)]
use crate::xss::XssKeyValue;

/// A carried value that names a position of the array.
pub trait Carried: Element + TryFrom<usize> + TryInto<usize> {}
impl<C: Element + TryFrom<usize> + TryInto<usize>> Carried for C {}

/// A key type that the key-value drop-in sort and Intel's key-value sort both take, beside a
/// value of the width of the key.
#[cfg(sortnet_asm_x86)]
pub trait PairKey:
    KeyDomain + KvElement<Value: Carried> + XssKeyValue<Value = <Self as KvElement>::Value>
{
}
#[cfg(sortnet_asm_x86)]
impl<K> PairKey for K where
    K: KeyDomain + KvElement<Value: Carried> + XssKeyValue<Value = <K as KvElement>::Value>
{
}

/// The two arrays one call of a key-value function takes: the keys that the call sorts
/// and the values that the call moves exactly as the keys move.
#[derive(Clone, Copy)]
pub struct Pair<K, C, const N: usize> {
    pub keys: Aligned<[K; N]>,
    pub carried: Aligned<[C; N]>,
}

impl<K, C: Carried, const N: usize> Pair<K, C, N> {
    /// `drawn` returns `N` keys that `draw` takes from `rng` and, beside each key, the
    /// position that the key entered at.
    pub fn drawn(rng: &mut Rng, draw: fn(&mut Rng) -> K) -> Self {
        Self {
            keys: Aligned(std::array::from_fn(|_| draw(rng))),
            carried: Aligned(indices()),
        }
    }
}
