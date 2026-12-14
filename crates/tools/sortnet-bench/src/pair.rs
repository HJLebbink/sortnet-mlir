//! The two arrays of one call of a key-value sort, drawn the way every key-value row of
//! the crate draws the pairs: the keys from the whole range of the key type, and beside
//! each key the position that the key entered at, which is the argsort input of design
//! decision D18. The program of the key-value rows and `kvwindow` both include the
//! module, so a row of either program sorts pairs of one shape.

use sortnet_mlir::Aligned;
use sortnet_testkit::carried::indices;
use sortnet_testkit::{Element, Rng};

/// The two arrays one call of a key-value function takes: the keys that the call sorts
/// and the values that the call moves exactly as the keys move.
#[derive(Clone, Copy)]
pub(crate) struct Pair<K, C, const N: usize>
where
    K: Element,
    C: Element,
{
    pub(crate) keys: Aligned<[K; N]>,
    pub(crate) carried: Aligned<[C; N]>,
}

impl<K, C, const N: usize> Pair<K, C, N>
where
    K: Element,
    C: Element + TryFrom<usize>,
{
    /// `blank` returns the two arrays holding no pair, which `draw` replaces.
    pub(crate) fn blank() -> Self {
        Self {
            keys: Aligned([K::zero_one(false); N]),
            carried: Aligned([C::zero_one(false); N]),
        }
    }

    /// `draw` writes `N` keys drawn from `rng` and, beside each key, the position that
    /// the key entered at.
    pub(crate) fn draw(&mut self, rng: &mut Rng) {
        self.keys.0 = std::array::from_fn(|_| K::random(rng));
        self.carried.0 = indices();
    }
}
