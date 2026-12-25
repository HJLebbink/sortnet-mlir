//! Pairs, layers and networks, and the conversions between the layered form
//! and a flat list of compares.

use std::num::NonZeroU16;

use crate::error::NetworkError;
use crate::kinds::MergeNetwork;

// The direction of a sort. The core crate holds the single definition, so the library,
// the network types and the tools share one enum.
pub use sortnet_mlir_core::Order;

/// Which positions each copy takes in [`Network::parallel`]. With `c` copies of
/// a network of `n` inputs:
///
/// - `Blocks`: copy `k` takes the `n` positions from `k * n` on, next to each
///   other. Four copies of a 4-input network on 16 positions take the rows of
///   a 4 × 4 grid.
/// - `Interleaved`: copy `k` takes positions `k`, `k + c`, `k + 2c` and so
///   on. Four copies of a 4-input network take the columns of a 4 × 4 grid.
///   When `c` is the number of lanes in a register, each copy runs in one
///   lane, and every compare is between two whole registers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    Blocks,
    Interleaved,
}

/// `order_word` returns the word of `order`: `ascending` or `descending`. A row name, the
/// value of a command-line option and the message of an assertion all name an order by the
/// word of `order_word`, so the word stands in one place.
#[must_use]
pub fn order_word(order: Order) -> &'static str {
    match order {
        Order::Ascending => "ascending",
        Order::Descending => "descending",
    }
}

/// One compare-exchange of two positions. After the compare-exchange, for an ascending sort,
/// position `lo` holds the smaller value and position `hi` the larger one.
/// `Pair::new` guarantees `lo < hi`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Pair {
    lo: u16,
    hi: u16,
}

impl Pair {
    /// `new` builds the pair `(lo, hi)`. `new` fails unless `lo < hi`.
    pub fn new(lo: u16, hi: u16) -> Result<Pair, NetworkError> {
        if lo < hi {
            Ok(Pair { lo, hi })
        } else {
            Err(NetworkError::PairOrder { lo, hi })
        }
    }

    /// `lo` returns the position that receives the smaller value.
    pub fn lo(self) -> u16 {
        self.lo
    }

    /// `hi` returns the position that receives the larger value.
    pub fn hi(self) -> u16 {
        self.hi
    }

    /// `placed` returns the pair of the positions that `place` gives for the two positions.
    /// The function panics when `place` does not keep the order of the positions.
    pub(crate) fn placed(self, place: impl Fn(u16) -> u16) -> Pair {
        Pair::new(place(self.lo), place(self.hi)).expect("`place` keeps the order of a pair")
    }
}

/// `pairs_of` builds the pairs of one layer from `(lo, hi)` position pairs,
/// keeping the order of the pairs. The build fails when a pair does not hold
/// the first position below the second.
pub(crate) fn pairs_of(
    positions: impl IntoIterator<Item = (u16, u16)>,
) -> Result<Vec<Pair>, NetworkError> {
    positions
        .into_iter()
        .map(|(lo, hi)| Pair::new(lo, hi))
        .collect()
}

/// One layer of a network: pairs that share no position, so the compares
/// can run in any order. A `Layer` holds at least one pair, and every position
/// in the layer is below the input count of the network and appears once.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layer {
    pairs: Vec<Pair>,
}

impl Layer {
    pub(crate) fn new(inputs: u16, pairs: Vec<Pair>) -> Result<Layer, NetworkError> {
        if pairs.is_empty() {
            return Err(NetworkError::EmptyLayer);
        }
        let mut seen = vec![false; usize::from(inputs)];
        for pair in &pairs {
            for position in [pair.lo, pair.hi] {
                let Some(slot) = seen.get_mut(usize::from(position)) else {
                    return Err(NetworkError::OutOfRange { position, inputs });
                };
                if *slot {
                    return Err(NetworkError::RepeatedInLayer { position });
                }
                *slot = true;
            }
        }
        Ok(Layer { pairs })
    }

    /// `pairs` returns the pairs of the layer, in the order the pairs were given.
    pub fn pairs(&self) -> &[Pair] {
        &self.pairs
    }
}

/// A network: a number of inputs and the layers that run on the inputs in order.
/// A `Network` promises nothing about the result. `SortingNetwork` and
/// `MergeNetwork` carry the promise.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Network {
    inputs: u16,
    layers: Vec<Layer>,
}

impl Network {
    /// `new` builds a network from the layers. `new` fails when a layer is empty,
    /// names a position at or above `inputs`, or names a position twice.
    pub fn new(inputs: u16, layers: Vec<Vec<Pair>>) -> Result<Network, NetworkError> {
        let layers = layers
            .into_iter()
            .map(|pairs| Layer::new(inputs, pairs))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Network { inputs, layers })
    }

    pub(crate) fn from_layers(inputs: u16, layers: Vec<Layer>) -> Network {
        Network { inputs, layers }
    }

    /// `inputs` returns the number of inputs.
    pub fn inputs(&self) -> u16 {
        self.inputs
    }

    /// `layers` returns the layers, in the order the layers run.
    pub fn layers(&self) -> &[Layer] {
        &self.layers
    }

    /// `compare_count` returns the number of compare-exchange operations.
    pub fn compare_count(&self) -> usize {
        self.layers.iter().map(|layer| layer.pairs.len()).sum()
    }

    /// `compares` returns every pair as one flat list: the pairs of the first
    /// layer, then the pairs of the second, and so on.
    pub fn compares(&self) -> impl Iterator<Item = Pair> + '_ {
        self.layers
            .iter()
            .flat_map(|layer| layer.pairs.iter().copied())
    }

    /// `from_compares` groups a flat list of compares into as few layers as
    /// the list allows. Each compare goes into the first layer after the last
    /// layer that uses either position of the compare. The network keeps the
    /// compares of each position in list order and computes the same result.
    /// `from_compares` fails when a position is at or above `inputs`.
    pub fn from_compares(
        inputs: u16,
        compares: impl IntoIterator<Item = Pair>,
    ) -> Result<Network, NetworkError> {
        // depth[p] is the number of layers that position p already takes part in.
        let mut depth = vec![0_usize; usize::from(inputs)];
        let mut layers: Vec<Vec<Pair>> = Vec::new();
        for pair in compares {
            if pair.hi >= inputs {
                return Err(NetworkError::OutOfRange {
                    position: pair.hi,
                    inputs,
                });
            }
            let (lo, hi) = (usize::from(pair.lo), usize::from(pair.hi));
            let layer = depth[lo].max(depth[hi]);
            if layer == layers.len() {
                layers.push(Vec::new());
            }
            layers[layer].push(pair);
            depth[lo] = layer + 1;
            depth[hi] = layer + 1;
        }
        Network::new(inputs, layers)
    }

    /// `beside` joins two networks side by side. The result has the inputs of
    /// `self` first, then the inputs of `other`. Layer `k` of the result holds
    /// layer `k` of both networks. `beside` shifts every position of `other` by
    /// the input count of `self`. `beside` fails when the total input count does
    /// not fit in 16 bits.
    pub fn beside(&self, other: &Network) -> Result<Network, NetworkError> {
        let inputs = self
            .inputs
            .checked_add(other.inputs)
            .ok_or(NetworkError::TooWide)?;
        let depth = self.layers.len().max(other.layers.len());
        let layers = (0..depth)
            .map(|k| {
                let left = self.layers.get(k).map_or(&[][..], Layer::pairs);
                let right = other.layers.get(k).map_or(&[][..], Layer::pairs);
                left.iter()
                    .copied()
                    .chain(right.iter().map(|pair| pair.placed(|at| at + self.inputs)))
                    .collect()
            })
            .collect();
        Network::new(inputs, layers)
    }

    /// `parallel` returns `copies` copies of the network, side by side, as one
    /// network whose layer `k` holds layer `k` of every copy. `layout` says
    /// which positions each copy takes. Each copy applies the network to the
    /// positions of the copy, so copies of a sorter sort each group of positions,
    /// not the whole set of positions. `parallel` fails when the total input count
    /// does not fit in 16 bits.
    pub fn parallel(&self, copies: NonZeroU16, layout: Layout) -> Result<Network, NetworkError> {
        let copies = copies.get();
        let inputs = self
            .inputs
            .checked_mul(copies)
            .ok_or(NetworkError::TooWide)?;
        // Both maps keep the order of positions within a copy, so every pair
        // keeps the first position below the second position of the pair.
        let place = |copy: u16, position: u16| match layout {
            Layout::Blocks => copy * self.inputs + position,
            Layout::Interleaved => position * copies + copy,
        };
        let layers = self
            .layers
            .iter()
            .map(|layer| {
                (0..copies)
                    .flat_map(|copy| {
                        let pairs = layer.pairs.iter();
                        pairs.map(move |pair| pair.placed(|at| place(copy, at)))
                    })
                    .collect()
            })
            .collect();
        Network::new(inputs, layers)
    }

    /// `serial` returns the layers of `self`, then the layers of `next`. The
    /// layer counts add up, and no layer of `next` moves into a layer of `self`.
    /// `serial` fails when the two networks have different input counts.
    pub fn serial(&self, next: &Network) -> Result<Network, NetworkError> {
        if next.inputs != self.inputs {
            return Err(NetworkError::UnequalInputs {
                first: self.inputs,
                next: next.inputs,
            });
        }
        let layers = self.layers.iter().chain(&next.layers).cloned().collect();
        Ok(Network::from_layers(self.inputs, layers))
    }

    /// `merge_split` turns every input of the network into a block of `m`
    /// neighbouring positions, where `m` is the size of each part of `merge`,
    /// and every compare `(i, j)` into `merge` on blocks `i` and `j`. After
    /// such a merge, block `i` holds the smaller half of the two blocks and
    /// block `j` the larger half, each sorted (Baudet and Stevenson, 1978).
    ///
    /// When the network sorts the inputs, the result sorts every input whose
    /// blocks are each sorted already. Layer `k` of the network becomes as
    /// many layers as `merge` has. Each new layer holds one layer of the merges of all
    /// compares of layer `k`, which use disjoint blocks. `merge_split` fails when
    /// the two parts of `merge` differ in size, or when the total input count does
    /// not fit in 16 bits.
    pub fn merge_split(&self, merge: &MergeNetwork) -> Result<Network, NetworkError> {
        let block = merge.left();
        if merge.right() != block {
            return Err(NetworkError::UnequalMergeParts {
                left: block,
                right: merge.right(),
            });
        }
        let inputs = self
            .inputs
            .checked_mul(block)
            .ok_or(NetworkError::TooWide)?;
        // Position p of the merge lies in the left part below `block` and in
        // the right part from `block` on. Both parts keep their order, and
        // every position of block i lies below every position of block j,
        // so every pair keeps the first position below the second. The subtraction comes
        // before the sum, because the sum with the whole `position` can pass 16 bits.
        let place = |pair: Pair, position: u16| {
            if position < block {
                pair.lo * block + position
            } else {
                pair.hi * block + (position - block)
            }
        };
        let mut layers = Vec::new();
        for layer in &self.layers {
            for merge_layer in merge.network().layers() {
                layers.push(
                    layer
                        .pairs
                        .iter()
                        .flat_map(|&compare| {
                            let pairs = merge_layer.pairs.iter();
                            pairs.map(move |pair| pair.placed(|at| place(compare, at)))
                        })
                        .collect(),
                );
            }
        }
        Network::new(inputs, layers)
    }

    /// `apply` runs every compare of the network on `values`, for an
    /// ascending order. `apply` panics when `values` does not hold exactly
    /// `inputs` values.
    pub fn apply<T: Ord + Copy>(&self, values: &mut [T]) {
        self.run(values, Order::Ascending, |_, _| {});
    }

    /// `apply_carried` runs every compare of the network on `keys` in `order`
    /// and moves `carried` exactly as the keys move (design decision D18).
    /// `order` is a policy parameter of `apply_carried` (rule 4 of
    /// `docs/design-rules.md`).
    ///
    /// The pairs of a network are written for the ascending order. A descending
    /// run exchanges the two positions of each pair in the ascending run. A
    /// lowering flips the select mask of the compare to exchange the positions
    /// (design decision D5).
    ///
    /// A compare exchanges the two carried values exactly when the compare
    /// exchanges the two keys, so a pair of equal keys moves nothing. One decision
    /// covers both positions of a pair, because the decision uses the two keys
    /// before the compare. A decision made at each position separately agrees with
    /// the decision for the pair on every unequal pair. On a pair of equal keys,
    /// the separate decision copies one carried value and loses the other.
    ///
    /// A carried value is only moved, never compared, so `V` needs no order.
    /// With the indices `0 .. inputs - 1` as the carried vector the result is
    /// the argsort: `carried[k]` names the input position of `keys[k]`. The
    /// sort is not stable, because the compares reach across the array.
    ///
    /// `apply_carried` panics when either slice does not hold exactly `inputs`
    /// values.
    pub fn apply_carried<K: Ord + Copy, V: Copy>(
        &self,
        keys: &mut [K],
        carried: &mut [V],
        order: Order,
    ) {
        assert_eq!(
            carried.len(),
            usize::from(self.inputs),
            "a network of {} inputs cannot move {} carried values",
            self.inputs,
            carried.len()
        );
        self.run(keys, order, |lo, hi| carried.swap(lo, hi));
    }

    /// `run` runs every compare on `keys` in `order` and calls `moved` for each
    /// pair whose two keys the compare exchanges. Both keys are read before either
    /// moves, so one decision covers both positions of the pair.
    fn run<K: Ord + Copy>(
        &self,
        keys: &mut [K],
        order: Order,
        mut moved: impl FnMut(usize, usize),
    ) {
        assert_eq!(
            keys.len(),
            usize::from(self.inputs),
            "a network of {} inputs cannot run on {} values",
            self.inputs,
            keys.len()
        );
        for pair in self.compares() {
            let (lo, hi) = (usize::from(pair.lo), usize::from(pair.hi));
            let exchange = match order {
                Order::Ascending => keys[hi] < keys[lo],
                Order::Descending => keys[lo] < keys[hi],
            };
            if exchange {
                keys.swap(lo, hi);
                moved(lo, hi);
            }
        }
    }
}
