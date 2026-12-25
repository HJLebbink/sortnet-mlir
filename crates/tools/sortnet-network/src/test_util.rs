//! The helpers the tests of the two constructions share: the networks the tests build
//! by hand.
//!
//! A unit test of the crate cannot build a value of one of the types of the crate through
//! another crate, because the crate is compiled twice for such a test, once with the
//! test and once as a dependency of the crate that holds the helpers. `pairs` and
//! `sorter` therefore name `Pair` and `Network` of the crate, where
//! `sortnet_testkit::data::pair` serves the tests that stand outside the crate.

use crate::kinds::SortingNetwork;
use crate::network::{Network, Pair, pairs_of};

/// `pairs` turns a layer of position pairs into pairs.
pub(crate) fn pairs(layer: &[(u16, u16)]) -> Vec<Pair> {
    pairs_of(layer.iter().copied()).expect("a valid pair")
}

/// `sorter` builds a network from the layers and returns the network with the promise that the
/// network sorts.
pub(crate) fn sorter(inputs: u16, layers: &[&[(u16, u16)]]) -> SortingNetwork {
    let layers = layers.iter().map(|layer| pairs(layer)).collect();
    let network = Network::new(inputs, layers).expect("the test network is a network");
    SortingNetwork::prove(network).expect("the test network sorts every input")
}
