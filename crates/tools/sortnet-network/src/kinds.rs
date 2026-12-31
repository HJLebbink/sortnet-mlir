//! The network types that carry a promise about the result
//! (`docs/design-rules.md` rule 1). A value of the types is built only by a
//! proof, or by reading `data/`, whose files the test suite checks.

use crate::check;
use crate::error::CheckError;
use crate::network::Network;
use crate::reach;
use crate::select;

/// A network that sorts every input.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SortingNetwork(Network);

impl SortingNetwork {
    /// `prove` follows every state of 0s and 1s that the network can reach, which by
    /// the zero-one principle proves that the network sorts every input. The proof
    /// works at any size, and fails with a counter example, or when the network
    /// reaches too many states to follow.
    pub fn prove(network: Network) -> Result<SortingNetwork, CheckError> {
        reach::sorts(&network)?;
        Ok(SortingNetwork(network))
    }

    pub(crate) fn trusted(network: Network) -> SortingNetwork {
        SortingNetwork(network)
    }

    /// `network` returns the network without the promise of the network.
    pub fn network(&self) -> &Network {
        &self.0
    }
}

/// A network that sorts every input whose two parts are sorted already: the
/// first `left` inputs, and the rest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MergeNetwork {
    left: u16,
    network: Network,
}

impl MergeNetwork {
    /// `prove` tests every input of 0s and 1s whose two parts are sorted, which
    /// by the zero-one principle proves that the network merges every such
    /// input. The count is `(left + 1) * (right + 1)` inputs, so the proof works for any
    /// size. The proof fails with a counter example, or when a part would be empty.
    pub fn prove(network: Network, left: u16) -> Result<MergeNetwork, CheckError> {
        check::every_merge_input(&network, left)?;
        Ok(MergeNetwork { left, network })
    }

    pub(crate) fn trusted(network: Network, left: u16) -> MergeNetwork {
        MergeNetwork { left, network }
    }

    /// `network` returns the network without the promise of the network.
    pub fn network(&self) -> &Network {
        &self.network
    }

    /// `left` returns the number of inputs in the first sorted part.
    pub fn left(&self) -> u16 {
        self.left
    }

    /// `right` returns the number of inputs in the second sorted part.
    pub fn right(&self) -> u16 {
        self.network.inputs() - self.left
    }
}

/// A network that moves the `top` largest values of the inputs onto the output
/// channels, in any order. The other channels keep no promise: the values stay
/// wherever the compares leave the values.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SelectionNetwork {
    network: Network,
    outputs: Vec<u16>,
}

impl SelectionNetwork {
    /// `prove` follows every state of 0s and 1s that the network can reach, which
    /// proves that `outputs` hold the largest values of the inputs of the network: a
    /// network moves the largest values onto the channels for every input exactly when,
    /// for every input of 0s and 1s, the channels hold as many 1s as possible. The proof
    /// works at any size, and fails with a counter example, or when the network
    /// reaches too many states to follow.
    pub fn prove(network: Network, outputs: Vec<u16>) -> Result<SelectionNetwork, CheckError> {
        let outputs = select::channels(outputs, network.inputs())?;
        reach::selects(&network, &outputs)?;
        Ok(SelectionNetwork::trusted(network, outputs))
    }

    pub(crate) fn trusted(network: Network, outputs: Vec<u16>) -> SelectionNetwork {
        SelectionNetwork { network, outputs }
    }

    /// `network` returns the network without the promise of the network.
    pub fn network(&self) -> &Network {
        &self.network
    }

    /// `outputs` returns the channels that hold the largest values, in ascending
    /// order of position.
    pub fn outputs(&self) -> &[u16] {
        &self.outputs
    }

    /// `top` returns how many values the network moves onto the channels of the network.
    pub fn top(&self) -> u16 {
        u16::try_from(self.outputs.len()).expect("a network has at most 65535 positions")
    }

    /// `needs` returns what the compares of each layer still have to deliver, in
    /// layer order.
    ///
    /// A compare-exchange writes both positions of the pair. Where a layer
    /// returns [`Needs::Upper`], no later compare and no channel reads what the
    /// compares leave at the lower position, so a lowering that writes only the
    /// value of the upper position is as correct as one that writes both, and
    /// costs two instructions less (design decision D26).
    ///
    /// The answer is a property of the network and the channels, so a caller
    /// that lowers the network takes the answer from here rather than working the
    /// network out for itself.
    pub fn needs(&self) -> Vec<Needs> {
        select::needs(&self.network, &self.outputs)
    }
}

/// What the compares of one layer of a [`SelectionNetwork`] have to deliver, as
/// [`SelectionNetwork::needs`] reports the needs.
///
/// The names say which position of a pair the rest of the network reads. The
/// value that reaches that position is the smaller or the larger one of the
/// pair, and the order that the caller sorts in decides which value reaches the position, so
/// a lowering chooses the minimum or the maximum from the order and from here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Needs {
    /// A later compare or a channel reads what the layer leaves at both
    /// positions of at least one pair, so the layer has to deliver both values.
    Both,
    /// A later compare or a channel reads what the layer leaves at the lower
    /// position of at least one pair, and nothing reads what the layer leaves at an
    /// upper position.
    Lower,
    /// A later compare or a channel reads what the layer leaves at the upper
    /// position of at least one pair, and nothing reads what the layer leaves at a
    /// lower position.
    Upper,
}
