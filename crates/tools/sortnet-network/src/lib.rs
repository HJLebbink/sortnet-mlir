//! The network library. The library reads and writes the `data/` format, holds the
//! network types of `docs/design-rules.md` rule 1, checks networks with the
//! zero-one principle, and converts between layers and a flat list of compares.

mod batcher;
pub mod check;
pub mod data;
mod error;
mod groups;
mod kinds;
mod matrix;
mod network;
mod reach;
mod rng;
mod select;
#[cfg(test)]
mod test_util;

pub use error::{CheckError, Count, DataError, NetworkError, ParseError, ParseProblem};
pub use kinds::{MergeNetwork, Needs, SelectionNetwork, SortingNetwork};
pub use network::{Layer, Layout, Network, Order, Pair, order_word};
pub use rng::Rng;
