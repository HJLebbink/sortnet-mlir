//! Which end of a plain sort a top-k function of design decision D24 takes its answers
//! from. The largest form of a shape answers with the values an ascending sort keeps at
//! its end, and the smallest form applies the same network with every compare the other
//! way round and answers with the values it keeps at its front.
//!
//! The questions a check or a timed row asks of an end are answered here, so that one
//! definition decides which values a listing of either form owes its caller.

use sortnet_network::Order;

/// Which end of a plain sort a top-k function takes its answers from.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum End {
    /// The function answers with the `K` largest values of its array.
    Largest,
    /// The function answers with the `K` smallest values of its array.
    Smallest,
}

impl End {
    /// `word` names the end in the words of an assertion or of a CSV column.
    pub fn word(self) -> &'static str {
        match self {
            End::Largest => "largest",
            End::Smallest => "smallest",
        }
    }

    /// `order` returns the order the check asks of the network it rebuilds: the
    /// ascending form of the op keeps the largest values of its array on the positions
    /// the store hands back, and the descending form runs the same network with every
    /// compare the other way round.
    pub fn order(self) -> Order {
        match self {
            End::Largest => Order::Ascending,
            End::Smallest => Order::Descending,
        }
    }

    /// `front` returns the position an ascending sort of `size` values starts the
    /// `kept` answers of this end at.
    pub fn front(self, size: usize, kept: usize) -> usize {
        match self {
            End::Largest => size - kept,
            End::Smallest => 0,
        }
    }

    /// `nth` returns the position the row of Rust's own select asks
    /// `select_nth_unstable` to put the value an ascending sort keeps there, so that
    /// the `kept` answers of this end stand on one side of it.
    pub fn nth(self, size: usize, kept: usize) -> usize {
        match self {
            End::Largest => size - kept,
            End::Smallest => kept - 1,
        }
    }

    /// `split` returns the `kept` values of the ascending sort `sorted` that a
    /// function of this end answers with, and the values beside them.
    pub fn split<T>(self, sorted: &[T], kept: usize) -> (&[T], &[T]) {
        match self {
            End::Largest => {
                let rest = sorted.len() - kept;
                (&sorted[rest..], &sorted[..rest])
            }
            End::Smallest => (&sorted[..kept], &sorted[kept..]),
        }
    }
}
