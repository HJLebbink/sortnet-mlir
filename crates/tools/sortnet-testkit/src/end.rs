//! `End` states which end of a plain sort a top-k function of design decision D24 takes the
//! answers from. The largest form of a shape answers with the values that an ascending sort puts at
//! the end, and the smallest form applies the same network with every compare the other way round
//! and answers with the values that an ascending sort puts at the front.
//!
//! The questions a check or a timed row asks of an end are answered here, so that one
//! definition decides which values a listing of either form owes the caller of the listing.

use sortnet_network::Order;

/// `End` states which end of a plain sort a top-k function takes the answers from.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum End {
    /// `End::Largest` answers with the `K` largest values of the array of the function.
    Largest,
    /// `End::Smallest` answers with the `K` smallest values of the array of the function.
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

    /// `order` returns the order that the check asks of the network that the check rebuilds: the
    /// ascending form of the op keeps the largest values of the array of the op on the positions
    /// that the store hands back, and the descending form runs the same network with every
    /// compare the other way round.
    pub fn order(self) -> Order {
        match self {
            End::Largest => Order::Ascending,
            End::Smallest => Order::Descending,
        }
    }

    /// `front` returns the position that an ascending sort of `size` values starts the
    /// `kept` answers of `self` at.
    pub fn front(self, size: usize, kept: usize) -> usize {
        match self {
            End::Largest => size - kept,
            End::Smallest => 0,
        }
    }

    /// `nth` returns the position that the row of Rust's own select asks
    /// `select_nth_unstable` to put the value that an ascending sort keeps there, so that
    /// the `kept` answers of `self` stand on one side of the position.
    pub fn nth(self, size: usize, kept: usize) -> usize {
        match self {
            End::Largest => size - kept,
            End::Smallest => kept - 1,
        }
    }

    /// `split` returns the `kept` values of the ascending sort `sorted` that a
    /// function of `self` answers with, and the values beside the `kept` values.
    pub fn split<T>(self, sorted: &[T], kept: usize) -> (&[T], &[T]) {
        match self {
            End::Largest => {
                let (rest, answers) = sorted.split_at(sorted.len() - kept);
                (answers, rest)
            }
            End::Smallest => sorted.split_at(kept),
        }
    }
}
