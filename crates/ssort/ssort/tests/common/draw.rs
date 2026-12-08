//! The three questions a drawn case asks of `Rng`, the one seeded generator of the
//! project (`docs/design-rules.md` rule 12). Every drawer of a command line, a file name
//! or a line of text asks these, so a run of a seed takes the same draws wherever the
//! case was built.

use sortnet_testkit::Rng;

/// `below` returns a draw less than `bound`, or 0 for an empty range.
pub fn below(rng: &mut Rng, bound: usize) -> usize {
    if bound == 0 {
        0
    } else {
        (rng.next_u64() % bound as u64) as usize
    }
}

/// `chance` answers yes on `percent` of the draws.
pub fn chance(rng: &mut Rng, percent: u64) -> bool {
    rng.next_u64() % 100 < percent
}

/// `pick` returns one of `choices`, drawn.
pub fn pick<'a, T>(rng: &mut Rng, choices: &'a [T]) -> &'a T {
    &choices[below(rng, choices.len())]
}
