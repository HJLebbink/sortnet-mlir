//! The three questions a drawn case asks of `Rng`, the one seeded generator of the
//! project (`docs/design-rules.md` rule 12). Every drawer of a command line, a file name
//! or a line of text asks these, so a run of a seed takes the same draws wherever the
//! case was built.

use sortnet_testkit::Rng;

/// The multiplier that spreads the index of a case over the whole state of the generator.
const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;

/// `case_rng` returns the generator that draws case `index` of a run of `seed`. The index of
/// the case is mixed into the seed before the generator starts, so the case of one index is a
/// pure function of the seed and that index: a reported case repeats when it is drawn again,
/// whatever the count of cases and the count of workers of the run.
pub fn case_rng(seed: u64, index: u64) -> Rng {
    Rng::new(seed ^ index.wrapping_mul(GOLDEN))
}

/// `below` returns a draw less than `bound`, or 0 for an empty range.
pub fn below(rng: &mut Rng, bound: usize) -> usize {
    rng.below(bound)
}

/// `chance` answers yes on `percent` of the draws.
pub fn chance(rng: &mut Rng, percent: u64) -> bool {
    rng.chance(percent)
}

/// `pick` returns one of `choices`, drawn.
pub fn pick<'a, T>(rng: &mut Rng, choices: &'a [T]) -> &'a T {
    rng.pick(choices)
}
