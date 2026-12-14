//! The seeded random generator that every random check uses
//! (`docs/design-rules.md` rule 12).

/// A SplitMix64 generator. The same seed always gives the same sequence, so a
/// failed random check repeats when it runs again with the seed it reported.
#[derive(Clone, Debug)]
pub struct Rng {
    state: u64,
}

impl Rng {
    /// `new` starts a generator from `seed`.
    pub fn new(seed: u64) -> Rng {
        Rng { state: seed }
    }

    /// `next_u64` returns the next 64 random bits.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// `below` returns a draw less than `bound`, every draw of it equally likely. An empty
    /// range answers 0 without taking a draw, so a caller that hands no choice to draw from
    /// leaves the sequence of the generator untouched.
    pub fn below(&mut self, bound: usize) -> usize {
        let bound = bound as u64;
        if bound == 0 {
            return 0;
        }
        (self.next_u64() % bound) as usize
    }

    /// `chance` answers yes on `percent` of the draws.
    pub fn chance(&mut self, percent: u64) -> bool {
        self.next_u64() % 100 < percent
    }

    /// `pick` returns one of `choices`, drawn. An empty list panics the way an index of 0
    /// into an empty slice panics: a caller that may have nothing to pick from asks
    /// [`Rng::below`] with the count it drew.
    pub fn pick<'a, T>(&mut self, choices: &'a [T]) -> &'a T {
        &choices[self.below(choices.len())]
    }
}

#[cfg(test)]
mod tests {
    use super::Rng;

    /// An empty range answers 0 and leaves the sequence of the generator untouched, so a
    /// draw that found nothing to choose between costs the run nothing.
    #[test]
    fn an_empty_range_is_answered_without_a_draw() {
        let mut quiet = Rng::new(7);
        let mut steady = Rng::new(7);
        assert_eq!(quiet.below(0), 0);
        assert_eq!(quiet.next_u64(), steady.next_u64());
    }

    /// Every bounded draw stays inside the range the caller named.
    #[test]
    fn every_bounded_draw_stays_inside_the_range_it_was_given() {
        let mut rng = Rng::new(0x1234);
        let choices = [1_u8, 2, 3];
        for _ in 0..1_000 {
            assert!(rng.below(4) < 4);
            assert!(choices.contains(rng.pick(&choices)));
        }
    }

    /// A chance answers yes on about the percent it names, on neither side of it by far.
    #[test]
    fn a_chance_answers_on_the_percent_it_names() {
        let mut rng = Rng::new(0xABCD);
        let yes = (0..10_000).filter(|_| rng.chance(25)).count();
        assert!(
            (1_500..3_500).contains(&yes),
            "{yes} of 10 000 draws answered yes"
        );
    }
}
