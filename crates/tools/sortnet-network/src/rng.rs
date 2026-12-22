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

    /// `below` returns a draw less than `bound`, every draw of it equally likely. The
    /// range has to hold a value, so a `bound` of 0 panics.
    pub fn below(&mut self, bound: usize) -> usize {
        (self.next_u64() % bound as u64) as usize
    }

    /// `pick` returns one of `choices`, drawn. An empty list panics the way an index of 0
    /// into an empty slice panics: a caller that may have nothing to pick from asks
    /// [`Rng::below`] with the count it drew.
    pub fn pick<'a, T>(&mut self, choices: &'a [T]) -> &'a T {
        &choices[self.below(choices.len())]
    }

    /// `shuffle` puts `items` in a drawn order, every order as likely as another.
    pub fn shuffle<T>(&mut self, items: &mut [T]) {
        for last in (1..items.len()).rev() {
            items.swap(last, self.below(last + 1));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Rng;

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

    /// A shuffle keeps every item, and one seed gives one order.
    #[test]
    fn a_shuffle_keeps_every_item() {
        let shuffled = |seed: u64| {
            let mut items: Vec<usize> = (0..100).collect();
            Rng::new(seed).shuffle(&mut items);
            items
        };
        let mut sorted = shuffled(0x5EED);
        assert_eq!(sorted, shuffled(0x5EED));
        assert_ne!(sorted, shuffled(0x5EEE), "seeds 0x5EED and 0x5EEE");
        sorted.sort_unstable();
        assert_eq!(sorted, (0..100).collect::<Vec<_>>());
    }
}
