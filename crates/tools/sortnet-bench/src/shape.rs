//! The input shapes of the long tables `longsort` and `armvqsort`: what the array of a row
//! holds before the sort runs.

use sortnet_testkit::{Element, Order, Rng, sorted};

/// What the array holds before the sort runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    /// Values drawn from the whole range of the type.
    Random,
    /// Values drawn from a few distinct ones, so that copies are common.
    FewDifferent,
    /// The array the reference sort left in ascending order.
    Sorted,
    /// The sorted array reversed.
    Reversed,
    /// The sorted array with one swap of two values for every [`SWAP_EVERY`] values, and
    /// one swap at least. Each swap trades two places drawn at random.
    NearlySorted,
}

impl Shape {
    /// `word` is the name of the shape in the table.
    pub fn word(self) -> &'static str {
        match self {
            Shape::Random => "random",
            Shape::FewDifferent => "few-different",
            Shape::Sorted => "sorted",
            Shape::Reversed => "reversed",
            Shape::NearlySorted => "nearly-sorted",
        }
    }
}

/// The values of a nearly sorted array for each swap of two of the values.
const SWAP_EVERY: usize = 64;

/// `drawn` returns an array a row times: `SIZE` values of `T` drawn from `seed` in the
/// shape the row names. The ordered shapes hold the values that the random shape draws
/// from `seed`, and the sorted and the reversed shape read in the order their names say.
pub fn drawn<T: Element, const SIZE: usize>(seed: u64, shape: Shape) -> [T; SIZE] {
    let mut rng = Rng::new(seed);
    match shape {
        Shape::Random => std::array::from_fn(|_| T::random(&mut rng)),
        Shape::FewDifferent => std::array::from_fn(|_| T::small(&mut rng)),
        Shape::Sorted => sorted(&mut rng, Order::Ascending, T::random),
        Shape::Reversed => sorted(&mut rng, Order::Descending, T::random),
        Shape::NearlySorted => {
            let mut values: [T; SIZE] = sorted(&mut rng, Order::Ascending, T::random);
            for _ in 0..(SIZE / SWAP_EVERY).max(1) {
                let (one, two) = (rng.below(SIZE), rng.below(SIZE));
                values.swap(one, two);
            }
            values
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sortnet_testkit::expected;
    use sortnet_testkit::timing::SEED;

    /// A nearly sorted array holds the values of the sorted array that one seed draws,
    /// and all but a few of the values stand at their places in the sorted array: a swap
    /// moves two values, so at most two values for each swap stand elsewhere.
    #[test]
    fn a_nearly_sorted_array_moves_a_few_values_of_the_sorted_array() {
        let sorted = drawn::<u32, 1_000>(SEED, Shape::Sorted);
        let nearly = drawn::<u32, 1_000>(SEED, Shape::NearlySorted);
        let mut again = nearly;
        again.sort_unstable();
        assert_eq!(
            again, sorted,
            "the nearly sorted array of seed {SEED:#X} holds other values than the sorted one"
        );
        let moved = nearly.iter().zip(&sorted).filter(|(a, b)| a != b).count();
        let swaps = 1_000 / SWAP_EVERY;
        assert!(
            (1..=2 * swaps).contains(&moved),
            "the nearly sorted array of seed {SEED:#X} moved {moved} values, not 1 to {}",
            2 * swaps
        );
    }

    /// The array a row times comes from the seed of the run: one seed draws one array, a
    /// second run of that seed draws the same one, and another seed draws another.
    #[test]
    fn the_timed_array_of_a_row_comes_from_the_seed_of_the_run() {
        let first = drawn::<u32, 64>(SEED, Shape::Random);
        let again = drawn::<u32, 64>(SEED, Shape::Random);
        let other = drawn::<u32, 64>(SEED + 1, Shape::Random);
        assert!(
            first.iter().zip(&again).all(|(&one, &two)| one == two),
            "seed {SEED:#X} drew two arrays of 64 values of u32 that differ"
        );
        assert!(
            !first.iter().zip(&other).all(|(&one, &two)| one == two),
            "seed {SEED:#X} and seed {:#X} drew the same 64 values of u32",
            SEED + 1
        );
    }

    /// The two ordered shapes draw an array that already reads in the order their names
    /// say, which is the array a caller hands a sort that has sorted it before.
    #[test]
    fn the_ordered_shapes_draw_an_array_that_reads_in_their_order() {
        let sorted = drawn::<u32, 64>(SEED, Shape::Sorted);
        assert!(
            sorted.windows(2).all(|pair| pair[0] <= pair[1]),
            "the sorted shape drew 64 values of u32 that do not read in order"
        );
        let reversed = drawn::<u32, 64>(SEED, Shape::Reversed);
        assert!(
            reversed.windows(2).all(|pair| pair[0] >= pair[1]),
            "the reversed shape drew 64 values of u32 that do not read in the other order"
        );
    }

    /// The two ordered shapes hold the values of the random shape of the same seed, in the
    /// order the reference sort gives them, so the three shapes of one seed time the same
    /// values.
    #[test]
    fn the_ordered_shapes_hold_the_random_values_of_their_seed() {
        ordered_shapes_hold_the_random_values::<u32, 64>();
        ordered_shapes_hold_the_random_values::<f64, 1_000>();
    }

    /// `ordered_shapes_hold_the_random_values` checks that rule for `N` values of `T`.
    fn ordered_shapes_hold_the_random_values<T: Element, const N: usize>() {
        let random = drawn::<T, N>(SEED, Shape::Random);
        for (shape, order) in [
            (Shape::Sorted, Order::Ascending),
            (Shape::Reversed, Order::Descending),
        ] {
            let wanted = expected(&random, order);
            let ordered = drawn::<T, N>(SEED, shape);
            assert!(
                ordered.iter().zip(&wanted).all(|(&a, &b)| T::same(a, b)),
                "the {} shape of {N} values does not hold the random values of seed {SEED:#X} \
                 in order",
                shape.word(),
            );
        }
    }
}
