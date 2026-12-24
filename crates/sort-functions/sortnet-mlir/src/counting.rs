//! The counting sort of the drop-in sort of design decision D21: above the largest
//! generated listing, a slice of `u8` or `i8` goes to a histogram of the whole key
//! space of the type of the slice, and to one run of equal values per value the slice
//! holds.
//!
//! The histogram counts how many copies of each value the slice holds, so the runs
//! write the answer straight out of the counters. The read of the slice is the
//! histogram, and the write of the slice is the runs, which leaves no third pass over
//! the values and no compare of one value with another. The counters stand on the stack
//! of the call, and the sort allocates nothing.
//!
//! The code is portable Rust. No compress instruction reaches a value of 8 bits, so no
//! capability token stands behind the counting sort, and every processor counts the two
//! types of 8 bits (`docs/design-rules.md` rule 10).

use std::ops::AddAssign;

use crate::dropin::{LARGEST_GENERATED, Order};

/// The count of distinct values of a type of 8 bits, which is the count of counters one
/// bank of the histogram of the type needs, and the stride from one bank to the next.
const COUNTERS: usize = 1 << 8;

/// The banks of counters over which the histogram of a long slice spreads the
/// increments.
const BANKS: usize = 8;

/// The shortest slice that the histogram counts with [`BANKS`] banks of counters. A
/// shorter slice uses one bank.
///
/// The banks cost 8 kilobytes of counters on the stack and a pass that adds the banks
/// together. The add pass runs over every key from the lowest to the highest key that
/// the slice holds. The banks pay for the add pass when a key repeats. With one bank,
/// each increment of a repeated key waits for the store that came before. With the
/// banks, [`BANKS`] other increments stand between two increments of one counter.
///
/// The times come from the Intel Xeon w5-2455X, in one process pinned to one logical
/// processor. Two builds of one tree that differ in the `BANKS_FROM` constant alone run
/// one behind the other in one window. "Less time" and "more time" compare the banks
/// with one bank.
///
/// - `i8` with a few distinct values: 15.3 to 17.6 % less time at every size from 2,000
///   to 3,500 values. At 2,000 values the banks take 1,285 ns and one bank takes 1,524
///   ns.
/// - `u8`: 1.5 to 10.6 % less time from 2,500 values, for random values and for a few
///   distinct values.
/// - Random values: `i8` takes 0.7 to 4.6 % more time from 2,000 to 3,000 values. Below
///   2,000 values both types take 8.6 to 18.8 % more time.
/// - `u8` with a few distinct values at both ends of the key space, such as 0 to 3 and
///   252 to 255: the pass that adds the banks then runs over all 256 keys of every bank.
///   At 1,000 values the banks take 965 ns and one bank takes 756 ns, which is 27.6 %
///   more time.
/// - Above the sizes measured here the banks are cheaper. The banks take 11 to 22 % out
///   of the time per value at 10,000 values, and 19 to 69 % at 100,000 and at a million
///   values.
///
/// The switch stands at the size with the smallest largest loss. The loss of a slice is
/// the extra time the slice takes on the side of the switch where the slice falls,
/// against the faster of the two tables. At 2,000 values the largest loss is 12.8 %: an
/// `i8` slice of 1,000 values with a few distinct values takes 716 ns with one bank and
/// 635 ns with the banks. A switch at 1,000 values would cost 27.6 % for a `u8` slice of
/// that kind. A switch at 2,500 values would cost 18.6 % for an `i8` slice of 2,000
/// values of that kind.
///
/// A slice that already reads in order never reaches the histogram, because the `order`
/// module settles the slice first. The shapes in order therefore do not decide the switch.
const BANKS_FROM: usize = 2_000;

/// `Counted` is the element type of [`Counted::sort`]. The two types of 8 bits have the
/// counting sort. Above the two types, a type holds too many distinct values for one
/// table of counters to stand on the stack of a caller, so the long slices of the types
/// go to the split rounds or to Rust's sort instead.
pub(crate) trait Counted: Copy {
    /// `sort` sorts `values` with the counting sort in `order` and returns whether the
    /// counting sort ran. The method declines a slice that a generated listing already
    /// holds, and declines a type that has no counting sort.
    fn sort(values: &mut [Self], order: Order) -> bool {
        let _ = (values, order);
        false
    }
}

/// `Key` is a type of 8 bits that the histogram counts: the mapping from a value to the
/// place of the value in the key space of [`COUNTERS`] keys, and the inverse mapping.
trait Key: Copy {
    /// `key` returns the place of `self` in the order of the type, from `0` to one below
    /// [`COUNTERS`].
    fn key(self) -> usize;

    /// `value` returns the value whose key is `key`.
    fn value(key: usize) -> Self;
}

/// `Counter` is the integer of one counter of the histogram: `u32` for a slice whose length fits
/// 32 bits, and `u64` for a longer slice, which can hold more copies of one value than a `u32`
/// counts.
trait Counter: Copy + AddAssign + From<u8> + Into<u64> {}

impl Counter for u32 {}
impl Counter for u64 {}

/// `counted!` writes the [`Counted`] and [`Key`] impls of one type of 8 bits: the key of
/// a value, which is the bits of the value in the order of the type, and the runs that
/// write the slice back.
///
/// `$key` maps a value to the place of the value in the order of the type, and `$value`
/// is the inverse mapping, which for a signed type flips the sign bit so that the order
/// of the keys is the order of the type.
macro_rules! counted {
    ($ty:ty, $key:expr, $value:expr) => {
        impl Key for $ty {
            fn key(self) -> usize {
                ($key)(self)
            }

            fn value(key: usize) -> Self {
                ($value)(key)
            }
        }

        impl Counted for $ty {
            fn sort(values: &mut [Self], order: Order) -> bool {
                if values.len() <= LARGEST_GENERATED {
                    return false;
                }
                // One bank of counters is a kilobyte and is the cheaper table of a
                // slice short enough that the histogram of the slice does not pay for
                // the extra banks.
                if values.len() < BANKS_FROM {
                    let mut counters = [0u32; COUNTERS];
                    histogram_and_runs::<Self, u32, 1>(values, &mut counters, order);
                } else if u32::try_from(values.len()).is_ok() {
                    let mut counters = [0u32; COUNTERS * BANKS];
                    histogram_and_runs::<Self, u32, BANKS>(values, &mut counters, order);
                } else {
                    wide_histogram_and_runs(values, order);
                }
                true
            }
        }
    };
}

counted!(u8, |value: u8| value as usize, |key: usize| key as u8);
counted!(
    i8,
    |value: i8| ((value as u8) ^ 0x80) as usize,
    |key: usize| ((key as u8) ^ 0x80) as i8
);

/// The eight types the counting sort does not take, whose long slices the split rounds of
/// the `qsort` module or Rust's sort finish.
impl Counted for u16 {}
impl Counted for i16 {}
impl Counted for u32 {}
impl Counted for i32 {}
impl Counted for u64 {}
impl Counted for i64 {}
impl Counted for f32 {}
impl Counted for f64 {}

/// `wide_histogram_and_runs` is [`histogram_and_runs`] for a slice whose length does not fit 32
/// bits. The function stands alone, so the wide counters take no room on the stack of the sort
/// of a shorter slice.
#[cold]
#[inline(never)]
fn wide_histogram_and_runs<T: Key>(values: &mut [T], order: Order) {
    let mut counters = [0u64; COUNTERS * BANKS];
    histogram_and_runs::<T, u64, BANKS>(values, &mut counters, order);
}

/// `histogram_and_runs` counts what `values` holds of each key and writes the answer
/// back over the slice as one run of equal values per key the slice holds, the smallest
/// key first for an ascending order. `counters` holds `BANKS` banks of [`COUNTERS`]
/// counters, and a counter of type `C` holds the length of the slice.
fn histogram_and_runs<T: Key, C: Counter, const BANKS: usize>(
    values: &mut [T],
    counters: &mut [C],
    order: Order,
) {
    debug_assert_eq!(
        counters.len(),
        BANKS * COUNTERS,
        "the table holds {BANKS} banks of the keys of {}",
        std::any::type_name::<T>()
    );
    let (low, high) = histogram::<T, C, BANKS>(values, counters);
    // The banks count the places of the slice that are BANKS apart from one another, so
    // the count of one key is the sum of the counters of the key in every bank.
    for key in low..=high {
        let mut count = counters[key];
        for bank in 1..BANKS {
            count += counters[bank * COUNTERS + key];
        }
        counters[key] = count;
    }
    let mut at = 0;
    match order {
        Order::Ascending => {
            for key in low..=high {
                at = run(values, counters, key, at);
            }
        }
        Order::Descending => {
            for key in (low..=high).rev() {
                at = run(values, counters, key, at);
            }
        }
    }
    debug_assert_eq!(
        at,
        values.len(),
        "the runs left the last place of the slice unwritten"
    );
}

/// `histogram` counts how many values of `values` hold each key, into `BANKS` banks of
/// counters, and returns the lowest and the highest key the slice holds.
///
/// The values of one bank are the values whose place in the slice differs by a multiple
/// of `BANKS`, so a value that repeats reaches one counter only every `BANKS` values.
/// The load and the store of the counter then stand behind `BANKS` other increments
/// rather than behind none, which is where a histogram of random values spends the
/// time. The two keys the ends of the slice reach let the runs skip the counters of the
/// values the slice does not hold.
fn histogram<T: Key, C: Counter, const BANKS: usize>(
    values: &[T],
    counters: &mut [C],
) -> (usize, usize) {
    let mut low = COUNTERS - 1;
    let mut high = 0;
    let mut at = 0;
    while at + BANKS <= values.len() {
        // The code reads the values of a round before counting any value of the round,
        // so the increments of one round stand apart from one another.
        let mut keys = [0usize; BANKS];
        for (bank, key) in keys.iter_mut().enumerate() {
            *key = values[at + bank].key();
        }
        for bank in 0..BANKS {
            counters[bank * COUNTERS + keys[bank]] += C::from(1);
            low = low.min(keys[bank]);
            high = high.max(keys[bank]);
        }
        at += BANKS;
    }
    while at < values.len() {
        let key = values[at].key();
        counters[(at % BANKS) * COUNTERS + key] += C::from(1);
        low = low.min(key);
        high = high.max(key);
        at += 1;
    }
    (low, high)
}

/// `run` writes the copies that `counters` counted for `key` at place `at` of `values`,
/// and returns the place behind the last copy.
fn run<T: Key, C: Counter>(values: &mut [T], counters: &[C], key: usize, at: usize) -> usize {
    let copies: u64 = counters[key].into();
    let copies = copies as usize;
    if copies == 0 {
        return at;
    }
    values[at..at + copies].fill(T::value(key));
    at + copies
}

#[cfg(test)]
mod tests {
    use sortnet_testkit::timing::SEED;
    use sortnet_testkit::{Element, Rng};

    use super::*;
    use crate::shapes::check_shapes;

    /// The counting sort answers as `sort_unstable` does at every length of both
    /// tables: the lengths of one bank of counters, the lengths beside the switch to
    /// [`BANKS`] banks, and the lengths above the switch, from every shape of input.
    #[test]
    fn the_counting_sort_sorts_the_two_types_as_rusts_sort_does_at_every_table() {
        let mut rng = Rng::new(SEED);
        let lengths = (LARGEST_GENERATED + 1..=1_100)
            .chain([BANKS_FROM - 1, BANKS_FROM, BANKS_FROM + 1])
            .chain([5_000, 65_536, 1_000_000]);
        for length in lengths {
            for order in [Order::Ascending, Order::Descending] {
                check_shapes(&mut rng, length, order, <u8 as Counted>::sort);
                check_shapes(&mut rng, length, order, <i8 as Counted>::sort);
            }
        }
    }

    /// The table of 64-bit counters sorts as `sort_unstable` does. A slice that needs the table
    /// takes more than 4 GiB of memory, so the check calls the function of the table with short
    /// slices.
    #[test]
    fn the_table_of_wide_counters_sorts_as_rusts_sort_does() {
        fn wide<T: Key>(values: &mut [T], order: Order) -> bool {
            wide_histogram_and_runs(values, order);
            true
        }
        let mut rng = Rng::new(SEED);
        for length in [1, 7, 513, 5_000] {
            for order in [Order::Ascending, Order::Descending] {
                check_shapes(&mut rng, length, order, wide::<u8>);
                check_shapes(&mut rng, length, order, wide::<i8>);
            }
        }
    }

    /// The histogram counts every value of the slice into one bank of the histogram,
    /// whatever the count of banks, and names the two keys the ends of the slice reach.
    fn check_histogram<T: Key + Element, const BANKS: usize>(length: usize) {
        let mut rng = Rng::new(SEED + length as u64);
        let values: Vec<T> = (0..length).map(|_| T::small(&mut rng)).collect();
        let mut counters = vec![0u32; BANKS * COUNTERS];
        let (low, high) = histogram::<T, u32, BANKS>(&values, &mut counters);
        let counted: u32 = counters.iter().sum();
        assert_eq!(
            counted as usize,
            length,
            "the histogram of {length} values of {} over {BANKS} banks lost or made a \
             value (seed {SEED:#X})",
            std::any::type_name::<T>(),
        );
        let wanted_low = values.iter().map(|&value| value.key()).min().unwrap();
        let wanted_high = values.iter().map(|&value| value.key()).max().unwrap();
        assert_eq!(
            (low, high),
            (wanted_low, wanted_high),
            "the histogram of {length} values of {} over {BANKS} banks named the wrong \
             ends (seed {SEED:#X})",
            std::any::type_name::<T>(),
        );
    }

    /// Both tables of the histogram count every value once, for both 8-bit types.
    #[test]
    fn the_histogram_counts_every_value_once_and_names_the_two_ends_of_the_order() {
        for length in [513usize, 1_000, 4_099] {
            check_histogram::<u8, 1>(length);
            check_histogram::<u8, BANKS>(length);
            check_histogram::<i8, 1>(length);
            check_histogram::<i8, BANKS>(length);
        }
    }
}
