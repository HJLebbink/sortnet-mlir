//! The sort of 2 to 8 values, and of 2 to 8 keys with the values that move with the keys, on
//! every CPU feature set without a masked move (design decision D21). The values stay in
//! registers from the first load to the last store, and every compare is a select, so no jump
//! depends on a value. The padded sort copies values into an array and back, and
//! each copy waits for the stores before, which costs more time than the sort of so few values.

use std::cell::Cell;
use std::hint::select_unpredictable as select;

use crate::dropin::Order;
use crate::raw::keys_of;
use crate::split::Split;

/// The most values of a network of the module.
pub(crate) const LONGEST: usize = 8;

/// `sort` sorts `keys`, at most [`LONGEST`], in `order`, and moves the value of `values` at the
/// place of each key with the key. A sort without values passes [`LONGEST`] empty tuples.
pub(crate) fn sort<K: Split, V: Copy>(keys: &mut [K], values: &mut [V], order: Order) {
    match order {
        Order::Ascending => sort_by(keys, values, |front, back| back < front),
        Order::Descending => sort_by(keys, values, |front, back| front < back),
    }
}

/// `sort_partial` is [`sort`] for 3, 5, 6 and 7 keys, and declines every other count. A masked
/// AVX-512 listing sorts 4 or 8 keys in less time than a network of the module, and takes more
/// time when the keys leave lanes of the listing empty.
#[cfg(sortnet_asm_x86)]
pub(crate) fn sort_partial<K: Split, V: Copy>(
    keys: &mut [K],
    values: &mut [V],
    order: Order,
) -> bool {
    let partial = matches!(keys.len(), 3 | 5..=7);
    if partial {
        sort(keys, values, order);
    }
    partial
}

/// `sort_by` is [`sort`] in the order of `wrong`, which returns whether two keys have to change
/// places.
#[inline]
fn sort_by<K: Split, V: Copy>(
    keys: &mut [K],
    values: &mut [V],
    wrong: impl Fn(K::Key, K::Key) -> bool,
) {
    let values = &mut values[..keys.len()];
    let keys = Cell::from_mut(keys_of(keys)).as_slice_of_cells();
    let values = Cell::from_mut(values).as_slice_of_cells();
    network(
        keys.len(),
        |place| (K::turn(keys[place].get()), values[place].get()),
        |front, back| {
            let wrong = wrong(front.0, back.0);
            (
                (
                    select(wrong, back.0, front.0),
                    select(wrong, back.1, front.1),
                ),
                (
                    select(wrong, front.0, back.0),
                    select(wrong, front.1, back.1),
                ),
            )
        },
        |place, (key, value)| {
            keys[place].set(K::turn(key));
            values[place].set(value);
        },
    );
}

/// `networks!` writes the function of the sorting networks: one line per count of items, with
/// the two places of every compare.
macro_rules! networks {
    ($($count:literal: $([$front:literal $back:literal])*;)*) => {
        /// `network` sorts `count` items with the sorting network of the count. `load` returns
        /// the item of a place, `exchange` returns two items in order, and `store` writes the
        /// item of a place.
        #[inline(always)]
        fn network<T: Copy>(
            count: usize,
            load: impl Fn(usize) -> T,
            exchange: impl Fn(T, T) -> (T, T),
            store: impl Fn(usize, T),
        ) {
            match count {
                0 | 1 => {}
                $($count => {
                    let mut items: [T; $count] = std::array::from_fn(load);
                    $((items[$front], items[$back]) = exchange(items[$front], items[$back]);)*
                    for (place, item) in items.into_iter().enumerate() {
                        store(place, item);
                    }
                })*
                count => unreachable!("no network sorts {count} items"),
            }
        }
    };
}

networks! {
    2: [0 1];
    3: [0 2] [0 1] [1 2];
    4: [0 2] [1 3] [0 1] [2 3] [1 2];
    5: [0 3] [1 4] [0 2] [1 3] [0 1] [2 4] [1 2] [3 4] [2 3];
    6: [0 5] [1 3] [2 4] [1 2] [3 4] [0 3] [2 5] [0 1] [2 3] [4 5] [1 2] [3 4];
    7: [0 6] [2 3] [4 5] [0 2] [1 4] [3 6] [0 1] [2 5] [3 4] [1 2] [4 6] [2 3] [4 5] [1 2] [3 4] [5 6];
    8: [0 2] [1 3] [4 6] [5 7] [0 4] [1 5] [2 6] [3 7] [0 1] [2 3] [4 5] [6 7] [2 4] [3 5] [1 4]
       [3 6] [1 2] [3 4] [5 6];
}

#[cfg(test)]
mod tests {
    use sortnet_testkit::timing::SEED;
    use sortnet_testkit::{Element, Rng};

    use super::{LONGEST, sort};
    use crate::dropin::Order;
    use crate::shapes::check_shapes;
    use crate::split::Split;

    /// `check` sorts every shape of input of every length in both orders.
    fn check<T: Element + Split>() {
        let mut rng = Rng::new(SEED);
        for order in [Order::Ascending, Order::Descending] {
            for length in 0..=LONGEST {
                check_shapes::<T>(&mut rng, length, order, |values, order| {
                    sort(values, &mut [(); LONGEST], order);
                    true
                });
            }
        }
    }

    #[test]
    fn every_short_length_sorts_like_the_reference() {
        macro_rules! every_type { ($($ty:ty)*) => { $(check::<$ty>();)* }; }
        every_type!(u8 i8 u16 i16 u32 i32 u64 i64 f32 f64);
    }

    /// A network that sorts every input of zeros and ones sorts every input. The value beside a key
    /// is the place of the key in the input, so every value has to lead back to the key that
    /// entered beside the value.
    #[test]
    fn every_network_sorts_every_input_of_zeros_and_ones_and_keeps_every_pair() {
        for length in 2..=LONGEST {
            for bits in 0..1_u32 << length {
                let input: Vec<u32> = (0..length).map(|place| bits >> place & 1).collect();
                let (mut keys, mut places) = (input.clone(), Vec::from_iter(0..length));
                sort(&mut keys, &mut places, Order::Ascending);
                assert!(keys.is_sorted(), "{length} keys from {bits:b}");
                let found: Vec<u32> = places.iter().map(|&place| input[place]).collect();
                assert_eq!(found, keys, "{length} pairs from {bits:b}");
                places.sort_unstable();
                assert!(
                    places.iter().copied().eq(0..length),
                    "{length} pairs from {bits:b}"
                );
            }
        }
    }
}
