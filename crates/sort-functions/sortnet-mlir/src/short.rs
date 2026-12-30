//! The sort of 2 to 8 values, and of 2 to 8 keys with the values that move with the keys (design
//! decision D21). The values stay in registers from the first load to the last store, and every
//! compare is a select, so no jump depends on a value. The padded sort copies values into an
//! array and back, and each copy waits for the stores before, which costs more time than the
//! sort of so few values.
//!
//! The way to the network takes as much time as the network, so [`sort_few`] stands in front of
//! every question about the processor, and one jump through a table leads to the function of the
//! count.

use std::cell::Cell;
use std::hint::select_unpredictable as select;
use std::marker::PhantomData;

use crate::dropin::Order;
use crate::raw::{either, keys_of};
use crate::split::Split;

/// The most values of a network of the module.
pub(crate) const LONGEST: usize = 8;

/// The fewest values alone that [`sort_count`] first reads for the order. A network of fewer
/// values takes no more time than the read. Pairs get no read, because Rust's sort of pairs
/// takes more time than the network also on pairs in order.
const CHECKED: usize = 5;

/// `sort` sorts `keys`, at most [`LONGEST`], in `order`, and moves the value of `values` at the
/// place of each key with the key. A sort without values passes empty tuples.
pub(crate) fn sort<K: Split, V: Copy>(keys: &mut [K], values: &mut [V], order: Order) {
    sort_in(keys, values, order);
}

/// `sort_in` is [`sort`], which the compiler builds into the function of the caller.
#[inline(always)]
fn sort_in<K: Split, V: Copy>(keys: &mut [K], values: &mut [V], order: Order) {
    match order {
        Order::Ascending => sort_by(keys, values, |front, back| back < front),
        Order::Descending => sort_by(keys, values, |front, back| front < back),
    }
}

/// `sort_few` is [`sort`] for a slice of any length but 0 and 1, and returns whether the slice
/// has at most [`LONGEST`] keys. The compiler builds the sort of 2 keys into the function of the
/// caller, because a call takes more time than the one compare.
#[inline(always)]
pub(crate) fn sort_few<K: Split, V: Copy>(keys: &mut [K], values: &mut [V], order: Order) -> bool {
    let count = keys.len();
    if count == 2 {
        sort_in(keys, values, order);
        return true;
    }
    let counts = match order {
        Order::Ascending => &Counts::<K, V>::ASCENDING,
        Order::Descending => &Counts::<K, V>::DESCENDING,
    };
    counts.get(count).is_some_and(|sort| {
        sort(keys, values);
        true
    })
}

/// `Counts` holds one function per count of keys and order.
struct Counts<K, V>(PhantomData<(K, V)>);

/// `counts!` writes the functions of one order. [`sort_few`] calls no function for fewer than 3
/// keys.
macro_rules! counts {
    ($rises:literal) => {
        [
            |_, _| (),
            |_, _| (),
            |_, _| (),
            sort_count::<K, V, 3, $rises>,
            sort_count::<K, V, 4, $rises>,
            sort_count::<K, V, 5, $rises>,
            sort_count::<K, V, 6, $rises>,
            sort_count::<K, V, 7, $rises>,
            sort_count::<K, V, 8, $rises>,
        ]
    };
}

/// `Count` sorts one count of keys and values.
type Count<K, V> = fn(&mut [K], &mut [V]);

impl<K: Split, V: Copy> Counts<K, V> {
    const ASCENDING: [Count<K, V>; LONGEST + 1] = counts!(true);
    const DESCENDING: [Count<K, V>; LONGEST + 1] = counts!(false);
}

/// `sort_count` is [`sort`] of `N` keys, ascending with `RISES`. Each count has a separate
/// function, so a call saves and restores the registers of that count alone.
fn sort_count<K: Split, V: Copy, const N: usize, const RISES: bool>(
    keys: &mut [K],
    values: &mut [V],
) {
    let order = if RISES {
        Order::Ascending
    } else {
        Order::Descending
    };
    let keys: &mut [K; N] = keys
        .try_into()
        .expect("the table holds one function per count");
    let alone = size_of::<V>() == 0;
    if alone && N >= CHECKED && stands(keys_of(keys), order, K::turn) {
        return;
    }
    // A masked listing sorts 8 values in less time than the network. Fewer values leave lanes of
    // the listing empty.
    #[cfg(sortnet_asm_x86)]
    if alone
        && N == LONGEST
        && let Some(cpu) = crate::dropin::avx512()
        && K::sort_generated(cpu, keys, order)
    {
        return;
    }
    sort_in(keys, &mut values[..N], order);
}

/// `stands` returns whether `keys` stands in `order`, with one jump for all compares. Rust's sort
/// reads such a slice once, which takes less time than a network.
#[inline(always)]
fn stands<K: Ord + Copy>(keys: &[K], order: Order, turn: impl Fn(K) -> K) -> bool {
    let mut wrong = false;
    for pair in keys.windows(2) {
        let (front, back) = (turn(pair[0]), turn(pair[1]));
        wrong |= match order {
            Order::Ascending => back < front,
            Order::Descending => front < back,
        };
    }
    !either(wrong, false)
}

/// `sort_by` is [`sort`] in the order of `wrong`, which returns whether two keys have to change
/// places.
#[inline(always)]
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

    use super::{LONGEST, sort_few};
    use crate::dropin::Order;
    use crate::shapes::check_shapes;
    use crate::split::Split;

    /// `check` sorts every shape of input of every length in both orders.
    fn check<T: Element + Split>() {
        let mut rng = Rng::new(SEED);
        for order in [Order::Ascending, Order::Descending] {
            for length in 2..=LONGEST {
                check_shapes::<T>(&mut rng, length, order, |values, order| {
                    sort_few(values, &mut [(); LONGEST], order)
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
        for length in 3..=LONGEST {
            for bits in 0..1_u32 << length {
                let input: Vec<u32> = (0..length).map(|place| bits >> place & 1).collect();
                let (mut keys, mut places) = (input.clone(), Vec::from_iter(0..length));
                assert!(sort_few(&mut keys, &mut places, Order::Ascending));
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
