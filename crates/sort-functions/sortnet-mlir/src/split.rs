//! The drop-in sort of a slice that no generated function of the `padded` module holds (design
//! decision D21): [`sort`] splits the slice around pivots until a generated function holds
//! each part. The `blocks` module holds the split of each feature set.

use crate::blocks::Splits;
use crate::dropin::{Order, SortElement};
use crate::order;
use crate::padded::PaddedSort;
use crate::raw::keys_of;

/// The splits of one part before a sort without splits takes the part over: Rust's sort for keys
/// alone, and [`heapsort`] for keys with values. Every split reads the whole part, so without a
/// limit, pivots that split badly would cost a time that grows with the square of the length.
const SPLIT_LIMIT: usize = 64;

/// The values that a pivot is the middle of. Every feature set sorts as many with one function.
const SAMPLES: usize = 16;

/// `Split` is an element type whose long slices are split. The splits compare integer keys.
pub(crate) trait Split: SortElement {
    /// The integer type of the keys, which has the size and the alignment of the element type.
    type Key: SortElement + Ord;

    /// `turn` returns the key of the element with the bits of `key`. The keys stand in the
    /// order of the elements, which is the order of `total_cmp` for a float (design decision
    /// D3). The `turn` of a key returns the bits of the element.
    fn turn(key: Self::Key) -> Self::Key;
}

/// `split_types!` writes the [`Split`] of each element type from the type and the function of
/// the keys.
macro_rules! split_types {
    ($($ty:ident as $key:ident, $turn:expr;)*) => {$(
        impl Split for $ty {
            type Key = $key;
            #[inline(always)]
            fn turn(key: $key) -> $key {
                const { assert!(size_of::<$ty>() == size_of::<$key>()) };
                let turn: fn($key) -> $key = $turn;
                turn(key)
            }
        }
    )*};
}

split_types! {
    u8 as u8, |key| key;
    i8 as i8, |key| key;
    u16 as u16, |key| key;
    i16 as i16, |key| key;
    u32 as u32, |key| key;
    i32 as i32, |key| key;
    u64 as u64, |key| key;
    i64 as i64, |key| key;
    f32 as i32, |key| key ^ ((key >> 31) as u32 >> 1) as i32;
    f64 as i64, |key| key ^ ((key >> 63) as u64 >> 1) as i64;
}

/// `sort` sorts `values` in `order` with the generated functions of the feature set that `cpu`
/// proves. A generated function takes each part of at most `longest` values. The splits carry
/// one `()` per value, and a vector of `()` allocates nothing.
pub(crate) fn sort<Cpu: Splits<T::Key>, T: Split<Key: PaddedSort<Cpu>>>(
    cpu: Cpu,
    values: &mut [T],
    order: Order,
    longest: usize,
) {
    let mut carried = vec![(); values.len()];
    turned(cpu, values, &mut carried, order, |keys, carried| {
        rounds(cpu, keys, carried, longest, 0, None, |keys, _| {
            let sorted = T::Key::sort(cpu, keys, Order::Ascending);
            assert!(sorted, "a generated function holds {longest} values");
        });
        false
    });
}

/// `turned` sorts `values` in `order` with `sort`, which sorts the keys of the values in
/// ascending order and moves the elements of `carried` with the keys. `sort` may answer that the
/// keys already stand in the requested order, in which case the two slices stand where the
/// slices have to stand and a descending order needs no reversal.
pub(crate) fn turned<Cpu: Splits<T::Key>, T: Split, V>(
    cpu: Cpu,
    values: &mut [T],
    carried: &mut [V],
    order: Order,
    sort: impl FnOnce(&mut [T::Key], &mut [V]) -> bool,
) {
    let keys = keys_of(values);
    cpu.turn(keys, T::turn);
    let ordered = sort(keys, carried);
    cpu.turn(keys, T::turn);
    if order == Order::Descending && !ordered {
        keys.reverse();
        carried.reverse();
    }
}

/// `rounds` sorts `keys`, a part that `splits` splits have made, in ascending order and moves
/// every value of `values` with the key at the place of the value. `finish` sorts a part of at
/// most `longest` keys in the same way. `floor` is the pivot in front of the part, and no key of
/// the part is below `floor`.
pub(crate) fn rounds<Cpu: Splits<K>, K: Ord + PaddedSort<Cpu>, V: Copy>(
    cpu: Cpu,
    mut keys: &mut [K],
    mut values: &mut [V],
    longest: usize,
    splits: usize,
    mut floor: Option<K>,
    finish: impl Fn(&mut [K], &mut [V]) + Copy,
) {
    for splits in splits..SPLIT_LIMIT {
        if order::rises(keys) {
            return;
        }
        if keys.len() <= longest {
            finish(keys, values);
            return;
        }
        let pivot = pivot(cpu, keys, floor);
        if floor == Some(pivot) {
            // No key is below the pivot, so the copies of the pivot are in place in front.
            let copies = cpu.split::<true, V>(keys, values, pivot);
            (keys, values) = (&mut keys[copies..], &mut values[copies..]);
            continue;
        }
        let below = cpu.split::<false, V>(keys, values, pivot);
        let (front, back) = keys.split_at_mut(below);
        let (carried, behind) = values.split_at_mut(below);
        let (splits, over) = (splits + 1, Some(pivot));
        // The call takes the shorter part, so every nested call has at most half the keys.
        if front.len() < back.len() {
            rounds(cpu, front, carried, longest, splits, floor, finish);
            (keys, values, floor) = (back, behind, over);
        } else {
            rounds(cpu, back, behind, longest, splits, over, finish);
            (keys, values) = (front, carried);
        }
    }
    #[cfg(test)]
    tests::AT_THE_LIMIT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if size_of::<V>() == 0 {
        keys.sort_unstable();
    } else {
        heapsort(keys, values);
    }
}

/// `heapsort` sorts `keys` in ascending order and moves every value with the key at the place of
/// the value. The function allocates nothing, and no input makes the time grow with the square
/// of the length.
fn heapsort<K: Ord, V>(keys: &mut [K], values: &mut [V]) {
    let count = keys.len();
    // The first steps build the heap from the last parent on, and each step behind the first
    // steps moves the largest key of the heap to the end.
    for step in (0..count + count / 2).rev() {
        let (mut parent, end) = if step >= count {
            (step - count, count)
        } else {
            keys.swap(0, step);
            values.swap(0, step);
            (0, step)
        };
        while let Some(child) =
            (2 * parent + 1..end.min(2 * parent + 3)).max_by_key(|&at| &keys[at])
            && keys[parent] < keys[child]
        {
            keys.swap(parent, child);
            values.swap(parent, child);
            parent = child;
        }
    }
}

/// `pivot` returns the middle of [`SAMPLES`] keys that stand at even distances in `keys`. Where
/// the middle is the smallest key of the sample, the next larger key of the sample is the pivot. A
/// split at the smallest key of a part moves no key to the front, and one split at the larger of
/// two keys sorts a part that holds the two keys alone. A middle that equals `floor` stays the
/// pivot, because [`rounds`] then brings every copy of `floor` to the front.
fn pivot<Cpu, K: Ord + PaddedSort<Cpu>>(cpu: Cpu, keys: &[K], floor: Option<K>) -> K {
    let step = keys.len() / SAMPLES;
    let mut samples: [K; SAMPLES] = std::array::from_fn(|place| keys[step * place + step / 2]);
    let sorted = K::sort(cpu, &mut samples, Order::Ascending);
    assert!(sorted, "a generated function holds {SAMPLES} values");
    let middle = samples[SAMPLES / 2];
    let mut upper = samples[SAMPLES / 2..].iter();
    match upper.find(|key| **key > samples[0]) {
        Some(larger) if floor != Some(middle) => *larger,
        _ => middle,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

    use sortnet_testkit::guard::{Edge, Pages};
    use sortnet_testkit::timing::SEED;
    use sortnet_testkit::{Element, Rng, expected};

    use super::{SAMPLES, SPLIT_LIMIT, heapsort, pivot, rounds, sort};
    use crate::dropin::Order;
    use crate::padded::{First, PaddedLengths, Second};
    use crate::shapes::check_shapes;

    /// The parts that reached [`SPLIT_LIMIT`] splits, over every thread of a test run.
    pub(super) static AT_THE_LIMIT: AtomicU32 = AtomicU32::new(0);

    /// The two orders of every check.
    const ORDERS: [Order; 2] = [Order::Ascending, Order::Descending];

    /// `every_type!` runs one check for the ten element types on the feature set `$cpu`, where
    /// the processor has the feature set.
    macro_rules! every_type {
        ($check:ident, $cpu:ty) => {
            if <$cpu>::detect().is_some() {
                every_type!($check, $cpu, u8 i8 u16 i16 u32 i32 u64 i64 f32 f64);
            }
        };
        ($check:ident, $cpu:ty, $($ty:ty)*) => {
            $($check::<$ty>(|values, order| {
                let cpu = <$cpu>::detect().expect("the processor has the feature set");
                // The rounds sort every type, so a type without parts gets the longest length.
                let longest = *<$ty as PaddedLengths<$cpu>>::LENGTHS.end();
                let part = <$ty as PaddedLengths<$cpu>>::PARTS.unwrap_or(longest);
                sort(cpu, values, order, part);
                true
            });)*
        };
    }

    /// `check_lengths` sorts slices from every shape of input: the lengths around the longest
    /// parts of the types, and three long slices.
    fn check_lengths<T: Element>(sort: fn(&mut [T], Order) -> bool) {
        let mut rng = Rng::new(SEED);
        let around = [0..=3, 60..=70, 125..=135, 250..=260, 505..=530];
        let long = [1_000, 4_097, 30_000];
        for order in ORDERS {
            for length in around.iter().cloned().flatten().chain(long) {
                check_shapes(&mut rng, length, order, sort);
            }
        }
    }

    /// `check_edges` sorts a slice at both edges of a room between two reserved pages, so an
    /// access outside the slice at the edge stops the run, and compares the bytes at the other
    /// side of the slice.
    fn check_edges<T: Element>(sort: fn(&mut [T], Order) -> bool) {
        let mut rng = Rng::new(SEED);
        for edge in [Edge::Start, Edge::End] {
            let mut pages = Pages::reserve_beside::<T>(4_097, edge);
            for (order, length) in ORDERS.into_iter().zip([1_000, 4_097]) {
                let input: Vec<T> = (0..length).map(|_| T::random(&mut rng)).collect();
                pages.check_sort(edge, "random", &input, order, sort);
            }
        }
    }

    /// `check_limit!` sorts random keys alone and with values on the feature set `$cpu` in rounds
    /// that have one split left, where the processor has the feature set.
    macro_rules! check_limit {
        ($cpu:ty) => {
            if let Some(cpu) = <$cpu>::detect() {
                let mut rng = Rng::new(SEED);
                let input: Vec<u32> = (0..2_000).map(|_| u32::random(&mut rng)).collect();
                let wanted = expected(&input, Order::Ascending);
                let before = AT_THE_LIMIT.load(Relaxed);
                let (mut keys, mut units) = (input.clone(), vec![(); input.len()]);
                let last = SPLIT_LIMIT - 1;
                rounds(cpu, &mut keys, &mut units, 64, last, None, |keys, _| {
                    keys.sort_unstable();
                });
                assert_eq!(keys, wanted);
                // The value of a key is the key with every bit turned.
                let (mut keys, mut values) = (input.clone(), input);
                values.iter_mut().for_each(|value| *value = !*value);
                rounds(cpu, &mut keys, &mut values, 64, last, None, heapsort);
                assert_eq!(keys, wanted);
                assert!(keys.iter().zip(&values).all(|(&key, &value)| key == !value));
                let parts = AT_THE_LIMIT.load(Relaxed) - before;
                assert!(parts >= 2, "no part reached the limit");
            }
        };
    }

    #[test]
    fn long_slices_sort_like_the_reference_on_the_first_feature_set() {
        every_type!(check_lengths, First);
    }

    #[test]
    fn long_slices_sort_like_the_reference_on_the_second_feature_set() {
        every_type!(check_lengths, Second);
    }

    #[test]
    fn no_access_leaves_the_slice_on_the_first_feature_set() {
        every_type!(check_edges, First);
    }

    #[test]
    fn no_access_leaves_the_slice_on_the_second_feature_set() {
        every_type!(check_edges, Second);
    }

    /// `check_pivot!` asks for the pivot of parts that hold `small` copies of the key 1 in front of
    /// other keys, on the feature set `$cpu`, where the processor has the feature set.
    macro_rules! check_pivot {
        ($cpu:ty) => {
            if let Some(cpu) = <$cpu>::detect() {
                let part = |small: usize, other: fn(usize) -> u32| -> Vec<u32> {
                    let key = |at| if at < small { 1 } else { other(at) };
                    (0..SAMPLES).map(key).collect()
                };
                let middle = SAMPLES / 2;
                let next = middle as u32 + 1;
                assert_eq!(pivot(cpu, &part(0, |at| at as u32), None), middle as u32);
                assert_eq!(pivot(cpu, &part(middle, |_| 2), None), 2);
                assert_eq!(pivot(cpu, &part(SAMPLES - 1, |_| 2), None), 2);
                assert_eq!(pivot(cpu, &part(middle + 1, |at| at as u32), None), next);
                assert_eq!(pivot(cpu, &part(SAMPLES, |_| 2), None), 1);
                assert_eq!(pivot(cpu, &part(SAMPLES - 1, |_| 2), Some(1)), 1);
            }
        };
    }

    #[test]
    fn a_pivot_has_a_smaller_key_in_the_sample_where_a_split_needs_one() {
        check_pivot!(First);
        check_pivot!(Second);
    }

    #[test]
    fn a_part_at_the_limit_sorts_without_splits() {
        check_limit!(First);
        check_limit!(Second);
    }
}
