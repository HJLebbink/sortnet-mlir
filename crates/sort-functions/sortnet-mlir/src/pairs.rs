//! The key-value drop-in sort of AVX2, SSE4.2, SVE2 and NEON (design decision D21). The `short`
//! module sorts at most 8 pairs. A generated key-value function takes each of the two slices in
//! two parts, as a generated function of the plain sort does in the `padded` module. A key and a
//! value of 32 bits also fit into one integer of 64 bits, and a generated plain function then
//! sorts the pairs in one array. A longer call splits the slice of the keys and the slice of the
//! values in whole registers, as the `split` module splits a slice of the plain sort.

use std::mem::MaybeUninit;
use std::ops::RangeInclusive;

use crate::blocks::Splits;
use crate::dropin::Order;
use crate::padded::{
    Cpu, First, PaddedSort, Padding, Second, cpu, featured, padded_lengths, padding, whole,
};
use crate::raw::{Parts, on_slices};
use crate::short;
use crate::split::{self, Split};

/// The most pairs of the generated functions that every feature set has.
const LONGEST: usize = 64;

/// `PairLengths` is [`PaddedLengths`](crate::padded::PaddedLengths) for the counts of pairs of
/// the key-value drop-in sort, by the type of the keys.
pub(crate) trait PairLengths<Cpu> {
    /// The smallest and the largest count of pairs that one generated function sorts. Fewer
    /// pairs go to the `short` module.
    const LENGTHS: RangeInclusive<usize>;

    /// The largest part that the `split` module makes of a larger count. Without a number, a
    /// larger count goes to another sort.
    const PARTS: Option<usize>;
}

#[cfg(target_arch = "x86_64")]
padded_lengths! {
    // AVX2, SSE4.2
    PairLengths;
    u32 9..=128 => Some(128), 9..=64 => Some(64);
    i32 9..=128 => Some(128), 9..=64 => Some(64);
    f32 9..=128 => Some(128), 9..=64 => Some(64);
    u64 9..=64 => Some(64), 9..=32 => None;
    i64 9..=64 => Some(64), 9..=32 => None;
    f64 9..=64 => Some(64), 9..=32 => None;
}
#[cfg(target_arch = "aarch64")]
padded_lengths! {
    // SVE2, NEON
    PairLengths;
    u32 9..=64 => Some(64), 9..=64 => Some(64);
    i32 9..=64 => Some(64), 9..=64 => Some(64);
    f32 9..=64 => Some(64), 9..=64 => Some(64);
    u64 9..=64 => Some(64), 9..=64 => Some(64);
    i64 9..=64 => Some(64), 9..=64 => Some(64);
    f64 9..=64 => Some(64), 9..=64 => Some(64);
}

/// `Packs` tells which counts of pairs of 32-bit fields a CPU feature set sorts as integers of
/// 64 bits, because the two arrays of a key-value function take more time. The counts come from
/// timings on an Intel Core i9-11900K and on an Arm Cortex-X925. A plain function exists for
/// many more lengths than the 16, 32 and 64 pairs of the key-value functions.
trait Packs {
    /// `packs` returns whether `count` pairs of 32-bit fields sort as integers of 64 bits.
    fn packs(count: usize) -> bool;
}

/// `packs!` writes the [`Packs`] of each capability token from the pattern of the counts.
macro_rules! packs {
    ($($cpu:ident => $counts:pat,)*) => {$(
        impl Packs for $cpu {
            #[inline(always)]
            fn packs(count: usize) -> bool {
                matches!(count, $counts)
            }
        }
    )*};
}
#[cfg(target_arch = "x86_64")]
packs! {
    First => 0,
    Second => 17..=24 | 33..=48,
}
#[cfg(target_arch = "aarch64")]
packs! {
    First => _,
    Second => _,
}

/// `PackedKey` is a key type of 32 bits whose pairs sort as integers of 64 bits. The key stands
/// in the high half, so the integers stand in the order of the keys.
trait PackedKey: Copy {
    /// `pack` returns the integer of a pair.
    fn pack(self, value: u32) -> u64;

    /// `unpack` returns the pair of an integer.
    fn unpack(pair: u64) -> (Self, u32);
}

/// `packed_keys!` writes [`PackedKey`] for each key type. The xor with the least key turns the
/// order of the key type into the order of `u32`.
macro_rules! packed_keys {
    ($($key:ident)*) => {$(
        impl PackedKey for $key {
            #[inline(always)]
            fn pack(self, value: u32) -> u64 {
                u64::from(self as u32 ^ $key::MIN as u32) << 32 | u64::from(value)
            }

            #[inline(always)]
            fn unpack(pair: u64) -> (Self, u32) {
                (((pair >> 32) as u32 ^ $key::MIN as u32) as $key, pair as u32)
            }
        }
    )*};
}

packed_keys!(u32 i32);

/// `sort_packed` sorts at most [`LONGEST`] pairs as integers of 64 bits. A descending order
/// reads the sorted integers from the back on, which writes the two slices turned and leaves
/// both reversals of the caller undone.
#[inline]
fn sort_packed<Cpu, K: PackedKey>(cpu: Cpu, keys: &mut [K], values: &mut [u32], order: Order)
where
    u64: PaddedSort<Cpu>,
{
    let mut array = [const { MaybeUninit::<u64>::uninit() }; LONGEST];
    let pairs = &mut array[..keys.len()];
    for ((pair, &key), &value) in pairs.iter_mut().zip(&*keys).zip(&*values) {
        pair.write(key.pack(value));
    }
    assert_eq!(keys.len(), values.len(), "a value stands beside each key");
    let pairs = crate::raw::sorted(pairs);
    let sorted = u64::sort(cpu, pairs, Order::Ascending);
    assert!(sorted, "a generated function holds {LONGEST} values");
    match order {
        Order::Ascending => {
            for ((&mut pair, key), value) in pairs.iter_mut().zip(keys).zip(values) {
                (*key, *value) = K::unpack(pair);
            }
        }
        Order::Descending => {
            for ((&mut pair, key), value) in pairs.iter_mut().rev().zip(keys).zip(values) {
                (*key, *value) = K::unpack(pair);
            }
        }
    }
}

/// `SortPairs` is a key type whose pairs with values of type `V` the generated functions of the
/// feature set sort whose token is `Cpu`.
pub(crate) trait SortPairs<Cpu, V>: Split<Key = Self> + Ord {
    /// `sort_pairs` sorts `keys` in `order` and moves every value with the key of the
    /// value. The slices hold one count of pairs, at most the end of [`PairLengths::LENGTHS`].
    /// The return says whether the pairs already stand in `order`, in which case a caller that
    /// wants a descending order has to reverse neither slice.
    /// On x86-64 the sort is always ascending and the return is false,
    /// because the direct order made the pairs of 3 to 5 keys of 32 bits up to 10 % slower there.
    fn sort_pairs(cpu: Cpu, keys: &mut [Self], values: &mut [V], order: Order) -> bool;
}

/// `sort_pairs!` writes the [`SortPairs`] of each key type for both feature sets: one line per
/// pair of a key type and a value type, with the generated counts of pairs and the ascending
/// method of each count. A line with `packed` sorts the counts of [`Packs`] as [`Packed`]. The
/// count behind `avx2` is a count that the generator writes for AVX2 alone.
macro_rules! sort_pairs {
    (@packed $token:ident $cpu:ident $keys:ident $values:ident $order:ident packed) => {
        if $token::packs($keys.len()) {
            let direct = !cfg!(sortnet_asm_x86);
            sort_packed($cpu, $keys, $values, if direct { $order } else { Order::Ascending });
            return direct;
        }
    };
    (@packed $token:ident $cpu:ident $keys:ident $values:ident $order:ident) => {};
    (@parts $token:ident $key:ident $value:ident $cpu:ident $keys:ident $values:ident $size:literal $ascending:ident) => {{
        featured! { $token
            fn sort_parts(cpu: $token, keys: &mut [$key], values: &mut [$value]) {
                const LAST: Padding = padding($key::MAX as u64, size_of::<$key>());
                let count = keys.len();
                assert_eq!(count, values.len(), "a value stands beside each key");
                let (mut key_parts, mut value_parts) = (Parts::new(keys), Parts::new(values));
                let keys = key_parts.open(cpu, &LAST);
                let values = value_parts.open(cpu, &LAST);
                cpu.$ascending((&mut *keys.0, &mut *keys.1), (&mut *values.0, &mut *values.1));
                if keys.1[count - 1 - keys.0.len()] == $key::MAX {
                    leave_out_padding($size - count, $key::MAX, $key::MAX as _, (&*keys.0, &*keys.1), (values.0, values.1));
                }
                key_parts.close(cpu);
                value_parts.close(cpu);
            }
        }
        if $keys.len() == $size {
            $cpu.$ascending(whole($keys), whole($values));
        } else {
            on_slices($cpu, sort_parts, $keys, $values)
        }
    }};
    (@avx2 First $key:ident $value:ident $cpu:ident $keys:ident $values:ident $size:literal $ascending:ident) => {
        #[cfg(target_arch = "x86_64")]
        if $keys.len() > $size / 2 {
            sort_pairs!(@parts First $key $value $cpu $keys $values $size $ascending);
            return false;
        }
    };
    (@avx2 Second $($rest:tt)*) => {};
    (@ $cpu:ident $($key:ident, $value:ident $($packed:ident)? {
        $($size:literal, $ascending:ident;)* $(avx2 $wide:literal, $wide_ascending:ident;)?
    })*) => {$(
        impl SortPairs<$cpu, $value> for $key {
            #[inline]
            fn sort_pairs(cpu: $cpu, keys: &mut [$key], values: &mut [$value], order: Order) -> bool {
                if keys.len() <= short::LONGEST {
                    let direct = !cfg!(sortnet_asm_x86);
                    short::sort(keys, values, if direct { order } else { Order::Ascending });
                    return direct;
                }
                sort_pairs!(@packed $cpu cpu keys values order $($packed)?);
                $(sort_pairs!(@avx2 $cpu $key $value cpu keys values $wide $wide_ascending);)?
                match keys.len() {
                    $(..=$size => sort_pairs!(@parts $cpu $key $value cpu keys values $size $ascending),)*
                    count => unreachable!("no generated function holds {count} pairs"),
                }
                false
            }
        }
    )*};
    ($($pairs:tt)*) => {
        sort_pairs!(@ First $($pairs)*);
        sort_pairs!(@ Second $($pairs)*);
    };
}

// A float key goes through the signed key of the same width.
sort_pairs! {
    u32, u32 packed {
        16, sort_kv_u32_u32_16_parts; 32, sort_kv_u32_u32_32_parts; 64, sort_kv_u32_u32_64_parts;
        avx2 128, sort_kv_u32_u32_128_parts;
    }
    i32, u32 packed {
        16, sort_kv_i32_u32_16_parts; 32, sort_kv_i32_u32_32_parts; 64, sort_kv_i32_u32_64_parts;
        avx2 128, sort_kv_i32_u32_128_parts;
    }
    u64, u64 { 16, sort_kv_u64_u64_16_parts; 32, sort_kv_u64_u64_32_parts; 64, sort_kv_u64_u64_64_parts; }
    i64, u64 { 16, sort_kv_i64_u64_16_parts; 32, sort_kv_i64_u64_32_parts; 64, sort_kv_i64_u64_64_parts; }
}

/// `leave_out_padding` takes the `count` values of the padding out of the values of the keys that
/// equal `largest`. The keys of the padding are `largest` too, so a generated function leaves the
/// values of the padding, which all equal `padding`, beside any key that equals `largest`. The
/// values of the pairs move to the front and stay beside a key of the pairs. A value of a pair
/// that equals `padding` counts as one of the padding, because equal values stand for each other.
#[cold]
#[inline(never)]
fn leave_out_padding<K: PartialEq, V: Copy + PartialEq>(
    mut count: usize,
    largest: K,
    padding: V,
    keys: (&[K], &[K]),
    values: (&mut [V], &mut [V]),
) {
    let front = keys.0.len();
    let smaller = keys
        .0
        .iter()
        .chain(keys.1)
        .take_while(|&key| *key != largest)
        .count();
    let mut to = smaller;
    for from in smaller..front + keys.1.len() {
        let value = if from < front {
            values.0[from]
        } else {
            values.1[from - front]
        };
        if count > 0 && value == padding {
            count -= 1;
            continue;
        }
        if to < front {
            values.0[to] = value;
        } else {
            values.1[to - front] = value;
        }
        to += 1;
    }
}

/// `sort_kv` sorts `keys` in `order`, moves every value with the key of the value, and returns
/// whether the sort ran. The function declines the counts of pairs that [`PairLengths`] leaves
/// to another sort, and every count on a processor without the two feature sets.
pub(crate) fn sort_kv<K, V: Copy>(keys: &mut [K], values: &mut [V], order: Order) -> bool
where
    K: PairLengths<First> + PairLengths<Second>,
    K: Split<
        Key: SortPairs<First, V> + SortPairs<Second, V> + PaddedSort<First> + PaddedSort<Second>,
    >,
    First: Splits<K::Key>,
    Second: Splits<K::Key>,
{
    match cpu() {
        Some(Cpu::First(cpu)) => sort_on(cpu, keys, values, order),
        Some(Cpu::Second(cpu)) => sort_on(cpu, keys, values, order),
        None => false,
    }
}

/// `sort_on` is [`sort_kv`] on the feature set that `cpu` proves.
fn sort_on<Cpu, K, V: Copy>(cpu: Cpu, keys: &mut [K], values: &mut [V], order: Order) -> bool
where
    K: PairLengths<Cpu> + Split<Key: SortPairs<Cpu, V> + PaddedSort<Cpu>>,
    Cpu: Splits<K::Key>,
{
    let (shortest, longest) = K::LENGTHS.into_inner();
    if keys.len() < shortest {
        short::sort(keys, values, order);
        return true;
    }
    if keys.len() > longest && K::PARTS.is_none() {
        return false;
    }
    // The rounds sort every part ascending and leave the reversal of a descending order to
    // `turned`, because a round hands its parts to `rounds` again. The direct sort answers for
    // the whole count and may leave the slices turned itself.
    let rounds_sort = |keys: &mut [K::Key], values: &mut [V]| {
        SortPairs::sort_pairs(cpu, keys, values, Order::Ascending);
    };
    split::turned(keys, values, order, |keys, values| match K::PARTS {
        Some(parts) if keys.len() > longest => {
            split::rounds(cpu, keys, values, parts, 0, None, rounds_sort);
            false
        }
        _ => SortPairs::sort_pairs(cpu, keys, values, order),
    });
    true
}

#[cfg(test)]
mod tests {
    use sortnet_testkit::carried::{kept_every_pair, places, position_of};
    use sortnet_testkit::guard::{Edge, Pages};
    use sortnet_testkit::key::PaddingKey;
    use sortnet_testkit::timing::SEED;
    use sortnet_testkit::{Element, Order as Wanted, Rng, expected};

    use super::sort_on;
    use crate::dropin::Order;
    use crate::padded::{First, Second};

    /// `shapes` returns six inputs of `length` keys: random keys, keys of two and of a hundred
    /// distinct values, keys in order and in reverse order, and random keys of which a third is
    /// the key that sorts last, which the padding of the generated sorts holds too.
    fn shapes<K: Element + PaddingKey>(rng: &mut Rng, length: usize) -> [Vec<K>; 6] {
        let mut drawn = |distinct: usize| -> Vec<K> {
            let set: Vec<K> = (0..distinct).map(|_| K::random(rng)).collect();
            (0..length).map(|_| *rng.pick(&set)).collect()
        };
        let (random, two, hundred) = (drawn(length), drawn(2), drawn(100));
        let mut ordered = random.clone();
        K::reference(&mut ordered);
        let reversed = ordered.iter().rev().copied().collect();
        let mut last = random.clone();
        for key in last.iter_mut().step_by(3) {
            *key = K::behind(Wanted::Ascending);
        }
        [random, two, hundred, ordered, reversed, last]
    }

    /// `check` sorts pairs whose value is the place of the pair in the input, at both edges of
    /// rooms between two reserved pages, so an access outside the slices stops the run. No sort
    /// declines the lengths up to 32, because every table of the lengths holds 9 to 32 pairs.
    fn check<K, V>(sort: impl Fn(&mut [K], &mut [V], Order) -> bool)
    where
        K: Element + PaddingKey,
        V: Element + TryFrom<usize> + TryInto<usize>,
    {
        let mut rng = Rng::new(SEED);
        for length in (0..=70).chain(127..=130).chain([1_000, 4_097, 30_000]) {
            let mut rooms = [Edge::Start, Edge::End].map(|edge| {
                let keys = Pages::reserve_beside::<K>(length, edge);
                (edge, keys, Pages::reserve_beside::<V>(length, edge))
            });
            for entered in shapes::<K>(&mut rng, length) {
                for order in [Order::Ascending, Order::Descending] {
                    let wanted = expected(&entered, order);
                    for (edge, keys, values) in &mut rooms {
                        let keys = keys.slice_at::<K>(length, *edge);
                        let values = values.slice_at::<V>(length, *edge);
                        keys.copy_from_slice(&entered);
                        values.copy_from_slice(&places(length));
                        if !sort(keys, values, order) {
                            assert!(length > 32, "no sort of {length} pairs");
                            continue;
                        }
                        let from: Vec<usize> = values.iter().map(|&at| position_of(at)).collect();
                        assert!(
                            kept_every_pair(&entered, &wanted, Some(keys), from),
                            "{length} pairs of {} in {order:?} (seed {SEED:#X})",
                            std::any::type_name::<K>(),
                        );
                    }
                }
            }
        }
    }

    /// `every_pair!` runs [`check`] for the six pairs of the key-value drop-in sort on the
    /// feature set `$cpu`, where the processor has the feature set.
    macro_rules! every_pair {
        ($cpu:ty) => {
            if let Some(cpu) = <$cpu>::detect() {
                every_pair!(cpu, u32 u32, i32 u32, f32 u32, u64 u64, i64 u64, f64 u64);
            }
        };
        ($cpu:ident, $($key:ident $value:ident),*) => {$(
            check::<$key, $value>(|keys, values, order| sort_on($cpu, keys, values, order));
        )*};
    }

    /// `check_values_of_the_padding` sorts pairs of which many have the key that sorts last, and
    /// many of the pairs have the value of the padding, `same`. The sort takes as many values
    /// `same` out as the padding has, and no more.
    fn check_values_of_the_padding<K, V>(same: V, sort: impl Fn(&mut [K], &mut [V], Order) -> bool)
    where
        K: Element + PaddingKey + Ord,
        V: Element + TryFrom<usize> + Ord,
    {
        let mut rng = Rng::new(SEED);
        for length in (9..=32).chain(33..=64).chain([100, 127]) {
            for _ in 0..20 {
                let last = K::behind(Wanted::Ascending);
                let few = [last, last, K::random(&mut rng)];
                let mut keys: Vec<K> = (0..length).map(|_| *rng.pick(&few)).collect();
                let mut values: Vec<V> = places(length);
                for value in &mut values {
                    *value = *rng.pick(&[same, *value]);
                }
                let pairs = |keys: &[K], values: &[V]| -> Vec<(K, V)> {
                    keys.iter().copied().zip(values.iter().copied()).collect()
                };
                let mut wanted = pairs(&keys, &values);
                if !sort(&mut keys, &mut values, Order::Ascending) {
                    continue;
                }
                assert!(keys.is_sorted(), "{length} keys (seed {SEED:#X})");
                let mut sorted = pairs(&keys, &values);
                wanted.sort_unstable();
                sorted.sort_unstable();
                assert!(wanted == sorted, "{length} pairs (seed {SEED:#X})");
            }
        }
    }

    #[test]
    fn a_value_that_equals_the_padding_stays_beside_a_key_of_the_pairs() {
        macro_rules! check_on {
            ($cpu:ty) => {
                if let Some(cpu) = <$cpu>::detect() {
                    check_on!(cpu, u32 u32, i32 u32, u64 u64, i64 u64);
                }
            };
            ($cpu:ident, $($key:ident $value:ident),*) => {$(
                check_values_of_the_padding::<$key, $value>($key::MAX as $value, |keys, values, order| {
                    sort_on($cpu, keys, values, order)
                });
            )*};
        }
        check_on!(First);
        check_on!(Second);
    }

    #[test]
    fn every_pair_stays_together_on_the_first_feature_set() {
        every_pair!(First);
    }

    #[test]
    fn every_pair_stays_together_on_the_second_feature_set() {
        every_pair!(Second);
    }
}
