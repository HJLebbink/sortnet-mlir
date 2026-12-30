//! The check of the drop-in sorts for a slice that stands in order or in reverse order (design
//! decision D21). Rust's sort reads such a slice once and is done, so a sort without the check
//! takes more time than Rust's sort on every slice in order.
//!
//! The first 17 values answer for a random slice, with one jump for all compares. A random slice
//! and a slice that is nearly in order both fail there, so the processor predicts the jump. A jump
//! behind five values lets every second slice pass that is nearly in order, and a wrong guess of
//! the processor takes more time than the other compares. The registers of the best CPU feature
//! set hold the compares: the `neighbors` module for AVX-512, and the `raw` module for the other
//! feature sets.
//!
//! The rounds of the `split` module read each part with [`rises`], which stops at the first five
//! keys on almost every part.

use crate::dropin::Order;
#[cfg(sortnet_asm_x86)]
pub(crate) use crate::neighbors::Neighbors;
use crate::padded::{Cpu, First, Second, cpu};
use crate::raw::{Compared, either, keys_of, on_feature};
use crate::split::Split;
#[cfg(not(sortnet_asm_x86))]
pub(crate) use crate::split::Split as Neighbors;

/// The neighbors that [`stands`] compares in registers before a jump, in a slice of at most
/// [`SHORT`] values and in a longer slice.
pub(crate) const NEIGHBORS: usize = 8;
const MANY_NEIGHBORS: usize = 32;
const SHORT: usize = 64;

/// The longest slice that Rust's sort inserts value by value. Such an insertion takes more time
/// than a generated function on a slice in reverse order.
const INSERTED: usize = 20;

/// `settle` returns whether `values`, more than [`NEIGHBORS`], stood in order or in reverse
/// order. The function then has put the values in `order` and has moved the elements of `carried`
/// with the values. `cpu` proves the feature set of the compares. A short slice of values alone
/// that stands against `order` may stay with the sort, which takes less time than Rust's sort
/// there.
#[inline(always)]
pub(crate) fn settle<Cpu: Looks<T>, T: Neighbors, V>(
    cpu: Cpu,
    values: &mut [T],
    carried: &mut [V],
    order: Order,
) -> bool {
    let keys = keys_of(values);
    let both = size_of::<V>() > 0 || keys.len() > INSERTED;
    let Some(stood) = cpu.look(keys, order, both) else {
        return false;
    };
    if stood != order {
        reverse(keys, carried);
    }
    true
}

/// `reverse` turns the two slices round. The function stands alone, so a sort of other values does
/// not save the registers of the two loops.
#[inline(never)]
fn reverse<K, V>(keys: &mut [K], carried: &mut [V]) {
    keys.reverse();
    carried.reverse();
}

/// `Looks` is the token of a feature set whose registers compare the neighbors of `T`.
pub(crate) trait Looks<T: Split>: Copy {
    /// `look` returns the order in which `keys` stand. Without `both`, the look asks for `order`
    /// alone. A slice of floats in order may give nothing where the first 17 floats hold a NaN, or
    /// `-0.0` beside `0.0`.
    fn look(self, keys: &[T::Key], order: Order, both: bool) -> Option<Order>;
}

/// `looks!` writes [`Looks`] for the feature sets below AVX-512, in a function with the
/// instructions of the feature set.
macro_rules! looks {
    ($($cpu:ty, $feature:literal;)*) => {$(
        impl<T: Compared<$cpu>> Looks<T> for $cpu {
            #[inline(always)]
            fn look(self, keys: &[T::Key], order: Order, both: bool) -> Option<Order> {
                #[inline]
                #[target_feature(enable = $feature)]
                fn look<T: Compared<$cpu>>(
                    keys: &[T::Key],
                    (cpu, order, both): ($cpu, Order, bool),
                ) -> Option<Order> {
                    T::look(cpu, keys, order, both)
                }
                on_feature(self, look::<T>, keys, (self, order, both))
            }
        }
    )*};
}
#[cfg(target_arch = "x86_64")]
looks! { First, "avx2"; Second, "sse4.2"; }
#[cfg(target_arch = "aarch64")]
looks! { First, "neon"; Second, "neon"; }

#[cfg(sortnet_asm_x86)]
impl<T: Neighbors> Looks<T> for crate::Avx512 {
    #[inline(always)]
    fn look(self, keys: &[T::Key], _: Order, _: bool) -> Option<Order> {
        on_feature(self, crate::neighbors::order_of::<T>, self, keys)
    }
}

/// `rises` returns whether `keys` stands in ascending order.
#[inline(always)]
pub(crate) fn rises<K: Ord + Copy>(keys: &[K]) -> bool {
    let rising = |front: K, back: K| front <= back;
    opens(keys, rising) && stands_in_registers(keys, rising)
}

/// `opens` returns whether `right` accepts the neighbors of the first five of `keys`. Fewer keys
/// pass.
#[inline(always)]
fn opens<K: Copy>(keys: &[K], right: impl Fn(K, K) -> bool) -> bool {
    keys.first_chunk()
        .is_none_or(|&[a, b, c, d, e]| right(a, b) & right(b, c) & right(c, d) & right(d, e))
}

/// `stands` returns whether `right` accepts every two neighbors of `keys`.
#[inline(always)]
pub(crate) fn stands<K: Copy>(keys: &[K], right: impl Fn(K, K) -> bool + Copy) -> bool {
    if keys.len() <= NEIGHBORS {
        keys.windows(2).all(|pair| right(pair[0], pair[1]))
    } else if keys.len() <= SHORT {
        stands_by::<NEIGHBORS, K>(keys, right)
    } else {
        stands_by::<MANY_NEIGHBORS, K>(keys, right)
    }
}

/// `stands_by` is [`stands`] for more than `N` keys, with one jump per `N` neighbors. The last
/// step starts `N` neighbors before the end and reads some neighbors again. The compiler builds
/// the closure that stands alone without the registers of the CPU feature set, so the loop calls
/// no separate closure.
#[inline(always)]
fn stands_by<const N: usize, K: Copy>(keys: &[K], right: impl Fn(K, K) -> bool + Copy) -> bool {
    let last = keys.len() - 1 - N;
    let mut from = 0;
    while from < last {
        if !stand_from::<N, K>(keys, from, right) {
            return false;
        }
        from += N;
    }
    stand_from::<N, K>(keys, last, right)
}

/// `stand_from` returns whether `right` accepts the `N` neighbors of `keys` from the place
/// `from` on, with one jump for all answers.
#[inline(always)]
fn stand_from<const N: usize, K: Copy>(
    keys: &[K],
    from: usize,
    right: impl Fn(K, K) -> bool,
) -> bool {
    let front: &[K; N] = keys[from..]
        .first_chunk()
        .expect("the front of N neighbors");
    let back: &[K; N] = keys[from + 1..]
        .first_chunk()
        .expect("the back of N neighbors");
    let mut wrong = false;
    for at in 0..N {
        wrong |= !right(front[at], back[at]);
    }
    !either(wrong, false)
}

/// `stands_in_registers` is [`stands`] in the registers of the best CPU feature set below AVX-512.
#[inline(never)]
fn stands_in_registers<K: Copy>(keys: &[K], right: impl Fn(K, K) -> bool + Copy) -> bool {
    match cpu() {
        Some(Cpu::First(cpu)) => cpu.stands(keys, right),
        Some(Cpu::Second(cpu)) => cpu.stands(keys, right),
        None => stands(keys, right),
    }
}

/// `Reads` is the capability token of a CPU feature set.
trait Reads {
    /// `stands` is the function [`stands`], which the compiler builds for the feature set.
    fn stands<K: Copy>(self, keys: &[K], right: impl Fn(K, K) -> bool + Copy) -> bool;
}

/// `reads!` writes [`Reads`] for each token from the features that the token proves. A token that
/// names a feature set carries the attribute of that set on the read, because the read of the rest
/// of the slice compares with the widest register of that set. NEON is a part of every AArch64
/// processor, so a token of Arm names no feature: the read of such a token is the portable loop of
/// [`stands`], one call of one function, which the compiler builds into the check of the order.
macro_rules! reads {
    ($($cpu:ty, $feature:literal;)*) => {$(
        impl Reads for $cpu {
            #[inline(always)]
            fn stands<K: Copy>(self, keys: &[K], right: impl Fn(K, K) -> bool + Copy) -> bool {
                #[target_feature(enable = $feature)]
                fn read<K: Copy>(keys: &[K], right: impl Fn(K, K) -> bool + Copy) -> bool {
                    stands(keys, right)
                }
                on_feature(self, read, keys, right)
            }
        }
    )*};
    ($($cpu:ty;)*) => {$(
        impl Reads for $cpu {
            #[inline(always)]
            fn stands<K: Copy>(self, keys: &[K], right: impl Fn(K, K) -> bool + Copy) -> bool {
                stands(keys, right)
            }
        }
    )*};
}
#[cfg(target_arch = "x86_64")]
reads! { First, "avx2"; Second, "sse4.2"; }
#[cfg(target_arch = "aarch64")]
reads! { First; Second; }

#[cfg(test)]
mod tests {
    use sortnet_testkit::guard::{Edge, Pages};
    use sortnet_testkit::timing::SEED;
    use sortnet_testkit::{Element, Rng, agree, expected};

    use super::{INSERTED, Looks, NEIGHBORS, Neighbors, Reads, settle};
    use crate::dropin::Order;
    use crate::padded::{First, Second};

    /// The longest slice of a check: more than two steps of the longer step.
    const LONGEST: usize = 100;
    /// The values in front of the first jump.
    const OPENING: usize = 17;
    const ORDERS: [Order; 2] = [Order::Ascending, Order::Descending];

    /// `check` gives [`settle`] every length at both edges of a room between reserved pages, so
    /// an access outside the slice stops the run: values in order, in reverse order, and with
    /// one pair of neighbors changed at every place. `V` is the value beside a key, which is
    /// the place of the key, or `()`.
    fn check<Cpu: Looks<T>, T: Element + Neighbors + PartialOrd, V: Copy>(
        cpu: Cpu,
        name: fn(usize) -> V,
        place: fn(V) -> Option<usize>,
    ) {
        let mut rng = Rng::new(SEED);
        for edge in [Edge::Start, Edge::End] {
            let mut pages = Pages::reserve_beside::<T>(LONGEST, edge);
            for length in NEIGHBORS + 1..=LONGEST {
                let drawn: Vec<T> = (0..length).map(|_| T::random(&mut rng)).collect();
                let ascending = expected(&drawn, Order::Ascending);
                for changed in 0..=length {
                    for (order, stands) in ORDERS
                        .into_iter()
                        .flat_map(|one| ORDERS.map(|other| (one, other)))
                    {
                        let mut input = ascending.clone();
                        if changed + 1 < length {
                            input.swap(changed, changed + 1);
                        }
                        if stands == Order::Descending {
                            input.reverse();
                        }
                        let values = pages.slice_at::<T>(length, edge);
                        values.copy_from_slice(&input);
                        let mut places: Vec<V> = (0..length).map(name).collect();
                        let settled = settle(cpu, values, &mut places, order);
                        let what = std::any::type_name::<T>();
                        let what = format!("{length} values of {what}, {changed} changed");
                        let stood = |order| agree(&input, &expected(&input, order));
                        // A slice in reverse order may stay with the sort where the sort takes
                        // no more time, and so may floats that open with a NaN or with zeros of
                        // both signs.
                        let both = size_of::<V>() > 0 || length > INSERTED;
                        let opening = &input[..length.min(OPENING)];
                        let plain = opening.windows(2).all(|pair| {
                            (pair[0].partial_cmp(&pair[1]))
                                .is_some_and(|order| order.is_ne() || T::same(pair[0], pair[1]))
                        });
                        if plain && (both || stood(order)) {
                            assert_eq!(settled, ORDERS.into_iter().any(stood), "{what}");
                        }
                        assert!(!settled || ORDERS.into_iter().any(stood), "{what}");
                        let wanted = if settled {
                            expected(&input, order)
                        } else {
                            input.clone()
                        };
                        assert!(agree(values, &wanted), "{what}");
                        let kept = places.iter().zip(&wanted);
                        let kept =
                            kept.filter_map(|(&at, &value)| Some((input[place(at)?], value)));
                        assert!(
                            kept.into_iter().all(|(one, other)| T::same(one, other)),
                            "{what}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn a_slice_in_order_or_in_reverse_order_is_settled_and_no_other_slice() {
        fn every_type<Cpu>(cpu: Option<Cpu>)
        where
            Cpu: Looks<u8> + Looks<i8> + Looks<u16> + Looks<i16> + Looks<u32> + Looks<i32>,
            Cpu: Looks<u64> + Looks<i64> + Looks<f32> + Looks<f64> + Looks<crate::N64>,
        {
            let Some(cpu) = cpu else { return };
            macro_rules! every { ($($ty:ty)*) => { $(
                check::<Cpu, $ty, usize>(cpu, |place| place, Some);
                check::<Cpu, $ty, ()>(cpu, |_| (), |()| None);
            )* }; }
            every!(u8 i8 u16 i16 u32 i32 u64 i64 f32 f64);
            every!(crate::N64);
        }
        #[cfg(sortnet_asm_x86)]
        every_type(crate::Avx512::detect());
        every_type(First::detect());
        every_type(Second::detect());
    }

    /// A NaN at the end, and zeros of both signs behind the first values, stand in the order of
    /// `total_cmp`, so a long slice in order stays with one read.
    #[test]
    fn a_nan_or_a_zero_behind_the_first_floats_leaves_a_slice_in_order_settled() {
        fn check<Cpu: Looks<f32> + Looks<f64>>(cpu: Option<Cpu>) {
            let Some(cpu) = cpu else { return };
            macro_rules! floats { ($($ty:ident)*) => { $(
                for length in OPENING + 3..=LONGEST {
                    for zero in OPENING..length - 2 {
                        let below = |place: usize| place as $ty - zero as $ty;
                        let mut values: Vec<$ty> = (0..length).map(below).collect();
                        (values[zero], values[zero + 1]) = (-0.0, 0.0);
                        values[length - 1] = $ty::NAN;
                        for order in ORDERS {
                            let mut input = values.clone();
                            if order == Order::Descending {
                                input.iter_mut().for_each(|value| *value = -*value);
                            }
                            assert!(agree(&input, &expected(&input, order)));
                            let settled = settle::<_, _, ()>(cpu, &mut input, &mut [], order);
                            assert!(settled, "{length} floats, {zero} below zero");
                        }
                    }
                }
            )* }; }
            floats!(f32 f64);
        }
        #[cfg(sortnet_asm_x86)]
        check(crate::Avx512::detect());
        check(First::detect());
        check(Second::detect());
    }

    /// The processor of a test runs one feature set in the rounds, so every token runs here.
    #[test]
    fn every_feature_set_sees_a_wrong_neighbor_at_every_place() {
        fn check(cpu: Option<impl Reads + Copy>) {
            let Some(cpu) = cpu else { return };
            for length in 0..=LONGEST as u64 {
                for wrong in 0..length {
                    let mut keys: Vec<u64> = (0..length).map(|key| key << 40).collect();
                    assert!(cpu.stands(&keys, |front, back| front <= back));
                    keys[wrong as usize] = if wrong == 0 { u64::MAX } else { 0 };
                    let stood = cpu.stands(&keys, |front, back| front <= back);
                    assert_eq!(stood, keys.is_sorted(), "{length} keys, {wrong} wrong");
                }
            }
        }
        check(First::detect());
        check(Second::detect());
    }
}
