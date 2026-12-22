//! The check of the drop-in sorts for a slice that stands in order or in reverse order (design
//! decision D21). Rust's sort reads such a slice once and is done, so a sort without the check
//! takes more time than Rust's sort on every slice in order.
//!
//! The first values answer for a random slice, without a jump between the compares: the first 17
//! values with AVX-512 (the `neighbors` module), and the first five values below AVX-512, without a
//! call. Only one random slice in 60 passes the compares of five values, so a processor predicts
//! the one jump. A slice that is nearly in order often passes five values, but seldom 17. Below
//! AVX-512 the compares of 17 values cost a random slice up to 27 % more time. A slice that passes
//! is read in the registers of the best CPU feature set.

use std::ops::RangeInclusive;

use crate::dropin::Order;
#[cfg(sortnet_asm_x86)]
use crate::neighbors::Neighbors;
use crate::padded::{Cpu, First, Second, cpu};
#[cfg(target_arch = "x86_64")]
use crate::raw::on_feature;
use crate::raw::{either, keys_of};
#[cfg(not(sortnet_asm_x86))]
use crate::split::Split as Neighbors;

/// The neighbors that [`stands`] compares in registers before a jump, in a slice of at most
/// [`SHORT`] values and in a longer slice.
pub(crate) const NEIGHBORS: usize = 8;
const MANY_NEIGHBORS: usize = 32;
const SHORT: usize = 64;

/// The most bytes of values alone that get no check below AVX-512. The generated functions sort so
/// few bytes in less time than two wrong guesses of the processor take, and a slice that is nearly
/// in order costs the guesses. Pairs take more time, so more than [`NEIGHBORS`] pairs get the
/// check.
const UNCHECKED_BYTES: usize = 128;

/// The bytes of values alone that get the check with AVX-512, besides more than
/// [`UNCHECKED_BYTES`]: more than one register and less than two. A slice that is nearly in order
/// costs no wrong guess there. The generated functions sort one or two full registers in 6 to 17 ns
/// on an Intel Core i9-11900K, and the check would cost such a slice in random order up to 6 ns.
const CHECKED_BYTES_AVX512: RangeInclusive<usize> = 65..=127;

/// The bytes of values alone that get the check on Arm, besides more than [`UNCHECKED_BYTES`]:
/// from one register of `u64` or two of `u32` up to [`UNCHECKED_BYTES`]. Rust's sort reads its
/// input before it splits, so a slice of these lengths that already stands in order takes it
/// 5 ns, where the listing takes 8 to 14 ns. A slice in random order pays up to 1.1 ns more for
/// the failed check, on a Cortex-X925.
#[cfg(not(sortnet_asm_x86))]
const CHECKED_BYTES_ARM: RangeInclusive<usize> = 64..=128;

/// `checked_on_arm` returns whether `bytes` of values alone fall into the window of the check on
/// Arm. The window stands empty on x86-64, where [`CHECKED_BYTES_AVX512`] opens the one window
/// below [`UNCHECKED_BYTES`].
#[inline(always)]
fn checked_on_arm(bytes: usize) -> bool {
    #[cfg(not(sortnet_asm_x86))]
    return CHECKED_BYTES_ARM.contains(&bytes);
    #[cfg(sortnet_asm_x86)]
    {
        let _ = bytes;
        false
    }
}

/// `settle` returns whether `values` stood in order or in reverse order. The function then has
/// put the values in `order` and has moved the elements of `carried` with the values. The
/// shortest slices get no check ([`checked`]).
#[inline(always)]
pub(crate) fn settle<T: Neighbors, V>(values: &mut [T], carried: &mut [V], order: Order) -> bool {
    checked::<T, V>(values.len()) && settle_checked(values, carried, order)
}

/// `settle_checked` is [`settle`] for a slice that gets the check. The function stands alone,
/// because the registers of the check cost the sort of 3 to 8 pairs up to 7 % more time when the
/// compiler builds the check into the function of a caller.
#[inline(never)]
fn settle_checked<T: Neighbors, V>(values: &mut [T], carried: &mut [V], order: Order) -> bool {
    let keys = keys_of(values);
    let Some(stood) = order_of::<T>(keys) else {
        return false;
    };
    if stood != order {
        keys.reverse();
        carried.reverse();
    }
    true
}

/// `order_of` returns the order in which `keys`, the keys of elements of `T`, stand.
#[inline(always)]
fn order_of<T: Neighbors>(keys: &[T::Key]) -> Option<Order> {
    #[cfg(sortnet_asm_x86)]
    if let Some(token) = crate::dropin::avx512() {
        return on_feature(token, crate::neighbors::order_of::<T>, token, keys);
    }
    let rising = |front: T::Key, back: T::Key| T::turn(front) <= T::turn(back);
    let falling = |front: T::Key, back: T::Key| T::turn(front) >= T::turn(back);
    if !either(opens(keys, rising), opens(keys, falling)) {
        None
    } else if stands_in_registers(keys, rising) {
        Some(Order::Ascending)
    } else if stands_in_registers(keys, falling) {
        Some(Order::Descending)
    } else {
        None
    }
}

/// `has_avx512` returns whether the sorts run the functions for AVX-512.
#[inline(always)]
fn has_avx512() -> bool {
    #[cfg(sortnet_asm_x86)]
    return crate::dropin::avx512().is_some();
    #[cfg(not(sortnet_asm_x86))]
    false
}

/// `checked` returns whether a slice of `length` values of `T`, each with a value of `V` beside
/// it, gets the check.
#[inline(always)]
fn checked<T, V>(length: usize) -> bool {
    let bytes = length * size_of::<T>();
    length > NEIGHBORS
        && (size_of::<V>() > 0
            || bytes > UNCHECKED_BYTES
            || CHECKED_BYTES_AVX512.contains(&bytes) && has_avx512()
            || checked_on_arm(bytes))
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
/// step starts `N` neighbors before the end and reads some neighbors again. The loop calls no
/// closure of its own: the compiler builds a closure that stands alone without the registers of
/// the CPU feature set.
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
    use sortnet_testkit::{Element, Rng, expected};

    use super::{Neighbors, Reads, checked, settle};
    use crate::dropin::Order;
    use crate::padded::{First, Second};

    /// The longest slice of a check: more than two steps of the longer step.
    const LONGEST: usize = 100;

    /// `check` gives [`settle`] every length at both edges of a room between reserved pages, so
    /// an access outside the slice stops the run: values in order, in reverse order, and with one
    /// pair of neighbors changed at every place. The value beside a key is the place of the key.
    fn check<T: Element + Neighbors>() {
        let mut rng = Rng::new(SEED);
        for edge in [Edge::Start, Edge::End] {
            let mut pages = Pages::reserve_beside::<T>(LONGEST, edge);
            for length in 0..=LONGEST {
                let drawn: Vec<T> = (0..length).map(|_| T::random(&mut rng)).collect();
                let ascending = expected(&drawn, Order::Ascending);
                for changed in 0..=length {
                    for (order, reversed) in [
                        (Order::Ascending, false),
                        (Order::Ascending, true),
                        (Order::Descending, false),
                        (Order::Descending, true),
                    ] {
                        let mut input = ascending.clone();
                        if changed + 1 < length {
                            input.swap(changed, changed + 1);
                        }
                        if reversed {
                            input.reverse();
                        }
                        let values = pages.slice_at::<T>(length, edge);
                        values.copy_from_slice(&input);
                        let mut places: Vec<usize> = (0..length).collect();
                        let settled = settle(values, &mut places, order);
                        let stood = [Order::Ascending, Order::Descending].iter().any(|&order| {
                            let wanted = expected(&input, order);
                            input.iter().zip(&wanted).all(|(&a, &b)| T::same(a, b))
                        });
                        let what = std::any::type_name::<T>();
                        let what = format!("{length} values of {what}, {changed} changed");
                        assert_eq!(settled, stood && checked::<T, usize>(length), "{what}");
                        let wanted = if settled {
                            expected(&input, order)
                        } else {
                            input.clone()
                        };
                        assert!(
                            values.iter().zip(&wanted).all(|(&a, &b)| T::same(a, b)),
                            "{what}"
                        );
                        let kept = places.iter().map(|&place| input[place]);
                        assert!(kept.zip(&wanted).all(|(a, &b)| T::same(a, b)), "{what}");
                    }
                }
            }
        }
    }

    #[test]
    fn a_slice_in_order_or_in_reverse_order_is_settled_and_no_other_slice() {
        macro_rules! every_type { ($($ty:ty)*) => { $(check::<$ty>();)* }; }
        every_type!(u8 i8 u16 i16 u32 i32 u64 i64 f32 f64);
    }

    /// The processor of a test runs one feature set in [`settle`], so every token runs here.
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
