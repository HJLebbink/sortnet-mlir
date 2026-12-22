//! The drop-in sort of the CPU feature sets whose generated functions have no masked form: SVE2
//! and NEON on Arm, AVX2 and SSE4.2 on x86-64 (design decision D21).
//!
//! The generated functions of the four feature sets load and store whole registers, so the last
//! values go through an array. [`PaddedSort::sort`] takes the smallest generated size that holds the
//! slice. The generated function sorts the first values, whole registers, in place, and reads
//! and writes the last values in an array of the size that is left. Behind the last values, the
//! array holds the value that sorts last. A slice that fills the size needs no array, and a
//! slice of at most one register goes through an array as a whole.
//!
//! Both copies move whole registers, and no load reads bytes of two earlier stores. A
//! processor answers a load from a store that has not reached the cache only when one store
//! holds every byte of the load, so a copy in smaller pieces would stall the sort. The two
//! copies and the registers of the copies stand in the `raw` module.

use std::mem::size_of;
use std::ops::RangeInclusive;
use std::sync::OnceLock;

use crate::blocks::Splits;
use crate::dropin::Order;
use crate::raw::{Parts, on_feature, sort_in_array};
use crate::short;
use crate::split::{self, Split};

/// The bytes of the narrowest register of a copy.
pub(crate) const REGISTER_BYTES: usize = 16;

/// `Padding` is the value that sorts last in one order, repeated to the bytes of a register.
pub(crate) type Padding = [u8; REGISTER_BYTES];

/// `padding` returns the [`Padding`] of the value that `bits` holds in `width` bytes.
pub(crate) const fn padding(bits: u64, width: usize) -> Padding {
    let mut bytes = [0; REGISTER_BYTES];
    let mut place = 0;
    while place < REGISTER_BYTES {
        bytes[place] = (bits >> (8 * (place % width))) as u8;
        place += 1;
    }
    bytes
}

/// `PaddedLengths` holds the lengths that the drop-in sort hands to the generated functions
/// of one CPU feature set, whose capability token is `Cpu`.
pub(crate) trait PaddedLengths<Cpu> {
    /// The shortest and the longest slice that one generated function sorts. A shorter slice
    /// goes to the `short` module.
    const LENGTHS: RangeInclusive<usize>;

    /// The longest part that the `split` module makes of a longer slice. Without a number, a
    /// longer slice goes to the sorts behind the generated functions.
    const PARTS: Option<usize>;
}

/// `PaddedSort` is the sort of a slice with the generated functions of one CPU feature set,
/// whose capability token is `Cpu`.
pub(crate) trait PaddedSort<Cpu>: Copy {
    /// `sort` sorts `values` in `order` and returns whether a generated size holds the slice.
    fn sort(cpu: Cpu, values: &mut [Self], order: Order) -> bool;
}

/// `whole` returns the arguments of a generated function of `FRONT + LAST` values for a slice that
/// fills the function. The function sorts the slice in place.
#[inline(always)]
pub(crate) fn whole<T, const FRONT: usize, const LAST: usize>(
    values: &mut [T],
) -> (&mut [T; FRONT], &mut [T; LAST]) {
    let parts = values
        .split_first_chunk_mut()
        .and_then(|(front, last)| Some((front, last.try_into().ok()?)));
    parts.expect("the slice fills the function")
}

/// `padded_lengths!` writes the trait of the first line, [`PaddedLengths`] or a trait with the
/// constants of [`PaddedLengths`], for the element types: one line per type with the lengths
/// and the parts of [`First`], and the lengths and the parts of [`Second`].
macro_rules! padded_lengths {
    ($lengths:ident; $($ty:ident $first:expr => $first_parts:expr, $second:expr => $second_parts:expr;)*) => {$(
        impl $lengths<First> for $ty {
            const LENGTHS: RangeInclusive<usize> = $first;
            const PARTS: Option<usize> = $first_parts;
        }
        impl $lengths<Second> for $ty {
            const LENGTHS: RangeInclusive<usize> = $second;
            const PARTS: Option<usize> = $second_parts;
        }
    )*};
}
pub(crate) use padded_lengths;

/// `featured!` writes a function with the instructions of one of the two CPU feature sets. The
/// compiler then builds the copies into the function, with the sizes that each call of a copy
/// fixes. Copies in functions of their own take more instructions than a sort of 16 pairs.
#[cfg(target_arch = "x86_64")]
macro_rules! featured {
    (First $($function:tt)*) => {
        #[inline]
        #[target_feature(enable = "avx2")]
        $($function)*
    };
    (Second $($function:tt)*) => {
        #[inline]
        #[target_feature(enable = "sse4.2")]
        $($function)*
    };
}
#[cfg(target_arch = "aarch64")]
macro_rules! featured {
    ($cpu:ident $($function:tt)*) => {
        #[inline(always)]
        $($function)*
    };
}
pub(crate) use featured;

/// `padded_sorts!` writes the sorts of every element type for the capability tokens
/// in scope as `Cpu`. `cargo xtask gen` writes the call: per element type the bits of the value
/// that sorts last in ascending order and in descending order, and one line per generated
/// size with the ascending and the descending method of a token. `array` names methods that sort
/// one aligned array, and `parts` names methods that take the first and the last values. A part
/// that a split leaves can be shorter than the front of every function, and a network of the
/// `short` module sorts such a part.
macro_rules! padded_sorts {
    (@array $ty:ident $size:literal $order:ident $cpu:ident $values:ident $padding:ident $sort:ident) => {{
        on_cpu! {
            fn sort_array(cpu: Cpu, values: &mut [$ty]) {
                sort_in_array(cpu, values, &$padding, |values| cpu.$sort(values));
            }
        }
        on_feature($cpu, sort_array, $cpu, $values)
    }};
    (@parts $ty:ident $size:literal $order:ident $cpu:ident $values:ident $padding:ident $sort:ident) => {{
        on_cpu! {
            fn sort_parts(cpu: Cpu, values: &mut [$ty]) {
                let mut parts = Parts::new(values);
                cpu.$sort(parts.open(cpu, &$padding));
                parts.close(cpu);
            }
        }
        if $values.len() == $size {
            $cpu.$sort(whole($values));
        } else if $size <= 2 * short::LONGEST && $values.len() <= short::LONGEST {
            short::sort($values, &mut [(); short::LONGEST], $order);
        } else {
            on_feature($cpu, sort_parts, $cpu, $values)
        }
    }};
    ($($ty:ident, $last:literal, $first:literal {
        $($size:literal $way:ident, $ascending:ident, $descending:ident;)*
    })*) => {$(
        impl PaddedSort<Cpu> for $ty {
            // The function stands alone, because the stack of the arrays would cost the sort of 2
            // values in the function of a caller twice the time.
            #[inline(never)]
            fn sort(cpu: Cpu, values: &mut [$ty], order: Order) -> bool {
                const LAST: Padding = padding($last, size_of::<$ty>());
                const FIRST: Padding = padding($first, size_of::<$ty>());
                match (values.len(), order) {
                    $((..=$size, Order::Ascending) => {
                        padded_sorts!(@$way $ty $size order cpu values LAST $ascending);
                    }
                    (..=$size, Order::Descending) => {
                        padded_sorts!(@$way $ty $size order cpu values FIRST $descending);
                    })*
                    _ => return false,
                }
                true
            }
        }
    )*};
}

/// The two CPU feature sets of the instruction set, the faster functions first.
#[cfg(target_arch = "x86_64")]
pub(crate) use {crate::Avx2 as First, crate::Sse42 as Second};
/// The two CPU feature sets of the instruction set, the faster functions first.
#[cfg(target_arch = "aarch64")]
pub(crate) use {crate::Neon as Second, crate::Sve2 as First};

// The lengths come from timings of random values against Rust's sort, on an Intel Core
// i9-11900K and on an Arm Cortex-X925. A row starts at the shortest length that takes less time
// than the `short` module. A row with `Some` names the parts that sort long slices in the least
// time.
// One function of 256 values of 32 bits takes more time than two functions of 128 values and a
// split, because the registers of a processor do not hold 256 values. A row with `None` leaves a
// longer slice to the counting sort, or to Rust's sort, which takes less time on 64-bit integers
// in near order than the splits of SSE4.2.
#[cfg(target_arch = "x86_64")]
padded_lengths! {
    // AVX2, SSE4.2
    PaddedLengths;
    u8 9..=512 => None, 9..=512 => None;
    i8 9..=512 => None, 9..=512 => None;
    u16 9..=512 => Some(512), 9..=128 => Some(128);
    i16 9..=512 => Some(512), 9..=128 => Some(128);
    u32 9..=256 => Some(128), 9..=64 => Some(64);
    i32 9..=256 => Some(128), 9..=64 => Some(64);
    u64 9..=64 => Some(64), 9..=64 => None;
    i64 9..=64 => Some(64), 9..=64 => None;
    f32 8..=256 => Some(128), 9..=64 => Some(64);
    f64 9..=64 => Some(64), 9..=64 => Some(64);
}
#[cfg(target_arch = "aarch64")]
padded_lengths! {
    // SVE2, NEON
    PaddedLengths;
    u8 9..=512 => None, 9..=512 => None;
    i8 9..=512 => None, 9..=512 => None;
    u16 9..=512 => Some(256), 9..=512 => Some(256);
    i16 9..=512 => Some(256), 9..=512 => Some(256);
    u32 9..=256 => Some(128), 9..=256 => Some(128);
    i32 9..=256 => Some(128), 9..=256 => Some(128);
    u64 9..=64 => Some(64), 9..=64 => Some(64);
    i64 9..=64 => Some(64), 9..=64 => Some(64);
    f32 9..=256 => Some(128), 9..=256 => Some(128);
    f64 9..=64 => Some(64), 9..=64 => Some(64);
}

/// The sorts of [`First`].
mod first {
    use super::{First as Cpu, *};
    /// `on_cpu!` is [`featured!`] for the feature set of the module.
    macro_rules! on_cpu { ($($function:tt)*) => { featured!(First $($function)*); }; }
    include!(concat!(env!("OUT_DIR"), "/padded_sorts.rs"));
}

/// The sorts of [`Second`].
mod second {
    use super::{Second as Cpu, *};
    /// `on_cpu!` is [`featured!`] for the feature set of the module.
    macro_rules! on_cpu { ($($function:tt)*) => { featured!(Second $($function)*); }; }
    include!(concat!(env!("OUT_DIR"), "/padded_sorts.rs"));
}

/// `Cpu` is the feature set of the processor whose functions the drop-in sort calls.
#[derive(Clone, Copy)]
pub(crate) enum Cpu {
    First(First),
    Second(Second),
}

/// `cpu` returns the first of the two feature sets that the processor has. The first call
/// tests the processor once per process, not once per call, because a sort of sixteen values
/// is short next to the test (design decision D6).
///
/// Inline on Arm, because the callers that read the value stand in the check of the order and
/// in the sorts of the `pairs` module, where the call of this function costs a sort of few values.
#[cfg_attr(not(sortnet_asm_x86), inline)]
pub(crate) fn cpu() -> Option<Cpu> {
    static CPU: OnceLock<Option<Cpu>> = OnceLock::new();
    *CPU.get_or_init(|| {
        First::detect()
            .map(Cpu::First)
            .or_else(|| Second::detect().map(Cpu::Second))
    })
}

/// `sort` sorts `values` in `order` with the generated functions of the processor and returns
/// whether the sort ran. The function declines the lengths that [`PaddedLengths`] leaves to
/// another sort, and every length on a processor without the two feature sets.
pub(crate) fn sort<T>(values: &mut [T], order: Order) -> bool
where
    T: PaddedLengths<First> + PaddedSort<First> + PaddedLengths<Second> + PaddedSort<Second>,
    T: Split<Key: PaddedSort<First> + PaddedSort<Second>>,
    First: Splits<T::Key>,
    Second: Splits<T::Key>,
{
    match cpu() {
        Some(Cpu::First(cpu)) => sort_on(cpu, values, order),
        Some(Cpu::Second(cpu)) => sort_on(cpu, values, order),
        None => false,
    }
}

/// `sort_on` is [`sort`] on the feature set that `cpu` proves.
fn sort_on<Cpu: Splits<T::Key>, T>(cpu: Cpu, values: &mut [T], order: Order) -> bool
where
    T: PaddedLengths<Cpu> + PaddedSort<Cpu> + Split<Key: PaddedSort<Cpu>>,
{
    let (shortest, longest) = T::LENGTHS.into_inner();
    if values.len() < shortest {
        short::sort(values, &mut [(); short::LONGEST], order);
        return true;
    }
    if values.len() <= longest {
        return <T as PaddedSort<Cpu>>::sort(cpu, values, order);
    }
    if let Some(part) = T::PARTS {
        split::sort(cpu, values, order, part);
    }
    T::PARTS.is_some()
}

#[cfg(test)]
mod tests {
    use sortnet_testkit::guard::{Edge, Pages};
    use sortnet_testkit::timing::SEED;
    use sortnet_testkit::{Element, Rng, expected};

    use super::{First, PaddedLengths, PaddedSort, Second};
    use crate::dropin::Order;
    use crate::shapes::check_shapes;

    /// `longest` returns the longest slice a generated function of `T` sorts. The three numbers
    /// are those of `longest_padded_sort` in `xtask/src/bindings/dispatch.rs`, which writes the
    /// sizes of the included file: a longer slice goes to the splits or to another sort.
    fn longest<T>() -> usize {
        match size_of::<T>() {
            1 | 2 => 512,
            4 => 256,
            _ => 64,
        }
    }

    /// The two orders of every check.
    const ORDERS: [Order; 2] = [Order::Ascending, Order::Descending];

    /// The byte of a room beside the slice of a check.
    const FILL: u8 = 0xA5;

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
                <$ty as PaddedSort<$cpu>>::sort(cpu, values, order)
            });)*
        };
    }

    /// `check_lengths` sorts every length from every shape of input.
    fn check_lengths<T: Element>(sort: fn(&mut [T], Order) -> bool) {
        let mut rng = Rng::new(SEED);
        let longest = longest::<T>();
        for order in ORDERS {
            for length in 0..=longest {
                check_shapes(&mut rng, length, order, sort);
            }
            let mut longer: Vec<T> = (0..=longest).map(|_| T::random(&mut rng)).collect();
            assert!(
                !sort(&mut longer, order),
                "no size holds {} values",
                longest + 1
            );
        }
    }

    /// `check_edges` sorts every length at both edges of a room between two reserved pages, so
    /// an access outside the slice at the edge stops the run, and compares the bytes at the
    /// other side of the slice.
    fn check_edges<T: Element>(sort: fn(&mut [T], Order) -> bool) {
        let mut rng = Rng::new(SEED);
        let longest = longest::<T>();
        for edge in [Edge::Start, Edge::End] {
            let mut pages = Pages::reserve_beside::<T>(longest, edge);
            for order in ORDERS {
                for length in 1..=longest {
                    let input: Vec<T> = (0..length).map(|_| T::random(&mut rng)).collect();
                    pages.fill(FILL);
                    let values = pages.slice_at::<T>(length, edge);
                    values.copy_from_slice(&input);
                    assert!(sort(values, order), "a size holds {length} values");
                    let wanted = expected(&input, order);
                    assert!(
                        values.iter().zip(&wanted).all(|(&a, &b)| T::same(a, b)),
                        "{length} values of {} in {order:?}",
                        std::any::type_name::<T>(),
                    );
                    let start = values.as_ptr().addr();
                    let written = start..start + size_of_val(values);
                    assert_eq!(
                        pages.untouched_outside::<u8>(&[written], FILL),
                        None,
                        "a byte beside {length} values of {} changed",
                        std::any::type_name::<T>(),
                    );
                }
            }
        }
    }

    #[test]
    fn every_length_sorts_like_the_reference_on_the_first_feature_set() {
        every_type!(check_lengths, First);
    }

    #[test]
    fn every_length_sorts_like_the_reference_on_the_second_feature_set() {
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

    /// The route of the processor takes every length up to the longest length of the table, and
    /// a longer slice of a type with parts.
    #[test]
    fn the_route_takes_the_lengths_of_the_table() {
        let (lengths, parts) = if First::detect().is_some() {
            (
                <u64 as PaddedLengths<First>>::LENGTHS,
                <u64 as PaddedLengths<First>>::PARTS,
            )
        } else if Second::detect().is_some() {
            (
                <u64 as PaddedLengths<Second>>::LENGTHS,
                <u64 as PaddedLengths<Second>>::PARTS,
            )
        } else {
            return;
        };
        for length in 0..=longest::<u64>() + 1 {
            let mut values: Vec<u64> = (0..length as u64).rev().collect();
            let sorted = super::sort(&mut values, Order::Ascending);
            let takes = parts.is_some() || length <= *lengths.end();
            assert_eq!(sorted, takes, "{length} values");
            assert!(!sorted || values.is_sorted(), "{length} values");
        }
    }
}
