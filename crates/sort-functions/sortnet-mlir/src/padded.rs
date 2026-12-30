//! The drop-in sort of the CPU feature sets whose generated functions have no masked form: SVE2
//! and NEON on Arm, AVX2 and SSE4.2 on x86-64 (design decision D21).
//!
//! The generated functions of the four feature sets load and store whole registers, so the last
//! values go through an array. [`PaddedSort::sort`] takes the smallest generated size that holds
//! the slice. The generated function sorts the first values, whole registers, in place, and reads
//! and writes the last values in an array of the size that is left. Behind the last values, the
//! array holds the value that sorts last. A slice that fills the size needs no array, and a slice
//! of at most one register goes through an array as a whole.
//!
//! Both copies move whole registers, and no load reads bytes of two earlier stores. A
//! processor answers a load from a store that has not reached the cache only when one store
//! holds every byte of the load, so a copy in smaller pieces would stall the sort. The two
//! copies and the registers of the copies stand in the `raw` module.

use std::mem::size_of;
use std::ops::RangeInclusive;
use std::sync::OnceLock;

use crate::N64;
use crate::blocks::Splits;
use crate::dropin::Order;
use crate::order::{self, Looks, Neighbors};
use crate::raw::{Numbers, Parts, keys_of, on_feature, sort_in_array, units};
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
            short::sort($values, units(short::LONGEST), $order);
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
// time. A row with `None` leaves a longer slice to the counting sort.
// On the Cortex-X925, one function of 256 values of 32 bits takes more time than two functions of
// 128 values and a split. On the i9-11900K, the function of 256 values takes less time. A slice of
// few distinct values pays for the longer parts, because a function does the whole work on every
// input: 2,000 values drawn from 16 values take a quarter more time with AVX2 than in parts of 128
// values, and still less time than Rust's sort.
#[cfg(target_arch = "x86_64")]
padded_lengths! {
    // AVX2, SSE4.2
    PaddedLengths;
    u8 9..=512 => None, 9..=512 => None;
    i8 9..=512 => None, 9..=512 => None;
    u16 9..=512 => Some(512), 9..=512 => Some(512);
    i16 9..=512 => Some(512), 9..=512 => Some(512);
    u32 9..=256 => Some(256), 9..=256 => Some(256);
    i32 9..=256 => Some(256), 9..=256 => Some(256);
    u64 9..=64 => Some(64), 9..=64 => Some(64);
    i64 9..=64 => Some(64), 9..=64 => Some(64);
    f32 8..=256 => Some(256), 9..=256 => Some(256);
    f64 9..=64 => Some(64), 9..=64 => Some(64);
    N64 9..=64 => Some(64), 9..=64 => Some(64);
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
    N64 9..=64 => Some(64), 9..=64 => Some(64);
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
/// in the sorts of the `pairs` module, where the call of the function costs a sort of few values.
#[inline]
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
    T: Neighbors,
    First: Looks<T>,
    Second: Looks<T>,
    T: PaddedLengths<First> + PaddedSort<First> + PaddedLengths<Second> + PaddedSort<Second>,
    T: Split<
            Key: PaddedSort<First> + PaddedSort<Second>,
            Number: PaddedSort<First> + PaddedSort<Second>,
        >,
    First: Splits<T::Key> + Splits<T::Number>,
    Second: Splits<T::Key> + Splits<T::Number>,
{
    match cpu() {
        Some(Cpu::First(cpu)) => on_feature(cpu, sort_first, values, (cpu, order)),
        Some(Cpu::Second(cpu)) => on_feature(cpu, sort_second, values, (cpu, order)),
        None => false,
    }
}

/// `routes!` writes the route of each feature set: the check of the order, and [`sort_on`]. The
/// check is built into the function, so a slice that stands in order costs one call.
macro_rules! routes {
    ($($cpu:ident $name:ident $feature:literal;)*) => {$(
        #[target_feature(enable = $feature)]
        fn $name<T>(values: &mut [T], (cpu, order): ($cpu, Order)) -> bool
        where
            T: Neighbors + PaddedLengths<$cpu> + PaddedSort<$cpu>,
            T: Split<Key: PaddedSort<$cpu>, Number: PaddedSort<$cpu>>,
            $cpu: Splits<T::Key> + Splits<T::Number> + Looks<T> + Numbers,
        {
            if order::settle::<_, _, ()>(cpu, values, &mut [], order) {
                return true;
            }
            let (longest, parts) = (*T::LENGTHS.end(), T::PARTS);
            if let Some(numbers) = T::numbers::<_, ()>(cpu, values)
                && let Some(part) = parts
            {
                if numbers.len() > longest || split::splits_two::<$cpu, T::Number, ()>(numbers) {
                    split::sort_numbers(cpu, numbers, order, part);
                    return true;
                }
                return PaddedSort::sort(cpu, numbers, order);
            }
            sort_on(cpu, values, order)
        }
    )*};
}
#[cfg(target_arch = "x86_64")]
routes! { First sort_first "avx2"; Second sort_second "sse4.2"; }
#[cfg(target_arch = "aarch64")]
routes! { First sort_first "neon"; Second sort_second "neon"; }

/// `sort_on` is [`sort`] on the feature set that `cpu` proves.
#[inline(always)]
fn sort_on<Cpu: Splits<T::Key>, T>(cpu: Cpu, values: &mut [T], order: Order) -> bool
where
    T: PaddedLengths<Cpu> + PaddedSort<Cpu> + Split<Key: PaddedSort<Cpu>>,
{
    let (shortest, longest) = T::LENGTHS.into_inner();
    if values.len() < shortest {
        short::sort(values, units(short::LONGEST), order);
        return true;
    }
    if values.len() <= longest
        && !(T::PARTS.is_some() && split::splits_two::<Cpu, T::Key, ()>(keys_of(values)))
    {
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

    use super::{First, PaddedLengths, PaddedSort, Second, on_feature};
    use crate::N64;
    use crate::dropin::Order;
    use crate::raw::{Numbers, numbers_of};
    use crate::shapes::check_shapes;
    use crate::short;

    /// `longest` returns the longest slice a generated function of `T` sorts. The three numbers
    /// are the numbers of `longest_padded_sort` in `xtask/src/bindings/dispatch.rs`, which writes
    /// the sizes of the included file: a longer slice goes to the splits or to another sort.
    fn longest<T>() -> usize {
        match size_of::<T>() {
            1 | 2 => 512,
            4 => 256,
            _ => 64,
        }
    }

    /// The two orders of every check.
    const ORDERS: [Order; 2] = [Order::Ascending, Order::Descending];

    /// `every_type!` runs one check for the ten element types on the feature set `$cpu`, where
    /// the processor has the feature set.
    macro_rules! every_type {
        ($check:ident, $cpu:ty) => {
            if <$cpu>::detect().is_some() {
                every_type!($check, $cpu, u8 i8 u16 i16 u32 i32 u64 i64 f32 f64);
                every_type!($check, $cpu, N64);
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
                    pages.check_sort(edge, "random", &input, order, sort);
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

    /// `check_numbers` puts each value that [`N64`] leaves out at every place of a slice
    /// of numbers.
    fn check_numbers(cpu: Option<impl Numbers>) {
        let Some(cpu) = cpu else { return };
        let mut rng = Rng::new(SEED);
        for length in 8..=70 {
            let numbers: Vec<N64> = (0..length).map(|_| Element::random(&mut rng)).collect();
            let mut doubles: Vec<f64> = numbers.iter().map(|number| number.get()).collect();
            doubles[length / 2] = 0.0;
            assert!(numbers_of(cpu, &mut doubles).is_some(), "{length} numbers");
            for place in 0..length {
                for other in [
                    f64::NAN,
                    -f64::NAN,
                    f64::from_bits(0x7FF0_0000_0000_0001),
                    -0.0,
                ] {
                    let kept = std::mem::replace(&mut doubles[place], other);
                    assert!(
                        numbers_of(cpu, &mut doubles).is_none(),
                        "{other} at {place}"
                    );
                    doubles[place] = kept;
                }
            }
        }
    }

    #[test]
    fn a_nan_or_a_minus_zero_at_any_place_keeps_a_slice_from_the_sorts_of_numbers() {
        check_numbers(First::detect());
        check_numbers(Second::detect());
    }

    /// `route!` checks the route of the feature set `$cpu` on every shape of input, where the
    /// processor has the feature set. The drop-in sort of the processor of a test may take a
    /// faster feature set, so the test calls the route itself.
    macro_rules! route {
        ($cpu:ident $route:ident, $($ty:ty)*) => {
            if let Some(cpu) = <$cpu>::detect() {
                let mut rng = Rng::new(SEED);
                let long = [127, 128, 129, 200, 256, 257, 300, 512, 513, 1_000, 4_097];
                for length in (short::LONGEST + 1..=70).chain(long) {
                    $(for order in ORDERS {
                        let takes = length <= *<$ty as PaddedLengths<$cpu>>::LENGTHS.end()
                            || <$ty as PaddedLengths<$cpu>>::PARTS.is_some();
                        check_shapes::<$ty>(&mut rng, length, order, |values, order| {
                            let sorted = on_feature(cpu, super::$route, values, (cpu, order));
                            if !sorted && !takes {
                                values.copy_from_slice(&expected(values, order));
                            }
                            sorted || !takes
                        });
                    })*
                }
            }
        };
    }

    #[test]
    fn the_route_of_each_feature_set_sorts_like_the_reference() {
        route!(First sort_first, u8 i8 u16 i16 u32 i32 u64 i64 f32 f64);
        route!(Second sort_second, u8 i8 u16 i16 u32 i32 u64 i64 f32 f64);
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
        for length in short::LONGEST + 1..=longest::<u64>() + 1 {
            let mut values: Vec<u64> = (0..length as u64).rev().collect();
            let sorted = super::sort(&mut values, Order::Ascending);
            let takes = parts.is_some() || length <= *lengths.end();
            assert_eq!(sorted, takes, "{length} values");
            assert!(!sorted || values.is_sorted(), "{length} values");
        }
    }
}
