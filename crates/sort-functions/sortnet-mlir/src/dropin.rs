//! The drop-in sort of design decision D21: [`sort_unstable_with_order`] and [`sort_unstable`] take a
//! slice of any length and sort the slice in place. A caller of the two functions
//! needs to know neither the generated sizes nor the 64-byte alignment of design
//! decision D6.
//!
//! A slice of nine values or more goes to the generated AVX-512 sort that `llvm-mca`
//! models with the fewest cycles of the sizes that hold the slice, when the processor
//! has AVX-512. `cargo xtask gen` compares the listings of one type and one order and
//! writes the size of each length into the dispatcher. The dispatcher reads and writes
//! exactly the values of the slice. The slice needs no copy into an
//! aligned array, and no place behind the values is read or written (design decision
//! D4). From the switch length of the element type, the slice goes to the split rounds
//! of the long-list sort instead, and a generated listing finishes every part the
//! rounds leave short enough. The long-list sort holds the pair of lengths of each
//! type. The two types of 8 bits have no compress instruction that reaches a value, so
//! above the largest listing the two types go to the counting sort of the `counting`
//! module, which needs no CPU feature at all.
//!
//! The `short` module sorts at most 8 values in registers, on every processor. The `order` module
//! then takes a slice that stands in order or in reverse order in front of every route. On a
//! processor without AVX-512, a longer slice goes to the generated sorts of AVX2, SSE4.2, SVE2 or
//! NEON. The `padded` module holds the lengths and the copy of the values that fill no whole
//! register, and the `split` module divides a longer slice into parts of such a length. Every other
//! case goes to the counting sort or to Rust's sort.

use crate::N64;
use crate::counting;
#[cfg(sortnet_padded)]
use crate::raw::units;
use crate::raw::view::{SignedWord, Word, as_words};
#[cfg(sortnet_padded)]
use crate::short;
#[cfg(sortnet_asm_x86)]
use crate::{Avx512, order, qsort};
#[cfg(sortnet_asm_x86)]
use std::sync::OnceLock;

#[cfg(sortnet_packaged)]
pub use crate::core_copy::Order;
#[cfg(not(sortnet_packaged))]
pub use sortnet_mlir_core::Order;

/// `sort_unstable` sorts `values` in place in ascending order.
///
/// For integers, the result equals the result of `values.sort_unstable()`. For floats, the result
/// equals the result of `values.sort_unstable_by(|a, b| a.total_cmp(b))`: negative NaN first,
/// `-0.0` in front of `0.0`, and positive NaN last. The function allocates no memory on the heap.
///
/// # Examples
///
/// ```
/// let mut values = [2.5f64, -1.0, f64::INFINITY, 0.0, -0.0];
/// sortnet_mlir::sort_unstable(&mut values);
/// assert_eq!(values, [-1.0, -0.0, 0.0, 2.5, f64::INFINITY]);
/// ```
pub fn sort_unstable<T: SortElement>(values: &mut [T]) {
    sort_unstable_with_order(values, Order::Ascending);
}

/// `sort_unstable_with_order` is [`sort_unstable`] with the order as an argument. A descending
/// result is the ascending result reversed.
///
/// # Examples
///
/// ```
/// use sortnet_mlir::{Order, sort_unstable_with_order};
///
/// let mut values = [3i16, -7, 12, 0];
/// sort_unstable_with_order(&mut values, Order::Descending);
/// assert_eq!(values, [12, 3, 0, -7]);
/// ```
pub fn sort_unstable_with_order<T: SortElement>(values: &mut [T], order: Order) {
    if values.len() < 2 {
        return;
    }
    #[cfg(sortnet_padded)]
    if T::sort_few(values, order) {
        return;
    }
    T::sort_many(values, order);
}

/// `avx512` returns the AVX-512 token of the processor. The first call tests the
/// processor once per process, not once per call, because a sort of sixteen values
/// is short next to a CPUID instruction (design decision D6).
#[cfg(sortnet_asm_x86)]
#[inline]
pub(crate) fn avx512() -> Option<Avx512> {
    static TOKEN: OnceLock<Option<Avx512>> = OnceLock::new();
    *TOKEN.get_or_init(Avx512::detect)
}

/// `SortElement` names the types that [`sort_unstable`] and [`sort_unstable_with_order`] sort: `u8`,
/// `u16`, `u32`, `u64`, `usize`, `i8`, `i16`, `i32`, `i64`, `isize`, `f32` and `f64`.
///
/// A generic function takes the trait as the bound of the type of the values. The trait is sealed,
/// so a program cannot add a type.
///
/// # Examples
///
/// ```
/// use sortnet_mlir::{SortElement, sort_unstable};
///
/// /// Returns the middle value of a slice that is not empty.
/// fn median<T: SortElement>(values: &mut [T]) -> T {
///     sort_unstable(values);
///     values[values.len() / 2]
/// }
///
/// assert_eq!(median(&mut [9u8, 1, 5]), 5);
/// ```
pub trait SortElement: Copy + private::Sealed {
    /// `sort_reference` sorts `values` the way Rust's sort does: `sort_unstable`
    /// for the integers and `sort_unstable_by(total_cmp)` for the floats, with
    /// the result reversed for a descending order.
    #[doc(hidden)]
    fn sort_reference(values: &mut [Self], order: Order);

    /// `sort_few` sorts at most 8 values and returns whether the slice is that short (the `short`
    /// module).
    #[cfg(sortnet_padded)]
    #[doc(hidden)]
    fn sort_few(values: &mut [Self], order: Order) -> bool;

    /// `sort_many` sorts more than 8 values: with the functions of the best CPU feature set
    /// that the processor has, or with a sort that needs no feature.
    #[doc(hidden)]
    fn sort_many(values: &mut [Self], order: Order);

    /// `sort_generated` sorts `values` with the generated AVX-512 sort that
    /// `llvm-mca` models with the fewest cycles of the sizes that hold the slice, and
    /// returns whether the generated sort ran. `values` has at least two places. The
    /// method declines when no size holds the slice, and from the switch length of the
    /// type, where the split rounds of [`Self::sort_long`] take the slice over.
    #[cfg(sortnet_asm_x86)]
    #[doc(hidden)]
    fn sort_generated(cpu: Avx512, values: &mut [Self], order: Order) -> bool;

    /// `sort_long` sorts `values` with the split rounds of the long-list sort and the
    /// generated sorts of the parts, and returns whether the rounds ran. `values` is
    /// of the switch length of the type or longer, which [`Self::sort_generated`]
    /// leaves to the rounds, and has at least two places. The types whose values no
    /// compress instruction reaches decline every call, because the types hold no
    /// long-list sort.
    #[cfg(sortnet_asm_x86)]
    #[doc(hidden)]
    fn sort_long(cpu: Avx512, values: &mut [Self], order: Order) -> bool;

    /// `sort_padded` sorts `values` with the generated sorts of a CPU feature set without a
    /// masked move and returns whether a generated sort ran: SVE2 or NEON on Arm, AVX2 or
    /// SSE4.2 on x86-64. The `padded` module holds the lengths that a generated sort takes.
    #[cfg(sortnet_padded)]
    #[doc(hidden)]
    fn sort_padded(values: &mut [Self], order: Order) -> bool;

    /// `sort_counting` sorts `values` with the counting sort of the type and returns
    /// whether the counting sort ran. The types whose whole key space fits one table
    /// of counters have a counting sort, for the lengths above the largest generated
    /// listing. Every other type and every length a generated listing holds declines
    /// the call. The function needs no capability token: a histogram counts with the
    /// instructions every processor has.
    #[doc(hidden)]
    fn sort_counting(values: &mut [Self], order: Order) -> bool;
}

mod private {
    /// `Sealed` keeps [`super::SortElement`] to the element types that the crate sorts.
    pub trait Sealed {}
}

/// `element_sort!` writes the [`SortElement`] impl of one element type: the
/// dispatcher of the generated sizes of the type, and the reference sort that must
/// return exactly what Rust's sort returns. Rust's `sort_unstable` serves the
/// integers, and `sort_unstable_by` with `total_cmp` serves the floats (design
/// decision D3). `cargo xtask gen` writes the call below into
/// `generated/rust/dispatch_stub.rs`, one line per element type of the catalog that
/// has a dispatcher, each beside that dispatcher and the reference sort of the type,
/// so a type cannot join the library here and be missing from the dispatchers there
/// (design decision D21). The generated file defines `LARGEST_GENERATED`, the largest
/// count of values a generated listing holds, from the catalog. The long-list sort and
/// the counting sort take the longer slices. A stop length of a type stands at or
/// below the largest count, and a switch length stands at most one place above the
/// largest count.
macro_rules! element_sort {
    ($($ty:ty => $dispatch:ident, $reference:expr),* $(,)?) => {$(
        impl SortElement for $ty {
            fn sort_reference(values: &mut [Self], order: Order) {
                ($reference)(values);
                if let Order::Descending = order {
                    values.reverse();
                }
            }

            #[cfg(sortnet_padded)]
            #[inline(always)]
            fn sort_few(values: &mut [Self], order: Order) -> bool {
                short::sort_few(values, units(values.len()), order)
            }

            #[inline(never)]
            fn sort_many(values: &mut [Self], order: Order) {
                #[cfg(sortnet_asm_x86)]
                if let Some(cpu) = avx512()
                    && (order::settle::<_, _, ()>(cpu, values, &mut [], order)
                        || <Self as qsort::Rounds>::sort_numbers(cpu, values, order)
                        || values.len() > qsort::LISTED && Self::sort_long(cpu, values, order)
                        || Self::sort_generated(cpu, values, order))
                {
                    return;
                }
                #[cfg(sortnet_padded)]
                if Self::sort_padded(values, order) {
                    return;
                }
                if Self::sort_counting(values, order) {
                    return;
                }
                Self::sort_reference(values, order);
            }

            #[cfg(sortnet_asm_x86)]
            fn sort_generated(cpu: Avx512, values: &mut [Self], order: Order) -> bool {
                values.len() < <$ty as qsort::Rounds>::SWITCH && dispatch::$dispatch(cpu, values, order)
            }

            #[cfg(sortnet_asm_x86)]
            fn sort_long(cpu: Avx512, values: &mut [Self], order: Order) -> bool {
                <$ty as qsort::Rounds>::sort(cpu, values, order)
            }

            #[cfg(sortnet_padded)]
            fn sort_padded(values: &mut [Self], order: Order) -> bool {
                crate::padded::sort(values, order)
            }

            fn sort_counting(values: &mut [Self], order: Order) -> bool {
                <$ty as counting::Counted>::sort(values, order)
            }
        }

        impl private::Sealed for $ty {}
    )*};
}

include!(concat!(env!("OUT_DIR"), "/dispatch_stub.rs"));

/// `pointer_sort!` writes the [`SortElement`] impl of an integer type of the width of a pointer:
/// every method calls the method of the integer type of equal width.
macro_rules! pointer_sort {
    ($($ty:ty => $word:ty;)*) => {$(
        impl SortElement for $ty {
            fn sort_reference(values: &mut [Self], order: Order) {
                <$word>::sort_reference(as_words(values), order);
            }

            #[cfg(sortnet_padded)]
            #[inline(always)]
            fn sort_few(values: &mut [Self], order: Order) -> bool {
                <$word>::sort_few(as_words(values), order)
            }

            #[inline]
            fn sort_many(values: &mut [Self], order: Order) {
                <$word>::sort_many(as_words(values), order);
            }

            #[cfg(sortnet_asm_x86)]
            fn sort_generated(cpu: Avx512, values: &mut [Self], order: Order) -> bool {
                <$word>::sort_generated(cpu, as_words(values), order)
            }

            #[cfg(sortnet_asm_x86)]
            fn sort_long(cpu: Avx512, values: &mut [Self], order: Order) -> bool {
                <$word>::sort_long(cpu, as_words(values), order)
            }

            #[cfg(sortnet_padded)]
            fn sort_padded(values: &mut [Self], order: Order) -> bool {
                <$word>::sort_padded(as_words(values), order)
            }

            fn sort_counting(values: &mut [Self], order: Order) -> bool {
                <$word>::sort_counting(as_words(values), order)
            }
        }

        impl private::Sealed for $ty {}
    )*};
}
pointer_sort! {
    usize => Word;
    isize => SignedWord;
}

/// The dispatcher that `cargo xtask gen` writes holds the generated sizes: one
/// function per element type picks, for every length, the size whose listing the model
/// rates the cheapest of the sizes that hold the slice, and one function per element
/// type and size sorts a slice with the drop-in form of the generated function of that
/// size. The picker compares the modelled cycles of the listings of the type and order,
/// so one size takes the slices of several lengths. The drop-in form of a size is the
/// method of the AVX-512 token that sorts a slice, which only the processor of that
/// feature set runs.
#[cfg(sortnet_asm_x86)]
pub(crate) mod dispatch {
    include!(concat!(env!("OUT_DIR"), "/dispatch.rs"));
}
