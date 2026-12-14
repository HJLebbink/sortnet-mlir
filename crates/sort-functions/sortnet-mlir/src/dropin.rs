//! The drop-in sort of design decision D21: [`sort`] and [`sort_unstable`] take a
//! slice of any length and sort the slice in place. A caller of the two functions
//! needs to know neither the generated sizes nor the 64-byte alignment of design
//! decision D6.
//!
//! A slice of two values or more goes to the generated AVX-512 sort that `llvm-mca`
//! models with the fewest cycles of the sizes that hold the slice, when the processor
//! has AVX-512. `cargo xtask gen` compares the listings of one type and one order and
//! writes the size of each length into the dispatcher. The dispatcher reads and writes
//! exactly the values of the slice, with masked moves. The slice needs no copy into an
//! aligned array, and no place behind the values is read or written (design decision
//! D4). From the switch length of the element type, the slice goes to the split rounds
//! of the long-list sort instead, and a generated listing finishes every part the
//! rounds leave short enough. The long-list sort holds the pair of lengths of each
//! type. The two types of 8 bits have no compress instruction that reaches a value, so
//! above the largest listing the two types go to the counting sort of the `counting`
//! module, which needs no CPU feature at all. Every other case goes to Rust's sort. No
//! generated AVX2 code and no generated SSE4.2 code takes part in the dispatcher, and a
//! masked move needs AVX-512, so on another processor every slice that no listing holds
//! goes to the counting sort or to Rust's sort, and no feature set crate is part of the
//! build.

use crate::counting;
#[cfg(sortnet_asm_x86)]
use crate::qsort;
#[cfg(sortnet_asm_x86)]
use sortnet_mlir_avx512::Avx512;
#[cfg(sortnet_asm_x86)]
use std::sync::OnceLock;

/// `Order` is the direction a [`sort`] sorts in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Order {
    /// The smallest value first.
    Ascending,
    /// The largest value first: the ascending result reversed.
    Descending,
}

/// `sort_unstable` sorts `values` in place in ascending order. The result equals
/// what `values.sort_unstable()` returns for the integers, and what
/// `values.sort_unstable_by(|a, b| a.total_cmp(b))` returns for the floats (design
/// decision D3).
pub fn sort_unstable<T: SortElement>(values: &mut [T]) {
    sort(values, Order::Ascending);
}

/// `sort` sorts `values` in place in `order`. A descending result is the ascending
/// result reversed, so the function returns what [`sort_unstable`] returns in the
/// other direction.
pub fn sort<T: SortElement>(values: &mut [T], order: Order) {
    if values.len() < 2 {
        return;
    }
    // The generated listings come first. The listings hold every slice of at most 512
    // values, and the ordered read answers only above that length, so a short slice
    // pays no call to the ordered read.
    #[cfg(sortnet_asm_x86)]
    if let Some(cpu) = avx512()
        && (T::sort_generated(cpu, values, order)
            || T::sort_ordered(cpu, values, order)
            || T::sort_long(cpu, values, order))
    {
        return;
    }
    if T::sort_counting(values, order) {
        return;
    }
    T::sort_reference(values, order);
}

/// `avx512` returns the AVX-512 token of the processor. The first call tests the
/// processor once per process, not once per call, because a sort of sixteen values
/// is short next to a CPUID instruction (design decision D6).
#[cfg(sortnet_asm_x86)]
pub(crate) fn avx512() -> Option<Avx512> {
    static TOKEN: OnceLock<Option<Avx512>> = OnceLock::new();
    *TOKEN.get_or_init(Avx512::detect)
}

/// `SortElement` is the element type of [`sort`] and [`sort_unstable`]: one of
/// the ten types the generated sorts cover. The trait is sealed, so a program
/// cannot add a type to that list.
pub trait SortElement: Copy + private::Sealed {
    /// `sort_reference` sorts `values` the way Rust's sort does: `sort_unstable`
    /// for the integers and `sort_unstable_by(total_cmp)` for the floats, with
    /// the result reversed for a descending order.
    #[doc(hidden)]
    fn sort_reference(values: &mut [Self], order: Order);

    /// `sort_ordered` sorts `values` with the guard of the `ordered` module, which
    /// reads the slice once and reports whether the read already stood in `order` or
    /// in the opposite order. The guard declines a slice that a generated listing
    /// holds, and declines values that stand in neither order, which leaves the split
    /// rounds or the counting sort to take the slice.
    #[cfg(sortnet_asm_x86)]
    #[doc(hidden)]
    fn sort_ordered(cpu: Avx512, values: &mut [Self], order: Order) -> bool;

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
    /// `Sealed` keeps [`super::SortElement`] to the element types that the
    /// generated sorts cover.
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

            #[cfg(sortnet_asm_x86)]
            fn sort_ordered(cpu: Avx512, values: &mut [Self], order: Order) -> bool {
                crate::ordered::sort(cpu, values, order)
            }

            #[cfg(sortnet_asm_x86)]
            fn sort_generated(cpu: Avx512, values: &mut [Self], order: Order) -> bool {
                values.len() < <$ty as qsort::Rounds>::SWITCH
                    && dispatch::$dispatch(cpu, values, order)
            }

            #[cfg(sortnet_asm_x86)]
            fn sort_long(cpu: Avx512, values: &mut [Self], order: Order) -> bool {
                <$ty as qsort::Rounds>::sort(cpu, values, order)
            }

            fn sort_counting(values: &mut [Self], order: Order) -> bool {
                <$ty as counting::Counted>::sort(values, order)
            }
        }

        impl private::Sealed for $ty {}
    )*};
}

include!(concat!(env!("OUT_DIR"), "/dispatch_stub.rs"));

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
