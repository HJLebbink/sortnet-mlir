//! The view of a slice of integers as a slice of another integer type of equal width. The drop-in
//! sorts need the view on every target, so the file stands apart from the steps that serve a
//! listing.

#![allow(
    unsafe_code,
    reason = "no safe function of Rust returns a slice of integers as another integer type"
)]

/// `Word` is the integer type of the width of `usize`, and `SignedWord` of the width of `isize`.
#[cfg(target_pointer_width = "64")]
pub(crate) type Word = u64;
#[cfg(target_pointer_width = "64")]
pub(crate) type SignedWord = i64;
#[cfg(target_pointer_width = "32")]
pub(crate) type Word = u32;
#[cfg(target_pointer_width = "32")]
pub(crate) type SignedWord = i32;

/// `Bits` is an integer type of which every bit pattern is a value.
pub(crate) trait Bits: Copy + Default {
    /// `widen` returns the bits of the value, with zeros above the bits.
    fn widen(self) -> u64;

    /// `narrow` returns the value of the lowest bits of `bits`.
    fn narrow(bits: u64) -> Self;
}

/// `bits!` writes the [`Bits`] impl of each integer type, beside the unsigned type of equal width.
macro_rules! bits {
    ($($ty:ty, $unsigned:ty;)*) => {$(
        impl Bits for $ty {
            #[inline]
            fn widen(self) -> u64 {
                self as $unsigned as u64
            }

            #[inline]
            fn narrow(bits: u64) -> Self {
                bits as $ty
            }
        }
    )*};
}
bits! {
    u32, u32;
    i32, u32;
    u64, u64;
    i64, u64;
    usize, usize;
    isize, usize;
}

/// `view` returns the values as values of `Other` with equal bits, or nothing where the two types
/// have different widths.
#[inline]
pub(crate) fn view<Own: Bits, Other: Bits>(values: &mut [Own]) -> Option<&mut [Other]> {
    if size_of::<Own>() != size_of::<Other>() || align_of::<Own>() != align_of::<Other>() {
        return None;
    }
    // SAFETY: the two types have equal size and equal alignment, and every bit pattern is a valid
    // value of both types, which `Bits` says.
    Some(unsafe {
        std::slice::from_raw_parts_mut(values.as_mut_ptr().cast::<Other>(), values.len())
    })
}

/// `as_words` is [`view`] for a caller that names two types of equal width, such as `usize` and
/// [`Word`].
#[inline]
pub(crate) fn as_words<Own: Bits, Other: Bits>(values: &mut [Own]) -> &mut [Other] {
    view(values).expect("the two integer types have equal width")
}
