//! The shared types of the `sortnet-mlir` crates: the 64-byte alignment of design
//! decision D6, which every sort method of every CPU feature set asks for, and the
//! direction of a sort.
//!
//! A program depends on `sortnet-mlir`, which re-exports [`Aligned`] and [`Order`],
//! and on no other crate of the family (design decision D20). The crate holds no listing,
//! no capability token and no dependency, and the build of the crate runs no LLVM
//! tool. The package of the release carries a copy of the sources of the crate,
//! because the drop-in sorts of four CPU feature sets copy a slice into an
//! [`Aligned`] array (design decision D25).
//!
//! The x86 listings call the stack probe that Linux does not provide, so the crate
//! defines the probe too: every feature set crate of the x86 feature sets depends on
//! the core crate, which keeps the definition to one object file.

/// A value stored at a 64-byte boundary. Every array that the listings sort must start
/// at a 64-byte boundary, because the listings load and store the array with aligned
/// moves (design decision D6).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(C, align(64))]
pub struct Aligned<T>(pub T);

/// A half-precision float: one sign bit, five exponent bits and ten mantissa
/// bits, the format the AVX-512 FP16 feature set compares with `vminph` and `vmaxph`.
///
/// Rust has no 16-bit float, so the sort methods of the AVX-512 FP16 feature set take
/// the `F16` type (design decision D3). `F16` holds the bits of a value and compares
/// the bits the way [`f32::total_cmp`] compares the bits of a float, so that a sort
/// returns the order of the bits and not the order that `==` gives, where NaN is less
/// than nothing and a negative zero equals a positive zero.
///
/// Two values are equal when the bits of the two values are equal, which is what the
/// checks of the generated sorts compare. A NaN is therefore never equal to another
/// NaN, but the total order places the NaN where the total order places the bits of the
/// NaN.
///
/// A listing takes a pointer to the value and reads the 16 bits of the value directly,
/// so the layout is the layout of the 16 bits.
#[derive(Clone, Copy, Default)]
#[repr(transparent)]
pub struct F16(u16);

/// A brain-float: one sign bit, eight exponent bits and seven mantissa bits,
/// the upper half of an `f32`. The AVX10.2 feature set compares `BF16` with
/// `vminbf16` and `vmaxbf16` (design decision D3), and no older feature set has the two
/// instructions, so no other feature set sorts the type.
///
/// The type is [`F16`] in every other way, the layout of the 16 bits included.
#[derive(Clone, Copy, Default)]
#[repr(transparent)]
pub struct BF16(u16);

/// An `f64` that is no NaN and not `-0.0`. The hardware minimum and maximum order such values as
/// [`f64::total_cmp`] does, and two equal values have equal bits, so a sort function for `N64`
/// compares with the hardware instructions and still keeps every value (design decision D3).
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(transparent)]
pub struct N64(f64);

impl N64 {
    /// `new` returns `value`, or nothing for a NaN and for `-0.0`.
    #[inline(always)]
    pub fn new(value: f64) -> Option<Self> {
        let zero = value.to_bits() == (-0.0_f64).to_bits();
        (!value.is_nan() && !zero).then_some(Self(value))
    }

    /// `get` returns the float.
    #[inline(always)]
    pub fn get(self) -> f64 {
        self.0
    }

    /// `total_cmp` compares two values as [`f64::total_cmp`] does.
    #[inline(always)]
    pub fn total_cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&other.0)
    }
}

impl Eq for N64 {}

impl Ord for N64 {
    #[inline(always)]
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.total_cmp(other)
    }
}

/// Each compare is one instruction, because the numeric order of two values is the total order.
impl PartialOrd for N64 {
    #[inline(always)]
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }

    #[inline(always)]
    fn lt(&self, other: &Self) -> bool {
        self.0 < other.0
    }

    #[inline(always)]
    fn le(&self, other: &Self) -> bool {
        self.0 <= other.0
    }

    #[inline(always)]
    fn gt(&self, other: &Self) -> bool {
        self.0 > other.0
    }

    #[inline(always)]
    fn ge(&self, other: &Self) -> bool {
        self.0 >= other.0
    }
}

/// `Order` is the direction a sort puts the values of a slice in.
///
/// An ascending sort puts the smaller of two values at the lower place of the slice and the
/// larger at the higher place. A descending sort is the ascending result reversed, so the
/// larger of two values stands at the lower place. The sort functions and the reference sort
/// that a check compares an answer with take one value of `Order` for the direction, so the
/// library and the tools share one enum (rule 4 of `docs/design-rules.md`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Order {
    /// The smallest value first.
    Ascending,
    /// The largest value first: the ascending result reversed.
    Descending,
}

/// The two 16-bit floats: one 16-bit layout, one total order, and one set of methods,
/// over two splits of the exponent and the mantissa. `mantissa_bits` is the width of the
/// fraction, and `bias` the number subtracted from the exponent field of a normal value.
macro_rules! float16 {
    ($name:ident, $mantissa_bits:expr, $bias:expr) => {
        impl $name {
            /// The bits of the sign of a value.
            const SIGN: u16 = 0x8000;
            /// The bits of everything but the sign of a value.
            const MAGNITUDE: u16 = 0x7FFF;
            /// The bits of everything but the sign of an `f32`, which
            /// [`Self::from_f32`] reads.
            const F32_MAGNITUDE: u32 = 0x7FFF_FFFF;
            /// The value of the lowest fraction bit of a subnormal value, which is the
            /// smallest subnormal of the format. The code writes the bits out, because an
            /// `f32` holds the exponent as a subnormal and a constant cannot call a routine
            /// of `libm` to reach the value.
            const UNIT: f32 = f32::from_bits({
                // The exponent of the smallest subnormal. An `f32` names the
                // exponent of a normal value and counts a subnormal one in steps
                // of 2^-149, the smallest value an `f32` has.
                let exponent = 1 - $bias as i32 - $mantissa_bits as i32;
                if exponent >= -126 {
                    ((exponent + 127) as u32) << 23
                } else {
                    1_u32 << (exponent + 149)
                }
            });
            /// The bits of the exponent field of an infinite or a NaN value.
            const MAX_EXP: u16 = (1 << (16 - $mantissa_bits - 1)) - 1;
            /// The bits that select the exponent field.
            const EXP: u16 = Self::MAX_EXP << $mantissa_bits;
            /// The bits that select the fraction.
            const FRAC: u16 = (1 << $mantissa_bits) - 1;
            /// The bits of an infinity: every exponent bit and no fraction bit.
            const INFINITY_BITS: u16 = Self::EXP;
            /// The bits of a quiet NaN: the bits of an infinity plus the highest
            /// fraction bit, the fraction that says "not a number" where the other
            /// fractions of that exponent say a payload.
            const NAN_BITS: u16 = Self::EXP | (1 << ($mantissa_bits - 1));
            /// The bits of the largest finite value: the greatest exponent a
            /// normal value may have, with every fraction bit set.
            const MAX_BITS: u16 = (Self::EXP - 1) | Self::FRAC;
            /// The bits of one: the bias in the exponent field, no fraction.
            const ONE_BITS: u16 = ($bias as u16) << $mantissa_bits;

            /// Zero.
            pub const ZERO: Self = Self(0);
            /// A NaN with no payload. The total order sorts the NaN after every number
            /// of the sign of the NaN, as `total_cmp` orders the NaN.
            pub const NAN: Self = Self(Self::NAN_BITS);
            /// Positive infinity, the value that sorts after every number.
            pub const INFINITY: Self = Self(Self::INFINITY_BITS);
            /// Negative infinity, the value that sorts before every number.
            pub const NEG_INFINITY: Self = Self(Self::SIGN | Self::INFINITY_BITS);
            /// The largest finite value.
            pub const MAX: Self = Self(Self::MAX_BITS);
            /// The smallest finite value, which is [`Self::MAX`] with the sign bit
            /// flipped.
            pub const MIN: Self = Self(Self::SIGN | Self::MAX_BITS);
            /// The smallest value above zero with a normal exponent: the smallest
            /// exponent a normal value may have, and no fraction.
            pub const MIN_POSITIVE: Self = Self(1 << $mantissa_bits);
            /// The smallest value above zero of all: a fraction of one and no
            /// exponent, which is what an exponent field of none says.
            pub const SMALLEST_SUBNORMAL: Self = Self(1);
            /// One.
            pub const ONE: Self = Self(Self::ONE_BITS);

            /// `key` returns the integer that orders `bits`: the values of one
            /// sign in the order of the magnitude of the values, every negative value
            /// below every non-negative value, and every bit pattern under a key of the
            /// pattern's own. The transform is [`f32::total_cmp`] moved to a 16-bit
            /// format, so a network that compares the integers sorts the values
            /// (design decision D3).
            const fn key(bits: u16) -> i32 {
                let as_int = bits as i32;
                if bits & Self::SIGN == 0 {
                    as_int
                } else {
                    !as_int
                }
            }

            /// `from_bits` returns the value whose bits are `bits`, of whatever
            /// kind the bits are: a NaN, an infinity, a subnormal, or a negative
            /// zero.
            #[inline]
            pub const fn from_bits(bits: u16) -> Self {
                Self(bits)
            }

            /// `to_bits` returns the bits of the value.
            #[inline]
            pub const fn to_bits(self) -> u16 {
                self.0
            }

            /// `is_nan` tells whether the value is a NaN, which is a value the
            /// comparisons of `==` and of `<` answer with false.
            #[inline]
            pub const fn is_nan(self) -> bool {
                self.0 & Self::EXP == Self::EXP && self.0 & Self::FRAC != 0
            }

            /// `to_f32` returns the value as an `f32`, which holds every value of
            /// the 16-bit format: one fraction with more bits to write the fraction
            /// in, and an exponent range that reaches further both ways. A NaN
            /// becomes an `f32` NaN of the sign of the value, losing the payload no
            /// `f32` could hold anyway.
            const fn to_f32(self) -> f32 {
                let magnitude = self.0 & Self::MAGNITUDE;
                let field = (magnitude >> $mantissa_bits) as u32;
                let fraction = magnitude & Self::FRAC;
                let value = if magnitude >= Self::INFINITY_BITS {
                    if magnitude == Self::INFINITY_BITS {
                        f32::INFINITY
                    } else {
                        f32::NAN
                    }
                } else if field == 0 {
                    // A subnormal value counts units of the format. The product is exact,
                    // because the count needs at most the mantissa bits of the format.
                    (fraction as f32) * Self::UNIT
                } else {
                    // A normal value is a normal `f32` too: the exponent field moves by the
                    // difference of the two biases, and the fraction bits stand in front.
                    f32::from_bits(
                        (field + 127 - $bias) << 23 | (fraction as u32) << (23 - $mantissa_bits),
                    )
                };
                if self.is_negative() { -value } else { value }
            }

            /// `from_f32` returns the value nearest to `value`, breaking a tie
            /// for the value whose last fraction bit is even, as IEEE 754
            /// rounds. A magnitude beyond the largest becomes an infinity of the
            /// same sign, and a NaN becomes a quiet NaN of that sign.
            pub fn from_f32(value: f32) -> Self {
                let bits = value.to_bits();
                let sign = if bits & 0x8000_0000 != 0 {
                    Self::SIGN
                } else {
                    0
                };
                let magnitude = bits & Self::F32_MAGNITUDE;
                if magnitude >= f32::INFINITY.to_bits() {
                    // An infinity, or a NaN, which has no payload to keep.
                    return Self(if magnitude > f32::INFINITY.to_bits() {
                        sign | Self::NAN_BITS
                    } else {
                        sign | Self::INFINITY_BITS
                    });
                }
                // The significand of the value, and the exponent field of the value in the
                // 16-bit format. The significand of a normal `f32` carries the hidden bit. A
                // subnormal `f32` has no hidden bit and the exponent of the field 1.
                let (significand, field) = if magnitude < 1 << 23 {
                    (magnitude as u64, 1 - 127 + $bias)
                } else {
                    (
                        (magnitude & 0x007F_FFFF) as u64 | 1 << 23,
                        (magnitude >> 23) as i32 - 127 + $bias,
                    )
                };
                // A field below 1 names a subnormal value of the format. Every subnormal value
                // has the exponent of the field 1, so the significand moves further down.
                let stored = field.max(1);
                let shift = (23 - $mantissa_bits + stored - field) as u32;
                // The significand in the fraction bits of the format, rounded to the nearest,
                // and to the even one at a tie.
                let count = if shift >= 64 {
                    // So far below the smallest subnormal that not even a tie
                    // can reach one.
                    0
                } else {
                    let dropped = significand & ((1 << shift) - 1);
                    let kept = significand >> shift;
                    let halfway = 1 << (shift - 1);
                    if dropped > halfway || (dropped == halfway && kept & 1 == 1) {
                        kept + 1
                    } else {
                        kept
                    }
                };
                // The hidden bit of a normal value adds one to the exponent field, so the
                // field below the count is one less. A count that rounds up past the fraction
                // carries into the exponent field, which gives the next power of two. Bits
                // that reach the exponent field of an infinity stand beyond the largest value.
                let rounded = (((stored - 1) as u64) << $mantissa_bits) + count;
                if rounded >= Self::INFINITY_BITS as u64 {
                    Self(sign | Self::INFINITY_BITS)
                } else {
                    Self(sign | rounded as u16)
                }
            }

            /// `is_negative` tells whether the sign bit is set, which is true of
            /// a negative zero as well.
            #[inline]
            const fn is_negative(self) -> bool {
                self.0 & Self::SIGN != 0
            }
        }

        impl PartialEq for $name {
            #[inline]
            fn eq(&self, other: &Self) -> bool {
                self.0 == other.0
            }
        }
        impl Eq for $name {}

        impl PartialOrd for $name {
            #[inline]
            fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
                Some(self.cmp(other))
            }
        }
        impl Ord for $name {
            #[inline]
            fn cmp(&self, other: &Self) -> std::cmp::Ordering {
                Self::key(self.0).cmp(&Self::key(other.0))
            }
        }

        impl std::fmt::Debug for $name {
            /// `fmt` writes the kind of the value and the bits of the value, as Rust
            /// writes the bits of a NaN: `F16(0x3C00)` is one, and `BF16(NaN 0x7FC0)`
            /// names the value without a digit a reader cannot check.
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                let bits = self.0;
                if self.is_nan() {
                    return write!(f, concat!(stringify!($name), "(NaN {:#06X})"), bits);
                }
                // Zero of either sign, and one: a reader names the three values by the
                // bits of the values, because the digit beside the value says no more
                // than the bits say.
                if bits & Self::MAGNITUDE == 0 || bits == Self::ONE_BITS {
                    return write!(f, concat!(stringify!($name), "({:#06X})"), bits);
                }
                write!(
                    f,
                    concat!(stringify!($name), "({} {:#06X})"),
                    short(self.to_f32()),
                    bits
                )
            }
        }

        impl std::fmt::Display for $name {
            /// `fmt` writes the number, or the word for the three values that
            /// are not numbers.
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                if self.is_nan() {
                    return f.write_str("NaN");
                }
                match self.to_f32() {
                    value if value.is_infinite() => f.write_str(if value.is_sign_negative() {
                        "-inf"
                    } else {
                        "inf"
                    }),
                    value => std::fmt::Display::fmt(&short(value), f),
                }
            }
        }
    };
}

/// `short` returns the shortest form of `value` that reads back as the value: the
/// shorter of the fixed and the exponential form, so that a test failure shows
/// `0.5` and `6.1e-5` rather than a long row of digits.
fn short(value: f32) -> String {
    if value == 0.0 || (0.001..1e6).contains(&value.abs()) {
        format!("{value}")
    } else {
        format!("{value:e}")
    }
}

float16!(F16, 10, 15);
float16!(BF16, 7, 127);

// A listing whose stack frame spans more than one 4 KiB page calls `__chkstk`
// first, because `llc` lowers for Windows (design decision D6). The Microsoft C runtime
// provides the routine. Linux, the GNU toolchain of Windows and Cygwin do not, so the crate
// defines the routine on every target without the Microsoft C runtime. Every feature
// set crate assembles the listings that call `__chkstk`, and every feature set crate
// depends on the core crate, so the routine stands in one object file for all the crates
// together. Like the Windows routine, `__chkstk` touches each page from the caller's
// stack pointer down to `rsp - rax`, highest page first, and changes no register but the
// flags. The caller then moves `rsp`. The code follows `___chkstk_ms` in LLVM's
// compiler-rt (`lib/builtins/x86_64/chkstk.S`) of release 23.1.8, the release whose
// `llc` lowers the listings that call the routine (design decision D13). Every
// instruction of the copy stands in that file in the same order, with the AT&T
// punctuation of the assembler there replaced by the Intel punctuation here.
//
// The linker may drop the routine for an equal routine, because `llc` fixes the name
// `__chkstk`, so the name holds no crate version. A program that links two incompatible
// versions of the crate (design decision D20) then holds two equal routines, and the linker
// keeps one routine.
#[cfg(all(sortnet_asm_x86, not(all(windows, target_env = "msvc"))))]
#[allow(unsafe_code, reason = "the routine is assembly, as the listings are")]
mod chkstk {
    /// `probe!` writes the routine between the lines that open and close a function in the
    /// object format of the target.
    macro_rules! probe {
        ([$($open:literal)*] [$($close:literal)*]) => {
            std::arch::global_asm!(
                $($open,)*
                "__chkstk:",
                "push rcx",
                "push rax",
                "cmp rax, 0x1000",
                "lea rcx, [rsp + 24]",
                "jb .Lsortnet_chkstk_last",
                ".Lsortnet_chkstk_page:",
                "sub rcx, 0x1000",
                "test qword ptr [rcx], rcx",
                "sub rax, 0x1000",
                "cmp rax, 0x1000",
                "ja .Lsortnet_chkstk_page",
                ".Lsortnet_chkstk_last:",
                "sub rcx, rax",
                "test qword ptr [rcx], rcx",
                "pop rax",
                "pop rcx",
                "ret",
                $($close,)*
            );
        };
    }

    // A COFF object keeps the routine in a section that the linker may discard for a section
    // of the name `__chkstk` in another object.
    #[cfg(any(windows, target_os = "cygwin", target_os = "uefi"))]
    probe!([
        ".section .text$__chkstk,\"xr\",discard,__chkstk"
        ".globl __chkstk"
    ] []);
    #[cfg(not(any(windows, target_os = "cygwin", target_os = "uefi")))]
    probe!([
        ".weak __chkstk"
        ".type __chkstk, @function"
    ] [
        ".size __chkstk, . - __chkstk"
    ]);
}

#[cfg(test)]
mod tests {
    use super::{BF16, F16};

    /// `check_format!` checks the two conversions of one 16-bit format: every value that is not
    /// a NaN returns from the `f32` of the value, the values of `f32` rise with the bits, and the
    /// middle of two neighbors rounds to the neighbor whose last fraction bit is even.
    macro_rules! check_format {
        ($format:ident) => {
            for bits in 0..=$format::INFINITY.to_bits() {
                for bits in [bits, bits | $format::SIGN] {
                    let value = $format::from_bits(bits);
                    assert_eq!($format::from_f32(value.to_f32()), value);
                }
            }
            for bits in 0..$format::MAX.to_bits() {
                let low = $format::from_bits(bits).to_f32();
                let high = $format::from_bits(bits + 1).to_f32();
                assert!(low < high, "{bits:#06X} stands below the next value");
                // The halves are exact, and the sum of two whole values could be infinite.
                let middle = low / 2.0 + high / 2.0;
                let even = bits + (bits & 1);
                assert_eq!($format::from_f32(middle).to_bits(), even);
                assert_eq!($format::from_f32(middle.next_down()).to_bits(), bits);
                assert_eq!($format::from_f32(middle.next_up()).to_bits(), bits + 1);
            }
            assert_eq!($format::ONE.to_f32(), 1.0);
            assert_eq!($format::from_f32(f32::MAX), $format::INFINITY);
            assert_eq!($format::from_f32(f32::MIN), $format::NEG_INFINITY);
            assert!($format::from_f32(f32::NAN).is_nan());
            assert!($format::NAN.to_f32().is_nan());
        };
    }

    #[test]
    fn the_two_conversions_of_f16_agree_and_round_to_the_nearest_value() {
        check_format!(F16);
        assert_eq!(F16::MAX.to_f32(), 65_504.0);
        assert_eq!(F16::from_f32(65_520.0_f32.next_down()), F16::MAX);
        assert_eq!(F16::from_f32(65_520.0), F16::INFINITY);
        assert_eq!(F16::from_f32(f32::MIN_POSITIVE), F16::ZERO);
        assert_eq!(
            format!("{} {:?}", F16::ONE, F16::from_f32(-0.5)),
            "1 F16(-0.5 0xB800)"
        );
        let zeros = [F16::ZERO, F16::from_f32(-0.0)].map(|zero| zero.to_string());
        assert_eq!(zeros, ["0", "-0"]);
    }

    #[test]
    fn the_two_conversions_of_bf16_agree_and_round_to_the_nearest_value() {
        check_format!(BF16);
        // The 16 bits of a `BF16` are the upper half of the `f32`.
        for bits in 0..=BF16::INFINITY.to_bits() {
            let upper = u32::from(bits) << 16;
            assert_eq!(BF16::from_bits(bits).to_f32().to_bits(), upper);
        }
    }
}
