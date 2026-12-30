//! The compares of neighbors in the registers of AVX2, SSE4.2 and NEON, for the check of the
//! order in the `order` module. The compiler compares the keys one by one, so the compares are
//! written with intrinsics. The check with AVX-512 stands in the `neighbors` module.

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use super::{Register, either};
use crate::N64;
use crate::dropin::Order;
use crate::padded::{First, Second};
use crate::split::Split;

/// `Compared` is an element type whose neighbors the feature set of the token `Cpu` compares.
pub(crate) trait Compared<Cpu>: Split {
    /// `look` returns the order in which `keys`, more than eight, stand. The compares of the
    /// first 16 neighbors end in one jump. Without `both`, the look asks for `order` alone. A
    /// slice whose first 17 floats hold a NaN, or `-0.0` beside `0.0`, may give nothing.
    fn look(cpu: Cpu, keys: &[Self::Key], order: Order, both: bool) -> Option<Order>;
}

/// The neighbors of one step.
const STEP: usize = 8;

/// The most neighbors in front of the first jump.
const FIRST: usize = 2 * STEP;

/// `Eight` is a register that compares eight neighbors of an element type in one step. A type
/// with fewer lanes joins the answers of several registers.
trait Eight<T: Split>: Register {
    /// `wrong` sets every bit of a lane where the key from `front` on is above the key from
    /// `back` on.
    ///
    /// # Safety
    ///
    /// Eight keys stand from each place on, and the processor has the feature set.
    unsafe fn wrong(front: *const T::Key, back: *const T::Key) -> Self;

    /// Whether [`Eight::perhaps_wrong`] takes less time than [`Eight::wrong`].
    const QUICK: bool = false;

    /// `perhaps_wrong` is [`Eight::wrong`] with fewer instructions for the floats, which compare
    /// without the turn of the bits. The function also sets the bits of a lane that holds a NaN,
    /// and of a lane that holds `-0.0` on one side and `0.0` on the other side.
    ///
    /// # Safety
    ///
    /// Eight keys stand from each place on, and the processor has the feature set.
    #[inline(always)]
    unsafe fn perhaps_wrong(front: *const T::Key, back: *const T::Key) -> Self {
        // SAFETY: the caller proves the eight keys from each place on, and the feature set.
        unsafe { Self::wrong(front, back) }
    }

    /// `or` joins two answers.
    ///
    /// # Safety
    ///
    /// The processor has the feature set.
    unsafe fn or(self, other: Self) -> Self;

    /// `none` returns whether no bit is set.
    ///
    /// # Safety
    ///
    /// The processor has the feature set.
    unsafe fn none(self) -> bool;
}

/// `wrong_from` returns the wrong places of the eight neighbors from the place `from` on: the
/// places that fall, or without `RISES`, the places that rise. Without `EXACT`, the answer is
/// [`Eight::perhaps_wrong`].
///
/// # Safety
///
/// Nine keys stand from `from` on, and the processor has the feature set of `R`.
#[inline(always)]
unsafe fn wrong_from<R: Eight<T>, T: Split, const RISES: bool, const EXACT: bool>(
    keys: *const T::Key,
    from: usize,
) -> R {
    // SAFETY: the caller proves the nine keys and the feature set.
    unsafe {
        let front = keys.add(from);
        let back = front.add(1);
        let (low, high) = if RISES { (front, back) } else { (back, front) };
        if EXACT {
            R::wrong(low, high)
        } else {
            R::perhaps_wrong(low, high)
        }
    }
}

/// `opens` returns whether none of the first `first` neighbors, from 8 to 16, is wrong.
///
/// # Safety
///
/// `first` neighbors stand in `keys`, and the processor has the feature set of `R`.
#[inline(always)]
unsafe fn opens<R: Eight<T>, T: Split, const RISES: bool>(
    keys: *const T::Key,
    first: usize,
) -> bool {
    // SAFETY: the two steps end at most at the neighbor `first`.
    unsafe {
        let front = wrong_from::<R, T, RISES, false>(keys, 0);
        let back = wrong_from::<R, T, RISES, false>(keys, first - STEP);
        front.or(back).none()
    }
}

/// `many_stand` returns whether none of the 32 neighbors from the place `from` on is wrong.
///
/// # Safety
///
/// 33 keys stand from `from` on, and the processor has the feature set of `R`.
#[inline(always)]
unsafe fn many_stand<R: Eight<T>, T: Split, const RISES: bool, const EXACT: bool>(
    keys: *const T::Key,
    from: usize,
) -> bool {
    // The four calls stand alone, because the compiler builds a closure without the registers of
    // the feature set. SAFETY: the caller proves the keys and the feature set.
    unsafe {
        let one = wrong_from::<R, T, RISES, EXACT>(keys, from);
        let two = wrong_from::<R, T, RISES, EXACT>(keys, from + STEP);
        let three = wrong_from::<R, T, RISES, EXACT>(keys, from + 2 * STEP);
        let four = wrong_from::<R, T, RISES, EXACT>(keys, from + 3 * STEP);
        one.or(two).or(three.or(four)).none()
    }
}

/// `goes_on` returns whether none of the neighbors behind the first [`FIRST`] is wrong, with one
/// jump for 32 neighbors, and for 8 neighbors at the end. The exact compare looks again at a
/// step that the quick compare refuses, so a long slice in order with a NaN at the end needs one
/// read.
///
/// # Safety
///
/// `last` neighbors, at least eight, stand in `keys`, and the processor has the feature set of
/// `R`.
#[inline(always)]
unsafe fn goes_on<R: Eight<T>, T: Split, const RISES: bool>(
    keys: *const T::Key,
    last: usize,
) -> bool {
    let mut from = FIRST;
    while from + 4 * STEP <= last {
        // SAFETY: the step ends at most at the last neighbor.
        let stand = unsafe {
            many_stand::<R, T, RISES, false>(keys, from)
                || R::QUICK && many_stand::<R, T, RISES, true>(keys, from)
        };
        if !stand {
            return false;
        }
        from += 4 * STEP;
    }
    while from < last {
        let at = from.min(last - STEP);
        // SAFETY: the step starts at most eight neighbors in front of the end.
        let stand = unsafe {
            wrong_from::<R, T, RISES, false>(keys, at).none()
                || R::QUICK && wrong_from::<R, T, RISES, true>(keys, at).none()
        };
        if !stand {
            return false;
        }
        from += STEP;
    }
    true
}

/// `look` is [`Compared::look`] in registers `R`.
///
/// # Safety
///
/// The processor has the feature set of `R`.
#[inline(always)]
unsafe fn look<R: Eight<T>, T: Split>(keys: &[T::Key], order: Order, both: bool) -> Option<Order> {
    assert!(keys.len() > STEP, "a look compares eight neighbors");
    let last = keys.len() - 1;
    let first = last.min(FIRST);
    let keys = keys.as_ptr();
    // SAFETY: `last` neighbors stand in the slice, at least eight, and `first` is no more.
    unsafe {
        let rises = (both || order == Order::Ascending) && opens::<R, T, true>(keys, first);
        let falls = (both || order == Order::Descending) && opens::<R, T, false>(keys, first);
        if !either(rises, falls) {
            None
        } else if rises && goes_on::<R, T, true>(keys, last) {
            Some(Order::Ascending)
        } else if falls && goes_on::<R, T, false>(keys, last) {
            Some(Order::Descending)
        } else {
            None
        }
    }
}

/// `eight!` writes [`Eight`] for one register and one width per line: the lanes, the load, the
/// compare, the function that makes the answer a register, and how to join and to test the
/// answers. Behind each type stands the function that turns the loaded bits into keys that the
/// compare orders, and behind an arrow the quick compare of the bits of two floats.
macro_rules! eight {
    (@steps $lanes:literal $load:ident $bits:ident $or:ident $front:ident $back:ident,
        |$one:ident, $other:ident| $wrong:expr) => {{
        let ($one, $other) = ($load($front.cast()), $load($back.cast()));
        let mut wrong = $bits($wrong);
        let mut at = $lanes;
        while at < STEP {
            let ($one, $other) = ($load($front.add(at).cast()), $load($back.add(at).cast()));
            wrong = $or(wrong, $bits($wrong));
            at += $lanes;
        }
        wrong
    }};
    ($($register:ident $lanes:literal $load:ident $greater:ident $bits:ident $or:ident
        $none:expr => $($ty:ident $turn:ident $(-> $quick:ident)?),*;)*) => {$($(
        impl Eight<$ty> for $register {
            #[inline(always)]
            unsafe fn wrong(
                front: *const <$ty as Split>::Key,
                back: *const <$ty as Split>::Key,
            ) -> Self {
                // SAFETY: the caller proves the eight keys from each place on, and the feature
                // set.
                unsafe {
                    eight!(@steps $lanes $load $bits $or front back,
                        |one, other| $greater($turn(one), $turn(other)))
                }
            }

            $(
                const QUICK: bool = true;

                #[inline(always)]
                unsafe fn perhaps_wrong(
                    front: *const <$ty as Split>::Key,
                    back: *const <$ty as Split>::Key,
                ) -> Self {
                    // SAFETY: the caller proves the eight keys from each place on, and the
                    // feature set.
                    unsafe {
                        eight!(@steps $lanes $load $bits $or front back,
                            |one, other| $quick(one, other))
                    }
                }
            )?

            #[inline(always)]
            unsafe fn or(self, other: Self) -> Self {
                // SAFETY: the caller proves the feature set.
                unsafe { $or(self, other) }
            }

            #[inline(always)]
            unsafe fn none(self) -> bool {
                // The compiler would build the test of the compares from more instructions than
                // the test of an undivided register.
                // SAFETY: the caller proves the feature set.
                unsafe { $none(self.undivided()) == 0 }
            }
        }
    )*)*};
}

/// `compared!` writes [`Compared`] for one feature set and one register per line.
macro_rules! compared {
    ($($cpu:ident $register:ident => $($ty:ident)*;)*) => {$($(
        impl Compared<$cpu> for $ty {
            #[inline(always)]
            fn look(_cpu: $cpu, keys: &[Self::Key], order: Order, both: bool) -> Option<Order> {
                // SAFETY: the token proves the feature set of the register.
                unsafe { look::<$register, $ty>(keys, order, both) }
            }
        }
    )*)*};
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::convert::identity as same;

    use super::*;

    /// `turns!` writes one function per line that turns the loaded bits into signed keys: the
    /// highest bit of an unsigned integer changes, because the compares are signed, and a float
    /// takes the map of design decision D3.
    macro_rules! turns {
        ($($name:ident $register:ident |$bits:ident| $turned:expr;)*) => {$(
            #[inline(always)]
            unsafe fn $name($bits: $register) -> $register {
                // SAFETY: the instructions touch registers alone, and the caller proves the
                // feature set.
                unsafe { $turned }
            }
        )*};
    }
    // No instruction of AVX2 shifts the sign through 64 bits, so `f64` takes the sign from the
    // high half of the value.
    turns! {
        u8_keys __m128i |bits| _mm_xor_si128(bits, _mm_set1_epi8(i8::MIN));
        u16_keys __m128i |bits| _mm_xor_si128(bits, _mm_set1_epi16(i16::MIN));
        u32_keys __m128i |bits| _mm_xor_si128(bits, _mm_set1_epi32(i32::MIN));
        u64_keys __m128i |bits| _mm_xor_si128(bits, _mm_set1_epi64x(i64::MIN));
        f32_keys __m128i |bits| {
            _mm_xor_si128(bits, _mm_srli_epi32::<1>(_mm_srai_epi32::<31>(bits)))
        };
        f64_keys __m128i |bits| {
            let sign = _mm_shuffle_epi32::<0xF5>(_mm_srai_epi32::<31>(bits));
            _mm_xor_si128(bits, _mm_srli_epi64::<1>(sign))
        };
        wide_u32_keys __m256i |bits| _mm256_xor_si256(bits, _mm256_set1_epi32(i32::MIN));
        wide_u64_keys __m256i |bits| _mm256_xor_si256(bits, _mm256_set1_epi64x(i64::MIN));
        wide_f32_keys __m256i |bits| {
            _mm256_xor_si256(bits, _mm256_srli_epi32::<1>(_mm256_srai_epi32::<31>(bits)))
        };
        wide_f64_keys __m256i |bits| {
            let sign = _mm256_shuffle_epi32::<0xF5>(_mm256_srai_epi32::<31>(bits));
            _mm256_xor_si256(bits, _mm256_srli_epi64::<1>(sign))
        };
    }

    /// `quicks!` writes the quick compare of one register and one width per line. The function
    /// sets the bits of each lane whose first float is neither below the second float nor equal
    /// bit for bit.
    macro_rules! quicks {
        ($($name:ident $register:ident $floats:ident $ints:ident $not_below:expr, $equal:ident
            $and_not:ident;)*) => {$(
            #[inline(always)]
            unsafe fn $name(one: $register, other: $register) -> $register {
                // SAFETY: the instructions touch registers alone, and the caller proves the
                // feature set.
                unsafe {
                    let not_below = $ints($not_below($floats(one), $floats(other)));
                    $and_not($equal(one, other), not_below)
                }
            }
        )*};
    }
    quicks! {
        f32_quick __m128i _mm_castsi128_ps _mm_castps_si128 _mm_cmpnlt_ps, _mm_cmpeq_epi32
            _mm_andnot_si128;
        f64_quick __m128i _mm_castsi128_pd _mm_castpd_si128 _mm_cmpnlt_pd, _mm_cmpeq_epi64
            _mm_andnot_si128;
        wide_f32_quick __m256i _mm256_castsi256_ps _mm256_castps_si256
            _mm256_cmp_ps::<_CMP_NLT_UQ>, _mm256_cmpeq_epi32 _mm256_andnot_si256;
        wide_f64_quick __m256i _mm256_castsi256_pd _mm256_castpd_si256
            _mm256_cmp_pd::<_CMP_NLT_UQ>, _mm256_cmpeq_epi64 _mm256_andnot_si256;
    }

    eight! {
        __m128i 8 _mm_loadl_epi64 _mm_cmpgt_epi8 same _mm_or_si128 _mm_movemask_epi8
            => u8 u8_keys, i8 same;
        __m128i 8 _mm_loadu_si128 _mm_cmpgt_epi16 same _mm_or_si128 _mm_movemask_epi8
            => u16 u16_keys, i16 same;
        __m128i 4 _mm_loadu_si128 _mm_cmpgt_epi32 same _mm_or_si128 _mm_movemask_epi8
            => u32 u32_keys, i32 same, f32 f32_keys -> f32_quick;
        __m128i 2 _mm_loadu_si128 _mm_cmpgt_epi64 same _mm_or_si128 _mm_movemask_epi8
            => u64 u64_keys, i64 same, f64 f64_keys -> f64_quick, N64 f64_keys;
        __m256i 8 _mm256_loadu_si256 _mm256_cmpgt_epi32 same _mm256_or_si256 _mm256_movemask_epi8
            => u32 wide_u32_keys, i32 same, f32 wide_f32_keys -> wide_f32_quick;
        __m256i 4 _mm256_loadu_si256 _mm256_cmpgt_epi64 same _mm256_or_si256 _mm256_movemask_epi8
            => u64 wide_u64_keys, i64 same, f64 wide_f64_keys -> wide_f64_quick, N64 wide_f64_keys;
    }
    compared! {
        First __m128i => u8 i8 u16 i16;
        First __m256i => u32 i32 f32 u64 i64 f64 N64;
        Second __m128i => u8 i8 u16 i16 u32 i32 f32 u64 i64 f64 N64;
    }
}

#[cfg(target_arch = "aarch64")]
mod arm {
    use std::convert::identity as same;

    use super::*;

    /// `turns!` writes one function per line that turns the bits of a float into the key of
    /// design decision D3.
    macro_rules! turns {
        ($($name:ident $register:ident |$bits:ident| $turned:expr;)*) => {$(
            #[inline(always)]
            unsafe fn $name($bits: $register) -> $register {
                // SAFETY: the instructions touch registers alone, and every processor of the
                // target has NEON.
                unsafe { $turned }
            }
        )*};
    }
    turns! {
        f32_keys int32x4_t |bits| {
            let sign = vreinterpretq_u32_s32(vshrq_n_s32::<31>(bits));
            veorq_s32(bits, vreinterpretq_s32_u32(vshrq_n_u32::<1>(sign)))
        };
        f64_keys int64x2_t |bits| {
            let sign = vreinterpretq_u64_s64(vshrq_n_s64::<63>(bits));
            veorq_s64(bits, vreinterpretq_s64_u64(vshrq_n_u64::<1>(sign)))
        };
    }

    /// `quicks!` writes the quick compare of one width per line. The function sets the bits of each
    /// lane whose first float is neither below the second float nor equal bit for bit.
    macro_rules! quicks {
        ($($name:ident $register:ident $answer:ident $floats:ident $below:ident $equal:ident
            $or:ident $not:expr;)*) => {$(
            #[inline(always)]
            unsafe fn $name(one: $register, other: $register) -> $answer {
                // SAFETY: the instructions touch registers alone, and every processor of the
                // target has NEON.
                unsafe { $not($or($below($floats(one), $floats(other)), $equal(one, other))) }
            }
        )*};
    }
    quicks! {
        f32_quick int32x4_t uint32x4_t vreinterpretq_f32_s32 vcltq_f32 vceqq_s32 vorrq_u32
            vmvnq_u32;
        f64_quick int64x2_t uint64x2_t vreinterpretq_f64_s64 vcltq_f64 vceqq_s64 vorrq_u64
            |own| vreinterpretq_u64_u32(vmvnq_u32(vreinterpretq_u32_u64(own)));
    }

    /// `eight_of!` writes the load of eight values of 8 bits into the low half of a register.
    macro_rules! eight_of {
        ($($name:ident $value:ident $register:ident $load:ident $join:ident $zero:ident;)*) => {$(
            #[inline(always)]
            unsafe fn $name(from: *const $value) -> $register {
                // SAFETY: the caller proves the eight values.
                unsafe { $join($load(from), $zero(0)) }
            }
        )*};
    }
    eight_of! {
        eight_u8 u8 uint8x16_t vld1_u8 vcombine_u8 vdup_n_u8;
        eight_i8 i8 int8x16_t vld1_s8 vcombine_s8 vdup_n_s8;
    }

    eight! {
        uint8x16_t 8 eight_u8 vcgtq_u8 same vorrq_u8 vmaxvq_u8 => u8 same;
        uint8x16_t 8 eight_i8 vcgtq_s8 same vorrq_u8 vmaxvq_u8 => i8 same;
        uint8x16_t 8 vld1q_u16 vcgtq_u16 vreinterpretq_u8_u16 vorrq_u8 vmaxvq_u8 => u16 same;
        uint8x16_t 8 vld1q_s16 vcgtq_s16 vreinterpretq_u8_u16 vorrq_u8 vmaxvq_u8 => i16 same;
        uint8x16_t 4 vld1q_u32 vcgtq_u32 vreinterpretq_u8_u32 vorrq_u8 vmaxvq_u8 => u32 same;
        uint8x16_t 4 vld1q_s32 vcgtq_s32 vreinterpretq_u8_u32 vorrq_u8 vmaxvq_u8
            => i32 same, f32 f32_keys -> f32_quick;
        uint8x16_t 2 vld1q_u64 vcgtq_u64 vreinterpretq_u8_u64 vorrq_u8 vmaxvq_u8 => u64 same;
        uint8x16_t 2 vld1q_s64 vcgtq_s64 vreinterpretq_u8_u64 vorrq_u8 vmaxvq_u8
            => i64 same, f64 f64_keys -> f64_quick, N64 f64_keys;
    }
    compared! {
        First uint8x16_t => u8 i8 u16 i16 u32 i32 f32 u64 i64 f64 N64;
        Second uint8x16_t => u8 i8 u16 i16 u32 i32 f32 u64 i64 f64 N64;
    }
}
