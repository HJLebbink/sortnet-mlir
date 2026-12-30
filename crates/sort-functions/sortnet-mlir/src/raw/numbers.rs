//! The `f64` values that are numbers: no NaN and not `-0.0`. The numeric order of such values is
//! the order of `total_cmp`, so the sorts compare the values with the float instructions of the
//! processor (design decision D3). The file holds the read that looks for a NaN or `-0.0` in a
//! slice. `f32` needs no such type, because every feature set has the minimum and the maximum of
//! 32-bit integers.

use super::on_feature;
use crate::N64;
use crate::padded::{First, Second};

/// `Numbers` is the capability token of a feature set that looks for NaN and `-0.0`. The compiler
/// builds the read of [`N64`] values from many more instructions than the compares need, so the
/// read is written with intrinsics.
pub(crate) trait Numbers: Copy {
    /// The shortest slice that sorts in less time as numbers than as keys, or nothing where the
    /// keys always take less time. The read of the slice and the longer latency of a float
    /// compare cost a shorter slice more than the numbers save.
    const SHORTEST: Option<usize>;

    /// [`Numbers::SHORTEST`] for a slice whose floats carry values.
    const SHORTEST_PAIRS: Option<usize>;

    /// `are_numbers` returns whether [`N64`] holds every value of `values`, at least eight.
    fn are_numbers(self, values: &[f64]) -> bool;
}

/// `numbers_of` returns `values` as numbers, or nothing where a value is a NaN or `-0.0`.
#[inline(always)]
pub(crate) fn numbers_of<Cpu: Numbers>(cpu: Cpu, values: &mut [f64]) -> Option<&mut [N64]> {
    // SAFETY: the type is transparent and holds every value.
    cpu.are_numbers(values)
        .then(|| unsafe { &mut *(std::ptr::from_mut(values) as *mut [N64]) })
}

/// `faster_numbers` is [`numbers_of`] for a slice that sorts in less time as numbers, with a value
/// of type `V` beside each float. A shorter slice gives nothing.
#[inline(always)]
pub(crate) fn faster_numbers<Cpu: Numbers, V>(cpu: Cpu, values: &mut [f64]) -> Option<&mut [N64]> {
    let shortest = const {
        if size_of::<V>() == 0 {
            Cpu::SHORTEST
        } else {
            Cpu::SHORTEST_PAIRS
        }
    };
    match shortest {
        Some(shortest) if values.len() >= shortest => numbers_of(cpu, values),
        _ => None,
    }
}

/// `floats_of` returns the floats of `numbers`, for a caller that changes the order of the
/// floats alone.
#[inline(always)]
pub(crate) fn floats_of(numbers: &mut [N64]) -> &mut [f64] {
    // SAFETY: the type is transparent, and the callers sort the floats, so the slice holds
    // numbers afterwards too.
    unsafe { &mut *(std::ptr::from_mut(numbers) as *mut [f64]) }
}

/// `numbers!` writes [`Numbers`] for one feature set per line: the lanes of the register, the
/// shortest slice without and with values beside the floats, the load of a register, the answer
/// whose bits are set where a lane holds a NaN or `-0.0`, and how to join and to test the answers.
macro_rules! numbers {
    ($($cpu:ty, $feature:literal, $lanes:literal $shortest:expr, $pairs:expr,
        $load:ident $others:ident $join:expr, $none:expr;)*) => {$(
        impl Numbers for $cpu {
            const SHORTEST: Option<usize> = $shortest;
            const SHORTEST_PAIRS: Option<usize> = $pairs;

            #[inline(always)]
            fn are_numbers(self, values: &[f64]) -> bool {
                #[inline]
                #[target_feature(enable = $feature)]
                fn read(values: &[f64], _: ()) -> bool {
                    let last = values.len() - $lanes;
                    let values = values.as_ptr();
                    // The first load reads the last register of the slice, whose values the loop
                    // may read again.
                    // SAFETY: every load starts at least one register in front of the end of the
                    // slice, and the token of the caller proves the instructions.
                    unsafe {
                        let mut others = $others($load(values.add(last)));
                        let mut at = 0;
                        // Four registers per jump take half the time of one.
                        while at + 4 * $lanes <= last {
                            let one = $others($load(values.add(at)));
                            let two = $others($load(values.add(at + $lanes)));
                            let three = $others($load(values.add(at + 2 * $lanes)));
                            let four = $others($load(values.add(at + 3 * $lanes)));
                            others = $join(others, $join($join(one, two), $join(three, four)));
                            at += 4 * $lanes;
                        }
                        while at < last {
                            others = $join(others, $others($load(values.add(at))));
                            at += $lanes;
                        }
                        $none(others)
                    }
                }
                assert!(values.len() >= 8, "a slice of numbers fills a register");
                on_feature(self, read, values, ())
            }
        }
    )*};
}

/// `others!` writes one function per line that returns the lanes with a NaN or `-0.0` of a
/// register.
macro_rules! others {
    ($($feature:literal $name:ident $register:ident $answer:ident |$own:ident| $others:expr;)*) => {$(
        #[inline]
        #[target_feature(enable = $feature)]
        fn $name($own: $register) -> $answer {
            $others
        }
    )*};
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    use super::*;

    others! {
        "sse4.2" others_pd __m128d __m128d |own| {
            let zero = _mm_cmpeq_epi64(_mm_castpd_si128(own), _mm_set1_epi64x(i64::MIN));
            _mm_or_pd(_mm_cmpunord_pd(own, own), _mm_castsi128_pd(zero))
        };
        "avx2" wide_others_pd __m256d __m256d |own| {
            let zero = _mm256_set1_epi64x(i64::MIN);
            let zero = _mm256_cmpeq_epi64(_mm256_castpd_si256(own), zero);
            _mm256_or_pd(_mm256_cmp_pd::<_CMP_UNORD_Q>(own, own), _mm256_castsi256_pd(zero))
        };
    }

    numbers! {
        First, "avx2", 4 Some(9), Some(33),
            _mm256_loadu_pd wide_others_pd _mm256_or_pd, |all| _mm256_movemask_pd(all) == 0;
        Second, "sse4.2", 2 Some(17), Some(33),
            _mm_loadu_pd others_pd _mm_or_pd, |all| _mm_movemask_pd(all) == 0;
    }

    #[cfg(sortnet_asm_x86)]
    mod avx512 {
        use super::*;
        use crate::Avx512;

        /// The classes of `vfpclasspd` that `N64` leaves out: a quiet NaN, `-0.0`, and a
        /// signaling NaN.
        const OTHERS: i32 = 0x01 | 0x04 | 0x80;

        others! {
            "avx512f,avx512dq" others_pd __m512d __mmask8 |own| {
                _mm512_fpclass_pd_mask::<OTHERS>(own)
            };
        }
        numbers! {
            Avx512, "avx512f,avx512dq", 8 Some(41), None,
                _mm512_loadu_pd others_pd std::ops::BitOr::bitor, |all| all == 0;
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod arm {
    use std::arch::aarch64::*;

    use super::*;

    others! {
        "neon" others_f64 float64x2_t uint64x2_t |own| {
            let zero = vceqq_u64(vreinterpretq_u64_f64(own), vdupq_n_u64(1 << 63));
            vornq_u64(zero, vceqq_f64(own, own))
        };
    }
    // SVE2 has the minimum and the maximum of 64-bit integers, so the keys take less time there.
    numbers! {
        First, "neon", 2 None, None,
            vld1q_f64 others_f64 vorrq_u64, |all| vmaxvq_u32(vreinterpretq_u32_u64(all)) == 0;
        Second, "neon", 2 Some(9), None,
            vld1q_f64 others_f64 vorrq_u64, |all| vmaxvq_u32(vreinterpretq_u32_u64(all)) == 0;
    }
}
