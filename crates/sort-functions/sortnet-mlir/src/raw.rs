//! `raw` holds every unsafe line of the crate, beside the declarations that `cargo xtask gen`
//! writes (`docs/design-rules.md` rule 10). Every function of the module that another module
//! calls is safe to call. Such a function takes a capability token, a slice, or an array of a
//! known length, so its precondition stands in its arguments, or the function checks the
//! precondition itself.
//!
//! The module holds the four kinds of step that no safe Rust expresses: a call of a function
//! that the build compiled for one CPU feature set, a load or a store of a whole register
//! through a pointer, a view of memory under another type, and an empty `asm!` that keeps a
//! jump a jump. The private helpers of the module keep the pointers, because the place a
//! register stands at changes with a counter and no type holds such a place. Every `unsafe`
//! block of the module carries a `// SAFETY:` comment that names the fact the block relies on.

#![allow(
    unsafe_code,
    reason = "the CPU instructions, the register moves through pointers, and the empty assembly \
              of the crate stand here, behind safe functions"
)]

#[cfg(sortnet_padded)]
use std::mem::{MaybeUninit, size_of, size_of_val};

#[cfg(sortnet_padded)]
use sortnet_mlir_core::Aligned;

#[cfg(sortnet_padded)]
use crate::blocks::{AHEAD, BLOCK, Splits, accepts};
#[cfg(sortnet_padded)]
use crate::dropin::SortElement;
#[cfg(sortnet_padded)]
use crate::padded::{Padding, REGISTER_BYTES};
#[cfg(sortnet_padded)]
use crate::split::Split;

/// `either` returns `one | other`. The compiler may not turn the two answers, or the compares
/// behind the answers, into jumps of their own. Inline, because the two answers stand in the
/// check of the order, where a jump of its own would read a wrong guess of the processor.
#[cfg(sortnet_padded)]
#[inline(always)]
pub(crate) fn either(one: bool, other: bool) -> bool {
    let mut any = usize::from(one | other);
    // SAFETY: the assembly holds no instruction.
    unsafe {
        std::arch::asm!("/* {0} */", inout(reg) any, options(pure, nomem, nostack, preserves_flags));
    }
    any != 0
}

/// `on_feature` calls `step`, the function that the build compiled for the instructions of one
/// CPU feature set, with `cpu` and `fields`. The first argument is the token that proves the
/// processor has those instructions, which is the precondition of the call: a caller reaches a
/// function of a feature set only from a branch that holds the token of that feature set.
///
/// `step` is a pointer, not a closure, because a function that names the instructions of a CPU
/// feature set in its attribute implements none of the closure traits. The caller names the step
/// beside the pointer, so the call is a call of a known function and the compiler builds the copy
/// of the step into the caller, as it does where the caller names the step alone.
#[cfg(sortnet_padded)]
#[inline(always)]
pub(crate) fn on_feature<Result, Front, Back>(
    _token: impl Copy,
    step: unsafe fn(Front, Back) -> Result,
    front: Front,
    back: Back,
) -> Result {
    // SAFETY: the token that the caller hands over proves the feature set whose instructions the
    // attribute of `step` names, and the same token selects the branch that reaches the call.
    unsafe { step(front, back) }
}

/// `on_slices` is [`on_feature`] for a step that takes the keys of a sort and the values of that
/// sort. The two slices are two arguments rather than one pair of them, because a pair of two fat
/// pointers needs more than the two registers of one argument: the caller would then write the
/// pair to the stack of the caller and hand over a pointer into that stack, and the step would
/// read the two slices back.
#[cfg(sortnet_padded)]
#[inline(always)]
pub(crate) fn on_slices<Result, Cpu: Copy, Keys, Values>(
    token: Cpu,
    step: unsafe fn(Cpu, Keys, Values) -> Result,
    keys: Keys,
    values: Values,
) -> Result {
    // SAFETY: the token that the caller hands over proves the feature set whose instructions the
    // attribute of `step` names, and the same token selects the branch that reaches the call.
    unsafe { step(token, keys, values) }
}

/// `no_select` stands between two jumps that the compiler may not merge into a select, because
/// the address of every load behind the select would then wait for the counts of the block
/// before.
#[cfg(sortnet_padded)]
#[inline(always)]
pub(crate) fn no_select() {
    // SAFETY: the assembly holds no instruction, and it reads and writes nothing.
    unsafe {
        std::arch::asm!("", options(nomem, nostack, preserves_flags));
    }
}

/// `keys_of` returns the values as keys with equal bits, which [`Split::turn`] turns.
#[cfg(sortnet_padded)]
pub(crate) fn keys_of<T: Split>(values: &mut [T]) -> &mut [T::Key] {
    // SAFETY: a key has the size and the alignment of an element, and every bit pattern is a
    // valid key and a valid element.
    unsafe { std::slice::from_raw_parts_mut(values.as_mut_ptr().cast::<T::Key>(), values.len()) }
}

/// `split_values` moves the keys that `first` accepts to the front of `keys`, one key a step,
/// moves every value of `values` with the key at the place of the value, and returns the count
/// of the accepted keys. The loop writes every key without a condition, so no jump depends on a
/// key. The first pair waits outside the slices, so a step fills the place that the step before
/// has read.
#[cfg(sortnet_padded)]
#[inline(always)]
pub(crate) fn split_values<K: Copy, V: Copy>(
    keys: &mut [K],
    values: &mut [V],
    first: impl Fn(K) -> bool,
) -> usize {
    assert_eq!(keys.len(), values.len(), "a value stands beside each key");
    let (Some(&held), Some(&held_value)) = (keys.first(), values.first()) else {
        return 0;
    };
    let last = keys.len() - 1;
    let (keys, values) = (keys.as_mut_ptr(), values.as_mut_ptr());
    let mut accepted = 0;
    // SAFETY: `last` is the last place of the two slices, and `accepted` is at most the count of
    // the steps before, because a step adds at most one. The two slices have one length, which
    // the check above answers for.
    unsafe {
        for place in 0..last {
            let (key, value) = (*keys.add(place + 1), *values.add(place + 1));
            *keys.add(place) = *keys.add(accepted);
            *values.add(place) = *values.add(accepted);
            *keys.add(accepted) = key;
            *values.add(accepted) = value;
            accepted += usize::from(first(key));
        }
        *keys.add(last) = *keys.add(accepted);
        *values.add(last) = *values.add(accepted);
        *keys.add(accepted) = held;
        *values.add(accepted) = held_value;
    }
    accepted + usize::from(first(held))
}

/// `Copies` names the registers of the copies of one CPU feature set. The type that implements
/// the trait is the capability token of the feature set, which proves the instructions.
#[cfg(sortnet_padded)]
pub(crate) trait Copies: Copy {
    /// The register of an array: the widest load of the generated functions.
    type Array: Register;

    /// The register of the last bytes of a slice.
    type Slice: Shuffle;
}

/// `Register` is one vector register of a copy or of a split. Every method needs the CPU feature
/// set of the register, which the function around a copy or a split names for the compiler.
#[cfg(sortnet_padded)]
pub(crate) trait Register: Copy {
    /// The bytes of the register.
    const BYTES: usize;

    /// `load` returns the bytes from `from` on.
    ///
    /// # Safety
    ///
    /// `from` starts [`Self::BYTES`] readable bytes, and the processor has the feature set.
    unsafe fn load(from: *const u8) -> Self;

    /// `store` writes the register from `to` on.
    ///
    /// # Safety
    ///
    /// `to` starts [`Self::BYTES`] writable bytes, and the processor has the feature set.
    unsafe fn store(self, to: *mut u8);

    /// `undivided` returns the register, and the compiler then treats the bytes as one value.
    /// Without `undivided` the compiler stores the two halves of a register in two stores, or
    /// makes one call of `memcpy` from the loop of a copy. A generated function loads whole
    /// registers, so the load would wait until both stores have reached the cache. `undivided`
    /// holds no instruction.
    ///
    /// # Safety
    ///
    /// The processor has the feature set.
    unsafe fn undivided(self) -> Self;

    /// `splat` returns the register that repeats `padding`.
    ///
    /// # Safety
    ///
    /// The processor has the feature set.
    unsafe fn splat(padding: &Padding) -> Self;

    /// `tail` returns the bytes of a slice from the place `at` to the end, and the bytes of
    /// `padding` behind the end.
    ///
    /// # Safety
    ///
    /// `from` starts the `bytes` readable bytes of the slice, with `before` readable bytes in
    /// front, `at` is a multiple of [`Self::BYTES`] below `bytes`, fewer than [`Self::BYTES`]
    /// bytes stand from `at` on, and the processor has the feature set.
    unsafe fn tail(from: *const u8, bytes: usize, before: usize, at: usize, padding: Self) -> Self;
}

/// `Shuffle` is a register of [`REGISTER_BYTES`] bytes whose bytes move by a variable count.
#[cfg(sortnet_padded)]
pub(crate) trait Shuffle: Register {
    /// `first` returns the first `count` bytes of `self`, at most [`REGISTER_BYTES`], and the
    /// bytes of `rest` behind them.
    ///
    /// # Safety
    ///
    /// The processor has the feature set.
    unsafe fn first(self, count: usize, rest: Self) -> Self;

    /// `window` returns the [`REGISTER_BYTES`] bytes from the place `at` on of the bytes of
    /// `low` and the bytes of `high` behind them. `at` is at most [`REGISTER_BYTES`].
    ///
    /// # Safety
    ///
    /// The processor has the feature set.
    unsafe fn window(low: Self, high: Self, at: usize) -> Self;

    /// `of_bits` returns the register whose first byte is the lowest byte of `bits`.
    ///
    /// # Safety
    ///
    /// The processor has the feature set.
    unsafe fn of_bits(bits: u128) -> Self;
}

/// `copy_in` writes `room` bytes from `to` on: the `bytes` bytes of `from` first, and `padding`
/// in the rest of the room.
///
/// # Safety
///
/// The processor has the feature set of `R`. `to` starts `room` writable bytes, `room` is a
/// multiple of 32 and at least `bytes`, and `from` starts `bytes` readable bytes of another
/// object, with `before` readable bytes of that object in front.
#[cfg(sortnet_padded)]
#[inline(always)]
unsafe fn copy_in<R: Register>(
    to: *mut u8,
    room: usize,
    from: *const u8,
    bytes: usize,
    before: usize,
    padding: &Padding,
) {
    // SAFETY: every load stands inside the `bytes` bytes of `from`, and every store inside the
    // `room` bytes of `to`, because `room` is a multiple of the register.
    unsafe {
        let padding = R::splat(padding);
        let mut at = 0;
        while at + R::BYTES <= bytes {
            R::load(from.add(at)).undivided().store(to.add(at));
            at += R::BYTES;
        }
        if at < bytes {
            let tail = R::tail(from, bytes, before, at, padding);
            tail.undivided().store(to.add(at));
            at += R::BYTES;
        }
        while at < room {
            padding.undivided().store(to.add(at));
            at += R::BYTES;
        }
    }
}

/// `tail_of` is [`Register::tail`] of a register of [`REGISTER_BYTES`] bytes.
///
/// # Safety
///
/// The processor has the feature set of `R`. `from` starts the `bytes` readable bytes of the
/// slice, with `before` readable bytes the first `bytes` bytes of `from` to `to`. No masked
/// store of AVX2 stands here: a load that overlaps the lanes that the store leaves out waits
/// for the store, and the sort of a slice behind `to` starts with such a load.
#[cfg(sortnet_padded)]
#[inline(always)]
unsafe fn tail_of<R: Shuffle>(
    from: *const u8,
    bytes: usize,
    before: usize,
    at: usize,
    padding: R,
) -> R {
    // SAFETY: the last register of the slice ends at the end of the slice, and a slice that
    // fills no register, with the bytes in front, is read by `read_short`.
    unsafe {
        let count = bytes - at;
        let tail = if before + bytes >= REGISTER_BYTES {
            let last = R::load(from.add(bytes).sub(REGISTER_BYTES));
            R::window(last, last, REGISTER_BYTES - count)
        } else {
            R::of_bits(read_short(from, bytes))
        };
        tail.first(count, padding)
    }
}

/// `copy_back` writes the `bytes` bytes of `from` to `to`, reading whole registers of `from`.
/// `before` counts the writable bytes of the object that `to` starts, which the last register
/// of the copy may reach from in front of the `bytes` bytes.
///
/// # Safety
///
/// The processor has the feature set of `R`. `from` starts a multiple of 32 readable bytes, at
/// least `bytes`, and `to` starts `bytes` writable bytes of another object, with `before`
/// writable bytes of that object in front.
#[cfg(sortnet_padded)]
#[inline(always)]
unsafe fn copy_back<R: Shuffle>(to: *mut u8, from: *const u8, bytes: usize, before: usize) {
    // SAFETY: every store stands inside the `bytes` bytes of `to`, and every load inside the
    // whole registers of `from`.
    unsafe {
        let mut at = 0;
        while at + REGISTER_BYTES <= bytes {
            R::load(from.add(at)).undivided().store(to.add(at));
            at += REGISTER_BYTES;
        }
        if at == bytes {
            return;
        }
        if before + at == 0 {
            write_short(to, from, bytes);
            return;
        }
        // The last register starts in front of the place `at`: behind the bytes of the loop, or
        // in the bytes in front of the slice.
        let low = if at > 0 {
            from.add(at)
        } else {
            to.cast_const()
        };
        let low = R::load(low.sub(REGISTER_BYTES));
        let high = R::load(from.add(at));
        R::window(low, high, bytes - at).store(to.add(bytes).sub(REGISTER_BYTES));
    }
}

/// `read_short` returns the `bytes` bytes of `from` in the low bytes of the result, and zero
/// above them.
///
/// # Safety
///
/// `from` starts `bytes` readable bytes, from 1 to one below [`REGISTER_BYTES`].
#[cfg(sortnet_padded)]
#[inline(always)]
unsafe fn read_short(from: *const u8, bytes: usize) -> u128 {
    // SAFETY: the two reads of an arm start at the first byte and end at the last byte, and
    // the arm is taken only where the slice holds the bytes of one read.
    unsafe {
        let last = |width: usize| from.add(bytes - width);
        let shift = |width: usize| 8 * (bytes - width) as u32;
        if bytes >= 8 {
            let low = u128::from(from.cast::<u64>().read_unaligned());
            low | u128::from(last(8).cast::<u64>().read_unaligned()) << shift(8)
        } else if bytes >= 4 {
            let low = u64::from(from.cast::<u32>().read_unaligned());
            u128::from(low | u64::from(last(4).cast::<u32>().read_unaligned()) << shift(4))
        } else if bytes >= 2 {
            let low = u32::from(from.cast::<u16>().read_unaligned());
            u128::from(low | u32::from(last(2).cast::<u16>().read_unaligned()) << shift(2))
        } else {
            u128::from(from.read())
        }
    }
}

/// `write_short` writes the first `bytes` bytes of `from` to `to`.
///
/// # Safety
///
/// `from` starts [`REGISTER_BYTES`] readable bytes, and `to` starts `bytes` writable bytes,
/// from 1 to one below [`REGISTER_BYTES`].
#[cfg(sortnet_padded)]
#[inline(always)]
unsafe fn write_short(to: *mut u8, from: *const u8, bytes: usize) {
    // SAFETY: the two writes of an arm start at the first byte and end at the last byte, and
    // the arm is taken only where the slice holds the bytes of one write.
    unsafe {
        let low = from.cast::<u64>().read_unaligned();
        let last = |width: usize| to.add(bytes - width);
        let shift = |width: usize| 8 * (bytes - width) as u32;
        if bytes >= 8 {
            let high = from.add(8).cast::<u64>().read_unaligned();
            let both = u128::from(low) | u128::from(high) << 64;
            to.cast::<u64>().write_unaligned(low);
            last(8)
                .cast::<u64>()
                .write_unaligned((both >> shift(8)) as u64);
        } else if bytes >= 4 {
            to.cast::<u32>().write_unaligned(low as u32);
            last(4)
                .cast::<u32>()
                .write_unaligned((low >> shift(4)) as u32);
        } else if bytes >= 2 {
            to.cast::<u16>().write_unaligned(low as u16);
            last(2)
                .cast::<u16>()
                .write_unaligned((low >> shift(2)) as u16);
        } else {
            to.write(low as u8);
        }
    }
}

/// The number of each byte of a register, from which a shuffle builds an index.
#[cfg(sortnet_padded)]
const PLACES: Padding = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

#[cfg(all(sortnet_padded, target_arch = "aarch64"))]
mod arm {
    use std::arch::aarch64::{
        uint8x16_t, uint8x16x2_t, vaddq_u8, vbslq_u8, vcltq_u8, vcombine_u64, vcreate_u64,
        vdupq_n_u8, vld1q_u8, vqtbl2q_u8, vreinterpretq_u8_u64, vst1q_u8,
    };
    use std::arch::asm;

    use crate::Neon;
    use crate::Sve2;

    use super::{Copies, PLACES, Padding, REGISTER_BYTES, Register, Shuffle};

    impl Register for uint8x16_t {
        const BYTES: usize = REGISTER_BYTES;

        #[inline(always)]
        unsafe fn undivided(mut self) -> Self {
            // SAFETY: the assembly holds no instruction.
            unsafe {
                asm!("/* {0:v} */", inout(vreg) self, options(pure, nomem, nostack, preserves_flags));
            }
            self
        }

        #[inline(always)]
        unsafe fn load(from: *const u8) -> Self {
            // SAFETY: the caller proves the readable bytes.
            unsafe { vld1q_u8(from) }
        }

        #[inline(always)]
        unsafe fn store(self, to: *mut u8) {
            // SAFETY: the caller proves the writable bytes.
            unsafe { vst1q_u8(to, self) }
        }

        #[inline(always)]
        unsafe fn splat(padding: &Padding) -> Self {
            // SAFETY: the padding is one register.
            unsafe { vld1q_u8(padding.as_ptr()) }
        }

        #[inline(always)]
        unsafe fn tail(
            from: *const u8,
            bytes: usize,
            before: usize,
            at: usize,
            padding: Self,
        ) -> Self {
            // SAFETY: the caller keeps the contract.
            unsafe { super::tail_of(from, bytes, before, at, padding) }
        }
    }

    impl Shuffle for uint8x16_t {
        #[inline(always)]
        unsafe fn first(self, count: usize, rest: Self) -> Self {
            // SAFETY: the places are one register, and the other instructions touch no memory.
            unsafe {
                let before = vcltq_u8(vld1q_u8(PLACES.as_ptr()), vdupq_n_u8(count as u8));
                vbslq_u8(before, self, rest)
            }
        }

        #[inline(always)]
        unsafe fn window(low: Self, high: Self, at: usize) -> Self {
            // SAFETY: the places are one register, and the other instructions touch no memory.
            unsafe {
                let index = vaddq_u8(vld1q_u8(PLACES.as_ptr()), vdupq_n_u8(at as u8));
                vqtbl2q_u8(uint8x16x2_t(low, high), index)
            }
        }

        #[inline(always)]
        unsafe fn of_bits(bits: u128) -> Self {
            // SAFETY: the instructions touch no memory.
            unsafe {
                vreinterpretq_u8_u64(vcombine_u64(
                    vcreate_u64(bits as u64),
                    vcreate_u64((bits >> 64) as u64),
                ))
            }
        }
    }

    /// `copies!` writes [`Copies`] for one Arm feature set. Every function of the target has the
    /// registers of NEON.
    macro_rules! copies {
        ($($cpu:ty),*) => {$(
            impl Copies for $cpu {
                type Array = uint8x16_t;
                type Slice = uint8x16_t;
            }
        )*};
    }

    copies!(Neon, Sve2);
}

#[cfg(all(sortnet_padded, target_arch = "x86_64"))]
mod x86 {
    use std::arch::asm;
    use std::arch::x86_64::{
        __m128i, __m256i, _mm_add_epi8, _mm_adds_epu8, _mm_blendv_epi8, _mm_cmplt_epi8,
        _mm_loadu_si128, _mm_or_si128, _mm_set_epi64x, _mm_set1_epi8, _mm_shuffle_epi8,
        _mm_storeu_si128, _mm_sub_epi8, _mm256_blendv_epi8, _mm256_broadcastsi128_si256,
        _mm256_castsi256_si128, _mm256_loadu_si256, _mm256_maskload_epi32, _mm256_set_m128i,
        _mm256_storeu_si256,
    };

    use crate::Avx2;
    use crate::Sse42;

    use super::{Copies, PLACES, Padding, REGISTER_BYTES, Register, Shuffle};

    impl Register for __m128i {
        const BYTES: usize = REGISTER_BYTES;

        #[inline(always)]
        unsafe fn undivided(mut self) -> Self {
            // SAFETY: the assembly holds no instruction.
            unsafe {
                asm!("/* {0} */", inout(xmm_reg) self, options(pure, nomem, nostack, preserves_flags));
            }
            self
        }

        #[inline(always)]
        unsafe fn load(from: *const u8) -> Self {
            // SAFETY: the caller proves the readable bytes and the feature set.
            unsafe { _mm_loadu_si128(from.cast()) }
        }

        #[inline(always)]
        unsafe fn store(self, to: *mut u8) {
            // SAFETY: the caller proves the writable bytes and the feature set.
            unsafe { _mm_storeu_si128(to.cast(), self) }
        }

        #[inline(always)]
        unsafe fn splat(padding: &Padding) -> Self {
            // SAFETY: the padding is one register, and the caller proves the feature set.
            unsafe { _mm_loadu_si128(padding.as_ptr().cast()) }
        }

        #[inline(always)]
        unsafe fn tail(
            from: *const u8,
            bytes: usize,
            before: usize,
            at: usize,
            padding: Self,
        ) -> Self {
            // SAFETY: the caller proves the readable bytes and the feature set.
            unsafe { super::tail_of(from, bytes, before, at, padding) }
        }
    }

    impl Shuffle for __m128i {
        #[inline(always)]
        unsafe fn first(self, count: usize, rest: Self) -> Self {
            // SAFETY: the instructions touch registers alone, and the caller proves the
            // feature set.
            unsafe {
                let before = _mm_cmplt_epi8(Self::splat(&PLACES), _mm_set1_epi8(count as i8));
                _mm_blendv_epi8(rest, self, before)
            }
        }

        #[inline(always)]
        unsafe fn window(low: Self, high: Self, at: usize) -> Self {
            // SAFETY: the instructions touch registers alone, and the caller proves the
            // feature set. A shuffle writes zero where the index has the high bit, which the
            // index of `low` gets from 16 on and the index of `high` below 16.
            unsafe {
                let index = _mm_add_epi8(Self::splat(&PLACES), _mm_set1_epi8(at as i8));
                let of_low = _mm_adds_epu8(index, _mm_set1_epi8(0x70));
                let of_high = _mm_sub_epi8(index, _mm_set1_epi8(REGISTER_BYTES as i8));
                _mm_or_si128(
                    _mm_shuffle_epi8(low, of_low),
                    _mm_shuffle_epi8(high, of_high),
                )
            }
        }

        #[inline(always)]
        unsafe fn of_bits(bits: u128) -> Self {
            // SAFETY: the caller proves the feature set.
            unsafe { _mm_set_epi64x((bits >> 64) as i64, bits as i64) }
        }
    }

    /// `undivided_register` is [`Register::undivided`] of an AVX2 register. The assembly takes such a
    /// register in a function with the feature set alone.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn undivided_register(mut register: __m256i) -> __m256i {
        // SAFETY: the assembly holds no instruction.
        unsafe {
            asm!("/* {0} */", inout(ymm_reg) register, options(pure, nomem, nostack, preserves_flags));
        }
        register
    }

    /// Eight lanes of ones and eight lanes of zeros. A load that starts `count` lanes in front of
    /// the zeros gives the mask of the first `count` lanes of a register.
    static LANES: [i32; 16] = [-1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0];

    impl Register for __m256i {
        const BYTES: usize = 2 * REGISTER_BYTES;

        #[inline(always)]
        unsafe fn undivided(self) -> Self {
            // SAFETY: the caller proves the feature set.
            unsafe { undivided_register(self) }
        }

        #[inline(always)]
        unsafe fn load(from: *const u8) -> Self {
            // SAFETY: the caller proves the readable bytes and the feature set.
            unsafe { _mm256_loadu_si256(from.cast()) }
        }

        #[inline(always)]
        unsafe fn store(self, to: *mut u8) {
            // SAFETY: the caller proves the writable bytes and the feature set.
            unsafe { _mm256_storeu_si256(to.cast(), self) }
        }

        #[inline(always)]
        unsafe fn splat(padding: &Padding) -> Self {
            // SAFETY: the caller proves the feature set.
            unsafe { _mm256_broadcastsi128_si256(__m128i::splat(padding)) }
        }

        #[inline(always)]
        unsafe fn tail(
            from: *const u8,
            bytes: usize,
            before: usize,
            at: usize,
            padding: Self,
        ) -> Self {
            // SAFETY: the caller keeps the contract. A masked load reads no byte behind the slice,
            // and the mask stands inside `LANES`. The low half stands inside the slice when the
            // slice reaches the high half.
            unsafe {
                let count = bytes - at;
                // A masked load takes fewer instructions than the shuffles of `tail_of`, and a
                // tail of one half needs no shuffle.
                if count.is_multiple_of(size_of::<i32>()) && count != REGISTER_BYTES {
                    let mask = LANES.as_ptr().cast::<u8>().add(Self::BYTES - count);
                    let mask = _mm256_loadu_si256(mask.cast());
                    let tail = _mm256_maskload_epi32(from.add(at).cast(), mask);
                    return _mm256_blendv_epi8(padding, tail, mask);
                }
                let padding = _mm256_castsi256_si128(padding);
                let middle = at + REGISTER_BYTES;
                if bytes < middle {
                    _mm256_set_m128i(padding, super::tail_of(from, bytes, before, at, padding))
                } else {
                    let low = __m128i::load(from.add(at));
                    let high = if bytes == middle {
                        padding
                    } else {
                        super::tail_of(from, bytes, before, middle, padding)
                    };
                    _mm256_set_m128i(high, low)
                }
            }
        }
    }

    /// `copies!` writes [`Copies`] for one x86 feature set.
    macro_rules! copies {
        ($($cpu:ty, $array:ty);*) => {$(
            impl Copies for $cpu {
                type Array = $array;
                type Slice = __m128i;
            }
        )*};
    }

    copies!(Avx2, __m256i; Sse42, __m128i);
}

/// `sort_in_array` sorts `values` with `sort`, the generated function of `N` values, inside an
/// array whose places behind the values hold `padding`. The token `_cpu` proves the instructions
/// of the two copies.
#[cfg(sortnet_padded)]
#[inline(always)]
pub(crate) fn sort_in_array<Cpu: Copies, T: SortElement, const N: usize>(
    _cpu: Cpu,
    values: &mut [T],
    padding: &Padding,
    sort: impl FnOnce(&mut Aligned<[T; N]>),
) {
    assert!(values.len() <= N, "the array holds the values");
    let mut array = MaybeUninit::<Aligned<[T; N]>>::uninit();
    let (slice, bytes, room) = (
        values.as_mut_ptr(),
        size_of_val(values),
        size_of_val(&array),
    );
    let to = array.as_mut_ptr().cast();
    // SAFETY: the array is a separate object of `room` bytes, at least the bytes of the values,
    // and every element is a number, for which every bit pattern is valid. `copy_in` writes
    // every byte, so the array is initialized. The array stands beside the slice, and the slice
    // has no bytes in front of the values that the copy reads, because the values start at the
    // first byte of the slice. The token proves the instructions of the copies.
    unsafe {
        copy_in::<Cpu::Array>(to, room, slice.cast(), bytes, 0, padding);
        sort(array.assume_init_mut());
        copy_back::<Cpu::Slice>(slice.cast(), array.as_ptr().cast(), bytes, 0);
    }
}

/// `Parts` holds a slice for a generated function of more values than the slice has. The function
/// takes the first `FRONT` values in place and the last values in an array. A caller opens the
/// parts, calls the function and closes the parts. The compiler builds the three steps into the
/// function of the caller, where a closure would stand alone.
#[cfg(sortnet_padded)]
pub(crate) struct Parts<'a, T, const FRONT: usize, const LAST: usize> {
    values: &'a mut [T],
    array: MaybeUninit<Aligned<[T; LAST]>>,
}

#[cfg(sortnet_padded)]
impl<'a, T: Copy, const FRONT: usize, const LAST: usize> Parts<'a, T, FRONT, LAST> {
    /// The bytes of the first part.
    const BEFORE: usize = FRONT * size_of::<T>();

    /// The bytes of the last part.
    const ROOM: usize = LAST * size_of::<T>();

    /// `new` returns the parts of `values`.
    #[inline(always)]
    pub(crate) fn new(values: &'a mut [T]) -> Self {
        const {
            assert!(Self::BEFORE.is_multiple_of(2 * REGISTER_BYTES) && FRONT > 0);
            assert!(Self::ROOM.is_multiple_of(2 * REGISTER_BYTES));
        }
        assert!(
            (FRONT..FRONT + LAST).contains(&values.len()),
            "the function holds more values than the slice"
        );
        Self {
            values,
            array: MaybeUninit::uninit(),
        }
    }

    /// `bytes` returns the bytes of the slice behind the first part.
    #[inline(always)]
    fn bytes(&self) -> usize {
        size_of_val(&*self.values) - Self::BEFORE
    }

    /// `open` returns the two arguments of the function. Behind the last values, the array holds
    /// `padding`. The token `_cpu` proves the instructions of the copy.
    #[inline(always)]
    pub(crate) fn open<Cpu: Copies>(
        &mut self,
        _cpu: Cpu,
        padding: &Padding,
    ) -> (&mut [T; FRONT], &mut [T; LAST]) {
        let bytes = self.bytes();
        let array = self.array.as_mut_ptr().cast::<u8>();
        let front = self.values.as_mut_ptr().cast::<u8>();
        // SAFETY: `bytes` bytes of the slice stand behind the first part. The array is a separate
        // object of at least `ROOM` bytes. `copy_in` writes the `ROOM` bytes with numbers, for
        // which every bit pattern is valid. The two borrows stand on separate values. The first
        // part holds at least 32 bytes, because `new` asks for a multiple of 32 and a front
        // above zero, so the copy of the tail may read the bytes in front of the last values.
        unsafe {
            let last = front.add(Self::BEFORE);
            copy_in::<Cpu::Array>(array, Self::ROOM, last, bytes, Self::BEFORE, padding);
            (&mut *front.cast(), &mut *array.cast())
        }
    }

    /// `close` writes the last values back, after the call of the function. The token `_cpu`
    /// proves the instructions of the copy.
    #[inline(always)]
    pub(crate) fn close<Cpu: Copies>(&mut self, _cpu: Cpu) {
        let bytes = self.bytes();
        let array = self.array.as_ptr().cast();
        // SAFETY: `open` has written the array, and `bytes` bytes of the slice stand behind the
        // first part. The first part holds at least 32 bytes, because `new` asks for a multiple
        // of 32 and a front above zero, so the copy back may write the bytes in front of the
        // last values.
        unsafe {
            let last = self.values.as_mut_ptr().cast::<u8>().add(Self::BEFORE);
            copy_back::<Cpu::Slice>(last, array, bytes, Self::BEFORE);
        }
    }
}

#[cfg(sortnet_asm_x86)]
pub(crate) mod avx512 {
    use std::arch::x86_64::*;

    use crate::Avx512;
    use crate::neighbors::Neighbors;

    use std::arch::x86_64::{
        __m512i, __mmask8, __mmask16, _mm512_cmpeq_epi32_mask, _mm512_cmpeq_epi64_mask,
        _mm512_loadu_si512, _mm512_maskz_loadu_epi32, _mm512_maskz_loadu_epi64, _mm512_set1_epi32,
        _mm512_set1_epi64,
    };

    use crate::kvdropin::KvElement;

    /// The lane count of one register for the keys of a `u32`, an `i32` or an `f32`.
    /// The keys of a `u64`, an `i64` or an `f64` take half the lane count.
    const LANES_32: usize = 16;
    const LANES_64: usize = 8;

    /// `any_key_holds` returns whether any key of `keys` holds the bits of `last`,
    /// which the keys of the width of the key type carry. Two keys hold equal bits only
    /// when the order that the generated listing compares the keys with calls the keys
    /// equal, which the integer key of design decision D3 gives a float type as well, so
    /// the answer says whether a pair of the caller could be mistaken for a lane the
    /// masked read filled. `token` is the proof that the processor runs the compare,
    /// which is why the door above the instruction needs no `unsafe` block.
    pub(crate) fn any_key_holds<Key: KvElement>(token: Avx512, keys: &[Key], last: &Key) -> bool {
        // SAFETY: `token` proves that the processor runs AVX-512F, and `Key` is one of
        // the six key types of the pair list, so four or eight bytes of plain data.
        unsafe { scan(token, keys, last) }
    }

    /// # Safety
    ///
    /// `token` proves that the processor runs AVX-512F, and `Key` is one of the six
    /// key types of the pair list, so four or eight bytes of plain data.
    #[target_feature(enable = "avx512f")]
    unsafe fn scan<Key: KvElement>(token: Avx512, keys: &[Key], last: &Key) -> bool {
        let _ = token;
        let at = keys.as_ptr().cast::<u8>();
        let count = keys.len();
        // The two widths compare the bits of the keys with one instruction each, and
        // both widths walk the keys in one order: whole registers first, then one
        // masked read.
        macro_rules! scan_width {
            ($lanes:expr, $bytes:literal, $int:ty, $mask:ty, $set1:path, $equal:path, $load:path) => {
                // SAFETY: the token of the caller proves the instructions, and every
                // read below stays inside the keys of the slice.
                unsafe {
                    let needle = $set1(std::ptr::read_unaligned(
                        std::ptr::from_ref(last).cast::<$int>(),
                    ));
                    let mut done = 0;
                    while done + $lanes <= count {
                        let block = _mm512_loadu_si512(at.add(done * $bytes).cast::<__m512i>());
                        if $equal(block, needle) != 0 {
                            return true;
                        }
                        done += $lanes;
                    }
                    let left = count - done;
                    if left != 0 {
                        let mask = ((1u32 << left) - 1) as $mask;
                        let block = $load(mask, at.add(done * $bytes).cast::<$int>());
                        return $equal(block, needle) & mask != 0;
                    }
                    false
                }
            };
        }
        if std::mem::size_of::<Key>() == 4 {
            scan_width!(
                LANES_32,
                4,
                i32,
                __mmask16,
                _mm512_set1_epi32,
                _mm512_cmpeq_epi32_mask,
                _mm512_maskz_loadu_epi32
            )
        } else {
            scan_width!(
                LANES_64,
                8,
                i64,
                __mmask8,
                _mm512_set1_epi64,
                _mm512_cmpeq_epi64_mask,
                _mm512_maskz_loadu_epi64
            )
        }
    }
    /// `neighbors!` writes [`Neighbors`] for a type from the masked load, the function that makes
    /// keys of integers from the elements of a register, and the two compares. `$half` lists the
    /// first place of each register.
    macro_rules! neighbors {
        ($($ty:ident $mask:ident [$($half:literal)*] $load:ident $turn:ident $above:ident $below:ident;)*) => {$(
            impl Neighbors for $ty {
                #[inline(always)]
                fn compare(_token: Avx512, keys: &[Self::Key], first: usize) -> (u16, u16) {
                    // The mask of a step names the compared neighbors, and a masked load reads no
                    // key besides the ones its mask names. The one caller of `compare` holds the
                    // count short of the last key of the slice, which the check below repeats for
                    // the tests; a release build pays nothing for it, as the plain pointer of the
                    // caller of the base paid nothing.
                    debug_assert!(
                        first <= keys.len().saturating_sub(1),
                        "the keys hold every compared neighbor"
                    );
                    let places = ((1_u32 << first) - 1) as u16;
                    let keys = keys.as_ptr();
                    let (mut above, mut below) = (0, 0);
                    $(
                        // SAFETY: the check above answers for the keys that the mask of the step
                        // names, and a masked load reads no key besides those. The token that the
                        // caller hands over proves the feature set.
                        unsafe {
                            let keys = keys.wrapping_add($half);
                            let mask = (places >> $half) as $mask;
                            let front = $turn($load(mask, keys.cast()));
                            let back = $turn($load(mask, keys.wrapping_add(1).cast()));
                            above |= u16::from($above(front, back)) << $half;
                            below |= u16::from($below(front, back)) << $half;
                        }
                    )*
                    (above, below)
                }
            }
        )*};
    }
    neighbors! {
        u8 u16 [0] _mm_maskz_loadu_epi8 bytes _mm_cmpgt_epu8_mask _mm_cmplt_epu8_mask;
        i8 u16 [0] _mm_maskz_loadu_epi8 bytes _mm_cmpgt_epi8_mask _mm_cmplt_epi8_mask;
        u16 u16 [0] _mm256_maskz_loadu_epi16 words _mm256_cmpgt_epu16_mask _mm256_cmplt_epu16_mask;
        i16 u16 [0] _mm256_maskz_loadu_epi16 words _mm256_cmpgt_epi16_mask _mm256_cmplt_epi16_mask;
        u32 u16 [0] _mm512_maskz_loadu_epi32 integers _mm512_cmpgt_epu32_mask _mm512_cmplt_epu32_mask;
        i32 u16 [0] _mm512_maskz_loadu_epi32 integers _mm512_cmpgt_epi32_mask _mm512_cmplt_epi32_mask;
        f32 u16 [0] _mm512_maskz_loadu_epi32 floats32 _mm512_cmpgt_epi32_mask _mm512_cmplt_epi32_mask;
        u64 u8 [0 8] _mm512_maskz_loadu_epi64 integers _mm512_cmpgt_epu64_mask _mm512_cmplt_epu64_mask;
        i64 u8 [0 8] _mm512_maskz_loadu_epi64 integers _mm512_cmpgt_epi64_mask _mm512_cmplt_epi64_mask;
        f64 u8 [0 8] _mm512_maskz_loadu_epi64 floats64 _mm512_cmpgt_epi64_mask _mm512_cmplt_epi64_mask;
    }

    /// `bytes` returns `keys`: AVX-512 compares integers with and without a sign.
    #[inline(always)]
    fn bytes(keys: __m128i) -> __m128i {
        keys
    }

    /// `words` returns `keys`, as [`bytes`] does.
    #[inline(always)]
    fn words(keys: __m256i) -> __m256i {
        keys
    }

    /// `integers` returns `keys`, as [`bytes`] does.
    #[inline(always)]
    fn integers(keys: __m512i) -> __m512i {
        keys
    }

    /// `floats32` is [`Split::turn`](crate::split::Split::turn) for a register of `f32`.
    #[inline(always)]
    unsafe fn floats32(keys: __m512i) -> __m512i {
        // SAFETY: the caller proves the feature set.
        unsafe { _mm512_xor_si512(keys, _mm512_srli_epi32::<1>(_mm512_srai_epi32::<31>(keys))) }
    }

    /// `floats64` is [`Split::turn`](crate::split::Split::turn) for a register of `f64`.
    #[inline(always)]
    unsafe fn floats64(keys: __m512i) -> __m512i {
        // SAFETY: the caller proves the feature set.
        unsafe { _mm512_xor_si512(keys, _mm512_srli_epi64::<1>(_mm512_srai_epi64::<63>(keys))) }
    }
}

/// `sorted` returns the integers of 64 bits that the places of `pairs` hold. The caller has
/// written every place with the pair of one key and one value, which is the whole of what the
/// line that trusts the places needs, so the line stands here rather than in the module that
/// packs the pairs.
#[cfg(sortnet_padded)]
#[inline(always)]
pub(crate) fn sorted(pairs: &mut [MaybeUninit<u64>]) -> &mut [u64] {
    // SAFETY: the caller has written every place of `pairs` before the call, and every bit
    // pattern of an integer of 64 bits is a value of the integer.
    unsafe { pairs.assume_init_mut() }
}

/// The bytes of one cache line.
#[cfg(sortnet_padded)]
const LINE: usize = 64;

/// `fetch` asks the memory for the `bytes` bytes from `from` on. The bytes may lie outside every
/// object, because the request reads nothing.
#[cfg(sortnet_padded)]
#[inline(always)]
fn fetch(from: *const u8, bytes: usize) {
    for line in (0..bytes).step_by(LINE) {
        let line = from.wrapping_add(line);
        // SAFETY: a request for memory changes no register and no byte, and never faults.
        unsafe {
            #[cfg(target_arch = "aarch64")]
            std::arch::asm!(
                "prfm pldl1keep, [{}]",
                in(reg) line,
                options(nostack, preserves_flags, readonly)
            );
            #[cfg(target_arch = "x86_64")]
            std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(line.cast());
        }
    }
}

/// `Lanes` is a register that holds whole keys of type `K`, one key per lane, or the values of
/// as many keys.
#[cfg(sortnet_padded)]
trait Lanes<K>: Register {
    /// `pivots` returns the register that [`Lanes::side`] compares every lane with.
    ///
    /// # Safety
    ///
    /// The processor has the feature set.
    unsafe fn pivots(pivot: K) -> Self;

    /// `side` returns the number of the shuffle that moves the lanes of the accepted keys in
    /// front of the other lanes, and the count of the accepted keys.
    ///
    /// # Safety
    ///
    /// The processor has the feature set.
    unsafe fn side<const EQUAL: bool>(self, pivots: Self) -> (usize, usize);

    /// `part` returns the register with the lanes in the order of the shuffle `row`.
    ///
    /// # Safety
    ///
    /// [`Lanes::side`] returned `row`, and the processor has the feature set.
    unsafe fn part(self, row: usize) -> Self;
}

/// `Held` is a register of keys beside the register of the values of the keys. The values of
/// type `()` have no register.
#[cfg(sortnet_padded)]
type Held<R> = (R, MaybeUninit<R>);

/// `Room` is the part of the two slices that a split has read and not written yet. The room has
/// a free place for every key that the split holds in registers, and a value takes the place of
/// the key.
#[cfg(sortnet_padded)]
struct Room<K, V> {
    /// The first key of the slice of the keys.
    keys: *mut K,
    /// The first value of the slice of the values.
    values: *mut V,
    /// The first free place. The accepted keys stand in front.
    low: usize,
    /// The place behind the last free place. The other keys stand from here on.
    high: usize,
}

#[cfg(sortnet_padded)]
impl<K, V> Room<K, V> {
    /// `put` writes the keys and the values of `held` to the two ends of the room.
    ///
    /// # Safety
    ///
    /// The places of one register are free from `low` on and in front of `high`, `held` has a
    /// register of values unless `V` is `()`, and the processor has the feature set of `R`.
    #[inline(always)]
    unsafe fn put<R: Lanes<K>, const EQUAL: bool>(&mut self, held: Held<R>, pivots: R) {
        let (front, back) = (self.low, self.high - R::BYTES / size_of::<K>());
        // SAFETY: the caller proves the free places. The first store leaves free places behind
        // the accepted keys, and the second store leaves free places in front of the others.
        // When one register is left, both stores write that register to the same places.
        unsafe {
            let (row, accepted) = held.0.side::<EQUAL>(pivots);
            let keys = held.0.part(row);
            keys.store(self.keys.add(front).cast());
            keys.store(self.keys.add(back).cast());
            if size_of::<V>() != 0 {
                let values = held.1.assume_init().part(row);
                values.store(self.values.add(front).cast());
                values.store(self.values.add(back).cast());
            }
            self.low = front + accepted;
            self.high = back + accepted;
        }
    }
}

/// `split_blocks` is [`Splits::split`] in registers `R`, of the block of [`BLOCK`] registers.
/// The token that the caller of [`splits!`] holds proves the feature set of `R`.
///
/// # Safety
///
/// The processor has the feature set of `R`.
#[cfg(sortnet_padded)]
#[inline(always)]
unsafe fn split_blocks<R: Lanes<K>, K: Ord + Copy, V: Copy, const EQUAL: bool>(
    keys: &mut [K],
    values: &mut [V],
    pivot: K,
) -> usize {
    const { assert!(size_of::<V>() == size_of::<K>() || size_of::<V>() == 0) };
    assert_eq!(keys.len(), values.len(), "a value stands beside each key");
    let lanes = R::BYTES / size_of::<K>();
    let block = BLOCK * lanes;
    let whole = keys.len() - keys.len() % lanes;
    let mut accepted = 0;
    let mut single = 0;
    if whole >= 2 * block {
        let mut room = Room {
            keys: keys.as_mut_ptr(),
            values: values.as_mut_ptr(),
            low: 0,
            high: whole,
        };
        let (first_key, first_value) = (room.keys, room.values);
        // SAFETY: the places from `front` to `back` are the unread ones, so every load stands
        // inside the two slices, which have one length. The room around the unread places holds
        // 16 registers before each step. A register that a step reads from the front adds its
        // places to the front, so the fewer than 8 registers of the first loop leave a free
        // register at both ends. A block comes from the side with less room, so both sides then
        // have at least 8 free registers for the 8 stores. The last loop writes 16 registers
        // into 16 free ones.
        unsafe {
            let load = |place: usize| -> Held<R> {
                let values = if size_of::<V>() != 0 {
                    MaybeUninit::new(R::load(first_value.add(place).cast()))
                } else {
                    MaybeUninit::uninit()
                };
                (R::load(first_key.add(place).cast()), values)
            };
            let ask = |place: usize, ahead: isize| {
                let key = first_key.wrapping_add(place).wrapping_byte_offset(ahead);
                let value = first_value.wrapping_add(place).wrapping_byte_offset(ahead);
                fetch(key.cast(), block * size_of::<K>());
                fetch(value.cast(), block * size_of::<V>());
            };
            let pivots = R::pivots(pivot);
            let mut held = [(pivots, MaybeUninit::uninit()); 2 * BLOCK];
            for at in 0..BLOCK {
                held[at] = load(at * lanes);
                held[BLOCK + at] = load(whole - block + at * lanes);
            }
            let (mut front, mut back) = (block, whole - block);
            while (back - front) % block != 0 {
                room.put::<R, EQUAL>(load(front), pivots);
                front += lanes;
            }
            while front < back {
                let from = if front - room.low > block {
                    // The compiler may not turn a jump over an `asm!` into a select.
                    no_select();
                    back -= block;
                    ask(back, -AHEAD);
                    back
                } else {
                    ask(front, AHEAD);
                    front += block;
                    front - block
                };
                let mut read = [(pivots, MaybeUninit::uninit()); BLOCK];
                for (at, register) in read.iter_mut().enumerate() {
                    *register = load(from + at * lanes);
                }
                for register in read {
                    room.put::<R, EQUAL>(register, pivots);
                }
            }
            for register in held {
                room.put::<R, EQUAL>(register, pivots);
            }
        }
        accepted = room.low;
        single = whole;
    }
    for place in single..keys.len() {
        keys.swap(place, accepted);
        values.swap(place, accepted);
        accepted += usize::from(accepts::<EQUAL, K>(keys[accepted], pivot));
    }
    accepted
}

/// `splits!` writes [`Splits`] for one capability token: the keys that move in registers
/// `$register`, and behind the bar the keys that move one at a time. Two lanes of SSE4.2 save no
/// time. The types of 8 bits have no splits.
#[cfg(sortnet_padded)]
macro_rules! splits {
    ($($cpu:ty, $feature:literal: $($key:ty => $register:ty),* | $($single:ty),*;)*) => {$(
        $(impl Splits<$key> for $cpu {
            #[inline]
            fn split<const EQUAL: bool, V: Copy>(
                self,
                keys: &mut [$key],
                values: &mut [V],
                pivot: $key,
            ) -> usize {
                #[target_feature(enable = $feature)]
                fn split<const EQUAL: bool, V: Copy>(
                    keys: &mut [$key],
                    values: &mut [V],
                    pivot: $key,
                ) -> usize {
                    // SAFETY: the attribute of the function names the feature set of the
                    // register, and the token of the caller proves the feature set.
                    unsafe { split_blocks::<$register, _, _, EQUAL>(keys, values, pivot) }
                }
                // SAFETY: the attribute of the function names the feature set whose token selects
                // this implementation of `Splits`, so the token of the caller proves it too.
                unsafe { split::<EQUAL, V>(keys, values, pivot) }
            }
        })*
        $(impl Splits<$single> for $cpu {})*
    )*};
}

#[cfg(all(sortnet_padded, target_arch = "aarch64"))]
mod arm_splits {
    use std::arch::aarch64::*;

    use super::*;
    use crate::blocks::{BYTES_BY_2, BYTES_BY_4, BYTES_BY_8};
    use crate::padded::{First, Second};

    splits! {
        First, "neon":
            u16 => uint8x16_t, i16 => uint8x16_t, u32 => uint8x16_t, i32 => uint8x16_t,
            u64 => uint8x16_t, i64 => uint8x16_t
            | u8, i8;
        Second, "neon":
            u16 => uint8x16_t, i16 => uint8x16_t, u32 => uint8x16_t, i32 => uint8x16_t,
            u64 => uint8x16_t, i64 => uint8x16_t
            | u8, i8;
    }

    /// `lanes!` writes [`Lanes`] for one key type per line: the number that a lane is compared
    /// by, the instructions of the width, the weights, and the shuffles. The sum of the weights
    /// of the accepted lanes has the row of the shuffle in the low byte and the count of the
    /// accepted lanes above.
    macro_rules! lanes {
        ($($key:ty, |$pivot:ident| $number:expr, $load:ident $of:ident $splat:ident $below:ident
            $equal:ident, $weigh:ident $sum:ident $load_weights:ident $weights:expr, $rows:ident;)*
        ) => {$(
            impl Lanes<$key> for uint8x16_t {
                #[inline(always)]
                unsafe fn pivots($pivot: $key) -> Self {
                    // SAFETY: the instructions touch registers alone, and the caller proves the
                    // feature set.
                    unsafe { $load($splat($number)) }
                }

                #[inline(always)]
                unsafe fn side<const EQUAL: bool>(self, pivots: Self) -> (usize, usize) {
                    // SAFETY: the weights are one register, and the caller proves the feature
                    // set.
                    unsafe {
                        let (own, pivots) = ($of(self), $of(pivots));
                        let accepted = if EQUAL { $equal(own, pivots) } else { $below(own, pivots) };
                        let weights = $load_weights(const { &$weights }.as_ptr());
                        let sum = $sum($weigh(accepted, weights)) as usize;
                        (sum & 0xFF, sum >> 8)
                    }
                }

                #[inline(always)]
                unsafe fn part(self, row: usize) -> Self {
                    // SAFETY: the caller gives a row of the table, and the table is one register.
                    unsafe { vqtbl1q_u8(self, vld1q_u8($rows.0.as_ptr().add(row).cast())) }
                }
            }
        )*};
    }

    lanes! {
        u16, |pivot| pivot, vreinterpretq_u8_u16 vreinterpretq_u16_u8 vdupq_n_u16 vcltq_u16
            vceqq_u16, vandq_u16 vaddvq_u16 vld1q_u16
            [0x101, 0x102, 0x104, 0x108, 0x110, 0x120, 0x140, 0x180], BYTES_BY_2;
        i16, |pivot| pivot, vreinterpretq_u8_s16 vreinterpretq_s16_u8 vdupq_n_s16 vcltq_s16
            vceqq_s16, vandq_u16 vaddvq_u16 vld1q_u16
            [0x101, 0x102, 0x104, 0x108, 0x110, 0x120, 0x140, 0x180], BYTES_BY_2;
        u32, |pivot| pivot, vreinterpretq_u8_u32 vreinterpretq_u32_u8 vdupq_n_u32 vcltq_u32
            vceqq_u32, vandq_u32 vaddvq_u32 vld1q_u32 [0x101, 0x102, 0x104, 0x108], BYTES_BY_4;
        i32, |pivot| pivot, vreinterpretq_u8_s32 vreinterpretq_s32_u8 vdupq_n_s32 vcltq_s32
            vceqq_s32, vandq_u32 vaddvq_u32 vld1q_u32 [0x101, 0x102, 0x104, 0x108], BYTES_BY_4;
        u64, |pivot| pivot, vreinterpretq_u8_u64 vreinterpretq_u64_u8 vdupq_n_u64 vcltq_u64
            vceqq_u64, vandq_u64 vaddvq_u64 vld1q_u64 [0x101, 0x102], BYTES_BY_8;
        i64, |pivot| pivot, vreinterpretq_u8_s64 vreinterpretq_s64_u8 vdupq_n_s64 vcltq_s64
            vceqq_s64, vandq_u64 vaddvq_u64 vld1q_u64 [0x101, 0x102], BYTES_BY_8;
    }
}

#[cfg(all(sortnet_padded, target_arch = "x86_64"))]
mod x86_splits {
    use std::arch::x86_64::*;

    use super::*;
    use crate::blocks::{BYTES_BY_2, BYTES_BY_4, WORDS_BY_4, WORDS_BY_8};
    use crate::padded::{First, Second};

    splits! {
        First, "avx2,popcnt":
            u16 => __m128i, i16 => __m128i, u32 => __m256i, i32 => __m256i,
            u64 => __m256i, i64 => __m256i
            | u8, i8;
        Second, "sse4.2,popcnt":
            u16 => __m128i, i16 => __m128i, u32 => __m128i, i32 => __m128i
            | u8, i8, u64, i64;
    }

    /// `shuffle` returns the bytes of `register` in the order of `row`.
    ///
    /// # Safety
    ///
    /// The processor has the feature set.
    #[inline(always)]
    unsafe fn shuffle(register: __m128i, row: &[u8; 16]) -> __m128i {
        // SAFETY: the row is one register, and the caller proves the feature set.
        unsafe { _mm_shuffle_epi8(register, _mm_loadu_si128(row.as_ptr().cast())) }
    }

    /// `shuffle_words` returns the 32-bit words of `register` in the order of `row`.
    ///
    /// # Safety
    ///
    /// The processor has the feature set.
    #[inline(always)]
    unsafe fn shuffle_words(register: __m256i, row: &[u8; 8]) -> __m256i {
        // SAFETY: the load reads the 8 bytes of the row, and the caller proves the feature set.
        unsafe {
            let words = _mm256_cvtepu8_epi32(_mm_loadl_epi64(row.as_ptr().cast()));
            _mm256_permutevar8x32_epi32(register, words)
        }
    }

    /// `lanes!` writes [`Lanes`] for one key type and one register per line: the number that a
    /// lane is compared by, the bit that `$flip` turns before a compare, the instructions of
    /// the width, the mask of the accepted lanes, and the shuffle. The number of the row of a
    /// shuffle is the mask. The compare instructions are signed, so an unsigned number turns the
    /// highest bit.
    macro_rules! lanes {
        ($($key:ty, $register:ty, |$pivot:ident| $number:expr, $flip:expr, $splat:ident $turn:ident
            $greater:ident $equal:ident, |$accepted:ident| $mask:expr, $shuffle:ident $rows:ident;)*
        ) => {$(
            impl Lanes<$key> for $register {
                #[inline(always)]
                unsafe fn pivots($pivot: $key) -> Self {
                    // SAFETY: the caller proves the feature set.
                    unsafe { $splat(($number ^ $flip) as _) }
                }

                #[inline(always)]
                unsafe fn side<const EQUAL: bool>(self, pivots: Self) -> (usize, usize) {
                    // SAFETY: the caller proves the feature set.
                    unsafe {
                        let own = $turn(self, $splat($flip as _));
                        let $accepted = if EQUAL { $equal(own, pivots) } else { $greater(pivots, own) };
                        let mask = $mask as usize;
                        (mask, mask.count_ones() as usize)
                    }
                }

                #[inline(always)]
                unsafe fn part(self, row: usize) -> Self {
                    // SAFETY: the caller gives a row of the table.
                    unsafe { $shuffle(self, &$rows.0[row]) }
                }
            }
        )*};
    }

    lanes! {
        u16, __m128i, |pivot| pivot, 1u16 << 15, _mm_set1_epi16 _mm_xor_si128 _mm_cmpgt_epi16
            _mm_cmpeq_epi16, |accepted| _mm_movemask_epi8(_mm_packs_epi16(accepted, _mm_setzero_si128())),
            shuffle BYTES_BY_2;
        i16, __m128i, |pivot| pivot, 0, _mm_set1_epi16 _mm_xor_si128 _mm_cmpgt_epi16
            _mm_cmpeq_epi16, |accepted| _mm_movemask_epi8(_mm_packs_epi16(accepted, _mm_setzero_si128())),
            shuffle BYTES_BY_2;
        u32, __m128i, |pivot| pivot, 1u32 << 31, _mm_set1_epi32 _mm_xor_si128 _mm_cmpgt_epi32
            _mm_cmpeq_epi32, |accepted| _mm_movemask_ps(_mm_castsi128_ps(accepted)),
            shuffle BYTES_BY_4;
        i32, __m128i, |pivot| pivot, 0, _mm_set1_epi32 _mm_xor_si128 _mm_cmpgt_epi32
            _mm_cmpeq_epi32, |accepted| _mm_movemask_ps(_mm_castsi128_ps(accepted)),
            shuffle BYTES_BY_4;
        u32, __m256i, |pivot| pivot, 1u32 << 31, _mm256_set1_epi32 _mm256_xor_si256
            _mm256_cmpgt_epi32 _mm256_cmpeq_epi32,
            |accepted| _mm256_movemask_ps(_mm256_castsi256_ps(accepted)),
            shuffle_words WORDS_BY_4;
        i32, __m256i, |pivot| pivot, 0, _mm256_set1_epi32 _mm256_xor_si256
            _mm256_cmpgt_epi32 _mm256_cmpeq_epi32,
            |accepted| _mm256_movemask_ps(_mm256_castsi256_ps(accepted)),
            shuffle_words WORDS_BY_4;
        u64, __m256i, |pivot| pivot, 1u64 << 63, _mm256_set1_epi64x _mm256_xor_si256
            _mm256_cmpgt_epi64 _mm256_cmpeq_epi64,
            |accepted| _mm256_movemask_pd(_mm256_castsi256_pd(accepted)),
            shuffle_words WORDS_BY_8;
        i64, __m256i, |pivot| pivot, 0, _mm256_set1_epi64x _mm256_xor_si256
            _mm256_cmpgt_epi64 _mm256_cmpeq_epi64,
            |accepted| _mm256_movemask_pd(_mm256_castsi256_pd(accepted)),
            shuffle_words WORDS_BY_8;
    }
}

/// The split steps, the pivot registers and the element table of the quicksort rounds. A
/// step moves whole registers through pointers and reads the mask registers of AVX-512, so
/// the steps and the table that names them stand here; the rounds in `qsort` that call them
/// are safe code, because a step is reached only through a method whose token proves the
/// instructions.
#[cfg(sortnet_asm_x86)]
mod rounds {
    use std::arch::x86_64::*;

    use super::fetch;
    use crate::Avx512;
    use crate::blocks::{AHEAD, WORDS_BY_4};
    use crate::dropin::{LARGEST_GENERATED, Order, dispatch};
    use crate::qsort::{BLOCK, HELD, MIN_BLOCK_REGISTERS, Part, Rounds, sort, vbmi2};
    /// `split_step!` writes the split step of one element type, one comparison and one
    /// strictness. The steps of a type differ in the comparison alone. The strict step sends
    /// the values that sort before the pivot to the front. The non-strict step sends the
    /// values before the pivot and the copies of the pivot to the front too, and the
    /// descending order reads the comparison the other way round.
    ///
    /// A step of `PAIRS` moves the value that entered beside each key as well as the key, and
    /// reads nothing of the values otherwise. The two shapes share one body, because a value
    /// moves exactly where the key of the value moves. The count that every store needs comes
    /// from the keys, so the cursors of the values and the cursors of the keys are one pair of
    /// cursors.
    ///
    /// - `$ty` is the element type, `$lanes` is the count of values of the type per register,
    ///   and `$signed` is the integer that the instructions of the width name. `$value` is the
    ///   type of the value that stands beside a key, of equal width.
    /// - `$name` is the function, `$cmp` is the compare into a mask register whose kept values
    ///   go to the front. `$relation` names the relation in the words that the doc comment of
    ///   the step reads.
    /// - `$pivot` writes the pivot beside `$cmp` into a register. `$compress`, `$load` and
    ///   `$mask` are the two moves and the mask type of the width. The two moves handle a key
    ///   and a value alike, because the key and the value share one width.
    /// - Every step is AVX-512F code with the population count. A width whose compare, load or
    ///   compress store stands outside that pair names the extension in `$($feature)*`, so
    ///   that the attribute of the step covers every instruction of the width.
    macro_rules! split_step {
    (
        $name:ident, $ty:ty, $value:ty, $lanes:expr, $signed:ty, $mask:ty, $cmp:path,
        $relation:literal, $pivot:path, $compress:path, $load:path
        $(, $feature:literal)*
    ) => {
        #[doc = concat!(
            "`", stringify!($name), "` splits `keys` around `pivot`: the keys that sort `",
            $relation, "` the pivot go to the front, the rest to the back, and the return \
             value is where the rest starts. A part of `PAIRS` moves the value that entered \
             beside each key to the place its key takes; a part of not-`PAIRS` moves the \
             keys alone and reads nothing of `values`."
        )]
        #[target_feature(enable = "avx512f", enable = "popcnt" $(, enable = $feature)*)]
        unsafe fn $name<const PAIRS: bool>(
            keys: &mut [$ty],
            values: &mut [$value],
            pivot: $ty,
        ) -> usize {
            // SAFETY: the attribute of the function says that the body of the function
            // is AVX-512F code, and the token that every caller here takes proves that
            // the processor runs the code.
            unsafe {
                debug_assert!(
                    !PAIRS || values.len() == keys.len(),
                    "one value stands beside one key"
                );
                let whole = keys.len();
                let base = keys.as_mut_ptr();
                // A step that moves no value never reads the pointer.
                let value_base = if PAIRS {
                    values.as_mut_ptr().cast::<$signed>()
                } else {
                    std::ptr::null_mut()
                };
                let pivot_reg = $pivot(pivot);
                let full = !0 as $mask;
                let nothing = _mm512_setzero_si512();
                // The values that do not fill a register stand in front. The step holds the
                // values in one register under a mask, and stores that register last.
                let partial = whole % $lanes;
                let part = ((1u64 << partial) - 1) as $mask;
                let part_keys = $load(part, base as *const $signed);
                let part_values = if PAIRS { $load(part, value_base) } else { nothing };
                let mut low = 0usize;
                let mut high = whole;
                // The registers the step has read and not stored yet. The block loop
                // fills the array from both ends of the region, and the short region
                // fills the array with the first register and, when room remains, the
                // last register. The values that a key register carries stand at the
                // matching place of `held_values`.
                let mut held = [nothing; HELD];
                let mut held_values = [nothing; HELD];
                let mut count = 0usize;
                let mut read_front;
                let mut read_back;
                // `hold` stores the lanes `lanes` of one register that the step read earlier,
                // with the two cursors that the store moves. A value that moves goes under the mask of the key of the value, to
                // the place that the key takes.
                let hold = |lanes: $mask,
                            moved: __m512i,
                            moved_values: __m512i,
                            low: &mut usize,
                            high: &mut usize| {
                    let kept = $cmp(moved, pivot_reg) & lanes;
                    let rest = !kept & lanes;
                    let to_front = (kept as u32).count_ones() as usize;
                    let to_back = (rest as u32).count_ones() as usize;
                    $compress(base.add(*low) as *mut $signed, kept, moved);
                    if PAIRS {
                        $compress(value_base.add(*low), kept, moved_values);
                    }
                    *low += to_front;
                    $compress(base.add(*high - to_back) as *mut $signed, rest, moved);
                    if PAIRS {
                        $compress(value_base.add(*high - to_back), rest, moved_values);
                    }
                    *high -= to_back;
                };
                let registers = whole / $lanes;
                if registers == 0 {
                    hold(part, part_keys, part_values, &mut low, &mut high);
                    return low;
                }
                // `read_at` loads the register of the region that starts at the place
                // `at`, beside the values of the places when the part carries values,
                // behind the registers that the step holds already.
                let mut read_at = |at: usize| {
                    held[count] = $load(full, base.add(at) as *const $signed);
                    if PAIRS {
                        held_values[count] = $load(full, value_base.add(at));
                    }
                    count += 1;
                };
                if registers >= MIN_BLOCK_REGISTERS {
                    // The step reads the registers that do not fill a block at the front
                    // with the first block, so that every later read is a whole block.
                    let odd = registers % BLOCK;
                    for index in 0..odd {
                        read_at(partial + index * $lanes);
                    }
                    read_front = partial + odd * $lanes;
                    for index in 0..BLOCK {
                        read_at(read_front + index * $lanes);
                    }
                    read_front += BLOCK * $lanes;
                    for index in 0..BLOCK {
                        read_at(whole - (BLOCK - index) * $lanes);
                    }
                    read_back = BLOCK * $lanes;
                    while whole - read_front - read_back >= BLOCK * $lanes {
                        // The block comes from the back for as long as the back store
                        // cursor has less than a block of room behind the read cursor of
                        // the back, and from the front once the room again reaches a
                        // block. Reading one end is the only step that lets the stores of
                        // that end move.
                        let slack_back = high - (whole - read_back);
                        let (from, ahead) = if slack_back < BLOCK * $lanes {
                            read_back += BLOCK * $lanes;
                            (whole - read_back, -AHEAD)
                        } else {
                            read_front += BLOCK * $lanes;
                            (read_front - BLOCK * $lanes, AHEAD)
                        };
                        let bytes = BLOCK * size_of::<__m512i>();
                        fetch(base.wrapping_add(from).wrapping_byte_offset(ahead).cast(), bytes);
                        if PAIRS {
                            let values = value_base.wrapping_add(from);
                            fetch(values.wrapping_byte_offset(ahead).cast(), bytes);
                        }
                        block_round!(
                            block = BLOCK,
                            base = base,
                            vbase = value_base,
                            pairs = PAIRS,
                            from = from,
                            pivot = pivot_reg,
                            low = &mut low,
                            high = &mut high,
                            full = full,
                            lanes = $lanes,
                            signed = $signed,
                            cmp = $cmp,
                            compress = $compress,
                            load = $load,
                            registers = [
                                read0, kept0, to_front0, values0, 0;
                                read1, kept1, to_front1, values1, 1;
                                read2, kept2, to_front2, values2, 2;
                                read3, kept3, to_front3, values3, 3;
                                read4, kept4, to_front4, values4, 4;
                                read5, kept5, to_front5, values5, 5;
                                read6, kept6, to_front6, values6, 6;
                                read7, kept7, to_front7, values7, 7;
                            ]
                        );
                    }
                } else {
                    read_at(partial);
                    read_front = partial + $lanes;
                    if registers > 1 {
                        read_at(whole - $lanes);
                        read_back = $lanes;
                    } else {
                        read_back = 0;
                    }
                    while whole - read_front - read_back >= $lanes {
                        let slack_back = high - (whole - read_back);
                        let slack_front = read_front - low;
                        let (moved, moved_values) = if slack_back < slack_front {
                            read_back += $lanes;
                            (
                                $load(full, base.add(whole - read_back) as *const $signed),
                                if PAIRS {
                                    $load(full, value_base.add(whole - read_back))
                                } else {
                                    nothing
                                },
                            )
                        } else {
                            read_front += $lanes;
                            (
                                $load(full, base.add(read_front - $lanes) as *const $signed),
                                if PAIRS {
                                    $load(full, value_base.add(read_front - $lanes))
                                } else {
                                    nothing
                                },
                            )
                        };
                        hold(full, moved, moved_values, &mut low, &mut high);
                    }
                }
                for index in 0..count {
                    hold(full, held[index], held_values[index], &mut low, &mut high);
                }
                hold(part, part_keys, part_values, &mut low, &mut high);
                low
            }
        }
    };
}

    /// `block_round!` writes one round of the block loop. The round reads one block of
    /// registers, compares each register with the pivot, counts what each register keeps, and
    /// only then stores the block. A round of `pairs` reads and stores the values of each
    /// register too, under the mask of the keys of the register.
    ///
    /// Every register, every mask and every count of the block is a variable of the round
    /// rather than an element of an array. An array lets the compiler keep the block in
    /// memory and read the block back at each store, so the compiler loads every value from
    /// the array three times instead of once.
    macro_rules! block_round {
    (
        block = $block:expr, base = $base:expr, vbase = $vbase:expr, pairs = $pairs:expr,
        from = $from:expr,
        pivot = $pivot_reg:expr, low = $low:expr, high = $high:expr,
        full = $full:expr, lanes = $lanes:expr, signed = $signed:ty,
        cmp = $cmp:path, compress = $compress:path, load = $load:path,
        registers = [$($reg:ident, $kept:ident, $to_front:ident, $values:ident, $at:expr);+ $(;)?]
    ) => {{
        // The round reads one register per entry of the list, while the loop moves the
        // cursors by `block` registers, so the two counts must match. A list of the wrong
        // length would leave values unread.
        const _: () = assert!($block == [$($at),+].len());
        $(
            let $reg = $load($full, $base.add($from + ($at * $lanes)) as *const $signed);
        )+
        $(
            let $values = if $pairs {
                $load($full, $vbase.add($from + ($at * $lanes)))
            } else {
                _mm512_setzero_si512()
            };
        )+
        $(
            let $kept = $cmp($reg, $pivot_reg);
            let $to_front = ($kept as u32).count_ones() as usize;
        )+
        if $lanes == 8 && !$pairs {
            // One shuffle brings the kept lanes of 8 to the front of the register and the other
            // lanes to the back, and two whole stores write the register to both ends of the
            // free room. The block comes from the side with less room, so each end has at least
            // the room of one block, and every store of the block finds a free register there.
            // A compressing store costs two shuffles, and the lanes of 16 and 32
            // would need a table of 65,536 shuffles or more.
            $(
                let row = _mm_loadl_epi64(WORDS_BY_4.0.as_ptr().add($kept as usize).cast());
                let moved = _mm512_permutexvar_epi64(_mm512_cvtepu8_epi64(row), $reg);
                _mm512_storeu_si512($base.add(*$low).cast(), moved);
                _mm512_storeu_si512($base.add(*$high - $lanes).cast(), moved);
                *$low += $to_front;
                *$high -= $lanes - $to_front;
            )+
        } else {
            $(
                $compress($base.add(*$low) as *mut $signed, $kept, $reg);
                if $pairs {
                    $compress($vbase.add(*$low), $kept, $values);
                }
                *$low += $to_front;
            )+
            $(
                *$high -= $lanes - $to_front;
                $compress($base.add(*$high) as *mut $signed, !$kept, $reg);
                if $pairs {
                    $compress($vbase.add(*$high), !$kept, $values);
                }
            )+
        }
    }};
}

    /// `one_value!` writes the read that answers whether a part holds one value only. The
    /// read loads one register of the part at a time, compares every lane with the value, and
    /// stops at the first register that holds another value. The read is what a part whose
    /// pivot sample is one value costs before the rounds spend a round on the part, so the
    /// read walks the part no further than the read must.
    ///
    /// - `$ty` is the element type and `$lanes` is the count of values of the type per
    ///   register. `$equal` compares two registers and keeps the lanes that hold one value, on
    ///   the bits of an integer and on the keys of design decision D3 for a float. `$pivot`
    ///   writes the value into a register beside the keys.
    /// - The instructions of a width beyond what the AVX-512 token of the caller proves name
    ///   that extension in `$($feature)*`.
    macro_rules! one_value {
    (
        $name:ident, $ty:ty, $lanes:expr, $signed:ty, $mask:ty, $equal:path, $pivot:path,
        $load:path $(, $feature:literal)*
    ) => {
        #[doc = concat!(
            "`", stringify!($name), "` reports whether every value of `keys` is `value`. The \
             part holds at least one register of `", stringify!($ty), "`, and the register the \
             read ends on begins where a whole register of the part still stands inside it, so \
             no byte beside the part is read (design decision D4)."
        )]
        #[target_feature(enable = "avx512f" $(, enable = $feature)*)]
        unsafe fn $name(keys: &[$ty], value: $ty) -> bool {
            debug_assert!(
                keys.len() >= $lanes,
                "the part holds a whole register of the type"
            );
            // SAFETY: the attribute of the function says that the body of the function is
            // AVX-512 code, and the token that every caller of the rounds holds proves
            // that the processor runs the code. Every lane of every read is a value of
            // the part.
            unsafe {
                let compared = $pivot(value);
                let full = !0 as $mask;
                let base = keys.as_ptr();
                // The place of the last register that stands whole inside the part. The
                // loop reads the registers before the last register. The read below
                // covers the values that the loop left, reading a few of the values a
                // second time.
                let last = keys.len() - $lanes;
                let mut read = 0;
                while read < last {
                    let register = $load(full, base.add(read) as *const $signed);
                    if $equal(register, compared) != full {
                        return false;
                    }
                    read += $lanes;
                }
                let register = $load(full, base.add(last) as *const $signed);
                $equal(register, compared) == full
            }
        }
    };
}

    /// `element!` writes the four split steps of one element type and the [`Part`] impl of
    /// the type, so that the element type, the count of values per register, and the
    /// instructions of the width stand beside each other. The four comparisons are the two of
    /// the ascending order and the two of the descending order, each strict and non-strict.
    /// The strict step splits the part, and the non-strict step gathers the copies of a pivot
    /// that turned out to be an edge value of the part.
    ///
    /// `$key` is the whole number whose order stands in the order of the type. The pivot
    /// sample is compared by the number, so the sample and the vector compare of a step answer
    /// one question. `$dispatch`
    /// is the dispatcher of the type, which finishes a part of keys that the rounds leave short
    /// enough. `$switch` and `$stop` are the two lengths that decide which code a slice of keys
    /// gets, and each length stands named beside the type of the key. `split_supported` names
    /// the extra proof that the four steps of a type need beyond the [`Avx512`] token, where
    /// the steps need one, and the trailing literals name the extensions that the instructions
    /// of the type stand in.
    macro_rules! element {
    (
        $ty:ty, $value:ty, $lanes:expr, $signed:ty, $mask:ty, $key:path, $dispatch:ident,
        $switch:expr, $stop:expr, $listed:expr,
        $below:ident, $below_cmp:path,
        $at_or_below:ident, $at_or_below_cmp:path,
        $above:ident, $above_cmp:path,
        $at_or_above:ident, $at_or_above_cmp:path,
        $pivot:path, $one_value:ident, $equal:path, $compress:path, $load:path
        $(, split_supported = $split_supported:path)?
        $(, $feature:literal)*
    ) => {
        split_step!(
            $below,
            $ty,
            $value,
            $lanes,
            $signed,
            $mask,
            $below_cmp,
            "below",
            $pivot,
            $compress,
            $load
            $(, $feature)*
        );
        split_step!(
            $at_or_below,
            $ty,
            $value,
            $lanes,
            $signed,
            $mask,
            $at_or_below_cmp,
            "at or below",
            $pivot,
            $compress,
            $load
            $(, $feature)*
        );
        split_step!(
            $above,
            $ty,
            $value,
            $lanes,
            $signed,
            $mask,
            $above_cmp,
            "above",
            $pivot,
            $compress,
            $load
            $(, $feature)*
        );
        split_step!(
            $at_or_above,
            $ty,
            $value,
            $lanes,
            $signed,
            $mask,
            $at_or_above_cmp,
            "at or above",
            $pivot,
            $compress,
            $load
            $(, $feature)*
        );
        one_value!(
            $one_value,
            $ty,
            $lanes,
            $signed,
            $mask,
            $equal,
            $pivot,
            $load
            $(, $feature)*
        );

        // A part longer than the largest listing is a part that no listing can finish, and
        // a longer slice that the switch length leaves to the dispatcher would reach
        // neither the listings nor the rounds. The pair of lengths that a type carries
        // stands inside both bounds, and the bound of the band above the stop length is a
        // length that a listing holds.
        const _: () = {
            let listed: Option<usize> = $listed;
            assert!(
                $stop <= LARGEST_GENERATED
                    && $switch <= LARGEST_GENERATED + 1
                    && match listed {
                        Some(listed) => listed <= LARGEST_GENERATED,
                        None => true,
                    }
            );
        };

        impl Rounds for $ty {
            const SWITCH: usize = $switch;

            // Inline, so the rounds stand in the drop-in sort of the type alone, and the
            // compiler emits the method no second time as a function of the type.
            #[inline]
            fn sort(token: Avx512, values: &mut [Self], order: Order) -> bool {
                sort(token, values, order)
            }
        }

        impl Part for $ty {
            const LANES: usize = $lanes;
            const STOP: usize = $stop;
            const LISTED: Option<usize> = $listed;
            type Value = $value;

            // Inline, so the pick of one of the four steps stands in the rounds that call it.
            // The compiler puts that copy of the pick, and with it the four steps, into the
            // code-generation unit of the rounds. A step that another unit calls keeps a frame
            // of its own for the registers that the rounds hold across the call, and every
            // round pays for that frame.
            #[inline]
            fn split<const PAIRS: bool>(
                token: Avx512,
                keys: &mut [Self],
                values: &mut [Self::Value],
                pivot: Self,
                order: Order,
                keeps_equal: bool,
            ) -> usize {
                // The token is the proof of the call, not an argument.
                let _ = token;
                // SAFETY: the token proves that the processor has the AVX-512F
                // instructions of the four steps above. The extensions that a width needs
                // beyond the AVX-512F instructions are the subject of `split_supported`,
                // and every caller of a split answers for the extensions first.
                unsafe {
                    match (order, keeps_equal) {
                        (Order::Ascending, false) => $below::<PAIRS>(keys, values, pivot),
                        (Order::Ascending, true) => $at_or_below::<PAIRS>(keys, values, pivot),
                        (Order::Descending, false) => $above::<PAIRS>(keys, values, pivot),
                        (Order::Descending, true) => $at_or_above::<PAIRS>(keys, values, pivot),
                    }
                }
            }

            // Inline, so the key of one value stands in the pivot sample that sorts on it,
            // rather than behind a call from another unit for every sampled value.
            #[inline]
            fn key(value: Self) -> i64 {
                $key(value)
            }

            // Inline, so the read of the keys of the type stands beside the pivot sample that
            // asks the question, rather than behind a call from another unit.
            #[inline]
            fn all_equal(token: Avx512, keys: &[Self], value: Self) -> bool {
                // The token is the proof of the call, not an argument.
                let _ = token;
                // SAFETY: the token proves that the processor runs the instructions of
                // the read of the type, which are the instructions of the split steps of
                // the type.
                unsafe { $one_value(keys, value) }
            }

            $(
                fn split_supported() -> bool {
                    $split_supported()
                }
            )?

            // Inline, so the dispatcher call stands in the rounds alone, and the compiler
            // does not emit the method a second time as a function of the type.
            #[inline]
            fn finish(token: Avx512, keys: &mut [Self], order: Order) -> bool {
                dispatch::$dispatch(token, keys, order)
            }
        }
    };
}

    /// The keys the split of `u64` compares.
    #[inline]
    pub(crate) fn u64_key(value: u64) -> i64 {
        (value as i64) ^ i64::MIN
    }

    /// The keys the split of `i64` compares.
    #[inline]
    pub(crate) fn i64_key(value: i64) -> i64 {
        value
    }

    /// `key_bits` returns the bits of a 32-bit float as the signed whole number of design
    /// decision D3, whose signed order is the order of `total_cmp`.
    #[inline]
    pub(crate) fn key_bits(bits: u32) -> i32 {
        let mut key = bits as i32;
        key ^= (((key >> 31) as u32) >> 1) as i32;
        key
    }

    /// The keys the split of `f32` compares.
    #[inline]
    pub(crate) fn f32_key(value: f32) -> i64 {
        i64::from(key_bits(value.to_bits()))
    }

    /// The keys that the split of `f64` compares: design decision D3 over the
    /// 64 bits of the type.
    #[inline]
    pub(crate) fn f64_key(value: f64) -> i64 {
        let mut key = value.to_bits() as i64;
        key ^= (((key >> 63) as u64) >> 1) as i64;
        key
    }

    /// `map` returns the keys of design decision D3 of a register of 32-bit floats: the
    /// signed order of the result is the `total_cmp` order of the values.
    #[target_feature(enable = "avx512f")]
    unsafe fn map(bits: __m512i) -> __m512i {
        let sign = _mm512_srai_epi32(bits, 31);
        _mm512_xor_si512(bits, _mm512_srli_epi32(sign, 1))
    }

    /// `map64` is [`map`] over the 64 bits of a register of `f64` values.
    #[target_feature(enable = "avx512f")]
    unsafe fn map64(bits: __m512i) -> __m512i {
        let sign = _mm512_srai_epi64(bits, 63);
        _mm512_xor_si512(bits, _mm512_srli_epi64(sign, 1))
    }

    /// `key_compare!` writes one comparison of a register of float values with the key
    /// `pivot`, which the split step already holds as a key: `$map` turns the bits of the
    /// register into the keys of design decision D3, and `$compare` keeps the lanes whose key
    /// stands in the relation to the pivot.
    macro_rules! key_compare {
    ($name:ident, $mask:ty, $map:ident, $compare:path) => {
        #[doc = concat!("`", stringify!($name), "` keeps the lanes whose key `", stringify!($compare), "` relates to `pivot`.")]
        #[target_feature(enable = "avx512f")]
        unsafe fn $name(values: __m512i, pivot: __m512i) -> $mask {
            // SAFETY: the token of the split step that calls the comparison proves the
            // AVX-512F instructions of `$map` and of the integer compare `$compare`.
            unsafe { $compare($map(values), pivot) }
        }
    };
}

    key_compare!(below_keys, __mmask16, map, _mm512_cmplt_epi32_mask);
    key_compare!(at_or_below_keys, __mmask16, map, _mm512_cmple_epi32_mask);
    key_compare!(above_keys, __mmask16, map, _mm512_cmpgt_epi32_mask);
    key_compare!(at_or_above_keys, __mmask16, map, _mm512_cmpge_epi32_mask);
    key_compare!(below_keys64, __mmask8, map64, _mm512_cmplt_epi64_mask);
    key_compare!(at_or_below_keys64, __mmask8, map64, _mm512_cmple_epi64_mask);
    key_compare!(above_keys64, __mmask8, map64, _mm512_cmpgt_epi64_mask);
    key_compare!(at_or_above_keys64, __mmask8, map64, _mm512_cmpge_epi64_mask);
    // Two values of a float type hold one key only when the bits of the two values are one, so
    // the read of a part with the two equal comparisons does not answer for the two zeros or
    // for two payloads of NaN, which the order of design decision D3 tells apart.
    key_compare!(equal_keys, __mmask16, map, _mm512_cmpeq_epi32_mask);
    key_compare!(equal_keys64, __mmask8, map64, _mm512_cmpeq_epi64_mask);

    /// `pivot_reg!` writes the function that puts one pivot of an element type into a
    /// register beside the comparisons of the split steps of the type. An integer type writes
    /// the bits of the type, which are the bits that the compare of the width of the type
    /// reads.
    macro_rules! pivot_reg {
    ($name:ident, $ty:ty, $signed:ty, $splat:path $(, $feature:literal)*) => {
        #[doc = concat!("`", stringify!($name), "` writes `pivot` of `", stringify!($ty), "` into a register.")]
        #[target_feature(enable = "avx512f" $(, enable = $feature)*)]
        unsafe fn $name(pivot: $ty) -> __m512i {
            $splat(pivot as $signed)
        }
    };
}

    pivot_reg!(pivot_u32, u32, i32, _mm512_set1_epi32);
    pivot_reg!(pivot_i32, i32, i32, _mm512_set1_epi32);
    pivot_reg!(pivot_u64, u64, i64, _mm512_set1_epi64);
    pivot_reg!(pivot_i64, i64, i64, _mm512_set1_epi64);
    pivot_reg!(pivot_u16, u16, i16, _mm512_set1_epi16, "avx512bw");
    pivot_reg!(pivot_i16, i16, i16, _mm512_set1_epi16, "avx512bw");

    /// `pivot_f32` writes the key of design decision D3 that [`below_keys`] reads, so that a
    /// step compares the keys of the loaded values with the key of the pivot.
    #[target_feature(enable = "avx512f")]
    unsafe fn pivot_f32(pivot: f32) -> __m512i {
        _mm512_set1_epi32(key_bits(pivot.to_bits()))
    }

    /// `pivot_f64` is [`pivot_f32`] over the 64 bits of the type.
    #[target_feature(enable = "avx512f")]
    unsafe fn pivot_f64(pivot: f64) -> __m512i {
        _mm512_set1_epi64(f64_key(pivot))
    }

    // The two types of 16 bits. The compare and the load of the two types are AVX-512BW code,
    // and the compress store that reaches a value of 16 bits is VBMI2 code on top of the BW
    // code. The split steps of the two types name the two extensions for that reason, and the
    // [`Part::split_supported`] of the two types answers with [`vbmi2`], the only
    // [`Part::split_supported`] that is not always true.
    element!(
        u16,
        (),
        32,
        i16,
        __mmask32,
        i64::from,
        sort_u16,
        513,
        512,
        None,
        split_below_u16,
        _mm512_cmplt_epu16_mask,
        split_at_or_below_u16,
        _mm512_cmple_epu16_mask,
        split_above_u16,
        _mm512_cmpgt_epu16_mask,
        split_at_or_above_u16,
        _mm512_cmpge_epu16_mask,
        pivot_u16,
        one_value_u16,
        _mm512_cmpeq_epi16_mask,
        _mm512_mask_compressstoreu_epi16,
        _mm512_maskz_loadu_epi16,
        split_supported = vbmi2,
        "avx512bw",
        "avx512vbmi2"
    );

    element!(
        i16,
        (),
        32,
        i16,
        __mmask32,
        i64::from,
        sort_i16,
        513,
        512,
        None,
        split_below_i16,
        _mm512_cmplt_epi16_mask,
        split_at_or_below_i16,
        _mm512_cmple_epi16_mask,
        split_above_i16,
        _mm512_cmpgt_epi16_mask,
        split_at_or_above_i16,
        _mm512_cmpge_epi16_mask,
        pivot_i16,
        one_value_i16,
        _mm512_cmpeq_epi16_mask,
        _mm512_mask_compressstoreu_epi16,
        _mm512_maskz_loadu_epi16,
        split_supported = vbmi2,
        "avx512bw",
        "avx512vbmi2"
    );

    element!(
        u32,
        u32,
        16,
        i32,
        __mmask16,
        i64::from,
        sort_u32,
        513,
        512,
        None,
        split_below_u32,
        _mm512_cmplt_epu32_mask,
        split_at_or_below_u32,
        _mm512_cmple_epu32_mask,
        split_above_u32,
        _mm512_cmpgt_epu32_mask,
        split_at_or_above_u32,
        _mm512_cmpge_epu32_mask,
        pivot_u32,
        one_value_u32,
        _mm512_cmpeq_epi32_mask,
        _mm512_mask_compressstoreu_epi32,
        _mm512_maskz_loadu_epi32
    );

    element!(
        i32,
        u32,
        16,
        i32,
        __mmask16,
        i64::from,
        sort_i32,
        513,
        512,
        None,
        split_below_i32,
        _mm512_cmplt_epi32_mask,
        split_at_or_below_i32,
        _mm512_cmple_epi32_mask,
        split_above_i32,
        _mm512_cmpgt_epi32_mask,
        split_at_or_above_i32,
        _mm512_cmpge_epi32_mask,
        pivot_i32,
        one_value_i32,
        _mm512_cmpeq_epi32_mask,
        _mm512_mask_compressstoreu_epi32,
        _mm512_maskz_loadu_epi32
    );

    element!(
        u64,
        u64,
        8,
        i64,
        __mmask8,
        u64_key,
        sort_u64,
        257,
        256,
        None,
        split_below_u64,
        _mm512_cmplt_epu64_mask,
        split_at_or_below_u64,
        _mm512_cmple_epu64_mask,
        split_above_u64,
        _mm512_cmpgt_epu64_mask,
        split_at_or_above_u64,
        _mm512_cmpge_epu64_mask,
        pivot_u64,
        one_value_u64,
        _mm512_cmpeq_epi64_mask,
        _mm512_mask_compressstoreu_epi64,
        _mm512_maskz_loadu_epi64
    );

    element!(
        i64,
        u64,
        8,
        i64,
        __mmask8,
        i64_key,
        sort_i64,
        257,
        256,
        None,
        split_below_i64,
        _mm512_cmplt_epi64_mask,
        split_at_or_below_i64,
        _mm512_cmple_epi64_mask,
        split_above_i64,
        _mm512_cmpgt_epi64_mask,
        split_at_or_above_i64,
        _mm512_cmpge_epi64_mask,
        pivot_i64,
        one_value_i64,
        _mm512_cmpeq_epi64_mask,
        _mm512_mask_compressstoreu_epi64,
        _mm512_maskz_loadu_epi64
    );

    element!(
        f32,
        u32,
        16,
        i32,
        __mmask16,
        f32_key,
        sort_f32,
        513,
        512,
        None,
        split_below_f32,
        below_keys,
        split_at_or_below_f32,
        at_or_below_keys,
        split_above_f32,
        above_keys,
        split_at_or_above_f32,
        at_or_above_keys,
        pivot_f32,
        one_value_f32,
        equal_keys,
        _mm512_mask_compressstoreu_epi32,
        _mm512_maskz_loadu_epi32
    );

    element!(
        f64,
        u64,
        8,
        i64,
        __mmask8,
        f64_key,
        sort_f64,
        257,
        256,
        Some(449),
        split_below_f64,
        below_keys64,
        split_at_or_below_f64,
        at_or_below_keys64,
        split_above_f64,
        above_keys64,
        split_at_or_above_f64,
        at_or_above_keys64,
        pivot_f64,
        one_value_f64,
        equal_keys64,
        _mm512_mask_compressstoreu_epi64,
        _mm512_maskz_loadu_epi64
    );

    // The two types of 8 bits have no split rounds: no compress instruction reaches a value of
    // 8 bits, and the counting sort of the `counting` module takes the long slices of the two
    // types.
    impl Rounds for i8 {}
    impl Rounds for u8 {}
}
