//! `raw` holds every unsafe line of the crate, beside the declarations that `cargo xtask gen`
//! writes (`docs/design-rules.md` rule 10). Every function of the module that another module calls
//! is safe to call. Such a function takes a capability token, a slice, or an array of a known
//! length, so the precondition stands in the arguments of the function, or the function checks the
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

use std::arch::asm;
use std::hint::select_unpredictable;
use std::mem::MaybeUninit;

use sortnet_mlir_core::Aligned;

use crate::N64;
use crate::blocks::{AHEAD, BLOCK, Splits, accepts, turn_each};
use crate::dropin::SortElement;
use crate::padded::{Padding, REGISTER_BYTES};
use crate::split::Split;

/// The look at the order of the first neighbors, for the `order` module.
mod look;
/// The floats that sort as numbers, and the read that looks for the other floats.
mod numbers;
/// The views of a slice as another integer type of equal width.
pub(crate) mod view;

pub(crate) use look::Compared;
#[cfg(test)]
pub(crate) use numbers::numbers_of;
pub(crate) use numbers::{Numbers, faster_numbers, floats_of};

#[cfg(target_arch = "aarch64")]
use arm::{Slice, first, of_bits, window};
#[cfg(target_arch = "x86_64")]
use x86::{Slice, first, of_bits, window};

/// `either` returns `one | other`. The compiler may not turn the two answers, or the compares
/// behind the answers, into jumps of their own. Inline, because the two answers stand in the
/// check of the order, where a separate jump would read a wrong guess of the processor.
#[inline(always)]
pub(crate) fn either(one: bool, other: bool) -> bool {
    let mut any = usize::from(one | other);
    // SAFETY: the assembly holds no instruction.
    unsafe {
        asm!("/* {0} */", inout(reg) any, options(pure, nomem, nostack, preserves_flags));
    }
    any != 0
}

/// `on_feature` calls `step`, the function that the build compiled for the instructions of one
/// CPU feature set, with `front` and `back`. The first argument is the token that proves the
/// processor has the instructions, which is the precondition of the call: a caller reaches a
/// function of a feature set only from a branch that holds the token of that feature set.
///
/// `step` is a pointer, not a closure, because a function that names the instructions of a CPU
/// feature set in the attribute of the function implements none of the closure traits. The caller
/// names the step where the caller makes the pointer, so the call is a call of a known function and
/// the compiler builds the copy of the step into the caller, as the compiler does for a direct call
/// of the step.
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
/// sort. The two slices are two arguments rather than one pair of the slices, because a pair of two
/// fat pointers needs more than the two registers of one argument: the caller would then write the
/// pair to the stack of the caller and hand over a pointer into that stack, and the step would read
/// the two slices back.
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
#[inline(always)]
pub(crate) fn no_select() {
    // SAFETY: the assembly holds no instruction and reads and writes nothing.
    unsafe {
        asm!("", options(nomem, nostack, preserves_flags));
    }
}

/// `units` returns `count` empty tuples, the values of a sort of keys alone. An array of empty
/// tuples would have an address on the stack, and a function with such an array cannot jump
/// straight into the next function.
#[inline(always)]
pub(crate) fn units(count: usize) -> &'static mut [()] {
    // SAFETY: a slice of a type without bytes takes no memory, so every aligned pointer but null
    // starts such a slice.
    unsafe { std::slice::from_raw_parts_mut(std::ptr::dangling_mut(), count) }
}

/// `keys_of` returns the values as keys with equal bits, which [`Split::turn`] turns.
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

/// `Copies` names the register of an array on one CPU feature set: the widest load of the
/// generated functions. The type that implements the trait is the capability token of the
/// feature set, which proves the instructions. The register of a slice is [`Slice`] everywhere.
pub(crate) trait Copies: Copy {
    /// The register of an array.
    type Array: Register;
}

/// `Register` is one vector register of a copy or of a split. Every method needs the CPU feature
/// set of the register, which the function around a copy or a split names for the compiler.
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

/// `register!` writes [`Register`] for a register of [`REGISTER_BYTES`] bytes from the load and
/// the store of the architecture, and from the class and the text of an assembly that holds the
/// register.
macro_rules! register {
    ($register:ident, $load:ident $store:ident, $class:ident $text:literal) => {
        impl Register for $register {
            const BYTES: usize = REGISTER_BYTES;

            #[inline(always)]
            unsafe fn load(from: *const u8) -> Self {
                // SAFETY: the caller proves the readable bytes and the feature set.
                unsafe { $load(from.cast()) }
            }

            #[inline(always)]
            unsafe fn store(self, to: *mut u8) {
                // SAFETY: the caller proves the writable bytes and the feature set.
                unsafe { $store(to.cast(), self) }
            }

            #[inline(always)]
            unsafe fn undivided(mut self) -> Self {
                // SAFETY: the assembly holds no instruction.
                unsafe {
                    asm!($text, inout($class) self, options(pure, nomem, nostack, preserves_flags));
                }
                self
            }

            #[inline(always)]
            unsafe fn splat(padding: &Padding) -> Self {
                // SAFETY: the padding is one register, and the caller proves the feature set.
                unsafe { Self::load(padding.as_ptr()) }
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
                unsafe { tail_of(from, bytes, before, at, padding) }
            }
        }
    };
}

/// `copy_in` writes `room` bytes from `to` on: the `bytes` bytes of `from` first, and `padding`
/// in the rest of the room.
///
/// # Safety
///
/// The processor has the feature set of `R`. `to` starts `room` writable bytes, `room` is a
/// multiple of 32 and at least `bytes`, and `from` starts `bytes` readable bytes of another
/// object, with `before` readable bytes of that object in front.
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

/// `tail_of` is [`Register::tail`] of a [`Slice`].
///
/// # Safety
///
/// The contract of [`Register::tail`] holds.
#[inline(always)]
unsafe fn tail_of(
    from: *const u8,
    bytes: usize,
    before: usize,
    at: usize,
    padding: Slice,
) -> Slice {
    // SAFETY: the last register of the slice ends at the end of the slice, and a slice that
    // fills no register, with the bytes in front, is read by `read_short`.
    unsafe {
        let count = bytes - at;
        let tail = if before + bytes >= REGISTER_BYTES {
            let last = Slice::load(from.add(bytes).sub(REGISTER_BYTES));
            window(last, last, REGISTER_BYTES - count)
        } else {
            of_bits(read_short(from, bytes))
        };
        first(tail, count, padding)
    }
}

/// `copy_back` writes the `bytes` bytes of `from` to `to`, reading whole registers of `from`.
/// `before` counts the writable bytes of the object that `to` starts, which the last register
/// of the copy may reach from in front of the `bytes` bytes. No masked store of AVX2 stands
/// here: a load that overlaps the lanes that the store leaves out waits for the store, and the
/// sort of a slice behind `to` starts with such a load.
///
/// # Safety
///
/// The processor has a feature set of the crate. `from` starts a multiple of 32 readable bytes, at
/// least `bytes`, and `to` starts `bytes` writable bytes of another object, with `before`
/// writable bytes of that object in front.
#[inline(always)]
unsafe fn copy_back(to: *mut u8, from: *const u8, bytes: usize, before: usize) {
    // SAFETY: every store stands inside the `bytes` bytes of `to`, and every load inside the
    // whole registers of `from`.
    unsafe {
        let mut at = 0;
        while at + REGISTER_BYTES <= bytes {
            Slice::load(from.add(at)).undivided().store(to.add(at));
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
        let low = Slice::load(low.sub(REGISTER_BYTES));
        let high = Slice::load(from.add(at));
        window(low, high, bytes - at).store(to.add(bytes).sub(REGISTER_BYTES));
    }
}

/// `read_short` returns the `bytes` bytes of `from` in the low bytes of the result, and zero
/// in the high bytes.
///
/// # Safety
///
/// `from` starts `bytes` readable bytes, from 1 to one below [`REGISTER_BYTES`].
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
const PLACES: Padding = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

/// `sort_in_array` sorts `values` with `sort`, the generated function of `N` values, inside an
/// array whose places behind the values hold `padding`. The token `_cpu` proves the instructions
/// of the two copies.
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
        copy_back(slice.cast(), array.as_ptr().cast(), bytes, 0);
    }
}

/// `Parts` holds a slice for a generated function of more values than the slice has. The function
/// takes the first `FRONT` values in place and the last values in an array. A caller opens the
/// parts, calls the function and closes the parts. The compiler builds the three steps into the
/// function of the caller, where a closure would stand alone.
pub(crate) struct Parts<'a, T, const FRONT: usize, const LAST: usize> {
    values: &'a mut [T],
    array: MaybeUninit<Aligned<[T; LAST]>>,
}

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
            copy_back(last, array, bytes, Self::BEFORE);
        }
    }
}

/// `packed` writes the integer that `pack` makes of each key and the value beside the key to the
/// place of the pair, and returns the places as the integers that the places hold.
#[inline(always)]
pub(crate) fn packed<'a, K: Copy, V: Copy>(
    places: &'a mut [MaybeUninit<u64>],
    keys: &[K],
    values: &[V],
    pack: impl Fn(K, V) -> u64,
) -> &'a mut [u64] {
    assert_eq!(keys.len(), values.len(), "a value stands beside each key");
    let places = &mut places[..keys.len()];
    for ((place, &key), &value) in places.iter_mut().zip(keys).zip(values) {
        place.write(pack(key, value));
    }
    // SAFETY: the three slices have one length, so the loop has written every place.
    unsafe { places.assume_init_mut() }
}

/// The bytes of one cache line.
const LINE: usize = 64;

/// `fetch` asks the memory for the `bytes` bytes from `from` on. The bytes may lie outside every
/// object, because the request reads nothing.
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

    /// `third` returns `found` with bits set where a lane holds neither the key of `low` nor
    /// the key of `high`, two registers of [`Lanes::pivots`].
    ///
    /// # Safety
    ///
    /// The processor has the feature set.
    unsafe fn third(self, low: Self, high: Self, found: Self) -> Self;

    /// `is_zero` returns whether no bit is set.
    ///
    /// # Safety
    ///
    /// The processor has the feature set.
    unsafe fn is_zero(self) -> bool;
}

/// `Held` is a register of keys beside the register of the values of the keys. The values of
/// type `()` have no register.
type Held<R> = (R, MaybeUninit<R>);

/// `Room` is the part of the two slices that a split has read and not written yet. The room has
/// a free place for every key that the split holds in registers, and a value takes the place of
/// the key.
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
#[inline(always)]
unsafe fn split_blocks<R: Lanes<K>, K: Ord + Copy, V: Copy, const EQUAL: bool, const TWO: bool>(
    keys: &mut [K],
    values: &mut [V],
    low: K,
    pivot: K,
) -> (usize, bool) {
    const { assert!(size_of::<V>() == size_of::<K>() || size_of::<V>() == 0) };
    assert_eq!(keys.len(), values.len(), "a value stands beside each key");
    let lanes = R::BYTES / size_of::<K>();
    let block = BLOCK * lanes;
    let whole = keys.len() - keys.len() % lanes;
    let mut accepted = 0;
    let mut single = 0;
    let mut two = TWO;
    if whole >= 2 * block {
        let mut room = Room {
            keys: keys.as_mut_ptr(),
            values: values.as_mut_ptr(),
            low: 0,
            high: whole,
        };
        let (first_key, first_value) = (room.keys, room.values);
        // SAFETY: the places from `front` to `back` are the unread ones, so every load stands
        // inside the two slices, which have one length. The room around the unread places holds 16
        // registers before each step. A register that a step reads from the front adds the places
        // of the register to the front, so the fewer than 8 registers of the first loop leave a
        // free register at both ends. A block comes from the side with less room, so both sides
        // then have at least 8 free registers for the 8 stores. The last loop writes 16 registers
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
            let lows = R::pivots(low);
            let mut found = R::splat(&[0; REGISTER_BYTES]);
            let mut held = [(pivots, MaybeUninit::uninit()); 2 * BLOCK];
            for at in 0..BLOCK {
                held[at] = load(at * lanes);
                held[BLOCK + at] = load(whole - block + at * lanes);
            }
            let (mut front, mut back) = (block, whole - block);
            while (back - front) % block != 0 {
                let read = load(front);
                if TWO {
                    found = read.0.third(lows, pivots, found);
                }
                room.put::<R, EQUAL>(read, pivots);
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
                    if TWO {
                        found = register.0.third(lows, pivots, found);
                    }
                    room.put::<R, EQUAL>(register, pivots);
                }
            }
            for register in held {
                if TWO {
                    found = register.0.third(lows, pivots, found);
                }
                room.put::<R, EQUAL>(register, pivots);
            }
            two = TWO && found.is_zero();
        }
        accepted = room.low;
        single = whole;
    } else if whole >= 2 * lanes {
        let (first_key, first_value) = (keys.as_mut_ptr(), values.as_mut_ptr());
        let mut room = Room {
            keys: first_key,
            values: first_value,
            low: 0,
            high: whole,
        };
        // SAFETY: the places from `front` to `back` are the unread ones, so every load stands
        // inside the two slices. The room around the unread places holds two registers before
        // each step. A register comes from the side with less room, so each side then has at
        // least one free register for the store of that side. The two registers at the end fill
        // the two free ones.
        unsafe {
            let load = |place: usize| -> Held<R> {
                let values = if size_of::<V>() != 0 {
                    MaybeUninit::new(R::load(first_value.add(place).cast()))
                } else {
                    MaybeUninit::uninit()
                };
                (R::load(first_key.add(place).cast()), values)
            };
            let (pivots, lows) = (R::pivots(pivot), R::pivots(low));
            let mut found = R::splat(&[0; REGISTER_BYTES]);
            let held = [load(0), load(whole - lanes)];
            let (mut front, mut back) = (lanes, whole - lanes);
            // A short part has too few steps for a guess of the side, so the side is a select here.
            while front < back {
                let at_front = front - room.low <= room.high - back;
                let from = select_unpredictable(at_front, front, back - lanes);
                front += select_unpredictable(at_front, lanes, 0);
                back -= select_unpredictable(at_front, 0, lanes);
                let read = load(from);
                if TWO {
                    found = read.0.third(lows, pivots, found);
                }
                room.put::<R, EQUAL>(read, pivots);
            }
            for register in held {
                if TWO {
                    found = register.0.third(lows, pivots, found);
                }
                room.put::<R, EQUAL>(register, pivots);
            }
            two = TWO && found.is_zero();
        }
        accepted = room.low;
        single = whole;
    }
    for place in single..keys.len() {
        keys.swap(place, accepted);
        values.swap(place, accepted);
        let key = keys[accepted];
        two &= key == low || key == pivot;
        accepted += usize::from(accepts::<EQUAL, K>(key, pivot));
    }
    (accepted, two)
}

/// `splits!` writes [`Splits`] for one capability token per line: the keys that move in
/// registers, behind the name of the register, and behind the bar the keys that move one at a
/// time. Two lanes of SSE4.2 save no time. The types of 8 bits have no splits.
macro_rules! splits {
    ($($cpu:ident $feature:literal: $($register:ident [$($key:ident)*])* | $($single:ident)*;)*) => {$(
        $($(impl Splits<$key> for $cpu {
            const IN_REGISTERS: bool = true;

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
                    unsafe { split_blocks::<$register, _, _, EQUAL, false>(keys, values, pivot, pivot).0 }
                }
                // SAFETY: the attribute of the function names the feature set whose token selects
                // the implementation of `Splits`, so the token of the caller proves that the
                // processor has the feature set.
                unsafe { split::<EQUAL, V>(keys, values, pivot) }
            }

            #[inline]
            fn split_two<V: Copy>(
                self,
                keys: &mut [$key],
                values: &mut [V],
                low: $key,
                pivot: $key,
            ) -> (usize, bool) {
                #[target_feature(enable = $feature)]
                fn split<V: Copy>(
                    keys: &mut [$key],
                    values: &mut [V],
                    low: $key,
                    pivot: $key,
                ) -> (usize, bool) {
                    // SAFETY: as for `split`.
                    unsafe { split_blocks::<$register, _, _, false, true>(keys, values, low, pivot) }
                }
                // SAFETY: as for `split`.
                unsafe { split::<V>(keys, values, low, pivot) }
            }

            #[inline]
            fn turn(self, keys: &mut [$key], turned: impl Fn($key) -> $key) {
                #[target_feature(enable = $feature)]
                fn turn(keys: &mut [$key], turned: impl Fn($key) -> $key) {
                    turn_each::<{ <$register as Register>::BYTES / size_of::<$key>() }, _>(
                        keys, turned,
                    );
                }
                on_feature(self, turn, keys, turned);
            }
        })*)*
        $(impl Splits<$single> for $cpu {})*
    )*};
}

/// The registers of Arm. Every function of the target has the registers of NEON.
#[cfg(target_arch = "aarch64")]
mod arm {
    use std::arch::aarch64::*;

    use super::*;
    use crate::blocks::{BYTES_BY_2, BYTES_BY_4, BYTES_BY_8};
    use crate::padded::{First, Second};

    /// The register of the last bytes of a slice, whose bytes move by a variable count.
    pub(super) type Slice = uint8x16_t;

    register!(uint8x16_t, vld1q_u8 vst1q_u8, vreg "/* {0:v} */");

    impl Copies for First {
        type Array = uint8x16_t;
    }
    impl Copies for Second {
        type Array = uint8x16_t;
    }

    /// `first` returns the first `count` bytes of `register`, at most [`REGISTER_BYTES`], and
    /// the bytes of `rest` behind the `count` bytes.
    #[inline(always)]
    pub(super) fn first(register: Slice, count: usize, rest: Slice) -> Slice {
        // SAFETY: the places are one register, and the other instructions touch no memory.
        unsafe {
            let before = vcltq_u8(Slice::splat(&PLACES), vdupq_n_u8(count as u8));
            vbslq_u8(before, register, rest)
        }
    }

    /// `window` returns the [`REGISTER_BYTES`] bytes from the place `at` on of `low` with
    /// `high` behind `low`. `at` is at most [`REGISTER_BYTES`].
    #[inline(always)]
    pub(super) fn window(low: Slice, high: Slice, at: usize) -> Slice {
        // SAFETY: the places are one register, and the other instructions touch no memory.
        unsafe {
            let index = vaddq_u8(Slice::splat(&PLACES), vdupq_n_u8(at as u8));
            vqtbl2q_u8(uint8x16x2_t(low, high), index)
        }
    }

    /// `of_bits` returns the register whose first byte is the lowest byte of `bits`.
    #[inline(always)]
    pub(super) fn of_bits(bits: u128) -> Slice {
        // SAFETY: the instructions touch no memory.
        unsafe {
            let (low, high) = (vcreate_u64(bits as u64), vcreate_u64((bits >> 64) as u64));
            vreinterpretq_u8_u64(vcombine_u64(low, high))
        }
    }

    splits! {
        First "neon": uint8x16_t [u16 i16 u32 i32 u64 i64 N64] | u8 i8;
        Second "neon": uint8x16_t [u16 i16 u32 i32 u64 i64 N64] | u8 i8;
    }

    /// `lanes!` writes [`Lanes`] for the key types of one width per block: the instructions of
    /// the width, the weights and the shuffles, and then the instructions of each type. The sum
    /// of the weights of the accepted lanes has the row of the shuffle in the low byte and the
    /// count of the accepted lanes above.
    macro_rules! lanes {
        ($($weigh:ident $sum:ident $load_weights:ident $weights:expr, $rows:ident {$(
            $key:ident $load:ident $of:ident $splat:ident $below:ident $equal:ident $value:expr, $mask:ident;
        )*})*) => {$($(
            impl Lanes<$key> for uint8x16_t {
                #[inline(always)]
                unsafe fn pivots(pivot: $key) -> Self {
                    // SAFETY: the instructions touch registers alone, and the caller proves the
                    // feature set.
                    unsafe {
                        let value: fn($key) -> _ = $value;
                        $load($splat(value(pivot)))
                    }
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

                #[inline(always)]
                unsafe fn third(self, low: Self, high: Self, found: Self) -> Self {
                    // SAFETY: the instructions touch registers alone, and the caller proves the
                    // feature set.
                    unsafe {
                        let own = $of(self);
                        let either = vorrq_u8($mask($equal(own, $of(low))), $mask($equal(own, $of(high))));
                        vornq_u8(found, either)
                    }
                }

                #[inline(always)]
                unsafe fn is_zero(self) -> bool {
                    // SAFETY: as above.
                    unsafe { vmaxvq_u8(self) == 0 }
                }
            }
        )*)*};
    }

    lanes! {
        vandq_u16 vaddvq_u16 vld1q_u16
            [0x101, 0x102, 0x104, 0x108, 0x110, 0x120, 0x140, 0x180], BYTES_BY_2 {
            u16 vreinterpretq_u8_u16 vreinterpretq_u16_u8 vdupq_n_u16 vcltq_u16 vceqq_u16 |key| key, vreinterpretq_u8_u16;
            i16 vreinterpretq_u8_s16 vreinterpretq_s16_u8 vdupq_n_s16 vcltq_s16 vceqq_s16 |key| key, vreinterpretq_u8_u16;
        }
        vandq_u32 vaddvq_u32 vld1q_u32 [0x101, 0x102, 0x104, 0x108], BYTES_BY_4 {
            u32 vreinterpretq_u8_u32 vreinterpretq_u32_u8 vdupq_n_u32 vcltq_u32 vceqq_u32 |key| key, vreinterpretq_u8_u32;
            i32 vreinterpretq_u8_s32 vreinterpretq_s32_u8 vdupq_n_s32 vcltq_s32 vceqq_s32 |key| key, vreinterpretq_u8_u32;
        }
        vandq_u64 vaddvq_u64 vld1q_u64 [0x101, 0x102], BYTES_BY_8 {
            u64 vreinterpretq_u8_u64 vreinterpretq_u64_u8 vdupq_n_u64 vcltq_u64 vceqq_u64 |key| key, vreinterpretq_u8_u64;
            i64 vreinterpretq_u8_s64 vreinterpretq_s64_u8 vdupq_n_s64 vcltq_s64 vceqq_s64 |key| key, vreinterpretq_u8_u64;
            N64 vreinterpretq_u8_f64 vreinterpretq_f64_u8 vdupq_n_f64 vcltq_f64 vceqq_f64 |key| key.get(), vreinterpretq_u8_u64;
        }
    }
}

/// The registers of AVX2 and SSE4.2.
#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    use super::*;
    use crate::blocks::{BYTES_BY_2, BYTES_BY_4, WORDS_BY_4, WORDS_BY_8};
    use crate::padded::{First, Second};

    /// The register of the last bytes of a slice, whose bytes move by a variable count.
    pub(super) type Slice = __m128i;

    register!(__m128i, _mm_loadu_si128 _mm_storeu_si128, xmm_reg "/* {0} */");

    impl Copies for First {
        type Array = __m256i;
    }
    impl Copies for Second {
        type Array = __m128i;
    }

    /// `first` returns the first `count` bytes of `register`, at most [`REGISTER_BYTES`], and
    /// the bytes of `rest` behind the `count` bytes.
    ///
    /// # Safety
    ///
    /// The processor has SSE4.2.
    #[inline(always)]
    pub(super) unsafe fn first(register: Slice, count: usize, rest: Slice) -> Slice {
        // SAFETY: the caller proves the feature set.
        unsafe {
            let before = _mm_cmplt_epi8(Slice::splat(&PLACES), _mm_set1_epi8(count as i8));
            _mm_blendv_epi8(rest, register, before)
        }
    }

    /// `window` returns the [`REGISTER_BYTES`] bytes from the place `at` on of `low` with
    /// `high` behind `low`. `at` is at most [`REGISTER_BYTES`].
    ///
    /// # Safety
    ///
    /// The processor has SSE4.2.
    #[inline(always)]
    pub(super) unsafe fn window(low: Slice, high: Slice, at: usize) -> Slice {
        // SAFETY: the caller proves the feature set. A shuffle writes zero where the index has
        // the high bit, which the index of `low` gets from 16 on and the index of `high` below
        // 16.
        unsafe {
            let index = _mm_add_epi8(Slice::splat(&PLACES), _mm_set1_epi8(at as i8));
            let of_low = _mm_adds_epu8(index, _mm_set1_epi8(0x70));
            let of_high = _mm_sub_epi8(index, _mm_set1_epi8(REGISTER_BYTES as i8));
            _mm_or_si128(
                _mm_shuffle_epi8(low, of_low),
                _mm_shuffle_epi8(high, of_high),
            )
        }
    }

    /// `of_bits` returns the register whose first byte is the lowest byte of `bits`.
    #[inline(always)]
    pub(super) fn of_bits(bits: u128) -> Slice {
        // SAFETY: every x86-64 processor has the instruction.
        unsafe { _mm_set_epi64x((bits >> 64) as i64, bits as i64) }
    }

    /// `undivided_register` is [`Register::undivided`] of an AVX2 register. The assembly takes such
    /// a register in a function with the feature set alone.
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
                    _mm256_set_m128i(padding, tail_of(from, bytes, before, at, padding))
                } else {
                    let low = __m128i::load(from.add(at));
                    let high = if bytes == middle {
                        padding
                    } else {
                        tail_of(from, bytes, before, middle, padding)
                    };
                    _mm256_set_m128i(high, low)
                }
            }
        }
    }

    splits! {
        First "avx2,popcnt": __m128i [u16 i16] __m256i [u32 i32 u64 i64 N64] | u8 i8;
        Second "sse4.2,popcnt": __m128i [u16 i16 u32 i32] | u8 i8 u64 i64 N64;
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

    /// `Bits` holds the two operations on whole registers that no key type changes.
    trait Bits: Sized {
        /// `joined` returns the bits of either register.
        ///
        /// # Safety
        ///
        /// The processor has the feature set.
        unsafe fn joined(self, other: Self) -> Self;

        /// `no_bit` returns whether no bit is set.
        ///
        /// # Safety
        ///
        /// The processor has the feature set.
        unsafe fn no_bit(self) -> bool;
    }

    /// `bits!` writes [`Bits`] for one register per line.
    macro_rules! bits {
        ($($register:ident $or:ident $test:ident;)*) => {$(
            impl Bits for $register {
                #[inline(always)]
                unsafe fn joined(self, other: Self) -> Self {
                    // SAFETY: the caller proves the feature set.
                    unsafe { $or(self, other) }
                }

                #[inline(always)]
                unsafe fn no_bit(self) -> bool {
                    // SAFETY: the caller proves the feature set.
                    unsafe { $test(self, self) != 0 }
                }
            }
        )*};
    }
    bits! {
        __m128i _mm_or_si128 _mm_testz_si128;
        __m256i _mm256_or_si256 _mm256_testz_si256;
    }

    /// `lanes!` writes [`Lanes`] for the key types of one register and one width per line: the
    /// instructions of the width, the mask of the accepted lanes, and the shuffle. The number of
    /// the row of a shuffle is the mask. The compare instructions are signed, so an unsigned
    /// number turns the highest bit, which `FLIP` holds.
    macro_rules! lanes {
        ($($register:ident [$($key:ident)*] $splat:ident $xor:ident $greater:ident $equal:ident,
            |$accepted:ident| $mask:expr, $shuffle:ident $rows:ident;)*) => {$($(
            impl Lanes<$key> for $register {
                #[inline(always)]
                unsafe fn pivots(pivot: $key) -> Self {
                    const FLIP: $key = <$key>::MIN ^ 1 << (<$key>::BITS - 1);
                    // SAFETY: the caller proves the feature set.
                    unsafe { $splat((pivot ^ FLIP) as _) }
                }

                #[inline(always)]
                unsafe fn side<const EQUAL: bool>(self, pivots: Self) -> (usize, usize) {
                    const FLIP: $key = <$key>::MIN ^ 1 << (<$key>::BITS - 1);
                    // SAFETY: the caller proves the feature set.
                    unsafe {
                        let own = $xor(self, $splat(FLIP as _));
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

                #[inline(always)]
                unsafe fn third(self, low: Self, high: Self, found: Self) -> Self {
                    const FLIP: $key = <$key>::MIN ^ 1 << (<$key>::BITS - 1);
                    // SAFETY: the caller proves the feature set. A lane that equals one of the
                    // two keys sets every bit of the lane, and the xor with ones turns the
                    // bits.
                    unsafe {
                        let own = $xor(self, $splat(FLIP as _));
                        let either = $equal(own, low).joined($equal(own, high));
                        found.joined($xor(either, $splat(!0)))
                    }
                }

                #[inline(always)]
                unsafe fn is_zero(self) -> bool {
                    // SAFETY: the caller proves the feature set.
                    unsafe { self.no_bit() }
                }
            }
        )*)*};
    }

    lanes! {
        __m128i [u16 i16] _mm_set1_epi16 _mm_xor_si128 _mm_cmpgt_epi16 _mm_cmpeq_epi16,
            |accepted| _mm_movemask_epi8(_mm_packs_epi16(accepted, _mm_setzero_si128())),
            shuffle BYTES_BY_2;
        __m128i [u32 i32] _mm_set1_epi32 _mm_xor_si128 _mm_cmpgt_epi32 _mm_cmpeq_epi32,
            |accepted| _mm_movemask_ps(_mm_castsi128_ps(accepted)), shuffle BYTES_BY_4;
        __m256i [u32 i32] _mm256_set1_epi32 _mm256_xor_si256 _mm256_cmpgt_epi32 _mm256_cmpeq_epi32,
            |accepted| _mm256_movemask_ps(_mm256_castsi256_ps(accepted)), shuffle_words WORDS_BY_4;
        __m256i [u64 i64] _mm256_set1_epi64x _mm256_xor_si256 _mm256_cmpgt_epi64 _mm256_cmpeq_epi64,
            |accepted| _mm256_movemask_pd(_mm256_castsi256_pd(accepted)), shuffle_words WORDS_BY_8;
    }

    /// The hardware compares of `f64` give the order of the numbers.
    impl Lanes<N64> for __m256i {
        #[inline(always)]
        unsafe fn pivots(pivot: N64) -> Self {
            // SAFETY: the caller proves the feature set.
            unsafe { _mm256_castpd_si256(_mm256_set1_pd(pivot.get())) }
        }

        #[inline(always)]
        unsafe fn side<const EQUAL: bool>(self, pivots: Self) -> (usize, usize) {
            // SAFETY: the caller proves the feature set.
            unsafe {
                let (own, pivots) = (_mm256_castsi256_pd(self), _mm256_castsi256_pd(pivots));
                let accepted = if EQUAL {
                    _mm256_cmp_pd::<_CMP_EQ_OQ>(own, pivots)
                } else {
                    _mm256_cmp_pd::<_CMP_LT_OQ>(own, pivots)
                };
                let mask = _mm256_movemask_pd(accepted) as usize;
                (mask, mask.count_ones() as usize)
            }
        }

        #[inline(always)]
        unsafe fn part(self, row: usize) -> Self {
            // SAFETY: the caller gives a row of the table.
            unsafe { shuffle_words(self, &WORDS_BY_8.0[row]) }
        }

        #[inline(always)]
        unsafe fn third(self, low: Self, high: Self, found: Self) -> Self {
            // SAFETY: the caller proves the feature set. Equal numbers have equal bits.
            unsafe { <Self as Lanes<i64>>::third(self, low, high, found) }
        }

        #[inline(always)]
        unsafe fn is_zero(self) -> bool {
            // SAFETY: the caller proves the feature set.
            unsafe { self.no_bit() }
        }
    }
}

/// The compares of AVX-512 over a few keys.
#[cfg(sortnet_asm_x86)]
pub(crate) mod avx512 {
    use std::arch::x86_64::*;
    use std::convert::identity;

    use crate::kvdropin::KvKey;
    use crate::neighbors::Neighbors;
    use crate::{Avx512, N64};

    /// `any_key_holds` returns whether any key of `keys` holds the bits of `last`. Two keys hold
    /// equal bits only when the order that the generated listing compares the keys with calls
    /// the keys equal, which the integer key of design decision D3 gives a float type as well, so
    /// the answer says whether a pair of the caller could be mistaken for a lane the
    /// masked read filled. The token proves that the processor runs the compare.
    pub(crate) fn any_key_holds<Key: KvKey>(_token: Avx512, keys: &[Key], last: &Key) -> bool {
        let (first, last) = (keys.as_ptr(), std::ptr::from_ref(last));
        // SAFETY: `Key` is one of the six key types of the pair list, so 4 or 8 bytes that are a
        // valid integer, and the token proves the instructions.
        unsafe {
            if size_of::<Key>() == 4 {
                let keys = std::slice::from_raw_parts(first.cast(), keys.len());
                holds_32(keys, *last.cast())
            } else {
                let keys = std::slice::from_raw_parts(first.cast(), keys.len());
                holds_64(keys, *last.cast())
            }
        }
    }

    /// `holds!` writes the read of [`any_key_holds`] for one width: whole registers first, then
    /// one masked read.
    macro_rules! holds {
        ($($name:ident $int:ident $lanes:literal $splat:ident $equal:ident $load:ident;)*) => {$(
            #[target_feature(enable = "avx512f")]
            fn $name(keys: &[$int], last: $int) -> bool {
                let last = $splat(last);
                let (whole, rest) = keys.as_chunks::<$lanes>();
                for keys in whole {
                    // SAFETY: the load reads the keys of the chunk.
                    if $equal(unsafe { $load(!0, keys.as_ptr()) }, last) != 0 {
                        return true;
                    }
                }
                // The address behind the slice can lie on an unmapped page, where a processor may
                // run a masked load slowly, also a load of no key.
                if rest.is_empty() {
                    return false;
                }
                let mask = (1 << rest.len()) - 1;
                // SAFETY: the mask names the keys of the rest, and a masked load reads no other
                // key.
                $equal(unsafe { $load(mask, rest.as_ptr()) }, last) & mask != 0
            }
        )*};
    }
    holds! {
        holds_32 i32 16 _mm512_set1_epi32 _mm512_cmpeq_epi32_mask _mm512_maskz_loadu_epi32;
        holds_64 i64 8 _mm512_set1_epi64 _mm512_cmpeq_epi64_mask _mm512_maskz_loadu_epi64;
    }

    /// `neighbors!` writes [`Neighbors`] for a type from the masked load, the function that makes
    /// keys of integers from the elements of a register, and the two compares. AVX-512 compares
    /// integers with and without a sign, so the elements of an integer type are the keys. `$half`
    /// lists the first place of each register.
    macro_rules! neighbors {
        ($($ty:ident $mask:ident [$($half:literal)*] $load:ident $turn:ident $above:ident $below:ident;)*) => {$(
            impl Neighbors for $ty {
                #[inline(always)]
                fn compare(_token: Avx512, keys: &[Self::Key], first: usize) -> (u16, u16) {
                    // The mask of a step names the compared neighbors, and a masked load reads no
                    // other key. The one caller of `compare` holds the count short of the last
                    // key of the slice.
                    debug_assert!(
                        first <= keys.len().saturating_sub(1),
                        "the keys hold every compared neighbor"
                    );
                    let places = ((1_u32 << first) - 1) as u16;
                    let keys = keys.as_ptr();
                    let (mut above, mut below) = (0, 0);
                    $(
                        // SAFETY: the check above answers for the keys that the mask of the step
                        // names. The token that the caller hands over proves the feature set.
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
        u8 u16 [0] _mm_maskz_loadu_epi8 identity _mm_cmpgt_epu8_mask _mm_cmplt_epu8_mask;
        i8 u16 [0] _mm_maskz_loadu_epi8 identity _mm_cmpgt_epi8_mask _mm_cmplt_epi8_mask;
        u16 u16 [0] _mm256_maskz_loadu_epi16 identity _mm256_cmpgt_epu16_mask _mm256_cmplt_epu16_mask;
        i16 u16 [0] _mm256_maskz_loadu_epi16 identity _mm256_cmpgt_epi16_mask _mm256_cmplt_epi16_mask;
        u32 u16 [0] _mm512_maskz_loadu_epi32 identity _mm512_cmpgt_epu32_mask _mm512_cmplt_epu32_mask;
        i32 u16 [0] _mm512_maskz_loadu_epi32 identity _mm512_cmpgt_epi32_mask _mm512_cmplt_epi32_mask;
        f32 u16 [0] _mm512_maskz_loadu_epi32 identity f32_above f32_below;
        u64 u8 [0 8] _mm512_maskz_loadu_epi64 identity _mm512_cmpgt_epu64_mask _mm512_cmplt_epu64_mask;
        i64 u8 [0 8] _mm512_maskz_loadu_epi64 identity _mm512_cmpgt_epi64_mask _mm512_cmplt_epi64_mask;
        f64 u8 [0 8] _mm512_maskz_loadu_epi64 identity f64_above f64_below;
        N64 u8 [0 8] _mm512_maskz_loadu_epi64 f64_keys _mm512_cmpgt_epi64_mask _mm512_cmplt_epi64_mask;
    }

    /// `quicks!` writes the compares of two registers of floats: the lanes whose first float is
    /// neither equal bit for bit to the second float nor below the second float (above, for the
    /// second function). The compares take fewer instructions than the turn of the bits into
    /// keys. A lane with a NaN, and a lane with `-0.0` beside `0.0`, counts as above and as
    /// below.
    macro_rules! quicks {
        ($($above:ident $below:ident $mask:ident $floats:ident $compare:ident $unequal:ident;)*) => {$(
            #[inline(always)]
            unsafe fn $above(front: __m512i, back: __m512i) -> $mask {
                // SAFETY: the caller proves the feature set.
                unsafe {
                    let above = $compare::<_CMP_NLT_UQ>($floats(front), $floats(back));
                    $unequal(above, front, back)
                }
            }

            #[inline(always)]
            unsafe fn $below(front: __m512i, back: __m512i) -> $mask {
                // SAFETY: the caller proves the feature set.
                unsafe { $above(back, front) }
            }
        )*};
    }
    quicks! {
        f32_above f32_below __mmask16 _mm512_castsi512_ps _mm512_cmp_ps_mask _mm512_mask_cmpneq_epi32_mask;
        f64_above f64_below __mmask8 _mm512_castsi512_pd _mm512_cmp_pd_mask _mm512_mask_cmpneq_epi64_mask;
    }

    /// `f32_keys` is [`Split::turn`](crate::split::Split::turn) for a register of `f32`.
    #[inline(always)]
    pub(super) unsafe fn f32_keys(bits: __m512i) -> __m512i {
        // SAFETY: the caller proves the feature set.
        unsafe { _mm512_xor_si512(bits, _mm512_srli_epi32::<1>(_mm512_srai_epi32::<31>(bits))) }
    }

    /// `f64_keys` is [`Split::turn`](crate::split::Split::turn) for a register of `f64`.
    #[inline(always)]
    pub(super) unsafe fn f64_keys(bits: __m512i) -> __m512i {
        // SAFETY: the caller proves the feature set.
        unsafe { _mm512_xor_si512(bits, _mm512_srli_epi64::<1>(_mm512_srai_epi64::<63>(bits))) }
    }
}

/// The split steps and the element table of the quicksort rounds. A
/// step moves whole registers through pointers and reads the mask registers of AVX-512, so
/// the steps and the table that names the steps stand here; the rounds in `qsort` that call the
/// steps are safe code, because a step is reached only through a method whose token proves the
/// instructions.
#[cfg(sortnet_asm_x86)]
mod rounds {
    use std::arch::x86_64::*;
    use std::convert::identity;

    use super::avx512::{f32_keys, f64_keys};
    use super::{faster_numbers, fetch};
    use crate::blocks::{AHEAD, WORDS_BY_4};
    use crate::dropin::{LARGEST_GENERATED, Order, SortElement, dispatch};
    use crate::qsort::{BLOCK, HELD, MIN_BLOCK_REGISTERS, Part, Rounds, sort, vbmi2};
    use crate::split::Split;
    use crate::{Avx512, N64};

    /// `split_step!` writes the function `step`, the split step of one element type: the keys
    /// that stand in the relation `KEPT` to `pivot` go to the front, the rest to the back, and
    /// the return value is where the rest starts. The strict relations send the values that sort
    /// before the pivot to the front. The other two relations send the copies of the pivot to the
    /// front too.
    ///
    /// A step of `PAIRS` moves the value that entered beside each key as well as the key, and
    /// a step of keys alone reads nothing of the values. The two shapes share one body, because a
    /// value moves exactly where the key of the value moves, under the mask of the key. The
    /// count that every store needs comes from the keys, so one pair of cursors serves both.
    macro_rules! split_step {
        ($ty:ty, $value:ty, $lanes:literal $int:ident $mask:ident, |$one:ident| $bits:expr,
         $turn:ident $splat:ident $compare:ident $load:ident $compress:ident, $features:literal) => {
            #[target_feature(enable = $features)]
            fn step<const PAIRS: bool, const KEPT: _MM_CMPINT_ENUM, const TWO: bool>(
                keys: &mut [$ty],
                values: &mut [$value],
                pivot: $ty,
                other: $ty,
            ) -> (usize, bool) {
                let bits = |$one: $ty| $bits;
                debug_assert!(
                    !PAIRS || values.len() == keys.len(),
                    "one value stands beside one key"
                );
                let (pivot, other) = ($splat(bits(pivot)), $splat(bits(other)));
                // With `TWO`, the lanes that held neither the pivot nor the other key.
                let mut thirds: $mask = 0;
                let nothing = _mm512_setzero_si512();
                let whole = keys.len();
                let base = keys.as_mut_ptr().cast::<$int>();
                let value_base = values.as_mut_ptr().cast::<$int>();
                // SAFETY: every load reads places of the two slices that no store has written
                // yet, and every store writes places that the step has read. The two slices have
                // one length when the step moves values.
                unsafe {
                    // `read` returns the lanes `lanes` of the registers of the keys and of the
                    // values that start at the place `at`.
                    let read = |lanes: $mask, at: usize| {
                        let keys = $load(lanes, base.add(at));
                        (keys, if PAIRS { $load(lanes, value_base.add(at)) } else { nothing })
                    };
                    // `hold` stores the lanes `lanes` of one register that the step read earlier,
                    // and moves the two cursors.
                    let hold = |lanes: $mask,
                                (moved, moved_values): (__m512i, __m512i),
                                low: &mut usize,
                                high: &mut usize,
                                thirds: &mut $mask| {
                        let kept = $compare::<KEPT>($turn(moved), pivot) & lanes;
                        if TWO {
                            let third = $compare::<_MM_CMPINT_NE>($turn(moved), pivot);
                            *thirds |= third & $compare::<_MM_CMPINT_NE>($turn(moved), other) & lanes;
                        }
                        let rest = !kept & lanes;
                        let to_front = kept.count_ones() as usize;
                        let to_back = rest.count_ones() as usize;
                        $compress(base.add(*low), kept, moved);
                        if PAIRS {
                            $compress(value_base.add(*low), kept, moved_values);
                        }
                        *low += to_front;
                        *high -= to_back;
                        $compress(base.add(*high), rest, moved);
                        if PAIRS {
                            $compress(value_base.add(*high), rest, moved_values);
                        }
                    };
                    // The values that do not fill a register stand in front. The step holds the
                    // values in one register under a mask, and stores that register last.
                    let partial = whole % $lanes;
                    let part: $mask = (1 << partial) - 1;
                    let part_read = read(part, 0);
                    let (mut low, mut high) = (0, whole);
                    let registers = whole / $lanes;
                    if registers == 0 {
                        hold(part, part_read, &mut low, &mut high, &mut thirds);
                        return (low, TWO && thirds == 0);
                    }
                    // The registers the step has read and not stored yet, from both ends of the
                    // region. The values that a key register carries stand at the matching place
                    // of `held_values`.
                    let mut held = [nothing; HELD];
                    let mut held_values = [nothing; HELD];
                    let mut count = 0;
                    let mut keep = |at: usize| {
                        (held[count], held_values[count]) = read(!0, at);
                        count += 1;
                    };
                    // The unread values stand from `front` on, and the step has read the last
                    // `read_back` values.
                    let mut front = partial;
                    let mut read_back = 0;
                    if registers >= MIN_BLOCK_REGISTERS {
                        // The step reads the registers that do not fill a block at the front
                        // with the first block, so that every later read is a whole block.
                        for _ in 0..registers % BLOCK + BLOCK {
                            keep(front);
                            front += $lanes;
                        }
                        for index in 0..BLOCK {
                            keep(whole - (BLOCK - index) * $lanes);
                        }
                        read_back = BLOCK * $lanes;
                        while whole - front - read_back >= BLOCK * $lanes {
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
                                front += BLOCK * $lanes;
                                (front - BLOCK * $lanes, AHEAD)
                            };
                            let bytes = BLOCK * size_of::<__m512i>();
                            fetch(base.wrapping_add(from).wrapping_byte_offset(ahead).cast(), bytes);
                            if PAIRS {
                                let values = value_base.wrapping_add(from);
                                fetch(values.wrapping_byte_offset(ahead).cast(), bytes);
                            }
                            block_round!(
                                PAIRS KEPT TWO, base value_base from pivot other thirds low high,
                                $lanes $turn $compare $load $compress,
                                0 key0 value0 kept0 count0, 1 key1 value1 kept1 count1,
                                2 key2 value2 kept2 count2, 3 key3 value3 kept3 count3,
                                4 key4 value4 kept4 count4, 5 key5 value5 kept5 count5,
                                6 key6 value6 kept6 count6, 7 key7 value7 kept7 count7
                            );
                        }
                    } else {
                        keep(front);
                        front += $lanes;
                        if registers > 1 {
                            keep(whole - $lanes);
                            read_back = $lanes;
                        }
                        while whole - front - read_back >= $lanes {
                            let from = if high - (whole - read_back) < front - low {
                                read_back += $lanes;
                                whole - read_back
                            } else {
                                front += $lanes;
                                front - $lanes
                            };
                            hold(!0, read(!0, from), &mut low, &mut high, &mut thirds);
                        }
                    }
                    for index in 0..count {
                        hold(!0, (held[index], held_values[index]), &mut low, &mut high, &mut thirds);
                    }
                    hold(part, part_read, &mut low, &mut high, &mut thirds);
                    (low, TWO && thirds == 0)
                }
            }
        };
    }

    /// `block_round!` writes one round of the block loop. The round reads one block of
    /// registers, compares each register with the pivot, counts what each register keeps, and
    /// only then stores the block. A round of `$pairs` reads and stores the values of each
    /// register too, under the mask of the keys of the register.
    ///
    /// Every register, every mask and every count of the block is a variable of the round
    /// rather than an element of an array. An array lets the compiler keep the block in
    /// memory and read the block back at each store, so the compiler loads every value from
    /// the array three times instead of once.
    macro_rules! block_round {
        ($pairs:ident $relation:ident $two:ident,
         $base:ident $value_base:ident $from:ident $pivot:ident $other:ident $thirds:ident
         $low:ident $high:ident,
         $lanes:literal $turn:ident $compare:ident $load:ident $compress:ident,
         $($at:literal $key:ident $value:ident $kept:ident $count:ident),*) => {
            // A list of another length would leave values unread.
            const { assert!(BLOCK == [$($at),*].len()) };
            $(let $key = $load(!0, $base.add($from + $at * $lanes));)*
            $(let $value = if $pairs {
                $load(!0, $value_base.add($from + $at * $lanes))
            } else {
                _mm512_setzero_si512()
            };)*
            $(
                let $kept = $compare::<$relation>($turn($key), $pivot);
                let $count = $kept.count_ones() as usize;
                if $two {
                    let third = $compare::<_MM_CMPINT_NE>($turn($key), $pivot);
                    $thirds |= third & $compare::<_MM_CMPINT_NE>($turn($key), $other);
                }
            )*
            if $lanes == 8 && !$pairs {
                // One shuffle brings the kept lanes of 8 to the front of the register and the
                // other lanes to the back, and two whole stores write the register to both ends
                // of the free room. The block comes from the side with less room, so each end has
                // at least the room of one block, and every store of the block finds a free
                // register there. A compressing store costs two shuffles, and the lanes of 16
                // and 32 would need a table of 65,536 shuffles or more.
                $(
                    let row = _mm_loadl_epi64(WORDS_BY_4.0.as_ptr().add($kept as usize).cast());
                    let moved = _mm512_permutexvar_epi64(_mm512_cvtepu8_epi64(row), $key);
                    _mm512_storeu_si512($base.add($low).cast(), moved);
                    _mm512_storeu_si512($base.add($high - $lanes).cast(), moved);
                    $low += $count;
                    $high -= $lanes - $count;
                )*
            } else {
                $(
                    $compress($base.add($low), $kept, $key);
                    if $pairs {
                        $compress($value_base.add($low), $kept, $value);
                    }
                    $low += $count;
                )*
                $(
                    $high -= $lanes - $count;
                    $compress($base.add($high), !$kept, $key);
                    if $pairs {
                        $compress($value_base.add($high), !$kept, $value);
                    }
                )*
            }
        };
    }

    /// `rounds!` writes [`Rounds`] and [`Part`] for one element type per line:
    ///
    /// - The element type, the type of the value that stands beside a key, the count of lanes of
    ///   a register, and the integer and the mask that the instructions of the width name.
    /// - The bits of a value that the registers compare: the bits of an integer, and the key of
    ///   design decision D3 for a float.
    /// - The function that makes the bits from a register, and the instructions of the width:
    ///   the register of one value, the compare, the load and the compressing store.
    /// - The dispatcher that finishes a part of keys, [`Part::STOP`] and [`Part::LISTED`].
    /// - The features of the instructions, and whether the processor has the features that the
    ///   [`Avx512`] token does not prove.
    ///
    /// The methods are inline, so a round holds the pick of the step and the code of the step in
    /// one code-generation unit. A step that another unit calls keeps a frame for the registers
    /// that the rounds hold across the call, and every round pays for that frame.
    macro_rules! rounds {
        ($($ty:ident $value:ty, $lanes:literal $int:ident $mask:ident, |$one:ident| $bits:expr,
            $turn:ident $splat:ident $compare:ident $load:ident $compress:ident,
            $dispatch:ident $stop:literal $listed:expr, $features:literal $supported:expr $(, $numbers:ident)?;)*) => {$(
            // No listing finishes a longer part.
            const _: () = assert!($stop <= LARGEST_GENERATED);

            impl Rounds for $ty {
                const SWITCH: usize = $stop + 1;

                #[inline]
                fn sort(token: Avx512, values: &mut [Self], order: Order) -> bool {
                    sort(token, values, order)
                }

                $(#[inline]
                fn sort_numbers(token: Avx512, values: &mut [Self], order: Order) -> bool {
                    $numbers(token, values, order)
                })?
            }

            impl Part for $ty {
                const LANES: usize = $lanes;
                const STOP: usize = $stop;
                const LISTED: Option<usize> = $listed;
                type Value = $value;

                #[inline]
                fn split<const PAIRS: bool>(
                    _token: Avx512,
                    keys: &mut [Self],
                    values: &mut [Self::Value],
                    pivot: Self,
                    order: Order,
                    keeps_equal: bool,
                ) -> usize {
                    split_step!($ty, $value, $lanes $int $mask, |$one| $bits,
                                $turn $splat $compare $load $compress, $features);
                    // SAFETY: the token proves the AVX-512F instructions of the step, and every
                    // caller of a split asks `split_supported` for the other features first.
                    unsafe {
                        match (order, keeps_equal) {
                            (Order::Ascending, false) => {
                                step::<PAIRS, _MM_CMPINT_LT, false>(keys, values, pivot, pivot).0
                            }
                            (Order::Ascending, true) => {
                                step::<PAIRS, _MM_CMPINT_LE, false>(keys, values, pivot, pivot).0
                            }
                            (Order::Descending, false) => {
                                step::<PAIRS, _MM_CMPINT_NLE, false>(keys, values, pivot, pivot).0
                            }
                            (Order::Descending, true) => {
                                step::<PAIRS, _MM_CMPINT_NLT, false>(keys, values, pivot, pivot).0
                            }
                        }
                    }
                }

                #[inline]
                fn split_two<const PAIRS: bool>(
                    _token: Avx512,
                    keys: &mut [Self],
                    values: &mut [Self::Value],
                    pivot: Self,
                    other: Self,
                    order: Order,
                ) -> (usize, bool) {
                    split_step!($ty, $value, $lanes $int $mask, |$one| $bits,
                                $turn $splat $compare $load $compress, $features);
                    // SAFETY: as for `split`.
                    unsafe {
                        match order {
                            Order::Ascending => {
                                step::<PAIRS, _MM_CMPINT_LT, true>(keys, values, pivot, other)
                            }
                            Order::Descending => {
                                step::<PAIRS, _MM_CMPINT_NLE, true>(keys, values, pivot, other)
                            }
                        }
                    }
                }

                #[inline]
                fn opens_with_two(_token: Avx512, keys: &[Self]) -> bool {
                    #[target_feature(enable = $features)]
                    fn read(keys: &[$ty; $lanes]) -> bool {
                        let bits = |$one: $ty| $bits;
                        // SAFETY: the load reads the keys of the array.
                        let own = unsafe { $turn($load(!0, keys.as_ptr().cast())) };
                        let other = $compare::<_MM_CMPINT_NE>(own, $splat(bits(keys[0])));
                        let Some(second) = keys.get(other.trailing_zeros() as usize) else {
                            return true;
                        };
                        $compare::<_MM_CMPINT_NE>(own, $splat(bits(*second))) & other == 0
                    }
                    // SAFETY: as for the split steps, which take the same features.
                    keys.first_chunk().is_some_and(|keys| unsafe { read(keys) })
                }

                #[inline]
                fn key($one: Self) -> i64 {
                    i64::from($bits)
                }

                #[inline]
                fn all_equal(_token: Avx512, keys: &[Self], value: Self) -> bool {
                    #[target_feature(enable = $features)]
                    fn read(keys: &[$ty], $one: $ty) -> bool {
                        let value = $splat($bits);
                        let equal = |keys: &[$ty; $lanes]| {
                            // SAFETY: the load reads the keys of the array.
                            let keys = unsafe { $turn($load(!0, keys.as_ptr().cast())) };
                            $compare::<_MM_CMPINT_EQ>(keys, value) == !0
                        };
                        for keys in keys.as_chunks().0 {
                            if !equal(keys) {
                                return false;
                            }
                        }
                        // The last register may hold keys that the loop has read.
                        equal(keys.last_chunk().expect("the part holds a register"))
                    }
                    // SAFETY: as for the split steps, which take the same features.
                    unsafe { read(keys, value) }
                }

                #[inline]
                fn split_supported() -> bool {
                    $supported
                }

                #[inline]
                fn finish(token: Avx512, keys: &mut [Self], order: Order) -> bool {
                    dispatch::$dispatch(token, keys, order)
                }
            }
        )*};
    }

    // The compressing store of a value of 16 bits is VBMI2 code. The key of a float compares as
    // `total_cmp`, so the two zeros and every payload of NaN are different keys.
    rounds! {
        u16 (), 32 i16 __mmask32, |value| value as i16, identity _mm512_set1_epi16
            _mm512_cmp_epu16_mask _mm512_maskz_loadu_epi16 _mm512_mask_compressstoreu_epi16,
            sort_u16 512 None, "avx512f,popcnt,avx512bw,avx512vbmi2" vbmi2();
        i16 (), 32 i16 __mmask32, |value| value, identity _mm512_set1_epi16
            _mm512_cmp_epi16_mask _mm512_maskz_loadu_epi16 _mm512_mask_compressstoreu_epi16,
            sort_i16 512 None, "avx512f,popcnt,avx512bw,avx512vbmi2" vbmi2();
        u32 u32, 16 i32 __mmask16, |value| value as i32, identity _mm512_set1_epi32
            _mm512_cmp_epu32_mask _mm512_maskz_loadu_epi32 _mm512_mask_compressstoreu_epi32,
            sort_u32 512 None, "avx512f,popcnt" true;
        i32 u32, 16 i32 __mmask16, |value| value, identity _mm512_set1_epi32
            _mm512_cmp_epi32_mask _mm512_maskz_loadu_epi32 _mm512_mask_compressstoreu_epi32,
            sort_i32 512 None, "avx512f,popcnt" true;
        f32 u32, 16 i32 __mmask16, |value| f32::turn(value.to_bits() as i32), f32_keys _mm512_set1_epi32
            _mm512_cmp_epi32_mask _mm512_maskz_loadu_epi32 _mm512_mask_compressstoreu_epi32,
            sort_f32 512 None, "avx512f,popcnt" true;
        u64 u64, 8 i64 __mmask8, |value| value as i64, identity _mm512_set1_epi64
            _mm512_cmp_epu64_mask _mm512_maskz_loadu_epi64 _mm512_mask_compressstoreu_epi64,
            sort_u64 256 None, "avx512f,popcnt" true;
        i64 u64, 8 i64 __mmask8, |value| value, identity _mm512_set1_epi64
            _mm512_cmp_epi64_mask _mm512_maskz_loadu_epi64 _mm512_mask_compressstoreu_epi64,
            sort_i64 256 None, "avx512f,popcnt" true;
        f64 u64, 8 i64 __mmask8, |value| f64::turn(value.to_bits() as i64), f64_keys _mm512_set1_epi64
            _mm512_cmp_epi64_mask _mm512_maskz_loadu_epi64 _mm512_mask_compressstoreu_epi64,
            sort_f64 256 Some(449), "avx512f,popcnt" true, sort_as_numbers;
        N64 (), 8 i64 __mmask8, |value| value.get().to_bits() as i64, identity _mm512_set1_epi64
            compare_n64 _mm512_maskz_loadu_epi64 _mm512_mask_compressstoreu_epi64,
            sort_n64 256 Some(449), "avx512f,popcnt" true;
    }

    /// `sort_as_numbers` is [`Rounds::sort_numbers`] of `f64`.
    #[inline]
    fn sort_as_numbers(token: Avx512, values: &mut [f64], order: Order) -> bool {
        faster_numbers::<_, ()>(token, values).is_some_and(|numbers| {
            numbers.len() > crate::qsort::LISTED && N64::sort_long(token, numbers, order)
                || N64::sort_generated(token, numbers, order)
        })
    }

    /// The numbers of the integer relations name the same relations of two numbers in `vcmppd`.
    #[inline]
    #[target_feature(enable = "avx512f")]
    fn compare_n64<const KEPT: _MM_CMPINT_ENUM>(one: __m512i, other: __m512i) -> __mmask8 {
        _mm512_cmp_pd_mask::<KEPT>(_mm512_castsi512_pd(one), _mm512_castsi512_pd(other))
    }

    // The two types of 8 bits have no split rounds: no compress instruction reaches a value of
    // 8 bits, and the counting sort of the `counting` module takes the long slices of the two
    // types.
    impl Rounds for i8 {}
    impl Rounds for u8 {}
}
