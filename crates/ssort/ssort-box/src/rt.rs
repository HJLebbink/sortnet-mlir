//! What a C library and `std` would otherwise supply: the entry point, the memory of the run, the
//! panic handler and the memory functions the compiler calls.
//!
//! The program asks the kernel for no memory at all: every byte it has stands in the arena below,
//! which the kernel maps with the program image. The arena is handed out in pieces that are never
//! taken back, because the program reads one input, answers it and exits.
#![allow(unsafe_code)]

use core::ptr::addr_of_mut;

/// The most bytes of input the program reads. The sandbox hands a pipe no more than this, so a run on
/// a pipe never names the limit, and a file operand over it is refused.
pub(crate) const INPUT_MAX: usize = 4 << 20;

/// The most lines the index of one run holds. A 4 MiB input of one-byte lines has 4 194 304 of them,
/// which no index inside the budget can hold, so the count is capped and a run that would pass the
/// cap is refused. The number is the largest that leaves the arena, the program image and the stack
/// below 12 MiB together. The sandbox gives a program 16 MiB, and the 12 MiB budget keeps a margin,
/// because it is not known whether the sandbox counts the memory a program reserves or only what it
/// touches.
pub(crate) const LINES_MAX: usize = 400_000;

/// One entry of the index: the bytes of one line, as offsets in the input buffer, and the first key of
/// the line read in advance.
///
/// `end` stands behind the last byte of the line, its newline left out. A last line the input never
/// closed ends at the end of the buffer.
#[derive(Clone, Copy)]
pub(crate) struct Line {
    pub start: u32,
    pub end: u32,
    /// The first key of the line, read once when the line was indexed: the bounds of its selection in
    /// the byte order, its leading number in the number order, or its first eight bytes in the byte
    /// order of the whole line. [`crate::keys::keep_range`], [`crate::keys::keep_number`] and
    /// [`crate::keys::keep_prefix`] say the form, and the command decides which one a run asks for.
    pub key: u64,
}

/// The bytes the answer is written in, so that a run of many short lines makes one `write` per block
/// instead of one per line.
pub(crate) const OUT_MAX: usize = 1 << 16;

/// The most arguments the program reads, the program name among them.
pub(crate) const ARGS_MAX: usize = 64;

/// The bytes of one piece of the arena, on its own 16-byte boundary.
const fn piece(size: usize) -> usize {
    (size + 15) & !15
}

/// The bytes of the arena: the three pieces of [`Mem`]. Nothing is handed out twice, so no byte is
/// read through two hands at once. An index entry holds the two ends of a line and the word its first
/// key was read into, so the index is [`LINES_MAX`] entries of 16 bytes.
const ARENA: usize = piece(INPUT_MAX + 1) + piece(LINES_MAX * 16) + piece(OUT_MAX);

// The 12 MiB budget of `LINES_MAX` in one line: the file, the static memory and the stack stay under
// it, so the arena alone is checked to stay a full megabyte below it.
const _: () = assert!(ARENA < 11 << 20);

/// The depth a partitioning of `count` lines may nest before it is heap-sorted instead.
pub(crate) fn depth_of(count: usize) -> u32 {
    let mut depth = 0;
    let mut rest = count;
    while rest > 1 {
        rest /= 2;
        depth += 1;
    }
    depth
}

/// The one buffer of the arena.
///
/// The alignment is the one every piece of [`take`] asks for, and it is named here because the assembler
/// and the linker are what place this buffer, and they keep no alignment a type stays quiet about. From
/// a front that is unaligned, [`take`] aligns the first piece up and spends up to 15 bytes of slack that
/// the sum of the pieces holds none of, which leaves the last piece standing past the buffer's end.
#[repr(align(16))]
struct Heap {
    bytes: [u8; ARENA],
}

static mut HEAP: Heap = Heap { bytes: [0; ARENA] };

/// The offset the next piece is handed out at. It only ever moves up.
static mut FRONT: usize = 0;

/// The memory of one run: the input, the index of its lines, and the block the answer is written in.
pub(crate) struct Mem {
    /// The bytes of the input, `INPUT_MAX` of them plus the one more the run reads to learn that the
    /// input was longer than the limit.
    pub input: &'static mut [u8],
    /// Where each line of the input begins and ends, as an offset in [`Mem::input`], with the first key
    /// of the line read in beside them. The sorted table of a run is a prefix of this slice.
    pub lines: &'static mut [Line],
    /// The block the answer is built in before it is written.
    pub out: &'static mut [u8],
}

/// The piece at the arena's front: `size` bytes, aligned as `align` asks.
///
/// # Safety
///
/// The bytes below the front are not held by any caller.
fn take(size: usize, align: usize) -> *mut u8 {
    // SAFETY: the program has one thread, so this is the only reader and writer of the front, and
    // the arena is read and written through no other hand.
    unsafe {
        let base = addr_of_mut!(HEAP.bytes) as usize;
        let raw = base.wrapping_add(*addr_of_mut!(FRONT));
        let start = raw.wrapping_add(align - 1) & !(align - 1);
        let used = start - base + size;
        if used > ARENA {
            out_of_arena();
        }
        *addr_of_mut!(FRONT) = used;
        start as *mut u8
    }
}

/// The word of a run that asked the arena for more than it holds. It cannot happen: the pieces of
/// [`memory`] are the sizes the arena is built from.
fn out_of_arena() -> ! {
    crate::sys::write(2, b"sort: out of memory\n");
    crate::sys::exit(2)
}

/// The memory of one run. The pieces are handed out once, in this one place, so no two callers can
/// hold the same byte.
pub(crate) fn memory() -> Mem {
    // SAFETY: each `take` moves the front past the bytes it hands back, so the three slices are
    // disjoint, and each is the only view of those bytes that is ever made. The kernel zeroes the
    // arena, so the [`Line`] values are valid before they are written.
    unsafe {
        Mem {
            input: core::slice::from_raw_parts_mut(take(INPUT_MAX + 1, 16), INPUT_MAX + 1),
            lines: core::slice::from_raw_parts_mut(
                take(LINES_MAX * 16, 16).cast::<Line>(),
                LINES_MAX,
            ),
            out: core::slice::from_raw_parts_mut(take(OUT_MAX, 16), OUT_MAX),
        }
    }
}

// The kernel leaves argc, the argument pointers, 0, the environment, 0 and the auxiliary vector on
// the stack.
core::arch::global_asm!(
    ".text",
    ".global _start",
    "_start:",
    "mov x29, #0",
    "mov x30, #0",
    "mov x0, sp",
    "and sp, x0, #-16",
    "bl {start}",
    start = sym start,
);

/// # Safety
///
/// `stack` is the stack pointer the kernel gave `_start`, pointing at argc, the argument pointers,
/// the environment and the auxiliary vector.
unsafe extern "C" fn start(stack: *const u64) -> ! {
    // SAFETY: the caller keeps the contract of this function.
    unsafe {
        let argc = *stack as usize;
        let argv = stack.add(1) as *const *const u8;
        if argc > ARGS_MAX {
            crate::sys::write(2, b"sort: too many arguments\n");
            crate::sys::exit(2);
        }

        // The auxiliary vector stands behind the environment. Its `AT_HWCAP2` (26) entry names the
        // features of the core, of which bit 1 is SVE2, which the program is built for.
        let mut word = stack.add(argc + 2);
        while *word != 0 {
            word = word.add(1);
        }
        word = word.add(1);
        let mut sve2 = false;
        while *word != 0 {
            if *word == 26 {
                sve2 = *word.add(1) & 2 != 0;
            }
            word = word.add(2);
        }
        if !sve2 {
            crate::sys::write(2, b"sort: this program needs an Arm core with SVE2\n");
            crate::sys::exit(2);
        }

        // The arguments as the program reads them. The strings are the kernel's own copy on the
        // stack, which stays valid as long as the process does.
        let names = addr_of_mut!(ARGS);
        for i in 0..argc {
            let from = *argv.add(i);
            let mut len = 0;
            while *from.add(len) != 0 {
                len += 1;
            }
            (*names)[i] = core::slice::from_raw_parts(from, len);
        }
        *addr_of_mut!(COUNT) = argc;
        crate::sys::exit(crate::run())
    }
}

/// The arguments of the run, the program name first. [`start`] fills them before it calls the run and
/// writes them no more.
pub(crate) fn arguments() -> &'static [&'static [u8]] {
    // SAFETY: `start` writes the table once, before it calls the run, and writes it no more, so the
    // bytes of the slice are read through no other hand while it lives. `COUNT` is the count `start`
    // left there: it never passes the length of the table, and every entry below it is filled.
    unsafe {
        let front = core::ptr::addr_of!(ARGS) as *const &'static [u8];
        core::slice::from_raw_parts(front, *core::ptr::addr_of!(COUNT))
    }
}

static mut ARGS: [&[u8]; ARGS_MAX] = [&[]; ARGS_MAX];
static mut COUNT: usize = 0;

/// The run's own `panic_impl`. A build that cargo makes as a test links the one of `std`, which may not
/// meet a second one of it.
#[cfg(not(test))]
#[panic_handler]
fn panic(info: &core::panic::PanicInfo) -> ! {
    // Nothing here panics on purpose: a run that cannot answer says so and names its limit. The
    // words stay in the image so that a run that did reach one still says what it reached, under the
    // status of a refused run.
    crate::sys::write(2, b"sort: internal error");
    if let Some(message) = info.message().as_str() {
        crate::sys::write(2, b": ");
        crate::sys::write(2, message.as_bytes());
    }
    crate::sys::write(2, b"\n");
    crate::sys::exit(2)
}

// The prebuilt `core` names these two symbols. With `panic = "abort"` nothing unwinds, so nothing
// calls them.
#[unsafe(no_mangle)]
extern "C" fn rust_eh_personality() {}

#[unsafe(no_mangle)]
extern "C" fn _Unwind_Resume() -> ! {
    crate::sys::exit(2)
}

// The memory functions the compiler calls. They are written in assembly so that the compiler cannot
// turn one of them into a call to itself. `asm.sh` splits these out of the listing into `helpers.s`.
core::arch::global_asm!(
    ".text",
    ".global memcpy",
    "memcpy:",
    "mov x3, x0",
    "cbz x2, 2f",
    "1: ldrb w4, [x1], #1",
    "strb w4, [x3], #1",
    "subs x2, x2, #1",
    "b.ne 1b",
    "2: ret",
    ".global memmove",
    "memmove:",
    "cmp x0, x1",
    "b.ls memcpy",
    "cbz x2, 2f",
    "1: subs x2, x2, #1",
    "ldrb w4, [x1, x2]",
    "strb w4, [x0, x2]",
    "b.ne 1b",
    "2: ret",
    ".global memset",
    "memset:",
    "mov x3, x0",
    "cbz x2, 2f",
    "1: strb w1, [x3], #1",
    "subs x2, x2, #1",
    "b.ne 1b",
    "2: ret",
    ".global memcmp",
    ".global bcmp",
    "memcmp:",
    "bcmp:",
    "mov w3, #0",
    "mov w4, #0",
    "cbz x2, 2f",
    "1: ldrb w3, [x0], #1",
    "ldrb w4, [x1], #1",
    "cmp w3, w4",
    "b.ne 2f",
    "subs x2, x2, #1",
    "b.ne 1b",
    "2: sub w0, w3, w4",
    "ret",
    ".global strlen",
    "strlen:",
    "mov x1, x0",
    "1: ldrb w2, [x1], #1",
    "cbnz w2, 1b",
    "sub x0, x1, x0",
    "sub x0, x0, #1",
    "ret",
);
