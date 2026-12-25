//! The page guard the memory checks of a listing stand on.
//!
//! [`Pages`] holds the storage of a check taken from the operating system: the room that the
//! operating system hands out, committed and writable, and one page behind the room that is
//! reserved and never committed, so the processor faults on any access to the reserved page.
//! Nothing in the module touches the reserved page, so an array whose block ends at the last
//! committed byte has no readable byte beside the block: a listing that reaches a byte outside
//! the block that the caller handed over goes to the reserved page and stops the run with an
//! access fault. The check is that the caller finishes, which an assert cannot say for an access
//! that should never have happened. [`Pages::reserve`] gives one page of room, and
//! [`Pages::reserve_room`] gives an array of any length the room that the array needs.
//! [`Pages::reserve_room_after_a_guard_page`] puts a second reserved page in front of the room,
//! for the check of a block whose first value stands on the first committed byte: a read of one
//! value before the block reaches the reserved page too.
//! [`Pages::reserve_beside`] and [`Pages::slice_at`] lay a slice of any type against either
//! [`Edge`] of the room.
//!
//! An array of the aligned form has to start at a 64-byte boundary, so the only place
//! that hands over a block with nobody beside the block is the end of the committed room.
//! [`Pages::at_the_end`] puts an object at the end, and [`Pages::block_start`] names where the
//! block begins, which is what a check reads back to see that nothing beside the block was
//! written.
//!
//! The unsafe code of the test kits stays in the guard module (rule 10). A check that lays
//! the arrays of the check inside the guard names the bytes that the check covers in a
//! `// SAFETY:` comment of the check.
//!
//! A block that stands in ordinary memory of the caller has no page beside the block, so nothing
//! can stop a write beside the block and no access can be the check. [`first_moved`] asks the same
//! promise of such a block: every value outside the block that the listing was given is still the
//! value that the caller left. [`Guarded`] lays such a block for one answer: the values that a
//! top-k function writes stand between two runs of guard values that the generator of the caller
//! drew, so a write beside the answer shows up as a guard that no longer holds what the draw left
//! at the guard.

#![allow(unsafe_code, reason = "a page guard is an OS call, not a listing")]

use std::ops::Range;

use crate::timing::SEED;
use crate::{Element, Order, Rng, agree, expected};

/// The guard values [`Guarded`] lays on each side of the answer of a listing.
pub const GUARDS: usize = 8;

/// `first_moved` returns the index of the first value of `after` that stands outside every block
/// of `written` and no longer holds the value that `before` holds at the index, and nothing when
/// every value outside the blocks of `written` stayed as the caller left the value. A check of a
/// listing hands `before` the values that the check drew, so a value that the listing was never
/// given can only have been written by the listing.
pub fn first_moved<T: Element>(
    before: &[T],
    after: &[T],
    written: &[Range<usize>],
) -> Option<usize> {
    (0..before.len()).find(|&at| {
        !written.iter().any(|block| block.contains(&at)) && !T::same(before[at], after[at])
    })
}

/// `Guarded` holds the answer of a listing between two runs of guard values. The buffer is the
/// guards, the answer, and the guards again. Every value of the buffer is drawn from the generator
/// of the caller, so a value that the listing was never given can only have been written by the
/// listing. A check takes the answer window, runs the listing, and asks [`Guarded::first_moved`]
/// before the check reads the result of the check.
pub struct Guarded<T> {
    /// What the draw left in every value of the buffer.
    before: Vec<T>,
    /// The buffer: the guards, the answer, the guards again.
    memory: Vec<T>,
    /// The count of values the answer holds.
    kept: usize,
}

impl<T: Element> Guarded<T> {
    /// `new` draws the buffer of `kept` answers and their guards from `rng`.
    pub fn new(rng: &mut Rng, kept: usize) -> Guarded<T> {
        let memory: Vec<T> = (0..2 * GUARDS + kept).map(|_| T::random(rng)).collect();
        Guarded {
            before: memory.clone(),
            memory,
            kept,
        }
    }

    /// `answers` returns the `K` values into which the listing writes the answer of the listing,
    /// which stand between the two guards. The count that a check asks for is the count that the
    /// function of the check answers with.
    pub fn answers<const K: usize>(&mut self) -> &mut [T; K] {
        assert_eq!(K, self.kept, "the answer holds {} values", self.kept);
        let window: &mut [T] = &mut self.memory[GUARDS..GUARDS + K];
        window
            .try_into()
            .expect("the window of the buffer holds the answer")
    }

    /// `windows` returns the `count` answers of `K` values the methods of a multi
    /// form write back to back, as one slice of arrays.
    pub fn windows<const K: usize>(&mut self, count: usize) -> &mut [[T; K]] {
        assert_eq!(
            count * K,
            self.kept,
            "the answers of the multi hold {} values",
            self.kept
        );
        let window: &mut [T] = &mut self.memory[GUARDS..GUARDS + count * K];
        window.as_chunks_mut::<K>().0
    }

    /// `first_moved` returns the index within the buffer of the first guard value that a call
    /// changed, and nothing when every guard value still holds what the draw left.
    pub fn first_moved(&self) -> Option<usize> {
        let answers = GUARDS..GUARDS + self.kept;
        first_moved(&self.before, &self.memory, std::slice::from_ref(&answers))
    }

    /// `between` returns the values between the two guards, which are the ones the
    /// listing was given to write.
    pub fn between(&self) -> &[T] {
        &self.memory[GUARDS..GUARDS + self.kept]
    }

    /// `memory` returns the whole buffer, guards and answer included, for the message
    /// of the assertion that names a moved guard, and for a caller that names the
    /// spans a method is given to write.
    pub fn memory(&self) -> &[T] {
        &self.memory
    }
}

/// `Edge` is the edge of the committed room of a [`Pages`] that a slice stands against.
#[derive(Clone, Copy, Debug)]
pub enum Edge {
    /// `Edge::End` is the case where the slice ends at the last committed byte, so the slice has no
    /// committed byte behind the slice.
    End,
    /// `Edge::Start` is the case where the slice starts at the first committed byte, so the slice
    /// has no committed byte before the slice.
    Start,
}

/// `Pages` holds the storage of a check from the OS: a run of committed and writable pages, and
/// one page behind the pages that is reserved and never committed, so the processor faults on any
/// access to the reserved page. Nothing in the module touches the reserved page, so an array whose
/// block ends at the last committed byte has no readable byte beside the block.
pub struct Pages {
    base: *mut u8,
    /// `Pages::page_bytes` is the number of bytes of one page as the OS sizes the page. A guard
    /// reserves whole pages, so the last committed byte ends a page, which is what keeps an aligned
    /// block whole.
    page_bytes: usize,
    /// `Pages::room_bytes` is the number of bytes that the guard commits and hands out.
    room_bytes: usize,
    /// The bytes of the reserved page in front of the committed room, or zero when the
    /// room starts where the OS handed the range over.
    guard_bytes: usize,
}

impl Pages {
    /// `reserve` takes one committed page and the reserved page behind the page.
    pub fn reserve() -> Pages {
        Pages::reserve_room(1)
    }

    /// `reserve_room` takes the `room` bytes as whole committed pages, with the reserved page
    /// behind the pages. An array longer than one page needs `reserve_room`: a block of that length
    /// does not fit beside the one page, and a block that ends anywhere but at the last committed
    /// byte has a committed byte beside the block.
    pub fn reserve_room(room: usize) -> Pages {
        Pages::lay(room, false)
    }

    /// `reserve_room_after_a_guard_page` is [`Pages::reserve_room`] with a reserved page in front
    /// of the room as well. A block that starts at the first committed byte then has no committed
    /// byte before the block, which is what a read of one value before the start of the block needs
    /// to fault on.
    pub fn reserve_room_after_a_guard_page(room: usize) -> Pages {
        Pages::lay(room, true)
    }

    /// `reserve_beside` takes the room of `length` values of `T`, with a reserved page at `edge` of
    /// the room: behind the room for [`Edge::End`], and in front of the room as well for
    /// [`Edge::Start`]. [`Pages::slice_at`] of the same edge lays the values at the edge.
    pub fn reserve_beside<T>(length: usize, edge: Edge) -> Pages {
        let bytes = length * std::mem::size_of::<T>();
        match edge {
            Edge::End => Pages::reserve_room(bytes),
            Edge::Start => Pages::reserve_room_after_a_guard_page(bytes),
        }
    }

    /// `slice_at` returns the `length` values of `T` that stand against `edge` of the committed
    /// room, so the slice has no committed byte beside the slice at the edge. A room of
    /// [`Pages::reserve_beside`] has a reserved page at the edge.
    pub fn slice_at<T>(&mut self, length: usize, edge: Edge) -> &mut [T] {
        let bytes = length * std::mem::size_of::<T>();
        assert!(
            bytes <= self.room_bytes,
            "{length} values of {} do not fit the committed room",
            std::any::type_name::<T>(),
        );
        let start = match edge {
            Edge::End => self.writable_end() - bytes,
            Edge::Start => self.writable_start(),
        };
        // SAFETY: the slice covers committed bytes of the object alone. The slice starts a whole
        // count of values from a page boundary, and nothing else reaches the storage of the object
        // while the borrow lasts.
        unsafe { std::slice::from_raw_parts_mut(start as *mut T, length) }
    }

    /// `lay` reserves the pages and commits the room of the pages. The last page of the range keeps
    /// no permission, and the first page does when `guard_before` says so.
    fn lay(room: usize, guard_before: bool) -> Pages {
        let page_bytes = os::page_bytes();
        let pages = room.div_ceil(page_bytes).max(1);
        let room_bytes = pages * page_bytes;
        let guard_bytes = usize::from(guard_before) * page_bytes;
        let base = os::reserve_pages(page_bytes, pages + 1 + usize::from(guard_before));
        // SAFETY: the OS chose the address of the range, which is whole pages long, and the room of
        // the range starts one page in when the page was reserved as well.
        let room_start = unsafe { base.add(guard_bytes) };
        os::make_writable(room_start, room_bytes);
        Pages {
            base,
            page_bytes,
            room_bytes,
            guard_bytes,
        }
    }

    /// `room_bytes` returns the count of bytes that the guard commits, which is the room that an
    /// array of a check has.
    pub fn room_bytes(&self) -> usize {
        self.room_bytes
    }

    /// `writable_start` returns the address of the first byte that the object may hold.
    pub fn writable_start(&self) -> usize {
        self.base as usize + self.guard_bytes
    }

    /// `writable_end` returns the address one past the last byte that the object may hold, which is
    /// the address that no access may reach.
    pub fn writable_end(&self) -> usize {
        self.writable_start() + self.room_bytes
    }

    /// `fill` puts `value` in every value of the committed room, so that a byte the
    /// listing leaves alone keeps the answer of the check and not the zero the OS gave
    /// the fresh page.
    pub fn fill<T: Copy>(&self, value: T) {
        // SAFETY: the committed room of the object belongs to nobody else while a check runs, and
        // the room holds that many `T` values.
        unsafe {
            std::slice::from_raw_parts_mut(
                self.writable_start() as *mut T,
                self.room_bytes / std::mem::size_of::<T>(),
            )
            .fill(value);
        }
    }

    /// `untouched_outside` returns the offset within the committed room of the first `T` that
    /// stands outside every block of `written` and no longer holds `value`, and nothing when every
    /// such value still holds `value`. A listing that wrote the answer alone and no byte beside the
    /// answer leaves every such value as the fill wrote the value. The blocks are addresses, as
    /// [`Pages::block_start`] and [`Pages::writable_end`] give the addresses.
    pub fn untouched_outside<T: Copy + PartialEq>(
        &self,
        written: &[Range<usize>],
        value: T,
    ) -> Option<usize> {
        let bytes_of_one = std::mem::size_of::<T>();
        // SAFETY: the bytes of the committed room belong to the object, which the fill put `value`
        // into and nothing else holds while a listing runs.
        let page = unsafe {
            std::slice::from_raw_parts(
                self.writable_start() as *const T,
                self.room_bytes / bytes_of_one,
            )
        };
        page.iter().enumerate().find_map(|(at, &held)| {
            let address = self.writable_start() + at * bytes_of_one;
            (held != value && !written.iter().any(|block| block.contains(&address))).then_some(at)
        })
    }

    /// `check_sort` copies `input`, the values of a `shape`, to `edge` of the room and asks `sort`
    /// to sort the copy in `order`. The answer has to be the answer of the reference sort. An
    /// access past the edge stops the run on the reserved page, and a write beside the slice on the
    /// other side changes a byte of the fill. `sort` returns whether the sort takes the length.
    pub fn check_sort<T: Element>(
        &mut self,
        edge: Edge,
        shape: &str,
        input: &[T],
        order: Order,
        sort: impl FnOnce(&mut [T], Order) -> bool,
    ) {
        const FILL: u8 = 0xA5;
        let (count, name) = (input.len(), std::any::type_name::<T>());
        let what =
            format!("{count} {shape} values of {name} in {order:?} at the {edge:?} of the room");
        self.fill(FILL);
        let values = self.slice_at::<T>(input.len(), edge);
        values.copy_from_slice(input);
        assert!(sort(values, order), "the sort takes no {what}");
        assert!(
            agree(values, &expected(input, order)),
            "{what} (seed {SEED:#X}):\ninput  {input:?}\nresult {values:?}"
        );
        let start = values.as_ptr().addr();
        let written = start..start + size_of_val(values);
        let beside = self.untouched_outside::<u8>(&[written], FILL);
        assert_eq!(
            beside, None,
            "a byte beside {what} changed (seed {SEED:#X})"
        );
    }

    /// `block_start` returns the address at which [`Pages::at_the_end`] puts the block of the type.
    /// The committed bytes before the address have to stay as the fill left the bytes.
    pub fn block_start<T>(&self) -> usize {
        self.writable_end() - std::mem::size_of::<T>()
    }

    /// `at_the_end` returns the aligned object of `T` whose block ends at the last committed byte
    /// of the guard, which is where no access beside the block can go unnoticed. The block of an
    /// aligned object is a whole count of blocks long, and a page is a whole count of blocks too,
    /// so the object starts at an address that the alignment of the type allows.
    pub fn at_the_end<T>(&mut self) -> &mut T {
        let start = self.block_start::<T>();
        assert_eq!(
            start % 64,
            0,
            "the block that ends the committed room does not start at a 64-byte boundary",
        );
        // SAFETY: the block ends at the last committed byte of the object and is whole blocks long,
        // so the block covers committed memory alone, and nothing else holds the storage of the
        // object while a listing runs.
        unsafe { &mut *(start as *mut T) }
    }
}

impl Drop for Pages {
    fn drop(&mut self) {
        os::release(
            self.base,
            self.room_bytes + self.page_bytes + self.guard_bytes,
        );
    }
}

/// The calls of the Windows memory manager that lays such a guard: reserve the
/// address range, commit the pages to hand out, and release the range when the check
/// is done.
#[cfg(windows)]
mod os {
    unsafe extern "system" {
        fn VirtualAlloc(
            address: *mut u8,
            size: usize,
            allocation_type: u32,
            protect: u32,
        ) -> *mut u8;
        fn VirtualFree(address: *mut u8, size: usize, free_type: u32) -> i32;
    }

    const MEM_COMMIT: u32 = 0x0000_1000;
    const MEM_RESERVE: u32 = 0x0000_2000;
    const MEM_RELEASE: u32 = 0x0000_8000;
    const PAGE_NOACCESS: u32 = 0x01;
    const PAGE_READWRITE: u32 = 0x04;

    /// The bytes of one page of the Windows memory manager, whatever the machine.
    pub(super) fn page_bytes() -> usize {
        4096
    }

    pub(super) fn reserve_pages(page_bytes: usize, pages: usize) -> *mut u8 {
        // SAFETY: the OS chooses the address, the size is the whole count of pages, and
        // a reserved page answers no access at all.
        let base = unsafe {
            VirtualAlloc(
                std::ptr::null_mut(),
                pages * page_bytes,
                MEM_RESERVE,
                PAGE_NOACCESS,
            )
        };
        assert!(
            !base.is_null(),
            "the OS gave no room for the pages of the guard: {}",
            std::io::Error::last_os_error()
        );
        base
    }

    pub(super) fn make_writable(base: *mut u8, room_bytes: usize) {
        // SAFETY: base names the first of the reserved pages, and only the room that the caller
        // asked for is committed, so the page behind the room keeps no permission.
        let committed = unsafe { VirtualAlloc(base, room_bytes, MEM_COMMIT, PAGE_READWRITE) };
        assert_eq!(
            committed,
            base,
            "the room of the guard was not committed: {}",
            std::io::Error::last_os_error()
        );
    }

    pub(super) fn release(base: *mut u8, _bytes: usize) {
        // SAFETY: base names the range that the module reserved, and MEM_RELEASE gives back the
        // whole range at once, so the size is left at zero.
        let freed = unsafe { VirtualFree(base, 0, MEM_RELEASE) };
        assert_ne!(freed, 0, "the pages of the guard were not released");
    }
}

/// The calls of a POSIX kernel that lays the same guard: `mmap` takes the two pages
/// with no permission, and `mprotect` hands the first one back writable.
#[cfg(unix)]
mod os {
    unsafe extern "C" {
        fn mmap(
            address: *mut u8,
            size: usize,
            protection: i32,
            flags: i32,
            descriptor: i32,
            offset: i64,
        ) -> *mut u8;
        fn mprotect(address: *mut u8, size: usize, protection: i32) -> i32;
        fn munmap(address: *mut u8, size: usize) -> i32;
        fn sysconf(name: i32) -> i64;
    }

    const PROT_NONE: i32 = 0;
    const PROT_READ: i32 = 0x1;
    const PROT_WRITE: i32 = 0x2;
    const MAP_PRIVATE: i32 = 0x02;
    /// The flag of memory without a file. The kernel of Apple has another number for the
    /// flag, and for the name below, than Linux has.
    const MAP_ANONYMOUS: i32 = if cfg!(target_vendor = "apple") {
        0x1000
    } else {
        0x20
    };
    /// The name that `sysconf` answers with the bytes of one page. The kernel chooses the
    /// size: 4096 bytes, 16 KiB or 64 KiB.
    const SC_PAGESIZE: i32 = if cfg!(target_vendor = "apple") {
        29
    } else {
        30
    };

    /// `page_bytes` returns the number of bytes of one page as the kernel sizes the page. An Arm
    /// kernel may size a page at 64 KiB, which is why the guard asks instead of trusting a
    /// constant.
    pub(super) fn page_bytes() -> usize {
        // SAFETY: `sysconf` reads no memory of the caller, and the kernel answers the name
        // `SC_PAGESIZE` with the size of a page. An unknown name would get the answer -1.
        let bytes = unsafe { sysconf(SC_PAGESIZE) };
        assert!(
            bytes >= 64 && (bytes as usize).is_multiple_of(64),
            "the OS reports a page that is not a whole count of 64-byte blocks: {bytes}",
        );
        bytes as usize
    }

    pub(super) fn reserve_pages(page_bytes: usize, pages: usize) -> *mut u8 {
        // SAFETY: the OS chooses the address, and the length is the whole count of pages of private
        // anonymous memory. PROT_NONE leaves every page without any permission until the check asks
        // for the page.
        let base = unsafe {
            mmap(
                std::ptr::null_mut(),
                pages * page_bytes,
                PROT_NONE,
                MAP_PRIVATE | MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert!(
            !base.is_null() && base as isize != -1,
            "the OS gave no room for the pages of the guard: {}",
            std::io::Error::last_os_error()
        );
        base
    }

    pub(super) fn make_writable(base: *mut u8, room_bytes: usize) {
        // SAFETY: base names the first of the mapped pages, and only the room that the caller asked
        // for is made writable, so the page behind the room keeps PROT_NONE.
        let made = unsafe { mprotect(base, room_bytes, PROT_READ | PROT_WRITE) };
        assert_eq!(
            made,
            0,
            "the room of the guard was not made writable: {}",
            std::io::Error::last_os_error()
        );
    }

    pub(super) fn release(base: *mut u8, bytes: usize) {
        // SAFETY: base names the pages that the module mapped.
        let freed = unsafe { munmap(base, bytes) };
        assert_eq!(freed, 0, "the pages of the guard were not released");
    }
}

#[cfg(test)]
mod tests {
    use std::process::Command;

    use super::*;

    /// The two reads of a block find a changed value beside the block, and pass over a value
    /// that changed inside the block.
    #[test]
    fn a_write_beside_an_answer_is_found() {
        let (before, written) = ([1_u32, 2, 3, 4], 1..3);
        for at in 0..before.len() {
            let mut after = before;
            after[at] = 0;
            let moved = first_moved(&before, &after, std::slice::from_ref(&written));
            assert_eq!(moved, (!written.contains(&at)).then_some(at));
        }
        let mut buffer = Guarded::<u32>::new(&mut Rng::new(SEED), 2);
        for value in buffer.answers::<2>() {
            *value = !*value;
        }
        assert_eq!(buffer.first_moved(), None);
        for at in [GUARDS + 2, GUARDS - 1] {
            buffer.memory[at] = !buffer.memory[at];
            assert_eq!(buffer.first_moved(), Some(at));
        }
    }

    /// `read_past` reads the value beside a slice that stands against `edge` of a room.
    fn read_past(edge: Edge) {
        let mut pages = Pages::reserve_beside::<u64>(8, edge);
        let values = pages.slice_at::<u64>(8, edge).as_ptr();
        let beside = match edge {
            Edge::End => values.wrapping_add(8),
            Edge::Start => values.wrapping_sub(1),
        };
        // SAFETY: none. The address stands on the reserved page, and the check is that the
        // process ends here.
        let value = unsafe { beside.read_volatile() };
        panic!("the reserved page holds {value}");
    }

    #[test]
    #[ignore = "reads a reserved page on purpose, which stops the process"]
    fn a_read_past_the_end() {
        read_past(Edge::End);
    }

    #[test]
    #[ignore = "reads a reserved page on purpose, which stops the process"]
    fn a_read_before_the_start() {
        read_past(Edge::Start);
    }

    /// The reserved page stops a process that reads one value past an edge, which is what every
    /// check of a room rests on. Each read runs in a process that the check starts, and that
    /// process ends before the test harness prints a result.
    #[test]
    fn an_access_past_an_edge_stops_the_process() {
        let program = std::env::current_exe().expect("the test program has a path");
        for name in ["a_read_past_the_end", "a_read_before_the_start"] {
            let name = format!("guard::tests::{name}");
            let run = Command::new(&program)
                .args(["--ignored", "--exact", &name])
                .output();
            let run = run.expect("the test program starts");
            let text = String::from_utf8_lossy(&run.stdout);
            assert!(
                text.contains("running 1 test"),
                "{name} did not run: {text}"
            );
            let ended = !run.status.success() && !text.contains("test result");
            assert!(ended, "{name} came back: {text}");
        }
    }
}
