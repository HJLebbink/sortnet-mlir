//! What the program asks the kernel for. The sandbox reads each program's calls off its binary and
//! kills the program on any other, so every call here goes through one `svc` that follows a constant
//! number. The list of the `sort` it replaces is `close`, `exit_group`, `fstat`, `openat2`, `read`
//! and `write`. This program makes five of those six: it never asks `fstat`, because it reads a file
//! operand with `openat2` and lets a failed `read` name a folder.
//!
//! The file access is read-only: `openat2` is asked with `O_RDONLY`, and the only `write` is of the
//! answer to descriptor 1 and of a word about the run to descriptor 2.
#![allow(unsafe_code)]

use core::arch::asm;

const CLOSE: u64 = 57;
const READ: u64 = 63;
const WRITE: u64 = 64;
const EXIT_GROUP: u64 = 94;
const OPENAT2: u64 = 437;

/// The folder a name is read from when the name is already a whole path.
pub(crate) const AT_FDCWD: u64 = -100i64 as u64;

/// The most bytes a name handed to `openat2` may hold, which is the length the kernel reads a path
/// to. `PATH_MAX` of this kernel.
pub(crate) const NAME: usize = 4096;

/// The kernel answer for a name the kernel cannot hold, which no call of this program gives back
/// because it refuses such a name before it asks.
pub(crate) const ENAMETOOLONG: i32 = 36;

/// Always inlined, so that each `svc` follows a constant call number: the sandbox reads a program's
/// calls off its binary and kills the program on any other.
///
/// The asm names every register the call may disturb. Linux discards the SVE state on a system call:
/// the bits of `z0` to `z31` above the low 128, and the predicate registers. Built for a core with
/// SVE2, the compiler may keep a vector or a predicate in them across this call, and without the
/// declaration the program loses the upper lanes of that vector. `v8` to `v15` are listed too,
/// because the ABI keeps only their low 64 bits across a call.
///
/// # Safety
///
/// The arguments must be valid for system call `nr`.
#[inline(always)]
unsafe fn call(nr: u64, a: u64, b: u64, c: u64, d: u64) -> i64 {
    let out: i64;
    // SAFETY: the caller guarantees that the four arguments are the arguments of system call `nr`,
    // and that the buffers they point at are writable by the kernel.
    unsafe {
        asm!("svc #0", in("x8") nr, inlateout("x0") a => out, in("x1") b, in("x2") c, in("x3") d,
        clobber_abi("C"), out("v8") _, out("v9") _, out("v10") _, out("v11") _,
        out("v12") _, out("v13") _, out("v14") _, out("v15") _, options(nostack))
    };
    out
}

/// Open `path` for reading, through `openat2`. The error is the kernel's own number, which is the
/// number the run names in its word about a file it could not read.
pub(crate) fn open(path: &[u8]) -> Result<i32, i32> {
    if path.len() >= NAME {
        return Err(ENAMETOOLONG);
    }
    let mut name = [0u8; NAME];
    name[..path.len()].copy_from_slice(path);
    // `struct open_how`: flags, mode, resolve. The flags are O_RDONLY | O_CLOEXEC, so the
    // descriptor is closed on an exec and the file is asked for reading alone.
    let how: [u64; 3] = [0x80000, 0, 0];
    // SAFETY: `name` holds the bytes of `path` and ends in a zero byte the kernel reads a name at,
    // and `how` is the structure whose size is passed with its pointer.
    let fd = unsafe {
        call(
            OPENAT2,
            AT_FDCWD,
            name.as_ptr() as u64,
            how.as_ptr() as u64,
            24,
        )
    };
    i32::try_from(fd)
        .ok()
        .filter(|&fd| fd >= 0)
        .ok_or_else(|| errno_of(fd))
}

/// Hand `fd` back to the kernel, so that a run of many file operands does not run out of descriptors.
pub(crate) fn close(fd: i32) {
    // SAFETY: `close` takes one number, and every caller hands over a descriptor it opened itself.
    unsafe {
        call(CLOSE, fd as u64, 0, 0, 0);
    }
}

/// Fill `into` from `fd`, stopping at its end. The answer is the count of bytes that arrived, or the
/// kernel's own number for the run that must name what it could not read. A `read` that a signal
/// broke is asked again, which is the only retry this program makes.
pub(crate) fn read(fd: i32, into: &mut [u8]) -> Result<usize, i32> {
    loop {
        // SAFETY: the kernel writes at most `into.len()` bytes into `into`, which the caller owns.
        let n = unsafe {
            call(
                READ,
                fd as u64,
                into.as_mut_ptr() as u64,
                into.len() as u64,
                0,
            )
        };
        // -4 is EINTR: ask again.
        if n != -4 {
            return usize::try_from(n).map_err(|_| errno_of(n));
        }
    }
}

/// Write every byte of `bytes` to `fd`, asking again for the bytes a short write left out. A write
/// that answers nothing ends the run, because an answer that cannot be written has no other word.
pub(crate) fn write(fd: i32, mut bytes: &[u8]) {
    while !bytes.is_empty() {
        // SAFETY: the kernel reads `bytes` and writes none of it.
        let n = unsafe {
            call(
                WRITE,
                fd as u64,
                bytes.as_ptr() as u64,
                bytes.len() as u64,
                0,
            )
        };
        if n <= 0 {
            exit(2);
        }
        bytes = &bytes[n as usize..];
    }
}

/// End the run with `code`, which is the status the shell of the sandbox sees.
pub(crate) fn exit(code: i32) -> ! {
    // SAFETY: `exit_group` takes one number and does not return, so `udf` is never reached.
    unsafe {
        call(EXIT_GROUP, code as u64, 0, 0, 0);
        asm!("udf #0", options(noreturn))
    }
}

/// The kernel's own number of a failed call. A call answers `-errno` in the register its result
/// comes in, and a value that is no error number is named by [`ENAMETOOLONG`], the one error this
/// file answers without a call.
fn errno_of(got: i64) -> i32 {
    match i32::try_from(-got) {
        Ok(errno) if errno > 0 => errno,
        _ => ENAMETOOLONG,
    }
}
