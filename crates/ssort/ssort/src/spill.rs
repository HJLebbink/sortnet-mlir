//! The moment the reference asks for the folder of its temporary files.
//!
//! The reference reads its inputs through buffers that grow, and it asks for its folder at
//! the first moment a filled buffer has to be handed to another read. When the inputs end
//! inside its first two reads, no file is ever written and the folder is never asked for,
//! even when the name of `-T` stands for a folder that is not there. A run that has to ask
//! for the folder ends with the words of the folder that refused it, so this one answer
//! decides the status and the words of a whole run.
//!
//! The reads are those of `read_write_loop` and `read_to_buffer` of `chunks.rs` in
//! `uu_sort` 0.10.0 (commit 28b6856d, MIT licence). A read starts at 8 KiB, or at the bytes
//! `-S` named when that is fewer, and adds 64 KiB at a time while its buffer is full. It
//! stops adding once the buffer holds as many bytes as `-S` names. Then it looks for the
//! terminators behind the bytes it read since it last looked: two of them end the read, and
//! fewer means another 64 KiB. The read ends the other way when the inputs have no byte
//! more, which is the answer that keeps every line in memory.
//!
//! The stream the reads walk is the inputs one behind the other, with a terminator behind
//! every input that wrote bytes and ended without one. A terminator the reference inserts
//! fills a byte of the buffer as much as one that stands in the input, so the buffer
//! positions are measured in the stream, while the bytes that are still to be read are the
//! ones the inputs hold.

use std::ffi::OsString;
use std::fs::{File, metadata};
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;

/// The bytes a buffer of the reference grows by at a time, which is `ALLOC_CHUNK_SIZE` of
/// `chunks.rs`.
const GROW: usize = 64 * 1024;

/// The bytes the first buffer of the reference starts at, which is `DEFAULT_BUF_SIZE` of
/// `ext_sort/threaded.rs`.
const START: usize = 8 * 1024;

/// The bytes a buffer named by `-S` keeps to itself, which is the bound `reader_writer` of
/// `ext_sort/threaded.rs` holds every request to.
const MOST: usize = 512 * 1024 * 1024;

/// The bytes a buffer of a run without `-S` is never held below, which is the floor the
/// reference puts under a budget it worked out for itself. [`buffer`] lifts every budget
/// under the floor to it, so such a budget stands at the floor whatever the memory of the
/// machine says.
pub(crate) const FLOOR: usize = 8 * 1024 * 1024;

/// The bytes one look at a file reads. A terminator stands within a line of the end of a
/// window more often than not, so a look costs one read.
const WINDOW: usize = 8 * 1024;

/// The name the system gives to the standard input of this process, which is a file the
/// bytes on it can be looked at again from, when a shell put a file there.
const STDIN: &str = "/dev/stdin";

/// Whether the reference reaches the folder of its temporary files.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Reached {
    /// The reference ends its first two reads at the end of the inputs and keeps every line.
    Stays,
    /// The reference ends both of its reads with a buffer still full, and asks for its folder.
    Spills,
    /// The bytes of one input are not to be had before the run reads them, so the answer
    /// cannot be given. The run takes the path that reads, and the folder is asked for where
    /// that path comes to need one: the reader of the first run plays the two reads of the
    /// reference itself, in [`sortnet_extsort::Reads`], and asks where they end full.
    Unknown,
}

/// One input of the run, as the stream of the reference shows it.
struct Part {
    /// The file the bytes of this input can be looked at in again.
    file: File,
    /// The stream index of the first byte of this input.
    start: usize,
    /// The count of bytes this input holds.
    bytes: usize,
    /// Whether the reference puts a terminator behind the last line of this input.
    inserted: bool,
}

/// The stream of bytes the reference reads.
struct Stream {
    /// The inputs, in the order the reference reads them.
    parts: Vec<Part>,
    /// The byte that ends a line.
    terminator: u8,
    /// The bytes of input text together, without the terminators the reference inserts.
    text: usize,
    /// The bytes of the stream together, with them.
    whole: usize,
}

/// The terminators one look at the stream found.
struct Tail {
    /// The count of terminators found, which is never more than two.
    count: usize,
    /// The stream index of the last one.
    last: Option<usize>,
}

/// Where one read of the reference that filled its buffer ended.
struct End {
    /// The stream index just behind the last whole line of the read.
    cut: usize,
    /// The bytes the buffer held when the read ended.
    len: usize,
}

/// `buffer` returns the bytes one read of the reference may grow its buffer to. `bytes` are
/// those `-S` named, or those the inputs and the memory of the machine give when `-S` stands
/// absent, which `sizes::sizes` answers.
pub(crate) fn buffer(bytes: usize, named: bool) -> usize {
    let mut room = if bytes > MOST { bytes / 2 } else { bytes };
    if !named && room < FLOOR {
        room = FLOOR;
    }
    room
}

/// `reached` answers whether the reference reaches its folder of temporary files for `files`
/// read in buffers of `buffer` bytes.
pub(crate) fn reached(files: &[OsString], terminator: u8, buffer: usize) -> Reached {
    let Some(mut stream) = stream_of(files, terminator) else {
        return Reached::Unknown;
    };
    // The buffer of a read covers the stream from `base` to `base + len`. The `behind` bytes
    // at its front are the unfinished line of the read before it. `taken` counts the bytes of
    // input text that every read so far took from the inputs.
    let mut base = 0;
    let mut behind = 0;
    let mut taken = 0;
    for _ in 0..2 {
        let Some(end) = one_read(&mut stream, buffer, base, behind, taken) else {
            return Reached::Stays;
        };
        taken = stream.text_before(base + end.len);
        behind = end.len - (end.cut - base);
        base = end.cut;
    }
    Reached::Spills
}

/// `one_read` plays one read of the reference, and returns None when the inputs ended before
/// its buffer was full. `base` is the stream index of the first byte of the buffer, `behind`
/// are the bytes it already holds from the read before, and `taken` counts the bytes of input
/// text the reads so far took.
fn one_read(
    stream: &mut Stream,
    buffer: usize,
    base: usize,
    behind: usize,
    taken: usize,
) -> Option<End> {
    let mut len = behind.max(buffer.min(START));
    // The look for terminators starts where the last one ended, as `newline_search_offset`
    // of `read_to_buffer` does. `found` says that a look further back already saw one.
    let mut looked = 0;
    let mut found = false;
    loop {
        // Only the bytes of an input fill a buffer. The terminator the reference puts behind
        // an input that lacks one comes with the end of that input, which stops the read.
        if stream.text < taken + len - behind {
            return None;
        }
        if buffer > len {
            len += GROW;
            continue;
        }
        let tail = stream.tail(base + looked, base + len);
        looked = len;
        if tail.count > 0 {
            if found || tail.count > 1 {
                let last = tail.last.expect("a tail that found one names it");
                return Some(End { cut: last + 1, len });
            }
            found = true;
        }
        len += GROW;
    }
}

/// `stream_of` gathers `files` into the stream the reference reads, or None when the bytes of
/// one input are not to be had. A name that is not a file that is there belongs to the words
/// about that name, which a run answers before it fills a buffer.
fn stream_of(files: &[OsString], terminator: u8) -> Option<Stream> {
    let mut parts = Vec::with_capacity(files.len());
    let mut start = 0;
    let mut text = 0;
    for file in files {
        let name = if file == "-" {
            Path::new(STDIN)
        } else {
            Path::new(file)
        };
        let held = held_by(name)?;
        let mut open = File::open(name).ok()?;
        let inserted = held != 0 && !ends_with(&mut open, held, terminator)?;
        parts.push(Part {
            file: open,
            start,
            bytes: held,
            inserted,
        });
        start += held + usize::from(inserted);
        text += held;
    }
    Some(Stream {
        parts,
        terminator,
        text,
        whole: start,
    })
}

/// `held_by` returns the bytes `path` holds, or None when they are not to be had or the name
/// does not stand for a file.
fn held_by(path: &Path) -> Option<usize> {
    let meta = metadata(path).ok()?;
    if !meta.is_file() {
        return None;
    }
    usize::try_from(meta.len()).ok()
}

/// `ends_with` tells whether the last of the `bytes` of `file` is `terminator`, or None when
/// the byte cannot be read.
fn ends_with(file: &mut File, bytes: usize, terminator: u8) -> Option<bool> {
    let mut last = [0; 1];
    file.seek(SeekFrom::Start((bytes - 1) as u64)).ok()?;
    read_whole(file, &mut last).ok()?;
    Some(last[0] == terminator)
}

impl Stream {
    /// `text_before` returns the bytes of input text that stand before the stream index `at`,
    /// which leaves out the terminators the reference inserted.
    fn text_before(&self, at: usize) -> usize {
        let mut inserted = 0;
        for part in &self.parts {
            if part.inserted && part.start + part.bytes < at {
                inserted += 1;
            }
        }
        at - inserted
    }

    /// `tail` looks for terminators in the stream from `from` up to `to`. It counts at most
    /// two, which is all one look of the reference asks for, and names the last of them.
    fn tail(&mut self, from: usize, to: usize) -> Tail {
        let terminator = self.terminator;
        let mut count = 0;
        let mut last = None;
        let mut to = to.min(self.whole);
        for part in self.parts.iter_mut().rev() {
            if to <= from || count == 2 {
                break;
            }
            let behind = part.start + part.bytes;
            if part.inserted && behind >= from && behind < to {
                count += 1;
                last = Some(behind);
            }
            let high = to.min(part.start + part.bytes).max(part.start);
            let low = from.max(part.start);
            if high > low {
                let found = scan(&mut part.file, terminator, part.start, low, high);
                count = (count + found.count).min(2);
                if last.is_none() {
                    last = found.last;
                }
            }
            to = to.min(part.start);
        }
        Tail { count, last }
    }
}

/// `scan` looks at the bytes of one input from `low` up to `high`, from its last byte back,
/// and stops once it has the two terminators a look asks for. `base` is the stream index of
/// the first byte of the input, which is what turns an index of `file` into a stream index.
fn scan(file: &mut File, terminator: u8, base: usize, low: usize, high: usize) -> Tail {
    let mut count = 0;
    let mut last = None;
    let mut top = high;
    while top > low && count < 2 {
        let bottom = top.saturating_sub(WINDOW).max(low);
        let mut held = vec![0; top - bottom];
        if read_whole_at(file, (bottom - base) as u64, &mut held).is_err() {
            break;
        }
        let mut seen = held.len();
        while seen > 0 {
            seen -= 1;
            if held[seen] == terminator {
                count += 1;
                if last.is_none() {
                    last = Some(bottom + seen);
                }
                if count == 2 {
                    break;
                }
            }
        }
        top = bottom;
    }
    Tail { count, last }
}

/// `read_whole` fills `room` from where `file` stands and returns the bytes it took.
fn read_whole(file: &mut File, room: &mut [u8]) -> io::Result<usize> {
    let mut filled = 0;
    while filled < room.len() {
        match file.read(&mut room[filled..]) {
            Ok(0) => break,
            Ok(got) => filled += got,
            Err(source) if source.kind() == io::ErrorKind::Interrupted => continue,
            Err(source) => return Err(source),
        }
    }
    Ok(filled)
}

/// `read_whole_at` fills `room` from the byte `at` of `file`.
fn read_whole_at(file: &mut File, at: u64, room: &mut [u8]) -> io::Result<usize> {
    file.seek(SeekFrom::Start(at))?;
    read_whole(file, room)
}
