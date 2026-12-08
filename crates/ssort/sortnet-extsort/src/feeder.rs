//! The bytes of the inputs, handed over in whole buffers.
//!
//! One [`Feeder`] walks a list of [`Source`]s as one stream of lines. A source that
//! wrote bytes and ended without a terminator behind its last line gets one, which is
//! the byte `read_to_buffer` of `chunks.rs` in uutils inserts. Every line the caller
//! sees therefore ends with the terminator, except the last line of all, which the
//! writer terminates.
//!
//! The bytes of a compress program's pipe are filled by a thread of their own, so that
//! the programs behind the pipes of one merge pass run at the same time. See [`Ahead`].
//!
//! The first run of a sort is read by [`Feeder`] too. For an input whose size no one can
//! name before the run, [`Reads`] plays the two reads of the reference, and the run asks for
//! its folder of temporary files only where they say that the reference asks for one.

use std::ffi::{OsStr, OsString};
use std::fs::File;
use std::io::{self, ErrorKind, Read};
use std::path::PathBuf;
use std::process::Child;
use std::sync::mpsc::{Receiver, RecvError, SyncSender, sync_channel};

use memchr::{memchr_iter, memrchr};

use crate::Error;
use crate::Input;
use crate::Key;
use crate::compress;

/// The bytes one merge buffer holds, which is also the count of bytes a reader thread
/// fills before it hands the buffer over. The merge reads a line from a buffer, and the
/// cursor may start filling another one before the merge is done with that line.
pub(crate) const READ: usize = 64 * 1024;

/// The buffers one reader thread may have handed over that the merge has not taken yet,
/// which is how far the thread may run ahead of the merge. Two is what uutils hands over
/// per input in `merge_without_limit` of `merge.rs`; one was measured slower, because the
/// merge waits for a buffer its input's thread has yet to start filling.
const AHEAD: usize = 2;

/// The bytes of plain input the merge keeps between the threads of one batch: the buffers
/// in their channels, the ones the cursors stand in, and the ones being filled. Every
/// input is given an equal share of `OVERALL`, held above [`LEAST`] each and below
/// [`READ`], so that a merge of sixty-four inputs costs nearer what a merge of four costs
/// than sixty-four times what one input costs.
const OVERALL: usize = 16 * READ;

/// The smallest buffer one plain input of a merge reads. A buffer this small still holds
/// a few hundred short lines, which is what a cursor needs to stand on a line while the
/// thread of its input reads the next buffer. It is the size the reference reads per
/// input chunk in `merge_without_limit` of `merge.rs`.
const LEAST: usize = 8 * 1024;

/// `buffer_bytes` returns the bytes one buffer of a plain merge input holds. Up to
/// `OVERALL / READ` inputs, every input reads a whole buffer of [`READ`]; past that the
/// inputs share `OVERALL` bytes, held above [`LEAST`] each.
///
/// The bytes of a line, of its key and of its two bounds all live as long as the buffer,
/// so the buffer of an input is what decides what a merge of many inputs costs.
pub(crate) fn buffer_bytes(inputs: usize) -> usize {
    (OVERALL / inputs.max(1)).clamp(LEAST, READ)
}

/// The largest buffer whose lines a [`Prepared`] can name with 32-bit positions.
const INDEXABLE: usize = u32::MAX as usize;

/// The bytes of a source that a merge or a run reads.
///
/// The bytes of a compress program's pipe stand behind a box, so that the two kinds a
/// plain input is made of decide the size of the type. A feed is a field of [`Feeder`],
/// which is a field of every cursor of a merge, and the heap of a merge reads a cursor at
/// every level of its sift.
enum Bytes {
    /// An open file.
    File(File),
    /// Standard input.
    Stdin(io::Stdin),
    /// The bytes a compress program decompresses, with the process behind them.
    Pipe(Box<Pipe>),
    /// The state after the bytes were taken to close the source.
    Spent,
}

/// The bytes of a compress program's pipe, with the process that wrote them.
struct Pipe {
    /// The program itself, whose end the reader checks.
    child: Child,
    /// The program the caller named, for the error words.
    program: OsString,
    /// The thread that fills the buffers, which holds the reading end of the pipe.
    ahead: Ahead,
}

/// What one read of a source handed over.
struct Delivered {
    /// The count of bytes the read put into the buffer.
    count: usize,
    /// Whether those bytes end a whole line, which is what lets [`Feeder::fill`] stop
    /// without waiting for more bytes of the same source. Only the bytes that a thread of
    /// its own fills hand over a whole line at a time, so only they answer yes; a plain
    /// source is read until the buffer is full, and the answer is a constant then.
    whole_line: bool,
}

impl Bytes {
    /// `read` puts the bytes of the source behind the room the caller offers, and says what
    /// it handed over. Zero says that the source has no byte more.
    fn read(&mut self, room: &mut [u8]) -> io::Result<Delivered> {
        match self {
            Bytes::File(file) => file.read(room).map(|count| Delivered {
                count,
                whole_line: false,
            }),
            Bytes::Stdin(stdin) => stdin.read(room).map(|count| Delivered {
                count,
                whole_line: false,
            }),
            Bytes::Pipe(pipe) => pipe.ahead.read(room),
            Bytes::Spent => Ok(Delivered {
                count: 0,
                whole_line: false,
            }),
        }
    }
}

/// One source of bytes, with the temporary file to remove once they were read.
pub(crate) struct Feed {
    bytes: Bytes,
    /// The temporary file this feed reads, removed when the bytes end, as
    /// `finished_reading` of uutils does.
    path: Option<PathBuf>,
    /// The last byte this feed handed over, which says whether its last line stands
    /// without a terminator. `None` says it never handed over a byte, which is an empty
    /// input: no line, so nothing to terminate. The byte is kept here rather than read
    /// back out of the buffer, because the buffer of the caller moves between the reads.
    last: Option<u8>,
}

impl Feed {
    /// `finish` takes the end of the bytes: it removes the temporary file and asks
    /// whether the compress program that wrote them ended well.
    fn finish(&mut self) -> Result<(), Error> {
        if let Some(path) = self.path.take() {
            // The file may already be gone, which a race with the signal handler leaves.
            let _ = std::fs::remove_file(path);
        }
        let taken = std::mem::replace(&mut self.bytes, Bytes::Spent);
        match taken {
            Bytes::Pipe(pipe) => {
                // The thread that read the pipe handed over zero bytes only once the
                // program behind it let go of the pipe, so it has nothing left to write.
                let Pipe { child, program, .. } = *pipe;
                ended_well(child, &program)
            }
            Bytes::File(_) | Bytes::Stdin(_) | Bytes::Spent => Ok(()),
        }
    }
}

/// What the thread that fills the buffers of one input hands over.
pub(crate) enum Handed {
    /// One buffer of the input, whole, with the ends of its lines and their keys.
    Ready(Prepared),
    /// The read of the input failed with this failure of the system call.
    Refused(io::Error),
    /// The input has no byte more.
    Ended,
}

/// The lines of one buffer of an input, with the key of each one of them.
///
/// The thread that fills the buffers cuts a buffer behind the last terminator it holds, so
/// every line of it stands whole and the bytes of a line never move again: the merge reads
/// a line, the byte behind it and its key as three slices of this one buffer.
///
/// The positions of the lines and of the keys are 32 bits, the width the reference gives
/// its line positions too. A buffer that needs more for either hands over a read failure.
pub(crate) struct Prepared {
    /// The bytes of the lines. Every line but the last one of an input that does not end
    /// in the terminator is ended by it.
    bytes: Vec<u8>,
    /// Where each line ends, its terminator left out, in the order the lines stand. Both
    /// positions are 32 bits, the width the reference gives its line positions too.
    bounds: Vec<(u32, u32)>,
    /// The keys of the lines, one behind the other. Empty for the order that builds none.
    keys: Vec<u8>,
    /// Where each key of `keys` ends. The key behind a bound begins just after it.
    key_ends: Vec<u32>,
    /// Whether a terminator stands behind the last line.
    terminated: bool,
}

impl Prepared {
    /// `empty` is a buffer of no line, which is what a cursor holds before it has taken
    /// the first buffer of its input.
    pub(crate) fn empty() -> Prepared {
        Prepared {
            bytes: Vec::new(),
            bounds: Vec::new(),
            keys: Vec::new(),
            key_ends: Vec::new(),
            terminated: true,
        }
    }

    /// `lines` returns the count of lines the buffer holds.
    pub(crate) fn lines(&self) -> usize {
        self.bounds.len()
    }

    /// `line` returns the bytes of line `index`, its terminator left out.
    pub(crate) fn line(&self, index: usize) -> &[u8] {
        let (start, end) = self.bounds[index];
        &self.bytes[start as usize..end as usize]
    }

    /// `written` returns line `index` with the terminator behind it, or None when it has
    /// none, which only the last line of an input that does not end in the terminator can.
    pub(crate) fn written(&self, index: usize) -> Option<&[u8]> {
        let (start, end) = self.bounds[index];
        let without = index + 1 == self.bounds.len() && !self.terminated;
        (!without).then(|| &self.bytes[start as usize..=end as usize])
    }

    /// `key` returns the key of line `index`.
    pub(crate) fn key(&self, index: usize) -> &[u8] {
        let end = self.key_ends[index] as usize;
        let start = match index.checked_sub(1) {
            Some(before) => self.key_ends[before] as usize,
            None => 0,
        };
        &self.keys[start..end]
    }
}

/// The room the buffers of one input have needed so far, which is what the buffer after
/// them asks the allocator for before a byte of it is written.
#[derive(Clone, Copy, Default)]
struct Room {
    /// The lines of the last buffer.
    lines: usize,
    /// The bytes the keys of the last buffer filled.
    keys: usize,
}

/// `split_lines` records where every line of `bytes` ends and, when `build` builds one,
/// the key of every line. One pass of `memchr` over the bytes answers all the lines of a
/// buffer at once, where a search per line would call `memchr` over a few bytes each time.
/// `build` is given the key buffer to write behind the keys before it, which is why no key
/// is copied on its way to the merge.
///
/// The room for the lines, their bounds and their keys is asked for before any of them is
/// written, from the counts `room` holds of the last buffer of the same input. A buffer that
/// needs more grows by doubling from there, so a steady input asks the allocator once per
/// buffer instead of once per doubling. `room` is left holding what this buffer needed.
///
/// `false` says that a key grew past the 32-bit positions that name the lines of a
/// `Prepared`.
fn split_lines(
    bytes: &[u8],
    terminator: u8,
    build: Key<'_>,
    bounds: &mut Vec<(u32, u32)>,
    keys: &mut Vec<u8>,
    key_ends: &mut Vec<u32>,
    room: &mut Room,
) -> bool {
    let mut start = 0usize;
    bounds.reserve(room.lines);
    for found in memchr_iter(terminator, bytes) {
        bounds.push((start as u32, found as u32));
        start = found + 1;
    }
    if start < bytes.len() {
        // The bytes end with a line the terminator never closed: the last line of an input
        // that does not end in the terminator, which is the only line that can.
        bounds.push((start as u32, bytes.len() as u32));
    }
    room.lines = bounds.len();
    let Some(build) = build else {
        return true;
    };
    key_ends.reserve(room.lines);
    keys.reserve(bytes.len().max(room.keys));
    for &(start, end) in bounds.iter() {
        build(&bytes[start as usize..end as usize], keys);
        let Ok(ended) = u32::try_from(keys.len()) else {
            return false;
        };
        key_ends.push(ended);
    }
    room.keys = keys.len();
    true
}

/// The bytes of a compress program's pipe, filled by a thread of its own.
///
/// The thread blocks on the pipe alone, fills a buffer of [`READ`] bytes, and hands the
/// whole buffer over a bounded channel. The thread that merges therefore blocks only on a
/// buffer this thread already filled, which is what lets the programs behind the pipes of
/// one merge pass run at the same time instead of one after another.
struct Ahead {
    /// The buffers the thread filled.
    filled: Receiver<Handed>,
    /// The bytes handed over now.
    bytes: Vec<u8>,
    /// Where `bytes` was read to, which is the count of its bytes still to hand over.
    at: usize,
    /// Whether a terminator ends `bytes`, which the thread said when it handed them over.
    ends_line: bool,
}

impl Ahead {
    /// `start` reads `source` on a thread of its own, which owns the reading end until the
    /// bytes end. `terminator` is the byte between two lines, which is where the thread cuts
    /// a buffer. The thread hands back the bytes it read and no more, so it builds no key:
    /// the merge reads these bytes itself. `Err` is the answer of a system that refuses the
    /// thread.
    fn start<R>(source: R, terminator: u8) -> io::Result<Ahead>
    where
        R: Read + Send + 'static,
    {
        let (sender, filled) = sync_channel(AHEAD);
        let build: Key<'static> = None;
        std::thread::Builder::new()
            .name("extsort-read".to_owned())
            .spawn(move || fill_buffers(source, None, terminator, build, READ, sender))?;
        Ok(Ahead {
            filled,
            bytes: Vec::new(),
            at: 0,
            ends_line: false,
        })
    }

    /// `read` fills `room` with the bytes of the pipe, waiting for a buffer that the
    /// thread filled. Zero says that the pipe has no byte more. The bytes handed over end a
    /// whole line only when all of them go to the caller: a buffer holds many lines, and the
    /// bytes behind the last one of them are not the caller's yet.
    fn read(&mut self, room: &mut [u8]) -> io::Result<Delivered> {
        while self.at == self.bytes.len() {
            match self.filled.recv() {
                Ok(Handed::Ready(filled)) => {
                    let Prepared {
                        bytes, terminated, ..
                    } = filled;
                    self.bytes = bytes;
                    self.at = 0;
                    self.ends_line = terminated;
                }
                Ok(Handed::Refused(source)) => return Err(source),
                Ok(Handed::Ended) => {
                    return Ok(Delivered {
                        count: 0,
                        whole_line: false,
                    });
                }
                // The thread ended without saying anything about its bytes, which it can
                // only do once it handed them all over. Nothing more can come.
                Err(RecvError) => {
                    return Ok(Delivered {
                        count: 0,
                        whole_line: false,
                    });
                }
            }
        }
        let rest = self.bytes.len() - self.at;
        let take = room.len().min(rest);
        room[..take].copy_from_slice(&self.bytes[self.at..self.at + take]);
        self.at += take;
        Ok(Delivered {
            count: take,
            whole_line: take == rest && self.ends_line,
        })
    }
}

/// `fill_buffers` fills buffers of `room` bytes from `source` and hands each whole buffer
/// over, until the source has no byte more or the bytes are no longer wanted. Each buffer is
/// cut behind the last `terminator` it holds and the bytes behind that go to the buffer
/// after, which is what `read_to_buffer` of `chunks.rs` in uutils does with the separator: a
/// line never stands across two buffers, so the merge has a whole line to stand on as soon
/// as it has any bytes of an input, instead of waiting for the whole of it. Only a line
/// without a terminator in sight makes a buffer longer than `room`.
///
/// The lines of a buffer are split and keyed before it goes over, so that the thread which
/// merges the inputs compares the bytes it was given and asks nothing of a collation. The
/// `remove` path of a temporary file goes once its bytes ended, as `finished_reading` of
/// uutils does. The program behind a pipe is no longer its business: whoever reads the
/// buffers asks the program how it ended.
///
/// A line longer than [`INDEXABLE`] bytes ends the read with a failure, because no position
/// of such a line fits the 32 bits that name the lines of a `Prepared`.
pub(crate) fn fill_buffers<R>(
    mut source: R,
    remove: Option<PathBuf>,
    terminator: u8,
    build: Key<'_>,
    room: usize,
    filled: SyncSender<Handed>,
) where
    R: Read,
{
    // The bytes of the line that no terminator closed yet, which belong to the buffer
    // after the one being filled.
    let mut behind: Vec<u8> = Vec::new();
    let mut sized = Room::default();
    loop {
        let mut bytes = vec![0u8; room + behind.len()];
        bytes[..behind.len()].copy_from_slice(&behind);
        let mut read = behind.len();
        behind.clear();
        let (cut, ended) = loop {
            if read >= room
                && let Some(last) = memrchr(terminator, &bytes[..read])
            {
                behind.extend_from_slice(&bytes[last + 1..read]);
                break (last + 1, false);
            }
            if read == bytes.len() {
                // Only a line that no terminator closes asks for this, which is also the
                // only thing that lets a buffer pass `room`: it doubles, as `Feeder::grow`
                // of a cursor that reads its own bytes does.
                bytes.resize(bytes.len() * 2, 0);
            }
            match source.read(&mut bytes[read..]) {
                Ok(0) => break (read, true),
                Ok(more) => read += more,
                Err(source) if source.kind() == ErrorKind::Interrupted => {}
                Err(source) => {
                    let _ = filled.send(Handed::Refused(source));
                    return;
                }
            }
        };
        if cut > 0 {
            bytes.truncate(cut);
            let mut prepared = Prepared::empty();
            prepared.terminated = bytes.last() == Some(&terminator);
            let named = bytes.len() <= INDEXABLE
                && split_lines(
                    &bytes,
                    terminator,
                    build,
                    &mut prepared.bounds,
                    &mut prepared.keys,
                    &mut prepared.key_ends,
                    &mut sized,
                );
            if !named {
                let too_long = io::Error::new(
                    ErrorKind::InvalidInput,
                    "input holds a line longer than the merge can name",
                );
                let _ = filled.send(Handed::Refused(too_long));
                return;
            }
            prepared.bytes = bytes;
            if filled.send(Handed::Ready(prepared)).is_err() {
                return;
            }
        }
        if ended {
            break;
        }
    }
    if let Some(path) = remove {
        // The file may already be gone, which a race with the signal handler leaves.
        let _ = std::fs::remove_file(path);
    }
    let _ = filled.send(Handed::Ended);
}

/// The buffers one input has waiting, which its cursor takes one at a time.
///
/// The thread that merges never reads such an input itself: it waits for a buffer that the
/// thread filling this input already read, split and keyed.
pub(crate) struct Filled {
    /// The buffers the thread filled.
    filled: Receiver<Handed>,
    /// The input the buffers came from, for the words of a read that failed.
    path: Option<PathBuf>,
    /// Whether the input has no buffer more, which no later wait answers again.
    ended: bool,
}

impl Filled {
    /// `next` waits for the buffer behind the one it last gave, and None once the input has
    /// no byte more. `Err` is the read of the input failing.
    pub(crate) fn next(&mut self) -> Result<Option<Prepared>, io::Error> {
        if self.ended {
            return Ok(None);
        }
        match self.filled.recv() {
            Ok(Handed::Ready(prepared)) => Ok(Some(prepared)),
            Ok(Handed::Refused(source)) => Err(source),
            Ok(Handed::Ended) | Err(RecvError) => {
                // A thread that ended without saying anything about its bytes can only do
                // so once it handed them all over. Nothing more can come.
                self.ended = true;
                Ok(None)
            }
        }
    }

    /// `settle` takes every buffer the thread still has to give, which is what lets the
    /// thread end: one that is blocked on a full channel cannot see that nobody wants its
    /// buffers any more.
    pub(crate) fn settle(&mut self) {
        while !self.ended {
            let more = self.next().unwrap_or_default();
            if more.is_none() {
                return;
            }
        }
    }

    /// `refused` is the failure the merge answers with for a read of this input that failed.
    pub(crate) fn refused(&self, source: io::Error) -> Error {
        Error::Read {
            path: self.path.clone(),
            source,
        }
    }
}

/// `hand_over` makes the two ends of the channel a filling thread hands its buffers over
/// on: the end it sends to and the end the cursor waits on. `path` names the input in the
/// words of a read that fails. The channel holds [`AHEAD`] buffers.
pub(crate) fn hand_over(path: Option<PathBuf>) -> (SyncSender<Handed>, Filled) {
    let (sender, filled) = sync_channel(AHEAD);
    (
        sender,
        Filled {
            filled,
            path,
            ended: false,
        },
    )
}

/// One plain input a filling thread owns.
pub(crate) struct Opened {
    /// The file the thread reads.
    pub(crate) file: File,
    /// Where the file stands, for the words of a read that fails.
    pub(crate) path: PathBuf,
    /// The temporary file to remove once its bytes ended, which only a temporary file is.
    pub(crate) remove: Option<PathBuf>,
}

/// `threaded_inputs` opens the files of every source of a merge that a thread of its own can
/// read, which is what lets a merge of plain inputs have one thread per input, each reading,
/// splitting and keying its buffers on its own. None answers when a source is not of that
/// shape, which is the merge's signal to read every source of the batch itself. Every file is
/// opened here, before a byte of any of them is read, so that the inputs all run at once.
pub(crate) fn threaded_inputs(sources: &[Source]) -> Result<Option<Vec<Opened>>, Error> {
    let mut opened = Vec::with_capacity(sources.len());
    for source in sources {
        match source.threaded()? {
            Some(one) => opened.push(one),
            None => return Ok(None),
        }
    }
    Ok(Some(opened))
}

/// `ended_well` checks the end of a compress program, which uutils accepts when it ends
/// with zero, when its status is unknown, and when waiting for it fails.
pub(crate) fn ended_well(mut child: Child, program: &OsStr) -> Result<(), Error> {
    match child.wait().map(|status| status.code()) {
        Ok(Some(0)) | Ok(None) | Err(_) => Ok(()),
        Ok(Some(_)) => Err(Error::CompressExit {
            program: program.to_owned(),
        }),
    }
}

/// What a merge or a run reads: an input the caller named, or a temporary file.
#[derive(Clone)]
pub(crate) enum Source {
    /// An input the caller named.
    Input(Input),
    /// A temporary file, with the program that compressed it, if any.
    Temporary {
        /// Where the file stands.
        path: PathBuf,
        /// The program that compressed it, and that reads it back with `-d`.
        program: Option<OsString>,
    },
}

impl Source {
    /// `threaded` returns what a thread needs to read a source to the end on its own: its
    /// open file, the path to name it with, and the temporary file to remove once its bytes
    /// were read. None answers for the two sources the merge reads itself: standard input,
    /// whose read another program has to end, and the pipe of a compress program, whose
    /// process the merge asks how it ended.
    pub(crate) fn threaded(&self) -> Result<Option<Opened>, Error> {
        let (path, remove) = match self {
            Source::Input(Input::Path(path)) => (path.as_path(), None),
            Source::Temporary {
                path,
                program: None,
            } => (path.as_path(), Some(path.clone())),
            Source::Input(Input::Stdin)
            | Source::Temporary {
                program: Some(_), ..
            } => {
                return Ok(None);
            }
        };
        File::open(path)
            .map(|file| {
                Some(Opened {
                    file,
                    path: path.to_path_buf(),
                    remove,
                })
            })
            .map_err(|source| Error::Read {
                path: Some(path.to_path_buf()),
                source,
            })
    }

    /// `feed` opens the source. `terminator` is the byte between two lines, which the
    /// thread that reads a compress program's pipe cuts its buffers behind.
    fn feed(&self, terminator: u8) -> Result<Feed, Error> {
        let (bytes, path) = match self {
            Source::Input(Input::Path(path)) => (
                File::open(path)
                    .map(Bytes::File)
                    .map_err(|source| Error::Read {
                        path: Some(path.clone()),
                        source,
                    })?,
                None,
            ),
            Source::Input(Input::Stdin) => (Bytes::Stdin(io::stdin()), None),
            Source::Temporary { path, program } => match program {
                None => (
                    File::open(path)
                        .map(Bytes::File)
                        .map_err(|source| Error::Read {
                            path: Some(path.clone()),
                            source,
                        })?,
                    Some(path.clone()),
                ),
                Some(program) => {
                    let (stdout, child) = compress::decompressed(program, path)?;
                    let ahead = Ahead::start(stdout, terminator).map_err(|source| Error::Read {
                        path: Some(path.clone()),
                        source,
                    })?;
                    (
                        Bytes::Pipe(Box::new(Pipe {
                            child,
                            program: program.clone(),
                            ahead,
                        })),
                        Some(path.clone()),
                    )
                }
            },
        };
        Ok(Feed {
            bytes,
            path,
            last: None,
        })
    }
}

/// The step a buffer grows by while its owner has not named a largest size.
const GROW: usize = 64 * 1024;

/// The bytes of a list of sources, as one stream.
pub(crate) struct Feeder {
    sources: Vec<Source>,
    /// The source whose bytes are handed over now. It is opened when the reads reach it,
    /// so that a sort of a thousand inputs holds one file open rather than a thousand,
    /// which is the count a caller cannot promise to have free.
    active: Option<Feed>,
    /// The source that `active` reads, and the one to open next.
    next: usize,
    /// Whether every source ended, so that nothing more will be read.
    ended: bool,
    /// The source behind which the last terminator was written into a buffer, one that no
    /// input gave. See [`Feeder::unplaced`].
    inserted: Option<usize>,
    terminator: u8,
}

impl Feeder {
    pub(crate) fn new(sources: Vec<Source>, terminator: u8) -> Feeder {
        Feeder {
            sources,
            active: None,
            next: 0,
            ended: false,
            inserted: None,
            terminator,
        }
    }

    /// `ended` says that no byte more will come, which is what lets the last line of the
    /// whole input stand without a terminator.
    pub(crate) const fn ended(&self) -> bool {
        self.ended
    }

    /// `open_next` opens the source whose bytes come next, so that they can be read, and
    /// says whether there was one. A source that is already open is left as it stands, and
    /// a compress program of a source starts filling its buffers here.
    ///
    /// The opening itself lives in [`Source::feed`], which is the big part of this step: a
    /// file open, a program start, or the starting of a thread. [`Feeder::fill`] runs this
    /// for every read it makes and the source is open for nearly all of them.
    #[inline]
    pub(crate) fn open_next(&mut self) -> Result<bool, Error> {
        if self.active.is_some() {
            return Ok(true);
        }
        let Some(index) = (self.next < self.sources.len()).then_some(self.next) else {
            self.ended = true;
            return Ok(false);
        };
        let feed = self.sources[index].feed(self.terminator)?;
        self.active = Some(feed);
        Ok(true)
    }

    /// `fill` reads until `buffer` has no room left for more bytes, or the sources end,
    /// or a read handed over a whole line. It returns the count of bytes the buffer holds,
    /// and never grows the buffer.
    ///
    /// The stopping behind a whole line only happens for the bytes a thread fills, which
    /// come in buffers that each end behind a terminator: the caller has a whole line to
    /// read and waiting for more bytes of that buffer would buy it nothing. For a file and
    /// standard input the answer is always no, so those reads go on until the buffer is
    /// full, which is how little they cost to read.
    ///
    /// The buffer keeps its length equal to its room, so that no byte that arrives needs
    /// to be made safe first, and `end` never stands beside bytes that were not read. A
    /// caller that gets a full buffer and still has no whole line calls [`Feeder::grow`]
    /// and asks again.
    ///
    /// The reads of a merge reach this once per buffer of a source, out of the path that
    /// steps a cursor over a line, so it stays a call of its own.
    #[inline(never)]
    pub(crate) fn fill(&mut self, buffer: &mut Vec<u8>, mut end: usize) -> Result<usize, Error> {
        while end < buffer.len() && !self.ended {
            if !self.open_next()? {
                break;
            }
            let feed = self.active.as_mut().expect("a feed was opened just above");
            let room = &mut buffer[end..];
            let handed = match feed.bytes.read(room) {
                Ok(handed) => handed,
                Err(error) if error.kind() == ErrorKind::Interrupted => continue,
                Err(source) => {
                    return Err(Error::Read {
                        path: feed.path.clone(),
                        source,
                    });
                }
            };
            let read = handed.count;
            if read == 0 {
                let behind = self.next;
                let needing = feed.last.is_some_and(|last| last != self.terminator);
                feed.finish()?;
                self.active = None;
                self.next += 1;
                self.inserted = needing.then_some(behind);
                if needing {
                    if end == buffer.len() {
                        buffer.resize(end + 1, 0);
                    }
                    buffer[end] = self.terminator;
                    end += 1;
                }
            } else {
                feed.last = Some(buffer[end + read - 1]);
                end += read;
                if handed.whole_line {
                    break;
                }
            }
        }
        Ok(end)
    }

    /// `unplaced` returns the bytes at the end of the buffer that the reference never counts
    /// as filling it. An input that ended without a terminator gets one written behind it.
    /// Behind every input but the last there is another input to read on, and there that byte
    /// holds a place of the buffer. Behind the last input the read ends where the byte stands,
    /// and the buffer is no fuller for it.
    pub(crate) fn unplaced(&self) -> usize {
        usize::from(
            self.inserted
                .is_some_and(|behind| behind + 1 == self.sources.len()),
        )
    }

    /// `grow` makes room in a buffer that [`Feeder::fill`] filled, by [`GROW`] at a time
    /// up to the `cap` the caller named and by doubling past it. Only a line longer than
    /// the cap asks for the doubling, because a caller grows only while it has found no
    /// terminator at all in the buffer.
    pub(crate) fn grow(&self, buffer: &mut Vec<u8>, cap: usize) {
        let grown = if buffer.len() < cap {
            (buffer.len() + GROW).min(cap)
        } else {
            buffer.len() * 2
        };
        buffer.resize(grown, 0);
    }
}

/// The bytes the buffer of the reference grows by at a time, which is `ALLOC_CHUNK_SIZE` of
/// `chunks.rs`.
pub(crate) const CHUNK: usize = 64 * 1024;

/// The bytes the first buffer of a read starts at, which is `DEFAULT_BUF_SIZE` of
/// `ext_sort/threaded.rs`.
pub(crate) const START: usize = 8 * 1024;

/// The reads the reference makes before it writes a temporary file, which is the `for _ in
/// 0..2` of `read_write_loop` in `ext_sort/threaded.rs`.
pub(crate) const READS: usize = 2;

/// The first two reads of the reference, played while the bytes of the first run arrive.
///
/// The reference reads its inputs in buffers that grow. A buffer starts at [`START`] bytes,
/// or at the bytes its size names when that is fewer, and adds [`CHUNK`] at a time. Once a
/// buffer is as long as its size names, it is looked at for terminators behind the ones the
/// read last looked at: two of them end the read, and fewer mean another [`CHUNK`]. The read
/// ends the other way when the inputs have no byte more, and that is the answer which keeps
/// every line in memory. Only when both of them end with a buffer still full does the
/// reference reach for a third read, and there it asks for the folder of its temporary files:
/// that moment decides the status and the words of a whole run.
///
/// An input whose size is known before the run does not need to be played: the sizes of the
/// inputs answer the same question, and the caller asks for the folder itself. This is for
/// the input that cannot be read twice, a pipe for one. Its bytes have to arrive before
/// anyone can say how far the two reads come, and the run may not write a temporary file
/// before the answer is in.
pub struct Reads {
    /// The bytes one buffer of the reference may hold.
    cap: usize,
    /// The byte between two lines.
    terminator: u8,
    /// The bytes of the run behind the buffer that is being filled. The lines of the reads
    /// that ended stand there, and the buffer keeps growing behind them.
    base: usize,
    /// The bytes the buffer of the read that is going on holds.
    len: usize,
    /// Where the look of the current round began, behind [`Reads::base`]. The reference leaves
    /// it where the last look ended, as `newline_search_offset` of `read_to_buffer` does.
    looked: usize,
    /// Whether an earlier look of this read already saw a terminator.
    found: bool,
    /// The reads that ended with a buffer still full.
    reads: usize,
    /// Whether the two reads have come to an end, in either way.
    answered: bool,
    /// Whether both reads ended full, which is when the reference asks for its folder.
    spilled: bool,
}

impl Reads {
    /// `new` plays the two reads of a reference that holds `cap` bytes in one buffer, whose
    /// lines end with `terminator`.
    #[must_use]
    pub fn new(cap: usize, terminator: u8) -> Reads {
        Reads {
            cap,
            terminator,
            base: 0,
            len: cap.min(START),
            looked: 0,
            found: false,
            reads: 0,
            answered: false,
            spilled: false,
        }
    }

    /// `room` returns the bytes the buffer of the run holds while the read that is going on
    /// is still filling. [`Reads::base`] of them are the lines the reads before it ended.
    pub(crate) const fn room(&self) -> usize {
        self.base + self.len
    }

    /// `done` says that the two reads have come to an end, whichever way.
    pub(crate) const fn done(&self) -> bool {
        self.answered
    }

    /// `spills` says that both reads ended with a buffer still full, which is the moment the
    /// reference asks for the folder of its temporary files. A run that has not heard that
    /// answer yet writes no temporary file, and one that heard the other answer never writes
    /// one at all.
    pub(crate) const fn spills(&self) -> bool {
        self.spilled
    }

    /// `advance` plays the reads over the bytes that came in. `bytes` are the bytes of the run
    /// that the buffer of the reference holds, and `ended` says that the inputs have no byte
    /// more.
    ///
    /// A buffer the inputs could not fill is the end of the inputs inside the two reads, which
    /// is the answer that keeps every line in memory. A buffer that filled is looked at, and
    /// only the two terminators a look asks for end a read.
    pub(crate) fn advance(&mut self, bytes: &[u8], ended: bool) {
        while !self.answered {
            let room = self.room();
            if bytes.len() < room {
                self.answered = ended;
                return;
            }
            if self.cap > self.len {
                self.len += CHUNK;
                continue;
            }
            let (count, last) = tail(bytes, self.terminator, self.base + self.looked, room);
            self.looked = self.len;
            if count == 0 {
                self.len += CHUNK;
                continue;
            }
            if !(self.found || count > 1) {
                self.found = true;
                self.len += CHUNK;
                continue;
            }
            self.reads += 1;
            if self.reads == READS {
                self.answered = true;
                self.spilled = true;
                return;
            }
            // The read ends behind the last terminator of the look, and the bytes behind it
            // are the line that no terminator closed: they stand at the front of the buffer
            // of the read after it.
            let cut = last + 1;
            let behind = self.len - (cut - self.base);
            self.base = cut;
            self.len = behind.max(self.cap.min(START));
            self.looked = 0;
            self.found = false;
        }
    }
}

/// `tail` returns the terminators of `bytes` from `from` up to `to`: their count, never more
/// than the two one look asks for, and the byte behind the last of them. The look walks from
/// the last byte back and stops at the second terminator, as `sep_iter` of `read_to_buffer`
/// does, so the bytes at the front of a long window cost no look at all.
fn tail(bytes: &[u8], terminator: u8, from: usize, to: usize) -> (usize, usize) {
    let mut count = 0;
    let mut last = from;
    let mut top = to;
    while top > from && count < 2 {
        let Some(offset) = memrchr(terminator, &bytes[from..top]) else {
            break;
        };
        top = from + offset;
        if count == 0 {
            last = top;
        }
        count += 1;
    }
    (count, last)
}

#[cfg(test)]
mod tests {
    use super::{CHUNK, Reads, START};

    /// The bytes one buffer holds for the `-S 64K` that a sort of a pipe is asked with.
    const SIZE: usize = 64 * 1024;

    /// The digits of one line of the drawn text, between two terminators.
    const LINE: usize = 8;

    /// The bytes of the buffers a case plays the two reads over, from the smallest `-S` a run
    /// accepts to a size above the bytes a pipe of the case holds.
    const CAPS: [usize; 5] = [2, 8, START, SIZE, 1 << 20];

    /// The bytes of a pipe that ends before both reads are full.
    const STAYS: [usize; 5] = [0, 10, 1_000, 70_000, 140_000];

    /// The bytes of a pipe that fills both reads, of which the first ends full and the second
    /// ends full too, which is when the reference asks for the folder of its temporary files.
    const ASKS: [usize; 3] = [150_000, 200_000, 300_000];

    /// `text` returns `count` bytes of lines `digits` digits long, each ended by `terminator`.
    /// A line cut in the middle stands at the end, as it does where a pipe is cut off.
    fn text(count: usize, digits: usize, terminator: u8) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(count);
        while bytes.len() < count {
            bytes.resize(bytes.len() + digits, b'7');
            bytes.push(terminator);
        }
        bytes.truncate(count);
        bytes
    }

    /// `answer` plays the two reads of a reference whose buffer holds `cap` bytes over
    /// `bytes`, whose inputs have no byte more when `ended`. The answer is whether the two
    /// reads came to an end and whether they asked for the folder of the temporary files.
    fn answer(cap: usize, terminator: u8, bytes: &[u8], ended: bool) -> (bool, bool) {
        let mut reads = Reads::new(cap, terminator);
        reads.advance(bytes, ended);
        (reads.done(), reads.spills())
    }

    /// `in_pieces` plays the same two reads over `bytes` as they arrive `step` bytes at a
    /// time, of which only the last one says that the inputs have no byte more.
    fn in_pieces(
        cap: usize,
        terminator: u8,
        bytes: &[u8],
        step: usize,
        ended: bool,
    ) -> (bool, bool) {
        let mut reads = Reads::new(cap, terminator);
        let mut arrived = 0;
        loop {
            let last = arrived == bytes.len();
            reads.advance(&bytes[..arrived], last && ended);
            if last {
                break;
            }
            arrived = (arrived + step).min(bytes.len());
        }
        (reads.done(), reads.spills())
    }

    #[test]
    fn a_first_buffer_is_the_smaller_of_what_the_size_names_and_of_the_start() {
        assert_eq!(Reads::new(1 << 20, b'\n').room(), START);
        assert_eq!(Reads::new(SIZE, b'\n').room(), START);
        assert_eq!(Reads::new(START / 2, b'\n').room(), START / 2);
        assert_eq!(Reads::new(2, b'\n').room(), 2);
    }

    #[test]
    fn a_pipe_that_ends_before_both_reads_are_full_keeps_every_line_in_memory() {
        for terminator in [b'\n', 0] {
            for count in STAYS {
                let bytes = text(count, LINE, terminator);
                let words = format!("{count} bytes ended by {terminator:?}");
                assert_eq!(
                    answer(SIZE, terminator, &bytes, true),
                    (true, false),
                    "{words}"
                );
                assert_eq!(
                    answer(SIZE, terminator, &bytes, false),
                    (false, false),
                    "{words} with the pipe still open"
                );
            }
        }
    }

    #[test]
    fn two_reads_that_end_with_their_buffer_full_are_when_the_folder_is_asked_for() {
        for terminator in [b'\n', 0] {
            for count in ASKS {
                let bytes = text(count, LINE, terminator);
                let words = format!("{count} bytes ended by {terminator:?}");
                assert_eq!(
                    answer(SIZE, terminator, &bytes, false),
                    (true, true),
                    "{words}"
                );
                assert_eq!(
                    answer(SIZE, terminator, &bytes, true),
                    (true, true),
                    "{words}"
                );
            }
        }
        // A line far longer than a buffer still fills both reads, because no look of the
        // first one finds a terminator at all.
        let long = text(300_000, 20_000, b'\n');
        assert_eq!(answer(SIZE, b'\n', &long, false), (true, true));
    }

    #[test]
    fn the_answer_of_the_two_reads_is_the_same_whatever_arrives_at_once() {
        for &cap in &CAPS {
            for count in STAYS.iter().chain(ASKS.iter()) {
                for terminator in [b'\n', 0] {
                    for ended in [false, true] {
                        let bytes = text(*count, LINE, terminator);
                        let whole = answer(cap, terminator, &bytes, ended);
                        for step in [7, 997, 4_096, CHUNK, 1 << 20] {
                            assert_eq!(
                                in_pieces(cap, terminator, &bytes, step, ended),
                                whole,
                                "{count} bytes of a buffer of {cap}, ended: {ended}, in pieces \
                                 of {step}"
                            );
                        }
                    }
                }
            }
        }
    }
}
