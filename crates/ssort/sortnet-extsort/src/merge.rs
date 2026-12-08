//! The merge of many inputs into one output, in batches.
//!
//! A merge of no more inputs than the batch allows writes the output straight away. A
//! merge over more writes the batches to temporary files and merges those files the same
//! way, as `merge_with_file_limit` of `merge.rs` in uutils does. The order of the inputs
//! survives both ways: a line of an earlier input wins an equal compare, and the
//! temporary files keep the order of the batches they came from.

use std::cmp::Ordering;
use std::ffi::OsString;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin};

use memchr::memchr_iter;

use crate::compress;
use crate::cursor::AheadCursor;
use crate::cursor::Cursor;
use crate::cursor::FileCursor;
use crate::feeder::{
    Opened, Source, buffer_bytes, ended_well, fill_buffers, hand_over, threaded_inputs,
};
use crate::heap::write_merged;
use crate::temp::Temp;
use crate::{Batch, Error, Format, Key, Output, Print, Scratch};

/// How much the merge gathers before it writes bytes out.
const WRITABLE: usize = 256 * 1024;

/// How much the writer of a merge result gathers before it asks for the bytes to be
/// written, which is the capacity of `BufWriter::new`, the writer `into_write` of uutils
/// wraps both the result and a batch of temporaries in. It matters where a write fails:
/// the reference only asks for the bytes it gathered once the writer is full, so a merge
/// that is shorter than one writer never hears about the failure, and a longer one hears
/// it at the write rather than at the end.
const MERGABLE: usize = 8 * 1024;

/// The bytes the first chunk of an input holds before it is searched for the separators
/// that end it, which is the capacity of the chunk that `merge_without_limit` of uutils
/// asks each input for.
const CHUNK: usize = 8 * 1024;

/// What the chunk of an input grows by when the bytes it holds hold fewer than two
/// separators, which is `ALLOC_CHUNK_SIZE` of `chunks.rs` in uutils.
const GROWTH: usize = 64 * 1024;

/// The bytes a merge writes go to one of these. The type is visible in the crate because
/// the external sort writes a run through the same sink.
pub(crate) enum Bytes {
    /// The output file, or a temporary file. `truncate` says that the file is emptied
    /// before its first bytes are written, which is how an output that an input still
    /// reads keeps its content until there is something to replace it with.
    File {
        /// The open file.
        file: File,
        /// Whether the file still has to be emptied.
        truncate: bool,
    },
    /// Standard output.
    Stdout(io::Stdout),
    /// The standard input of the compress program that writes a temporary file.
    Pipe(ChildStdin),
}

impl Write for Bytes {
    fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
        match self {
            Bytes::File { file, truncate } => {
                if *truncate {
                    // What the empting answers is left, as `into_write` of uutils leaves it.
                    // A thing that cannot take the bytes, such as `/dev/full`, says so at the
                    // write, and a thing that cannot be emptied, such as `/dev/null`, says
                    // nothing at all.
                    let _ = file.set_len(0);
                    *truncate = false;
                }
                file.write(buffer)
            }
            Bytes::Stdout(stdout) => stdout.write(buffer),
            Bytes::Pipe(stdin) => stdin.write(buffer),
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        match self {
            Bytes::File { file, .. } => file.flush(),
            Bytes::Stdout(stdout) => stdout.flush(),
            Bytes::Pipe(stdin) => stdin.flush(),
        }
    }
}

/// Where one merge writes, and what to settle once the writing ended.
pub(crate) struct Sink {
    writer: BufWriter<Bytes>,
    /// The compress program that stands between this sink and its file.
    program: Option<(Child, OsString)>,
    /// The file the sink writes, for the words of an error.
    path: Option<PathBuf>,
    /// Whether a file that nothing was ever written to is emptied anyway. The merge of
    /// `-m` empties the file it was given, the sort of a run leaves it, which is what
    /// uutils does on either path.
    empty_untouched: bool,
}

impl Sink {
    /// `output` writes to the output of a merge. Its file was made when the merge started and
    /// still has to be emptied: an input may still read it, so it is emptied only behind the
    /// first bytes written, and a run that writes no line at all leaves it as it stands, as
    /// uutils does. `empty_untouched` says whether such an untouched file is emptied anyway,
    /// which the merge of `-m` does and a sort does not.
    pub(crate) fn output(made: Option<File>, path: Option<PathBuf>, empty_untouched: bool) -> Sink {
        let bytes = match made {
            Some(file) => Bytes::File {
                file,
                truncate: true,
            },
            None => Bytes::Stdout(io::stdout()),
        };
        Sink {
            writer: BufWriter::with_capacity(MERGABLE, bytes),
            program: None,
            path,
            empty_untouched,
        }
    }

    /// `temporary` writes a batch of a merge, or a run of a sort, to a new temporary
    /// file, through the compress program of `scratch` when one is named.
    pub(crate) fn temporary(temp: &mut Temp, scratch: &Scratch) -> Result<Sink, Error> {
        let (file, path) = temp.file(scratch)?;
        let (bytes, program) = match &scratch.compress_program {
            None => (
                Bytes::File {
                    file,
                    truncate: false,
                },
                None,
            ),
            Some(program) => {
                let (stdin, child) = compress::compressed(program, file)?;
                (Bytes::Pipe(stdin), Some((child, program.clone())))
            }
        };
        Ok(Sink {
            writer: BufWriter::with_capacity(WRITABLE, bytes),
            program,
            path: Some(path),
            empty_untouched: false,
        })
    }

    pub(crate) fn write(&mut self) -> &mut BufWriter<Bytes> {
        &mut self.writer
    }

    /// `wrote` returns the error of a write that took no bytes. A broken pipe out of the
    /// pipe of the compress program is that program hanging up, which is what a program
    /// that ends with a status of failure says of itself. A broken pipe of any other byte
    /// is the failure of the write it happened on, because the output of a run may be a
    /// FIFO whose reader went away.
    pub(crate) fn wrote(&self, source: io::Error) -> Error {
        let hung_up = matches!(self.writer.get_ref(), Bytes::Pipe(_));
        match (hung_up, &self.program) {
            (true, Some((_, named))) if source.kind() == ErrorKind::BrokenPipe => {
                Error::CompressExit {
                    program: named.clone(),
                }
            }
            _ => Error::Write {
                path: self.path.clone(),
                source,
            },
        }
    }

    /// `flush` ends the writing and reports what the compress program made of it.
    pub(crate) fn flush(self) -> Result<(), Error> {
        self.ended().map(drop)
    }

    /// `settled` ends the writing and returns the temporary file as a source of the next
    /// merge.
    pub(crate) fn settled(self) -> Result<Source, Error> {
        let (path, program) = self.ended()?;
        Ok(Source::Temporary {
            path: path.expect("a temporary sink writes to a file"),
            program,
        })
    }

    /// `ended` empties the writer and waits for the compress program that stood behind it,
    /// and returns what the sink wrote to. The output of a merge may be standard output,
    /// which has no path, so only `settled` may ask for one.
    fn ended(mut self) -> Result<(Option<PathBuf>, Option<OsString>), Error> {
        let written = self.writer.flush();
        let answer = written.map_err(|source| self.wrote(source));
        let Sink {
            mut writer,
            program,
            path,
            empty_untouched,
        } = self;
        answer?;
        if empty_untouched
            && let Bytes::File { file, truncate } = writer.get_mut()
            && *truncate
        {
            // Nothing was ever written to a file that was made without being emptied. The
            // merge of `-m` empties it there too, which is what uutils does for `-m`, and it
            // leaves the answer of the empting there too.
            let _ = file.set_len(0);
            *truncate = false;
        }
        drop(writer);
        let compressed = match program {
            Some((child, program)) => {
                ended_well(child, &program)?;
                Some(program)
            }
            None => None,
        };
        Ok((path, compressed))
    }
}

/// `open` makes the output file of a merge without emptying it, so that the file can
/// still be read as an input, as `Output::new` of uutils opens it.
pub(crate) fn open(output: &Output) -> Result<Option<File>, Error> {
    let Output::Path(path) = output else {
        return Ok(None);
    };
    OpenOptions::new()
        .write(true)
        .create(true)
        // No truncate: an input may still be reading this file, whose bytes are emptied
        // only when the first merged line is ready to replace them.
        .truncate(false)
        .open(path)
        .map(Some)
        .map_err(|source| Error::Write {
            path: Some(path.clone()),
            source,
        })
}

/// `merge` merges `sources` into `output`, in batches of at most `batch` open inputs, and
/// empties the output file that `made` holds. `empty_untouched` says whether the file is
/// emptied too when no line at all is written to it, which `-m` does and a sort does not.
/// `print` says how one line reaches the file, the batches of temporaries included, which is
/// how the reference writes a batch with the very writer it writes the result with.
#[allow(
    clippy::too_many_arguments,
    reason = "a merge takes its inputs, its output, its order, its end and its temporaries in one call"
)]
pub(crate) fn merge<C, E>(
    mut sources: Vec<Source>,
    made: Option<File>,
    output: &Output,
    format: Format,
    batch: Batch,
    scratch: &Scratch,
    temp: &mut Temp,
    compare: &mut C,
    equal: &mut E,
    build: Key<'_>,
    empty_untouched: bool,
    print: Print<'_>,
) -> Result<(), Error>
where
    C: FnMut(&[u8], &[u8]) -> Ordering,
    E: FnMut(&[u8], &[u8]) -> bool,
{
    let mut made = made;
    // The descriptors that are still free are read once, as uutils reads them once before
    // it starts merging.
    let open = batch.count();
    loop {
        if sources.len() <= open {
            let (path, file) = match output {
                Output::Path(path) => (Some(path.clone()), made.take()),
                Output::Stdout => (None, None),
            };
            let mut sink = Sink::output(file, path, empty_untouched);
            let (merged, failed) = match write_merged_sources(
                &sources, &mut sink, format, compare, equal, build, print,
            ) {
                Ok(failed) => (Ok(()), failed),
                Err(error) => (Err(error), None),
            };
            // The merge of `-m` hands over the lines it did write even when a later read failed,
            // and it says nothing about the last write of its result: the reference empties its
            // writer when that writer goes away, whatever happened before, and it leaves the
            // answer of that emptying. The last write of a sort is asked for, because the
            // reference settles that one by hand.
            let flushed = sink.flush();
            let settled = if empty_untouched {
                merged
            } else {
                merged.and(flushed)
            };
            return settled.and(failed.map_or(Ok(()), Err));
        }
        let mut merged = Vec::with_capacity(sources.len().div_ceil(open));
        for group in sources.chunks(open) {
            let mut sink = Sink::temporary(temp, scratch)?;
            // A batch that goes to a temporary file writes its lines the same way the output
            // is written, marks and all: the reference writes a batch with the very writer it
            // writes the result with, so a run of `--debug` over more inputs than the batch
            // holds marks the lines of every pass, and the marks of one pass are the lines of
            // the pass after it.
            let deferred =
                write_merged_sources(group, &mut sink, format, compare, equal, build, print)?;
            if let Some(error) = deferred {
                return Err(error);
            }
            merged.push(sink.settled()?);
        }
        sources = merged;
    }
}

/// `run` merges the inputs the caller named into `output`.
#[allow(
    clippy::too_many_arguments,
    reason = "a merge of named inputs takes them, its output, its order and its temporaries in one call"
)]
pub(crate) fn run<C, E>(
    inputs: &[crate::Input],
    output: Output,
    format: Format,
    batch: Batch,
    scratch: &Scratch,
    mut compare: C,
    mut equal: E,
    build: Key<'_>,
    print: Print<'_>,
) -> Result<(), Error>
where
    C: FnMut(&[u8], &[u8]) -> Ordering,
    E: FnMut(&[u8], &[u8]) -> bool,
{
    let mut temp = Temp::new();
    let made = open(&output)?;
    let mut sources: Vec<Source> = inputs.iter().cloned().map(Source::Input).collect();
    replace_output_in_inputs(&output, &mut sources, &mut temp, scratch)?;
    merge(
        sources,
        made,
        &output,
        format,
        batch,
        scratch,
        &mut temp,
        &mut compare,
        &mut equal,
        build,
        true,
        print,
    )
}

/// `write_merged_sources` merges one batch of sources into `sink`, comparing what each
/// cursor holds of its line: its key where `build` builds one, its line where not. It
/// opens one cursor per source, so a caller that passes more sources than `batch` keeps
/// too many files open at once. It opens every cursor before it reads a byte of any of
/// them, so that the compress programs behind the sources of a pass all run at once.
///
/// A batch of plain sources takes a thread of its own per source, which reads, splits and
/// keys the buffers of that source while the merge compares keys and writes. A batch that
/// holds a compress program's pipe keeps the reading on the merging thread, which is also
/// the thread that asks the program how it ended.
///
/// `None` answers that every source gave its lines; `Some` holds the read that failed, which
/// the caller answers once the lines that were to be had have been written.
#[allow(
    clippy::too_many_arguments,
    reason = "a merge takes its order, its output and its end in one call"
)]
fn write_merged_sources<C, E>(
    sources: &[Source],
    sink: &mut Sink,
    format: Format,
    compare: &mut C,
    equal: &mut E,
    build: Key<'_>,
    print: Print<'_>,
) -> Result<Option<Error>, Error>
where
    C: FnMut(&[u8], &[u8]) -> Ordering,
    E: FnMut(&[u8], &[u8]) -> bool,
{
    if let Some(opened) = threaded_inputs(sources)? {
        return write_prepared_sources(opened, sources, sink, format, compare, equal, build, print);
    }
    let mut cursors = Vec::with_capacity(sources.len());
    for source in sources {
        cursors.push(FileCursor::open(
            std::slice::from_ref(source),
            format.terminator,
            build,
        )?);
    }
    let failed = stand(&mut cursors, |index| {
        first_chunk_of(&sources[index], format.terminator)
    });
    write_merged(
        &mut cursors,
        format.terminator,
        format.unique,
        sink,
        compare,
        equal,
        print,
    )
    .map(|later| failed.or(later))
}

/// `stand` puts every cursor of a batch on its first line and returns the first read that
/// failed, if any. The reference reads its inputs one after another with one reader, which
/// ends at the first read that fails and never reaches the inputs behind it, so a source
/// whose bytes are no longer to be had stands in no merge, and so does every source behind
/// it. Whatever the merge wrote before is kept, as the reference keeps what its writer had
/// already taken.
///
/// The inputs that stand before the failing one are capped to what the reader of the
/// reference took out of them before it came to that read, which is the first chunk of each:
/// the reader asks one input for a chunk, then the next for a chunk, and the read that fails
/// ends the reading of every one of them. `first_chunk` answers the count of lines the chunk
/// of the input at its argument's position holds, or None for an input that cannot be read
/// again to ask.
fn stand<C: Cursor>(
    cursors: &mut Vec<C>,
    first_chunk: impl Fn(usize) -> Option<usize>,
) -> Option<Error> {
    for index in 0..cursors.len() {
        if let Err(source) = cursors[index].locate() {
            cursors.truncate(index);
            for (position, cursor) in cursors.iter_mut().enumerate() {
                if let Some(lines) = first_chunk(position) {
                    cursor.cap(lines);
                }
            }
            return Some(source);
        }
    }
    None
}

/// `first_chunk_of` returns how many lines the reader of the reference took out of `source`
/// for the chunk it read before the read behind it failed, or None for a source whose bytes
/// are not to be had a second time to ask: standard input, whose bytes another program has
/// already handed over, and a temporary file, whose own reader removes it as soon as it ended.
fn first_chunk_of(source: &Source, terminator: u8) -> Option<usize> {
    let Source::Input(crate::Input::Path(path)) = source else {
        return None;
    };
    first_chunk_lines(path, terminator)
}

/// `first_chunk_lines` counts the lines of the first chunk of `path`, which `read_to_buffer`
/// of `chunks.rs` in uutils makes thus: the bytes of the chunk are read up to `CHUNK` of them,
/// and the chunk ends behind the last separator of those bytes, so that it holds whole lines
/// only. Fewer than two separators are not enough lines to send, so the bytes are read further
/// in steps of `GROWTH` until the region behind the one last searched yields a separator whose
/// own last separator ends the chunk. A file that ends before its chunk is full gives the whole
/// of itself, which is what a cursor reading it hands over anyway: None answers for it, meaning
/// that nothing has to be cut.
fn first_chunk_lines(path: &Path, terminator: u8) -> Option<usize> {
    let mut file = File::open(path).ok()?;
    let mut bytes = vec![0; CHUNK];
    let mut filled = 0;
    let mut searched = 0;
    let mut one_separator = false;
    loop {
        while filled < bytes.len() {
            match file.read(&mut bytes[filled..]) {
                Ok(0) => return None,
                Ok(read) => filled += read,
                Err(source) if source.kind() == io::ErrorKind::Interrupted => {}
                Err(_) => return None,
            }
        }
        let region = searched;
        let mut separators = memchr_iter(terminator, &bytes[region..filled]).rev();
        searched = filled;
        if let Some(last) = separators.next() {
            if one_separator || separators.next().is_some() {
                let end = region + last + 1;
                return Some(memchr_iter(terminator, &bytes[..end]).count());
            }
            one_separator = true;
        }
        bytes.resize(bytes.len() + GROWTH, 0);
    }
}

/// `write_prepared_sources` merges one batch of plain sources, each read, split and keyed on
/// a thread of its own. `opened` holds the open file of every source, the path to name it
/// with, and the temporary file to remove once its bytes were read, in the order of
/// `sources`, which names the same inputs. The scope ends every one of the threads before
/// the merge is over, also where the merge fails: each cursor takes the buffers its thread
/// still has first, so that no thread waits behind a channel nobody empties.
#[allow(
    clippy::too_many_arguments,
    reason = "a merge of plain sources takes its files, its output, its order and its key"
)]
fn write_prepared_sources<C, E>(
    opened: Vec<Opened>,
    sources: &[Source],
    sink: &mut Sink,
    format: Format,
    compare: &mut C,
    equal: &mut E,
    build: Key<'_>,
    print: Print<'_>,
) -> Result<Option<Error>, Error>
where
    C: FnMut(&[u8], &[u8]) -> Ordering,
    E: FnMut(&[u8], &[u8]) -> bool,
{
    let terminator = format.terminator;
    let keys = build.is_some();
    let room = buffer_bytes(opened.len());
    std::thread::scope(|started| {
        let mut cursors = Vec::with_capacity(opened.len());
        for input in opened {
            let Opened { file, path, remove } = input;
            // The channel names its input as a `Feed` of the other path does: only a
            // temporary file has a path to name a read that failed with.
            let (to_fill, filled) = hand_over(remove.clone());
            std::thread::Builder::new()
                .name("extsort-key".to_owned())
                .spawn_scoped(started, move || {
                    fill_buffers(file, remove, terminator, build, room, to_fill);
                })
                .map_err(|source| Error::Read {
                    path: Some(path),
                    source,
                })?;
            cursors.push(AheadCursor::new(filled, keys));
        }
        let failed = stand(&mut cursors, |index| {
            first_chunk_of(&sources[index], terminator)
        });
        // The cursors stand on their first lines already.
        let merged = write_merged(
            &mut cursors,
            format.terminator,
            format.unique,
            sink,
            compare,
            equal,
            print,
        );
        for cursor in &mut cursors {
            cursor.settle();
        }
        merged.map(|later| failed.or(later))
    })
}

/// `replace_output_in_inputs` swaps every input that is the output file for a copy of it
/// in the temporary files, which is how `replace_output_file_in_input_files` of uutils
/// lets the output name an input.
pub(crate) fn replace_output_in_inputs(
    output: &Output,
    sources: &mut [Source],
    temp: &mut Temp,
    scratch: &Scratch,
) -> Result<(), Error> {
    let Output::Path(path) = output else {
        return Ok(());
    };
    let Ok(wanted) = path.canonicalize() else {
        return Ok(());
    };
    let mut copy: Option<PathBuf> = None;
    for source in sources {
        let Source::Input(crate::Input::Path(name)) = source else {
            continue;
        };
        if !name.canonicalize().is_ok_and(|name| name == wanted) {
            continue;
        }
        let path = match &copy {
            Some(copy) => copy.clone(),
            None => {
                // The copy is a plain file, even when the merge compresses its other
                // temporary files, because the bytes in it are the bytes of the input.
                let (_, path) = temp.file(scratch)?;
                fs::copy(&wanted, &path).map_err(|source| Error::TemporaryFile {
                    path: path.clone(),
                    source,
                })?;
                copy = Some(path.clone());
                path
            }
        };
        *source = Source::Input(crate::Input::Path(path));
    }
    Ok(())
}
