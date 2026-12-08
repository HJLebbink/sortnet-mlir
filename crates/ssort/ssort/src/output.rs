//! The file the result goes to: the name of `-o`, or standard output.
//!
//! The file of `-o` is made before the sort, so that a name that cannot be written ends
//! the run early. It is emptied behind the first byte of the result, which is written after
//! every input has been read, so the file may be one of the inputs. A result of no byte
//! leaves the bytes that stood in the file where they were, as the `sort` of uutils leaves
//! them.

use std::ffi::OsString;
use std::fs::{File, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::path::Path;

use sortnet_textorder::quote::shown;

use crate::Failure;
use crate::debug::Marks;
use crate::reason;

/// The name in the words of a write that failed, where the result has no file of its own.
const NO_FILE: &str = "standard output";

/// The count of bytes a marked result gathers before it reaches the file.
const WRITE_BUFFER: usize = 1 << 16;

/// What a result is written as.
pub(crate) enum Written<'a> {
    /// The lines as they are.
    Plain,
    /// The lines with the marking of `--debug` under every one of them.
    Marked(&'a Marks),
}

/// The file of `-o`, or standard output, opened before the sort.
pub(crate) struct Output {
    /// The name to write in the words of a write that failed.
    name: OsString,
    /// The file of `-o`, or None for standard output.
    file: Option<File>,
}

impl Output {
    /// `open` makes the file of `output` without emptying it, so that the same name may
    /// still stand among the inputs. A file that cannot be made gives the words of an
    /// open that failed, which end the run with the status of uutils for them.
    pub(crate) fn open(output: Option<&Path>) -> Result<Output, Failure> {
        let name = output.map_or_else(
            || OsString::from(NO_FILE),
            |path| path.as_os_str().to_os_string(),
        );
        let file = match output {
            None => None,
            Some(path) => Some(
                OpenOptions::new()
                    .write(true)
                    .create(true)
                    // Not emptied: an input may still be the file that is written.
                    .truncate(false)
                    .open(path)
                    .map_err(|error| {
                        Failure::Message(format!(
                            "open failed: {}: {}",
                            crate::named_in_a_message(path.as_os_str()),
                            reason(&error)
                        ))
                    })?,
            ),
        };
        Ok(Output { name, file })
    }

    /// `write_sorted` puts the result of `sort` in the file, emptying it behind its first
    /// byte. The file was opened by `open` and is written once, from its start.
    ///
    /// `sort` writes its lines through the sink it is given. A plain result reaches the file
    /// as the sort names its lines, so the result is never held whole in memory on the way.
    /// A marked result is gathered first, because the marking of `--debug` goes under every
    /// line as the line leaves the program. Every input is read before this, so the file may
    /// still be one of the inputs.
    pub(crate) fn write_sorted(
        &mut self,
        sort: impl FnOnce(&mut dyn Write) -> io::Result<()>,
        terminator: u8,
        written: Written<'_>,
    ) -> Result<(), Failure> {
        let shown = shown(&self.name);
        let failed = |error| write_failed(&shown, &error);
        match written {
            Written::Plain => {
                let mut sink = self.writer();
                sort(&mut sink).and_then(|()| sink.flush())
            }
            Written::Marked(marks) => {
                // A marked line takes several small writes, and standard output flushes at
                // every line end, so the whole result is gathered first and written again
                // with the marking under every line.
                let mut text = Vec::new();
                sort(&mut text).map_err(failed)?;
                let mut writer = BufWriter::with_capacity(WRITE_BUFFER, self.writer());
                crate::debug::write(&mut writer, &text, terminator, marks)
                    .and_then(|()| writer.flush())
            }
        }
        .map_err(failed)
    }

    /// `writer` returns the sink of the result. The sink of a file of `-o` empties the file
    /// at its first byte, so a result of no byte leaves the file as it stood.
    fn writer(&mut self) -> Box<dyn Write + '_> {
        match &mut self.file {
            Some(file) => Box::new(Empting {
                file,
                waiting: true,
            }),
            None => Box::new(io::stdout().lock()),
        }
    }
}

/// The file of `-o` before the first byte of the result reached it. The empting waits for
/// that byte, because a result of no byte leaves the bytes that stood in the file standing,
/// as the `sort` of uutils leaves them.
struct Empting<'a> {
    /// The open file.
    file: &'a mut File,
    /// Whether the file still has to be emptied.
    waiting: bool,
}

impl Write for Empting<'_> {
    fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
        if self.waiting && !buffer.is_empty() {
            // The empting waits for the first byte and not at the open, so that an input may
            // still be this very file. The answer of the empting is left, as the reference
            // leaves it: a file that cannot take the bytes says so at the write itself, and
            // an unwritable thing such as `/dev/null` never says anything.
            let _ = self.file.set_len(0);
            self.waiting = false;
        }
        self.file.write(buffer)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.file.flush()
    }
}

/// `write_failed` returns the failure that a run has when a write of its result failed.
fn write_failed(shown: &str, error: &io::Error) -> Failure {
    if error.kind() == io::ErrorKind::BrokenPipe {
        Failure::ClosedPipe
    } else {
        Failure::Write(format!("write failed: {shown}: {}", reason(error)))
    }
}
