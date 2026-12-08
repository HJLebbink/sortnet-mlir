//! The compress program that stands between the library and a temporary file.
//!
//! A program writes a temporary file with its standard input and reads one with
//! `PROG -d`, which is what `WriteableCompressedTmpFile` and
//! `ClosedCompressedTmpFile` of `merge.rs` in uutils do. Neither the arguments of the
//! program nor the messages it writes are the business of this library: the program
//! inherits the standard error of the caller, as uutils leaves it.

use std::ffi::OsStr;
use std::fs::File;
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use crate::Error;

/// `compressed` starts `program` so that it writes `file`, and returns the pipe to write
/// into together with the process behind it. The caller closes the pipe when the file is
/// written, and waits for the process with `ended_well`.
pub(crate) fn compressed(program: &OsStr, file: File) -> Result<(ChildStdin, Child), Error> {
    let mut child = Command::new(program)
        .stdin(Stdio::piped())
        .stdout(Stdio::from(file))
        .spawn()
        .map_err(|source| failure(program, source))?;
    let stdin = child
        .stdin
        .take()
        .expect("the program was asked for a pipe to write into");
    Ok((stdin, child))
}

/// `decompressed` starts `program -d` so that it reads the file at `path`, and returns
/// the pipe to read from together with the process behind it.
pub(crate) fn decompressed(program: &OsStr, path: &Path) -> Result<(ChildStdout, Child), Error> {
    let file = File::open(path).map_err(|source| Error::Read {
        path: Some(path.to_path_buf()),
        source,
    })?;
    let mut child = Command::new(program)
        .arg("-d")
        .stdin(Stdio::from(file))
        .stdout(Stdio::piped())
        .spawn()
        .map_err(|source| failure(program, source))?;
    let stdout = child
        .stdout
        .take()
        .expect("the program was asked for a pipe to read from");
    Ok((stdout, child))
}

/// `probe` starts `program` with nothing to read and nothing to write, and ends it again.
pub(crate) fn probe(program: &OsStr) -> Result<(), Error> {
    let mut child = Command::new(program)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|source| failure(program, source))?;
    let _ = child.kill();
    let _ = child.wait();
    Ok(())
}

fn failure(program: &OsStr, source: std::io::Error) -> Error {
    Error::CompressStart {
        program: program.to_owned(),
        source,
    }
}
