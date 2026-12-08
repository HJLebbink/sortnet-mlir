//! Merge of sorted files, and sort of more data than memory holds.
//!
//! The merge takes the lines of several inputs that are already in order and writes
//! them as one ordered output. It never sorts: on inputs that are not in order it
//! still takes the next line where the `sort` of uutils takes it. At most `batch`
//! inputs are open at once; the middle results of a merge over more inputs go to
//! temporary files.
//!
//! The external sort reads the inputs in runs that fit the memory budget, sorts each
//! run with the sort the caller passes, writes the runs to temporary files, and
//! merges them. A compress program writes a temporary file and reads it again.
//!
//! Both know the line terminator, `unique` and a stable order. Neither knows a
//! `sort` option: the caller says how two lines compare, which two lines count as
//! equal, and whether the merge builds a key of each line before it compares anything,
//! so that one order serves the program and the library. A line is a
//! `&[u8]`, and the compare is a generic parameter, so the byte order of
//! `sortnet-strsort` costs no call through a pointer per byte.
//!
//! The merge, the runs and the temporary files follow the `sort` of uutils 0.10.0:
//! `merge.rs`, `chunks.rs`, `tmp_dir.rs` and `ext_sort/threaded.rs` of `uu_sort`,
//! uutils commit 28b6856d, MIT licence.

mod compress;
mod cursor;
mod feeder;
mod heap;
mod merge;
mod run;
mod temp;

use std::ffi::OsStr;
use std::ffi::OsString;
use std::fmt;
use std::io::{self, Write};
use std::path::PathBuf;

pub use feeder::Reads;
pub use temp::remove_temporary_files;

/// Where temporary files live and how their bytes are compressed.
#[derive(Clone, Debug)]
pub struct Scratch {
    folders: Vec<PathBuf>,
    compress_program: Option<OsString>,
}

impl Scratch {
    /// `new` names the folders that hold the temporary files, at least one. A run
    /// goes to the folder of its number, so several folders share the work.
    ///
    /// # Errors
    ///
    /// [`Error::NoTempFolder`] when `folders` is empty.
    pub fn new(folders: Vec<PathBuf>) -> Result<Scratch, Error> {
        if folders.is_empty() {
            return Err(Error::NoTempFolder);
        }
        Ok(Scratch {
            folders,
            compress_program: None,
        })
    }

    /// `compressing` names the program that compresses the temporary files. It writes
    /// a file with its standard input and reads one with `PROG -d`, as uutils does.
    #[must_use]
    pub fn compressing(mut self, program: OsString) -> Scratch {
        self.compress_program = Some(program);
        self
    }
}

/// The byte that ends a line, and what happens to lines that compare equal.
#[derive(Clone, Copy, Debug)]
pub struct Format {
    /// The byte between two lines: the newline, or the zero byte of `-z`.
    pub terminator: u8,
    /// Keep the first line of every group of equal lines.
    pub unique: bool,
}

/// The key that a merge holds for each line it reads.
///
/// `Some` is a function that writes the key of one line behind the bytes of `key`. The
/// thread that reads an input calls it once for every line of that input and holds what it
/// wrote beside the line, so `compare` and `equal` receive those bytes and never see the
/// line. A merge over many inputs then builds one key per line instead of one per compare,
/// which is what makes a collation affordable: one step of the merge compares the line a
/// cursor stands on at every level of the heap below it, and the merge thread asks nothing
/// of the collation itself.
///
/// The builder is shared by the threads that fill the buffers of the merge inputs, which is
/// why it is `Sync`: it answers the same for every thread, and holds nothing one thread may
/// change while another reads it.
///
/// `None` is the order that builds no key. `compare` and `equal` then receive the lines
/// themselves, which is what the plain byte order wants, and what an order whose compare
/// reads the whole line, such as the version order of `ssort`, wants too.
pub type Key<'key> = Option<&'key (dyn Fn(&[u8], &mut Vec<u8>) + Sync)>;

/// How the merge writes one line it took off a cursor.
///
/// `None` writes the line and the terminator behind it, which is the result a sort is asked
/// for. `Some` hands the line to the function, which writes the line as it wants it written
/// and owes no terminator: the marking of `--debug` uses this, because the reference writes a
/// marked line with a newline of its own and the marking under it, whatever ended the line it
/// read.
pub type Print<'a> = Option<&'a (dyn Fn(&mut dyn Write, &[u8]) -> io::Result<()> + Sync)>;

/// An input of a merge or of an external sort.
#[derive(Clone, Debug)]
pub enum Input {
    /// The file at `path`.
    Path(PathBuf),
    /// Standard input. A caller passes it for at most one input.
    Stdin,
}

/// The output of a merge or of an external sort.
///
/// An output file that one of the inputs also names is copied to a temporary file
/// first, so that reading it while writing it works, as it does with uutils.
#[derive(Clone, Debug)]
pub enum Output {
    /// Standard output.
    Stdout,
    /// The file at `path`, which is made before any line is read.
    Path(PathBuf),
}

/// How many inputs a merge may keep open at once.
#[derive(Clone, Copy, Debug)]
pub struct Batch(usize);

impl Batch {
    /// The smallest batch a merge accepts.
    pub const MIN: usize = 2;

    /// `new` takes a batch the caller read from `--batch-size`.
    ///
    /// `None` is what the caller expects: uutils refuses a batch below [`Batch::MIN`]
    /// with its own message, so the caller writes that message instead of an error of
    /// this library.
    #[must_use]
    pub const fn new(count: usize) -> Option<Batch> {
        if count < Self::MIN {
            None
        } else {
            Some(Batch(count))
        }
    }

    /// `get` returns the count of inputs a merge keeps open at once.
    #[must_use]
    pub const fn get(self) -> usize {
        self.0
    }

    /// `count` returns the batch a merge of this run really uses, which is the asked
    /// for batch held down by the file descriptors that are still free.
    #[must_use]
    pub(crate) fn count(self) -> usize {
        temp::effective_batch(self.0)
    }
}

impl Default for Batch {
    /// `default` is the batch of uutils without `--batch-size`: a quarter of the file
    /// descriptor limit, between 32 and 256, and 64 where that limit is unknown.
    fn default() -> Batch {
        const DIVISOR: usize = 4;
        const MIN: usize = 32;
        const MAX: usize = 256;
        match temp::file_limit() {
            Some(limit) => Batch((limit / DIVISOR).clamp(MIN, MAX)),
            None => Batch(64),
        }
    }
}

/// How much line text one run of the external sort may hold.
#[derive(Clone, Copy, Debug)]
pub struct Budget(usize);

impl Budget {
    /// The most bytes one run aims for: the largest automatic size of uutils. A run
    /// keeps 32-bit line positions, and the budget changes no byte of the output.
    pub const MAX: usize = 1 << 30;

    /// `new` takes the bytes the caller read from `-S`, held below [`Budget::MAX`]. A
    /// small size is taken as it stands: the reference takes the size it is given, and
    /// the runs of a sort are as small as that size asks for. A run grows past the
    /// budget to end a line that is longer than the budget.
    #[must_use]
    pub fn new(bytes: usize) -> Budget {
        Budget(bytes.min(Self::MAX))
    }

    /// `get` returns the bytes of line text one run holds.
    #[must_use]
    pub const fn get(self) -> usize {
        self.0
    }
}

/// What went wrong. Every variant names one kind of failure, so a caller can answer
/// each of them with its own message.
#[derive(Debug)]
pub enum Error {
    /// An input could not be opened or read. `path` names the file, and `None` names
    /// standard input.
    Read {
        /// The input that could not be read.
        path: Option<PathBuf>,
        /// The failure of the system call.
        source: io::Error,
    },
    /// The output could not be written.
    Write {
        /// The output file, or `None` for standard output.
        path: Option<PathBuf>,
        /// The failure of the system call.
        source: io::Error,
    },
    /// A temporary file could not be made in a folder that exists.
    TemporaryFile {
        /// The path that was refused.
        path: PathBuf,
        /// The failure of the system call.
        source: io::Error,
    },
    /// A temporary folder could not be made inside a folder the caller named.
    TemporaryFolder {
        /// The folder the caller named, which is the one that refused the folder.
        parent: PathBuf,
        /// The failure of the system call.
        source: io::Error,
    },
    /// The compress program could not be started.
    CompressStart {
        /// The program named by the caller.
        program: OsString,
        /// The failure of the system call.
        source: io::Error,
    },
    /// The compress program ended with a status that says it failed.
    CompressExit {
        /// The program named by the caller.
        program: OsString,
    },
    /// No folder was named for the temporary files.
    NoTempFolder,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Read { path, source } => match path {
                Some(path) => write!(f, "cannot read {}: {source}", path.display()),
                None => write!(f, "cannot read standard input: {source}"),
            },
            Error::Write { path, source } => match path {
                Some(path) => write!(f, "cannot write {}: {source}", path.display()),
                None => write!(f, "cannot write standard output: {source}"),
            },
            Error::TemporaryFile { path, source } => {
                write!(f, "cannot make temporary file {}: {source}", path.display())
            }
            Error::TemporaryFolder { parent, source } => {
                write!(
                    f,
                    "cannot make temporary folder in {}: {source}",
                    parent.display()
                )
            }
            Error::CompressStart { program, source } => {
                write!(f, "cannot start {}: {source}", program.to_string_lossy())
            }
            Error::CompressExit { program } => {
                write!(f, "{} ended badly", program.to_string_lossy())
            }
            Error::NoTempFolder => write!(f, "no folder for temporary files"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Read { source, .. } | Error::Write { source, .. } => Some(source),
            Error::TemporaryFile { source, .. }
            | Error::TemporaryFolder { source, .. }
            | Error::CompressStart { source, .. } => Some(source),
            Error::CompressExit { .. } | Error::NoTempFolder => None,
        }
    }
}

/// Merges the ordered `inputs` into `output`.
///
/// The inputs are not sorted. The merge takes, of the lines the inputs stand on, the
/// one `compare` calls the least, and a line of an earlier input wins a compare that
/// says equal. With `format.unique`, a line equal to the line written before it is
/// dropped, which `equal` decides. No more than `batch` inputs are open at once: the
/// rest is merged in batches whose middle results go to temporary files in
/// `scratch`.
///
/// `compare` and `equal` receive what [`Key`] says the merge compares: the key that
/// `key` builds for each line the merge reads, or the line itself where `key` is `None`.
/// A caller that sorts its own runs too therefore builds the keys of a run the same way
/// it builds the keys here, or the merge and the runs disagree about which line is the
/// lesser. `print` says how one line reaches the output; see [`Print`].
///
/// # Errors
///
/// [`Error::Read`] when an input cannot be opened or read, [`Error::Write`] when the
/// output cannot be written, [`Error::TemporaryFile`] and
/// [`Error::TemporaryFolder`] when a temporary file or folder cannot be made,
/// [`Error::CompressStart`] and [`Error::CompressExit`] for a compress program
/// that will not run or ends badly.
#[allow(
    clippy::too_many_arguments,
    reason = "a merge takes its inputs, its output, its order and its temporaries in one call"
)]
pub fn merge<C, E>(
    inputs: &[Input],
    output: Output,
    format: Format,
    batch: Batch,
    scratch: &Scratch,
    compare: C,
    equal: E,
    key: Key<'_>,
    print: Print<'_>,
) -> Result<(), Error>
where
    C: FnMut(&[u8], &[u8]) -> std::cmp::Ordering,
    E: FnMut(&[u8], &[u8]) -> bool,
{
    let merged = merge::run(
        inputs, output, format, batch, scratch, compare, equal, key, print,
    );
    temp::wait_if_signal();
    merged
}

/// Sorts the lines of `inputs` into `output` with less memory than the input needs.
///
/// Each run holds at most `budget` bytes of line text. `sort_run` sorts the lines of
/// one run and returns their order, so the caller sorts with its own string sort, such
/// as `sortnet_strsort::sorted_positions`. The runs go to temporary files in `scratch`
/// and are merged as in [`merge`], so `compare`, `equal`, `key` and `format` mean the
/// same here as there. An input of at most two runs never makes a temporary file.
///
/// `print` says how one line of the merge of the runs reaches the result; see [`Print`].
/// The runs themselves are written as their lines stand.
///
/// # Errors
///
/// The errors of [`merge`], and the errors of reading a run.
#[allow(
    clippy::too_many_arguments,
    reason = "a sort takes its inputs, its output, its order, its budget and its temporaries in one call"
)]
pub fn sort<C, E, S>(
    inputs: &[Input],
    output: Output,
    format: Format,
    budget: Budget,
    batch: Batch,
    scratch: &Scratch,
    compare: C,
    equal: E,
    sort_run: S,
    key: Key<'_>,
    print: Print<'_>,
) -> Result<(), Error>
where
    C: FnMut(&[u8], &[u8]) -> std::cmp::Ordering,
    E: FnMut(&[u8], &[u8]) -> bool,
    S: FnMut(&[&[u8]]) -> Vec<u64>,
{
    let sorted = run::sort(
        inputs, output, format, budget, batch, scratch, compare, equal, sort_run, false, None, key,
        print,
    );
    temp::wait_if_signal();
    sorted.map(drop)
}

/// Like [`sort`], but inputs that end within the first run come back unsorted.
///
/// A caller whose sort in memory is faster than the write of one run uses this.
/// `Some` holds the bytes of all inputs, each input ended by the terminator, and
/// nothing is written to `output`. `None` means that `output` holds the result, as
/// with [`sort`]. Inputs of no byte at all give `None`.
///
/// `reads` plays the two reads of the reference over the first run, for an input whose size
/// no one can name before the run: see [`Reads`]. Pass `None` where the sizes of the inputs
/// are known and the caller has asked for the folder of temporary files itself.
///
/// `print` says how one line of the merge of the runs reaches the result; see [`Print`].
/// The runs themselves are written as their lines stand.
///
/// # Errors
///
/// The errors of [`sort`].
#[allow(
    clippy::too_many_arguments,
    reason = "a sort takes its inputs, its output, its order, its budget and its temporaries in one call"
)]
pub fn sort_or_read<C, E, S>(
    inputs: &[Input],
    output: Output,
    format: Format,
    budget: Budget,
    batch: Batch,
    scratch: &Scratch,
    compare: C,
    equal: E,
    sort_run: S,
    key: Key<'_>,
    reads: Option<Reads>,
    print: Print<'_>,
) -> Result<Option<Vec<u8>>, Error>
where
    C: FnMut(&[u8], &[u8]) -> std::cmp::Ordering,
    E: FnMut(&[u8], &[u8]) -> bool,
    S: FnMut(&[&[u8]]) -> Vec<u64>,
{
    let sorted = run::sort(
        inputs, output, format, budget, batch, scratch, compare, equal, sort_run, true, reads, key,
        print,
    );
    temp::wait_if_signal();
    sorted
}

/// `descriptor_limit` returns how many file descriptors this process may hold open at
/// once, which is what decides how many inputs a merge can keep open. `None` when the
/// system does not say.
#[must_use]
pub fn descriptor_limit() -> Option<usize> {
    temp::file_limit()
}

/// `reserve_folder` makes the first private folder of `scratch` and takes it away again,
/// which is how a run answers a folder that refuses one. A sort that keeps every run of its
/// own in memory still owes the answer, because the reference asks for its folder as soon as
/// its second read of the input ends.
///
/// # Errors
///
/// [`Error::TemporaryFolder`] when the folder of `scratch` refuses a file.
pub fn reserve_folder(scratch: &Scratch) -> Result<(), Error> {
    temp::Temp::new().reserve(scratch)
}

/// `probe` starts `program` with nothing to read and nothing to write and asks
/// whether it runs. The external sort of uutils answers this question, writes its own
/// warning, and sorts without compression when the answer is no.
///
/// # Errors
///
/// [`Error::CompressStart`] when the program cannot be started.
pub fn probe(program: &OsStr) -> Result<(), Error> {
    compress::probe(program)
}
