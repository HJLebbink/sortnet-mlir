//! The merge of sorted files (`-m`) and the sort of more data than memory holds, both of
//! which `sortnet-extsort` does: the runs, the temporary files, and the merge of the runs.
//!
//! A sort whose inputs fit one run does not come here at all: it keeps the path of
//! `main`, which reads once and sorts once. What comes here is `-m`, and any sort that
//! may need runs, because the inputs are bigger than one run or because their size is
//! not known before they are read. Inputs that turn out to end within one run go back
//! to `main`.
//!
//! The order lives here too. The compare of the merge, the equality of `unique` and the
//! sort of one run are built from one `Keyed`, so the run and the merge cannot disagree
//! about which line is the lesser. uutils cannot have that disagreement either, because it
//! compares with one comparator everywhere.

use std::cmp::Ordering;
use std::ffi::OsString;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use sortnet_extsort::{Batch, Budget, Error, Format, Input, Output, Scratch};
use sortnet_strsort::sorted_positions;

use crate::Failure;
use crate::cli::Cli;
use crate::keyed::Keyed;
use crate::reason;
use crate::sizes::Sizes;
use crate::spill::{self, Reached};

/// The order of the lines of a merge or of a run.
pub(crate) enum Order<'a> {
    /// The bytes of the whole line, with `-r` turning them around.
    Bytes {
        /// Whether the order is the other way round.
        reverse: bool,
    },
    /// A key that `sortnet-textorder` builds for each line.
    Keyed(&'a Keyed),
}

/// What the merge compares, and in which order. It is a type of this module rather than
/// a boxed closure, so that the merge inlines the compare of two byte strings instead of
/// calling through a pointer at every level of its heap.
enum Compare<'a> {
    /// The bytes as they stand, or turned around by `-r`. Whether they are the bytes of a
    /// whole line or of a key is the business of the cursor that hands them out.
    Plain {
        /// Whether the order is the other way round.
        reverse: bool,
    },
    /// The compare of `-V`, whole or of one key of `-k`. No key holds it, so it reads the
    /// whole line.
    Version(&'a Keyed),
}

impl Compare<'_> {
    /// `of` returns the order of two of the bytes that a merge compares.
    fn of(&self, left: &[u8], right: &[u8]) -> Ordering {
        match self {
            Compare::Plain { reverse } => {
                let order = bytes(left, right);
                if *reverse { order.reverse() } else { order }
            }
            Compare::Version(keyed) => keyed.ordered(left, right),
        }
    }
}

/// The count of bytes a compare of two takes as one number each.
const FIRST: usize = 8;

/// `bytes` returns the order of two byte strings, reading the first eight bytes of each
/// as one number before it calls `memcmp`. The merge makes four compares per line it
/// writes, and most pairs of lines differ inside their first eight bytes, where two
/// loads and one compare of the numbers answer the pair with no call at all. Bytes read
/// as a big-endian number order the way the bytes themselves order.
fn bytes(left: &[u8], right: &[u8]) -> Ordering {
    if left.len().min(right.len()) >= FIRST {
        let left = u64::from_be_bytes(left[..FIRST].try_into().unwrap());
        let right = u64::from_be_bytes(right[..FIRST].try_into().unwrap());
        if left != right {
            return left.cmp(&right);
        }
    }
    left.cmp(right)
}

impl Order<'_> {
    /// `compare` returns the compare the merge walks: two keys of lines, or two lines
    /// where the order has no key.
    pub(crate) fn compare(&self) -> impl FnMut(&[u8], &[u8]) -> Ordering + '_ {
        let kind = self.kind();
        move |left, right| kind.of(left, right)
    }

    /// `equal` returns the equality `unique` drops a line on, which is the compare calling
    /// two lines equal.
    pub(crate) fn equal(&self) -> impl FnMut(&[u8], &[u8]) -> bool + '_ {
        let kind = self.kind();
        move |left, right| kind.of(left, right) == Ordering::Equal
    }

    /// `kind` returns how the merge compares what its cursors hand out: the keys of the
    /// lines where the order has keys, and the lines themselves where it has none, which
    /// is the byte order and `-V`, whole or of one key.
    fn kind(&self) -> Compare<'_> {
        match self {
            Order::Bytes { reverse } => Compare::Plain { reverse: *reverse },
            Order::Keyed(keyed) if keyed.compares_keys() => Compare::Plain {
                reverse: keyed.keys_descend(),
            },
            Order::Keyed(keyed) => Compare::Version(keyed),
        }
    }

    /// `run_sort` returns the sort of one run, which agrees with `compare`: the same keys
    /// in the same direction, and lines of equal keys in the order they stood in.
    pub(crate) fn run_sort(&self, threads: usize) -> impl FnMut(&[&[u8]]) -> Vec<u64> + '_ {
        let (keyed, reverse) = match self {
            Order::Bytes { reverse } => (None, *reverse),
            Order::Keyed(keyed) => (Some(*keyed), false),
        };
        move |lines: &[&[u8]]| match keyed {
            Some(keyed) => keyed.positions(lines, false, threads),
            None => {
                let mut positions = sorted_positions(lines, threads);
                // Equal lines hold the same bytes, so turning them around changes no
                // output, and the compare turns the whole line around too.
                if reverse {
                    positions.reverse();
                }
                positions
            }
        }
    }
}

/// `reached` answers whether the reference asks for the folder of its temporary files for
/// `files`, and where in a run that answer comes from.
///
/// A merge is not asked: the reference reads every input of a merge in a thread of its own,
/// and asks for a folder only when the count of its inputs passes what one merge takes, which
/// `sortnet_extsort` answers for itself when its middle results need a file.
pub(crate) fn reached(cli: &Cli, sizes: &Sizes, files: &[OsString]) -> Reached {
    if cli.merge {
        return Reached::Stays;
    }
    let terminator = cli.terminator();
    let room = spill::buffer(sizes.budget, cli.buffer_size.is_some());
    spill::reached(files, terminator, room)
}

/// `run` merges `files`, or sorts them through runs and temporary files, and writes the
/// result to `output`, which is None for standard output. It returns None then.
///
/// A sort whose inputs end within one run writes nothing and returns their bytes, each
/// input ended by the terminator, for `main` to sort in memory.
///
/// `print` says how one line reaches the result, which the marking of `--debug` uses. A merge
/// writes every pass with it, and so does the merge of the runs of a sort, because the reference
/// marks with the very writer of its merge: the marks of one pass are the lines of the pass
/// after it. A run itself goes to its file as its lines stand, with no mark in it.
///
/// `compress` holds the program that compresses the temporary files, which the caller asked for
/// with [`compressed`] before this run started.
#[allow(
    clippy::too_many_arguments,
    reason = "a run takes its inputs, its output, its order, its sizes and its temporaries in one call"
)]
pub(crate) fn run(
    cli: &Cli,
    files: &[OsString],
    output: Option<&Path>,
    sizes: &Sizes,
    keyed: Option<&Keyed>,
    threads: usize,
    compress: Option<OsString>,
    reached: Reached,
    print: sortnet_extsort::Print<'_>,
) -> Result<Option<Vec<u8>>, Failure> {
    let order = match keyed {
        Some(keyed) => Order::Keyed(keyed),
        None => Order::Bytes {
            reverse: cli.reverse,
        },
    };
    let inputs: Vec<Input> = files
        .iter()
        .map(|file| {
            if file == "-" {
                Input::Stdin
            } else {
                Input::Path(PathBuf::from(file))
            }
        })
        .collect();
    let format = Format {
        terminator: cli.terminator(),
        unique: cli.unique,
    };
    let batch = Batch::new(sizes.batch).expect("the batch is not below the least batch");
    // The size one run holds is the size of the reads the reference plays, which is the
    // answer of `spill::buffer` for the size `-S` named or for the one the inputs and the
    // memory of the machine give. The reference clamps that one size once, and both the runs
    // and the reads of a run are held to it.
    let room = spill::buffer(sizes.budget, cli.buffer_size.is_some());
    let budget = Budget::new(room);
    let scratch = match &compress {
        None => Scratch::new(folders(cli)),
        Some(named) => Scratch::new(folders(cli)).map(|plain| plain.compressing(named.clone())),
    }
    .map_err(failure)?;
    let destination =
        output.map_or_else(|| Output::Stdout, |path| Output::Path(path.to_path_buf()));
    // The reference makes its folder when its second read of the input ends with a buffer
    // still full. A run that reads less than that never asks, and a run that reads more asks
    // even when every one of its own runs stays in memory.
    if reached == Reached::Spills {
        sortnet_extsort::reserve_folder(&scratch).map_err(failure)?;
    }
    // The key of a line, which the merge builds once for each line it reads and holds for
    // as long as one of its cursors stands on that line. The orders that compare whole
    // lines, the byte order and `-V` (whole or of one key), build none, and their compare
    // reads the line.
    let build = |line: &[u8], key: &mut Vec<u8>| {
        if let Some(keyed) = keyed {
            keyed.append(line, key);
        }
    };
    let keys: sortnet_extsort::Key = match &order {
        Order::Keyed(keyed) if keyed.compares_keys() => Some(&build),
        Order::Keyed(_) | Order::Bytes { .. } => None,
    };
    // An input that cannot be read twice gave `reached` no bytes to weigh, so nobody could
    // say how far the two reads of the reference come before the run reads them. The reader
    // of the first run plays them and asks for the folder where they end full.
    let reads =
        (reached == Reached::Unknown).then(|| sortnet_extsort::Reads::new(room, format.terminator));
    let outcome = if cli.merge {
        sortnet_extsort::merge(
            &inputs,
            destination.clone(),
            format,
            batch,
            &scratch,
            order.compare(),
            order.equal(),
            keys,
            print,
        )
        .map(|()| None)
    } else {
        sortnet_extsort::sort_or_read(
            &inputs,
            destination.clone(),
            format,
            budget,
            batch,
            &scratch,
            order.compare(),
            order.equal(),
            order.run_sort(threads),
            keys,
            reads,
            print,
        )
    };

    // A compress program that hangs up the pipe in the middle of a temporary file says the
    // same as one that ends with a status of failure: it will not do the work. The sink of
    // that file answers the hang-up, because the sink is the one that knows that its bytes
    // go to the program. uutils names the program for both, and writes nothing, because a
    // temporary file was wanted before the output.
    outcome.map_err(failure)
}

/// `compressed` returns the program that compresses the temporary files, or None when none
/// is named or when the named program will not start.
///
/// The reference asks the question at the start of the run that reads the inputs, in
/// `ext_sort` of `ext_sort/threaded.rs`, where it starts the program and ends it again at
/// once. A run of its own asks the same before it reads, which costs one start and keeps a
/// program that cannot run from costing a run. `-m` is not asked: the merge of the reference
/// goes to `merge::merge`, which never asks, and says nothing for a program that cannot run.
pub(crate) fn compressed(program: &str, cli: &Cli) -> Option<OsString> {
    let named = OsString::from(cli.compress_program.as_deref()?);
    if cli.merge {
        return Some(named);
    }
    match sortnet_extsort::probe(&named) {
        Ok(()) => Some(named),
        // The answer is no: the words are those of uutils and the run goes on uncompressed.
        Err(Error::CompressStart { source, .. }) => {
            eprintln!(
                "{program}: could not run compress program '{}': {}",
                named.to_string_lossy(),
                reason(&source)
            );
            None
        }
        Err(_) => None,
    }
}

/// `folders` returns where the temporary files may go: the folder that the last `-T` names, or
/// the folder of the system where the command line names none. The reference reads one name for a
/// run, so a `-T` behind another takes its place, and a name of no byte at all is no name: such a
/// run asks for its files in the folder it stands in, as the reference does.
fn folders(cli: &Cli) -> Vec<PathBuf> {
    let Some(folder) = cli.temporary_directories.last() else {
        return vec![std::env::temp_dir()];
    };
    if folder.is_empty() {
        return vec![PathBuf::new()];
    }
    vec![PathBuf::from(folder)]
}

/// `failure` returns the words and the kind of a failure of the library, in the words
/// uutils uses for the same thing. The merge and the external sort name no file in these
/// words, neither the output nor an input, which is what the two paths of uutils do; only
/// the name of a temporary folder is named, and that is the folder `-T` gave.
fn failure(error: Error) -> Failure {
    match error {
        // Every input was opened before the run started, so a read that fails here fails
        // in the middle of a file, which uutils names by the words of the system alone.
        Error::Read { source, .. } => Failure::Message(source.to_string()),
        Error::Write { source, .. } if source.kind() == ErrorKind::BrokenPipe => {
            Failure::ClosedPipe
        }
        Error::Write { source, .. } => Failure::Write(format!("write failed: {}", reason(&source))),
        Error::TemporaryFolder { parent, .. } => Failure::Message(format!(
            "cannot create temporary file in '{}':",
            parent.display()
        )),
        Error::TemporaryFile { source, .. } => {
            Failure::Message(format!("failed to open temporary file: {source}"))
        }
        Error::CompressStart { program, source } => Failure::Message(format!(
            "could not run compress program '{}': {}",
            program.to_string_lossy(),
            reason(&source)
        )),
        Error::CompressExit { program } => Failure::Message(format!(
            "'{}' terminated abnormally",
            program.to_string_lossy()
        )),
        Error::NoTempFolder => Failure::Message("no folder for temporary files".to_string()),
    }
}
