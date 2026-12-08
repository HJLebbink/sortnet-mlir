//! The folders and files between the merge and the input, and their removal.
//!
//! Every run of [`merge`](crate::merge) and [`sort`](crate::sort) makes one private
//! folder inside each folder the caller names, and names its files by their number, as
//! uutils names them in `tmp_dir.rs`. The folder goes when the work ends, when it
//! fails, and when a signal ends the program.

use std::collections::hash_map::DefaultHasher;
use std::fs::{self, File};
use std::hash::{Hash, Hasher};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::process;
#[cfg(unix)]
use std::sync::Once;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};

use crate::Error;
use crate::Scratch;

/// The count of private folders this process named, so that no two names are alike.
static SEQUENCE: AtomicU64 = AtomicU64::new(0);

/// The private folders that the running merges and sorts hold. The signal handler takes
/// the lock, removes them and ends the program without giving the lock back. Whoever makes
/// or removes a folder or a file in one holds the lock too, so the handler misses none.
static TEMP: OnceLock<Mutex<Vec<PathBuf>>> = OnceLock::new();

/// The start of a private folder name.
const PREFIX: &str = "sortnet";

/// `tag` returns the part of a private folder name that no other folder of any other
/// run carries. Two programs that die hard leave a folder behind, and the name must
/// not be guessable, so it hashes a count that no two calls share together with the
/// address the loader chose for this code.
fn tag() -> String {
    let drawn = SEQUENCE.fetch_add(1, Ordering::Relaxed);
    let mut hasher = DefaultHasher::new();
    (process::id(), drawn, tag as *const () as usize).hash(&mut hasher);
    format!("{:016x}", hasher.finish())
}

fn registry() -> &'static Mutex<Vec<PathBuf>> {
    TEMP.get_or_init(|| Mutex::new(Vec::new()))
}

fn hold() -> MutexGuard<'static, Vec<PathBuf>> {
    registry().lock().unwrap_or_else(PoisonError::into_inner)
}

/// `remove_temporary_files` removes the private folders of every merge and external
/// sort that has not ended yet. The signal handler of the program calls it before it
/// ends the process, which is what uutils does in `tmp_dir.rs`.
pub fn remove_temporary_files() {
    let mut held = hold();
    for path in held.drain(..) {
        remove_folder(&path);
    }
}

/// `wait_if_signal` waits for a signal handler that is between taking the lock and
/// ending the program, so that the handler and not the ending program has the last
/// word about the folders. Every entry of this library ends with it, as
/// `TmpDirWrapper::wait_if_signal` of uutils does.
pub(crate) fn wait_if_signal() {
    drop(hold());
}

/// `remove_folder` removes the files of `path` and then the folder. An error says the
/// folder was already gone, which the threads of one run race to do.
fn remove_folder(path: &Path) {
    if let Ok(entries) = fs::read_dir(path) {
        for entry in entries.flatten() {
            let _ = fs::remove_file(entry.path());
        }
    }
    let _ = fs::remove_dir(path);
}

/// The temporary files of one merge or external sort.
pub(crate) struct Temp {
    /// The private folders made so far, one for each folder of the caller that a file
    /// went to.
    folders: Vec<PathBuf>,
    /// The count of files this run made, which is also the name of the next one.
    made: usize,
}

impl Temp {
    pub(crate) fn new() -> Temp {
        Temp {
            folders: Vec::new(),
            made: 0,
        }
    }

    /// `reserve` makes the first private folder without writing a file into it. A run that
    /// has finished one run and may want another answers a folder that refuses one the way
    /// uutils does, at the moment the second run begins, even when the lines of both runs
    /// end up staying in memory.
    pub(crate) fn reserve(&mut self, scratch: &Scratch) -> Result<(), Error> {
        while self.folders.is_empty() {
            self.folders.push(make_folder(&scratch.folders[0])?);
        }
        Ok(())
    }

    /// `file` makes the next temporary file, in the folder of its number, and hands
    /// back the open file with its path.
    pub(crate) fn file(&mut self, scratch: &Scratch) -> Result<(File, PathBuf), Error> {
        let wanted = self.made % scratch.folders.len();
        while self.folders.len() <= wanted {
            self.folders
                .push(make_folder(&scratch.folders[self.folders.len()])?);
        }
        let path = self.folders[wanted].join(self.made.to_string());
        self.made += 1;
        let held = hold();
        let file = File::create(&path);
        drop(held);
        match file {
            Ok(file) => Ok((file, path)),
            Err(source) => Err(Error::TemporaryFile { path, source }),
        }
    }
}

impl Drop for Temp {
    fn drop(&mut self) {
        let mut held = hold();
        held.retain(|path| !self.folders.contains(path));
        for path in self.folders.drain(..) {
            remove_folder(&path);
        }
    }
}

/// `make_folder` makes one private folder inside `parent`, with a name that is free.
/// The error names `parent` rather than the private folder, because `parent` is the
/// folder the caller named and the one its words have to name.
fn make_folder(parent: &Path) -> Result<PathBuf, Error> {
    loop {
        let path = parent.join(format!("{PREFIX}-{}-{}", process::id(), tag()));
        let mut held = hold();
        match fs::create_dir(&path) {
            Ok(()) => {
                held.push(path.clone());
                drop(held);
                // The reference installs its answers to the signals that end a run
                // together with the first temporary file, in `init_tmp_dir`, and hands
                // by the error of a handler the system refuses. A run that never makes
                // a folder therefore has no answer of its own to give and dies by the
                // signal it was sent, and a run that does not spill keeps the two
                // descriptors one answer needs for its inputs.
                #[cfg(unix)]
                guard_with_the_run();
                return Ok(path);
            }
            Err(source) if source.kind() == ErrorKind::AlreadyExists => {}
            Err(source) => {
                return Err(Error::TemporaryFolder {
                    parent: parent.to_path_buf(),
                    source,
                });
            }
        }
    }
}

/// The signals uutils answers, whose numbers the unix systems this project runs on
/// agree on.
#[cfg(unix)]
const HANDLED: [core::ffi::c_int; 3] = [1, 2, 15];

/// The status with which a signal ends a run, which is the one uutils ends with.
#[cfg(unix)]
const EXIT_ON_SIGNAL: i32 = 2;

/// `install` sets up the handlers that remove the temporary folders before the program ends.
///
/// uutils installs these handlers in `tmp_dir.rs` with the `termination` feature of
/// the `ctrlc` crate, which covers `SIGHUP`, `SIGINT` and `SIGTERM`. Without them a
/// killed program leaves its folders behind. A thread waits for the signals, because
/// the removal locks and allocates, which a signal handler must not do.
///
/// The thread holds the registration, and
/// [`signal_hook::iterator::Signals`] unregisters the handlers when that value is
/// dropped, so the registration stands for the whole life of the process. A run that
/// never makes a folder has no handler: it dies by the signal it was sent, which is
/// the answer a program with no handler gives, and it spends no descriptor on an
/// answer it never owes.
#[cfg(unix)]
fn install() -> std::io::Result<()> {
    let mut signals = signal_hook::iterator::Signals::new(HANDLED)?;
    std::thread::Builder::new().spawn(move || {
        if signals.forever().next().is_some() {
            // The lock is the one `wait_if_signal` takes, so a run that is about
            // to end waits here instead of racing the removal. A run that starts
            // a folder holds this lock over its making and its registration, so
            // a handler that takes it misses no folder.
            let mut held = hold();
            for path in held.drain(..) {
                remove_folder(&path);
            }
            process::exit(EXIT_ON_SIGNAL);
        }
    })?;
    Ok(())
}

/// The guard of this process, installed with its first private folder and kept after
/// it, as the handler of uutils is. A system that refuses the handler leaves the
/// process without one, which is what `init_tmp_dir` of uutils does with a `ctrlc`
/// that fails: the run goes on, and a signal that ends it leaves its folders standing.
#[cfg(unix)]
static GUARD: Once = Once::new();

/// `guard_with_the_run` answers the signals that end a run, once for the process, from
/// the moment its first private folder stands.
#[cfg(unix)]
fn guard_with_the_run() {
    GUARD.call_once(|| {
        // The answer of a system that refuses a handler is left where it stands: the run
        // goes on, as it does for uutils.
        let _ = install();
    });
}

/// `file_limit` returns how many file descriptors this process may hold open, which is
/// what uutils reads with `getrlimit`.
pub(crate) fn file_limit() -> Option<usize> {
    let text = fs::read_to_string("/proc/self/limits").ok()?;
    let line = text
        .lines()
        .find(|line| line.starts_with("Max open files"))?;
    line.split_whitespace().nth(3)?.parse().ok()
}

/// `open_descriptors` counts the file descriptors this process holds open, as
/// `current_open_fd_count` of uutils counts them. The folder itself stands in the count,
/// which holds the batch one lower than uutils would, on the safe side.
pub(crate) fn open_descriptors() -> Option<usize> {
    let entries = fs::read_dir("/proc/self/fd").ok()?;
    Some(entries.filter(|entry| entry.is_ok()).count())
}

/// The descriptors uutils keeps spare while it merges: one for the temporary output, two
/// for the terminal handling, one for a random source, one for luck. This library always
/// counts the random source, though it never opens one.
const RESERVED: usize = 5;

/// `effective_batch` holds the asked-for batch down to the descriptors that are still
/// free, as `effective_merge_batch_size` of uutils does. A merge writes its output
/// besides the inputs it reads, which is the one more descriptor the batch does not
/// cover.
pub(crate) fn effective_batch(requested: usize) -> usize {
    let least = crate::Batch::MIN;
    let mut batch = requested.max(least);
    if let Some(limit) = file_limit() {
        let open = open_descriptors().unwrap_or(least + 1);
        let free = limit.saturating_sub(open.saturating_add(RESERVED));
        batch = if free >= least {
            batch.min(free)
        } else {
            least
        };
    }
    batch
}
