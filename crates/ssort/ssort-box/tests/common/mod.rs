#![allow(dead_code)] // The three test targets of this crate read part of these parts each.

//! The parts two runs need to be compared: one input, the same command line for both, and the
//! comparison of status, bytes and words.
//!
//! The reference is the `sort` of uutils coreutils 0.10.0, read with `LC_ALL=C`. Every run of this
//! program is made under `prlimit --as=12582912`: the 12 MiB budget for the file, the static memory and
//! the stack of a program together. The sandbox gives a program 16 MiB, so the budget keeps a margin.

use std::fs;
use std::io::{ErrorKind, Write};
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};

/// The name of the variable that names the program under test. The tests of the build in `target/` leave
/// it unset and run the binary cargo built; the script that tests the assembled program sets it to the
/// file `as` and `ld` made.
pub(crate) const BIN: &str = "SSORT_BOX_BIN";

/// The 12 MiB budget for all that a program maps: the sandbox's 16 MiB less a margin of 4 MiB.
pub(crate) const ADDRESS_LIMIT: &str = "--as=12582912";

/// The names the reference may be found under on the `PATH` of the run.
const NAMES: [&str; 3] = ["uusort", "uu-sort", "sort"];

/// The name every program is called by in a compared message.
pub(crate) const SORT: &str = "sort";

/// What one run answered.
pub(crate) struct Answer {
    pub(crate) status: i32,
    pub(crate) bytes: Vec<u8>,
    pub(crate) words: Vec<u8>,
}

impl Answer {
    /// `words` returns the words of the run with the name of the program written as `sort`, which is how
    /// the two programs are compared although they are named apart.
    pub(crate) fn words(&self) -> String {
        let text = String::from_utf8_lossy(&self.words).into_owned();
        text.replace("uusort", SORT).replace("uu-sort", SORT)
    }
}

/// `binary` answers the program under test: the one the variable names, or the one cargo built.
pub(crate) fn binary() -> String {
    match std::env::var(BIN) {
        Ok(path) if !path.is_empty() => path,
        _ => env!("CARGO_BIN_EXE_ssort-box").to_string(),
    }
}

/// `reference` answers the name of the `sort` of uutils that this machine has, refusing the test where no
/// program on the `PATH` is that sort. It is asked by name, not by a folder, which is how the reference
/// names itself in its own messages.
pub(crate) fn reference() -> String {
    for name in NAMES {
        if let Ok(output) = Command::new(name).arg("--version").output()
            && String::from_utf8_lossy(&output.stdout).contains("uutils coreutils")
        {
            return name.to_string();
        }
    }
    panic!("these tests need the sort of uutils coreutils 0.10.0 on the PATH");
}

/// The folder of the files of one run, removed when the run is done with it.
pub(crate) struct Folder(PathBuf);

static SERIAL: AtomicUsize = AtomicUsize::new(0);

impl Folder {
    /// `new` makes an empty folder of its own under the temporary folder of the machine.
    pub(crate) fn new(case: &str) -> Folder {
        let serial = SERIAL.fetch_add(1, Ordering::Relaxed);
        let name = format!("ssort-box-{case}-{}-{serial}", std::process::id());
        let path = std::env::temp_dir().join(name);
        fs::create_dir_all(&path).expect("the folder of a run could not made");
        Folder(path)
    }

    /// `write` puts one file into the folder and answers its name.
    pub(crate) fn write(&self, name: &str, content: &[u8]) -> String {
        let path = self.0.join(name);
        let mut file = fs::File::create(&path).expect("a file of a run could not be made");
        file.write_all(content)
            .expect("a file of a run could not be written");
        name.to_string()
    }

    /// `path` is the folder a run reads its files from.
    pub(crate) fn path(&self) -> &PathBuf {
        &self.0
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// `ours` runs this program under the memory limit of the sandbox, with `args`, the bytes of the standard
/// input, and the folder it reads its files from where it is given one.
pub(crate) fn ours(args: &[&str], input: &[u8], folder: Option<&Folder>) -> Answer {
    let mut command = Command::new("prlimit");
    command
        .arg(ADDRESS_LIMIT)
        .arg(binary())
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(folder) = folder {
        command.current_dir(folder.path());
    }
    asked(command, input)
}

/// `theirs` runs the reference with the same command line and the same input.
pub(crate) fn theirs(args: &[&str], input: &[u8], folder: Option<&Folder>) -> Answer {
    let mut command = Command::new(reference());
    command
        .args(args)
        .env("LC_ALL", "C")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(folder) = folder {
        command.current_dir(folder.path());
    }
    asked(command, input)
}

/// `asked` starts one program, hands it its input, and collects what it answered. A run that refuses
/// the options it was given, or that reads the files of its operands instead, is gone before a byte of
/// the input is asked for, and the pipe is broken by then. Those bytes were asked for by nobody, so the
/// run is still compared on its status, its answer and its words.
fn asked(mut command: Command, input: &[u8]) -> Answer {
    let mut child = command.spawn().expect("the program could not be started");
    let mut pipe = child.stdin.take().expect("the standard input of a run");
    if let Err(who) = pipe.write_all(input)
        && who.kind() != ErrorKind::BrokenPipe
    {
        panic!("the input could not be written: {who}");
    }
    drop(pipe);
    let Output {
        status,
        stdout,
        stderr,
    } = child
        .wait_with_output()
        .expect("the run could not be waited for");
    Answer {
        status: status.code().unwrap_or(-1),
        bytes: stdout,
        words: stderr,
    }
}

/// `check` runs one command line through a pipe into both programs and compares the two answers.
pub(crate) fn check(case: &str, args: &[&str], input: &[u8]) {
    let mine = ours(args, input, None);
    let hold = theirs(args, input, None);
    compare(case, args, &mine, &hold);
}

/// `check_files` runs one command line over the named files of one folder through both programs. The
/// files hold the same bytes on both sides, so the two runs read one input each.
pub(crate) fn check_files(case: &str, args: &[&str], names: &[&str], input: &[u8]) {
    let folder = Folder::new(case);
    for name in names {
        folder.write(name, input);
    }
    let mut line: Vec<&str> = names.to_vec();
    line.extend(args.iter().copied());
    let mine = ours(&line, input, Some(&folder));
    let hold = theirs(&line, input, Some(&folder));
    compare(case, &line, &mine, &hold);
}

/// `compare` says how the two answers differ, naming the command line that was run.
pub(crate) fn compare(case: &str, args: &[&str], mine: &Answer, hold: &Answer) {
    let line = args.join(" ");
    assert_eq!(
        mine.status, hold.status,
        "{case}: the status of `sort {line}` differs"
    );
    assert_eq!(
        mine.bytes, hold.bytes,
        "{case}: the answer of `sort {line}` differs"
    );
    assert_eq!(
        mine.words(),
        hold.words(),
        "{case}: the words of `sort {line}` differ"
    );
}

/// `drawn` is the source of the inputs the tests draw. One seed gives one input, so a failure is a
/// failure of the same bytes every time the test is run.
pub(crate) struct Drawn(u64);

impl Drawn {
    /// `new` starts a draw at `seed`.
    pub(crate) fn new(seed: u64) -> Drawn {
        Drawn(seed | 1)
    }

    /// `below` answers a number under `bound`.
    pub(crate) fn below(&mut self, bound: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 33) as usize) % bound.max(1)
    }

    /// `one_of` answers one of `choices`.
    pub(crate) fn one_of<'a, T>(&mut self, choices: &[&'a T]) -> &'a T {
        choices[self.below(choices.len())]
    }
}
