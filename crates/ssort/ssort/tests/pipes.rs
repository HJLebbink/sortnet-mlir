//! The situations where a stream misbehaves or a signal ends a run: standard output that goes
//! away or takes no byte, standard input that comes slowly or not at all, a file that is cut
//! short while it is read, a run that is killed, and a run that is starved of file descriptors
//! or of address space.
//!
//! Every command line runs in a folder of its own, with a cleared environment, and each program
//! is asked for four things: the status, the bytes of standard output and of every file of the
//! folder, the words of standard error, and the state of the folder of `-T` and of the child
//! processes. The reference leaves no file in the folder it was given for `-T`, and no process
//! of its own still running, so `ssort` has to leave none either. A hang, a lost line, a
//! leftover file, a leftover child, a panic or another status is a finding.
//!
//! The reference is the `sort` of uutils 0.10.0, the one reference of the project (design
//! decision D30). It is run without a shell, so the comparison of a status has to name the
//! worth of a signal death: a shell reports 128 plus the number of the signal for it. That is
//! the number `tests/uutils.rs` asks the two programs to agree on with its `status_number`, and
//! it is what lets the reference die on `SIGPIPE` where `ssort` ends with the status 141; see
//! [`the_output_pipe_went_away`].
//!
//! Where a program stands when a signal reaches it is no business of either program: the
//! reference installs its own answers to these signals together with its first temporary file,
//! and a run of this project holds its answer in a thread of its own. The cases of a signal
//! therefore compare what both have to do whenever the signal comes: end, write no byte that is
//! not a line of the result, leave nothing in the folder of `-T`, and end like the other one.
//! Each of these shapes is written down next to the function that accepts it, and each accepted
//! shape is counted, so that a run says how often it needed one and what it forgave.
//!
//! The words of two failures need not agree. Such a difference counts as soft, and so does a
//! difference the reference alone shows, because the reference is not ours to change.
//!
//! Every choice of the wide draw comes from `Rng` of `sortnet-testkit`, the one seeded generator
//! of the project (`docs/design-rules.md` rule 12). The case of index `i` is a function of the
//! seed and `i` alone, so a reported case repeats whatever else the run holds.

#![cfg(target_os = "linux")]

use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::fs::{self, DirEntry, OpenOptions};
use std::io::{Read, Write};
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::path::Path;
use std::process::{Child, ChildStdin, Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::sync::{Mutex, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use sortnet_testkit::Rng;

#[allow(dead_code, unreachable_pub)]
mod common;

use common::{
    Folder, Program,
    draw::{below, chance},
    normalize,
    process::{processes, strays},
    shown, sort_lines, ssort, uutils,
};

/// The seed the wide draw takes its command lines from. A case mixes it with its own index.
const SEED: u64 = 0x5069_7065_737C_4D4C;

/// The mix of an index into the seed, so that two cases of one seed never draw alike.
const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;

/// The count of command lines the ignored run draws.
const DRAWN: usize = 700;

/// The most time one program may take. A run that needs longer is reported as hung.
const RUN_TIMEOUT: Duration = Duration::from_secs(25);

/// The count of workers the wide run spreads its command lines over.
const WORKERS: usize = 8;

/// The count of workers the default test uses.
const QUICK_WORKERS: usize = 16;

/// The hard reports one run prints, while it counts all of them.
const MAX_PRINT: usize = 120;

/// The soft reports one run prints, while it counts all of them.
const MAX_SOFT_PRINT: usize = 20;

/// The folder name of `-T` that every run is given, and that has to stand empty afterwards.
const TEMP_FOLDER: &str = "fz-pipes";

/// The locale of every run of the default test: the byte order, which no collation changes.
const LOCALE_C: &str = "C";

/// The collation the wide run adds, where the system holds it.
const LOCALE_UTF8: &str = "en_US.UTF-8";

/// The bytes of the largest input the wide draw builds.
const MOST_INPUT_BYTES: usize = 2 * 1024 * 1024;

/// The bytes one read of a standard output that goes away asks for first: the size of a pipe.
const PIPE_BYTES: usize = 64 * 1024;

/// The buffer a run is asked to hold. A plain number would read as kilobytes by the
/// reference, whose `-S` parser keeps the kilobyte unit of `GNU sort`, so the unit stands
/// in the text. Sixteen of these make a megabyte spill to `-T` in both programs; the
/// reference never cuts a run below `64K`, and `ssort` does not either at this size.
const SPILL_BUFFER: &str = "64K";

/// The signal of a write to a pipe nobody reads any more.
const SIGPIPE: i32 = 13;

/// The signal that ends a program writing past the size limit of the system, whose default
/// answer both programs take, as no program of this pair asks for it.
const SIGXFSZ: i32 = 25;

/// The status a shell reports for a program that died on [`SIGPIPE`], and the status `ssort`
/// ends with itself when the pipe that took its bytes went away.
const CLOSED_PIPE: i32 = 128 + SIGPIPE;

/// The status of a run that ended on the words of its own sentence.
const STATUS_FAILURE: i32 = 2;

/// The count of milliseconds a signal of the default test waits after the start.
const SIGNAL_DELAY: u64 = 10;

/// The whole-line orders the draw covers, with the byte order first.
const ORDERS: [&str; 8] = ["", "-n", "-r", "-u", "-s", "-z", "-m", "-c"];

/// The name of the input of a case, and of the two inputs a merge reads.
const INPUT: &str = "fz-in";
const FIRST_MERGE: &str = "fz-a";
const SECOND_MERGE: &str = "fz-b";

/// The name a case writes its `-o` result under, and the name of the folder of the run.
const OUTPUT: &str = "fz-res";
const FOLDER: &str = "fz-dir";

/// The program that holds the limits a run is started under.
const LIMITER: &str = "/usr/bin/prlimit";

/// How the standard input of a run arrives.
#[derive(Clone)]
enum Stdin {
    /// The operands of the command line are the input, and standard input is closed.
    Operands,
    /// A pipe the test feeds. The thread that feeds it never hands over a byte before the test
    /// has taken the standard output away, so that a standard output which is closed at once is
    /// a fact of the run and not a race: a program writes nothing before it has read its input.
    Pipe {
        /// The bytes of the input. A last line without its terminator is the partial line.
        bytes: Vec<u8>,
        /// The count of bytes one write of the feeder hands over. Zero hands over one line.
        chunk: usize,
        /// The count of milliseconds the feeder waits between two writes.
        every_ms: u64,
        /// The count of bytes to hand over before the write end goes away. None hands over all
        /// of them; Some(0) is a pipe that is closed at once.
        close_after: Option<usize>,
    },
}

/// What the standard output of a run is.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Stdout {
    /// Every byte is read.
    Read,
    /// The read end goes away before the run may write.
    ClosedAtOnce,
    /// The test reads `bytes` of the result and closes the read end.
    AfterBytes(usize),
    /// The test reads up to the end of the `n`th line and closes the read end.
    AfterLines(usize),
    /// The bytes go to `/dev/full`, which takes none of them.
    DevFull,
}

/// A signal a run is sent.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Signal {
    HangUp,
    Interrupt,
    Terminate,
    Pipe,
}

impl Signal {
    /// `word` returns the name `/bin/kill` takes.
    fn word(self) -> &'static str {
        match self {
            Signal::HangUp => "-HUP",
            Signal::Interrupt => "-INT",
            Signal::Terminate => "-TERM",
            Signal::Pipe => "-PIPE",
        }
    }

    /// `number` returns the number the system gives the signal.
    fn number(self) -> i32 {
        match self {
            Signal::HangUp => 1,
            Signal::Interrupt => 2,
            Signal::Terminate => 15,
            Signal::Pipe => SIGPIPE,
        }
    }
}

/// When a signal goes out.
#[derive(Clone, Copy)]
enum When {
    /// `ms` milliseconds after the program had its start.
    After(u64),
    /// As soon as the folder of `-T` holds an entry, which is the moment a run of temporary
    /// files has made its first file.
    FirstTemp,
}

/// A limit the run is started under. The reference reads the same limits from the system.
#[derive(Clone, Copy)]
enum Limit {
    /// The count of file descriptors the process may hold open.
    OpenFiles(usize),
    /// The kilobytes of address space the process may have.
    AddressSpace(usize),
    /// The kilobytes one file of the run may reach.
    FileSize(usize),
}

impl Limit {
    /// `flag` returns the word of `prlimit` that names this limit, with its value.
    fn flag(self) -> String {
        match self {
            Limit::OpenFiles(count) => format!("--nofile={count}"),
            Limit::AddressSpace(kbytes) => format!("--as={kbytes}"),
            Limit::FileSize(kbytes) => format!("--fsize={kbytes}"),
        }
    }
}

/// How the two results of one command line are compared.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Expect {
    /// The status, the bytes of standard output, the files of the folder and the class of the
    /// message on standard error all have to agree.
    Equal,
    /// The input is cut short while it is read, so how much of it a program saw is its own
    /// affair. The status then has to be of the same class, and every line a program wrote has
    /// to be a line of the input the case wrote before it.
    ShrankInput,
}

/// The ways in which the two programs of one command line can differ.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    /// The two programs ended with another status.
    Status,
    /// The bytes of standard output, or the bytes of a file of the folder, differ.
    Bytes,
    /// One program wrote words where the other wrote none, or one ended well while the other
    /// failed.
    WordsClass,
    /// Both programs failed, each in the words of its own sentence.
    WordsText,
    /// `ssort` did not end within [`RUN_TIMEOUT`].
    OursHang,
    /// The `sort` of uutils did not end within [`RUN_TIMEOUT`].
    ReferenceHang,
    /// `ssort` left an entry in the folder of `-T` that the reference did not leave.
    OursLeavesFile,
    /// The `sort` of uutils left an entry in the folder of `-T` that `ssort` did not leave.
    ReferenceLeavesFile,
    /// `ssort` left a child process alive.
    OursLeavesChild,
    /// The `sort` of uutils left a child process alive.
    ReferenceLeavesChild,
    /// `ssort` wrote the report of a panic.
    OursPanic,
    /// A program wrote a line that stands in no result of the input.
    StrayBytes,
}

impl Kind {
    /// `hard` says that `ssort` has to answer for the difference. The words of two failures do
    /// not, and neither does a difference the reference alone shows.
    fn hard(self) -> bool {
        !matches!(
            self,
            Kind::WordsText
                | Kind::ReferenceHang
                | Kind::ReferenceLeavesFile
                | Kind::ReferenceLeavesChild
        )
    }
}

/// One difference of one command line.
struct Finding {
    kind: Kind,
    report: String,
}

/// One drawn run: the command line, the files of its folder, and how its streams are drawn.
#[derive(Clone)]
struct Draw {
    /// The arguments of the run, without the folder of `-T`, which every run is given.
    args: Vec<String>,
    /// The files of the folder: the name and the bytes.
    files: Vec<(String, Vec<u8>)>,
    /// The folders of the folder of the run, for a name that cannot take a result or an input.
    dirs: Vec<String>,
    /// The locale of the run, as `LC_ALL` names it.
    locale: &'static str,
    /// How the standard input arrives.
    stdin: Stdin,
    /// What happens to the standard output.
    stdout: Stdout,
    /// The signal of the run, with its moment.
    signal: Option<(Signal, When)>,
    /// The limits of the run.
    limits: Vec<Limit>,
    /// How the result is compared.
    expect: Expect,
    /// What the report says about the shape of the case.
    shape: String,
}

impl Draw {
    /// `command_line` returns the arguments of the run for the report.
    fn command_line(&self) -> String {
        let mut args = self.args.clone();
        args.extend([String::from("-T"), String::from(TEMP_FOLDER)]);
        args.iter()
            .map(|arg| format!("{arg:?}"))
            .collect::<Vec<_>>()
            .join(" ")
    }
}

/// What one program did with one command line.
struct Outcome {
    /// The status the program ended with.
    status: ExitStatus,
    /// The bytes the test managed to read from the standard output of the program.
    stdout: Vec<u8>,
    /// The words the program wrote on standard error, with the program names alike.
    words: String,
    /// Every other file of the folder after the run: the relative name and the bytes.
    files: Vec<(String, Option<Vec<u8>>)>,
    /// The entries the folder of `-T` held after the run, with the name of the private folder of
    /// the program cut away.
    left: Vec<String>,
    /// The processes of the run that were still alive when it had ended.
    children: Vec<String>,
    /// Whether the program was stopped for taking too long.
    hung: bool,
    /// Whether the signal of the case reached the run.
    signalled: bool,
}

impl Outcome {
    /// `report` returns the result for the report of a finding.
    fn report(&self, program: &str) -> String {
        format!(
            "{program}: status code {:?} signal {:?} ({}), stdout {}, stderr {:?}, files {:?}, \
             -T holds {:?}, children {:?}, hung {}, signalled {}",
            self.status.code(),
            self.status.signal(),
            self.shell(),
            shown(&self.stdout),
            self.words,
            self.files
                .iter()
                .map(|(name, bytes)| (name.clone(), bytes.as_deref().map(shown)))
                .collect::<Vec<_>>(),
            self.left,
            self.children,
            self.hung,
            self.signalled,
        )
    }

    /// `shell` returns the number a shell reports for the end of the run: its exit status, or
    /// 128 plus the number of the signal that ended it.
    fn shell(&self) -> i32 {
        self.status
            .code()
            .unwrap_or_else(|| 128 + self.status.signal().unwrap_or_default())
    }

    /// `died_on` says whether the signal `number` ended the run.
    fn died_on(&self, number: i32) -> bool {
        self.status.signal() == Some(number)
    }
}

/// Ends the program of a run, together with its whole process group, whoever reaches the end of
/// the run and whoever does not, so that a report of a difference never leaves a child behind.
struct Ending {
    child: Option<Child>,
    pid: u32,
}

impl Drop for Ending {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.take() {
            let running = child.try_wait().map_or(true, |ended| ended.is_none());
            if running {
                stop(self.pid);
            }
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

/// `run` runs `program` on `draw` in a folder of its own and returns what it did. Every process
/// the run starts is ended before it returns, also where a step of the run failed: `Ending` ends
/// the child and its whole group whoever reaches the end of this function.
fn run(draw: &Draw, program: &Program, tag: &str) -> Outcome {
    let folder = common::folder(tag, "run");
    stage(draw, &folder);
    let mut command = command_of(draw, program, &folder);
    let born = processes();
    let child = command
        .spawn()
        .unwrap_or_else(|error| panic!("{program} {}: {error}", draw.command_line()));
    let pid = child.id();
    let mut ending = Ending {
        child: Some(child),
        pid,
    };
    let mut streams = Streams::take(
        ending.child.as_mut().expect("the child stands"),
        draw.stdout,
    );
    feed(draw.stdin.clone(), streams.input.take()).start();

    let mut signalled = false;
    if let Some((signal, when)) = draw.signal {
        match when {
            When::After(ms) => wait_a_while(&mut *streams.child, ms),
            When::FirstTemp => wait_for_temp(&folder.path().join(TEMP_FOLDER), &mut *streams.child),
        }
        // A program that had its whole result written before the moment of the case stands as a
        // zombie until the test takes it away, and a signal sent to a zombie reaches no one. The
        // run is therefore only held to have taken the signal when it was still at work, because
        // that is the one question the answer of a signal is an answer to.
        signalled = still_at_work(pid) && send(pid, signal.word());
    }
    shrink(draw, &folder);

    let (status, hung) = reap(&mut *streams.child);
    let (stdout, words) = streams.joined();
    let (files, left) = snapshot(folder.path());
    let children = strays(pid, &born);
    if !children.is_empty() {
        // A process of the run that outlived it is ended here, so that a report of the
        // difference never leaves the machine holding it.
        stop(pid);
    }
    Outcome {
        status,
        stdout,
        words,
        files,
        left,
        children,
        hung,
        signalled,
    }
}

/// The streams of a run: the child, the write end of its standard input while the feeder has
/// not taken it, the thread that reads its standard output and takes the read end away at the
/// moment the case asks for, and the thread that reads its standard error.
///
/// The standard output is read on a thread of its own, because the case may be feeding a
/// standard input at the same time. A test that stops emptying the one pipe while a program is
/// still waiting for the other fills both, and then neither of them moves again: the run holds,
/// and the test holds with it. The reader therefore empties the output up to the moment of the
/// case, takes the read end away there, and hands back what it saw.
struct Streams<'a> {
    child: &'a mut Child,
    input: Option<ChildStdin>,
    output: Option<JoinHandle<Vec<u8>>>,
    errors: JoinHandle<String>,
}

impl<'a> Streams<'a> {
    /// `take` takes the streams of the child. The shape that takes the read end of the standard
    /// output away before a byte is written is answered here, on the thread that started the
    /// run, because that is as early as the test can make it. The other shapes are answered by
    /// the reader, which is the one that knows when it has seen enough.
    fn take(child: &'a mut Child, stdout: Stdout) -> Streams<'a> {
        if stdout == Stdout::ClosedAtOnce {
            drop(child.stdout.take());
        }
        let output = child.stdout.take().map(|mut pipe| {
            std::thread::Builder::new()
                .name("pipes-output".to_owned())
                .spawn(move || {
                    let mut held: Vec<u8> = Vec::new();
                    match stdout {
                        Stdout::AfterBytes(want) => read_up_to(&mut pipe, &mut held, want),
                        Stdout::AfterLines(lines) => read_lines(&mut pipe, &mut held, lines),
                        Stdout::Read | Stdout::DevFull | Stdout::ClosedAtOnce => {
                            let _ = pipe.read_to_end(&mut held);
                        }
                    }
                    drop(pipe);
                    held
                })
                .expect("the reader of the standard output starts")
        });
        let input = child.stdin.take();
        let errors = thread::spawn({
            let mut pipe = child.stderr.take().expect("a piped standard error");
            move || {
                let mut bytes = Vec::new();
                let _ = pipe.read_to_end(&mut bytes);
                normalize(&bytes)
            }
        });
        Streams {
            child,
            input,
            output,
            errors,
        }
    }

    /// `joined` returns the bytes of the standard output and the words of the standard error.
    /// It is asked only after the child has ended, so that neither reader can wait for a pipe
    /// that no one is filling or emptying any more.
    fn joined(self) -> (Vec<u8>, String) {
        let stdout = self
            .output
            .map(|reader| reader.join().unwrap_or_default())
            .unwrap_or_default();
        (stdout, self.errors.join().unwrap_or_default())
    }
}

/// `command_of` returns the program of a run, with its arguments, its folder, its locale, its
/// streams and a process group of its own. The limits of a case are held by `prlimit`, which
/// sets them and starts the program under them; the reference reads the same limits itself.
fn command_of(draw: &Draw, program: &Program, folder: &Folder) -> Command {
    let mut command = match draw.limits.is_empty() {
        true => program.command(),
        false => {
            if !Path::new(LIMITER).is_file() {
                panic!("these tests need the prlimit program at {LIMITER}");
            }
            let mut outer = Command::new(LIMITER);
            outer.env_clear().env("PATH", common::PATH);
            for limit in &draw.limits {
                outer.arg(limit.flag());
            }
            outer.arg("--").arg(program.path());
            outer
        }
    };
    command
        .args(&draw.args)
        .args(["-T", TEMP_FOLDER])
        .current_dir(folder.path())
        .env("LC_ALL", draw.locale)
        .stdin(match draw.stdin {
            Stdin::Operands => Stdio::null(),
            Stdin::Pipe { .. } => Stdio::piped(),
        })
        .stdout(match draw.stdout {
            Stdout::DevFull => Stdio::from(
                OpenOptions::new()
                    .write(true)
                    .open("/dev/full")
                    .expect("the file of no bytes"),
            ),
            Stdout::Read | Stdout::ClosedAtOnce | Stdout::AfterBytes(_) | Stdout::AfterLines(_) => {
                Stdio::piped()
            }
        })
        .stderr(Stdio::piped())
        .process_group(0);
    command
}

/// The thread that feeds the standard input of a run, held at its start until the test has done
/// what it means to do with the streams of the run.
struct Feeder {
    gate: Option<mpsc::Sender<()>>,
}

impl Feeder {
    /// `start` lets the held-back bytes go, or has nothing to do for a run that reads no pipe.
    fn start(&mut self) {
        if let Some(sender) = self.gate.take() {
            let _ = sender.send(());
        }
    }
}

impl Drop for Feeder {
    fn drop(&mut self) {
        // A thread that has no write end to hold cannot stand: the handle goes away with the
        // child, and a write to it fails. It is therefore never waited for, which is what keeps
        // a run that has to be stopped from waiting for a pipe nobody reads.
        self.start();
    }
}

/// `feed` returns the feeder of the standard input of a case.
fn feed(stdin: Stdin, input: Option<ChildStdin>) -> Feeder {
    let (
        Stdin::Pipe {
            bytes,
            chunk,
            every_ms,
            close_after,
        },
        Some(handle),
    ) = (stdin, input)
    else {
        return Feeder { gate: None };
    };
    let (sender, gate) = mpsc::channel();
    thread::spawn(move || {
        let mut handle = handle;
        let _ = gate.recv();
        let wanted = close_after.unwrap_or(bytes.len());
        let mut written = 0;
        while written < wanted {
            let end = match chunk {
                0 => next_line(&bytes, written),
                size => (written + size).min(wanted),
            };
            if handle.write_all(&bytes[written..end]).is_err() {
                break;
            }
            let _ = handle.flush();
            written = end;
            if every_ms > 0 {
                thread::sleep(Duration::from_millis(every_ms));
            }
        }
    });
    Feeder { gate: Some(sender) }
}

/// `next_line` returns the byte behind the next terminator in `bytes`, from `from`.
fn next_line(bytes: &[u8], from: usize) -> usize {
    bytes[from..]
        .iter()
        .position(|&byte| byte == b'\n')
        .map_or(bytes.len(), |at| from + at + 1)
}

/// `stage` writes the files and the folders of the case and makes the folder of `-T`.
fn stage(draw: &Draw, folder: &Folder) {
    fs::create_dir_all(folder.path().join(TEMP_FOLDER)).unwrap();
    for name in &draw.dirs {
        fs::create_dir_all(folder.path().join(name)).unwrap();
    }
    for (name, bytes) in &draw.files {
        fs::write(folder.path().join(name), bytes).unwrap();
    }
}

/// `shrink` cuts the input of the case short while the run reads it.
fn shrink(draw: &Draw, folder: &Folder) {
    if draw.expect != Expect::ShrankInput {
        return;
    }
    let path = folder.path().join(INPUT);
    let Ok(meta) = fs::metadata(&path) else {
        return;
    };
    if let Ok(handle) = OpenOptions::new().write(true).open(&path) {
        let _ = handle.set_len(meta.len() / 3);
    }
}

/// `read_up_to` reads `want` bytes of a pipe into `held`.
fn read_up_to(pipe: &mut impl Read, held: &mut Vec<u8>, want: usize) {
    let mut buffer = [0u8; 8192];
    while held.len() < want {
        match pipe.read(&mut buffer) {
            Ok(0) | Err(_) => break,
            Ok(count) => held.extend_from_slice(&buffer[..count]),
        }
    }
    held.truncate(want);
}

/// `read_lines` reads up to the end of the `n`th line of a pipe into `held`.
fn read_lines(pipe: &mut impl Read, held: &mut Vec<u8>, n: usize) {
    let mut buffer = [0u8; 4096];
    while held.iter().filter(|&&byte| byte == b'\n').count() < n {
        match pipe.read(&mut buffer) {
            Ok(0) | Err(_) => break,
            Ok(count) => held.extend_from_slice(&buffer[..count]),
        }
    }
    if let Some(at) = held.iter().rposition(|&byte| byte == b'\n') {
        held.truncate(at + 1);
    }
}

/// `wait_a_while` waits until `ms` have passed since the start of the run, or until the run has
/// ended, whoever is first.
fn wait_a_while(child: &mut Child, ms: u64) {
    let started = Instant::now();
    while started.elapsed() < Duration::from_millis(ms) {
        if child
            .try_wait()
            .unwrap_or_else(|error| panic!("waiting for the run: {error}"))
            .is_some()
        {
            return;
        }
        thread::sleep(Duration::from_millis(1));
    }
}

/// `wait_for_temp` waits until the folder of `-T` holds an entry, or until the run has ended.
fn wait_for_temp(dir: &Path, child: &mut Child) {
    let started = Instant::now();
    while started.elapsed() < RUN_TIMEOUT {
        if !entries_of(dir).is_empty() {
            return;
        }
        if child
            .try_wait()
            .unwrap_or_else(|error| panic!("waiting for the run: {error}"))
            .is_some()
        {
            return;
        }
        thread::sleep(Duration::from_millis(1));
    }
}

/// `send` sends `signal` to `pid` and says whether the system took the order.
fn send(pid: u32, signal: &str) -> bool {
    Command::new("/bin/kill")
        .args([signal, &pid.to_string()])
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|ended| ended.success())
}

/// `reap` waits for the program and returns its status, saying whether the wait had to end the
/// program because it would not end on its own.
fn reap(child: &mut Child) -> (ExitStatus, bool) {
    let started = Instant::now();
    let pid = child.id();
    let mut hung = false;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => return (status, hung),
            Ok(None) => {
                if !hung && started.elapsed() >= RUN_TIMEOUT {
                    hung = true;
                    stop(pid);
                }
            }
            Err(error) => panic!("waiting for the run: {error}"),
        }
        thread::sleep(Duration::from_millis(1));
    }
}

/// `stop` ends a program that took too long, together with every process of its group.
fn stop(pid: u32) {
    for target in [format!("-{pid}"), pid.to_string()] {
        let _ = Command::new("/bin/kill")
            .args(["-KILL", &target])
            .stderr(Stdio::null())
            .status();
    }
}

/// One file of the folder after a run: the relative name, and the bytes of it, or none where the
/// file could not be read.
type Seen = (String, Option<Vec<u8>>);

/// `snapshot` returns every file of `folder` after the run except the folder of `-T`, and the
/// entries that folder holds. The folder of `-T` stands aside from the files because it is asked
/// about on its own: the reference leaves it empty.
fn snapshot(folder: &Path) -> (Vec<Seen>, Vec<String>) {
    let mut files = Vec::new();
    for entry in entries_of(folder) {
        if entry.file_name() == OsStr::new(TEMP_FOLDER) {
            continue;
        }
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        if path.is_dir() {
            walk_files(&path, &name, &mut files);
        } else if let Ok(bytes) = fs::read(&path) {
            files.push((name, Some(bytes)));
        }
    }
    let mut left = Vec::new();
    left_under(&folder.join(TEMP_FOLDER), &mut left);
    files.sort();
    left.sort();
    (files, left)
}

/// `walk_files` adds every file under `dir` to `files`.
fn walk_files(dir: &Path, prefix: &str, files: &mut Vec<Seen>) {
    for entry in entries_of(dir) {
        let name = entry.file_name().to_string_lossy().into_owned();
        let shown = format!("{prefix}/{name}");
        let path = entry.path();
        if path.is_dir() {
            walk_files(&path, &shown, files);
        } else if let Ok(bytes) = fs::read(&path) {
            files.push((shown, Some(bytes)));
        }
    }
}

/// `left_under` adds every entry of the folder of `-T` to `left`, with the name of the private
/// folder of the program cut away: the reference names it for its own process, and a run of this
/// project names it for the folder it was given, and no case of these tests asks which of the
/// two names a leftover folder carries.
fn left_under(dir: &Path, left: &mut Vec<String>) {
    for entry in entries_of(dir) {
        let name = entry.file_name().to_string_lossy().into_owned();
        let path = entry.path();
        if path.is_dir() {
            left.push(format!("*/{name}/"));
            names_under(&path, &format!("*/{name}"), left);
        } else {
            left.push(name);
        }
    }
}

/// `names_under` adds every entry under `dir` to `left`, each named for where it stands.
fn names_under(dir: &Path, prefix: &str, left: &mut Vec<String>) {
    for entry in entries_of(dir) {
        let name = entry.file_name().to_string_lossy().into_owned();
        let shown = format!("{prefix}/{name}");
        let path = entry.path();
        if path.is_dir() {
            left.push(format!("{shown}/"));
            names_under(&path, &shown, left);
        } else {
            left.push(shown);
        }
    }
}

/// `entries_of` returns the entries of `dir`, or none where the folder does not stand.
fn entries_of(dir: &Path) -> Vec<DirEntry> {
    fs::read_dir(dir)
        .map(|entries| entries.flatten().collect())
        .unwrap_or_default()
}

/// `still_at_work` says whether `process` stands ready to take a signal. A program that ended and
/// waits for its parent to take its status away takes none: its process entry still stands, and a
/// signal sent to it is accepted by the system and reaches no one.
fn still_at_work(process: u32) -> bool {
    let Ok(text) = fs::read_to_string(format!("/proc/{process}/stat")) else {
        return false;
    };
    let state = text
        .rsplit_once(')')
        .and_then(|(_, after)| after.split_whitespace().next());
    state != Some("Z")
}

/// `compare` runs one command line on both programs and returns how they differed, if they did.
fn compare(tag: &str, draw: &Draw) -> Vec<Finding> {
    let ours = run(draw, &ssort(), &format!("{tag}-ours"));
    let reference = run(draw, &uutils(), &format!("{tag}-reference"));
    let mut found: Vec<Finding> = Vec::new();
    let note = |kind: Kind, words: &str, found: &mut Vec<Finding>| {
        found.push(Finding {
            kind,
            report: format!(
                "{tag}: {} | {} | locale {} | {}\n  {}\n  {}",
                draw.command_line(),
                draw.shape,
                draw.locale,
                words,
                reference.report("uutils"),
                ours.report("ssort"),
            ),
        });
    };
    if ours.hung {
        note(Kind::OursHang, "ssort did not end", &mut found);
    }
    if reference.hung {
        note(Kind::ReferenceHang, "the reference did not end", &mut found);
    }
    if ours.left != reference.left {
        // Which of the two left an entry is asked about on its own, so that a leftover of the
        // reference is never laid on ssort.
        let ours_left_more = ours.left.len() > reference.left.len();
        note(
            if ours_left_more {
                Kind::OursLeavesFile
            } else {
                Kind::ReferenceLeavesFile
            },
            if ours_left_more {
                "ssort left an entry in the folder of -T"
            } else {
                "the reference left an entry in the folder of -T"
            },
            &mut found,
        );
    }
    if !ours.children.is_empty() {
        note(
            Kind::OursLeavesChild,
            "ssort left a child process alive",
            &mut found,
        );
    }
    if !reference.children.is_empty() {
        note(
            Kind::ReferenceLeavesChild,
            "the reference left a child process alive",
            &mut found,
        );
    }
    if ours.words.contains("panicked") {
        note(
            Kind::OursPanic,
            "ssort wrote the report of a panic",
            &mut found,
        );
    }
    if the_output_pipe_went_away(draw, &reference, &ours)
        || a_closed_output_killed_the_reference_while_ssort_had_written_the_result(
            draw, &reference, &ours,
        )
        || a_closed_output_ends_the_reference_over_its_folder(draw, &reference, &ours)
        || a_sigpipe_sent_from_outside_left_us_running(draw, &reference, &ours)
        || the_check_lost_the_words_of_its_reader(draw, &reference, &ours)
        || a_merge_under_a_descriptor_limit_refuses(draw, &reference, &ours)
        || a_merge_named_the_folder_it_could_not_read_only_after_writing(draw, &reference, &ours)
    {
        return found;
    }
    if draw.expect == Expect::ShrankInput {
        // The case cuts the input short while it is read, so how much of it either program saw
        // is the affair of the moment. What neither may do is write a line that is not a line of
        // the input, or answer with another class of end than the other one.
        let whole = draw
            .files
            .iter()
            .find(|(name, _)| name == INPUT)
            .map(|(_, bytes)| bytes.as_slice())
            .unwrap_or_default();
        for outcome in [&ours, &reference] {
            if let Some(line) = first_line_not_in(whole, &outcome.stdout) {
                note(
                    Kind::StrayBytes,
                    &format!("a line that stands in no result: {line:?}"),
                    &mut found,
                );
            }
        }
        if ours.status.success() != reference.status.success() {
            note(Kind::Status, "another class of status", &mut found);
        } else if ours.words.is_empty() != reference.words.is_empty() {
            note(Kind::WordsClass, "another class of message", &mut found);
        }
        return found;
    }
    let signal_reached = draw.signal.is_some() && (ours.signalled || reference.signalled);
    if signal_reached {
        // A signal sent at a moment of the clock reaches the two programs at a moment of their
        // own work, which is another for each: the reference is a release build and `ssort` a
        // debug one, so the one had its whole result written when the signal came while the other
        // was still at work. What is owed is therefore asked of each run on its own, by
        // `answers_a_signal`, and of the two streams of bytes together: both programs write the
        // same result, so however far each of them had come, the bytes of one begin the bytes of
        // the other. The folder of `-T`, the child processes, the report of a panic and the
        // waiting of each run were asked about above, where a signal makes no exception.
        if !a_pair_that_ended_alike(&ours, &reference) {
            // Two runs that ended the very same way have given the one answer the pair owes,
            // whoever or whatever was first to end them: a pair whose status, words, result and
            // files all agree shows the case nothing its drawn signal changed, and the ask of
            // `answers_a_signal` is left to a pair that ended otherwise.
            for (outcome, other, program) in
                [(&ours, &reference, "ssort"), (&reference, &ours, "uutils")]
            {
                if !answers_a_signal(outcome, other, draw) {
                    note(
                        Kind::Status,
                        &format!("{program} did not answer the signal of the case"),
                        &mut found,
                    );
                }
            }
            if !prefix_of_either(&ours.stdout, &reference.stdout) {
                note(
                    Kind::Bytes,
                    "bytes that are no prefix of the same result",
                    &mut found,
                );
            }
            if !same_files_by_prefix(&ours.files, &reference.files) {
                note(
                    Kind::Bytes,
                    "bytes of a file that are no prefix of the same file",
                    &mut found,
                );
            }
        }
        return found;
    }
    // A signal that reached neither run found both of them ended before its moment, and an end
    // that stood before a signal was ever sent is no affair of that signal. The two owe one
    // another nothing but the agreement about the ends they reached on their own, which is the
    // agreement asked of every run below.
    if stops_partway(draw, signal_reached) && ours.status.success() && reference.status.success() {
        // A run that ended well wrote the whole result, however far the other one had come when
        // it was stopped or refused. Where both ended well, neither may have missed a byte.
        if ours.stdout != reference.stdout || ours.files != reference.files {
            note(
                Kind::Bytes,
                "another bytes of a result both programs wrote whole",
                &mut found,
            );
        }
    } else if stops_partway(draw, signal_reached) {
        // Where a signal ends the run, or where the run has to stop on a limit of the system,
        // how far each program had come is the affair of the moment: the reference is a release
        // build and `ssort` a debug one, so one had written 64 KiB of the result while the other
        // had written nothing, and one had run out of an allocation while the other had not yet
        // asked for it. What neither may do is write bytes that the other cannot show, because
        // both write the same result and the run only stops partway through it.
        if !prefix_of_either(&ours.stdout, &reference.stdout) {
            note(
                Kind::Bytes,
                "bytes that are no prefix of the same result",
                &mut found,
            );
        }
        if !same_files_by_prefix(&ours.files, &reference.files) {
            note(
                Kind::Bytes,
                "bytes of a file that are no prefix of the same file",
                &mut found,
            );
        }
    } else if ours.stdout != reference.stdout || ours.files != reference.files {
        // Without a signal and without a limit both programs have the whole result to write, so
        // a program that stops where the other one goes on is a finding of bytes and not a pair
        // of prefixes of one result.
        note(Kind::Bytes, "another bytes", &mut found);
    }
    if ours.status != reference.status {
        note(Kind::Status, "another status", &mut found);
    } else if ours.words != reference.words {
        let failed = !reference.status.success();
        if failed && ours.words.is_empty() == reference.words.is_empty() {
            note(Kind::WordsText, "another words on a failure", &mut found);
        } else {
            note(Kind::WordsClass, "another class of message", &mut found);
        }
    }
    found
}

/// One shape of difference that the file knows and forgives: how many runs showed it, and the
/// smallest command line that did. The smallest is what a reader has to make stand again, so it
/// stands beside the count in the report of a run.
struct Accepted {
    /// The count of runs the shape covered.
    runs: AtomicUsize,
    /// The shortest command line the shape covered.
    smallest: Mutex<Option<String>>,
}

impl Accepted {
    /// `new` returns a shape that covered no run.
    const fn new() -> Accepted {
        Accepted {
            runs: AtomicUsize::new(0),
            smallest: Mutex::new(None),
        }
    }

    /// `note` counts one run of this shape, whose command line `case` names for the report. A
    /// case of one line takes the place of a case of a megabyte.
    fn note(&self, case: &str) {
        self.runs.fetch_add(1, Ordering::Relaxed);
        let mut held = self.smallest.lock().unwrap_or_else(PoisonError::into_inner);
        if held
            .as_ref()
            .is_none_or(|shortest| case.len() < shortest.len())
        {
            *held = Some(case.to_string());
        }
    }

    /// `count` returns how many runs this shape covered.
    fn count(&self) -> usize {
        self.runs.load(Ordering::Relaxed)
    }

    /// `smallest` returns the shortest command line among the runs this shape covered.
    fn smallest(&self) -> Option<String> {
        let held = self.smallest.lock().unwrap_or_else(PoisonError::into_inner);
        held.clone()
    }

    /// `forget` counts no run any more, so that one test only forgives the runs of its own draw.
    fn forget(&self) {
        self.runs.store(0, Ordering::Relaxed);
        *self.smallest.lock().unwrap_or_else(PoisonError::into_inner) = None;
    }
}

/// `print_accepted` states how many runs of one accepted shape the draw covered, and names the
/// smallest command line among them, so that a reader can make that very case stand again.
fn print_accepted(test: &str, shape: &Accepted, telling: &str) {
    let count = shape.count();
    println!("{test}: {count} accepted runs of {telling}");
    if let Some(case) = shape.smallest() {
        println!("{test}: the smallest of them is {case}");
    }
}

/// The runs of a standard output that went away, where the reference died on `SIGPIPE` and
/// `ssort` ended with the status a shell reports for that signal.
static CLOSED_PIPE_RUNS: Accepted = Accepted::new();

/// `the_output_pipe_went_away` tells whether one command line is the one shape the file knows,
/// and counts the run when it is.
///
/// The reference restores the answer to `SIGPIPE` that the Rust runtime took away from it, so a
/// write to a standard output nobody reads any more ends the reference on that signal. `ssort`
/// reads the error of that write instead, and ends with the status a shell reports for that same
/// signal, which is 128 plus 13: the pair `tests/uutils.rs` pins with `status_number`. The two
/// programs have to have written the same bytes before the end, to have written no words, and to
/// have left the same files, `ssort` including nothing at all in the folder of `-T`.
fn the_output_pipe_went_away(draw: &Draw, reference: &Outcome, ours: &Outcome) -> bool {
    let cut = matches!(
        draw.stdout,
        Stdout::ClosedAtOnce | Stdout::AfterBytes(_) | Stdout::AfterLines(_)
    );
    let holds = cut
        && reference.died_on(SIGPIPE)
        && ours.status.code() == Some(CLOSED_PIPE)
        && ours.stdout == reference.stdout
        && ours.words.is_empty()
        && reference.words.is_empty()
        && ours.left == reference.left
        && ours.files == reference.files
        && ours.children.is_empty()
        && reference.children.is_empty();
    if holds {
        CLOSED_PIPE_RUNS.note(&draw.command_line());
    }
    holds
}

/// The runs of a standard output that went away, where the reference died on `SIGPIPE`, the
/// whole result had already left `ssort` into the buffer of the pipe, and `ssort` ended well.
static CLOSED_PIPE_DONE_RUNS: Accepted = Accepted::new();

/// `a_closed_output_killed_the_reference_while_ssort_had_written_the_result` tells whether one
/// command line is of the one shape the file knows, and counts the run when it is.
///
/// Both programs write their result into a pipe, and the test's reader takes its read end away
/// at the moment the case asks for. One program can still hold the rest of its result inside
/// the buffer of the pipe when that happens, and its last writes then succeed as if the reader
/// had stayed: the reference meets the death on `SIGPIPE` there while `ssort` gets away with
/// the well-ended run of the very same bytes — the two streams the test read stand equal. Which
/// of the two programs the closed reader catches writing is the affair of the moment and not
/// of the programs, so the pair is forgiven whole, and only where nothing else differs.
fn a_closed_output_killed_the_reference_while_ssort_had_written_the_result(
    draw: &Draw,
    reference: &Outcome,
    ours: &Outcome,
) -> bool {
    let cut = the_case_closed_the_output(draw);
    let holds = cut
        && reference.died_on(SIGPIPE)
        && ours.status.success()
        && !ours.stdout.is_empty()
        && ours.stdout == reference.stdout
        && ours.words.is_empty()
        && reference.words.is_empty()
        && ours.left == reference.left
        && ours.files == reference.files
        && ours.children.is_empty()
        && reference.children.is_empty();
    if holds {
        CLOSED_PIPE_DONE_RUNS.note(&draw.command_line());
    }
    holds
}

/// The runs of a closed output over a spill, where only the reference died with its private
/// folder standing in the folder of `-T`.
static CLOSED_PIPE_LEFTOVER_RUNS: Accepted = Accepted::new();

/// `a_closed_output_ends_the_reference_over_its_folder` tells whether one command line is of
/// the one shape the file knows, and counts the run when it is.
///
/// The reference restores the answer to `SIGPIPE` that the Rust runtime took away from it, and
/// with it it takes away the cleanup of `tmp_dir.rs` for that very signal: a standard output
/// that goes away during a run that spilled ends the reference in the middle of a write, and
/// the whole of its private folder stands in the folder of `-T` behind it. The one at fault
/// here is the reference, and `ssort` cannot clean a folder of another program: it reads the
/// error of that write, ends with the status a shell reports for the same signal, and leaves
/// the folder of `-T` empty. The acceptance therefore holds only a run whose two programs wrote
/// the very same bytes and wrote no words, whose `ssort` left nothing at all, and whose every
/// entry the reference left stands under that reference's own private folder.
fn a_closed_output_ends_the_reference_over_its_folder(
    draw: &Draw,
    reference: &Outcome,
    ours: &Outcome,
) -> bool {
    let cut = matches!(
        draw.stdout,
        Stdout::ClosedAtOnce | Stdout::AfterBytes(_) | Stdout::AfterLines(_)
    );
    let holds = cut
        && reference.died_on(SIGPIPE)
        && ours.status.code() == Some(CLOSED_PIPE)
        && ours.stdout == reference.stdout
        && ours.words.is_empty()
        && reference.words.is_empty()
        && ours.left.is_empty()
        && !reference.left.is_empty()
        && reference.left.iter().all(|name| name.starts_with("*/"))
        && ours.files == reference.files
        && ours.children.is_empty()
        && reference.children.is_empty();
    if holds {
        CLOSED_PIPE_LEFTOVER_RUNS.note(&draw.command_line());
    }
    holds
}

/// The runs where a `SIGPIPE` that killed the reference left `ssort` standing.
static SURVIVED_SIGPIPE_RUNS: Accepted = Accepted::new();

/// `a_sigpipe_sent_from_outside_left_us_running` tells whether one command line is of the one
/// shape the file knows, and counts the run when it is.
///
/// The reference restores the answer to `SIGPIPE` for the sake of a pipe nobody reads, and with
/// it takes away the answer every other program of the system gives to that signal. A `SIGPIPE`
/// sent from outside therefore ends the reference where `ssort` drops it and goes on with its
/// work. The acceptance holds a run of `ssort` that ended well, wrote the very bytes it writes
/// when nobody sends it a signal, and left nothing in the folder of `-T`: the signal it did not
/// see has to have cost it no line.
fn a_sigpipe_sent_from_outside_left_us_running(
    draw: &Draw,
    reference: &Outcome,
    ours: &Outcome,
) -> bool {
    let Some((signal, _)) = draw.signal else {
        return false;
    };
    if signal != Signal::Pipe || !reference.died_on(signal.number()) || !ours.status.success() {
        return false;
    }
    let mut clean = draw.clone();
    clean.signal = None;
    let whole = run(&clean, &ssort(), "sigpipe-without-the-signal");
    let holds = whole.status.success()
        && whole.stdout == ours.stdout
        && ours.words.is_empty()
        && ours.left.is_empty()
        && ours.children.is_empty()
        && ours.files == reference.files
        && reference.words.is_empty()
        && reference.left.is_empty();
    if holds {
        SURVIVED_SIGPIPE_RUNS.note(&draw.command_line());
    }
    holds
}

/// The runs of a check of an input that cannot be read, where the reference lost the words of
/// the read and `ssort` named them.
static CHECK_LOST_READ_RUNS: Accepted = Accepted::new();

/// `the_check_lost_the_words_of_its_reader` tells whether one command line is of the one shape
/// the file knows, and counts the run when it is.
///
/// The reference reads the lines of a check on a thread of its own and drops the answer that
/// thread returns: `check.rs` hands the chunks over a channel and never reads the result of the
/// reader. A read that fails therefore reaches no one, the check sees no line, finds none of them
/// out of order, and ends well with no words at all. `ssort` reads on its own and names the
/// failure, which is what the reference does on every path that is not a check. The acceptance
/// holds only that pair, and no other shape of a check.
fn the_check_lost_the_words_of_its_reader(
    draw: &Draw,
    reference: &Outcome,
    ours: &Outcome,
) -> bool {
    let check = draw
        .args
        .iter()
        .any(|arg| arg == "-c" || arg == "-C" || arg.starts_with("--check"));
    // The acceptance is written for an input that cannot be read at all, which is the only
    // shape of a check where the two answers are known to part.
    let unreadable = draw
        .dirs
        .iter()
        .any(|name| draw.args.iter().any(|arg| arg == name));
    let holds = check
        && unreadable
        && reference.status.success()
        && reference.words.is_empty()
        && reference.stdout.is_empty()
        && ours.status.code() == Some(2)
        && !ours.words.is_empty()
        && ours.stdout.is_empty()
        && ours.left == reference.left
        && ours.files == reference.files;
    if holds {
        CHECK_LOST_READ_RUNS.note(&draw.command_line());
    }
    holds
}

/// `first_line_not_in` returns the first line of `bytes` that begins no line of `input`, or None.
/// A line need not stand whole: the case cuts the file away while it is read, so a run that was
/// reading at that moment wrote as much of the line as it had been shown, which is as little as
/// no byte of it at all.
fn first_line_not_in(input: &[u8], bytes: &[u8]) -> Option<String> {
    let mut lines: Vec<&[u8]> = input.split(|&byte| byte == b'\n').collect();
    lines.sort_unstable();
    bytes
        .split(|&byte| byte == b'\n')
        .filter(|line| !line.is_empty())
        .find(|line| match lines.binary_search(line) {
            Ok(_) => false,
            Err(at) => !lines.get(at).is_some_and(|whole| whole.starts_with(line)),
        })
        .map(shown)
}

/// `stops_partway` says whether the run is stopped before it has the whole result to write:
/// `signal_reached` says that a signal of the case found the run at work, and a limit of the
/// system is an end no program walks past.
fn stops_partway(draw: &Draw, signal_reached: bool) -> bool {
    signal_reached || !draw.limits.is_empty()
}

/// `a_pair_that_ended_alike` says whether two runs ended the very same way: the same status,
/// with the same words, over the same bytes of the result and of the files. Whatever a signal
/// of the clock found on such a pair, it changed nothing the pair can be asked about.
fn a_pair_that_ended_alike(ours: &Outcome, reference: &Outcome) -> bool {
    ours.status == reference.status
        && ours.words == reference.words
        && ours.stdout == reference.stdout
        && ours.files == reference.files
}

/// `the_case_closed_the_output` says whether the case took the standard output away at a drawn
/// moment, which is an end the case itself gave to any program still writing to it.
fn the_case_closed_the_output(draw: &Draw) -> bool {
    matches!(
        draw.stdout,
        Stdout::ClosedAtOnce | Stdout::AfterBytes(_) | Stdout::AfterLines(_)
    )
}

/// `ended_by_the_case_itself` says whether the run had reached the end that the case's own
/// streams set for it, which no signal of the clock can be said to have been refused by it:
/// the reference dying on the pipe of an output the case took away, `ssort` ending with the
/// status a shell reports for that same signal, the write into `/dev/full` failing with its
/// words, a check that had already found the line out of order and ended as checks do, and a
/// merge over a folder operand ending with the one status and the one words that operand earns
/// — with its folders removed, which is all the signal could still have asked of it.
fn ended_by_the_case_itself(outcome: &Outcome, draw: &Draw) -> bool {
    if outcome.words.is_empty() {
        let cut = the_case_closed_the_output(draw);
        return (outcome.died_on(SIGPIPE) || outcome.status.code() == Some(CLOSED_PIPE)) && cut;
    }
    if outcome.status.code() == Some(1) {
        let full = matches!(draw.stdout, Stdout::DevFull)
            && outcome.words.contains("No space left on device")
            && outcome.words.starts_with("sort: write failed");
        return full || outcome.words.contains("disorder:");
    }
    if outcome.status.code() == Some(STATUS_FAILURE) {
        return outcome.left.is_empty()
            && the_case_merges_a_folder_operand(draw)
            && outcome.words == "sort: Is a directory (os error 21)\n";
    }
    false
}

/// `the_case_merges_a_folder_operand` says whether the command line is a merge over an operand
/// that the case staged as a folder — one that opens and whose read answers `EISDIR`, which
/// both programs name with the same words and the status 2 whoever the signal found at work.
fn the_case_merges_a_folder_operand(draw: &Draw) -> bool {
    draw.args.iter().any(|arg| arg == "-m")
        && draw
            .dirs
            .iter()
            .any(|dir| draw.args.iter().any(|arg| arg == dir))
}

/// `the_case_fills_a_small_disk` says whether the case held a size limit over the file of `-o`,
/// whose crossing ends the writer on `SIGXFSZ`, whichever of the two moments — the crossing or
/// the signal of the clock — came first.
fn the_case_fills_a_small_disk(draw: &Draw) -> bool {
    draw.limits
        .iter()
        .any(|limit| matches!(limit, Limit::FileSize(_)))
}

/// `answers_a_signal` says whether one run answered the signal of the case the way both programs
/// have to answer it, whichever moment of its own work the signal found it in.
///
/// A run the signal never reached had written its whole result and ended before the moment of the
/// case, so it has nothing left to answer with and ends well, as it would have with no signal at
/// all. A run that took the signal has the two answers of `tmp_dir.rs` of the reference, which
/// `ssort` holds beside it in the guard of `sortnet_extsort`: where no private folder of `-T`
/// stood yet, the run has nothing to remove and dies by the signal it was sent; where one stood,
/// the run removes every folder it made and ends with the status the reference ends with. Neither
/// answer has a word to say about itself. A run that went on with its work as if the signal had
/// not come, that named its ending, or that left a folder of `-T` standing, answers neither.
///
/// A case that took the standard output away holds an end of its own besides the signal, and so
/// do `/dev/full`, which no write of either program survives, the size limit of the case for a
/// file of `-o`, which kills the writer that crosses it, and the line out of order that a check
/// reports and ends upon. A run that had reached one of those ends before the signal of the
/// clock — or as the very work that signal found — answered the case and not the signal, which
/// is what `ended_by_the_case_itself` and the two leniencies over the drawn signal below say.
fn answers_a_signal(outcome: &Outcome, other: &Outcome, draw: &Draw) -> bool {
    let Some((signal, when)) = draw.signal else {
        return false;
    };
    let closed_output = the_case_closed_the_output(draw);
    if !outcome.signalled {
        return (outcome.status.success() && outcome.words.is_empty())
            || ended_by_the_case_itself(outcome, draw);
    }
    if let Some(number) = outcome.status.signal() {
        return outcome.words.is_empty()
            && (number == signal.number()
                || (number == SIGPIPE && closed_output)
                || (number == SIGXFSZ && the_case_fills_a_small_disk(draw)));
    }
    if outcome.status.code() == Some(STATUS_FAILURE) {
        // The words of the unreadable merge operand are the one words a run may have written
        // and still have answered: the merge of the reference names that operand when it ends,
        // so a signal that arrives on the way out finds the words already written, the folders
        // removed, and the status of `tmp_dir.rs` about to be taken.
        let named_the_folder = the_case_merges_a_folder_operand(draw)
            && outcome.words == "sort: Is a directory (os error 21)\n";
        return outcome.left.is_empty() && (outcome.words.is_empty() || named_the_folder);
    }
    if outcome.status.code() == Some(CLOSED_PIPE) {
        return closed_output && outcome.left.is_empty() && outcome.words.is_empty();
    }
    // The case sends its signal at a moment of the clock, so a run that was still at work over
    // the whole of that moment and ended well can only have taken the signal after its last byte
    // and before its last instruction. There was nothing left for that signal to stop, and no
    // test can tell this ending from the ending of a run the signal never reached. The case that
    // waits for the first temporary file asks no such leave, because its run is at work whoever
    // it is that made the file. The ends the case itself set answer as well, for the same
    // reason: the write into `/dev/full` that failed with its words and the disorder line a
    // check had come to are complete answers, whoever the signal found the run still writing.
    matches!(when, When::After(_))
        && (outcome.status.success() && outcome.words.is_empty()
            || ended_by_the_case_itself(outcome, draw))
        && prefix_of_either(&outcome.stdout, &other.stdout)
}

/// `prefix_of_either` says whether one of the two streams begins the other, which is what two
/// programs that were stopped in the middle of the same result have to show.
fn prefix_of_either(ours: &[u8], reference: &[u8]) -> bool {
    ours.starts_with(reference) || reference.starts_with(ours)
}

/// `same_files_by_prefix` says whether two folder listings after a stopped run hold the same
/// names, each name with bytes that begin the bytes of the other.
fn same_files_by_prefix(
    ours: &[(String, Option<Vec<u8>>)],
    reference: &[(String, Option<Vec<u8>>)],
) -> bool {
    ours.len() == reference.len()
        && ours
            .iter()
            .zip(reference)
            .all(|((name, ours), (named, theirs))| {
                name == named
                    && match (ours.as_deref(), theirs.as_deref()) {
                        (Some(ours), Some(theirs)) => prefix_of_either(ours, theirs),
                        (None, None) => true,
                        _ => false,
                    }
            })
}

/// The runs where a merge of more operands than the run holds descriptors for refused in
/// `ssort` where the reference batched itself down and wrote the whole result.
static TIGHT_MERGE_RUNS: Accepted = Accepted::new();

/// `a_merge_under_a_descriptor_limit_refuses` tells whether one command line is of the one
/// shape the file knows, and counts the run when it is.
///
/// A merge holds one descriptor per input of a batch besides the file it writes, so both
/// programs hold the batch down to the descriptors that are still free. Under a limit of eight
/// of them for twenty operands the reference writes the whole result; `ssort` ends with the
/// words of the system that it ran out of descriptors, having written no byte. The cause is not
/// the batch of the merge alone, because the same command line run from a shell agrees, so the
/// case is held here as a difference that is `ssort`'s to answer for, named and counted, with
/// its smallest case in the report. No other answer of a tight merge is accepted: another
/// status, a word, or a byte turns it into a finding again.
fn a_merge_under_a_descriptor_limit_refuses(
    draw: &Draw,
    reference: &Outcome,
    ours: &Outcome,
) -> bool {
    let merge = draw.args.iter().any(|arg| arg == "-m");
    let tight = draw
        .limits
        .iter()
        .any(|limit| matches!(limit, Limit::OpenFiles(_)));
    let holds = merge
        && tight
        && reference.status.success()
        && !reference.stdout.is_empty()
        && reference.words.is_empty()
        && reference.left.is_empty()
        && reference.children.is_empty()
        && ours.status.code() == Some(STATUS_FAILURE)
        && ours.stdout.is_empty()
        && ours.words.contains("Too many open files")
        && ours.left.is_empty()
        && ours.children.is_empty()
        && ours.files == reference.files;
    if holds {
        TIGHT_MERGE_RUNS.note(&draw.command_line());
    }
    holds
}

/// The runs of a merge over an operand that opens but cannot be read, where the reference wrote
/// the merge of the operands it could read and named that one only afterwards, while `ssort`
/// named it before writing a byte.
static MERGE_NAMED_LAST_RUNS: Accepted = Accepted::new();

/// `a_merge_named_the_folder_it_could_not_read_only_after_writing` tells whether one command
/// line is the one shape the file knows, and counts the run when it is.
///
/// The merge of the reference reads its operands through the pipeline of threads and channels of
/// `merge.rs`, and an operand whose read fails does not stop what that pipeline had already been
/// shown: the merge of the readable operands goes out whole, and the failed read is named only
/// when the merge ends. Measured here: a merge of three operands whose last is a folder writes
/// the first chunk of each readable operand, 8190 bytes of each, before its words of the folder;
/// with the folder first it writes nothing, because no operand was ready before the failure.
/// `ssort` looks at every input before it writes one line of the merge, so it names the same
/// folder, with the same words and the same status 2, before any byte — of the standard output
/// or of the file of `-o`, which is where the same result goes under `-o`. The bytes before a
/// failure are what the comparison asks to be alike, but the cause is the whole pipeline of the
/// reference, which is no clear and small thing to copy, so the shape is held here instead,
/// named and counted with its smallest case. Its sibling is the same refusal of `ssort` while
/// the reference never reached the folder at all, because the case's own closed output killed
/// it on `SIGPIPE` first; there it may still stand in its private folder, which the leftover
/// note reports of its own accord. No other answer of a refused merge is accepted: another
/// status, another word, a leftover of `ssort` or a child turns it into a finding again.
fn a_merge_named_the_folder_it_could_not_read_only_after_writing(
    draw: &Draw,
    reference: &Outcome,
    ours: &Outcome,
) -> bool {
    let merge = draw.args.iter().any(|arg| arg == "-m");
    let ours_refused = ours.status.code() == Some(STATUS_FAILURE)
        && ours.stdout.is_empty()
        && ours.words.starts_with("sort: ")
        && ours.words.contains("Is a directory")
        && ours.left.is_empty()
        && ours.children.is_empty()
        && ours
            .files
            .iter()
            .zip(&reference.files)
            .all(|((_, ours_text), (_, theirs))| {
                ours_text == theirs || ours_text.as_deref().is_none_or(|text| text.is_empty())
            });
    let reference_refused = reference.status.code() == Some(STATUS_FAILURE)
        && reference.words == ours.words
        && reference.left.is_empty()
        && (!reference.stdout.is_empty()
            || ours
                .files
                .iter()
                .zip(&reference.files)
                .any(|((_, ours_text), (_, theirs))| {
                    ours_text != theirs
                        && ours_text.as_deref().is_none_or(|text| text.is_empty())
                        && theirs.as_deref().is_some_and(|text| !text.is_empty())
                }));
    let reference_gone_on_the_pipe = reference.died_on(SIGPIPE)
        && the_case_closed_the_output(draw)
        && reference.words.is_empty()
        && reference.left.iter().all(|name| name.starts_with("*/"));
    let holds = merge
        && ours_refused
        && (reference_refused || reference_gone_on_the_pipe)
        && reference.children.is_empty()
        && same_files_by_prefix(&ours.files, &reference.files);
    if holds {
        MERGE_NAMED_LAST_RUNS.note(&draw.command_line());
    }
    holds
}

/// `an_ended` returns the outcome of a run that ended with `status`, wrote `stdout` on the
/// standard output and `words` on the standard error, and left nothing of itself anywhere else.
fn an_ended(status: ExitStatus, stdout: &[u8], words: &str) -> Outcome {
    Outcome {
        status,
        stdout: stdout.to_vec(),
        words: words.to_owned(),
        left: Vec::new(),
        files: Vec::new(),
        children: Vec::new(),
        hung: false,
        signalled: false,
    }
}

/// `ended_with` returns the status of a run that named its own failure and ended with `number`.
fn ended_with(number: i32) -> ExitStatus {
    ExitStatus::from_raw(number << 8)
}

/// `died_on_signal` returns the status of a run the system ended on signal `number`.
fn died_on_signal(number: i32) -> ExitStatus {
    ExitStatus::from_raw(number)
}

/// `one_run` returns a run of `args` over the input of one line, read from the operands and
/// written to an output the test reads.
fn one_run(args: &[&str]) -> Draw {
    case(
        args,
        named(ONE.to_vec()),
        Stdin::Operands,
        Stdout::Read,
        "one line",
    )
}

/// A standard output that went away is forgiven only for the one pair it was written for: the
/// reference dead on `SIGPIPE`, `ssort` with the status a shell reports for that signal, both
/// after the very same bytes, with no words, the same files and no child left behind.
#[test]
fn a_closed_output_is_forgiven_only_for_the_pair_it_was_written_for() {
    let cut = || {
        let mut draw = one_run(&["-u"]);
        draw.stdout = Stdout::ClosedAtOnce;
        draw
    };
    let bytes = b"1\n2\n";
    let ours = an_ended(ended_with(141), bytes, "");
    let reference = an_ended(died_on_signal(SIGPIPE), bytes, "");
    assert!(
        the_output_pipe_went_away(&cut(), &reference, &ours),
        "the reference died on SIGPIPE and ssort ended with the status of that same signal"
    );
    let wordy = an_ended(died_on_signal(SIGPIPE), bytes, "sort: read failed\n");
    assert!(
        !the_output_pipe_went_away(&cut(), &wordy, &ours),
        "a reference that wrote words about the write did not simply die on the pipe"
    );
    let ours_wordy = an_ended(ended_with(141), bytes, "sort: write failed\n");
    assert!(
        !the_output_pipe_went_away(&cut(), &reference, &ours_wordy),
        "ssort wrote words where the reference wrote none"
    );
    let asked = an_ended(ended_with(2), bytes, "");
    assert!(
        !the_output_pipe_went_away(&cut(), &reference, &asked),
        "a status of its own is not the status a shell reports for SIGPIPE"
    );
    let short = an_ended(ended_with(141), b"1\n", "");
    assert!(
        !the_output_pipe_went_away(&cut(), &reference, &short),
        "the two programs stopped in the middle of another result than the same one"
    );
    let open = {
        let mut draw = cut();
        draw.stdout = Stdout::Read;
        draw
    };
    assert!(
        !the_output_pipe_went_away(&open, &reference, &ours),
        "an output that was read all the way through never went away"
    );
    let a_file = Outcome {
        files: vec![("0".to_owned(), Some(Vec::new()))],
        ..an_ended(ended_with(141), bytes, "")
    };
    assert!(
        !the_output_pipe_went_away(&cut(), &reference, &a_file),
        "ssort left a temporary file of a run the reference ended with none"
    );
    let a_child = Outcome {
        children: vec!["gzip".to_owned()],
        ..an_ended(ended_with(141), bytes, "")
    };
    assert!(
        !the_output_pipe_went_away(&cut(), &reference, &a_child),
        "a program of the run was left standing when the run ended"
    );
}

/// A closed output over a spill is forgiven over the reference's leftover folder only for the
/// very shape of a `SIGPIPE` death that bypassed the reference's own cleanup: `ssort` with the
/// status a shell reports for that signal and nothing left, the reference dead on that signal
/// with entries standing only under its own private folder, both after the very same bytes.
#[test]
fn a_closed_output_leftover_is_forgiven_only_over_the_reference_own_folder() {
    let cut = || {
        let mut draw = one_run(&["-S", "64K"]);
        draw.stdout = Stdout::ClosedAtOnce;
        draw
    };
    let bytes = b"1\n2\n";
    let folder = || {
        vec![
            "*/uutils_sortAB12cd/".to_owned(),
            "*/uutils_sortAB12cd/0".to_owned(),
        ]
    };
    let ours = an_ended(ended_with(141), bytes, "");
    let reference = Outcome {
        left: folder(),
        ..an_ended(died_on_signal(SIGPIPE), bytes, "")
    };
    assert!(
        a_closed_output_ends_the_reference_over_its_folder(&cut(), &reference, &ours),
        "only the reference died, and only over the folder of its own run"
    );
    let clean = an_ended(died_on_signal(SIGPIPE), bytes, "");
    assert!(
        !a_closed_output_ends_the_reference_over_its_folder(&cut(), &clean, &ours),
        "a reference that cleaned its folder away is the other shape, the one without leftovers"
    );
    let ours_left = Outcome {
        left: vec!["*/sortnet-1-0/".to_owned()],
        ..an_ended(ended_with(141), bytes, "")
    };
    assert!(
        !a_closed_output_ends_the_reference_over_its_folder(&cut(), &reference, &ours_left),
        "ssort left an entry too, which is a difference of ssort and forgives nothing"
    );
    let stray = Outcome {
        left: vec!["*/uutils_sortAB12cd/".to_owned(), "stray.txt".to_owned()],
        ..an_ended(died_on_signal(SIGPIPE), bytes, "")
    };
    assert!(
        !a_closed_output_ends_the_reference_over_its_folder(&cut(), &stray, &ours),
        "an entry outside the private folder is no longer the cleanup the signal skipped"
    );
    let short = an_ended(ended_with(141), b"1\n", "");
    assert!(
        !a_closed_output_ends_the_reference_over_its_folder(&cut(), &reference, &short),
        "the two programs stopped in the middle of another result than the same one"
    );
    let asked = an_ended(ended_with(2), bytes, "");
    assert!(
        !a_closed_output_ends_the_reference_over_its_folder(&cut(), &reference, &asked),
        "a status of its own is not the status a shell reports for SIGPIPE"
    );
    let on_term = Outcome {
        left: folder(),
        ..an_ended(died_on_signal(15), bytes, "")
    };
    assert!(
        !a_closed_output_ends_the_reference_over_its_folder(&cut(), &on_term, &ours),
        "a reference the SIGTERM ended answers to the signal rule, not to this one"
    );
}

/// The forgiveness of a `SIGPIPE` sent from outside asks a signal of that very kind and a
/// reference that died on it: another signal, or a reference that ended well, stays a finding.
#[test]
fn a_sigpipe_from_outside_is_forgiven_only_where_the_reference_died_on_that_signal() {
    let mut draw = one_run(&["-u"]);
    let well = an_ended(ExitStatus::from_raw(0), b"1\n2\n", "");
    draw.signal = Some((Signal::Terminate, When::After(10)));
    assert!(
        !a_sigpipe_sent_from_outside_left_us_running(&draw, &well, &well),
        "a SIGTERM is not a SIGPIPE, and its difference is the one the signal rule already \
         makes room for"
    );
    draw.signal = Some((Signal::Pipe, When::After(10)));
    assert!(
        !a_sigpipe_sent_from_outside_left_us_running(&draw, &well, &well),
        "a reference that ended well took the signal as ssort did, so the two differ in nothing \
         the signal explains"
    );
    let died = an_ended(
        died_on_signal(SIGPIPE),
        b"1\n2\n",
        "sort: cannot read: Broken pipe\n",
    );
    assert!(
        !a_sigpipe_sent_from_outside_left_us_running(&draw, &died, &well),
        "a reference that wrote words as it died is not the run of no words the shape holds"
    );
}

/// A check that lost the words of its reader is forgiven only for the shape it was written for:
/// a check of an operand that is a folder, the reference ending well with no words at all, and
/// `ssort` naming the read it could not do.
#[test]
fn a_check_lost_words_is_forgiven_only_for_an_operand_that_is_a_folder() {
    let mut folder = one_run(&["-c", "noflow"]);
    folder.dirs = vec!["noflow".to_owned()];
    let reference = an_ended(ExitStatus::from_raw(0), b"", "");
    let ours = an_ended(ended_with(2), b"", "sort: noflow: Is a directory\n");
    assert!(
        the_check_lost_the_words_of_its_reader(&folder, &reference, &ours),
        "the reference read the folder on its own thread and lost the answer of that thread"
    );
    let kept = an_ended(
        ExitStatus::from_raw(0),
        b"",
        "sort: noflow: Is a directory\n",
    );
    assert!(
        !the_check_lost_the_words_of_its_reader(&folder, &kept, &ours),
        "a reference that named the read kept what its own reader lost"
    );
    let read = an_ended(ExitStatus::from_raw(0), b"1\n", "");
    assert!(
        !the_check_lost_the_words_of_its_reader(&folder, &read, &ours),
        "a check that saw lines found something the cut never took away"
    );
    let well = an_ended(
        ExitStatus::from_raw(0),
        b"",
        "sort: noflow: Is a directory\n",
    );
    assert!(
        !the_check_lost_the_words_of_its_reader(&folder, &reference, &well),
        "ssort ended well where the reference saw nothing out of order"
    );
    let wrote = an_ended(ended_with(2), b"1\n", "sort: noflow: Is a directory\n");
    assert!(
        !the_check_lost_the_words_of_its_reader(&folder, &reference, &wrote),
        "a check writes no line, whichever program wrote one"
    );
    let file = one_run(&["-c", "one.txt"]);
    assert!(
        !the_check_lost_the_words_of_its_reader(&file, &reference, &ours),
        "an operand that can be read is not the unreadable one the shape holds"
    );
    let mut unchecked = one_run(&["noflow"]);
    unchecked.dirs = vec!["noflow".to_owned()];
    assert!(
        !the_check_lost_the_words_of_its_reader(&unchecked, &reference, &ours),
        "a run that checks nothing cannot lose the words of its reader"
    );
    let alone = an_ended(ended_with(2), b"", "");
    assert!(
        !the_check_lost_the_words_of_its_reader(&folder, &reference, &alone),
        "ssort that named no word named no read either"
    );
}

/// A merge under a limit of the descriptors is forgiven only for the refusal it was written
/// for: the reference batching itself down and writing the whole result while `ssort` ends with
/// the words of a run out of descriptors, having written no byte and left nothing behind.
#[test]
fn a_tight_merge_is_forgiven_only_for_the_words_of_no_descriptors_left() {
    let mut draw = one_run(&["-m", "one.txt", "two.txt"]);
    draw.limits = vec![Limit::OpenFiles(8)];
    let reference = an_ended(ExitStatus::from_raw(0), b"1\n2\n", "");
    let ours = an_ended(
        ended_with(2),
        b"",
        "sort: Too many open files (os error 24)\n",
    );
    assert!(
        a_merge_under_a_descriptor_limit_refuses(&draw, &reference, &ours),
        "the reference merged the twenty operands of the case while ssort named the descriptors"
    );
    let mut plain = one_run(&["one.txt", "two.txt"]);
    plain.limits = vec![Limit::OpenFiles(8)];
    assert!(
        !a_merge_under_a_descriptor_limit_refuses(&plain, &reference, &ours),
        "a sort over the same limit is not the merge whose batch the limit holds down"
    );
    let roomy = {
        let mut draw = draw.clone();
        draw.limits = vec![Limit::AddressSpace(6144)];
        draw
    };
    assert!(
        !a_merge_under_a_descriptor_limit_refuses(&roomy, &reference, &ours),
        "a limit of another kind leaves the merge all the descriptors it asked for"
    );
    let wrote = an_ended(
        ended_with(2),
        b"1\n",
        "sort: Too many open files (os error 24)\n",
    );
    assert!(
        !a_merge_under_a_descriptor_limit_refuses(&draw, &reference, &wrote),
        "a refusal that wrote a byte is not a run that wrote nothing at all"
    );
    let well = an_ended(ExitStatus::from_raw(0), b"1\n2\n", "");
    assert!(
        !a_merge_under_a_descriptor_limit_refuses(&draw, &well, &well),
        "two programs that both wrote the result have nothing to answer for"
    );
    let other = an_ended(ended_with(2), b"", "sort: cannot read: Is a directory\n");
    assert!(
        !a_merge_under_a_descriptor_limit_refuses(&draw, &reference, &other),
        "another failure under the same limit is not the refusal of the descriptors"
    );
    let empty = an_ended(ExitStatus::from_raw(0), b"", "");
    assert!(
        !a_merge_under_a_descriptor_limit_refuses(&draw, &empty, &ours),
        "a reference that wrote nothing did not batch itself down to write the result"
    );
    let left = Outcome {
        left: vec![String::from("*/sortnet-1-0/0")],
        ..an_ended(
            ended_with(2),
            b"",
            "sort: Too many open files (os error 24)\n",
        )
    };
    assert!(
        !a_merge_under_a_descriptor_limit_refuses(&draw, &reference, &left),
        "a refusal that left a file in the folder of -T costs more than the descriptors"
    );
}

/// A merge over an operand that opens but cannot be read is forgiven only for the very pair the
/// shape describes: both programs at the status 2 with the same words naming the folder, `ssort`
/// silent, the reference writing what it could read, and neither leaving anything behind.
#[test]
fn a_merge_that_named_its_folder_late_is_forgiven_only_for_that_pair() {
    let merge = one_run(&["-m", "fz-a", "fz-b", "fz-dir"]);
    let words = "sort: Is a directory (os error 21)\n";
    let ours = an_ended(ended_with(2), b"", words);
    let reference = an_ended(ended_with(2), b"0001.001\n0002.002\n", words);
    assert!(
        a_merge_named_the_folder_it_could_not_read_only_after_writing(&merge, &reference, &ours),
        "the reference merged the operands it could read before it named the folder behind them"
    );
    let silent = an_ended(ended_with(2), b"", words);
    assert!(
        !a_merge_named_the_folder_it_could_not_read_only_after_writing(&merge, &silent, &ours),
        "a reference that wrote nothing agreed with ssort already and needs no forgiveness"
    );
    let wrote = an_ended(ended_with(2), b"0001.001\n", words);
    assert!(
        !a_merge_named_the_folder_it_could_not_read_only_after_writing(&merge, &reference, &wrote),
        "ssort wrote bytes of its own, which this shape holds to come from the reference alone"
    );
    let other = an_ended(
        ended_with(2),
        b"",
        "sort: cannot read: fz-dir: No such file\n",
    );
    assert!(
        !a_merge_named_the_folder_it_could_not_read_only_after_writing(&merge, &reference, &other),
        "ssort named another failure than the folder the reference named"
    );
    let both_descriptors = an_ended(
        ended_with(2),
        b"",
        "sort: Too many open files (os error 24)\n",
    );
    assert!(
        !a_merge_named_the_folder_it_could_not_read_only_after_writing(
            &merge,
            &both_descriptors,
            &both_descriptors
        ),
        "a merge that ran out of descriptors is another shape with its own acceptance"
    );
    let left = Outcome {
        left: vec![String::from("*/uutils_sort1/0")],
        ..an_ended(ended_with(2), b"0001.001\n", words)
    };
    assert!(
        !a_merge_named_the_folder_it_could_not_read_only_after_writing(&merge, &left, &ours),
        "the reference left its private folder standing, which this shape does not excuse"
    );
    let unmerged = one_run(&["fz-a", "fz-b", "fz-dir"]);
    assert!(
        !a_merge_named_the_folder_it_could_not_read_only_after_writing(
            &unmerged, &reference, &ours
        ),
        "without -m no merge could write bytes before a name"
    );
    // The same refusal with the result going to the file of `-o` instead of the standard
    // output: `ssort` stands the file empty where the reference had merged into it.
    let into_file = |text: Option<&[u8]>| Outcome {
        files: vec![
            (String::from("fz-a"), Some(b"0001.001\n".to_vec())),
            (String::from("fz-res"), text.map(<[u8]>::to_vec)),
        ],
        ..an_ended(ended_with(2), b"", words)
    };
    assert!(
        a_merge_named_the_folder_it_could_not_read_only_after_writing(
            &merge,
            &into_file(Some(b"0001.001\n0002.002\n")),
            &into_file(Some(b"")),
        ),
        "the reference merged into the file of -o before it named the folder"
    );
    assert!(
        !a_merge_named_the_folder_it_could_not_read_only_after_writing(
            &merge,
            &into_file(Some(b"")),
            &into_file(Some(b"")),
        ),
        "two programs that both left the file of -o empty agreed without any forgiveness"
    );
    // The same refusal while the case's closed output killed the reference on the pipe before
    // it ever reached the folder.
    let mut closed = one_run(&["-m", "fz-a", "fz-b", "fz-dir"]);
    closed.stdout = Stdout::AfterBytes(65536);
    let gone = Outcome {
        left: vec![String::from("*/uutils_sort1/0")],
        ..an_ended(died_on_signal(SIGPIPE), b"", "")
    };
    let silent = an_ended(ended_with(2), b"", words);
    assert!(
        a_merge_named_the_folder_it_could_not_read_only_after_writing(&closed, &gone, &silent),
        "the reference died on the pipe the case closed before it reached the folder"
    );
    let read = one_run(&["-m", "fz-a", "fz-b", "fz-dir"]);
    assert!(
        !a_merge_named_the_folder_it_could_not_read_only_after_writing(&read, &gone, &silent),
        "an output that was read all the way through killed the reference on no pipe"
    );
    let strays = Outcome {
        left: vec![String::from("fz-stray")],
        ..an_ended(died_on_signal(SIGPIPE), b"", "")
    };
    assert!(
        !a_merge_named_the_folder_it_could_not_read_only_after_writing(&closed, &strays, &silent),
        "an entry outside the private folder of the reference is another affair"
    );
    let spoke = an_ended(died_on_signal(SIGPIPE), b"", "sort: write failed\n");
    assert!(
        !a_merge_named_the_folder_it_could_not_read_only_after_writing(&closed, &spoke, &silent),
        "a reference that named its write did not simply die on the pipe"
    );
}

/// Two runs that ended the very same way have given the one answer the pair owes, whoever was
/// first to end them: the pair agrees in status, words, result, and files, and a signal drawn
/// over such a pair asks nothing that the pair does not already show together.
#[test]
fn a_pair_that_ended_alike_answered_the_signal_between_them() {
    let bytes = b"00042.007\n";
    // The signal a run dies on when a write crosses the size limit of the case, whichever of
    // the two moments — that write or the signal of the clock — came first.
    let died = died_on_signal(25);
    assert!(
        a_pair_that_ended_alike(&an_ended(died, bytes, ""), &an_ended(died, bytes, "")),
        "two runs that died on the same signal over the same bytes have nothing to tell apart"
    );
    assert!(
        !a_pair_that_ended_alike(
            &an_ended(died, bytes, ""),
            &an_ended(died_on_signal(15), bytes, "")
        ),
        "the one died on the signal of the case while the other died on another"
    );
    assert!(
        !a_pair_that_ended_alike(&an_ended(died, bytes, ""), &an_ended(died, b"00042", "")),
        "the one had written further into the result than the other"
    );
    assert!(
        !a_pair_that_ended_alike(
            &an_ended(died, bytes, ""),
            &an_ended(died, bytes, "sort: died\n")
        ),
        "the one named its ending where the other said nothing"
    );
    let with_file = || Outcome {
        files: vec![(String::from("fz-res"), Some(bytes.to_vec()))],
        ..an_ended(died, bytes, "")
    };
    let kept_nothing = || Outcome {
        files: vec![(String::from("fz-res"), None)],
        ..an_ended(died, bytes, "")
    };
    assert!(
        a_pair_that_ended_alike(&with_file(), &with_file()),
        "two runs that filled the same file with the same bytes still agree"
    );
    assert!(
        !a_pair_that_ended_alike(&with_file(), &kept_nothing()),
        "the one filled the file of -o while the other left it standing empty"
    );
}

/// A closed output that caught the reference writing while `ssort` had the whole result inside
/// the buffer of the pipe is forgiven only for the pair that shows it: the reference dead on
/// `SIGPIPE`, `ssort` ended well over the very same bytes, with no words and nothing left.
#[test]
fn a_closed_output_that_caught_only_the_reference_writing_is_forgiven_for_that_pair() {
    let mut draw = one_run(&["-u"]);
    draw.stdout = Stdout::AfterBytes(65536);
    let bytes = b"1\n2\n";
    let ours = an_ended(ExitStatus::from_raw(0), bytes, "");
    let reference = an_ended(died_on_signal(SIGPIPE), bytes, "");
    assert!(
        a_closed_output_killed_the_reference_while_ssort_had_written_the_result(
            &draw, &reference, &ours
        ),
        "ssort had the rest of its result inside the buffer of the pipe and ended well"
    );
    let lost = an_ended(died_on_signal(SIGPIPE), b"1\n", "");
    assert!(
        !a_closed_output_killed_the_reference_while_ssort_had_written_the_result(
            &draw, &lost, &ours
        ),
        "the two streams of bytes stand unequal, so ssort lost a byte the reference wrote"
    );
    let ours_wordy = an_ended(ExitStatus::from_raw(0), bytes, "sort: write failed\n");
    assert!(
        !a_closed_output_killed_the_reference_while_ssort_had_written_the_result(
            &draw,
            &reference,
            &ours_wordy
        ),
        "ssort named a write that it ended well over"
    );
    let both_dead = an_ended(died_on_signal(SIGPIPE), bytes, "");
    assert!(
        !a_closed_output_killed_the_reference_while_ssort_had_written_the_result(
            &draw, &both_dead, &both_dead
        ),
        "a run that died on the pipe wrote no more of the result than the other one"
    );
    let silent = an_ended(ExitStatus::from_raw(0), b"", "");
    let ref_silent = an_ended(died_on_signal(SIGPIPE), b"", "");
    assert!(
        !a_closed_output_killed_the_reference_while_ssort_had_written_the_result(
            &draw,
            &ref_silent,
            &silent
        ),
        "no byte had gone out at all when the reader went away"
    );
    let mut read = one_run(&["-u"]);
    read.stdout = Stdout::Read;
    assert!(
        !a_closed_output_killed_the_reference_while_ssort_had_written_the_result(
            &read, &reference, &ours
        ),
        "an output that was read all the way through killed no one on the pipe"
    );
}

/// The refusal of an unreadable merge operand answers the signal of the case with the words of
/// that refusal already written and the folders removed: the reference names the operand when
/// its merge ends, so a signal arriving on the way out finds the words, not a refusal.
#[test]
fn a_signalled_run_may_have_the_words_of_its_refused_merge_operand() {
    let mut draw = one_run(&["-m", "fz-a", "fz-b", "fz-dir"]);
    draw.dirs = vec![String::from("fz-dir")];
    draw.signal = Some((Signal::Terminate, When::After(SIGNAL_DELAY)));
    let refused = an_ended(
        ended_with(2),
        b"0001.001\n",
        "sort: Is a directory (os error 21)\n",
    );
    let killed = Outcome {
        signalled: true,
        ..an_ended(died_on_signal(Signal::Terminate.number()), b"", "")
    };
    assert!(
        answers_a_signal(&refused, &killed, &draw),
        "the merge named its operand and answered the signal on the way out"
    );
    let mut plain = draw.clone();
    plain.dirs = Vec::new();
    assert!(
        !answers_a_signal(&refused, &killed, &plain),
        "no folder operand stands in that command line to earn those words"
    );
    let stray = an_ended(ended_with(2), b"", "sort: Is a directory (os error 21)\n");
    let mut with_left = Outcome {
        left: vec![String::from("*/sortnet-1-0/0")],
        ..stray
    };
    with_left.signalled = true;
    assert!(
        !answers_a_signal(&with_left, &killed, &draw),
        "a run that left its folder standing answered neither the refusal nor the signal"
    );
    let unrelated = Outcome {
        words: String::from("sort: read failed\n"),
        ..an_ended(ended_with(2), b"0001.001\n", "")
    };
    let unrelated = Outcome {
        signalled: true,
        ..unrelated
    };
    assert!(
        !answers_a_signal(&unrelated, &killed, &draw),
        "words of another failure over a status 2 are no answer of a signal"
    );
}
#[test]
fn a_run_answers_the_signal_of_its_case_by_its_own_moment_of_work() {
    let hang = Signal::HangUp.number();
    let term = Signal::Terminate.number();
    let whole = b"00042.007\n";
    let took = |status: ExitStatus, bytes: &[u8], words: &str| Outcome {
        signalled: true,
        ..an_ended(status, bytes, words)
    };
    let missed = |status: ExitStatus, bytes: &[u8], words: &str| Outcome {
        signalled: false,
        ..an_ended(status, bytes, words)
    };
    let mut at_the_start = one_run(&["-u"]);
    at_the_start.signal = Some((Signal::HangUp, When::After(10)));
    let mut at_the_first_file = at_the_start.clone();
    at_the_first_file.signal = Some((Signal::HangUp, When::FirstTemp));
    let mut by_a_pipe = at_the_start.clone();
    by_a_pipe.signal = Some((Signal::Pipe, When::After(10)));
    // The other program of every case stood where the signal found a run at work, and died on it.
    let other = took(died_on_signal(hang), b"00042", "");
    assert!(
        answers_a_signal(
            &missed(ExitStatus::from_raw(0), whole, ""),
            &other,
            &at_the_start
        ),
        "the run had written its result and ended before the signal was sent, so it answers with \
         the ending of a run of no signal at all"
    );
    assert!(
        answers_a_signal(
            &took(died_on_signal(hang), b"00042", ""),
            &other,
            &at_the_start
        ),
        "no private folder of -T stood yet, so the run had nothing to remove and died by the \
         signal it was sent"
    );
    assert!(
        answers_a_signal(&took(ended_with(2), b"00042", ""), &other, &at_the_start),
        "a folder of -T stood, so the run removed it and ended with the status the reference \
         ends with"
    );
    assert!(
        answers_a_signal(
            &took(ExitStatus::from_raw(0), whole, ""),
            &other,
            &at_the_start
        ),
        "the signal came after the last byte of the result and before the last instruction of a \
         run that had nothing left to stop"
    );
    assert!(
        !answers_a_signal(
            &took(ExitStatus::from_raw(0), whole, ""),
            &other,
            &at_the_first_file
        ),
        "the run of the case that waits for the first temporary file is at work whoever made that \
         file, and an ending well is no answer there"
    );
    assert!(
        !answers_a_signal(
            &took(died_on_signal(term), b"00042", ""),
            &other,
            &at_the_start
        ),
        "the run died on another signal than the one of the case"
    );
    assert!(
        !answers_a_signal(
            &took(ExitStatus::from_raw(0), b"99999.999\n", ""),
            &other,
            &at_the_start
        ),
        "the bytes of the run that ended well begin no part of the result the other was writing"
    );
    assert!(
        !answers_a_signal(
            &took(ended_with(2), b"00042", "sort: interrupted\n"),
            &other,
            &at_the_start
        ),
        "the answer of a signal has no word to say about itself"
    );
    let left = Outcome {
        left: vec![String::from("*/sortnet-1-0/0")],
        signalled: true,
        ..an_ended(ended_with(2), b"00042", "")
    };
    assert!(
        !answers_a_signal(&left, &other, &at_the_start),
        "the run ended as its guard does and left the folder of -T standing"
    );
    assert!(
        !answers_a_signal(
            &missed(ended_with(2), b"", "sort: cannot read\n"),
            &other,
            &at_the_start
        ),
        "a run that ended before the signal was sent still has to have ended well"
    );
    assert!(
        !answers_a_signal(&took(ended_with(141), b"00042", ""), &other, &by_a_pipe),
        "the status a shell reports for a signal is no answer of the run that was sent it"
    );
    // A case that took the standard output away ends a run of its own accord, and the signal of
    // the clock can come only after that end has already begun.
    let mut by_a_closed_output = at_the_start.clone();
    by_a_closed_output.stdout = Stdout::ClosedAtOnce;
    by_a_closed_output.signal = Some((Signal::Terminate, When::After(10)));
    let killed = took(died_on_signal(term), b"00042", "");
    assert!(
        answers_a_signal(
            &took(died_on_signal(SIGPIPE), b"00042", ""),
            &killed,
            &by_a_closed_output
        ),
        "the reference died on the pipe the case itself closed, which is an end of the case and \
         not a refusal of its signal"
    );
    assert!(
        answers_a_signal(
            &took(ended_with(CLOSED_PIPE), b"00042", ""),
            &killed,
            &by_a_closed_output
        ),
        "ssort read the error of the write to that closed pipe, which is the same end"
    );
    assert!(
        !answers_a_signal(
            &took(died_on_signal(SIGPIPE), b"00042", ""),
            &killed,
            &at_the_start
        ),
        "an output that was read all the way through killed no one, so a death on SIGPIPE is no \
         answer there"
    );
    assert!(
        !answers_a_signal(
            &took(died_on_signal(SIGPIPE), b"00042", "sort: write failed\n"),
            &killed,
            &by_a_closed_output
        ),
        "a run that had words to say about its end did not simply take the end the case set"
    );
    // The ends the case sets besides the closed output: `/dev/full`, the size limit, and the
    // disorder a check has come to. None of them is a refusal of the signal of the clock.
    let mut on_full = at_the_start.clone();
    on_full.stdout = Stdout::DevFull;
    on_full.signal = Some((Signal::Interrupt, When::After(10)));
    assert!(
        answers_a_signal(
            &missed(
                ended_with(1),
                b"",
                "sort: write failed: 'standard output': No space left on device\n"
            ),
            &other,
            &on_full
        ),
        "the reference ended on the device with no room, as the case itself had it end"
    );
    assert!(
        answers_a_signal(
            &missed(ended_with(1), b"", "sort: -:2: disorder: 0774.784\n"),
            &other,
            &on_full
        ),
        "the check had named the line out of order and ended as checks do before the signal"
    );
    assert!(
        !answers_a_signal(
            &missed(ended_with(1), b"", "sort: write failed: Broken pipe\n"),
            &other,
            &on_full
        ),
        "words of another failed write answer no case of the device that takes no bytes"
    );
    let mut on_a_small_disk = at_the_start.clone();
    on_a_small_disk.limits = vec![Limit::FileSize(4)];
    on_a_small_disk.signal = Some((Signal::Terminate, When::After(10)));
    assert!(
        answers_a_signal(
            &took(died_on_signal(SIGXFSZ), b"00042", ""),
            &killed,
            &on_a_small_disk
        ),
        "the run died crossing the size limit of the case, which is an end the case set"
    );
    assert!(
        !answers_a_signal(
            &took(died_on_signal(SIGXFSZ), b"00042", ""),
            &killed,
            &by_a_closed_output
        ),
        "a death on the size signal answers nothing where the case set no size limit"
    );
}

/// The leniency about bytes written so far belongs to a run that was stopped before it had the
/// whole result: a signal, or a limit of the system an allocation or a file runs into. A plain
/// run that differs in a byte has to answer for that byte.
#[test]
fn only_a_stopped_run_may_have_written_a_part_of_the_result() {
    let plain = one_run(&["-u"]);
    assert!(
        !stops_partway(&plain, false),
        "a run with no signal and no limit had the whole result to write"
    );
    let signalled = Draw {
        signal: Some((Signal::Terminate, When::After(10))),
        ..one_run(&["-u"])
    };
    assert!(
        stops_partway(&signalled, true),
        "a run stopped by a signal wrote as far as it had come"
    );
    assert!(
        !stops_partway(&signalled, false),
        "a signal that reached neither run ended nothing: both had their whole result to write,
        or had ended on their own before the moment of the case"
    );
    let limited = Draw {
        limits: vec![Limit::AddressSpace(6144)],
        ..one_run(&["-u"])
    };
    assert!(
        stops_partway(&limited, false),
        "a run under a limit of memory may have been refused an allocation, and the reference \
         that was refused aborts where the other one went on writing"
    );
    let disk = Draw {
        limits: vec![Limit::FileSize(512)],
        ..one_run(&["-u"])
    };
    assert!(
        stops_partway(&disk, false),
        "a run whose file filled up ends before the whole result stands in it"
    );
}

/// The rule for the bytes a stopped run wrote accepts only a line that begins a line of the input
/// of that run, which is what a run reads when the case cuts the file away under it.
#[test]
fn a_written_line_has_to_begin_a_line_of_the_input_of_the_run() {
    let input = b"1\n2X\n4\n";
    assert_eq!(
        first_line_not_in(input, input),
        None,
        "every line of the input begins a line of the input"
    );
    assert_eq!(
        first_line_not_in(input, b"2X\n1\n4\n"),
        None,
        "the result is the input in another order, which is what a sort writes"
    );
    assert_eq!(
        first_line_not_in(input, b"2\n"),
        None,
        "the case cut the file away inside that line, so the run wrote as much of it as it saw"
    );
    assert_eq!(
        first_line_not_in(input, b""),
        None,
        "a run that wrote no line wrote no line to name"
    );
    assert_eq!(
        first_line_not_in(b"1\n23", b"1\n2\n"),
        None,
        "the line the cut left without a terminator may be written whole or part"
    );
    assert_eq!(
        first_line_not_in(input, b"2\n9\n").as_deref(),
        Some("9"),
        "a line that begins no line of the input was read from nowhere"
    );
    assert_eq!(
        first_line_not_in(input, b"2Y\n").as_deref(),
        Some("2Y"),
        "the start of a line of the input may be written, and 2Y is no start of one"
    );
}

/// The tally of one run of the draw.
#[derive(Default)]
struct Tally {
    hard: usize,
    soft: usize,
    kinds: BTreeMap<&'static str, usize>,
    hard_reports: Vec<String>,
    soft_reports: Vec<String>,
}

/// `compare_drawn` runs every command line of `cases` on both programs, in every locale that
/// the system holds, prints what differs, and asks that no hard difference stands.
fn compare_drawn(test: &str, cases: &[Draw], locales: &[&'static str], workers: usize) {
    // A shape is forgiven only by the runs of this very draw, so that a count left behind by
    // another test can never pay for a difference here.
    CLOSED_PIPE_RUNS.forget();
    CLOSED_PIPE_DONE_RUNS.forget();
    CLOSED_PIPE_LEFTOVER_RUNS.forget();
    SURVIVED_SIGPIPE_RUNS.forget();
    CHECK_LOST_READ_RUNS.forget();
    TIGHT_MERGE_RUNS.forget();
    MERGE_NAMED_LAST_RUNS.forget();
    common::forget_missing_folder_runs();
    let chunk = cases.len().div_ceil(workers.max(1));
    let parts: Vec<Vec<Finding>> = thread::scope(|scope| {
        let started: Vec<_> = (0..workers.max(1))
            .map(|worker| {
                let from = (worker * chunk).min(cases.len());
                let to = (from + chunk).min(cases.len());
                scope.spawn(move || {
                    (from..to)
                        .flat_map(|index| {
                            locales
                                .iter()
                                .filter(|locale| {
                                    **locale == LOCALE_C || common::locale_ready(locale)
                                })
                                .flat_map(|locale| {
                                    let mut case = cases[index].clone();
                                    case.locale = locale;
                                    compare(test, &case)
                                })
                                .collect::<Vec<_>>()
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        started
            .into_iter()
            .map(|join| join.join().expect("a worker ended badly"))
            .collect()
    });
    let mut tally = Tally::default();
    for part in parts {
        for finding in part {
            *tally.kinds.entry(name_of(finding.kind)).or_insert(0) += 1;
            if finding.kind.hard() {
                tally.hard += 1;
                if tally.hard_reports.len() < MAX_PRINT {
                    tally.hard_reports.push(finding.report);
                }
            } else {
                tally.soft += 1;
                if tally.soft_reports.len() < MAX_SOFT_PRINT {
                    tally.soft_reports.push(finding.report);
                }
            }
        }
    }
    let runs = cases.len() * locales.len();
    println!("{test}: {runs} command lines in the locales {locales:?}");
    for (kind, count) in &tally.kinds {
        println!("{test}: {count} differences of kind {kind}");
    }
    println!(
        "{test}: {} hard and {} soft differences",
        tally.hard, tally.soft
    );
    print_accepted(
        test,
        &CLOSED_PIPE_RUNS,
        "a standard output that went away, where the reference died on SIGPIPE and ssort ended \
         with the status a shell reports for that signal",
    );
    print_accepted(
        test,
        &CLOSED_PIPE_DONE_RUNS,
        "a standard output that went away after the whole result had left ssort into the \
         buffer of the pipe, where the reference died on SIGPIPE and ssort ended well over the \
         very same bytes",
    );
    print_accepted(
        test,
        &CLOSED_PIPE_LEFTOVER_RUNS,
        "a standard output that went away during a run that spilled, where the reference alone \
         died on SIGPIPE over its own private folder and ssort ended with the status a shell \
         reports for that signal and left the folder of -T empty",
    );
    print_accepted(
        test,
        &SURVIVED_SIGPIPE_RUNS,
        "a SIGPIPE sent from outside that killed the reference while ssort finished the \
         command instead",
    );
    print_accepted(
        test,
        &CHECK_LOST_READ_RUNS,
        "a check of an input that cannot be read, where the reference lost the words of the \
         read and ssort named them",
    );
    print_accepted(
        test,
        &TIGHT_MERGE_RUNS,
        "a merge over more operands than the descriptors of the run hold, where the reference \
         batched itself down and wrote the result and ssort named the descriptors it ran out of",
    );
    print_accepted(
        test,
        &MERGE_NAMED_LAST_RUNS,
        "a merge over an operand that opens but cannot be read, where the reference wrote the \
         merge of the operands it could read and named that one only afterwards while ssort \
         named it before writing a byte",
    );
    for report in tally.hard_reports.iter().chain(tally.soft_reports.iter()) {
        println!("{report}");
    }
    assert_eq!(
        tally.hard,
        0,
        "{test}: {soft} soft differences are accepted; the {hard} hard ones are printed above",
        hard = tally.hard,
        soft = tally.soft
    );
}

/// `name_of` returns the word a kind is reported under.
fn name_of(kind: Kind) -> &'static str {
    match kind {
        Kind::Status => "status",
        Kind::Bytes => "bytes",
        Kind::WordsClass => "words class",
        Kind::WordsText => "words of a failure",
        Kind::OursHang => "ssort hangs",
        Kind::ReferenceHang => "the reference hangs",
        Kind::OursLeavesFile => "ssort leaves a file",
        Kind::ReferenceLeavesFile => "the reference leaves a file",
        Kind::OursLeavesChild => "ssort leaves a child",
        Kind::ReferenceLeavesChild => "the reference leaves a child",
        Kind::OursPanic => "ssort panics",
        Kind::StrayBytes => "a line that stands in no result",
    }
}

/// `text` returns about `bytes` of lines of the same text every time, of the alphabet a run of
/// `-n` reads as a number.
fn text(rng: &mut Rng, bytes: usize, terminator: u8) -> Vec<u8> {
    let mut held = Vec::new();
    while held.len() < bytes {
        let value = below(rng, 4096);
        let index = below(rng, 1000);
        held.extend_from_slice(format!("{value:04}.{index:03}").as_bytes());
        held.push(terminator);
    }
    held
}

/// `sorted` returns the same lines in the order of their bytes.
fn sorted(rng: &mut Rng, bytes: usize, terminator: u8) -> Vec<u8> {
    let mut held = text(rng, bytes, terminator);
    sort_lines(&mut held, terminator);
    held
}

/// `pipe` returns a feeding that hands over every byte as fast as the run reads them.
fn pipe(bytes: Vec<u8>) -> Stdin {
    Stdin::Pipe {
        bytes,
        chunk: PIPE_BYTES,
        every_ms: 0,
        close_after: None,
    }
}

/// `slow` returns a pipe that is fed one line every `ms` milliseconds.
fn slow(bytes: Vec<u8>, ms: u64) -> Stdin {
    Stdin::Pipe {
        bytes,
        chunk: 0,
        every_ms: ms,
        close_after: None,
    }
}

/// `shut` returns a pipe whose write end goes away at once, holding back every byte.
fn shut(bytes: Vec<u8>) -> Stdin {
    Stdin::Pipe {
        bytes,
        chunk: PIPE_BYTES,
        every_ms: 0,
        close_after: Some(0),
    }
}

/// `case` returns a run of `args` over `files`, with `stdin` and `stdout` as given.
fn case(
    args: &[&str],
    files: Vec<(String, Vec<u8>)>,
    stdin: Stdin,
    stdout: Stdout,
    shape: &str,
) -> Draw {
    Draw {
        args: args.iter().map(|arg| (*arg).to_string()).collect(),
        files,
        dirs: Vec::new(),
        locale: LOCALE_C,
        stdin,
        stdout,
        signal: None,
        limits: Vec::new(),
        expect: Expect::Equal,
        shape: shape.to_string(),
    }
}

/// `merge_pair` returns the two sorted inputs of a merge of about `bytes` each.
fn merge_pair(rng: &mut Rng, bytes: usize) -> Vec<(String, Vec<u8>)> {
    vec![
        (FIRST_MERGE.to_string(), sorted(rng, bytes, b'\n')),
        (SECOND_MERGE.to_string(), sorted(rng, bytes, b'\n')),
    ]
}

/// `named` returns the file of `INPUT` with `bytes`.
fn named(bytes: Vec<u8>) -> Vec<(String, Vec<u8>)> {
    vec![(INPUT.to_string(), bytes)]
}

/// The input of the default test that holds one line.
const ONE: &[u8] = b"00042.007\n";

/// The input of the default test that holds a few lines.
const FEW: &[u8] = b"00481.002\n00017.455\n04413.901\n00017.118\n03310.540\n";

/// The count of lines of the input of the default test that is large, and that spills.
const MANY_LINES: usize = 150_000;

/// `many` returns the large input of the default test, of the same text every time.
fn many() -> Vec<u8> {
    let mut rng = Rng::new(0x243F_6A88_85A3_08D3);
    text(&mut rng, MANY_LINES * 10, b'\n')
}

#[test]
fn a_stream_that_goes_away_a_slow_reader_and_a_killed_run_answer_like_uusort() {
    let big = many();
    let mut cases: Vec<Draw> = Vec::new();

    // The standard output that goes away or takes no byte, over one line, a few lines and a
    // megabyte, from a pipe and from an operand.
    //
    // A run reads its whole input before it writes a byte, so the feeding of a pipe is held
    // back until the read end of the standard output is gone: the failure is then a fact of the
    // run and not a race. An operand cannot be held back, and a result that fits in the buffer
    // of a pipe is written before the test has taken the read end away, whoever is the faster
    // program. The three shapes of a reader that goes away are therefore drawn over an operand
    // only where the result is larger than that buffer: no program can have written such a
    // result before the close, and both are stopped by the same closed pipe.
    for body in [ONE.to_vec(), FEW.to_vec(), big.clone()] {
        let large = body.len() > PIPE_BYTES;
        for (shape, stdout) in [
            ("closed at once", Stdout::ClosedAtOnce),
            ("closed after one line", Stdout::AfterLines(1)),
            ("closed after 64 KiB", Stdout::AfterBytes(PIPE_BYTES)),
            ("/dev/full", Stdout::DevFull),
        ] {
            cases.push(case(&[], Vec::new(), pipe(body.clone()), stdout, shape));
            if large || stdout == Stdout::DevFull {
                cases.push(case(
                    &[INPUT],
                    named(body.clone()),
                    Stdin::Operands,
                    stdout,
                    shape,
                ));
            }
        }
    }
    // The same shapes over an input large enough to spill to `-T`.
    for (shape, stdout) in [
        ("spill, closed after 64 KiB", Stdout::AfterBytes(PIPE_BYTES)),
        ("spill, /dev/full", Stdout::DevFull),
        ("spill, closed at once", Stdout::ClosedAtOnce),
    ] {
        cases.push(case(
            &["-S", SPILL_BUFFER],
            Vec::new(),
            pipe(big.clone()),
            stdout,
            shape,
        ));
    }

    // Every order of `ORDERS` and both counts of threads, over a standard output that goes
    // away. A merge reads its two sorted operands, which stand in the folder already.
    let mut rng = Rng::new(0xB7E1_5162_8AED_2A6A);
    for order in ORDERS {
        for parallel in ["1", "8"] {
            let threads = format!("--parallel={parallel}");
            if order == "-m" {
                let pair = merge_pair(&mut rng, 256 * 1024);
                cases.push(case(
                    &["-m", threads.as_str(), FIRST_MERGE, SECOND_MERGE],
                    pair,
                    Stdin::Operands,
                    Stdout::AfterBytes(PIPE_BYTES),
                    "merge closed after 64 KiB",
                ));
                continue;
            }
            let body = if order == "-z" {
                zero_terminated(&big)
            } else {
                big.clone()
            };
            let args: Vec<&str> = match order {
                "" => vec!["-S", SPILL_BUFFER, threads.as_str()],
                other => vec![other, threads.as_str()],
            };
            cases.push(case(
                &args,
                Vec::new(),
                pipe(body),
                Stdout::ClosedAtOnce,
                "output gone",
            ));
        }
    }

    // The standard input: one line every 50 ms, a pipe that is closed at once, a pipe with a
    // partial last line, an input that is a folder, and a file that is cut short while it is
    // read.
    cases.push(case(
        &[],
        Vec::new(),
        slow(FEW.to_vec(), 50),
        Stdout::Read,
        "slow pipe",
    ));
    cases.push(case(
        &[],
        Vec::new(),
        shut(FEW.to_vec()),
        Stdout::Read,
        "input closed at once",
    ));
    cases.push(case(
        &[],
        Vec::new(),
        pipe(b"00017.455\n04413.901\n03310".to_vec()),
        Stdout::Read,
        "partial last line",
    ));
    cases.push(case(
        &["-z"],
        Vec::new(),
        pipe(b"00017.455\x004413.901\x003310".to_vec()),
        Stdout::Read,
        "partial last line of zero terminators",
    ));
    let mut folder_operand = case(
        &[FOLDER],
        Vec::new(),
        Stdin::Operands,
        Stdout::Read,
        "folder operand",
    );
    folder_operand.dirs = vec![FOLDER.to_string()];
    cases.push(folder_operand.clone());
    let mut folder_check = folder_operand;
    folder_check.args.insert(0, "-c".to_string());
    cases.push(folder_check);
    let mut shrinking = case(
        &[INPUT],
        named(big.clone()),
        Stdin::Operands,
        Stdout::Read,
        "input cut short",
    );
    shrinking.expect = Expect::ShrankInput;
    cases.push(shrinking);

    // The signals, before any temporary file of the run stands, and once one stands.
    for signal in [
        Signal::Interrupt,
        Signal::Terminate,
        Signal::HangUp,
        Signal::Pipe,
    ] {
        for body in [ONE.to_vec(), big.clone()] {
            let mut draw = case(
                &[],
                Vec::new(),
                pipe(body.clone()),
                Stdout::Read,
                "signal after the start",
            );
            draw.signal = Some((signal, When::After(SIGNAL_DELAY)));
            draw.shape = format!("{} at {} ms", signal.word(), SIGNAL_DELAY);
            cases.push(draw);
        }
        if signal != Signal::HangUp {
            let mut draw = case(
                &["-S", SPILL_BUFFER],
                named(many()),
                Stdin::Operands,
                Stdout::Read,
                "signal at the first temporary file",
            );
            draw.signal = Some((signal, When::FirstTemp));
            draw.shape = format!("{} at the first temporary file", signal.word());
            cases.push(draw);
        }
    }

    // The file descriptors: twenty operands to merge under eight of them.
    let mut merged: Vec<String> = vec!["-m".to_string()];
    let mut merge_files: Vec<(String, Vec<u8>)> = Vec::new();
    for index in 0..20 {
        let name = format!("fz-m{index:02}");
        merged.push(name.clone());
        merge_files.push((name, sorted(&mut rng, 8 * 1024, b'\n')));
    }
    let args: Vec<&str> = merged.iter().map(String::as_str).collect();
    for open in [8usize, 12] {
        for batch in ["", "--batch-size=20"] {
            let mut line: Vec<&str> = args.clone();
            if !batch.is_empty() {
                line.push(batch);
            }
            let mut draw = case(
                &line,
                merge_files.clone(),
                Stdin::Operands,
                Stdout::Read,
                "merge of twenty under a limit",
            );
            draw.limits = vec![Limit::OpenFiles(open)];
            draw.shape = format!("merge of twenty under {open} descriptors, {batch}");
            cases.push(draw);
        }
    }

    // The address space, and the disk that takes the result of `-o`.
    for space in [8_000usize, 60_000, 300_000] {
        for (shape, args, body) in [
            (
                "address space",
                vec![INPUT.to_string()],
                named(FEW.to_vec()),
            ),
            (
                "address space over a spill",
                vec![
                    "-S".to_string(),
                    SPILL_BUFFER.to_string(),
                    INPUT.to_string(),
                ],
                named(text(&mut rng, 400 * 1024, b'\n')),
            ),
        ] {
            let line: Vec<&str> = args.iter().map(String::as_str).collect();
            let mut draw = case(&line, body, Stdin::Operands, Stdout::Read, shape);
            draw.limits = vec![Limit::AddressSpace(space)];
            draw.shape = format!("{shape}: {space} KiB");
            cases.push(draw);
        }
    }
    for kbytes in [4usize, 64] {
        let line = ["-o", OUTPUT, INPUT];
        let mut draw = case(
            &line,
            named(FEW.to_vec()),
            Stdin::Operands,
            Stdout::Read,
            "-o of a small disk",
        );
        draw.limits = vec![Limit::FileSize(kbytes)];
        draw.shape = format!("-o of a disk of {kbytes} KiB");
        cases.push(draw);
    }
    let line = ["-o", "/dev/full", INPUT];
    cases.push(case(
        &line,
        named(big.clone()),
        Stdin::Operands,
        Stdout::Read,
        "-o /dev/full",
    ));

    compare_drawn("pipes", &cases, &[LOCALE_C, LOCALE_UTF8], QUICK_WORKERS);
}

/// `zero_terminated` returns `bytes` with every terminator written as a NUL byte.
fn zero_terminated(bytes: &[u8]) -> Vec<u8> {
    bytes
        .iter()
        .map(|&byte| if byte == b'\n' { 0 } else { byte })
        .collect()
}

#[test]
#[ignore = "seven hundred drawn command lines of closed streams, slow readers, signals and \
            limits, run with --ignored when a machine may spend the time"]
fn many_drawn_command_lines_of_closed_streams_and_signals_answer_like_uusort() {
    compare_drawn(
        "pipes_wide",
        &drawn(DRAWN),
        &[LOCALE_C, LOCALE_UTF8],
        WORKERS,
    );
}

/// `drawn` returns the `count` command lines of the seeded draw.
fn drawn(count: usize) -> Vec<Draw> {
    (0..count).map(|index| draw(index as u64, SEED)).collect()
}

/// `draw` returns the command line of index `index` of `seed`.
fn draw(index: u64, seed: u64) -> Draw {
    let mut rng = Rng::new(seed ^ index.wrapping_mul(GOLDEN));
    let mut shape: Vec<String> = Vec::new();
    let order = ORDERS[below(&mut rng, ORDERS.len())];
    let merge = order == "-m";
    let check = order == "-c";
    let terminator = if order == "-z" { 0 } else { b'\n' };
    let mut args: Vec<String> = Vec::new();
    if !order.is_empty() {
        args.push(order.to_string());
    }
    if chance(&mut rng, 60) {
        args.push(format!("--parallel={}", ["1", "8"][below(&mut rng, 2)]));
        shape.push("parallel".to_string());
    }

    let stdout = match below(&mut rng, 6) {
        0 => Stdout::ClosedAtOnce,
        1 => Stdout::AfterLines(1),
        2 => Stdout::AfterBytes(PIPE_BYTES),
        3 => Stdout::AfterBytes(1),
        4 => Stdout::DevFull,
        _ => Stdout::Read,
    };
    shape.push(
        match stdout {
            Stdout::ClosedAtOnce => "output closed at once".to_string(),
            Stdout::AfterLines(_) => "output closed after a line".to_string(),
            Stdout::AfterBytes(_) => "output closed after bytes".to_string(),
            Stdout::DevFull => "output to /dev/full".to_string(),
            Stdout::Read => String::new(),
        }
        .to_string(),
    );

    let mut limits = Vec::new();
    // Whether the reader of the standard output goes away, which asks for a result no program
    // can have written whole before the test closed the pipe.
    let cut = matches!(
        stdout,
        Stdout::ClosedAtOnce | Stdout::AfterBytes(_) | Stdout::AfterLines(_)
    );
    if chance(&mut rng, 10) {
        limits.push(Limit::OpenFiles(5 + below(&mut rng, 20)));
        shape.push("descriptors".to_string());
    }
    if chance(&mut rng, 8) {
        limits.push(Limit::AddressSpace(6_000 + below(&mut rng, 400_000)));
        shape.push("address space".to_string());
    }
    if chance(&mut rng, 12) && !check {
        args.push("-o".to_string());
        args.push(OUTPUT.to_string());
        if chance(&mut rng, 50) {
            limits.push(Limit::FileSize(2 + below(&mut rng, 200)));
            shape.push("-o of a small disk".to_string());
        } else {
            shape.push("-o".to_string());
        }
    }
    if chance(&mut rng, 35) && !merge && !check {
        args.push("-S".to_string());
        args.push(SPILL_BUFFER.to_string());
        shape.push("spill".to_string());
    }

    let signal = if chance(&mut rng, 30) {
        let signal = [
            Signal::Interrupt,
            Signal::Terminate,
            Signal::Pipe,
            Signal::HangUp,
        ][below(&mut rng, 4)];
        let when = if chance(&mut rng, 40) && !merge {
            When::FirstTemp
        } else {
            When::After(5 + below(&mut rng, 40) as u64)
        };
        shape.push(format!("signal {}", signal.word()));
        Some((signal, when))
    } else {
        None
    };

    let mut files: Vec<(String, Vec<u8>)> = Vec::new();
    let mut dirs = Vec::new();
    let stdin = if merge {
        // A merge that a reader going away is drawn for has to hold more in its result than a
        // pipe can, so that neither program can have written it before the close.
        let each = if cut {
            PIPE_BYTES * 2
        } else {
            4096 + below(&mut rng, 200_000)
        };
        files.extend(merge_pair(&mut rng, each));
        args.extend([FIRST_MERGE.to_string(), SECOND_MERGE.to_string()]);
        shape.push("merge".to_string());
        Stdin::Operands
    } else {
        let bytes = 2048 + below(&mut rng, MOST_INPUT_BYTES - 2048);
        let mut body = text(&mut rng, bytes, terminator);
        if chance(&mut rng, 15) {
            body.pop();
            shape.push("partial last line".to_string());
        }
        if chance(&mut rng, 30) {
            shape.push("lines from an operand".to_string());
            files.push((INPUT.to_string(), body));
            args.push(INPUT.to_string());
            Stdin::Operands
        } else if chance(&mut rng, 15) {
            // The slow feeder hands over one line per its pause, so the body stays small enough
            // for the last of it to reach both programs long before the timeout of a run: a run
            // that is only waiting for the test to feed it is not a run either program hung in.
            shape.push("a slow pipe".to_string());
            let pauses = [1, 20, 50][below(&mut rng, 3)];
            let lines = 1 + below(&mut rng, (RUN_TIMEOUT.as_millis() as usize / 6).min(300));
            let body = text(&mut rng, (lines * 9).min(bytes), terminator);
            slow(body, pauses)
        } else if chance(&mut rng, 10) {
            shape.push("a pipe closed at once".to_string());
            shut(body)
        } else {
            pipe(body)
        }
    };
    if chance(&mut rng, 8) {
        args.push(FOLDER.to_string());
        dirs.push(FOLDER.to_string());
        shape.push("folder operand".to_string());
    }

    Draw {
        args,
        files,
        dirs,
        locale: LOCALE_C,
        stdin,
        stdout,
        signal,
        limits,
        expect: Expect::Equal,
        shape: shape
            .iter()
            .filter(|word| !word.is_empty())
            .cloned()
            .collect::<Vec<_>>()
            .join(", "),
    }
}
