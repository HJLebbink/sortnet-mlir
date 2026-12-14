//! The parts two runs need to be compared: a folder of its own per program, the same
//! command line for both, and the comparison of status, bytes and words.
//!
//! `uutils_sort.rs` drives every case of `tests/by-util/test_sort.rs` of uutils coreutils
//! (`sort` 0.10.0, commit 28b6856d, MIT licence) through `check`. The live run of uutils
//! is the expected result; no `.expected` file of uutils is read.

pub mod draw;
pub mod process;
pub mod report;

use std::ffi::OsString;
use std::fmt;
use std::fs::{self, File};
use std::io::Read;
use std::os::unix::ffi::OsStringExt;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::process::ExitStatusExt;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Output, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::thread;
use std::time::Duration;

/// The most time one program may take. A run that needs longer is reported as timed
/// out, so that a wedged program stops a comparison instead of ending it.
const RUN_TIMEOUT: Duration = Duration::from_secs(20);

/// The `ssort` of this package.
const SSORT: &str = env!("CARGO_BIN_EXE_ssort");

/// The folders that a run may find a program in.
pub const PATH: &str = "/usr/local/bin:/usr/bin:/bin";

/// The input files that `test_sort.rs` of uutils reads.
const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/uutils");

/// The folder for the files of a run, removed at its end.
pub struct Folder(PathBuf);

static COUNTER: AtomicUsize = AtomicUsize::new(0);

impl Folder {
    /// `new` makes an empty folder of its own for one run, named for the test and the case it
    /// holds, and numbered so that two runs of one test never share it.
    pub fn new(test: &str, tag: &str) -> Folder {
        let serial = COUNTER.fetch_add(1, Ordering::Relaxed);
        let name = format!("ssort-{test}-{}-{tag}-{}", std::process::id(), serial);
        let path = std::env::temp_dir().join(name);
        fs::create_dir_all(&path).unwrap();
        Folder(path)
    }

    pub fn write(&self, name: &[u8], content: &[u8]) {
        let name = OsString::from_vec(name.to_vec());
        let path = self.path().join(name);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(path, content).unwrap();
    }

    pub fn read(&self, name: &str) -> Option<Vec<u8>> {
        fs::read(self.join(name)).ok()
    }

    /// `bytes` returns the bytes of one file of the folder, the run having asked for it.
    pub fn bytes(&self, name: &str) -> Vec<u8> {
        fs::read(self.join(name)).unwrap()
    }

    /// `join` returns the path of one entry of the folder.
    pub fn join(&self, name: &str) -> PathBuf {
        self.path().join(name)
    }

    pub fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// A program to run: the name to call it by, and the folder to find it in. A run has an
/// environment of its own, so it finds the program through the `PATH` it is given, and
/// the name it is called by is what it writes in its own messages.
#[derive(Clone)]
pub struct Program {
    name: OsString,
    folder: OsString,
}

impl Program {
    /// `command` returns the program, ready for a run in a folder of its own.
    pub fn command(&self) -> Command {
        let mut command = Command::new(&self.name);
        command
            .env_clear()
            .env("PATH", format!("{}:{PATH}", self.folder.to_string_lossy()))
            .env("LC_ALL", "C");
        command
    }

    /// `path` returns the program as the file system sees it, for a run that starts it through
    /// another program and so cannot look it up in a `PATH`.
    pub fn path(&self) -> PathBuf {
        Path::new(&self.folder).join(&self.name)
    }
}

impl fmt::Display for Program {
    fn fmt(&self, form: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.name.to_string_lossy().fmt(form)
    }
}

/// `ssort` returns the `ssort` of this package.
pub fn ssort() -> Program {
    program(Path::new(SSORT))
}

/// `uutils` returns the `sort` of uutils of the machine, which the finder of
/// `sortnet_testkit::reference` picked out of the `PATH` and proved to be release
/// [`sortnet_testkit::reference::RELEASE`].
///
/// The finder returns the path under which the finder met the reference, and an install may
/// name the binary `uusort` or `uu-sort`. The reference looks up the usage line of a refusal in a
/// message catalog under the name by which the binary was called. Called as `uusort`, the
/// reference writes `uusort:` in front of a message and writes the usage line as
/// `Usage: uusort-usage`, the key of the catalog. The canonical path names the file of the
/// binary, `sort`, so the harness calls the reference by the name of the file.
pub fn uutils() -> Program {
    static PROGRAM: OnceLock<Program> = OnceLock::new();
    PROGRAM
        .get_or_init(|| {
            let found = sortnet_testkit::reference::uutils();
            program(&std::fs::canonicalize(&found).unwrap_or(found))
        })
        .clone()
}

/// `program` returns the program that the path `path` names.
fn program(path: &Path) -> Program {
    Program {
        name: path
            .file_name()
            .unwrap_or_else(|| panic!("{path:?}: no file name"))
            .to_os_string(),
        folder: path
            .parent()
            .unwrap_or_else(|| panic!("{path:?}: no folder"))
            .as_os_str()
            .to_os_string(),
    }
}

/// The alphabet of a line longer than one screen: the letters that the byte order, the number
/// order and the `-V` order all have work to do with, a blank and a tab among them, and one byte
/// of two-byte UTF-8, so that a long line is no plain ASCII text.
pub const LONG_ALPHABET: &[u8] = b"ab \t-.0123456789\xc3,";

/// The locale every run compares in first.
pub const LOCALE_C: &str = "C";

/// The other locale a run compares in, where the system holds the name.
pub const LOCALE_UTF8: &str = "en_US.UTF-8";

/// `held_locales` returns the locales a run compares in: [`LOCALE_C`] always, and
/// [`LOCALE_UTF8`] beside it when the system holds the name. The second part of the answer names
/// the locale the system holds no name for, which a report says the run skipped.
pub fn held_locales() -> (Vec<&'static str>, Vec<&'static str>) {
    let wanted = [LOCALE_C, LOCALE_UTF8];
    let ran: Vec<&'static str> = wanted
        .into_iter()
        .filter(|name| *name == LOCALE_C || locale_ready(name))
        .collect();
    let skipped: Vec<&'static str> = wanted
        .into_iter()
        .filter(|name| !ran.contains(name))
        .collect();
    (ran, skipped)
}

/// The locale names the system holds, read once for the whole run.
static SYSTEM_LOCALES: OnceLock<Vec<String>> = OnceLock::new();

/// `system_locales` returns every locale name that the `locale` program lists, each spelled
/// as that program spells it, as `en_US.utf8`. The collation, the two bytes of a number and
/// the month names of a run come from the system, which answers for the C locale alone where
/// it holds no name.
pub fn system_locales() -> &'static [String] {
    SYSTEM_LOCALES.get_or_init(|| {
        Command::new("locale").arg("-a").output().map_or_else(
            |_| Vec::new(),
            |output| {
                String::from_utf8_lossy(&output.stdout)
                    .lines()
                    .map(str::to_string)
                    .collect()
            },
        )
    })
}

/// `locale_ready` says whether the system holds the locale `name`, which the collation of a
/// run and the month names of `-M` both ask for. The two names are compared without their
/// punctuation and without their case, because `locale -a` writes `en_US.utf8` for the name a
/// run passes as `en_US.UTF-8`.
pub fn locale_ready(name: &str) -> bool {
    /// `flat` returns `text` without its punctuation and in lower case.
    fn flat(text: &str) -> String {
        text.chars()
            .filter(|&letter| letter != '.' && letter != '-' && letter != '_')
            .flat_map(char::to_lowercase)
            .collect()
    }
    let wanted = flat(name);
    system_locales().iter().any(|held| flat(held) == wanted)
}

/// The locale that asks the reference for French, and the one that asks it for English.
const FRENCH_LOCALE: &str = "fr_FR.UTF-8";
const ENGLISH_LOCALE: &str = "en_US.UTF-8";

/// The command line of the language probe: `-k` with a value that no key form reads, so
/// every program run on it ends with an error message that it wrote itself.
const LANGUAGE_PROBE: [&str; 2] = ["-k", "invalid"];

/// `reference_answers_in_french` says whether the `sort` of uutils words its own messages in
/// French. Those words come from the catalog that the build of the reference embedded, so a
/// build that embedded no French catalog answers in English wherever `LC_ALL` leads. The two
/// runs of the probe are asked once for the whole test run.
pub fn reference_answers_in_french() -> bool {
    static ANSWER: OnceLock<bool> = OnceLock::new();
    *ANSWER.get_or_init(|| reference_words_in(FRENCH_LOCALE) != reference_words_in(ENGLISH_LOCALE))
}

/// `reference_words_in` returns the words that the reference writes on standard error for
/// [`LANGUAGE_PROBE`] when `LANG` and `LC_ALL` name `locale`.
fn reference_words_in(locale: &str) -> String {
    let case = Case::line(&LANGUAGE_PROBE)
        .var("LANG", locale)
        .var("LC_ALL", locale);
    run(&case, &uutils(), "language_of_the_reference", "probe", &[]).words
}

/// The program names a report writes as `sort`, so that the two runs answer for one name.
const PROGRAM_NAMES: [&str; 3] = ["ssort", "uu-sort", "uusort"];

/// `normalize` returns the bytes of standard error with every program name written as
/// `sort`, so that the two programs answer for one name.
pub fn normalize(bytes: &[u8]) -> String {
    let text = String::from_utf8_lossy(bytes);
    PROGRAM_NAMES
        .into_iter()
        .fold(text.into_owned(), |text, name| text.replace(name, "sort"))
}

/// `words` returns what a program wrote to standard error, with every program name
/// written as `sort`.
pub fn words(output: &Output) -> String {
    normalize(&output.stderr)
}

/// How the results of one command line are compared.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Expect {
    /// The status, the bytes, the written files and the words are equal.
    Equal,
    /// Only the status is compared. The words of a wrong command line come from `clap`.
    Status,
    /// The order is free: the same lines have to be there, and equal lines have to
    /// stand together.
    Grouped,
    /// The design decision names the order open: only the status, and the fact that every
    /// output line is an input line, are compared.
    Loosened,
    /// The design decision names the order open and `--debug` marks every line: the order
    /// stays open, but every line is compared with the marking lines written under it,
    /// as a set of those pairs.
    Marked,
    /// The design decision names the order open, or the order is the own one of `-R`, and
    /// `-u` keeps one line of every group of equal keys: which line of a group stands is
    /// the order's own, so the status and the fact that every output line is an input
    /// line are compared, and not which of the equal lines was kept.
    Members,
    /// The design decision names the order open and `-C` asks whether the input already
    /// stands in it: the answer is the order's own, so only the class of the message on
    /// standard error is compared.
    Verdict,
}

impl Expect {
    /// `name` returns the word a report writes for the way a case was compared.
    pub fn name(self) -> &'static str {
        match self {
            Expect::Equal => "equal",
            Expect::Status => "status",
            Expect::Grouped => "grouped",
            Expect::Loosened => "loosened",
            Expect::Marked => "marked",
            Expect::Members => "members",
            Expect::Verdict => "verdict",
        }
    }
}

/// One command line of the `sort` of uutils, with the files and the environment it
/// needs. Every program runs it in a folder of its own.
pub struct Case {
    args: Vec<String>,
    files: Vec<(Vec<u8>, Vec<u8>)>,
    readonlys: Vec<(Vec<u8>, Vec<u8>)>,
    folders: Vec<Vec<u8>>,
    scripts: Vec<(Vec<u8>, Vec<u8>)>,
    derived: Vec<(String, Vec<String>, Option<Vec<u8>>)>,
    stdin: Option<Vec<u8>>,
    environment: Vec<(String, String)>,
    to_dev_full: bool,
    expect: Expect,
    /// The count of bytes a report keeps of one text of the case. `None` keeps every byte,
    /// which is what a case of a few lines wants.
    clip: Option<usize>,
}

impl Case {
    /// `line` returns a run of `args`, reading the fixture files that `args` names.
    pub fn line(args: &[&str]) -> Case {
        Case {
            args: args.iter().map(|arg| (*arg).to_string()).collect(),
            files: Vec::new(),
            readonlys: Vec::new(),
            folders: Vec::new(),
            scripts: Vec::new(),
            derived: Vec::new(),
            stdin: None,
            environment: Vec::new(),
            to_dev_full: false,
            expect: Expect::Equal,
            clip: None,
        }
    }

    /// `owned` returns a run of the arguments that a function builds.
    pub fn owned(args: &[String]) -> Case {
        Case {
            args: args.to_vec(),
            ..Case::line(&[])
        }
    }

    /// `text` returns a run that writes `text` on standard input.
    pub fn text(args: &[&str], text: &str) -> Case {
        Case {
            stdin: Some(text.as_bytes().to_vec()),
            ..Case::line(args)
        }
    }

    /// `bytes` returns a run that writes `bytes` on standard input.
    pub fn bytes(args: &[&str], bytes: &[u8]) -> Case {
        Case {
            stdin: Some(bytes.to_vec()),
            ..Case::line(args)
        }
    }

    /// `file` adds a file to the folder of the run.
    #[must_use]
    pub fn file(mut self, name: &[u8], content: &[u8]) -> Case {
        self.files.push((name.to_vec(), content.to_vec()));
        self
    }

    /// `readonly` adds a file with the bits 0444, which no run may write.
    #[must_use]
    pub fn readonly(mut self, name: &[u8], content: &[u8]) -> Case {
        self.readonlys.push((name.to_vec(), content.to_vec()));
        self
    }

    /// `folder` adds a folder to the folder of the run, for a name of `-o` that cannot
    /// take the result.
    #[must_use]
    pub fn folder(mut self, name: &[u8]) -> Case {
        self.folders.push(name.to_vec());
        self
    }

    /// `script` adds a shell file with the execute bits to the folder of the run, for
    /// `--compress-program`.
    #[must_use]
    pub fn script(mut self, name: &[u8], content: &[u8]) -> Case {
        self.scripts.push((name.to_vec(), content.to_vec()));
        self
    }

    /// `made` adds a file whose content is what uutils writes for `args`.
    #[must_use]
    pub fn made(mut self, name: &str, args: &[&str]) -> Case {
        self.derived.push((
            name.to_string(),
            args.iter().map(|a| (*a).to_string()).collect(),
            None,
        ));
        self
    }

    /// `made_or_fallback` adds a file whose content is what uutils writes for `args`,
    /// or the bytes `fallback` where uutils does not end well on those arguments.
    #[must_use]
    pub fn made_or_fallback(mut self, name: &str, args: &[String], fallback: &[u8]) -> Case {
        self.derived
            .push((name.to_string(), args.to_vec(), Some(fallback.to_vec())));
        self
    }

    /// `var` sets an environment variable for the run.
    #[must_use]
    pub fn var(mut self, name: &str, value: &str) -> Case {
        self.environment.push((name.to_string(), value.to_string()));
        self
    }

    /// `unset` takes away an environment variable that a run would otherwise inherit, which
    /// is how a case names a `LC_NUMERIC` of its own without a `LC_ALL` above it. A `LC_ALL`
    /// of no byte at all is not the same ask: the C library reads a name that stands empty as
    /// the C locale, where a removed name lets `LC_NUMERIC` answer.
    #[must_use]
    pub fn unset(mut self, name: &str) -> Case {
        self.environment.push((name.to_string(), String::new()));
        self
    }

    /// `dev_full` sends the standard output to `/dev/full` instead of reading it.
    #[must_use]
    pub fn dev_full(mut self) -> Case {
        self.to_dev_full = true;
        self
    }

    /// `clip_report` keeps `bytes` of every input, result and message a report names. A run
    /// of an input of three megabytes writes three megabytes of lines, and a report that
    /// prints them all cannot be read.
    #[must_use]
    pub fn clip_report(mut self, bytes: usize) -> Case {
        self.clip = Some(bytes);
        self
    }

    /// `expect` says how the two results are compared.
    #[must_use]
    pub fn expect(mut self, expect: Expect) -> Case {
        self.expect = expect;
        self
    }

    /// `command` returns the program, set up to run this case in `folder`.
    fn command(&self, folder: &Folder, program: &Program, stdin: &Path) -> Command {
        let mut command = program.command();
        command
            .args(&self.args)
            .current_dir(folder.path())
            .stdin(if self.stdin.is_some() {
                Stdio::from(File::open(stdin).unwrap())
            } else {
                Stdio::null()
            })
            .stdout(if self.to_dev_full {
                Stdio::from(File::create("/dev/full").unwrap())
            } else {
                Stdio::piped()
            })
            .stderr(Stdio::piped());
        for (name, value) in &self.environment {
            if value.is_empty() {
                command.env_remove(name);
            } else {
                command.env(name, value);
            }
        }
        command
    }

    /// `stage` writes the files of the case in `folder`, and returns the file that
    /// holds the standard input.
    fn stage(&self, folder: &Folder, made: &[(String, Option<Vec<u8>>)]) -> PathBuf {
        for name in &self.fixture_files() {
            folder.write(name.as_bytes(), &fixture(name));
        }
        for name in &self.folders {
            fs::create_dir_all(folder.path().join(OsString::from_vec(name.to_vec()))).unwrap();
        }
        for (name, content) in &self.readonlys {
            let path = folder.path().join(OsString::from_vec(name.to_vec()));
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent).unwrap();
            }
            fs::write(&path, content).unwrap();
            let mut permission = fs::metadata(&path).unwrap().permissions();
            permission.set_mode(0o444);
            fs::set_permissions(&path, permission).unwrap();
        }
        for (name, content) in &self.files {
            folder.write(name, content);
        }
        for (name, content) in &self.scripts {
            let path = folder.path().join(OsString::from_vec(name.to_vec()));
            fs::write(&path, content).unwrap();
            let mut permission = fs::metadata(&path).unwrap().permissions();
            permission.set_mode(0o755);
            fs::set_permissions(&path, permission).unwrap();
        }
        for (name, _, fallback) in &self.derived {
            let content = made
                .iter()
                .find(|(done, _)| done == name)
                .and_then(|(_, content)| content.clone())
                .or_else(|| fallback.clone())
                .unwrap_or_else(|| panic!("uutils made no {name}"));
            folder.write(name.as_bytes(), &content);
        }
        let path = folder.path().join("STDIN");
        if let Some(content) = &self.stdin {
            fs::write(&path, content).unwrap();
        }
        path
    }

    /// `fixture_files` returns the arguments that name an input file of uutils.
    fn fixture_files(&self) -> Vec<String> {
        self.args
            .iter()
            .filter(|arg| Path::new(FIXTURES).join(arg).is_file())
            .cloned()
            .collect()
    }
}

/// The words a comparison keeps of a `clap` message that shows the usage.
const USAGE_MARK: &str = "Usage:";

/// `own_usage` returns `text` with every paragraph that starts with a usage line reduced to
/// `Usage:` alone. The words of that line name the options of the program that wrote them, as
/// the row of the help screen in the README of `ssort` states, so a comparison keeps the
/// presence of the line and not its words. A paragraph is separated by an empty line, and only
/// a paragraph that begins with the word `Usage` is reduced.
pub fn own_usage(text: &str) -> String {
    text.split("\n\n")
        .map(|paragraph| {
            if paragraph.starts_with(USAGE_MARK) {
                USAGE_MARK
            } else {
                paragraph
            }
        })
        .collect::<Vec<_>>()
        .join("\n\n")
}

/// What one program did.
pub struct Outcome {
    pub status: ExitStatus,
    pub stdout: Vec<u8>,
    /// The words of standard error as a comparison reads them: every program name written as
    /// `sort`, and every usage paragraph reduced by [`own_usage`].
    pub words: String,
    /// The bytes of standard error as the program wrote them, for a report and for `dump`.
    pub stderr: Vec<u8>,
    pub written: Vec<(String, Option<Vec<u8>>)>,
    /// The program was killed because it did not end within `RUN_TIMEOUT`.
    pub timed_out: bool,
}

/// `run` runs `program` on the case in a folder of its own, and ends the program when it
/// takes longer than `RUN_TIMEOUT`.
fn run(
    case: &Case,
    program: &Program,
    test: &str,
    tag: &str,
    made: &[(String, Option<Vec<u8>>)],
) -> Outcome {
    let folder = Folder::new(test, tag);
    let stdin = case.stage(&folder, made);
    let mut child = case
        .command(&folder, program, &stdin)
        .spawn()
        .unwrap_or_else(|error| panic!("{program} {:?}: {error}", case.args));
    let out = child
        .stdout
        .take()
        .map(drain_pipe)
        .unwrap_or_else(empty_pipe);
    let err = child
        .stderr
        .take()
        .map(drain_pipe)
        .unwrap_or_else(empty_pipe);
    let process::Ended { status, hung } = process::wait_within(
        &mut child,
        RUN_TIMEOUT,
        Duration::from_millis(1),
        process::Reach::Program,
        &format!("{program} {:?}", case.args),
    );
    let output = Output {
        status,
        stdout: out.join().unwrap(),
        stderr: err.join().unwrap(),
    };
    let written = written_files(&case.args)
        .into_iter()
        .map(|name| (name.clone(), folder.read(&name)))
        .collect();
    Outcome::new(&output, written, hung)
}

/// `drain_pipe` returns a thread that reads `pipe` to its end and returns the bytes.
pub fn drain_pipe<R>(mut pipe: R) -> thread::JoinHandle<Vec<u8>>
where
    R: Read + Send + 'static,
{
    thread::spawn(move || {
        let mut bytes = Vec::new();
        let _ = pipe.read_to_end(&mut bytes);
        bytes
    })
}

/// `empty_pipe` returns a thread that has no bytes, for a stream the run does not pipe.
fn empty_pipe() -> thread::JoinHandle<Vec<u8>> {
    thread::spawn(Vec::new)
}

impl Outcome {
    fn new(output: &Output, written: Vec<(String, Option<Vec<u8>>)>, timed_out: bool) -> Outcome {
        Outcome {
            status: output.status,
            stdout: output.stdout.clone(),
            words: own_usage(&words(output)),
            stderr: output.stderr.clone(),
            written,
            timed_out,
        }
    }

    /// `plain` returns the bytes of standard error with every program name written as `sort` and
    /// with every usage paragraph kept whole. In both programs the usage line of a refusal of the
    /// option parser holds one list of operands behind the name of the program, so the comparison
    /// of two such reports reads the usage paragraph byte for byte. The help screen of a program
    /// holds the words of the program, and a comparison of two help screens keeps the cut of
    /// [`own_usage`].
    pub fn plain(&self) -> String {
        normalize(&self.stderr)
    }
}

/// `written_files` returns the names that `-o` and `--output` give inside the folder. The names are
/// read from the arguments after the walk that turns the position form of old `sort` into one `-k`
/// word, because the option parser reads the word behind an option as the value of the option:
/// `-o +0.0 i.txt` hands `-o` the word `-k1`, so the file the run writes is `-k1` and no file is
/// named `+0.0`. The walk is the walk of the module under test, so the names cannot drift from the
/// words the program is handed.
fn written_files(args: &[String]) -> Vec<String> {
    const OPTIONS: [&str; 2] = ["-o", "--output"];
    const PREFIXES: [&str; 2] = ["--output=", "-o="];
    let given: Vec<OsString> = args.iter().map(OsString::from).collect();
    let (handed, _) = sortnet_textorder::fields::rewrite_legacy_arguments(given);
    let args: Vec<String> = handed
        .iter()
        .map(|name| name.to_string_lossy().into_owned())
        .collect();
    let mut names = Vec::new();
    let mut index = 0;
    while index < args.len() {
        let arg = args[index].as_str();
        let name = if OPTIONS.contains(&arg) {
            index += 1;
            args.get(index).map(String::as_str)
        } else if let Some(name) = PREFIXES.iter().find_map(|prefix| arg.strip_prefix(prefix)) {
            Some(name)
        } else {
            // The value of `-o` joined onto its letter: `-ow.txt` names the file `w.txt`.
            arg.strip_prefix("-o").filter(|rest| !rest.is_empty())
        };
        if let Some(name) = name.filter(|name| !name.starts_with('/')) {
            names.push(name.to_string());
        }
        index += 1;
    }
    names
}

/// The most bytes of one stream that a report prints whole. An input line of a megabyte would
/// otherwise bury the finding its report names.
const SHOW_LIMIT: usize = 512;

/// `shown` returns the bytes of a report: the text of a short stream, and of a long one its
/// first and last bytes with the count of its bytes and the sum of them all, so that two
/// streams of one length that differ anywhere still show another line.
pub fn shown(bytes: &[u8]) -> String {
    if bytes.len() <= SHOW_LIMIT {
        return escaped(bytes);
    }
    let head = escaped(&bytes[..SHOW_LIMIT / 2]);
    let tail = escaped(&bytes[bytes.len() - SHOW_LIMIT / 4..]);
    format!("{head}[{} bytes, sum {:#x}]{tail}", bytes.len(), sum(bytes))
}

/// `escaped` returns `bytes` as text that stays text: a byte that is not a printable ASCII one
/// stands as its two hexadecimal digits, so that an input with a NUL byte or with bytes that are
/// no UTF-8 does not turn the report of a run into a file of binary data.
fn escaped(bytes: &[u8]) -> String {
    let mut text = String::with_capacity(bytes.len());
    for &byte in bytes {
        match byte {
            b'\\' => text.push_str(r"\\"),
            b'\n' => text.push_str(r"\n"),
            b'\r' => text.push_str(r"\r"),
            b'\t' => text.push_str(r"\t"),
            0x20..=0x7e => text.push(byte as char),
            other => text.push_str(&format!("\\x{other:02x}")),
        }
    }
    text
}

/// `sum` returns the FNV-1a sum of `bytes`, which a report of a long stream names beside the
/// bytes it prints.
fn sum(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |held, &byte| {
        (held ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// `show` returns the words that name one result in a report. The bytes of standard error are
/// the raw ones, so that a report shows what a program really wrote.
fn show(program: &str, outcome: &Outcome, clip: Option<usize>) -> String {
    format!(
        "{program}: status {:?}, stdout {:?}, stderr {:?}, files {:?}",
        outcome.status,
        report_bytes(&outcome.stdout, clip),
        clipped(&String::from_utf8_lossy(&outcome.stderr), clip),
        outcome
            .written
            .iter()
            .map(|(name, content)| (
                name.clone(),
                content.as_ref().map(|bytes| report_bytes(bytes, clip))
            ))
            .collect::<Vec<_>>()
    )
}

/// `report_bytes` returns `bytes` for a report. A case that asks for a clip gets the first
/// characters of the text, and any other case gets [`shown`], which keeps the text of a short
/// stream and escapes the bytes that are not printable.
pub fn report_bytes(bytes: &[u8], clip: Option<usize>) -> String {
    match clip {
        Some(_) => clipped(&String::from_utf8_lossy(bytes), clip),
        None => shown(bytes),
    }
}

/// `clipped` returns `text` for a report: every character of it, or its first `clip`
/// characters followed by the count of bytes left out, in brackets.
pub fn clipped(text: &str, clip: Option<usize>) -> String {
    let Some(bytes) = clip else {
        return text.to_string();
    };
    if text.len() <= bytes {
        return text.to_string();
    }
    let end = text
        .char_indices()
        .nth(bytes)
        .map_or(text.len(), |(at, _)| at);
    format!("{}[{} bytes left out]", &text[..end], text.len() - end)
}

/// `equal` compares two results as `case` asks for and returns whether they differ.
fn equal(case: &Case, reference: &Outcome, ours: &Outcome) -> bool {
    if ours.status != reference.status && case.expect != Expect::Verdict {
        return false;
    }
    match case.expect {
        Expect::Status => true,
        Expect::Equal => {
            ours.stdout == reference.stdout
                && ours.words == reference.words
                && ours.written == reference.written
        }
        Expect::Grouped => {
            ours.words == reference.words && grouped(&ours.stdout, &reference.stdout, b'\n', true)
        }
        Expect::Loosened => {
            ours.words == reference.words
                && same_length(&ours.stdout, &reference.stdout, b'\n')
                && every_line_is_a_line_of(&ours.stdout, &reference.stdout, b'\n')
        }
        // Which line of a group of equal keys stands is the open order's own, so a line
        // of one result need not be a line of the other: only their count and their words
        // are compared here, where the result of a drawn case has its lines against the
        // input, which both of them can be asked of.
        Expect::Members => {
            ours.words == reference.words && same_length(&ours.stdout, &reference.stdout, b'\n')
        }
        // The lines of the result stand in the file of `-o` when the command line names
        // one, the marking lines of `--debug` going along with them. Where the pairs of
        // lines and marks do not agree, the run of `-u` may still stand, its choice of a
        // line of a group being the open order's own.
        Expect::Marked => {
            ours.words == reference.words && {
                let ours_text = result_bytes(ours);
                let theirs = result_bytes(reference);
                marked_records(&ours_text) == marked_records(&theirs)
                    || stands_of_the_input(case, &ours_text, &theirs, terminator_of(&case.args))
                        .is_none()
            }
        }
        Expect::Verdict => ours.words == reference.words,
    }
}

/// `grouped` tells whether `ours` holds the same lines as `reference` and, when
/// `strict` says so, keeps every line that is equal to another one next to it.
fn grouped(ours: &[u8], reference: &[u8], terminator: u8, strict: bool) -> bool {
    fn sorted(text: &[u8], terminator: u8) -> Vec<&[u8]> {
        let mut lines: Vec<&[u8]> = lines_of(text, terminator);
        lines.sort_unstable();
        lines
    }
    if sorted(ours, terminator) != sorted(reference, terminator) {
        return false;
    }
    if !strict {
        return true;
    }
    let mut seen: Vec<&[u8]> = Vec::new();
    for line in lines_of(ours, terminator) {
        if let Some(last) = seen.last()
            && *last == line
        {
            continue;
        }
        if seen.contains(&line) {
            return false;
        }
        seen.push(line);
    }
    true
}

/// `equal_lines_stand_together` tells whether an output of the case is checked for
/// equal lines standing together, the check design decision D30 allows for a free order. It holds
/// only while the comparison is the plain one over whole lines: an option like `-f`
/// makes lines equal that are not equal as bytes, and then the reference scatters the
/// lines of one class through their block too, so only a permutation is checked there.
fn equal_lines_stand_together(args: &[String]) -> bool {
    !args.iter().any(|arg| {
        [
            "-b",
            "--ignore-leading-blanks",
            "-d",
            "--dictionary-order",
            "-f",
            "--ignore-case",
            "-i",
            "--ignore-nonprinting",
            "-g",
            "--general-numeric-sort",
            "-h",
            "--human-numeric-sort",
            "-M",
            "--month-sort",
            "-n",
            "--numeric-sort",
            "-V",
            "--version-sort",
            "-k",
            "--key",
        ]
        .contains(&arg.as_str())
            || arg.starts_with("--key=")
            || (arg.starts_with("--sort=") && arg != "--sort=random")
    })
}

/// `asks_random_source` says whether the command line names the file that gives both programs
/// one salt, which makes the rank of a line one rank in both programs.
fn asks_random_source(args: &[String]) -> bool {
    args.iter()
        .any(|arg| arg == "--random-source" || arg.starts_with("--random-source="))
}

/// `asks_stable_or_unique` says whether the command line asks the reference for the stable sort
/// that `sort_by` of the reference takes for `-s` and `-u`. Such a run leaves the lines of one
/// rank in the order of their arrival, which is the order `ssort` writes there.
fn asks_stable_or_unique(args: &[String]) -> bool {
    args.iter().any(|arg| {
        let Some(cluster) = arg.strip_prefix('-') else {
            return false;
        };
        if cluster.starts_with('-') {
            return cluster == "stable" || cluster == "unique";
        }
        cluster.contains('s') || cluster.contains('u')
    })
}

/// The compared runs of one shared `--random-source` file whose two programs wrote the same
/// lines in bytes that differ, the sort of the reference not being stable.
static SHARED_RANK_DIFFS: AtomicUsize = AtomicUsize::new(0);

/// The smallest input among those runs, so that a report names one case a reader can look at.
static SMALLEST_SHARED_RANK: Mutex<Option<SharedRank>> = Mutex::new(None);

/// What one run of [`SMALLEST_SHARED_RANK`] keeps: enough to write the command line and the two
/// results again.
struct SharedRank {
    /// The count of bytes every input of the case held.
    bytes: usize,
    /// The command line, the variables of the run, both results, and the byte where they part.
    words: String,
}

/// `forget_shared_rank_diffs` sets the count of accepted runs of one shared rank back to
/// nothing, so that a run reports only what it compared itself.
pub fn forget_shared_rank_diffs() {
    SHARED_RANK_DIFFS.store(0, Ordering::Relaxed);
    *SMALLEST_SHARED_RANK.lock().unwrap() = None;
}

/// `shared_rank_diffs` returns how many compared runs the comparison accepted because both
/// programs shared the file of `--random-source` and wrote the same lines in another place.
#[must_use]
pub fn shared_rank_diffs() -> usize {
    SHARED_RANK_DIFFS.load(Ordering::Relaxed)
}

/// `print_shared_rank_diffs` prints that count with the smallest of those runs.
pub fn print_shared_rank_diffs(test: &str) {
    println!(
        "{test}: {} runs of one --random-source file wrote the same lines in bytes that differ, \
         the sort of the reference not being stable without -s or -u",
        shared_rank_diffs()
    );
    if let Some(smallest) = SMALLEST_SHARED_RANK.lock().unwrap().as_ref() {
        println!(
            "{test}: smallest of those runs, {} bytes of input: {}",
            smallest.bytes, smallest.words
        );
    }
}

/// `first_difference` returns the place of the first byte where `ours` and `theirs` part
/// company, or the count of bytes of the shorter text where one of them is the beginning of the
/// other.
fn first_difference(ours: &[u8], theirs: &[u8]) -> usize {
    ours.iter()
        .zip(theirs)
        .position(|(mine, theirs)| mine != theirs)
        .unwrap_or_else(|| ours.len().min(theirs.len()))
}

/// `shared_rank_drift` is the comparison of a run whose command line names the file of
/// `--random-source`, the file that gives both programs one salt and therefore one rank per
/// line. Two lines of one rank are one group whose place each program decides with its own sort:
/// the reference takes `par_sort_unstable_by` unless `-s` or `-u` stands on the command line,
/// and `ssort` leaves the lines of one rank in the order of arrival. Where the two orders of such
/// a group differ, the comparison asks that both programs write equal lines, and counts the run
/// in [`SHARED_RANK_DIFFS`].
fn shared_rank_drift(
    case: &Case,
    ours: &Outcome,
    reference: &Outcome,
    ours_bytes: &[u8],
    theirs: &[u8],
    terminator: u8,
) -> Option<Kind> {
    if ours.stdout == reference.stdout && ours.written == reference.written {
        return words_class(reference, ours);
    }
    // Only the plain compare over the whole bytes of a line gives a line one rank in both
    // programs. Behind a filter of `-d`, `-f`, `-i` or `-b`, or behind a key, the two programs
    // read two ranks for one line, which the table of differences of the README names, so the
    // lines of the two results are all that is compared there.
    if !equal_lines_stand_together(&case.args) {
        if !grouped(ours_bytes, theirs, terminator, false) {
            return stands_of_the_input(case, ours_bytes, theirs, terminator);
        }
        return words_class(reference, ours);
    }
    // `-s` or `-u` takes the stable sort of the reference, which leaves the lines of one rank in
    // the order of their arrival. `ssort` writes that order too, so both owe the same bytes.
    if asks_stable_or_unique(&case.args) {
        return Some(Kind::Bytes);
    }
    if !grouped(ours_bytes, theirs, terminator, false) {
        return stands_of_the_input(case, ours_bytes, theirs, terminator);
    }
    let kind = words_class(reference, ours);
    if kind.is_none() {
        note_shared_rank_difference(case, ours, reference, terminator);
    }
    kind
}

/// `note_shared_rank_difference` counts one compared run whose bytes differ over the lines of
/// one rank, and keeps the smallest input among them.
fn note_shared_rank_difference(case: &Case, ours: &Outcome, reference: &Outcome, terminator: u8) {
    SHARED_RANK_DIFFS.fetch_add(1, Ordering::Relaxed);
    let ours_bytes = result_bytes(ours);
    let theirs = result_bytes(reference);
    let bytes = input_bytes(case, terminator).len();
    let mut smallest = SMALLEST_SHARED_RANK.lock().unwrap();
    if smallest.as_ref().is_some_and(|held| held.bytes <= bytes) {
        return;
    }
    *smallest = Some(SharedRank {
        bytes,
        words: format!(
            "{} lines, args={:?}, env={:?}, first difference at byte {}, uutils wrote {:?}, \
             ssort wrote {:?}",
            lines_of(&theirs, terminator).len(),
            case.args,
            case.environment,
            first_difference(&ours_bytes, &theirs),
            report_bytes(&theirs, Some(400)),
            report_bytes(&ours_bytes, Some(400)),
        ),
    });
}

/// `lines_of` returns the lines of a text: the pieces between the terminator bytes,
/// without the empty piece that a text ending in its terminator leaves behind.
fn lines_of(text: &[u8], terminator: u8) -> Vec<&[u8]> {
    let mut lines = parts(text, terminator);
    if lines.last().is_some_and(|line| line.is_empty()) {
        lines.pop();
    }
    lines
}

/// `parts` splits `text` at every `terminator` byte, the way the programs count lines.
fn parts(text: &[u8], terminator: u8) -> Vec<&[u8]> {
    text.split(|&byte| byte == terminator).collect()
}

/// `sort_lines` puts the lines of `bytes` in the order of their bytes, which is what an input
/// of a merge has to stand in.
pub fn sort_lines(bytes: &mut Vec<u8>, terminator: u8) {
    let mut lines: Vec<Vec<u8>> = bytes
        .split(|&byte| byte == terminator)
        .map(<[u8]>::to_vec)
        .collect();
    if lines.last().is_some_and(Vec::is_empty) {
        lines.pop();
    }
    lines.sort();
    bytes.clear();
    for line in &lines {
        bytes.extend_from_slice(line);
        bytes.push(terminator);
    }
}

/// `key_letters` returns the ordering options that stand at the end of a `-k` argument.
pub fn key_letters(key: &str) -> &str {
    let bytes = key.as_bytes();
    let mut start = bytes.len();
    while start > 0 && bytes[start - 1].is_ascii_alphabetic() {
        start -= 1;
    }
    &key[start..]
}

/// `orders_the_line_by_case` tells whether the ordering options of a key are the letter `f`, or
/// `f` and `r` alone. These are the options under which the reference may still compare a whole
/// line by its case-insensitive fast way, which takes its direction from the global `-r` alone.
/// The fast path asks more than this, an end of a key not written out among it, so the answer is
/// a step wider than the path on purpose: a key that no fast path can take loses its `f` too.
/// That costs a little coverage and keeps the draw from depending on the exact conditions of a
/// path in a program of somebody else.
pub fn orders_the_line_by_case(letters: &str) -> bool {
    !letters.is_empty()
        && letters.contains('f')
        && letters.chars().all(|letter| letter == 'f' || letter == 'r')
}

/// The field markers that can stand behind the `args=` field of a report line.
const REPORT_FIELDS: [&str; 2] = ["|stdin=", "|tags="];

/// `args_of` returns the command line one report names: the text behind `args=` up to the next
/// field of that line.
pub fn args_of(report: &str) -> String {
    let line = report.lines().next().unwrap_or_default();
    let Some(from) = line.find("args=") else {
        return String::new();
    };
    let from = from + "args=".len();
    let rest = &line[from..];
    let end = REPORT_FIELDS
        .iter()
        .filter_map(|field| rest.find(field))
        .min()
        .unwrap_or(rest.len());
    rest[..end].to_string()
}

/// `words_shape` returns the messages of standard error one report names, joined by a tab,
/// which is the wording a soft finding differs in.
pub fn words_shape(report: &str) -> String {
    let mut shapes = Vec::new();
    let mut rest = report;
    while let Some(from) = rest.find(", stderr \"") {
        rest = &rest[from + ", stderr \"".len()..];
        let mut words = String::new();
        let mut escaped = false;
        for letter in rest.chars() {
            if escaped {
                words.push(letter);
                escaped = false;
                continue;
            }
            if letter == '\\' {
                words.push(letter);
                escaped = true;
                continue;
            }
            if letter == '"' {
                break;
            }
            words.push(letter);
        }
        shapes.push(words);
        rest = &rest[rest.find('"').unwrap_or_default()..];
    }
    shapes.join("\t")
}

/// `same_length` tells whether two texts hold the same count of lines.
fn same_length(ours: &[u8], reference: &[u8], terminator: u8) -> bool {
    parts(ours, terminator).len() == parts(reference, terminator).len()
}

/// `every_line_is_a_line_of` tells whether every line of `lines` is one of the lines of
/// `haystack`.
fn every_line_is_a_line_of(lines: &[u8], haystack: &[u8], terminator: u8) -> bool {
    let known = lines_of(haystack, terminator);
    lines_of(lines, terminator)
        .iter()
        .all(|line| known.contains(line))
}

/// The words a marking line writes where a selector reads no part of the line.
const NO_MATCH: &[u8] = b"^ no match for key";

/// `marking_line` says whether a line of a `--debug` output marks the line above it:
/// spaces behind a run of underscores, or spaces behind the words that name no match.
/// The input of these tests holds no underscore and no caret, so a line of the input is
/// never taken for a marking line.
fn marking_line(line: &[u8]) -> bool {
    let blanks = line.iter().take_while(|&&byte| byte == b' ').count();
    let marks = &line[blanks..];
    !marks.is_empty() && (marks.iter().all(|&byte| byte == b'_') || marks == NO_MATCH)
}

/// `marked_records` splits a `--debug` output into the lines of the run, each of them
/// with the marking lines written under it, and returns those records in order. Both
/// programs end every line and every marking line with a newline, whatever `-z` names, so
/// the split does not follow the terminator of the run. The records are sorted: the order
/// of the lines of an open order is not compared, while every line is compared with its
/// own marks.
fn marked_records(text: &[u8]) -> Vec<Vec<&[u8]>> {
    let mut records: Vec<Vec<&[u8]>> = Vec::new();
    for line in lines_of(text, b'\n') {
        match (marking_line(line), records.last_mut()) {
            (true, Some(record)) => record.push(line),
            _ => records.push(vec![line]),
        }
    }
    records.sort();
    records
}

/// `terminator_of` returns the byte that `-z` or `--zero-terminated` sets, or the
/// newline. The value of an option that takes one is skipped, so that a file name of
/// `-o -z` does not name the zero terminator.
fn terminator_of(args: &[String]) -> u8 {
    const TAKES_VALUE: [&str; 13] = [
        "-o",
        "--output",
        "-t",
        "-k",
        "--key",
        "-S",
        "-T",
        "--random-source",
        "--compress-program",
        "--batch-size",
        "--files0-from",
        "--parallel",
        "--sort",
    ];
    let mut index = 0;
    while index < args.len() {
        let arg = args[index].as_str();
        if arg == "-z" || (arg.starts_with("--zero") && !arg.contains('=')) {
            return 0;
        }
        if TAKES_VALUE.contains(&arg) {
            index += 1;
        }
        index += 1;
    }
    b'\n'
}

/// `input_bytes` returns the bytes the case feeds to a program: the standard input and
/// every file. The last line of each input ends there, as it does in the programs.
fn input_bytes(case: &Case, terminator: u8) -> Vec<u8> {
    let mut text = Vec::new();
    let mut add = |bytes: &[u8]| {
        text.extend_from_slice(bytes);
        if !text.is_empty() && text.last() != Some(&terminator) {
            text.push(terminator);
        }
    };
    if let Some(stdin) = &case.stdin {
        add(stdin);
    }
    for (_, content) in &case.files {
        add(content);
    }
    text
}

/// `result_bytes` returns the lines a run produced: the standard output, or the content
/// of the files written by `-o` when the standard output is empty.
fn result_bytes(outcome: &Outcome) -> Vec<u8> {
    if !outcome.stdout.is_empty() {
        return outcome.stdout.clone();
    }
    let mut text = Vec::new();
    for (_, content) in &outcome.written {
        if let Some(content) = content {
            text.extend_from_slice(content);
        }
    }
    text
}

/// The ways in which the two programs of a drawn comparison can differ.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    /// The programs ended with different statuses.
    Status,
    /// The bytes of the lines, or the bytes of a file written by `-o`, differ.
    Bytes,
    /// One program wrote words where the other wrote none, or both succeeded with
    /// another words.
    WordsClass,
    /// Both programs failed with another words. The words of a wrong command line come
    /// from `clap`, and a disorder note names a line the two runs read another way, so
    /// these words do not have to agree.
    WordsText,
    /// `ssort` did not end within `RUN_TIMEOUT`.
    OursTimeout,
    /// The `sort` of uutils did not end within `RUN_TIMEOUT`.
    ReferenceTimeout,
    /// Both programs refused an option of the command line, each with the sentence that
    /// `clap` words for its own program. The run compared their status, their bytes and
    /// the fact that both wrote words.
    Refused,
}

impl Kind {
    /// `name` returns the word a report writes for one kind of difference.
    pub fn name(self) -> &'static str {
        match self {
            Kind::Status => "Status",
            Kind::Bytes => "Bytes",
            Kind::WordsClass => "WordsClass",
            Kind::WordsText => "WordsText",
            Kind::OursTimeout => "OursTimeout",
            Kind::ReferenceTimeout => "ReferenceTimeout",
            Kind::Refused => "Refused",
        }
    }
}

/// One difference of the two programs on one command line.
pub struct Drift {
    pub kind: Kind,
    /// Whether the difference is the one sentence that `clap` words twice, once for each program.
    /// A test that keeps its own totals reads this to tell a refused word apart from a words the
    /// two programs each owe an answer for; see [`the_two_refusals_ask_the_same_of_clap`].
    pub clap_refusal: bool,
    pub report: String,
    /// What each program did, so that `dump` can keep the case exactly as it ran.
    pub ours: Outcome,
    pub reference: Outcome,
    /// The content that uutils wrote for the derived input files of the case.
    pub made: Vec<(String, Option<Vec<u8>>)>,
}

impl Drift {
    /// `hard` says that `ssort` has to answer for the difference. The words both
    /// programs wrote on a failure do not, because a wrong command line is worded by
    /// `clap`, and the two sentences of a refusal name the program that wrote them.
    #[must_use]
    pub fn hard(&self) -> bool {
        !matches!(self.kind, Kind::WordsText | Kind::Refused)
    }
}

/// How the two programs answered on the report that the option parser of a program words. The
/// comparison reads the bytes of the two reports as [`Outcome::plain`] returns the bytes: the name
/// of the program stands as `sort` in both reports, and the usage paragraph keeps every word.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Refusal {
    /// One of the runs, or neither run, wrote the report of a refusal of the option parser, so the
    /// two reports have nothing to agree on.
    NotBoth,
    /// Both programs wrote the report of a refusal of the option parser, and every byte of the two
    /// reports agreed.
    Alike,
    /// Both programs wrote the report of a refusal of the option parser, and a byte of one report
    /// stood apart from the other.
    Apart,
}

/// What both programs did on one case, beside how the expectation of the case found the two
/// answers to differ.
pub struct Answers {
    pub ours: Outcome,
    pub reference: Outcome,
    /// How the two answers differed under the expectation of the case, or None where the
    /// expectation found no difference.
    pub kind: Option<Kind>,
    /// How the two answers stood on the report of a refusal of the option parser.
    pub refusal: Refusal,
    pub made: Vec<(String, Option<Vec<u8>>)>,
}

/// `answers` runs both programs on `case` and returns what each did, how the two differed, and how
/// the two stood on a refusal of the option parser. A test that keeps counts of its own reads the
/// two answers of a case that differed in nothing, which `drift` withholds.
pub fn answers(test: &str, case: &Case) -> Answers {
    let made = made_files(case);
    let ours = run(case, &ssort(), test, "ours", &made);
    let reference = run(case, &uutils(), test, "reference", &made);
    let kind = drift_kind(case, &reference, &ours);
    let refusal = refusal_between(&ours, &reference);
    Answers {
        ours,
        reference,
        kind,
        refusal,
        made,
    }
}

/// `refusal_between` answers how `ours` and `reference` stood on the report that the option parser
/// of a program words. That report opens with the word `error`, while the words that a run of the
/// program words for itself open with the name of the program, which is how the first line tells
/// the two kinds of words apart. The comparison reads every byte of the two reports as
/// [`Outcome::plain`] returns the bytes, with the words of the usage paragraph of a refusal.
fn refusal_between(ours: &Outcome, reference: &Outcome) -> Refusal {
    if !(is_refusal(&ours.words) && is_refusal(&reference.words)) {
        return Refusal::NotBoth;
    }
    match ours.plain() == reference.plain() {
        true => Refusal::Alike,
        false => Refusal::Apart,
    }
}

/// `is_refusal` answers whether `words` opens with the first line of the report that the option
/// parser of a program words.
fn is_refusal(words: &str) -> bool {
    words
        .lines()
        .next()
        .is_some_and(|line| line.starts_with("error: "))
}

/// `finding` returns the report line of the difference of kind `kind` between the two answers of
/// `answered`, in the shape that lets a report sort its lines by the kind. `refused` says that the
/// difference stands in the one report that both programs worded in the arms of their own option
/// parser.
pub fn finding(case: &Case, kind: Kind, refused: bool, answered: &Answers) -> String {
    format!(
        "{:?}: {}\n  {}\n  {}",
        case.args,
        match kind {
            Kind::Status => "another status",
            Kind::Bytes => "another bytes",
            Kind::WordsClass => "another class of message",
            Kind::WordsText if refused => "another words of a refused option",
            Kind::WordsText => "another words on a failure",
            Kind::OursTimeout => "ssort did not end",
            Kind::ReferenceTimeout => "uutils did not end",
            Kind::Refused => "another words of a refused option",
        },
        show("uutils", &answered.reference, case.clip),
        show("ssort", &answered.ours, case.clip)
    )
}

/// `drift` runs both programs on `case` and returns how they differed, if they did.
pub fn drift(test: &str, case: &Case) -> Option<Drift> {
    let answered = answers(test, case);
    let kind = answered.kind?;
    let clap_refusal = kind == Kind::WordsText
        && the_two_refusals_ask_the_same_of_clap(&answered.ours.words, &answered.reference.words);
    Some(Drift {
        kind,
        clap_refusal,
        report: finding(case, kind, clap_refusal, &answered),
        ours: answered.ours,
        reference: answered.reference,
        made: answered.made,
    })
}

/// `dump` keeps the case of `drift` exactly as it ran, in a folder of the temporary files that
/// the report of the difference names. A report cannot hold a large input whole, so the folder
/// behind it holds every file the case read, the arguments of the run one per line in
/// `args.txt`, the variables of the run in `env.txt`, and the standard output, the words and
/// the status of each program. The `ssort` of this package, called with those arguments in that
/// folder, answers again.
#[must_use]
pub fn dump(
    test: &str,
    index: usize,
    seed: u64,
    locale: &str,
    case: &Case,
    drift: &Drift,
) -> PathBuf {
    let name = format!(
        "ssort-{test}-{index}-{seed:#x}-{}",
        locale.replace(['.', '-'], "_")
    );
    let path = std::env::temp_dir().join(name);
    let _ = fs::remove_dir_all(&path);
    fs::create_dir_all(&path).expect("the folder of a dumped case");
    let folder = Folder(path.clone());
    case.stage(&folder, &drift.made);
    // A `Folder` is gone when it is dropped, so the staged case of a finding is kept on foot.
    std::mem::forget(folder);
    fs::write(path.join("args.txt"), case.args.join("\n")).expect("the arguments of a dumped case");
    fs::write(
        path.join("env.txt"),
        case.environment
            .iter()
            .map(|(name, value)| {
                if value.is_empty() {
                    format!("{name}=<removed>\n")
                } else {
                    format!("{name}={value}\n")
                }
            })
            .collect::<String>(),
    )
    .expect("the variables of a dumped case");
    for (program, outcome) in [("uutils", &drift.reference), ("ssort", &drift.ours)] {
        fs::write(path.join(format!("{program}.stdout")), &outcome.stdout)
            .expect("an output of a dumped case");
        fs::write(path.join(format!("{program}.stderr")), &outcome.stderr)
            .expect("the words of a dumped case");
        let status = match (outcome.timed_out, outcome.status.code()) {
            (true, _) => "timed out".to_string(),
            (false, Some(code)) => code.to_string(),
            (false, None) => format!("signal {:?}", outcome.status.signal()),
        };
        fs::write(
            path.join(format!("{program}.status")),
            format!("{status}\n"),
        )
        .expect("a status of a dumped case");
    }
    path
}

/// `drift_kind` returns how the two results differ under the expectation of the case.
fn drift_kind(case: &Case, reference: &Outcome, ours: &Outcome) -> Option<Kind> {
    if ours.timed_out {
        return Some(Kind::OursTimeout);
    }
    if reference.timed_out {
        return Some(Kind::ReferenceTimeout);
    }
    if dies_after_the_missing_folder(reference, ours) {
        MISSING_FOLDER_RUNS.fetch_add(1, Ordering::Relaxed);
        return None;
    }
    if ours.status != reference.status && case.expect != Expect::Verdict {
        return Some(Kind::Status);
    }
    let terminator = terminator_of(&case.args);
    match case.expect {
        Expect::Status => None,
        Expect::Equal => {
            if ours.stdout != reference.stdout || ours.written != reference.written {
                return Some(Kind::Bytes);
            }
            words_kind(reference, ours)
        }
        Expect::Grouped => {
            if !reference.status.success() {
                if ours.written != reference.written {
                    return Some(Kind::Bytes);
                }
                return words_class(reference, ours);
            }
            let input = input_bytes(case, terminator);
            if input.is_empty() {
                if ours.written != reference.written {
                    return Some(Kind::Bytes);
                }
                return words_class(reference, ours);
            }
            let ours_bytes = result_bytes(ours);
            let theirs = result_bytes(reference);
            if ours_bytes.is_empty() != theirs.is_empty() {
                return Some(Kind::Bytes);
            }
            if asks_random_source(&case.args) {
                return shared_rank_drift(case, ours, reference, &ours_bytes, &theirs, terminator);
            }
            if !grouped(
                &ours_bytes,
                &theirs,
                terminator,
                equal_lines_stand_together(&case.args),
            ) {
                return stands_of_the_input(case, &ours_bytes, &theirs, terminator);
            }
            words_class(reference, ours)
        }
        Expect::Loosened | Expect::Members => {
            if !reference.status.success() {
                if ours.written != reference.written {
                    return Some(Kind::Bytes);
                }
                return words_class(reference, ours);
            }
            let input = input_bytes(case, terminator);
            if input.is_empty() {
                if ours.written != reference.written {
                    return Some(Kind::Bytes);
                }
                return words_class(reference, ours);
            }
            let ours_lines = result_bytes(ours);
            let theirs = result_bytes(reference);
            if ours_lines.is_empty() != theirs.is_empty()
                || !every_line_is_a_line_of(&ours_lines, &input, terminator)
                || !every_line_is_a_line_of(&theirs, &input, terminator)
            {
                return stands_of_the_input(case, &ours_lines, &theirs, terminator);
            }
            words_class(reference, ours)
        }
        Expect::Marked => {
            if !reference.status.success() {
                if ours.written != reference.written {
                    return Some(Kind::Bytes);
                }
                return words_class(reference, ours);
            }
            if marked_records(&result_bytes(ours)) != marked_records(&result_bytes(reference)) {
                return stands_of_the_input(
                    case,
                    &result_bytes(ours),
                    &result_bytes(reference),
                    terminator,
                );
            }
            words_class(reference, ours)
        }
        Expect::Verdict => words_class(reference, ours),
    }
}

/// `words_kind` compares the standard error of two results that have the same status.
fn words_kind(reference: &Outcome, ours: &Outcome) -> Option<Kind> {
    if ours.words == reference.words {
        return None;
    }
    if ours.words.is_empty() != reference.words.is_empty() || reference.status.success() {
        return Some(Kind::WordsClass);
    }
    Some(Kind::WordsText)
}

/// `clap_class` returns the part of a refusal that `clap` words which both programs have to answer
/// alike: the first line, naming the kind of the wrong word and the option it stands on, and the
/// words the option accepts when the option has such a list. None is returned for a message a
/// program words itself, which begins with the name of that program, because all of it is compared.
fn clap_class(words: &str) -> Option<String> {
    let body = words.strip_prefix("error: ")?;
    let first = body.lines().next().unwrap_or_default();
    let list = body
        .lines()
        .find(|line| line.trim_start().starts_with("[possible values:"))
        .unwrap_or_default()
        .trim();
    Some(format!("{}\n{list}", numbers_named_by_their_reading(first)))
}

/// `numbers_named_by_their_reading` writes each word between apostrophes that is a number from
/// end to end as the number it stands for. The reference names a refused word of a number by that
/// number, so the bytes `1e3` are named `1000` and `18446744073709551616` is named by the number
/// nearest to it, while `clap` of this program names the bytes it was handed. The words the option
/// accepts and the option itself are named alike either way, and no class of a refusal turns on
/// how one of its numbers is written. A word that is no number keeps its bytes, and so does
/// everything outside the apostrophes.
fn numbers_named_by_their_reading(sentence: &str) -> String {
    sentence
        .split('\'')
        .enumerate()
        .map(|(part, word)| {
            if part % 2 == 1 {
                reading_of_a_number(word).unwrap_or_else(|| word.to_string())
            } else {
                word.to_string()
            }
        })
        .collect::<Vec<String>>()
        .join("'")
}

/// `reading_of_a_number` returns the shortest way of writing the number that `word` is from end to
/// end, or None when a byte of it stands outside the number. Text of digits behind an optional
/// sign is a whole number, which knows no negative zero, so `-0` is written `0`; any other text is
/// a float, which has one. This is how the reference writes a name that is a number, in its own
/// messages as in the words of a refusal.
fn reading_of_a_number(word: &str) -> Option<String> {
    let digits = word.strip_prefix(['+', '-']).unwrap_or(word);
    let whole = (!digits.is_empty() && digits.bytes().all(|byte| byte.is_ascii_digit()))
        .then(|| word.parse::<i128>().ok().map(|number| number as f64))
        .flatten();
    whole
        .or_else(|| word.parse::<f64>().ok())
        .map(|number| format!("{number}"))
}

/// `the_two_refusals_ask_the_same_of_clap` tells whether both programs stopped at the same word of
/// the same option, which is the case where only the sentence of `clap` differs. It answers the
/// field [`Drift::clap_refusal`], which a test that keeps its own totals reads.
///
/// Both programs ask `clap` to read their command line, and `clap` words the sentence of a refused
/// word for the program it stands in: it names the option with the placeholders of that program's
/// own definitions, puts that program's usage line under the first line, and adds a suggestion of
/// its own. The README holds the usage line apart as a difference of the two programs, and one
/// version of `clap` words the same refusal a little differently. What the two programs have to
/// answer alike is the class of the refusal: which kind of wrong word, on which option, and which
/// list of words that option accepts.
pub fn the_two_refusals_ask_the_same_of_clap(ours: &str, reference: &str) -> bool {
    matches!(
        (clap_class(ours), clap_class(reference)),
        (Some(ours), Some(reference)) if ours == reference
    )
}

/// The words a run writes when the folder of `-T` holds no temporary file.
const NO_TEMP_FOLDER: &str = "cannot create temporary file in";

/// The runs of a comparison that were accepted because the reference died on a signal
/// after the words that the folder of `-T` is not there.
static MISSING_FOLDER_RUNS: AtomicUsize = AtomicUsize::new(0);

/// `forget_missing_folder_runs` sets the count of accepted runs of a missing folder back to
/// nothing, so that a run reports only what it compared itself.
pub fn forget_missing_folder_runs() {
    MISSING_FOLDER_RUNS.store(0, Ordering::Relaxed);
}

/// `missing_folder_runs` returns how many runs the comparison accepted because the
/// reference died on a signal after the words that the folder of `-T` is not there.
#[must_use]
pub fn missing_folder_runs() -> usize {
    MISSING_FOLDER_RUNS.load(Ordering::Relaxed)
}

/// The start of the report that Rust writes for a thread that panicked.
const THREAD_PANIC: &str = "\nthread '";

/// The error of the panic of a thread of the reference that sends the lines it read to a
/// merge that is gone.
const LOST_MERGE: &str = "SendError";

/// `dies_after_the_missing_folder` tells whether the reference stopped on a signal because
/// the folder of `-T` is not there, while `ssort` wrote the words about that folder and
/// ended with the status 2.
///
/// A merge over more files than one batch takes reads its inputs on threads, and the
/// reference asks for its folder of temporary files from those. Whether a thread is still
/// reading when the folder is asked for decides what the reference writes: the words about
/// the folder, a report of the panic of a thread that sends to the merge that is gone, or
/// the report alone. It then aborts, or ends with the status 2. `ssort` keeps the lines of a
/// merge to itself and always ends with the status 2 here. Both programs must agree on the
/// standard output and on every written file. A run of `ssort` that succeeds, or that writes
/// another message, is not accepted, and neither is a reference whose panic is another one.
fn dies_after_the_missing_folder(reference: &Outcome, ours: &Outcome) -> bool {
    let (spoken, panic) = match reference.words.split_once(THREAD_PANIC) {
        Some((spoken, panic)) => (spoken, Some(panic)),
        None => (reference.words.as_str(), None),
    };
    // The note and the report are written by two threads at once, so the report can stand
    // inside the note and cut it in two. The reference then still holds the whole text of
    // the note, only not in one piece.
    let words_agree = if spoken.is_empty() {
        panic.is_some()
    } else {
        spoken == ours.words || (panic.is_some() && reference.words.contains(NO_TEMP_FOLDER))
    };
    reference.status.signal().is_some()
        && ours.status.code() == Some(2)
        && ours.words.contains(NO_TEMP_FOLDER)
        && words_agree
        && panic.is_none_or(|panic| panic.contains(LOST_MERGE))
        && ours.stdout == reference.stdout
        && ours.written == reference.written
}

/// The acceptance of a missing folder holds only the shape it was written for: both
/// programs wrote those words about that folder, the reference died on a signal, and
/// `ssort` ended with the status 2. Each end that is not that one stays a finding.
#[test]
fn a_missing_folder_is_accepted_only_where_the_reference_dies_after_its_words() {
    let folder = || format!("sort: {NO_TEMP_FOLDER} 'noflow':\n");
    let died = ExitStatus::from_raw(6);
    let failed = ExitStatus::from_raw(2 << 8);
    let ended = |status: ExitStatus, words: &str| Outcome {
        status,
        stdout: Vec::new(),
        words: own_usage(words),
        stderr: words.as_bytes().to_vec(),
        written: vec![("out".to_owned(), Some(Vec::new()))],
        timed_out: false,
    };
    let reference = ended(died, &folder());
    assert!(
        dies_after_the_missing_folder(&reference, &ended(failed, &folder())),
        "both wrote the words about the folder, the reference died on a signal and \
         ssort ended with the status 2"
    );
    let lost = "\nthread '<unnamed>' (1) panicked at src/uu/sort/src/chunks.rs:257:31:\n\
                called `Result::unwrap()` on an `Err` value: SendError { .. }\n";
    assert!(
        dies_after_the_missing_folder(
            &ended(died, &format!("{}{lost}", folder())),
            &ended(failed, &folder())
        ),
        "the reference wrote the report of the lost thread after the words about the folder"
    );
    assert!(
        dies_after_the_missing_folder(&ended(died, lost), &ended(failed, &folder())),
        "the reference wrote the report of the lost thread and nothing else"
    );
    let cut = format!(
        "sort{lost}: note: run with `RUST_BACKTRACE=1` environment variable to display a \
         backtrace\n{NO_TEMP_FOLDER} 'noflow':\n"
    );
    assert!(
        dies_after_the_missing_folder(&ended(died, &cut), &ended(failed, &folder())),
        "the reference wrote the report of the lost thread inside the words about the folder"
    );
    assert!(
        !dies_after_the_missing_folder(
            &ended(
                died,
                "\nthread '<unnamed>' (1) panicked at src/main.rs:1:1:\nboom\n"
            ),
            &ended(failed, &folder())
        ),
        "a panic of another kind is not accepted"
    );
    assert!(
        !dies_after_the_missing_folder(&reference, &ended(ExitStatus::from_raw(0), &folder())),
        "ssort that succeeds is not accepted"
    );
    assert!(
        !dies_after_the_missing_folder(
            &reference,
            &ended(failed, "sort: two output files named '-'\n")
        ),
        "ssort that writes another message is not accepted"
    );
    assert!(
        !dies_after_the_missing_folder(&ended(failed, &folder()), &ended(failed, &folder())),
        "a reference that survived its folder is not accepted"
    );
    assert!(
        !dies_after_the_missing_folder(
            &ended(died, "sort: read: Is a directory\n"),
            &ended(died, "sort: read: Is a directory\n"),
        ),
        "a reference that died after another message is not accepted"
    );
}

/// `words_class` compares only whether the standard error holds words, for the orders
/// whose messages depend on the run of the program.
fn words_class(reference: &Outcome, ours: &Outcome) -> Option<Kind> {
    (ours.words.is_empty() != reference.words.is_empty()).then_some(Kind::WordsClass)
}

/// `stands_of_the_input` is the second reading of a result whose lines the order may
/// choose among. A run of `-u` keeps one line of every group the order calls equal,
/// which line being the order's own choice among the lines it calls equal, so where the
/// set of lines the strict comparison asked for does not hold, a result still stands if
/// every line of both is a line the input holds. Without `-u` no line may come and go, and
/// the difference of bytes stays as it was reported.
///
/// A line of a result is read at the newline and at the zero byte, because a run of `-z`
/// ends its records at the zero byte and a run of `--debug` writes its marking lines at
/// the newline, so neither terminator of a command line cuts a result into the lines the
/// input holds. A tab of such a line is compared as the `>` that `--debug` writes for it,
/// the input holding it as a tab.
fn stands_of_the_input(case: &Case, ours: &[u8], theirs: &[u8], terminator: u8) -> Option<Kind> {
    if !asks_unique(&case.args) {
        return Some(Kind::Bytes);
    }
    let input = input_bytes(case, terminator);
    if input.is_empty() || ours.is_empty() != theirs.is_empty() {
        return Some(Kind::Bytes);
    }
    // A line of a `-z` result holds neither the zero byte its record ends at nor the
    // newline that `--debug` writes under a record, so the lines this input can give are
    // its pieces between those two bytes.
    let held = (terminator == b'\0').then(|| {
        lines_of(&input, b'\n')
            .into_iter()
            .flat_map(|piece| lines_of(piece, b'\0'))
            .map(<[u8]>::to_vec)
            .collect::<Vec<_>>()
    });
    // The `>` that stands in the place of a tab is the marking of `--debug` and the answer
    // of no other run, so only a run that asks for those marks may show it.
    let marks = asks_debug(&case.args);
    for result in [ours, theirs] {
        for record in lines_of(result, terminator) {
            for line in lines_of(record, b'\n') {
                if marking_line(line) {
                    continue;
                }
                let stands = match &held {
                    Some(set) => set.iter().any(|keep| as_written(keep, line, marks)),
                    None => holds_written(&input, line, marks),
                };
                if !stands {
                    return Some(Kind::Bytes);
                }
            }
        }
    }
    None
}

/// `as_written` says whether the program wrote `line` where the input holds `held`. A run
/// of `--debug`, which `marks` says for, writes a tab as the `>` that stands in its place,
/// and ends every line it writes, so an empty line of a result came from a terminator and
/// needs no line of the input behind it.
fn as_written(held: &[u8], line: &[u8], marks: bool) -> bool {
    line.is_empty()
        || held.len() == line.len()
            && held
                .iter()
                .zip(line)
                .all(|(keep, &shown)| keep == &shown || (marks && *keep == b'\t' && shown == b'>'))
}

/// `holds_written` says whether the program wrote `line` out of the bytes of `haystack`.
fn holds_written(haystack: &[u8], line: &[u8], marks: bool) -> bool {
    line.is_empty()
        || line.len() <= haystack.len()
            && haystack
                .windows(line.len())
                .any(|part| as_written(part, line, marks))
}

/// `asks_debug` says whether the command line asks for the marking lines of `--debug`.
fn asks_debug(args: &[String]) -> bool {
    args.iter().any(|arg| arg == "--debug")
}

/// `asks_unique` says whether the command line keeps one line of every group of equal
/// keys.
fn asks_unique(args: &[String]) -> bool {
    args.iter()
        .any(|arg| arg == "-u" || arg == "--unique" || arg.starts_with("-u") && arg.len() > 2)
}

/// `check` runs every command line of a test on uutils and on `ssort` and compares the
/// results as the list `note` says for that test.
///
/// Every command line of a test has to give the result of uutils, unless `note` names
/// the test, which then has to hold a command line that still differs.
pub fn check(test: &str, note: Option<&'static str>, cases: &[Case]) {
    let mut differences: Vec<String> = Vec::new();
    assert!(
        !cases.is_empty(),
        "{test}: the test holds no command line, so it checks nothing. A test of uutils is \
         never dropped: keep a command line that runs without the part of the system it cannot \
         find, or say in the report why it cannot run here."
    );
    for case in cases {
        let made = made_files(case);
        let ours = run(case, &ssort(), test, "ours", &made);
        let reference = run(case, &uutils(), test, "reference", &made);
        if !equal(case, &reference, &ours) {
            let report = format!(
                "{test}: {:?}: {}\n  {}\n  {}",
                case.args,
                match case.expect {
                    Expect::Equal => "another result",
                    Expect::Status => "another status",
                    Expect::Grouped => "another set of lines, or equal lines apart",
                    Expect::Loosened => "a line that is not an input line",
                    Expect::Marked => "a line with marking lines the other program does not write",
                    Expect::Members => "a line that is not an input line",
                    Expect::Verdict => "another words on the check of an open order",
                },
                show("uutils", &reference, case.clip),
                show("ssort", &ours, case.clip)
            );
            differences.push(report);
        }
    }
    if let Some(note) = note {
        assert!(
            !differences.is_empty(),
            "{test}: ssort gives the result of uutils for every command line, so take the test \
             off DIFFERS ({note})"
        );
    }
    if let Some(report) = differences.first() {
        assert!(
            note.is_some(),
            "{report}\nTake the difference off `ssort`, and give the test an entry in DIFFERS."
        );
    }
}

/// `made_files` returns the content that uutils writes for the derived input files of
/// the case, or None for a file where uutils did not end well.
fn made_files(case: &Case) -> Vec<(String, Option<Vec<u8>>)> {
    case.derived
        .iter()
        .map(|(name, args, _)| {
            let source = Case::owned(args);
            let made = run(&source, &uutils(), "made", "source", &[]);
            (name.clone(), made.status.success().then_some(made.stdout))
        })
        .collect()
}

/// `fixture` returns the input file `name` of uutils.
pub fn fixture(name: &str) -> Vec<u8> {
    fs::read(Path::new(FIXTURES).join(name))
        .unwrap_or_else(|error| panic!("fixture {name}: {error}"))
}

/// `command` returns a command of `program` for the bespoke tests, with the environment
/// of a comparison.
pub fn command(program: &Program, args: &[&str], folder: &Path) -> Command {
    let mut command = program.command();
    command.args(args).current_dir(folder);
    command
}

/// `folder` returns an empty folder for a bespoke test, removed at its end.
pub fn folder(test: &str, program: &str) -> Folder {
    Folder::new(test, program)
}
