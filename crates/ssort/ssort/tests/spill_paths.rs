//! The paths that spill: `--compress-program`, `--batch-size` and many temporary runs.
//!
//! A run that holds more than one run of `-S` writes its runs to a folder and merges them in
//! batches of `--batch-size`, optionally through a `--compress-program`. Those paths are slow
//! to reach and rarely drawn. This file draws them and compares `ssort` with the `sort` of
//! uutils 0.10.0, the one reference of the project (design decision D30).
//!
//! Every command line runs in a folder of its own, with a cleared environment, and each
//! program is asked for four things: the status, the bytes of standard output and of every
//! file of the folder, the words of standard error, and the state of the folder of `-T` and
//! of the child processes. The reference leaves no file in the folder it was given for `-T`,
//! and no process of its own still running, so `ssort` has to leave none either. A lost line,
//! a hang, a leftover file, a leftover child or a wrong order is a finding.
//!
//! The words of two failures need not agree. A program that ends badly is named by the
//! sentence of the program that ran it, and how often a compress program was started is no
//! business of the reference. Such a difference counts as soft.
//!
//! Every choice comes from `Rng` of `sortnet-testkit`, the one seeded generator of the
//! project (`docs/design-rules.md` rule 12). The case of index `i` is a pure function of the
//! seed and `i`, so a reported case repeats whatever else the run holds.

#![cfg(target_os = "linux")]

use std::collections::BTreeMap;
use std::fs;
use std::io::Read;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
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

/// The seed the drawn command lines come from. A case mixes it with its own index.
const SEED: u64 = 0x5370_696C_6C7C_434F;

/// The count of command lines the ignored run draws.
const DRAWN: usize = 3_000;

/// The most time one program may take. A run that needs longer is reported as hung, so that
/// a wedged program ends the comparison instead of standing between its reports.
const RUN_TIMEOUT: Duration = Duration::from_secs(60);

/// The count of workers the wide run spreads its command lines over.
const WORKERS: usize = 8;

/// The count of workers the default run uses. The command lines are independent, and each
/// spends its time inside a program of its own.
const QUICK_WORKERS: usize = 6;

/// The reports one run prints for the hard kinds, while it counts all of them.
const MAX_PRINT: usize = 150;

/// The soft reports one run prints, while it counts all of them.
const MAX_SOFT_PRINT: usize = 20;

/// The most bytes one drawn input holds. A relation between the count of runs and the batch
/// that would ask for more bytes than this stands at the count of runs this does give.
const MOST_INPUT_BYTES: usize = 3 * 1024 * 1024;

/// The bytes one run holds at its least. The reference cuts a run below this and `ssort`
/// never does, so every `-S` of the draw stands at or above it and both programs cut their
/// runs at one byte of the input.
const LEAST_BUFFER_BYTES: usize = 64 * 1024;

/// The bytes of the longest line the draw ever writes into an input, which is more than the
/// smallest buffer a run holds.
const LONG_LINE_BYTES: usize = 300 * 1024;

/// The locale of every run of the default test: the byte order, which no collation changes.
const LOCALE_C: &str = "C";

/// The collation the wide run adds to the byte order, where the system holds it.
const LOCALE_UTF8: &str = "en_US.UTF-8";

/// The folder name of `-T` that every run is given, and that has to stand empty afterwards.
const TEMP_FOLDER: &str = "fz-tmp";

/// The line that the compress program of `fz-writes-more` adds to every file it reads back.
const EXTRA_LINE: &str = "EXTRA\n";

/// The mix of an index into the seed, so that two cases of one seed never draw alike.
const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;

/// How the two results of a command line are compared.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Expect {
    /// The status, the bytes of standard output, the files of the folder and the class of the
    /// message on standard error all have to agree.
    Equal,
    /// As [`Expect::Equal`], save that a line of the output that the compress program wrote
    /// itself is set aside first. How often such a program was started is its own business,
    /// so the count of the lines it adds is nothing the reference has to match.
    IgnoringOwnLines,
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
    /// Both programs failed, each in its own words.
    WordsText,
    /// `ssort` did not end within [`RUN_TIMEOUT`].
    OursHang,
    /// The `sort` of uutils did not end within [`RUN_TIMEOUT`].
    ReferenceHang,
    /// `ssort` left a file in the folder of `-T`.
    OursLeavesFile,
    /// The `sort` of uutils left a file in the folder of `-T`.
    ReferenceLeavesFile,
    /// `ssort` left a child process alive.
    OursLeavesChild,
    /// The `sort` of uutils left a child process alive.
    ReferenceLeavesChild,
}

impl Kind {
    /// `hard` says that `ssort` has to answer for the difference. The words of two failures
    /// do not, and neither does a difference the reference alone shows, because the reference
    /// is not ours to change.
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

/// A compress program of the draw.
struct Compress {
    /// The name the command line gives, or the empty word for no `--compress-program` at all.
    name: &'static str,
    /// The file to write into the folder for it: the name, the body and the access bits.
    /// None stands for a program the system holds.
    file: Option<(&'static str, &'static str, u32)>,
    /// How the two results are compared on this program.
    expect: Expect,
}

/// The compress programs of the draw: a real compressor, a program that copies, one that
/// takes bytes and gives none back, one that refuses, a name that is not there, a file that
/// cannot be run, a reader that stops after a few bytes, and a writer that adds a line.
const COMPRESSORS: &[Compress] = &[
    Compress {
        name: "gzip",
        file: None,
        expect: Expect::Equal,
    },
    Compress {
        name: "zstd",
        file: None,
        expect: Expect::Equal,
    },
    Compress {
        name: "cat",
        file: None,
        expect: Expect::Equal,
    },
    Compress {
        name: "true",
        file: None,
        expect: Expect::Equal,
    },
    Compress {
        name: "false",
        file: None,
        expect: Expect::Equal,
    },
    Compress {
        name: "fz-absent",
        file: None,
        expect: Expect::Equal,
    },
    Compress {
        name: "fz-unrunnable",
        file: Some(("fz-unrunnable", "#!/bin/sh\nexit 0\n", 0o644)),
        expect: Expect::Equal,
    },
    Compress {
        name: "fz-reads-nothing",
        file: Some(("fz-reads-nothing", "#!/bin/sh\nexit 0\n", 0o755)),
        expect: Expect::Equal,
    },
    Compress {
        name: "fz-reads-a-few",
        file: Some((
            "fz-reads-a-few",
            "#!/bin/sh\nhead -c 5 >/dev/null\nexit 0\n",
            0o755,
        )),
        expect: Expect::Equal,
    },
    Compress {
        name: "fz-writes-more",
        file: Some((
            "fz-writes-more",
            "#!/bin/sh\ncat\nprintf 'EXTRA\\n'\n",
            0o755,
        )),
        expect: Expect::IgnoringOwnLines,
    },
    Compress {
        name: "",
        file: None,
        expect: Expect::Equal,
    },
];

/// The status both programs end with for a compress program that ended badly.
const STATUS_FAILURE: i32 = 2;

/// The signal of a write to a pipe nobody reads any more: the one the reference dies on
/// behind a compress program that will not take the bytes of a run.
const SIGPIPE: i32 = 13;

/// The values of `--batch-size` the draw names. The last is larger than any count of file
/// descriptors, so both programs have to hold it down themselves.
const BATCH_SIZES: [&str; 5] = ["2", "3", "4", "16", "100000000"];

/// The values of `-S` the draw names, each of them at or above the least a run holds.
const BUFFERS: [usize; 3] = [LEAST_BUFFER_BYTES, 128 * 1024, 256 * 1024];

/// The count of runs the square of a batch is held to, so that one command line asks for no
/// more bytes than [`MOST_INPUT_BYTES`] gives at the smallest buffer.
const SQUARE_BATCH_CAP: usize = 6;

/// The least count of runs an input is built to give, which is the least that reaches a
/// temporary file in either program.
///
/// An input of one run never leaves the memory of `ssort`, and the reference keeps two chunks
/// of its own there. At the edge of two buffers the two programs can still disagree about the
/// count of runs, because each cuts a run behind the last line it saw rather than at the byte
/// it was asked to, and a compress program that will not then hand out the whole input on one
/// side and nothing on the other. Every input therefore stands at three runs of its buffer at
/// the least, with a quarter of a buffer more, so both programs are in the folder of `-T` on
/// every command line of the draw.
const RUNS_LEAST: usize = 3;

/// The values of `--parallel` the draw names. The empty word leaves the count to the program.
const PARALLELS: [&str; 4] = ["", "1", "2", "8"];

/// The key definitions of the draw. None names an order the design decision D30 leaves open.
const KEYS: [&str; 5] = ["1", "2", "2,2n", "1.2", "1,2"];

/// How many runs the input is built to give, relative to the batch it is merged in.
#[derive(Clone, Copy)]
enum Runs {
    /// One below the batch.
    Below,
    /// The batch itself.
    Equal,
    /// One above the batch.
    Above,
    /// The square of the batch, which needs a second pass of the merge.
    Square,
    /// A count of its own, which is what draws the batches no relation above reaches.
    Some(usize),
}

/// One drawn run: the command line, the files its folder has to hold, and how its result is
/// compared.
#[derive(Clone)]
struct Draw {
    /// The arguments of the run.
    args: Vec<String>,
    /// The files of the folder: the name, the bytes and the access bits.
    files: Vec<(PathBuf, Vec<u8>, u32)>,
    /// The locale of the run, as `LC_ALL` names it.
    locale: &'static str,
    /// How the two results are compared.
    expect: Expect,
    /// The compress program of the run, or the empty word for none.
    compress: &'static str,
    /// What the report says about the shape of the input, so that a finding names its input
    /// without printing three megabytes of it.
    shape: String,
}

impl Draw {
    /// `command_line` returns the arguments of the run for the report.
    fn command_line(&self) -> String {
        self.args
            .iter()
            .map(|arg| format!("{arg:?}"))
            .collect::<Vec<_>>()
            .join(" ")
    }
}

/// `draw` returns the command line of index `index` of `seed`. With `quick` the input is the
/// small one of the default test, so that the run stays short.
fn draw(index: u64, seed: u64, quick: bool) -> Draw {
    let mut rng = Rng::new(seed ^ index.wrapping_mul(GOLDEN));
    let compressor = &COMPRESSORS[below(&mut rng, COMPRESSORS.len())];
    let batch_text = BATCH_SIZES[below(&mut rng, BATCH_SIZES.len())];
    let batch = batch_text
        .parse::<usize>()
        .expect("a batch of the draw is a number");
    let buffer_bytes = if quick {
        LEAST_BUFFER_BYTES
    } else {
        BUFFERS[below(&mut rng, BUFFERS.len())]
    };
    let target = match relation(&mut rng) {
        Runs::Below => batch.saturating_sub(1).max(RUNS_LEAST),
        Runs::Equal => batch,
        Runs::Above => batch + 1,
        Runs::Square => batch.min(SQUARE_BATCH_CAP).pow(2),
        Runs::Some(count) => count,
    };
    let fits = (MOST_INPUT_BYTES / buffer_bytes).max(RUNS_LEAST);
    let runs = if quick {
        target.clamp(RUNS_LEAST, 4)
    } else {
        target.clamp(RUNS_LEAST, fits)
    };

    let numeric = chance(&mut rng, 25);
    let reverse = chance(&mut rng, 25);
    let unique = chance(&mut rng, 25);
    let stable = chance(&mut rng, 20);
    let zero = chance(&mut rng, 20);
    let keys = if numeric || !chance(&mut rng, 30) {
        Vec::new()
    } else {
        let count = 1 + below(&mut rng, 2);
        (0..count)
            .map(|_| KEYS[below(&mut rng, KEYS.len())].to_string())
            .collect()
    };
    let check = if keys.is_empty() && chance(&mut rng, 12) {
        ["-c", "--check=quiet"][below(&mut rng, 2)]
    } else {
        ""
    };
    let merge = check.is_empty() && chance(&mut rng, 15);
    let trimmed = chance(&mut rng, 15);
    let long_line = !merge && chance(&mut rng, 10);
    let empties = chance(&mut rng, 25);

    let mut args: Vec<String> = Vec::new();
    let mut shape: Vec<&str> = Vec::new();
    if numeric {
        args.push("-n".to_string());
        shape.push("numeric");
    }
    if reverse {
        args.push("-r".to_string());
    }
    if unique {
        args.push("-u".to_string());
    }
    if stable {
        args.push("-s".to_string());
    }
    if zero {
        args.push("-z".to_string());
    }
    for key in &keys {
        args.push("-k".to_string());
        args.push(key.clone());
    }
    if !keys.is_empty() {
        shape.push("key");
    }
    if !check.is_empty() {
        args.push(check.to_string());
        shape.push("check");
    }
    if merge {
        args.push("-m".to_string());
        shape.push("merge");
    }
    let parallel = PARALLELS[below(&mut rng, PARALLELS.len())];
    if !parallel.is_empty() {
        args.push("--parallel".to_string());
        args.push(parallel.to_string());
        shape.push("parallel");
    }
    args.push("-S".to_string());
    args.push(format!("{}K", buffer_bytes / 1024));
    args.push("--batch-size".to_string());
    args.push(batch_text.to_string());
    if !compressor.name.is_empty() {
        args.push("--compress-program".to_string());
        args.push(compressor.name.to_string());
    }
    args.push("-T".to_string());
    args.push(TEMP_FOLDER.to_string());

    // The files of the run: `runs` runs of `buffer_bytes` bytes each, over one to three
    // files. A merge takes inputs that already stand in order, because it sorts nothing.
    let terminator = if zero { b'\0' } else { b'\n' };
    let count = if merge {
        2 + below(&mut rng, 2)
    } else {
        1 + below(&mut rng, 3)
    };
    let repeats = unique || chance(&mut rng, 30);
    // The bytes of the input, shared over its files: `runs` runs of the buffer, with a quarter of
    // a buffer more, so the input stands clear above the edge of the run count.
    let total = (runs.max(RUNS_LEAST) * buffer_bytes + buffer_bytes / 4).min(MOST_INPUT_BYTES);
    let mut files: Vec<(PathBuf, Vec<u8>, u32)> = Vec::new();
    for number in 0..count {
        let name = format!("fz-in{number}");
        let bytes = (total / count).max(2 * 1024);
        let mut body = draw_text(&mut rng, bytes, terminator, empties, repeats);
        if long_line && number == 0 {
            body.extend_from_slice(&vec![b'~'; LONG_LINE_BYTES]);
            body.push(terminator);
            shape.push("long line");
        }
        if trimmed && number + 1 == count && !body.is_empty() {
            body.pop();
            shape.push("unterminated");
        }
        args.push(name.clone());
        files.push((PathBuf::from(name), body, 0o644));
    }
    if empties {
        shape.push("empties");
    }
    if merge {
        for (_, body, _) in &mut files {
            sort_lines(body, terminator);
        }
    }
    if let Some(file) = compressor.file {
        files.push((PathBuf::from(file.0), file.1.as_bytes().to_vec(), file.2));
    }
    Draw {
        args,
        files,
        locale: LOCALE_C,
        expect: compressor.expect,
        compress: compressor.name,
        shape: shape.join(" "),
    }
}

/// `fixed` returns the run of a case of the default test: one compress program, one batch, an
/// input of `runs` runs of the smallest buffer, and the orders asked for.
fn fixed(compressor: &Compress, batch: usize, runs: usize, orders: &[&str]) -> Draw {
    let buffer_bytes = LEAST_BUFFER_BYTES;
    let mut args: Vec<String> = Vec::new();
    let mut shape: Vec<&str> = Vec::new();
    for order in orders {
        args.push((*order).to_string());
        shape.push("order");
    }
    let mut rng = Rng::new(
        0x8942_1FAB_1234_5678 ^ ((batch as u64) << 24) ^ ((runs as u64) << 8) ^ orders.len() as u64,
    );
    args.push("-S".to_string());
    args.push(format!("{}K", buffer_bytes / 1024));
    args.push("--batch-size".to_string());
    args.push(batch.to_string());
    if !compressor.name.is_empty() {
        args.push("--compress-program".to_string());
        args.push(compressor.name.to_string());
    }
    args.push("-T".to_string());
    args.push(TEMP_FOLDER.to_string());
    let mut files: Vec<(PathBuf, Vec<u8>, u32)> = Vec::new();
    let name = "fz-in0".to_string();
    let body = draw_text(&mut rng, runs * buffer_bytes, b'\n', true, true);
    args.push(name.clone());
    files.push((PathBuf::from(name), body, 0o644));
    if let Some(file) = compressor.file {
        files.push((PathBuf::from(file.0), file.1.as_bytes().to_vec(), file.2));
    }
    shape.push("runs");
    Draw {
        args,
        files,
        locale: LOCALE_C,
        expect: compressor.expect,
        compress: compressor.name,
        shape: shape.join(" "),
    }
}

/// `relation` returns how many runs the input of a case is built to give.
fn relation(rng: &mut Rng) -> Runs {
    match below(rng, 5) {
        0 => Runs::Below,
        1 => Runs::Equal,
        2 => Runs::Above,
        3 => Runs::Square,
        _ => Runs::Some(2 + below(rng, 12)),
    }
}

/// `draw_text` returns about `bytes` of input lines ended by `terminator`. `empties` writes
/// a tenth of the lines empty, and `repeats` keeps lines of an earlier one, which is what
/// gives `-u` groups to keep one line of.
fn draw_text(rng: &mut Rng, bytes: usize, terminator: u8, empties: bool, repeats: bool) -> Vec<u8> {
    let mut text = Vec::with_capacity(bytes);
    let mut held: Vec<Vec<u8>> = Vec::new();
    let mut index = 0usize;
    while text.len() < bytes {
        let line = if empties && index % 10 == 3 {
            Vec::new()
        } else if repeats && index % 7 == 2 && !held.is_empty() {
            held[index % held.len()].clone()
        } else {
            let value = below(rng, 4096);
            let width = 1 + below(rng, 3);
            let mut line = format!("{value:0>width$}").into_bytes();
            line.push(b' ');
            line.extend_from_slice(&token(rng));
            line
        };
        if index.is_multiple_of(2) && held.len() < 512 {
            held.push(line.clone());
        }
        text.extend_from_slice(&line);
        text.push(terminator);
        index += 1;
    }
    text
}

/// `token` returns a piece of line text out of a small alphabet. The alphabet holds no
/// letter of [`EXTRA_LINE`], so the marker of a compress program never stands in an input.
fn token(rng: &mut Rng) -> Vec<u8> {
    const ALPHABET: &[u8] = b"ab09_";
    let count = 1 + below(rng, 6);
    (0..count)
        .map(|_| ALPHABET[below(rng, ALPHABET.len())])
        .collect()
}

/// What one program did with one command line.
struct Outcome {
    /// The status the program ended with.
    status: ExitStatus,
    /// The bytes the program wrote on standard output.
    stdout: Vec<u8>,
    /// The words the program wrote on standard error, with the program names alike.
    words: String,
    /// Every file of the folder after the run: the relative name and the bytes.
    files: Vec<Seen>,
    /// The entries the folder of `-T` held after the run.
    left: Vec<String>,
    /// The child processes still alive when the program had ended.
    children: Vec<String>,
    /// Whether the program was stopped for taking too long.
    hung: bool,
}

impl Outcome {
    /// `report` returns the result for the report of a finding.
    fn report(&self, program: &str) -> String {
        format!(
            "{program}: status {:?} signal {:?}, stdout {}, stderr {:?}, files {:?}, -T holds \
             {:?}, children {:?}, hung {}",
            self.status.code(),
            self.status.signal(),
            shown(&self.stdout),
            self.words,
            self.files
                .iter()
                .map(|(name, bytes)| (name.clone(), bytes.as_deref().map(shown)))
                .collect::<Vec<_>>(),
            self.left,
            self.children,
            self.hung
        )
    }
}

/// `run` runs `program` on the drawn case in a folder of its own, and returns what it did.
fn run(draw: &Draw, program: &Program, tag: &str) -> Outcome {
    let folder = common::folder(tag, "run");
    stage(draw, &folder);
    let mut command = program.command();
    command
        .args(&draw.args)
        .current_dir(folder.path())
        .env("LC_ALL", draw.locale)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .process_group(0);
    let born = processes();
    let mut child = command
        .spawn()
        .unwrap_or_else(|error| panic!("{program} {}: {error}", draw.command_line()));
    let pid = child.id();
    let out = child
        .stdout
        .take()
        .map(drain)
        .unwrap_or_else(|| thread::spawn(Vec::new));
    let err = child
        .stderr
        .take()
        .map(drain)
        .unwrap_or_else(|| thread::spawn(Vec::new));
    let started = Instant::now();
    let mut hung = false;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {
                if started.elapsed() >= RUN_TIMEOUT {
                    hung = true;
                    stop(pid);
                    break child
                        .wait()
                        .unwrap_or_else(|error| panic!("{program}: {error}"));
                }
                thread::sleep(Duration::from_millis(1));
            }
            Err(error) => panic!("{program}: {error}"),
        }
    };
    let stdout = out.join().unwrap();
    let words = normalize(&err.join().unwrap());
    let (files, left) = snapshot(folder.path());
    let children = strays(pid, &born);
    Outcome {
        status,
        stdout,
        words,
        files,
        left,
        children,
        hung,
    }
}

/// `stage` writes the files of the case into the folder of a run and makes the folder of `-T`.
fn stage(draw: &Draw, folder: &Folder) {
    fs::create_dir_all(folder.path().join(TEMP_FOLDER)).unwrap();
    for (name, bytes, mode) in &draw.files {
        let path = folder.path().join(name);
        fs::write(&path, bytes).unwrap();
        let mut permission = fs::metadata(&path).unwrap().permissions();
        permission.set_mode(*mode);
        fs::set_permissions(&path, permission).unwrap();
    }
}

/// One file of the folder after a run: the relative name, and the bytes of it or none where the
/// file could not be read.
type Seen = (String, Option<Vec<u8>>);

/// `snapshot` returns every file of `folder` after the run, and the entries the folder of
/// `-T` holds. The folder of `-T` stands aside from the files because it is asked about on
/// its own: the reference leaves it empty.
fn snapshot(folder: &Path) -> (Vec<Seen>, Vec<String>) {
    let mut files = Vec::new();
    let mut left = Vec::new();
    walk(folder, Path::new(""), &mut files, &mut left);
    files.sort();
    left.sort();
    (files, left)
}

/// `walk` adds every file under `dir` to `files`, and every entry of the folder of `-T` to
/// `left`.
fn walk(dir: &Path, prefix: &Path, files: &mut Vec<Seen>, left: &mut Vec<String>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let path = entry.path();
        let shown = prefix.join(&name);
        if prefix == Path::new(TEMP_FOLDER) {
            left.push(shown.to_string_lossy().into_owned());
        } else if path.is_dir() {
            walk(&path, &shown, files, left);
        } else if let Ok(bytes) = fs::read(&path) {
            files.push((shown.to_string_lossy().into_owned(), Some(bytes)));
        }
    }
}

/// `drain` returns a thread that reads `pipe` to its end and hands back the bytes.
fn drain<R: Read + Send + 'static>(mut pipe: R) -> thread::JoinHandle<Vec<u8>> {
    thread::spawn(move || {
        let mut bytes = Vec::new();
        let _ = pipe.read_to_end(&mut bytes);
        bytes
    })
}

/// `stop` ends a program that took too long, together with every process of its group.
fn stop(pid: u32) {
    for target in [format!("-{pid}"), pid.to_string()] {
        let _ = Command::new("/bin/kill").args(["-KILL", &target]).status();
    }
}

/// `compare` runs one command line on both programs and returns how they differed, if they
/// did.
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
    // A program that lets no byte of a run past it costs both programs every line of a
    // spilled run. What is left to compare is then the state of the folders and of the
    // children, which the checks below ask for whoever the program is.
    let both_lose_every_line = both_lose_every_line(draw, &reference, &ours);
    if ours.hung {
        note(Kind::OursHang, "ssort did not end", &mut found);
    }
    if reference.hung {
        note(Kind::ReferenceHang, "the reference did not end", &mut found);
    }
    if !ours.left.is_empty() {
        note(
            Kind::OursLeavesFile,
            "ssort left a file in the folder of -T",
            &mut found,
        );
    }
    if !reference.left.is_empty() {
        note(
            Kind::ReferenceLeavesFile,
            "the reference left a file in the folder of -T",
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
    if both_lose_every_line {
        return found;
    }
    if draw.expect == Expect::Equal {
        if ours.stdout != reference.stdout || ours.files != reference.files {
            note(Kind::Bytes, "another bytes", &mut found);
        }
    } else if stripped(&ours.stdout) != stripped(&reference.stdout) {
        note(
            Kind::Bytes,
            "another bytes behind the lines the program wrote itself",
            &mut found,
        );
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

/// `stripped` returns the bytes of a result without the line that the compress program of
/// `fz-writes-more` adds of its own.
fn stripped(bytes: &[u8]) -> Vec<u8> {
    let mut kept = Vec::with_capacity(bytes.len());
    let mut at = 0;
    while at < bytes.len() {
        if bytes[at..].starts_with(EXTRA_LINE.as_bytes()) {
            at += EXTRA_LINE.len();
        } else {
            kept.push(bytes[at]);
            at += 1;
        }
    }
    kept
}

/// The runs the comparison read as two programs that both lost every line of the input.
static BOTH_LOSE_RUNS: AtomicUsize = AtomicUsize::new(0);

/// The compress programs that let no byte of a run past them and end well, or refuse the run
/// outright: the ones [`both_lose_every_line`] is written for.
const CLOSES_THE_PIPE_EARLY: [&str; 4] = ["true", "false", "fz-reads-nothing", "fz-reads-a-few"];

/// `both_lose_every_line` tells whether one command line is of the one shape the file knows,
/// and counts the run when it is.
///
/// A compress program that lets no byte of a run past it costs a spilled run every line it
/// holds: the temporary file stands empty, the merge reads no line back, and the program that
/// started the compress program has nothing left to write. What the two programs then do with
/// that differs on the byte of luck and on their own design: one ends well having written
/// nothing, the other ends on the signal of a closed pipe, and `ssort` names the program that
/// took its bytes and ended badly. Neither answer loses a line the other kept, and both leave
/// the same files, so the difference is the reference's alone: it dies on a signal of the
/// compress program's pipe and leaves its own folder of temporaries standing, because its
/// answer to a signal covers `SIGINT` only.
///
/// The acceptance holds no output byte of either program, no file left by `ssort` in the
/// folder of `-T`, and no child of `ssort`. A reference that dies on the signal can leave a
/// compress program that has not yet ended; the caller still counts that child as a soft
/// difference.
fn both_lose_every_line(draw: &Draw, reference: &Outcome, ours: &Outcome) -> bool {
    let ours_lost_it = ours.stdout.is_empty()
        && ours.left.is_empty()
        && ours.children.is_empty()
        && (ours.status.success()
            || (ours.status.code() == Some(STATUS_FAILURE)
                && ours.words.contains("terminated abnormally")
                && !ours.words.contains("could not run")));
    let reference_lost_it = reference.stdout.is_empty()
        && (reference.status.success()
            || reference.status.signal() == Some(SIGPIPE)
            || (reference.status.code() == Some(STATUS_FAILURE)
                && reference.words.contains("terminated abnormally")));
    let holds = CLOSES_THE_PIPE_EARLY.contains(&draw.compress)
        && ours_lost_it
        && reference_lost_it
        && ours.files == reference.files;
    if holds {
        BOTH_LOSE_RUNS.fetch_add(1, Ordering::Relaxed);
    }
    holds
}

/// The findings of one run of the draw.
#[derive(Default)]
struct Tally {
    hard: usize,
    soft: usize,
    kinds: BTreeMap<&'static str, usize>,
    hard_reports: Vec<String>,
    soft_reports: Vec<String>,
}

/// `compare_drawn` runs every command line of `cases` on both programs in every locale of
/// `locales`, prints what differs, and asks that no hard difference stands.
fn compare_drawn(test: &str, cases: &[Draw], locales: &[&'static str], workers: usize) {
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
    println!(
        "{test}: {} command lines in the locales {locales:?}",
        cases.len()
    );
    for (kind, count) in &tally.kinds {
        println!("{test}: {count} differences of kind {kind}");
    }
    println!(
        "{test}: {} hard and {} soft differences",
        tally.hard, tally.soft
    );
    println!(
        "{test}: {} runs of a compress program that lets no byte past it, where both programs \
         lost every line and only the reference was left standing behind its folder",
        BOTH_LOSE_RUNS.load(Ordering::Relaxed)
    );
    for report in tally.hard_reports.iter().chain(tally.soft_reports.iter()) {
        println!("{report}");
    }
    assert_eq!(
        tally.hard,
        0,
        "{test}: {tally_soft} soft differences are accepted; the {tally_hard} hard ones are \
         printed above",
        tally_hard = tally.hard,
        tally_soft = tally.soft
    );
}

/// `drawn` returns the `cases` command lines of the seeded draw.
fn drawn(cases: usize, quick: bool) -> Vec<Draw> {
    (0..cases)
        .map(|index| draw(index as u64, SEED, quick))
        .collect()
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
    }
}

/// The whole-line orders the default test walks one at a time, with the plain byte order first.
const ORDERS: [&str; 8] = ["", "-n", "-r", "-u", "-s", "-z", "-k2", "-c"];

#[test]
fn the_spill_paths_of_every_compress_program_and_batch_answer_like_uusort() {
    let mut cases: Vec<Draw> = Vec::new();
    for compressor in COMPRESSORS {
        cases.push(fixed(compressor, 3, 3, &[]));
    }
    for order in ORDERS {
        cases.push(fixed(&COMPRESSORS[0], 3, 4, &[order]));
    }
    for batch in [2usize, 3, 4, 16] {
        for runs in [
            batch.saturating_sub(1),
            batch,
            batch + 1,
            batch.min(3).pow(2),
        ] {
            cases.push(fixed(&COMPRESSORS[0], batch, runs.max(RUNS_LEAST), &[]));
        }
    }
    compare_drawn("spill_paths", &cases, &[LOCALE_C], QUICK_WORKERS);
}

/// The marking of `--debug` is the writer of the merge, in the reference and here alike. A sort
/// that spills therefore marks the lines of every pass of the merge of its runs, and the marks
/// of one pass are the lines of the pass after it. Three runs merged in batches of two is the
/// smallest input that asks for a second pass, so it is the smallest that shows the marks of one
/// line standing under the marks of the pass before it.
#[test]
fn a_debug_sort_of_more_runs_than_the_batch_marks_the_lines_of_every_merge_pass() {
    let plain = COMPRESSORS
        .last()
        .expect("the list of compress programs ends with the run that names none");
    let cases = [fixed(plain, 2, RUNS_LEAST, &["--debug"])];
    compare_drawn(
        "spill_paths_merge_marks",
        &cases,
        &[LOCALE_C],
        QUICK_WORKERS,
    );
}

#[test]
#[ignore = "three thousand drawn command lines of compress programs, batches and temporary \
            runs, run with --ignored when a machine may spend the time"]
fn many_drawn_command_lines_of_the_spill_paths_answer_like_uusort_in_the_two_locales() {
    let cases = drawn(DRAWN, false);
    compare_drawn(
        "spill_paths_wide",
        &cases,
        &[LOCALE_C, LOCALE_UTF8],
        WORKERS,
    );
}
