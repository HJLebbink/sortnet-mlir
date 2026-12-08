//! The folder of temporary files that a run has no right to ask for, compared with the
//! `sort` of uutils 0.10.0 at every input size and every `-S`.
//!
//! `-T` of a name that stands for no folder is no business of a run that never writes a
//! temporary file. The reference reads its inputs in buffers that grow, in `read_write_loop`
//! and `read_to_buffer` of `chunks.rs`, twice over, and makes its private folder only when both
//! of those reads have ended with a buffer still full. An input that ends inside them therefore
//! never asks, whatever `-T` names, and an input that needs more than they hold asks at once and
//! ends with the words of the folder that refused one. `spill::reached` of `ssort` plays the
//! same two reads, and `ssort` asks for the folder where they end full, whether or not the runs
//! of its own external sort spill.
//!
//! A case takes one `-S` value and one shape of inputs, asks the reference how big an input
//! has to be before it starts to ask for the folder, and runs both programs at that size, one
//! byte below it and one above, and at the sizes of a grid. The status, the bytes of standard
//! output, the file that `-o` names and the words of standard error are compared. No size of
//! the reference is written down in this file: the bisection asks for it, so the cases follow
//! the reference wherever its buffer rules move.
//!
//! The shapes of `SHAPES` are named files, one file of `STDIN`, `-o`, `-u`, `-c` and `-m`.
//! Their sizes are known before a byte is read, so `spill::reached` answers the folder from
//! those sizes. A pipe gives no size at all, and no option that stands beside a missing
//! folder may change the answer either, so the shapes of `PIPE_SHAPES` add the pipe, `-C`,
//! `-z`, two folders of `-T`, `--random-source` and `--compress-program`. For a pipe, the
//! reader of the first run plays the two reads itself, in `Reads` of `sortnet_extsort`, and
//! asks where they end full.

#![cfg(target_os = "linux")]

use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

#[allow(dead_code, unreachable_pub)]
mod common;

use common::{Program, ssort, uutils, words};

/// The bytes of one line of the input text, which is also the count of bytes a slice of it
/// has to be a multiple of so that every file but the last ends at the end of a line.
const LINE: usize = 20;

/// The most bytes of an input that a case writes. A shape whose threshold the reference does
/// not reach below this size is compared on the grid alone.
const MOST: usize = 4 * 1024 * 1024;

/// The count of bytes the file of `--random-source` holds.
const SOURCE: usize = 4096;

/// The sizes in bytes that every case of every shape and every `-S` is run at. The reads of
/// the reference begin at 8 KiB and grow by 64 KiB, so the sizes around those two numbers are
/// there, and so are the sizes around the least count of line text one run of `ssort` holds.
const GRID: &[usize] = &[
    0, 1, 19, 20, 21, 40, 100, 128, 129, 8191, 8192, 8193, 65_535, 65_536, 65_537, 131_072,
];

/// The bytes that `-S` names, in the words `-S` takes them. `None` names no size and leaves
/// the run to the size of the inputs and the memory of the machine. A percent and a size of no
/// byte at all belong here too, because both give a buffer whose bytes neither program writes
/// down. A value that no size reads is left out: its words come from the option parser of each
/// program, and `operands.rs` compares those.
const BUFFERS: &[Option<&str>] = &[
    None,
    Some("0"),
    Some("1"),
    Some("32"),
    Some("512"),
    Some("1K"),
    Some("4K"),
    Some("8191b"),
    Some("8192b"),
    Some("8193b"),
    Some("16K"),
    Some("64K"),
    Some("128K"),
    Some("1M"),
    Some("50%"),
];

/// The count of command lines one run compares, counting both programs of one case.
const WORKERS: usize = 6;

/// The differences one run prints before it only counts the rest.
const MAX_PRINT: usize = 24;

/// The bytes of the name that `-T` gives, which no case makes into a folder.
const MISSING: &str = "noflow";

/// The file that `-o` names.
const OUT: &str = "out.txt";

/// One command line of the sweep: how many inputs it reads, where they stand, and what the
/// run does besides sorting.
#[derive(Clone, Copy)]
struct Shape {
    /// The shape, as a report names it.
    name: &'static str,
    /// The count of input files the case writes.
    inputs: usize,
    /// Whether the first input stands on the standard input of the run instead of being named.
    stdin: bool,
    /// Whether that standard input is a pipe rather than a file. No read of a pipe ends before
    /// the byte that ends the input, and no size of it is known before it is read.
    pipe: bool,
    /// The options between `-T` and the input names.
    extra: &'static [&'static str],
    /// Whether the result goes to the file that `-o` names.
    to_file: bool,
    /// Whether the inputs are taken from the text that already follows itself, which is what
    /// the files of `-m` have to be.
    ordered: bool,
    /// Whether the order of the result is the program's own, which leaves the bytes of standard
    /// output to be compared as the lines they hold rather than as the bytes they are.
    own_order: bool,
}

/// The command lines of the sweep: the count of inputs, the standard input, `-o`, `-u`, `-c`
/// and `-m`.
const SHAPES: &[Shape] = &[
    Shape {
        name: "one file to -o",
        inputs: 1,
        stdin: false,
        pipe: false,
        extra: &[],
        to_file: true,
        ordered: false,
        own_order: false,
    },
    Shape {
        name: "one file to standard output",
        inputs: 1,
        stdin: false,
        pipe: false,
        extra: &[],
        to_file: false,
        ordered: false,
        own_order: false,
    },
    Shape {
        name: "two files to -o",
        inputs: 2,
        stdin: false,
        pipe: false,
        extra: &[],
        to_file: true,
        ordered: false,
        own_order: false,
    },
    Shape {
        name: "three files to -o",
        inputs: 3,
        stdin: false,
        pipe: false,
        extra: &[],
        to_file: true,
        ordered: false,
        own_order: false,
    },
    Shape {
        name: "standard input to -o",
        inputs: 1,
        stdin: true,
        pipe: false,
        extra: &[],
        to_file: true,
        ordered: false,
        own_order: false,
    },
    Shape {
        name: "unique of one file",
        inputs: 1,
        stdin: false,
        pipe: false,
        extra: &["-u"],
        to_file: true,
        ordered: false,
        own_order: false,
    },
    Shape {
        name: "check of one file",
        inputs: 1,
        stdin: false,
        pipe: false,
        extra: &["-c"],
        to_file: false,
        ordered: false,
        own_order: false,
    },
    Shape {
        name: "merge of two files",
        inputs: 2,
        stdin: false,
        pipe: false,
        extra: &["-m"],
        to_file: false,
        ordered: true,
        own_order: false,
    },
];

/// The bytes that `-S` names for the shapes of a pipe, in the words `-S` takes them. A pipe
/// gives the reads of the reference no size to weigh, so the sweep of one asks about every
/// buffer whose bytes come near the reads themselves: below the 8 KiB a read starts at, between
/// there and the 64 KiB a look grows it by, and past both.
const PIPE_BUFFERS: &[Option<&str>] = &[
    None,
    Some("2"),
    Some("8"),
    Some("9"),
    Some("12"),
    Some("256"),
    Some("512"),
    Some("32K"),
    Some("64K"),
    Some("1M"),
];

/// The command lines that stand beside a missing folder, for a pipe and for a file: the pipe,
/// `-C`, `-z`, two folders of `-T`, `--random-source` of `-R`, and `--compress-program`.
///
/// Both folders of `-T` name the same name that is no folder. Two names that are both missing
/// are a difference of their own, and not this sweep's question: the reference words its
/// refusal of the last folder `-T` gave and `ssort` that of the first, so such a shape would
/// compare a choice about naming rather than the moment of the ask.
const PIPE_SHAPES: &[Shape] = &[
    Shape {
        name: "pipe to standard output",
        inputs: 1,
        stdin: true,
        pipe: true,
        extra: &[],
        to_file: false,
        ordered: false,
        own_order: false,
    },
    Shape {
        name: "pipe to -o",
        inputs: 1,
        stdin: true,
        pipe: true,
        extra: &[],
        to_file: true,
        ordered: false,
        own_order: false,
    },
    Shape {
        name: "check of a pipe",
        inputs: 1,
        stdin: true,
        pipe: true,
        extra: &["-C"],
        to_file: false,
        ordered: false,
        own_order: false,
    },
    Shape {
        name: "check of a file",
        inputs: 1,
        stdin: false,
        pipe: false,
        extra: &["-C"],
        to_file: false,
        ordered: false,
        own_order: false,
    },
    Shape {
        name: "zero terminated pipe",
        inputs: 1,
        stdin: true,
        pipe: true,
        extra: &["-z"],
        to_file: false,
        ordered: false,
        own_order: false,
    },
    Shape {
        name: "zero terminated file",
        inputs: 1,
        stdin: false,
        pipe: false,
        extra: &["-z"],
        to_file: false,
        ordered: false,
        own_order: false,
    },
    Shape {
        name: "two folders of -T for a pipe",
        inputs: 1,
        stdin: true,
        pipe: true,
        extra: &["-T", MISSING],
        to_file: true,
        ordered: false,
        own_order: false,
    },
    Shape {
        name: "two folders of -T for a file",
        inputs: 1,
        stdin: false,
        pipe: false,
        extra: &["-T", MISSING],
        to_file: true,
        ordered: false,
        own_order: false,
    },
    Shape {
        name: "random order of a pipe",
        inputs: 1,
        stdin: true,
        pipe: true,
        extra: &["-R", "--random-source=rs.txt"],
        to_file: false,
        ordered: false,
        own_order: true,
    },
    Shape {
        name: "random order of a file",
        inputs: 1,
        stdin: false,
        pipe: false,
        extra: &["-R", "--random-source=rs.txt"],
        to_file: false,
        ordered: false,
        own_order: true,
    },
    Shape {
        name: "compressed pipe",
        inputs: 1,
        stdin: true,
        pipe: true,
        extra: &["--compress-program=gzip"],
        to_file: true,
        ordered: false,
        own_order: false,
    },
    Shape {
        name: "compressed file",
        inputs: 1,
        stdin: false,
        pipe: false,
        extra: &["--compress-program=gzip"],
        to_file: true,
        ordered: false,
        own_order: false,
    },
];

/// What one program answered for one case.
struct Answer {
    /// The status the program ended with.
    status: Option<i32>,
    /// The bytes it wrote on standard output.
    stdout: Vec<u8>,
    /// The bytes of the file that `-o` names, or None when it wrote no such file.
    written: Option<Vec<u8>>,
    /// The words it wrote on standard error, with every program name written as `sort`.
    said: String,
}

impl Answer {
    /// `asks` says whether the answer is that of a run that wanted the folder which is not
    /// there.
    fn asks(&self) -> bool {
        self.status == Some(2) && self.said.contains("temporary file")
    }
}

/// One case of the sweep.
#[derive(Clone, Copy)]
struct Case {
    /// The command line the two programs run.
    shape: Shape,
    /// The bytes that `-S` names, or None.
    buffer: Option<&'static str>,
}

impl Case {
    /// `named` returns the case for a report.
    fn named(&self) -> String {
        format!(
            "{} with -S {}",
            self.shape.name,
            self.buffer.unwrap_or("nothing")
        )
    }

    /// `terminator` returns the byte that ends a line of the shape.
    fn terminator(&self) -> u8 {
        u8::from(!self.shape.extra.contains(&"-z")) * b'\n'
    }
}

/// `expect` returns what a run of `program` on `arguments` answered, or gives up with the
/// failure that stopped the run before it answered.
fn expect<T>(program: &Program, arguments: &[String], outcome: io::Result<T>) -> T {
    outcome.unwrap_or_else(|error| panic!("{program} {arguments:?}: {error}"))
}

/// The folder of one run, removed at its end.
struct Scratch(PathBuf);

static COUNTER: AtomicUsize = AtomicUsize::new(0);

impl Scratch {
    /// `new` makes an empty folder of its own for one run.
    fn new(tag: &str) -> Scratch {
        let serial = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "ssort-missing-tmp-{}-{tag}-{serial}",
            std::process::id()
        ));
        fs::create_dir_all(&path).unwrap();
        Scratch(path)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

impl Case {
    /// `answer` runs `program` on an input of `size` bytes, in a folder of its own, and
    /// returns what it answered.
    fn answer(&self, program: &Program, size: usize, tag: &str) -> Answer {
        let scratch = Scratch::new(tag);
        let arguments = self.stage(&scratch, size);
        let mut command = program.command();
        command
            .current_dir(&scratch.0)
            .args(&arguments)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let output = if self.shape.pipe {
            // The bytes of a pipe come to the run as it reads them, which is what no file
            // gives: the size of the input is nothing before the read that ends it. A run that
            // has its answer before the last byte leaves the rest of the pipe unwritten, and
            // the write of bytes nobody reads is the failure this expects.
            command.stdin(Stdio::piped());
            let mut child = expect(program, &arguments, command.spawn());
            let bytes = fs::read(scratch.0.join("STDIN")).unwrap();
            let mut sink = child.stdin.take().unwrap();
            let writer = thread::spawn(move || {
                let _ = sink.write_all(&bytes);
            });
            let output = expect(program, &arguments, child.wait_with_output());
            writer.join().unwrap();
            output
        } else {
            let input = if self.shape.stdin {
                Stdio::from(File::open(scratch.0.join("STDIN")).unwrap())
            } else {
                Stdio::null()
            };
            expect(program, &arguments, command.stdin(input).output())
        };
        let status = output.status.code();
        let said = words(&output);
        Answer {
            status,
            stdout: output.stdout,
            written: self
                .shape
                .to_file
                .then(|| read(&scratch.0.join(OUT)))
                .flatten(),
            said,
        }
    }

    /// `stage` writes the inputs of an input of `size` bytes into `scratch` and returns the
    /// arguments that name them.
    fn stage(&self, scratch: &Scratch, size: usize) -> Vec<String> {
        let text = held(self.shape.ordered);
        let zero = self.shape.extra.contains(&"-z");
        let mut arguments = Vec::new();
        if let Some(buffer) = self.buffer {
            arguments.extend(["-S".to_string(), buffer.to_string()]);
        }
        arguments.extend(["-T".to_string(), MISSING.to_string()]);
        arguments.extend(self.shape.extra.iter().map(|arg| (*arg).to_string()));
        if self.shape.to_file {
            arguments.extend(["-o".to_string(), OUT.to_string()]);
        }
        let mut read = 0;
        for (number, share) in shares(size, self.shape.inputs).iter().enumerate() {
            let name = format!("f{}.txt", number + 1);
            let mut bytes = text[read..read + share].to_vec();
            if zero {
                // The lines of `-z` end at the byte both programs look for, which the reads of
                // the reference count differently from a line of a newline text of the same size.
                for byte in &mut bytes {
                    if *byte == b'\n' {
                        *byte = 0;
                    }
                }
            }
            if self.shape.stdin && number == 0 {
                fs::write(scratch.0.join("STDIN"), &bytes).unwrap();
                arguments.push("-".to_string());
            } else {
                fs::write(scratch.0.join(&name), &bytes).unwrap();
                arguments.push(name);
            }
            read += share;
        }
        if self.shape.extra.contains(&"--random-source=rs.txt") {
            // The bytes `-R` shuffles with. Both programs draw on the same file, and the lines
            // of the input all differ, so the order the shuffle starts from changes no output.
            fs::write(scratch.0.join("rs.txt"), &held(false)[..SOURCE]).unwrap();
        }
        arguments
    }

    /// `reaches` says whether an input of `size` bytes makes the reference ask for the folder.
    fn reaches(&self, program: &Program, size: usize) -> bool {
        self.answer(program, size, "probe").asks()
    }

    /// `threshold` returns the least size of an input at which the reference asks for the
    /// folder, or None when it does not ask below [`MOST`]. The answer is doubled up to and
    /// then cut in half, because an input that makes the reference ask makes every bigger one
    /// ask too: the reads only end further behind the end of the input.
    fn threshold(&self, program: &Program) -> Option<usize> {
        let mut high = 1;
        while high < MOST && !self.reaches(program, high) {
            high = (high * 2).min(MOST);
        }
        if !self.reaches(program, high) {
            return None;
        }
        let mut low = high / 2;
        while low + 1 < high {
            let middle = low + (high - low) / 2;
            if self.reaches(program, middle) {
                high = middle;
            } else {
                low = middle;
            }
        }
        Some(high)
    }
}

/// `shares` returns the count of bytes of each of `count` inputs of a total of `size` bytes.
/// Every input but the last ends at the end of a line, so that the slices of the input text
/// stay lines.
fn shares(size: usize, count: usize) -> Vec<usize> {
    let mut held = Vec::with_capacity(count);
    let mut left = size;
    for number in 1..count {
        let share = (size / (number + 1)).min(left) / LINE * LINE;
        held.push(share);
        left -= share;
    }
    held.push(left);
    held
}

/// `held` returns the input text of `MOST` bytes, drawn once: the one of lines that follow
/// themselves, and the one that does not. The bytes are a function of the position of a line,
/// so every case of a run writes the same input whatever the order of the cases.
fn held(ordered: bool) -> &'static [u8] {
    static HELD: [OnceLock<Vec<u8>>; 2] = [OnceLock::new(), OnceLock::new()];
    HELD[usize::from(ordered)].get_or_init(|| {
        let mut text = Vec::with_capacity(MOST + LINE);
        let mut line = 0u64;
        while text.len() < MOST + LINE {
            let number = if ordered {
                line
            } else {
                line.wrapping_mul(2_654_435_761) % 100_000_000_000_000_000
            };
            text.extend_from_slice(format!("{number:019}").as_bytes());
            text.push(b'\n');
            line += 1;
        }
        text
    })
}

/// `lines_of` returns the lines of `bytes`, in their own order, which is how the bytes of a
/// program whose order is its own are compared.
fn lines_of(bytes: &[u8], terminator: u8) -> Vec<&[u8]> {
    let mut lines = bytes
        .split_inclusive(move |byte| *byte == terminator)
        .collect::<Vec<_>>();
    lines.sort_unstable();
    lines
}

/// `read` returns the bytes of `path`, or None when it is not there.
fn read(path: &Path) -> Option<Vec<u8>> {
    let mut file = File::open(path).ok()?;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes).ok()?;
    Some(bytes)
}

impl Case {
    /// `differences` returns the ways in which the answer of `ssort` differs from that of the
    /// reference for an input of `size` bytes.
    fn differences(&self, size: usize, reference: &Answer, ours: &Answer) -> Vec<String> {
        let mut held = Vec::new();
        if reference.status != ours.status {
            held.push(format!(
                "status {} instead of {}",
                shown(ours.status),
                shown(reference.status)
            ));
        }
        if ours.stdout != reference.stdout {
            if self.shape.own_order {
                // `-R` takes its order from a hash of its own, so which line stands where is
                // the program's own business. What both programs owe is the same lines.
                if lines_of(&ours.stdout, self.terminator())
                    != lines_of(&reference.stdout, self.terminator())
                {
                    held.push("the lines of standard output differ".to_string());
                }
            } else {
                held.push(format!(
                    "standard output of {} bytes instead of {}",
                    ours.stdout.len(),
                    reference.stdout.len()
                ));
            }
        }
        if ours.written != reference.written {
            held.push(format!(
                "the file of -o holding {} instead of {}",
                count(ours.written.as_deref()),
                count(reference.written.as_deref())
            ));
        }
        if said(ours) != said(reference) {
            held.push(format!(
                "words {:?} instead of {:?}",
                clipped(&said(ours)),
                clipped(&said(reference))
            ));
        }
        if !held.is_empty() {
            held.push(format!(
                "({} bytes, reference asked: {})",
                size,
                reference.asks()
            ));
        }
        held
    }

    /// `compares` runs the case at `size` on both programs and returns the differences.
    fn compares(&self, size: usize) -> Vec<String> {
        let (reference, ours) = (
            self.answer(&uutils(), size, "reference"),
            self.answer(&ssort(), size, "ours"),
        );
        self.differences(size, &reference, &ours)
            .into_iter()
            .map(|difference| format!("{}: {difference}", self.named()))
            .collect()
    }

    /// `sweeps` compares the case on the grid and, where the reference has one, around the
    /// size at which it starts to ask for the folder.
    fn sweeps(&self) -> Vec<String> {
        let mut held = Vec::new();
        for size in GRID {
            held.extend(self.compares(*size));
        }
        if let Some(edge) = self.threshold(&uutils()) {
            for size in [edge - 1, edge, edge + 1] {
                held.extend(self.compares(size));
            }
        }
        held
    }
}

/// `said` returns the words of an answer as the sweep compares them. The text of a
/// `disorder:` line is left out: the reference writes only the bytes of such a line that its
/// read reached, where the input ends in the middle of the line, which is a difference of the
/// words of `-c` and not of the folder that is not there. The name of the file and the number
/// of the line that the message names are compared.
fn said(answer: &Answer) -> String {
    answer
        .said
        .lines()
        .map(|line| match line.find("disorder:") {
            Some(end) => &line[..end + "disorder:".len()],
            None => line,
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// `shown` returns a status for a report.
fn shown(status: Option<i32>) -> String {
    status.map_or_else(|| "killed".to_string(), |code| code.to_string())
}

/// `count` returns the bytes a file holds for a report, naming the file that holds none.
fn count(bytes: Option<&[u8]>) -> String {
    bytes.map_or_else(
        || "nothing".to_string(),
        |bytes| format!("{} bytes", bytes.len()),
    )
}

/// `clipped` returns the first bytes of a message, which is all a report needs of a text that
/// runs to the end of the input.
fn clipped(text: &str) -> String {
    const KEEP: usize = 90;
    if text.len() <= KEEP {
        return text.to_string();
    }
    format!("{}[{} bytes left out]", &text[..KEEP], text.len() - KEEP)
}

/// `sweep` runs every case of every shape and every `-S`, prints what differs, and asks that
/// no difference stands.
fn sweep(test: &str) {
    sweep_from(test, SHAPES, BUFFERS);
}

/// `sweep_from` runs one case per shape and per `-S` of the lists it is given, prints what
/// differs, and asks that no difference stands.
fn sweep_from(test: &str, shapes: &[Shape], buffers: &'static [Option<&'static str>]) {
    let cases: Vec<Case> = shapes
        .iter()
        .flat_map(|shape| {
            buffers.iter().map(move |buffer| Case {
                shape: *shape,
                buffer: *buffer,
            })
        })
        .collect();
    let chunk = cases.len().div_ceil(WORKERS);
    let parts: Vec<Vec<String>> = thread::scope(|scope| {
        let joins: Vec<_> = (0..WORKERS)
            .map(|worker| {
                let from = (worker * chunk).min(cases.len());
                let to = (from + chunk).min(cases.len());
                let part: Vec<Case> = cases[from..to].to_vec();
                scope.spawn(move || {
                    part.iter()
                        .flat_map(|case| {
                            println!("{test}: {}", case.named());
                            case.sweeps()
                        })
                        .collect()
                })
            })
            .collect();
        joins.into_iter().map(|join| join.join().unwrap()).collect()
    });
    let held: Vec<String> = parts.concat();
    println!(
        "{test}: {} cases of {} shapes and {} values of -S, on the grid {:?} and around the \
         size at which the reference starts to ask",
        cases.len(),
        shapes.len(),
        buffers.len(),
        GRID
    );
    for difference in held.iter().take(MAX_PRINT) {
        println!("{test}: {difference}");
    }
    assert!(
        held.is_empty(),
        "{test}: {} cases answer the folder of `-T` another way, the first {} above",
        held.len(),
        held.len().min(MAX_PRINT)
    );
}

/// A run of the command the report of the missing folder was written for.
#[test]
fn the_reported_command_answers_the_missing_folder_like_the_reference() {
    let case = Case {
        shape: SHAPES[0],
        buffer: Some("64K"),
    };
    let held = case.compares(117_775);
    assert!(held.is_empty(), "{held:?}");
}

/// A run answers the folder that is not there exactly as the reference does, whatever the size
/// of the input and the size `-S` names, for one, two and three input files, for the standard
/// input, and for `-o`, `-u`, `-c` and `-m`.
#[test]
fn a_missing_temporary_folder_is_answered_like_the_reference_at_every_size_and_buffer() {
    sweep("missing_tmp");
}

/// A run of a pipe answers the folder that is not there exactly as the reference does, whatever
/// the size of the pipe and the size `-S` names, and whatever option stands in the same command
/// as the missing folder: `-C`, `-z`, two `-T` folders, `--random-source` of `-R`, and
/// `--compress-program`. A pipe is the input that gives the reads of the reference no size to
/// weigh, so the run of its first read plays those reads itself and asks where they end full.
#[test]
fn a_pipe_and_the_options_beside_a_missing_folder_answer_like_the_reference() {
    sweep_from("pipe", PIPE_SHAPES, PIPE_BUFFERS);
}

/// The command whose row the difference table of the README held: a pipe of a little over the
/// bytes `-S` names, read with a `-T` folder that is not there. Neither program asks for the
/// folder, because the two reads of the reference end inside the first run.
#[test]
fn the_reported_pipe_command_answers_the_missing_folder_like_the_reference() {
    let case = Case {
        shape: PIPE_SHAPES[0],
        buffer: Some("64K"),
    };
    let held = case.compares(70_000);
    assert!(held.is_empty(), "{held:?}");
}
