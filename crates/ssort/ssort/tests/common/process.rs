//! The reads of `/proc` that say which processes a run left behind. A comparison that
//! starts a program looks at the process table before and after the run and names the
//! processes of the run's own group that are still standing when it ended.

use std::collections::BTreeSet;
use std::fs;
use std::process::{Child, Command, ExitStatus, Stdio};
use std::thread;
use std::time::{Duration, Instant};

/// `processes` returns the process identifiers the system holds right now.
pub fn processes() -> BTreeSet<u32> {
    let Ok(entries) = fs::read_dir("/proc") else {
        return BTreeSet::new();
    };
    entries
        .flatten()
        .filter_map(|entry| {
            entry
                .file_name()
                .to_str()
                .and_then(|name| name.parse::<u32>().ok())
        })
        .collect()
}

/// `strays` returns the processes born during one run that still stand in the process group
/// of the program that ended. A compress program nobody waited for is one of them.
pub fn strays(pid: u32, born_before: &BTreeSet<u32>) -> Vec<String> {
    processes()
        .difference(born_before)
        .filter(|process| process_group(**process) == Some(pid))
        .map(|process| format!("{process} {}", command_line_of(*process)))
        .collect()
}

/// `process_group` returns the process group of `process`, read from its own status line. The
/// third word behind the name is the group.
fn process_group(process: u32) -> Option<u32> {
    let text = fs::read_to_string(format!("/proc/{process}/stat")).ok()?;
    let (_, after) = text.rsplit_once(')')?;
    after
        .split_whitespace()
        .nth(2)
        .and_then(|field| field.parse().ok())
}

/// `command_line_of` returns the words a process was started with, for the report.
fn command_line_of(process: u32) -> String {
    fs::read(format!("/proc/{process}/cmdline"))
        .map(|bytes| {
            String::from_utf8_lossy(&bytes)
                .replace('\0', " ")
                .trim_end()
                .to_string()
        })
        .unwrap_or_default()
}

/// The ways in which the two programs of one command line that may start other programs can
/// differ. A run of these files starts the program in a process group of its own and lets it
/// leave a temporary file and a child process behind, which a comparison of one program alone
/// never asks about.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    /// The two programs ended with another status.
    Status,
    /// The bytes of standard output, or the bytes of a file of the folder, differ.
    Bytes,
    /// One program wrote words where the other wrote none, or one ended well while the other
    /// failed.
    WordsClass,
    /// Both programs failed, each in the words of its own sentence.
    WordsText,
    /// `ssort` did not end within its limit.
    OursHang,
    /// The `sort` of uutils did not end within its limit.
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
    /// not, and neither does a difference the reference alone shows, because the reference is
    /// not ours to change.
    #[must_use]
    pub fn hard(self) -> bool {
        !matches!(
            self,
            Kind::WordsText
                | Kind::ReferenceHang
                | Kind::ReferenceLeavesFile
                | Kind::ReferenceLeavesChild
        )
    }

    /// `name` returns the word a report writes for one kind of difference.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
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
}

/// One difference of one command line of a run that may start other programs.
pub struct Finding {
    /// How the two programs differed.
    pub kind: Kind,
    /// The line the run prints for the difference.
    pub report: String,
}

/// One file of the folder after a run: the relative name, and the bytes of it, or none where
/// the file could not be read.
pub type Seen = (String, Option<Vec<u8>>);

/// The reach of the end that [`wait_within`] gives a program that would not end on its own.
pub enum Reach {
    /// The program alone, which is what a comparison that started one program and reads every
    /// stream of it asks for.
    Program,
    /// The program and every process of its own group, which is what a run that let the program
    /// start a compress program asks for.
    Group,
}

/// The end of one wait of [`wait_within`].
pub struct Ended {
    /// The status the program ended with.
    pub status: ExitStatus,
    /// The wait ended the program, because it would not end within the limit it was given.
    pub hung: bool,
}

/// `wait_within` waits for `child` to end, looking at the program again every `between`, and
/// ends the program per `reach` once `limit` has passed without an end. `what` names the run in
/// the words of a wait that could not be asked at all.
///
/// Every program of a comparison is waited out, because a wedged program would otherwise hold
/// the whole test run: the limit turns a hang into one reported difference of the case that
/// caused it. The limit and the wait between two looks differ per file and stay there.
pub fn wait_within(
    child: &mut Child,
    limit: Duration,
    between: Duration,
    reach: Reach,
    what: &dyn std::fmt::Display,
) -> Ended {
    let started = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                return Ended {
                    status,
                    hung: false,
                };
            }
            Ok(None) => {
                if started.elapsed() >= limit {
                    end(child, reach);
                    let status = child
                        .wait()
                        .unwrap_or_else(|error| panic!("waiting for {what}: {error}"));
                    return Ended { status, hung: true };
                }
                thread::sleep(between);
            }
            Err(error) => panic!("waiting for {what}: {error}"),
        }
    }
}

/// `end` ends `child` per the reach the caller asked for.
fn end(child: &mut Child, reach: Reach) {
    match reach {
        Reach::Program => {
            let _ = child.kill();
        }
        Reach::Group => stop(child.id()),
    }
}

/// `stop` ends a program that took too long, together with every process of its group. The
/// standard error of `kill` is silenced: the program is gone by the time the wait asks again,
/// and the words of `kill` about a process nobody stands behind would bury the report of the
/// run.
pub fn stop(pid: u32) {
    for target in [format!("-{pid}"), pid.to_string()] {
        let _ = Command::new("/bin/kill")
            .args(["-KILL", &target])
            .stderr(Stdio::null())
            .status();
    }
}

/// How the entries a program left in the folder of `-T` are read.
pub enum Leftovers {
    /// Only a list that differs from the list of the other program is a difference, named for
    /// the program that left more.
    Compared,
    /// Any entry of the folder is a difference for the program that left it.
    Each,
}

/// What one program of a pair left behind when it had ended.
pub struct Remains<'a> {
    /// The program was ended because it would not end within its limit.
    pub hung: bool,
    /// The entries the folder of `-T` held after the run.
    pub left: &'a [String],
    /// The processes of the run that were still alive when the run had ended.
    pub children: &'a [String],
}

/// `remains_findings` adds a finding for every program of the pair that did not end, left an
/// entry in the folder of `-T`, or left a child process alive.
///
/// `ask` says how the entries of the folder of `-T` are read: a run whose reference keeps a
/// private folder of its own compares the two lists, so that a leftover of the reference is
/// never laid on `ssort`; a run that asks both programs to leave the folder empty names each
/// program that left one. `note` words the finding, because the report of a finding names the
/// command line and the shape of the case, which no other file knows.
pub fn remains_findings(
    ours: &Remains<'_>,
    reference: &Remains<'_>,
    ask: Leftovers,
    mut note: impl FnMut(Kind, &str),
) {
    if ours.hung {
        note(Kind::OursHang, "ssort did not end");
    }
    if reference.hung {
        note(Kind::ReferenceHang, "the reference did not end");
    }
    match ask {
        Leftovers::Compared => {
            if ours.left != reference.left {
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
                );
            }
        }
        Leftovers::Each => {
            if !ours.left.is_empty() {
                note(
                    Kind::OursLeavesFile,
                    "ssort left a file in the folder of -T",
                );
            }
            if !reference.left.is_empty() {
                note(
                    Kind::ReferenceLeavesFile,
                    "the reference left a file in the folder of -T",
                );
            }
        }
    }
    if !ours.children.is_empty() {
        note(Kind::OursLeavesChild, "ssort left a child process alive");
    }
    if !reference.children.is_empty() {
        note(
            Kind::ReferenceLeavesChild,
            "the reference left a child process alive",
        );
    }
}
