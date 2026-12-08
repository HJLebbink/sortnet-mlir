//! The merge and the external sort of this library write the bytes that the `sort` of
//! uutils writes (design decision D30). Every run has the C locale, so the byte order is
//! the only order in play, and the caller's `compare` and `equal` are that order and the
//! equality of two lines. The tests need uutils on a Linux system and take no other
//! `sort` in its place.

#![cfg(target_os = "linux")]

use std::cmp::Ordering;
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;

use sortnet_extsort::{Batch, Budget, Format, Input, Output, Scratch};
use sortnet_testkit::Rng;

#[allow(dead_code, unreachable_pub)]
mod common;

use common::{joined, same};

/// `uutils` returns the `sort` of uutils of the machine: the first of the three names
/// whose `--version` says uutils coreutils.
fn uutils() -> &'static Path {
    static CHOICE: OnceLock<Option<PathBuf>> = OnceLock::new();
    CHOICE
        .get_or_init(|| {
            ["sort", "uu-sort", "uusort"]
                .into_iter()
                .find(|name| {
                    Command::new(name)
                        .arg("--version")
                        .output()
                        .is_ok_and(|started| {
                            String::from_utf8_lossy(&started.stdout).contains("uutils coreutils")
                        })
                })
                .map(PathBuf::from)
        })
        .as_deref()
        .expect("these tests need the sort of uutils")
}

/// The order and the line ending one comparison runs.
#[derive(Clone, Copy, Debug)]
struct Case {
    /// The byte between two lines.
    terminator: u8,
    /// Whether only the first of equal lines is kept.
    unique: bool,
    /// Whether the order is turned around.
    reverse: bool,
    /// Whether the sort may move equal lines, which for a whole-line byte order changes
    /// nothing that the written bytes can show.
    stable: bool,
}

impl Case {
    /// The plain byte order over newline separated lines.
    const BYTE: Case = Case {
        terminator: b'\n',
        unique: false,
        reverse: false,
        stable: false,
    };

    /// `flags` returns the options uutils reads for this case.
    fn flags(&self) -> Vec<OsString> {
        let mut flags = Vec::new();
        if self.terminator == 0 {
            flags.push(OsString::from("-z"));
        }
        if self.unique {
            flags.push(OsString::from("-u"));
        }
        if self.reverse {
            flags.push(OsString::from("-r"));
        }
        if self.stable {
            flags.push(OsString::from("-s"));
        }
        flags
    }

    /// `format` returns what the library reads for this case.
    fn format(&self) -> Format {
        Format {
            terminator: self.terminator,
            unique: self.unique,
        }
    }

    /// `compare` returns the caller's order: the byte order, turned around for `-r`.
    fn compare(&self) -> impl FnMut(&[u8], &[u8]) -> Ordering + Clone {
        let reverse = self.reverse;
        move |left, right| {
            let order = left.cmp(right);
            if reverse { order.reverse() } else { order }
        }
    }
}

/// The files of one comparison: the inputs in a folder of their own, and the folder the
/// library is told to put its temporary files in.
struct Folder {
    path: PathBuf,
    temporary: PathBuf,
}

impl Folder {
    fn new(name: &str) -> Folder {
        let path = std::env::temp_dir().join(format!(
            "sortnet-extsort-{name}-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = fs::remove_dir_all(&path);
        let temporary = path.join("t");
        fs::create_dir_all(&temporary).unwrap();
        Folder { path, temporary }
    }

    /// `write` puts `content` in the file `name` and returns its path.
    fn write(&self, name: &str, content: &[u8]) -> PathBuf {
        let path = self.path.join(name);
        fs::write(&path, content).unwrap();
        path
    }

    /// `inputs` writes `texts` as `f0`, `f1`, ... and returns them as inputs.
    fn inputs(&self, texts: &[Vec<u8>]) -> Vec<Input> {
        texts
            .iter()
            .enumerate()
            .map(|(number, text)| Input::Path(self.write(&format!("f{number}"), text)))
            .collect()
    }

    /// `scratch` names the one folder the library may use for its temporary files.
    fn scratch(&self) -> Scratch {
        Scratch::new(vec![self.temporary.clone()]).expect("one folder is named")
    }

    /// `run` runs uutils on `arguments` in the C locale and returns the bytes it wrote.
    fn run(&self, arguments: &[OsString]) -> Vec<u8> {
        let started = Command::new(uutils())
            .args(arguments)
            .env("LC_ALL", "C")
            .stdin(Stdio::null())
            .output()
            .unwrap();
        assert!(
            started.status.success(),
            "{arguments:?}: {}",
            String::from_utf8_lossy(&started.stderr)
        );
        started.stdout
    }

    /// `says` names the comparison in a failing assertion.
    fn says(&self, arguments: &[OsString], made: &[u8], wanted: &[u8], note: &str) {
        assert!(
            made == wanted,
            "{}: another output for {arguments:?} in {}\n{}\nwanted {} bytes, got {}\n{}",
            note,
            self.path.display(),
            self.path.display(),
            wanted.len(),
            made.len(),
            first_difference(wanted, made),
        );
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// `first_difference` locates the first byte where the two outputs part.
fn first_difference(wanted: &[u8], made: &[u8]) -> String {
    let at = wanted
        .iter()
        .zip(made)
        .position(|(want, got)| want != got)
        .unwrap_or(wanted.len().min(made.len()));
    let window = |bytes: &[u8]| {
        let start = at.saturating_sub(20);
        String::from_utf8_lossy(&bytes[start..bytes.len().min(at + 20)]).into_owned()
    };
    format!(
        "first difference at byte {at}: wanted {:?}, got {:?}",
        window(wanted),
        window(made),
    )
}

/// `assert_no_temporary_file` checks that the merge or the sort took its temporary files
/// away again.
fn assert_no_temporary_file(folder: &Path, note: &str) {
    let left = fs::read_dir(folder)
        .unwrap_or_else(|source| panic!("{note}: cannot read {}: {source}", folder.display()))
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .collect::<Vec<_>>();
    assert!(left.is_empty(), "{note}: left behind {left:?}");
}

/// `merged` merges `texts` with the library and compares the bytes against uutils, which
/// is handed the same files.
fn merged(label: &str, case: Case, batch: Option<usize>, texts: &[Vec<u8>]) {
    let folder = Folder::new(label);
    let inputs = folder.inputs(texts);
    let names: Vec<PathBuf> = (0..texts.len())
        .map(|number| folder.path.join(format!("f{number}")))
        .collect();

    let mut arguments = vec![OsString::from("-m")];
    arguments.extend(case.flags());
    if let Some(count) = batch {
        arguments.push(OsString::from(format!("--batch-size={count}")));
    }
    arguments.extend(names.iter().map(|name| name.as_os_str().to_os_string()));
    let wanted = folder.run(&arguments);

    let made = folder.path.join("out");
    let note = format!("{label} batch {batch:?} {case:?}");
    sortnet_extsort::merge(
        &inputs,
        Output::Path(made.clone()),
        case.format(),
        batch.map_or_else(Batch::default, |count| {
            Batch::new(count).expect("a batch of at least two")
        }),
        &folder.scratch(),
        case.compare(),
        same,
        None,
        None,
    )
    .unwrap_or_else(|source| panic!("{note}: {source}"));

    let written = fs::read(&made).unwrap();
    folder.says(&arguments, &written, &wanted, &note);
    assert_no_temporary_file(&folder.temporary, &note);
}

/// `sorted_by_library` sorts `texts` with the library, whose budget is `budget`, and
/// compares the bytes against uutils, which is handed the same files and a memory budget
/// of its own.
fn sorted_by_library(
    label: &str,
    case: Case,
    budget: usize,
    batch: Option<usize>,
    compressed: bool,
    texts: &[Vec<u8>],
) {
    let folder = Folder::new(label);
    let inputs = folder.inputs(texts);
    let names: Vec<PathBuf> = (0..texts.len())
        .map(|number| folder.path.join(format!("f{number}")))
        .collect();

    let mut arguments = case.flags();
    // Eight kibibytes is the smallest budget uutils accepts, so both sides sort outside
    // their memory on any text that is long enough to ask for it.
    arguments.push(OsString::from("-S"));
    arguments.push(OsString::from("8K"));
    if let Some(count) = batch {
        arguments.push(OsString::from(format!("--batch-size={count}")));
    }
    if compressed {
        arguments.push(OsString::from("--compress-program=gzip"));
    }
    arguments.extend(names.iter().map(|name| name.as_os_str().to_os_string()));
    let wanted = folder.run(&arguments);

    let made = folder.path.join("out");
    let note = format!("{label} budget {budget} batch {batch:?} compressed {compressed} {case:?}");
    let mut scratch = folder.scratch();
    if compressed {
        scratch = scratch.compressing(OsString::from("gzip"));
    }
    sortnet_extsort::sort(
        &inputs,
        Output::Path(made.clone()),
        case.format(),
        Budget::new(budget),
        batch.map_or_else(Batch::default, |count| {
            Batch::new(count).expect("a batch of at least two")
        }),
        &scratch,
        case.compare(),
        same,
        |lines| positions(lines, case.reverse),
        None,
        None,
    )
    .unwrap_or_else(|source| panic!("{note}: {source}"));

    let written = fs::read(&made).unwrap();
    folder.says(&arguments, &written, &wanted, &note);
    assert_no_temporary_file(&folder.temporary, &note);
}

/// `positions` sorts the lines of one run with the string sort of this project, which is
/// what the wiring program hands the external sort. The run sort has to hand back the
/// order the caller's compare calls least, so `-r` turns the permutation around.
fn positions(lines: &[&[u8]], reverse: bool) -> Vec<u64> {
    let mut order = sortnet_strsort::sorted_positions(lines, 2);
    if reverse {
        order.reverse();
    }
    order
}

/// `lines` returns the lines of `text`, split on `terminator`.
fn lines(text: &[u8], terminator: u8) -> Vec<&[u8]> {
    let mut start = 0;
    let mut found = Vec::new();
    for at in 0..text.len() {
        if text[at] == terminator {
            found.push(&text[start..at]);
            start = at + 1;
        }
    }
    if start < text.len() {
        found.push(&text[start..]);
    }
    found
}

/// `drawn` returns `count` lines of up to `length` bytes of `alphabet`, as one text whose
/// lines end in `terminator`.
fn drawn(rng: &mut Rng, count: usize, length: u64, terminator: u8, alphabet: &[u8]) -> Vec<u8> {
    let mut text = Vec::new();
    for _ in 0..count {
        for _ in 0..rng.next_u64() % (length + 1) {
            let draw = rng.next_u64() % alphabet.len() as u64;
            text.push(alphabet[draw as usize]);
        }
        text.push(terminator);
    }
    text
}

/// `sorted_lines` returns `text` with its lines in the byte order.
fn sorted_lines(text: &[u8], terminator: u8) -> Vec<u8> {
    let mut found = lines(text, terminator);
    found.sort_unstable();
    joined(&found, terminator)
}

/// The alphabet of newline separated text: no newline.
const LETTERS: &[u8] = b"ab\x01\x02\xc3\xa9";

/// The alphabet of zero separated text: no zero byte.
const SHAPE: &[u8] = b"ab\n\x01\xc3\xa9";

/// `alphabet` returns the bytes `case` may draw from, which never hold its terminator.
fn alphabet(case: Case) -> &'static [u8] {
    if case.terminator == 0 { SHAPE } else { LETTERS }
}

impl Case {
    /// `name` names the case in a folder name.
    fn name(&self) -> String {
        let mut name = String::from(if self.terminator == 0 { "zero" } else { "byte" });
        if self.unique {
            name.push_str("-unique");
        }
        if self.reverse {
            name.push_str("-reverse");
        }
        if self.stable {
            name.push_str("-stable");
        }
        name
    }
}

/// `cases` returns the flag matrix: the plain order, `unique`, `-r`, `-s`, and the zero
/// terminator, all together where they mean something.
fn cases() -> Vec<Case> {
    let mut all = Vec::new();
    for terminator in [b'\n', 0] {
        for unique in [false, true] {
            for reverse in [false, true] {
                for stable in [false, true] {
                    all.push(Case {
                        terminator,
                        unique,
                        reverse,
                        stable,
                    });
                }
            }
        }
    }
    all
}

/// `merge_of_one_to_forty_files` merges the same inputs over and over, with more of them
/// each time, so that a merge straight to the output and a merge over temporary files are
/// both compared against uutils.
#[test]
fn merge_of_one_to_forty_files() {
    for case in cases() {
        for count in [1usize, 2, 3, 4, 7, 11, 17, 25, 40] {
            let mut rng = Rng::new(0x517e0000 + count as u64 * 977 + u64::from(case.terminator));
            let texts: Vec<Vec<u8>> = (0..count)
                .map(|number| {
                    let text = drawn(&mut rng, 40, 12, case.terminator, alphabet(case));
                    if number % 3 == 0 {
                        // Every third input is in order, the others are not: a merge has
                        // to take the next line where uutils takes it either way.
                        sorted_lines(&text, case.terminator)
                    } else {
                        text
                    }
                })
                .collect();
            let label = format!("merge-{count}-{}", case.name());
            merged(&label, case, None, &texts);
            merged(&format!("{label}-two"), case, Some(2), &texts);
            merged(&format!("{label}-three"), case, Some(3), &texts);
        }
    }
}

/// `merge_holds_to_the_given_batch` checks that a batch smaller than the number of inputs
/// still writes what uutils writes: the middle results of the merge go to temporary files
/// as many times as the batch asks for.
#[test]
fn merge_holds_to_the_given_batch() {
    let case = Case::BYTE;
    let mut rng = Rng::new(0x1234_5678);
    let texts: Vec<Vec<u8>> = (0..30)
        .map(|number| {
            let text = drawn(&mut rng, 60, 20, b'\n', LETTERS);
            if number % 2 == 0 {
                sorted_lines(&text, b'\n')
            } else {
                text
            }
        })
        .collect();
    for batch in [2usize, 3, 5, 8, 13, 29, 30, 31] {
        merged(&format!("batch-{batch}"), case, Some(batch), &texts);
    }
}

/// `merge_of_an_output_that_is_an_input` writes to a file that one of the inputs also
/// names, which is the case uutils copies to a temporary file first.
#[test]
fn merge_of_an_output_that_is_an_input() {
    let case = Case::BYTE;
    let mut rng = Rng::new(0xfeed_c0de);
    let texts: Vec<Vec<u8>> = (0..6)
        .map(|_| sorted_lines(&drawn(&mut rng, 40, 10, b'\n', LETTERS), b'\n'))
        .collect();
    let folder = Folder::new("output-is-input");
    let inputs = folder.inputs(&texts);
    let names: Vec<PathBuf> = (0..texts.len())
        .map(|number| folder.path.join(format!("f{number}")))
        .collect();
    // The output names the third input twice over, so that two inputs read one file the
    // merge writes.
    let made = names[2].clone();

    let mut arguments = vec![OsString::from("-m"), OsString::from("-o")];
    arguments.push(made.clone().into_os_string());
    arguments.extend(names.iter().map(|name| name.as_os_str().to_os_string()));
    // uutils writes the output file, which is one of the inputs too, so the bytes it made
    // are read from there and the inputs are put back for our own turn.
    folder.run(&arguments);
    let wanted = fs::read(&made).unwrap();
    for (number, text) in texts.iter().enumerate() {
        folder.write(&format!("f{number}"), text);
    }

    sortnet_extsort::merge(
        &inputs,
        Output::Path(made.clone()),
        case.format(),
        Batch::new(2).expect("a batch of at least two"),
        &folder.scratch(),
        case.compare(),
        same,
        None,
        None,
    )
    .expect("the merge over its own output works");

    let written = fs::read(&made).unwrap();
    folder.says(&arguments, &written, &wanted, "output that is an input");
    assert_no_temporary_file(&folder.temporary, "output that is an input");
}

/// `merge_whose_inputs_end_without_a_terminator` checks the line that has no terminator
/// behind it, which the merge ends like any other line.
#[test]
fn merge_whose_inputs_end_without_a_terminator() {
    for case in cases() {
        let mut rng = Rng::new(0xbeef_0001 + u64::from(case.terminator));
        let texts: Vec<Vec<u8>> = (0..5)
            .map(|number| {
                let mut text = drawn(&mut rng, 30, 9, case.terminator, alphabet(case));
                if number % 2 == 0 {
                    text = sorted_lines(&text, case.terminator);
                }
                // Cut the text behind its last terminator: the empty last line is gone,
                // and the line before it stands without a terminator.
                match text.iter().rposition(|&byte| byte == case.terminator) {
                    Some(at) => {
                        text.truncate(at);
                    }
                    None => text.push(b'z'),
                }
                text
            })
            .collect();
        merged(
            &format!("no-last-terminator-{}", case.name()),
            case,
            Some(2),
            &texts,
        );
    }
}

/// `merge_of_empty_and_single_line_files` takes in the edge cases: no line at all, one
/// line, empty lines between real ones.
#[test]
fn merge_of_empty_and_single_line_files() {
    for case in cases() {
        let empty: Vec<u8> = Vec::new();
        let one_line = joined::<&[u8]>(&[b"aaa"], case.terminator);
        let empties = joined::<&[u8]>(&[b"", b"", b""], case.terminator);
        let between = joined::<&[u8]>(&[b"", b"a", b"", b"b", b""], case.terminator);
        let texts = vec![
            empty.clone(),
            one_line.clone(),
            empty.clone(),
            empties.clone(),
            between.clone(),
            one_line,
            empties,
            between,
        ];
        merged(&format!("edges-{}", case.name()), case, Some(2), &texts);
        merged(&format!("edges-all-{}", case.name()), case, None, &texts);
    }
}

/// `external_sort_with_a_small_budget` sorts more lines than the budget holds, so that
/// the runs go to temporary files and are merged, with and without the compress program.
#[test]
fn external_sort_with_a_small_budget() {
    for case in cases() {
        let mut rng = Rng::new(0x7ea7_0000 + u64::from(case.terminator));
        let text = drawn(&mut rng, 20_000, 14, case.terminator, alphabet(case));
        for (number, budget) in [8 * 1024usize, 64 * 1024, 256 * 1024]
            .into_iter()
            .enumerate()
        {
            let label = format!("external-{number}-{}-{}", budget, case.name());
            sorted_by_library(
                &label,
                case,
                budget,
                None,
                false,
                std::slice::from_ref(&text),
            );
        }
        // The compress program, with a batch small enough for the runs to be merged in
        // several levels of temporary files.
        sorted_by_library(
            &format!("compressed-{}", case.name()),
            case,
            8 * 1024,
            Some(3),
            true,
            std::slice::from_ref(&text),
        );
        sorted_by_library(
            &format!("compressed-many-{}", case.name()),
            case,
            64 * 1024,
            Some(2),
            true,
            &[text],
        );
    }
}

/// `external_sort_of_several_files` sorts the lines of several inputs together, with a
/// budget that holds far less than all of them.
#[test]
fn external_sort_of_several_files() {
    for case in cases() {
        let mut rng = Rng::new(0xfeed_100d + u64::from(case.terminator));
        let texts: Vec<Vec<u8>> = (0..12)
            .map(|_| drawn(&mut rng, 900, 16, case.terminator, alphabet(case)))
            .collect();
        sorted_by_library(
            &format!("several-{}", case.name()),
            case,
            16 * 1024,
            Some(4),
            false,
            &texts,
        );
        sorted_by_library(
            &format!("several-in-order-{}", case.name()),
            case,
            8 * 1024,
            None,
            false,
            &texts,
        );
    }
}

/// `external_sort_within_one_run` sorts what the budget holds in one go, which is the
/// path that never writes a temporary file.
#[test]
fn external_sort_within_one_run() {
    for case in cases() {
        let mut rng = Rng::new(0x9e37_0000 + u64::from(case.terminator));
        let texts = vec![drawn(&mut rng, 500, 12, case.terminator, alphabet(case))];
        sorted_by_library(
            &format!("one-run-{}", case.name()),
            case,
            4 * 1024 * 1024,
            None,
            false,
            &texts,
        );
    }
}
