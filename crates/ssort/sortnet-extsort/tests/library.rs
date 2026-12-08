//! The invariants of the merge and the external sort that hold on every system: which
//! line a merge takes next, what `unique` keeps, that a line longer than any buffer is
//! read, and that no temporary file is left behind.
//!
//! The next line of a merge is modelled here by [`next_of`], the same rule uutils follows:
//! of the lines the inputs stand on, the least by the caller's order, and an earlier input
//! wins a compare that says equal. `crates/ssort/sortnet-extsort/tests/uutils.rs` checks that rule
//! against uutils itself.

use std::cmp::Ordering;
use std::error::Error as _;
use std::fs;
#[cfg(target_os = "linux")]
use std::path::Path;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering as Atomic};

use sortnet_extsort::{Batch, Budget, Error, Format, Input, Output, Scratch};
use sortnet_testkit::Rng;

#[allow(dead_code, unreachable_pub)]
mod common;

use common::{joined, same};

/// The count of folders made so far this run, so that two tests never share one.
static FOLDERS: AtomicUsize = AtomicUsize::new(0);

/// A budget that is small enough to make these inputs spill into the temporary files, and
/// the size a run's buffer grows by, so that no test here depends on where a buffer stops.
const SMALL: usize = 64 * 1024;

/// The folders one test uses: the inputs, and the folder named for the temporary files.
struct Folder {
    /// The folder of the inputs and of the output.
    path: PathBuf,
    /// The folder the library is told to write its temporary files to.
    temporary: PathBuf,
}

impl Folder {
    fn new(name: &str) -> Folder {
        let number = FOLDERS.fetch_add(1, Atomic::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "sortnet-extsort-{name}-{}-{number}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
        let temporary = path.join("t");
        fs::create_dir_all(&temporary).unwrap();
        Folder { path, temporary }
    }

    /// `text` writes `content` to `name` and returns the input that names it.
    fn text(&self, name: &str, content: &[u8]) -> Input {
        let path = self.path.join(name);
        fs::write(&path, content).unwrap();
        Input::Path(path)
    }

    /// `texts` writes each item of `groups` as one file whose lines end in `terminator`.
    fn texts(&self, groups: &[Vec<Vec<u8>>], terminator: u8) -> Vec<Input> {
        groups
            .iter()
            .enumerate()
            .map(|(number, lines)| self.text(&format!("f{number}"), &joined(lines, terminator)))
            .collect()
    }

    /// `read` returns the bytes of `name`.
    fn read(&self, name: &str) -> Vec<u8> {
        fs::read(self.path.join(name)).unwrap_or_else(|source| {
            panic!("cannot read {}: {source}", self.path.join(name).display())
        })
    }

    /// `scratch` names the one folder the library may use for temporary files.
    fn scratch(&self) -> Scratch {
        Scratch::new(vec![self.temporary.clone()]).expect("one folder is named")
    }

    /// `left_behind` lists what stands in the folder of the temporary files.
    fn left_behind(&self) -> Vec<PathBuf> {
        fs::read_dir(&self.temporary)
            .map(|entries| {
                entries
                    .filter_map(Result::ok)
                    .map(|entry| entry.path())
                    .collect()
            })
            .unwrap_or_default()
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// `byte_order` compares two lines by their bytes.
fn byte_order(left: &[u8], right: &[u8]) -> Ordering {
    left.cmp(right)
}

/// `turned_around` compares two lines in the other order, which is what `-r` means.
fn turned_around(left: &[u8], right: &[u8]) -> Ordering {
    right.cmp(left)
}

/// `prefix` compares two lines by their first byte alone, so that lines that differ later
/// are equal to the order.
fn prefix(left: &[u8], right: &[u8]) -> Ordering {
    left.first().cmp(&right.first())
}

/// `first` says whether two lines start with the same byte, the equality that fits
/// [`prefix`].
fn first(left: &[u8], right: &[u8]) -> bool {
    left.first() == right.first()
}

/// `next_of` returns, of the lines the cursors stand on, the one to write next: the number
/// of the input it stands on. `cursors` holds how many lines of each input were written
/// already, and `None` says that no input has a line left.
fn next_of<C>(cursors: &[usize], groups: &[Vec<Vec<u8>>], compare: &mut C) -> Option<usize>
where
    C: FnMut(&[u8], &[u8]) -> Ordering,
{
    let mut least: Option<usize> = None;
    for (number, lines) in groups.iter().enumerate() {
        if cursors[number] >= lines.len() {
            continue;
        }
        let winner = match least {
            Some(winner) => winner,
            None => {
                least = Some(number);
                continue;
            }
        };
        // A compare that says equal leaves the earlier input standing, because `Less` is
        // the only answer that moves the winner.
        if compare(&lines[cursors[number]], &groups[winner][cursors[winner]]) == Ordering::Less {
            least = Some(number);
        }
    }
    least
}

/// `merged` is what a merge of `groups` writes: the lines in the order of `compare`, with
/// an earlier input winning an equal compare, and with only the first line of a group of
/// equal lines when `unique` asks. Every written line ends in `terminator`.
fn merged<C, E>(
    groups: &[Vec<Vec<u8>>],
    terminator: u8,
    unique: bool,
    compare: &mut C,
    equal: &mut E,
) -> Vec<u8>
where
    C: FnMut(&[u8], &[u8]) -> Ordering,
    E: FnMut(&[u8], &[u8]) -> bool,
{
    let mut cursors = vec![0usize; groups.len()];
    let mut text = Vec::new();
    let mut previous: Option<&[u8]> = None;
    while let Some(number) = next_of(&cursors, groups, compare) {
        let line = &groups[number][cursors[number]];
        cursors[number] += 1;
        let repeat = unique && previous.is_some_and(|before| equal(before, line));
        // The line that stands here now is what the next line is compared against, whether
        // it was written or not, which is what uutils does.
        previous = Some(line);
        if !repeat {
            text.extend_from_slice(line);
            text.push(terminator);
        }
    }
    text
}

/// `merge_of` merges `groups` with the library and returns what it wrote.
fn merge_of(
    folder: &Folder,
    groups: &[Vec<Vec<u8>>],
    terminator: u8,
    unique: bool,
    batch: Batch,
    compare: impl FnMut(&[u8], &[u8]) -> Ordering,
    equal: impl FnMut(&[u8], &[u8]) -> bool,
) -> Vec<u8> {
    let inputs = folder.texts(groups, terminator);
    sortnet_extsort::merge(
        &inputs,
        Output::Path(folder.path.join("out")),
        Format { terminator, unique },
        batch,
        &folder.scratch(),
        compare,
        equal,
        None,
        None,
    )
    .expect("a merge of written files into a new one works");
    folder.read("out")
}

/// `split` returns the lines of `text`, without their terminator. The last line of a text
/// that has no terminator behind it is a line too.
fn split(text: &[u8], terminator: u8) -> Vec<Vec<u8>> {
    let mut start = 0;
    let mut found = Vec::new();
    for (at, &byte) in text.iter().enumerate() {
        if byte == terminator {
            found.push(text[start..at].to_vec());
            start = at + 1;
        }
    }
    if start < text.len() {
        found.push(text[start..].to_vec());
    }
    found
}

/// `drawn` returns `count` lines of up to `length` bytes of `alphabet`.
fn drawn(rng: &mut Rng, count: usize, length: u64, alphabet: &[u8]) -> Vec<Vec<u8>> {
    (0..count)
        .map(|_| {
            (0..rng.next_u64() % (length + 1))
                .map(|_| alphabet[(rng.next_u64() % alphabet.len() as u64) as usize])
                .collect()
        })
        .collect()
}

/// `bytes` returns the lines of `words` as bytes.
fn bytes(words: &[&str]) -> Vec<Vec<u8>> {
    words.iter().map(|word| word.as_bytes().to_vec()).collect()
}

/// `ordered` returns `lines` in the byte order.
fn ordered(mut lines: Vec<Vec<u8>>) -> Vec<Vec<u8>> {
    lines.sort();
    lines
}

/// The alphabet of these tests: no newline and no zero byte.
const LETTERS: &[u8] = b"ab\x01\x02";

/// `sort_run` sorts the lines of one run with the string sort of this project, which is
/// what the wiring program hands the external sort.
fn sort_run(lines: &[&[u8]]) -> Vec<u64> {
    sortnet_strsort::sorted_positions(lines, 2)
}

/// `external` sorts `texts` with the library, whose budget is `budget`, and returns what
/// it wrote.
fn external(
    folder: &Folder,
    texts: &[Vec<u8>],
    terminator: u8,
    unique: bool,
    budget: usize,
    batch: Batch,
) -> Vec<u8> {
    let inputs: Vec<Input> = texts
        .iter()
        .enumerate()
        .map(|(number, text)| folder.text(&format!("f{number}"), text))
        .collect();
    sortnet_extsort::sort(
        &inputs,
        Output::Path(folder.path.join("out")),
        Format { terminator, unique },
        Budget::new(budget),
        batch,
        &folder.scratch(),
        byte_order,
        same,
        sort_run,
        None,
        None,
    )
    .expect("a sort of written files into a new one works");
    folder.read("out")
}

/// `merge_writes_the_least_line_standing_before_it` checks the rule of the merge on inputs
/// that are not in order, where the next line could come from any input.
#[test]
fn merge_writes_the_least_line_standing_before_it() {
    for count in [1usize, 2, 3, 5, 9, 20] {
        let seed = 0x2f00 + count as u64;
        let mut rng = Rng::new(seed);
        let groups: Vec<Vec<Vec<u8>>> = (0..count)
            .map(|_| drawn(&mut rng, 25, 6, LETTERS))
            .collect();
        let wanted = merged(&groups, b'\n', false, &mut byte_order, &mut same);
        let folder = Folder::new("merge-order");
        let made = merge_of(
            &folder,
            &groups,
            b'\n',
            false,
            Batch::default(),
            byte_order,
            same,
        );
        assert_eq!(made, wanted, "{count} inputs of seed {seed:#x}");
        assert!(
            folder.left_behind().is_empty(),
            "a merge kept its temporary files"
        );
    }
}

/// `merge_takes_an_earlier_input_first` checks the tie that a compare calls equal: the line
/// of the earlier input goes first, which is what makes the merge stable. The order looks
/// at the first byte only, so that lines that differ later are equal to it and their order
/// says which input they came from.
#[test]
fn merge_takes_an_earlier_input_first() {
    let groups = vec![
        bytes(&["a1", "a3", "b1"]),
        bytes(&["a2", "a4", "b0"]),
        bytes(&["a0", "b2"]),
    ];
    let folder = Folder::new("merge-stable");
    let made = merge_of(
        &folder,
        &groups,
        b'\n',
        false,
        Batch::default(),
        prefix,
        first,
    );
    // f0 stands alone in the a group until its two lines are gone, so it goes first; then
    // f1 before f2; the b group likewise in the order of the inputs.
    assert_eq!(
        made,
        joined(
            &bytes(&["a1", "a3", "a2", "a4", "a0", "b1", "b0", "b2"]),
            b'\n'
        )
    );

    // The same inputs in the other order of the inputs give the other order of the lines.
    let folder = Folder::new("merge-stable-two");
    let turned: Vec<Vec<Vec<u8>>> = groups.iter().rev().cloned().collect();
    let made = merge_of(
        &folder,
        &turned,
        b'\n',
        false,
        Batch::default(),
        prefix,
        first,
    );
    assert_eq!(
        made,
        joined(
            &bytes(&["a0", "a2", "a4", "a1", "a3", "b2", "b0", "b1"]),
            b'\n'
        )
    );
}

/// `merge_of_an_unordered_pair_follows_the_same_rule` is the same rule where the inputs are
/// not in order: the merge may only look at the lines the inputs stand on, so the lines
/// behind them wait.
#[test]
fn merge_of_an_unordered_pair_follows_the_same_rule() {
    let groups = vec![bytes(&["b", "a", "c"]), bytes(&["a", "b"])];
    let folder = Folder::new("merge-unordered");
    let made = merge_of(
        &folder,
        &groups,
        b'\n',
        false,
        Batch::default(),
        byte_order,
        same,
    );
    // f0 stands on b and f1 on a, so a goes first, though a smaller line of f0 is waiting.
    // Then f0 still stands on b and f1 on b too, and f0 wins the equal compare.
    assert_eq!(made, joined(&bytes(&["a", "b", "a", "b", "c"]), b'\n'));
    assert_eq!(
        made,
        merged(&groups, b'\n', false, &mut byte_order, &mut same),
    );
}

/// `unique_keeps_the_first_line_of_a_group` checks that only the first line of a run of
/// equal lines is written, and that the line of the earliest input is the one kept.
#[test]
fn unique_keeps_the_first_line_of_a_group() {
    let groups = vec![
        bytes(&["a", "a", "b"]),
        bytes(&["a", "b", "c"]),
        bytes(&["a", "c"]),
    ];
    let folder = Folder::new("unique");
    let made = merge_of(
        &folder,
        &groups,
        b'\n',
        true,
        Batch::default(),
        byte_order,
        same,
    );
    assert_eq!(made, joined(&bytes(&["a", "b", "c"]), b'\n'));

    // With an order that is not the byte order, the same rule holds, and the model of
    // `merged` says which line of the group stands first.
    let folder = Folder::new("unique-first");
    let made = merge_of(
        &folder,
        &groups,
        b'\n',
        true,
        Batch::new(2).unwrap(),
        prefix,
        first,
    );
    assert_eq!(made, merged(&groups, b'\n', true, &mut prefix, &mut first));
}

/// `unique_of_lines_that_are_equal_to_the_order_but_not_alike` is the case where the
/// caller's equality is not the equality of bytes: two lines that differ behind the first
/// byte are one line to a merge whose order looks at the first byte alone.
#[test]
fn unique_of_lines_that_are_equal_to_the_order_but_not_alike() {
    let groups = vec![bytes(&["a1", "b1"]), bytes(&["a2", "b2"])];
    let folder = Folder::new("unique-prefix");
    let made = merge_of(
        &folder,
        &groups,
        b'\n',
        true,
        Batch::default(),
        prefix,
        first,
    );
    // a1 is written; a2 is equal to it to this order and is dropped; b1 is written, because
    // the line compared against is the last line the merge stood on, which is a2.
    assert_eq!(made, joined(&bytes(&["a1", "b1"]), b'\n'));
    assert_eq!(made, merged(&groups, b'\n', true, &mut prefix, &mut first));
}

/// `a_line_longer_than_the_buffer_is_read_as_one_line` puts a line far longer than any
/// buffer in front of the merge and in front of the external sort.
#[test]
fn a_line_longer_than_the_buffer_is_read_as_one_line() {
    let long = vec![b'x'; 300 * 1024];
    let short = b"short".to_vec();
    let groups = vec![
        vec![short.clone(), short.clone(), long.clone()],
        vec![short.clone(), short.clone()],
    ];
    let wanted = merged(&groups, b'\n', false, &mut byte_order, &mut same);
    let folder = Folder::new("long-line-merge");
    let made = merge_of(
        &folder,
        &groups,
        b'\n',
        false,
        Batch::new(2).unwrap(),
        byte_order,
        same,
    );
    assert_eq!(made.len(), wanted.len(), "a line longer than the buffer");
    assert_eq!(made, wanted);

    // The same lines through the external sort, whose budget is far smaller than the line.
    // The sort puts the long line behind the short ones, which a merge of these inputs
    // does not: the merge may only look at the lines its inputs stand on.
    let texts = groups
        .iter()
        .map(|lines| joined(lines, b'\n'))
        .collect::<Vec<_>>();
    let mut all: Vec<Vec<u8>> = groups.iter().flatten().cloned().collect();
    all.sort();
    let folder = Folder::new("long-line-sort");
    let made = external(&folder, &texts, b'\n', false, SMALL, Batch::new(2).unwrap());
    assert_eq!(made, joined(&all, b'\n'));
    assert!(
        folder.left_behind().is_empty(),
        "the sort kept its temporary files"
    );
}

/// `the_last_line_of_a_file_without_a_terminator_is_a_line` checks that the merge ends the
/// last line of a file like every other line.
#[test]
fn the_last_line_of_a_file_without_a_terminator_is_a_line() {
    let folder = Folder::new("no-terminator");
    let inputs = vec![folder.text("f0", b"a\nb"), folder.text("f1", b"a\nb")];
    sortnet_extsort::merge(
        &inputs,
        Output::Path(folder.path.join("out")),
        Format {
            terminator: b'\n',
            unique: false,
        },
        Batch::default(),
        &folder.scratch(),
        byte_order,
        same,
        None,
        None,
    )
    .expect("the merge of two files without a last terminator works");
    assert_eq!(
        folder.read("out"),
        joined(&bytes(&["a", "a", "b", "b"]), b'\n')
    );

    // A file of one line and no terminator at all.
    let folder = Folder::new("one-line-no-terminator");
    let inputs = vec![folder.text("f0", b"only")];
    sortnet_extsort::merge(
        &inputs,
        Output::Path(folder.path.join("out")),
        Format {
            terminator: b'\n',
            unique: false,
        },
        Batch::default(),
        &folder.scratch(),
        byte_order,
        same,
        None,
        None,
    )
    .expect("the merge of one file without a terminator works");
    assert_eq!(folder.read("out"), b"only\n");

    // The same for the external sort.
    let folder = Folder::new("no-terminator-sort");
    let made = external(
        &folder,
        &[b"b\na".to_vec()],
        b'\n',
        false,
        SMALL,
        Batch::default(),
    );
    assert_eq!(made, joined(&bytes(&["a", "b"]), b'\n'));
}

/// `an_empty_file_is_no_line` checks that an empty input writes nothing, and that a file of
/// one terminator writes the empty line it holds.
#[test]
fn an_empty_file_is_no_line() {
    let folder = Folder::new("empty-file");
    let inputs = vec![folder.text("empty", b""), folder.text("one", b"\n")];
    sortnet_extsort::merge(
        &inputs,
        Output::Path(folder.path.join("out")),
        Format {
            terminator: b'\n',
            unique: false,
        },
        Batch::default(),
        &folder.scratch(),
        byte_order,
        same,
        None,
        None,
    )
    .expect("the merge of an empty file works");
    assert_eq!(folder.read("out"), b"\n");

    // Two empty inputs and the output is empty too.
    let folder = Folder::new("empty-sort");
    let made = external(
        &folder,
        &[Vec::new(), Vec::new()],
        b'\n',
        false,
        SMALL,
        Batch::default(),
    );
    assert_eq!(made, b"");

    // An empty line between real lines is a line.
    let folder = Folder::new("empty-line");
    let made = external(
        &folder,
        &[b"a\n\nb\n".to_vec()],
        b'\n',
        false,
        SMALL,
        Batch::default(),
    );
    assert_eq!(made, b"\na\nb\n");
}

/// `no_temporary_file_stays_behind` checks the folder named for the temporary files after a
/// merge over more inputs than the batch holds open and after a sort of more lines than the
/// budget holds.
#[test]
fn no_temporary_file_stays_behind() {
    let mut rng = Rng::new(0x77ee_1100);
    let groups: Vec<Vec<Vec<u8>>> = (0..40)
        .map(|_| ordered(drawn(&mut rng, 30, 8, LETTERS)))
        .collect();
    let folder = Folder::new("temp-merge");
    let made = merge_of(
        &folder,
        &groups,
        b'\n',
        false,
        Batch::new(2).unwrap(),
        byte_order,
        same,
    );
    assert_eq!(
        made,
        merged(&groups, b'\n', false, &mut byte_order, &mut same)
    );
    assert!(
        folder.left_behind().is_empty(),
        "a merge left the folder full: {:?}",
        folder.left_behind(),
    );

    let texts: Vec<Vec<u8>> = (0..6)
        .map(|_| joined(&drawn(&mut rng, 4000, 20, LETTERS), b'\n'))
        .collect();
    let mut all: Vec<Vec<u8>> = texts.iter().flat_map(|text| split(text, b'\n')).collect();
    all.sort();
    let folder = Folder::new("temp-sort");
    let made = external(&folder, &texts, b'\n', false, SMALL, Batch::new(2).unwrap());
    assert_eq!(made, joined(&all, b'\n'));
    assert!(
        folder.left_behind().is_empty(),
        "a sort left the folder full: {:?}",
        folder.left_behind(),
    );
}

/// `a_temporary_folder_that_refuses_names_the_folder_it_was_given` checks the words of a
/// run that cannot make its folder of temporaries: they name the folder the caller handed
/// over, which is the only name the caller has. The input has to be larger than one run,
/// because a sort of one run writes no temporary file and asks for no folder.
#[test]
#[cfg(unix)]
fn a_temporary_folder_that_refuses_names_the_folder_it_was_given() {
    use std::os::unix::fs::PermissionsExt as _;

    let folder = Folder::new("refused-folder");
    let named = folder.path.join("kept-shut");
    fs::create_dir(&named).unwrap();
    fs::set_permissions(&named, fs::Permissions::from_mode(0o500)).unwrap();
    let lines: Vec<Vec<u8>> = (0..100_000u32)
        .map(|number| number.to_string().into_bytes())
        .collect();
    let inputs = [folder.text("f0", &joined(&lines, b'\n'))];
    let error = sortnet_extsort::sort(
        &inputs,
        Output::Path(folder.path.join("out")),
        Format {
            terminator: b'\n',
            unique: false,
        },
        Budget::new(SMALL),
        Batch::new(2).unwrap(),
        &Scratch::new(vec![named.clone()]).expect("one folder is named"),
        byte_order,
        same,
        sort_run,
        None,
        None,
    )
    .expect_err("a folder that nothing may be written into is refused");
    fs::set_permissions(&named, fs::Permissions::from_mode(0o700)).unwrap();
    assert!(
        matches!(&error, Error::TemporaryFolder { parent, .. } if *parent == named),
        "{error}"
    );
    assert!(error.to_string().contains("kept-shut"), "{error}");
}

/// `a_sort_orders_the_lines_of_several_inputs` checks the external sort over more inputs
/// than the batch opens at once, with a budget small enough for many runs.
#[test]
fn a_sort_orders_the_lines_of_several_inputs() {
    let seed = 0x1357_9bdf;
    let mut rng = Rng::new(seed);
    let texts: Vec<Vec<u8>> = (0..5)
        .map(|_| joined(&drawn(&mut rng, 1500, 16, LETTERS), b'\n'))
        .collect();
    let mut all: Vec<Vec<u8>> = texts.iter().flat_map(|text| split(text, b'\n')).collect();
    all.sort();
    let wanted = joined(&all, b'\n');

    for budget in [SMALL, SMALL * 8] {
        for batch in [2usize, 3, 7] {
            let folder = Folder::new("sort-order");
            let made = external(
                &folder,
                &texts,
                b'\n',
                false,
                budget,
                Batch::new(batch).unwrap(),
            );
            assert_eq!(
                made, wanted,
                "budget {budget} batch {batch} of seed {seed:#x}"
            );
            assert!(
                folder.left_behind().is_empty(),
                "the sort kept a temporary file"
            );
        }
    }
}

/// `a_sort_keeps_the_first_of_equal_lines` checks `unique` over the runs of the external
/// sort, where the equal lines can stand in different runs.
#[test]
fn a_sort_keeps_the_first_of_equal_lines() {
    let seed = 0x0f0f_5b5b;
    let mut rng = Rng::new(seed);
    let lines = drawn(&mut rng, 3000, 6, LETTERS);
    // Every third line twice, so that equal lines are many and far apart.
    let mut doubled: Vec<Vec<u8>> = Vec::new();
    for (number, line) in lines.iter().enumerate() {
        doubled.push(line.clone());
        if number % 3 == 0 {
            doubled.push(line.clone());
        }
    }
    let mut wanted = ordered(lines.clone());
    wanted.dedup();

    let folder = Folder::new("sort-unique");
    let made = external(
        &folder,
        &[joined(&doubled, b'\n')],
        b'\n',
        true,
        SMALL,
        Batch::new(2).unwrap(),
    );
    assert_eq!(made, joined(&wanted, b'\n'), "of seed {seed:#x}");

    // The zero terminator keeps the same lines and ends them with zero bytes.
    let folder = Folder::new("sort-unique-zero");
    let made = external(
        &folder,
        &[joined(&doubled, 0)],
        0,
        true,
        SMALL,
        Batch::default(),
    );
    assert_eq!(
        made,
        joined(&wanted, 0),
        "the zero terminator of seed {seed:#x}"
    );
}

/// `the_zero_terminator_ends_a_line_with_a_zero_byte` checks that the caller's terminator is
/// the byte between the lines, and that a newline is then an ordinary byte of a line.
#[test]
fn the_zero_terminator_ends_a_line_with_a_zero_byte() {
    let groups = vec![bytes(&["a", "b\nb"]), bytes(&["a\na", "c"])];
    let folder = Folder::new("zero");
    let made = merge_of(
        &folder,
        &groups,
        0,
        false,
        Batch::default(),
        byte_order,
        same,
    );
    assert_eq!(made, joined(&bytes(&["a", "a\na", "b\nb", "c"]), 0));
}

/// `an_output_that_an_input_also_names_is_read_before_it_is_written` checks the case of an
/// output file that one of the inputs also names, which is the case uutils copies to a
/// temporary file first.
#[test]
fn an_output_that_an_input_also_names_is_read_before_it_is_written() {
    let folder = Folder::new("output-is-input");
    let again = folder.text("f1", b"a\nb\nc\n");
    let first = folder.text("f0", b"a\n");
    let last = folder.text("f2", b"b\n");
    let made = folder.path.join("f1");
    sortnet_extsort::merge(
        &[first, again, last],
        Output::Path(made.clone()),
        Format {
            terminator: b'\n',
            unique: false,
        },
        Batch::new(2).unwrap(),
        &folder.scratch(),
        byte_order,
        same,
        None,
        None,
    )
    .expect("a merge into a file it also reads works");
    assert_eq!(
        fs::read(&made).unwrap(),
        joined(&bytes(&["a", "a", "b", "b", "c"]), b'\n'),
    );

    // The same for the external sort, whose budget forces runs over the file it writes.
    let folder = Folder::new("output-is-input-sort");
    let again = folder.text("f1", b"c\na\nb\n");
    let into = folder.path.join("f1");
    sortnet_extsort::sort(
        &[again],
        Output::Path(into.clone()),
        Format {
            terminator: b'\n',
            unique: false,
        },
        Budget::new(SMALL),
        Batch::new(2).unwrap(),
        &folder.scratch(),
        byte_order,
        same,
        sort_run,
        None,
        None,
    )
    .expect("a sort into a file it also reads works");
    assert_eq!(
        fs::read(&into).unwrap(),
        joined(&bytes(&["a", "b", "c"]), b'\n')
    );
}

/// `a_missing_input_is_a_read_error_that_names_it` checks the error of an input that is not
/// there.
#[test]
fn a_missing_input_is_a_read_error_that_names_it() {
    let folder = Folder::new("missing");
    let missing = folder.path.join("nowhere");
    let inputs = vec![Input::Path(missing.clone())];
    let error = sortnet_extsort::merge(
        &inputs,
        Output::Path(folder.path.join("out")),
        Format {
            terminator: b'\n',
            unique: false,
        },
        Batch::default(),
        &folder.scratch(),
        byte_order,
        same,
        None,
        None,
    )
    .expect_err("a file that is not there cannot be read");
    match &error {
        Error::Read { path, .. } => {
            assert_eq!(path.as_deref(), Some(missing.as_path()))
        }
        Error::Write { .. }
        | Error::TemporaryFile { .. }
        | Error::TemporaryFolder { .. }
        | Error::CompressStart { .. }
        | Error::CompressExit { .. }
        | Error::NoTempFolder => {
            panic!("another error: {error}");
        }
    }
    assert!(error.to_string().contains("nowhere"), "{error}");
    assert!(error.source().is_some(), "the system failure is lost");
}

/// `a_fold_of_no_folder_is_refused` checks the error of a caller that names nowhere to put a
/// temporary file.
#[test]
fn a_fold_of_no_folder_is_refused() {
    let error = Scratch::new(Vec::new()).expect_err("no folder is named");
    assert!(matches!(error, Error::NoTempFolder), "{error}");
    assert_eq!(error.to_string(), "no folder for temporary files");
}

/// `a_program_that_does_not_exist_is_refused_before_a_run_needs_it` checks the probe the
/// caller runs before it names a compress program.
#[test]
fn a_program_that_does_not_exist_is_refused_before_a_run_needs_it() {
    let error = sortnet_extsort::probe(std::ffi::OsStr::new("sortnet-no-such-program"))
        .expect_err("no such program runs");
    assert!(matches!(error, Error::CompressStart { .. }), "{error}");
}

/// `the_caller_holds_the_order` checks that the external sort writes in the order the
/// caller's compare and its run sort agree on, which is not the byte order.
#[test]
fn the_caller_holds_the_order() {
    let seed = 0x5bd1_e995;
    let mut rng = Rng::new(seed);
    let text = joined(&drawn(&mut rng, 900, 10, LETTERS), b'\n');
    let mut wanted = split(&text, b'\n');
    wanted.sort_by(|left, right| right.cmp(left));

    let folder = Folder::new("caller-order");
    let inputs = vec![folder.text("f0", &text)];
    sortnet_extsort::sort(
        &inputs,
        Output::Path(folder.path.join("out")),
        Format {
            terminator: b'\n',
            unique: false,
        },
        Budget::new(SMALL),
        Batch::new(2).unwrap(),
        &folder.scratch(),
        turned_around,
        same,
        // The run sort hands back the order of its own choosing: the byte order turned
        // around, which is the order `turned_around` calls least.
        |lines: &[&[u8]]| {
            sortnet_strsort::sorted_positions(lines, 1)
                .into_iter()
                .rev()
                .collect()
        },
        None,
        None,
    )
    .expect("a sort in the caller's order works");
    assert_eq!(
        folder.read("out"),
        joined(&wanted, b'\n'),
        "of seed {seed:#x}"
    );
}

/// `a_compress_program_that_ends_badly_leaves_no_temporary_file` checks the folder after a
/// run that failed, which is when a temporary file is most likely to be forgotten.
#[test]
#[cfg(unix)]
fn a_compress_program_that_ends_badly_leaves_no_temporary_file() {
    let seed = 0xa5a5_1234;
    let mut rng = Rng::new(seed);
    let text = joined(&drawn(&mut rng, 20_000, 24, LETTERS), b'\n');
    let folder = Folder::new("bad-compress");
    let program = folder.path.join("bad");
    fs::write(&program, b"#!/bin/sh\nexit 1\n").unwrap();
    std::fs::set_permissions(
        &program,
        std::os::unix::fs::PermissionsExt::from_mode(0o755),
    )
    .unwrap();
    let inputs = vec![folder.text("f0", &text)];
    let scratch = folder
        .scratch()
        .compressing(program.as_os_str().to_os_string());
    let error = sortnet_extsort::sort(
        &inputs,
        Output::Path(folder.path.join("out")),
        Format {
            terminator: b'\n',
            unique: false,
        },
        Budget::new(SMALL),
        Batch::default(),
        &scratch,
        byte_order,
        same,
        sort_run,
        None,
        None,
    )
    .expect_err("a compress program that ends badly cannot write a run");
    // The dead program is noticed either when its end is checked or when a write to it
    // finds the pipe gone, which is the race the caller has to answer either way.
    assert!(
        matches!(error, Error::CompressExit { .. } | Error::Write { .. }),
        "another error: {error}",
    );
    assert!(
        folder.left_behind().is_empty(),
        "a failed sort left the folder full: {:?}",
        folder.left_behind(),
    );
}

/// The count of `-d` programs the program of
/// [`the_compress_programs_of_one_merge_pass_all_run_at_the_same_time`] waits for. Three is
/// enough to tell the two shapes of a merge apart, and the run below leaves more.
#[cfg(unix)]
const WAITING: usize = 3;

/// `a_compress_program_that_refuses_to_read_a_temporary_file_is_named` checks that the
/// program that refused to read a temporary file back is the one the caller is told about,
/// with the words the caller expects, although a thread of its own read the bytes.
#[test]
#[cfg(unix)]
fn a_compress_program_that_refuses_to_read_a_temporary_file_is_named() {
    let seed = 0x51d4_2f01;
    let mut rng = Rng::new(seed);
    let text = joined(&drawn(&mut rng, 20_000, 24, LETTERS), b'\n');
    let folder = Folder::new("bad-read");
    let program = folder.path.join("half-bad");
    // The writing side copies its bytes, so that only the reading of a temporary file is
    // refused, which is the half the merge reads back.
    fs::write(&program, b"#!/bin/sh\n[ \"$1\" = -d ] && exit 1\ncat\n").unwrap();
    std::fs::set_permissions(
        &program,
        std::os::unix::fs::PermissionsExt::from_mode(0o755),
    )
    .unwrap();
    let inputs = vec![folder.text("f0", &text)];
    let scratch = folder
        .scratch()
        .compressing(program.as_os_str().to_os_string());
    let error = sortnet_extsort::sort(
        &inputs,
        Output::Path(folder.path.join("out")),
        Format {
            terminator: b'\n',
            unique: false,
        },
        Budget::new(SMALL),
        Batch::default(),
        &scratch,
        byte_order,
        same,
        sort_run,
        None,
        None,
    )
    .expect_err("a program that will not read a temporary file cannot merge the runs");
    assert!(matches!(error, Error::CompressExit { .. }), "{error}");
    assert_eq!(
        error.to_string(),
        format!("{} ended badly", program.display()),
        "the caller cannot tell which program ended badly"
    );
    assert!(
        folder.left_behind().is_empty(),
        "a failed sort left the folder full: {:?}",
        folder.left_behind(),
    );
}

/// `the_compress_programs_of_one_merge_pass_all_run_at_the_same_time` checks that the merge
/// asks every compress program of one pass for its bytes before it waits for any of them.
/// Each `-d` of this program holds its bytes back until [`WAITING`] of them are running,
/// which a merge that took one pipe at a time could never answer: the program it waits for
/// would be the only one running. The count of programs is checked too, because a temporary
/// file is read back exactly once and no program more stands behind a run.
#[test]
#[cfg(unix)]
fn the_compress_programs_of_one_merge_pass_all_run_at_the_same_time() {
    let seed = 0x1cee_0001;
    let mut rng = Rng::new(seed);
    // Lines of more than three budgets, so that the runs go to temporary files and one
    // merge pass reads more than WAITING of them back.
    let text = joined(&drawn(&mut rng, 25_000, 24, LETTERS), b'\n');
    let folder = Folder::new("at-once");
    let running = folder.path.join("running");
    fs::create_dir(&running).unwrap();
    let started = folder.path.join("started");
    let program = folder.path.join("wait-for-all");
    let script = [
        "#!/bin/sh",
        "if [ \"$1\" = -d ]; then",
        &format!("  echo d >>{}", started.display()),
        &format!("  : >\"{}/$$\"", running.display()),
        "  i=0",
        "  while [ \"$i\" -lt 200 ]; do",
        &format!(
            "    [ \"$(ls -1 '{}' | wc -l)\" -ge {WAITING} ] && break",
            running.display()
        ),
        "    sleep 0.05",
        "    i=$((i + 1))",
        "  done",
        "  [ \"$i\" -lt 200 ] || exit 1",
        "else",
        &format!("  echo c >>{}", started.display()),
        "fi",
        "cat",
    ]
    .join("\n")
        + "\n";
    fs::write(&program, script).unwrap();
    std::fs::set_permissions(
        &program,
        std::os::unix::fs::PermissionsExt::from_mode(0o755),
    )
    .unwrap();
    let mut wanted = split(&text, b'\n');
    wanted.sort();
    let inputs = vec![folder.text("f0", &text)];
    let scratch = folder
        .scratch()
        .compressing(program.as_os_str().to_os_string());
    sortnet_extsort::sort(
        &inputs,
        Output::Path(folder.path.join("out")),
        Format {
            terminator: b'\n',
            unique: false,
        },
        Budget::new(SMALL),
        Batch::default(),
        &scratch,
        byte_order,
        same,
        sort_run,
        None,
        None,
    )
    .expect("the programs of one pass answer one another");
    assert_eq!(
        folder.read("out"),
        joined(&wanted, b'\n'),
        "of seed {seed:#x}"
    );
    let started = fs::read_to_string(&started).expect("the program wrote what it started");
    let written = started.lines().filter(|side| *side == "c").count();
    let read = started.lines().filter(|side| *side == "d").count();
    assert!(
        read >= WAITING,
        "only {read} programs read a temporary file"
    );
    assert_eq!(read, written, "a temporary file was not read back once");
    assert!(
        folder.left_behind().is_empty(),
        "a sort left the folder full: {:?}",
        folder.left_behind(),
    );
}

/// `open_under` counts the descriptors this process holds on files below `folder`, which is
/// how the two checks below see how many inputs a merge or a sort has open at once. The
/// count is of one test's own folder, because the tests of this file run side by side and
/// each holds descriptors of its own files.
#[cfg(target_os = "linux")]
fn open_under(folder: &Path) -> usize {
    let marker = folder
        .file_name()
        .expect("a folder made by this test has a name")
        .to_string_lossy()
        .into_owned();
    let Ok(entries) = fs::read_dir("/proc/self/fd") else {
        return 0;
    };
    entries
        .filter_map(|entry| entry.ok())
        .filter(|entry| {
            fs::read_link(entry.path())
                .is_ok_and(|target| target.to_string_lossy().contains(&marker))
        })
        .count()
}

/// `a_merge_never_opens_more_inputs_than_the_batch_allows` merges far more inputs than the
/// batch opens at once and counts the files of its own folder the merge holds open.
#[test]
#[cfg(target_os = "linux")]
fn a_merge_never_opens_more_inputs_than_the_batch_allows() {
    let seed = 0x0fd5_0001;
    let mut rng = Rng::new(seed);
    let groups: Vec<Vec<Vec<u8>>> = (0..60)
        .map(|_| ordered(drawn(&mut rng, 20, 6, LETTERS)))
        .collect();
    let wanted = merged(&groups, b'\n', false, &mut byte_order, &mut same);
    let folder = Folder::new("merge-fd");
    let held = AtomicUsize::new(0);
    let made = merge_of(
        &folder,
        &groups,
        b'\n',
        false,
        Batch::new(2).unwrap(),
        |left, right| {
            held.fetch_max(open_under(&folder.path), Atomic::Relaxed);
            byte_order(left, right)
        },
        same,
    );
    assert_eq!(made, wanted, "of seed {seed:#x}");
    // The four are the two inputs of the batch, the file the batch is written to, and the
    // output file, which is made when the merge starts and stays open until it writes.
    assert!(
        held.load(Atomic::Relaxed) <= 2 + 2,
        "a merge of batch 2 held {} of its own files at once",
        held.load(Atomic::Relaxed),
    );
    assert!(
        held.load(Atomic::Relaxed) > 0,
        "a merge took no count of its own open files at all"
    );
}

/// `a_sort_never_opens_more_inputs_than_the_batch_allows` sorts many inputs one run at a
/// time, which is the path that must not need an open file per input.
#[test]
#[cfg(target_os = "linux")]
fn a_sort_never_opens_more_inputs_than_the_batch_allows() {
    let seed = 0x0fd5_0002;
    let mut rng = Rng::new(seed);
    let texts: Vec<Vec<u8>> = (0..60)
        .map(|_| joined(&drawn(&mut rng, 200, 10, LETTERS), b'\n'))
        .collect();
    let mut all: Vec<Vec<u8>> = texts.iter().flat_map(|text| split(text, b'\n')).collect();
    all.sort();

    let folder = Folder::new("sort-fd");
    let held = AtomicUsize::new(0);
    let hold = |_: &[u8], _: &[u8]| {
        held.fetch_max(open_under(&folder.path), Atomic::Relaxed);
    };
    let inputs: Vec<Input> = texts
        .iter()
        .enumerate()
        .map(|(number, text)| folder.text(&format!("f{number}"), text))
        .collect();
    sortnet_extsort::sort(
        &inputs,
        Output::Path(folder.path.join("out")),
        Format {
            terminator: b'\n',
            unique: false,
        },
        Budget::new(SMALL),
        Batch::new(2).expect("two is a batch"),
        &folder.scratch(),
        |left, right| {
            hold(left, right);
            byte_order(left, right)
        },
        same,
        |lines| {
            hold(lines[0], lines[0]);
            sort_run(lines)
        },
        None,
        None,
    )
    .expect("a sort of written files into a new one works");
    assert_eq!(folder.read("out"), joined(&all, b'\n'), "of seed {seed:#x}");
    // The same four: the sort reads one input at a time into a run, and merges two runs at
    // a time, with the output file and the file it is writing added to both.
    assert!(
        held.load(Atomic::Relaxed) <= 2 + 2,
        "a sort of 60 inputs held {} of its own files at once",
        held.load(Atomic::Relaxed),
    );
    assert!(
        held.load(Atomic::Relaxed) > 0,
        "a sort took no count of its own open files at all"
    );
}

/// `a_batch_below_two_is_not_a_batch` checks what the caller is told when `--batch-size`
/// asks for less than two inputs at once, which the caller answers with its own words.
#[test]
fn a_batch_below_two_is_not_a_batch() {
    assert_eq!(Batch::MIN, 2);
    assert!(Batch::new(0).is_none() && Batch::new(1).is_none());
    assert!(Batch::new(2).is_some_and(|batch| batch.get() == 2));
    assert!(Batch::default().get() >= Batch::MIN);
}

/// `sort_or_read_gives_back_what_one_run_holds` checks that inputs of one run come back
/// with a terminator behind each input and no output written, and that more than one run
/// is sorted into the output.
#[test]
fn sort_or_read_gives_back_what_one_run_holds() {
    let folder = Folder::new("hand-back");
    let long = joined(&drawn(&mut Rng::new(0x4cb2), 20_000, 30, LETTERS), b'\n');
    let sorted_or_read = |inputs: &[Input]| {
        sortnet_extsort::sort_or_read(
            inputs,
            Output::Path(folder.path.join("out")),
            Format {
                terminator: b'\n',
                unique: false,
            },
            Budget::new(SMALL),
            Batch::default(),
            &folder.scratch(),
            byte_order,
            same,
            sort_run,
            None,
            // The inputs are written files, whose sizes answer the folder before the run.
            None,
            None,
        )
        .expect("a sort of written files into a new one works")
    };
    let short = [folder.text("f0", b"b\na"), folder.text("f1", b"c\n")];
    assert_eq!(sorted_or_read(&short), Some(b"b\na\nc\n".to_vec()));
    assert_eq!(folder.read("out"), b"");
    assert_eq!(sorted_or_read(&[folder.text("long", &long)]), None);
    let mut wanted = split(&long, b'\n');
    wanted.sort();
    assert_eq!(folder.read("out"), joined(&wanted, b'\n'));
}

/// `a_budget_is_the_size_it_is_asked_for` checks that a sort whose budget is smaller than
/// any buffer still reads every line, and that the budget is the asked-for size between the
/// ends it does clamp at.
#[test]
fn a_budget_is_the_size_it_is_asked_for() {
    let seed = 0x9e37_79b9;
    let mut rng = Rng::new(seed);
    let text = joined(&drawn(&mut rng, 500, 30, LETTERS), b'\n');
    let mut wanted = split(&text, b'\n');
    wanted.sort();
    let folder = Folder::new("small-budget");
    let made = external(&folder, &[text], b'\n', false, 1, Batch::default());
    assert_eq!(made, joined(&wanted, b'\n'), "of seed {seed:#x}");
    assert_eq!(Budget::new(1).get(), 1);
    assert_eq!(Budget::new(SMALL * 4).get(), SMALL * 4);
    assert_eq!(Budget::new(usize::MAX).get(), Budget::MAX);
}

/// `the_merge_builds_the_key_of_each_line_once` checks how often a merge builds the key of
/// a line: once, for each line it reads, and never again for a compare. The heap of a
/// merge over ten inputs compares the line a cursor stands on at several levels on its
/// way down, so a key built at the compare would be built many times over.
#[test]
fn the_merge_builds_the_key_of_each_line_once() {
    let folder = Folder::new("key-count");
    let groups: Vec<Vec<Vec<u8>>> = (0..10u8)
        .map(|part| {
            (0..100u32)
                .map(|line| format!("{line:04}p{part}").into_bytes())
                .collect()
        })
        .collect();
    let built = AtomicUsize::new(0);
    // A key of the same bytes as its line keeps the wanted output easy to name.
    let build = |line: &[u8], key: &mut Vec<u8>| {
        built.fetch_add(1, Atomic::Relaxed);
        key.extend_from_slice(line);
    };
    let inputs = folder.texts(&groups, b'\n');
    sortnet_extsort::merge(
        &inputs,
        Output::Path(folder.path.join("out")),
        Format {
            terminator: b'\n',
            unique: false,
        },
        Batch::default(),
        &folder.scratch(),
        byte_order,
        same,
        Some(&build),
        None,
    )
    .expect("a merge that holds the key of each line works");
    let lines: usize = groups.iter().map(|group| group.len()).sum();
    assert_eq!(built.load(Atomic::Relaxed), lines, "keys for {lines} lines");
    let wanted: Vec<Vec<u8>> = groups.iter().flatten().cloned().collect();
    assert_eq!(folder.read("out"), joined(&ordered(wanted), b'\n'));
}

/// `the_external_sort_builds_the_key_of_each_line_once` checks the same count for the runs
/// of the external sort. Two runs are merged from the memory they were kept in and three
/// from the temporary files they were written to, which are the two roads a run's lines
/// take to the merge.
#[test]
fn the_external_sort_builds_the_key_of_each_line_once() {
    for runs in [2, 3] {
        let folder = Folder::new(&format!("key-count-{runs}"));
        // The least budget holds 2048 lines of 32 bytes, which is one run of these.
        let lines: Vec<Vec<u8>> = (0..2048 * runs)
            .map(|line| format!("{line:031}x").into_bytes())
            .collect();
        let text = joined(&lines, b'\n');
        let built = AtomicUsize::new(0);
        let build = |line: &[u8], key: &mut Vec<u8>| {
            built.fetch_add(1, Atomic::Relaxed);
            key.extend_from_slice(line);
        };
        let inputs = vec![folder.text("f0", &text)];
        sortnet_extsort::sort(
            &inputs,
            Output::Path(folder.path.join("out")),
            Format {
                terminator: b'\n',
                unique: false,
            },
            Budget::new(SMALL),
            Batch::default(),
            &folder.scratch(),
            byte_order,
            same,
            sort_run,
            Some(&build),
            None,
        )
        .expect("an external sort that holds the key of each line works");
        assert_eq!(built.load(Atomic::Relaxed), lines.len(), "{runs} runs");
        let mut wanted = lines;
        wanted.sort();
        assert_eq!(folder.read("out"), joined(&wanted, b'\n'), "{runs} runs");
    }
}
