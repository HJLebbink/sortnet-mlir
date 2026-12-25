//! The checks of `docs/mlir-manual.md`, the manual of tested syntax (design
//! decision D19).
//!
//! Every MLIR block of the manual copies lines from a file of `dialect/test/`,
//! and the block announces that file in an HTML comment above the block:
//!
//! ```text
//! <!-- test: dialect/test/network.mlir -->
//! ```
//!
//! The comment marks the block, and the block must hold the same lines, in the
//! same order, as the file does. A move to a new toolchain then finds a stale
//! entry: the new `mlir-opt` prints an op differently, the block stops matching
//! the lines of the test file the block copies, and a test of the module fails.
//!
//! A C++ or TableGen block is an excerpt rather than a quote, so the comment of
//! the block names the file and one function of the file instead:
//!
//! ```text
//! <!-- code: dialect/lib/Sortnet.cpp NetworkAttr::verify -->
//! ```
//!
//! The manual may also name a file in prose, in backticks. Every such name is a
//! path below the repository root, and a test of the module walks every name.
//! A name of a folder a command writes is the one exception: `cargo xtask
//! lower` fills `target/` and `cargo xtask gen` fills `generated/`, so a file
//! of either folder is absent until that command has run, and the check of the
//! named paths skips both.

use std::fs;
use std::path::{Component, Path};

use crate::repository_root;

/// The manual, below the repository root.
const MANUAL: &str = "docs/mlir-manual.md";

/// The comment that marks the MLIR block of a syntax entry.
const TEST_MARK: &str = "<!-- test: ";

/// The comment that marks the excerpt of a C++ or TableGen entry.
const CODE_MARK: &str = "<!-- code: ";

/// `check` walks the manual `text` outside the fenced blocks and returns what is wrong with
/// the marked blocks, the marked entries and the paths in backticks, each behind the line of
/// the manual. Nothing inside a fence is a mark: the manual shows the shape of a comment
/// there, and the text of a block never names a file.
fn check(text: &str) -> Vec<String> {
    let root = repository_root();
    let lines: Vec<&str> = text.lines().map(str::trim).collect();
    let fence = |from: usize, word: &str| {
        let mut rest = lines.iter().skip(from);
        rest.position(|line| line.starts_with(word))
            .map_or(lines.len(), |at| from + at)
    };
    let (mut blocks, mut entries, mut problems) = (0, 0, Vec::new());
    let mut at = 0;
    while at < lines.len() {
        let line = lines[at];
        let marker = at + 1;
        at += 1;
        let found: Vec<Result<(), String>> = if let Some(file) = marked(line, TEST_MARK) {
            // The fenced block of MLIR that follows the mark, behind blank lines alone.
            blocks += 1;
            let open = fence(at, "```mlir");
            let mut block: &[&str] = &[];
            if lines[at..open].iter().all(|line| line.is_empty()) && open < lines.len() {
                let end = fence(open + 1, "```");
                block = &lines[open + 1..end];
                at = end + 1;
            }
            vec![check_block(&root, file, block)]
        } else if let Some(mark) = marked(line, CODE_MARK) {
            entries += 1;
            vec![check_entry(&root, mark)]
        } else if line.starts_with("```") {
            at = fence(at, "```") + 1;
            Vec::new()
        } else {
            // Every second piece of a line stands between two backticks.
            let quoted = line.split('`').skip(1).step_by(2);
            let paths = quoted.filter(|name| is_path(name));
            paths.map(|name| check_path(&root, name)).collect()
        };
        let wrong = found.into_iter().filter_map(Result::err);
        problems.extend(wrong.map(|problem| format!("{MANUAL}:{marker}: {problem}")));
    }
    for (count, mark) in [(blocks, TEST_MARK), (entries, CODE_MARK)] {
        if count == 0 {
            problems.push(format!("{MANUAL}: no line starts with {mark}"));
        }
    }
    problems
}

/// `marked` returns what a comment holds between `mark` and the end of the comment,
/// or nothing when the line is not such a comment.
fn marked<'a>(line: &'a str, mark: &str) -> Option<&'a str> {
    line.strip_prefix(mark)?.strip_suffix(" -->")
}

/// `is_path` tells whether a name is a file or a folder of the repository: a name
/// with a folder in the name, or a document at the root. A name below a
/// folder a command writes is not the manual's to keep true: `cargo xtask
/// lower` fills `target/`, and `cargo xtask gen` fills `generated/`.
fn is_path(name: &str) -> bool {
    let of_a_path = |c: char| c.is_ascii_alphanumeric() || "._-/+".contains(c);
    name.chars().all(of_a_path)
        && (name.contains('/') || name.ends_with(".md"))
        && !name.starts_with("target/")
        && !name.starts_with("generated/")
}

/// `check_path` fails for a name that leaves the repository or names nothing below `root`. A
/// name with a root, a drive or a `..` part leaves the repository. The checks join a name to
/// the root only behind the test of the parts, so the manual cannot make a check read a file
/// that another machine may not have.
fn check_path(root: &Path, name: &str) -> Result<(), String> {
    let mut parts = Path::new(name).components();
    if !parts.all(|part| matches!(part, Component::Normal(_) | Component::CurDir)) {
        Err(format!("{name} leaves the repository"))
    } else if root.join(name).exists() {
        Ok(())
    } else {
        Err(format!("{name} is nothing"))
    }
}

/// `file_text` returns the text of the file `name` below `root`.
fn file_text(root: &Path, name: &str) -> Result<String, String> {
    check_path(root, name)?;
    fs::read_to_string(root.join(name)).map_err(|_| format!("{name} is no file"))
}

/// `check_block` fails when the lines of `block` do not stand together, in one order, in the
/// test file `file`. The blanks around a line are no part of the comparison.
fn check_block(root: &Path, file: &str, block: &[&str]) -> Result<(), String> {
    let text = file_text(root, file)?;
    let held: Vec<&str> = text.lines().map(str::trim).collect();
    if !block.is_empty() && held.windows(block.len()).any(|window| window == block) {
        Ok(())
    } else {
        let count = block.len();
        Err(format!(
            "the block of {count} lines is not the text of {file}"
        ))
    }
}

/// `check_entry` fails when the file that `mark` names does not hold the function that
/// `mark` names behind the file.
fn check_entry(root: &Path, mark: &str) -> Result<(), String> {
    let (file, symbol) = mark.split_once(' ').unwrap_or((mark, ""));
    if !symbol.is_empty() && file_text(root, file)?.contains(symbol) {
        Ok(())
    } else {
        check_path(root, file)?;
        Err(format!("{file} holds no function \"{symbol}\""))
    }
}

/// `manual` returns the text of the manual.
fn manual() -> String {
    file_text(&repository_root(), MANUAL).unwrap_or_else(|e| panic!("{e}"))
}

/// Every block of the manual is the text of the test file that marks the block, so a move of
/// the toolchain that changes how `mlir-opt` prints an op fails here rather than leaving the
/// manual to teach syntax that no longer builds. Every file and function that the manual
/// marks, and every path that the manual names in prose, is in the repository.
#[test]
fn the_manual_quotes_the_test_files_and_names_what_exists() {
    let problems = check(&manual());
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}

/// One character of the last line of a block, and a mark that names a file the repository
/// does not hold, are the two ways a block goes stale. Each must fail the
/// check, or the check guards nothing.
#[test]
fn a_manual_block_that_does_not_match_its_named_test_file_fails_the_check() {
    let text = manual();
    let lines: Vec<&str> = text.lines().collect();
    let mark = lines.iter().rposition(|line| line.starts_with(TEST_MARK));
    let mark = mark.expect("the manual marks a block");
    let next_fence = |from: usize| {
        let fence = lines[from..]
            .iter()
            .position(|line| line.starts_with("```"));
        from + fence.expect("a fence stands below the mark")
    };
    let last = next_fence(next_fence(mark) + 1) - 1;
    let shortened = &lines[last][..lines[last].len() - 1];
    let moved = format!("{TEST_MARK}dialect/test/no-such-test-file.mlir -->");
    for (at, line, problem) in [
        (last, shortened, "is not the text of"),
        (mark, moved.as_str(), "no-such-test-file.mlir is nothing"),
    ] {
        let mut changed = lines.clone();
        changed[at] = line;
        let problems = check(&changed.join("\n"));
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(problems[0].contains(problem), "{problems:?}");
    }
}

/// A fence keeps the two comments that the manual shows to the reader out of the checks. A
/// file of a folder a command writes is absent until the command has run, so the manual may
/// name such a file. Every other path has to exist, and a mark has to name a file and a
/// function. A name that leads out of the repository fails all three checks, even where the
/// name leads back to a file that exists.
#[test]
fn a_wrong_name_fails_and_a_name_inside_a_fence_does_not() {
    let root = repository_root();
    let folder = root.file_name().expect("the repository root has a name");
    let outside = format!("../{}/Cargo.toml", folder.display());
    assert!(root.join(&outside).is_file(), "{outside} proves nothing");
    let text = format!(
        "```text\n{TEST_MARK}dialect/test/whatever.mlir -->\n{CODE_MARK}dialect/Nope.h f -->\n```\n\
         Decide with `generated/no-such-file.md`, then read `target/lower/out.s`.\n\
         `docs/no-such-file.md` and `{outside}` and `/Cargo.toml`\n\
         {CODE_MARK}{outside} anything -->\n\
         {CODE_MARK}Cargo.toml -->\n\
         {CODE_MARK}Cargo.toml no-such-text -->\n\
         {TEST_MARK}{outside} -->\n```mlir\nfunc.func @probe()\n```\n\
         {TEST_MARK}Cargo.toml -->\nno block\n\
         {TEST_MARK}Cargo.toml -->\n```mlir\n[workspace]\nno second line\n```\n"
    );
    let wanted = [
        (6, "docs/no-such-file.md is nothing".to_string()),
        (6, format!("{outside} leaves the repository")),
        (6, "/Cargo.toml leaves the repository".to_string()),
        (7, format!("{outside} leaves the repository")),
        (8, "Cargo.toml holds no function \"\"".to_string()),
        (
            9,
            "Cargo.toml holds no function \"no-such-text\"".to_string(),
        ),
        (10, format!("{outside} leaves the repository")),
        (
            14,
            "the block of 0 lines is not the text of Cargo.toml".to_string(),
        ),
        (
            16,
            "the block of 2 lines is not the text of Cargo.toml".to_string(),
        ),
    ];
    let wanted = wanted.map(|(line, problem)| format!("{MANUAL}:{line}: {problem}"));
    assert_eq!(check(&text), wanted);
}
