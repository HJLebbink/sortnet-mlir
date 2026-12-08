//! The checks of `docs/mlir-manual.md`, the manual of tested syntax (design
//! decision D19).
//!
//! Every MLIR block of the manual copies lines from a file of `dialect/test/`,
//! and the block announces that file in an HTML comment above it:
//!
//! ```text
//! <!-- test: dialect/test/network.mlir -->
//! ```
//!
//! The comment marks the block, and the block must hold the same lines, in the
//! same order, as the file does. A move to a new toolchain then finds a stale
//! entry: the new `mlir-opt` prints an op differently, the block stops matching
//! the test that proves it, and a test of this module fails.
//!
//! A C++ or TableGen block is an excerpt rather than a quote, so its comment
//! names the file and one function of it instead:
//!
//! ```text
//! <!-- code: dialect/lib/Facets.h ElementKind::minimum -->
//! ```
//!
//! The manual may also name a file in prose, in backticks. Every such name is a
//! path below the repository root, and a test of this module walks them all.
//! A name of a folder a command writes is the one exception: `cargo xtask
//! lower` fills `target/` and `cargo xtask gen` fills `generated/`, so a file
//! of either folder is absent until that command has run, and the check of the
//! named paths skips both.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Component, Path};

/// The manual, below the repository root.
const MANUAL: &str = "docs/mlir-manual.md";

/// The comment that marks the MLIR block of a syntax entry.
const TEST_MARK: &str = "<!-- test: ";

/// The comment that marks the excerpt of a C++ or TableGen entry.
const CODE_MARK: &str = "<!-- code: ";

/// One MLIR block of the manual, beside the test file whose lines it holds.
#[derive(Debug)]
struct Block {
    /// The 1-based line of the comment that marks the block.
    marker: usize,
    /// The 0-based line of the block's first text line, so that a test can
    /// change one character of the block and of nothing else.
    first: usize,
    /// The test file, written with `/` between its parts.
    test: String,
    /// The block's own lines, each with the blanks about it removed.
    lines: Vec<String>,
}

/// One C++ or TableGen entry of the manual.
#[derive(Debug)]
struct Entry {
    /// The 1-based line of the comment that marks the entry.
    marker: usize,
    /// The file the comment names, with `/` between its parts.
    file: String,
    /// The function the comment names, as that file writes it.
    symbol: String,
}

/// What the manual holds: the marked blocks, the marked entries, and every path
/// it names in prose.
#[derive(Debug, Default)]
struct Manual {
    blocks: Vec<Block>,
    entries: Vec<Entry>,
    paths: BTreeSet<String>,
}

/// `read` returns the text of the manual, with the line endings of the checkout
/// turned into newlines so that the comparison of a block does not depend on how
/// git laid the two files out.
fn read(root: &Path) -> Result<String, String> {
    let path = root.join(MANUAL);
    fs::read_to_string(&path)
        .map(|text| text.replace("\r\n", "\n"))
        .map_err(|e| format!("{}: {e}", path.display()))
}

/// `lines` splits manual text into the lines the checks read.
fn lines(text: &str) -> Vec<String> {
    text.replace("\r\n", "\n")
        .split('\n')
        .map(String::from)
        .collect()
}

/// `parse` walks the manual outside its fenced blocks and collects the marked
/// blocks, the marked entries and the paths the manual names in backticks.
/// Nothing inside a fence is a mark: the manual shows the shape of a comment
/// there, and the text of a block never names a file.
fn parse(text: &str) -> Manual {
    let lines = lines(text);
    let mut manual = Manual::default();
    let mut at = 0;
    while at < lines.len() {
        let line = lines[at].trim_end();
        let stripped = line.trim_start();
        if stripped.starts_with("```") {
            at = fence_end(&lines, at) + 1;
            continue;
        }
        if let Some(inner) = marked(stripped, TEST_MARK) {
            let (first, end) = block_of(&lines, at);
            manual.blocks.push(Block {
                marker: at + 1,
                first,
                test: inner.to_string(),
                lines: lines[first..end]
                    .iter()
                    .map(|line| line.trim().to_string())
                    .collect(),
            });
            at = end + 1;
            continue;
        }
        if let Some(inner) = marked(stripped, CODE_MARK) {
            let mut parts = inner.split_whitespace();
            manual.entries.push(Entry {
                marker: at + 1,
                file: parts.next().unwrap_or_default().to_string(),
                symbol: parts.next().unwrap_or_default().to_string(),
            });
            at += 1;
            continue;
        }
        for token in quoted(line) {
            if is_path(token) {
                manual.paths.insert(token.to_string());
            }
        }
        at += 1;
    }
    manual
}

/// `marked` returns what a comment holds between `mark` and its end, or nothing
/// when the line is not such a comment.
fn marked<'a>(line: &'a str, mark: &str) -> Option<&'a str> {
    line.strip_prefix(mark)?.strip_suffix(" -->")
}

/// `block_of` returns the half-open line range of the block a mark at `marker`
/// introduces: the block is the fenced block of MLIR that follows it, ignoring
/// the blanks between the two. A mark with no such block introduces an empty
/// one, which the check reports.
fn block_of(lines: &[String], marker: usize) -> (usize, usize) {
    let mut open = marker + 1;
    while open < lines.len() && lines[open].trim().is_empty() {
        open += 1;
    }
    if !lines
        .get(open)
        .is_some_and(|line| line.trim_start().starts_with("```mlir"))
    {
        return (marker + 1, marker + 1);
    }
    (open + 1, fence_end(lines, open))
}

/// `fence_end` returns the line of the fence that closes the one at `open`, or
/// the line past the last one when no fence closes it.
fn fence_end(lines: &[String], open: usize) -> usize {
    (open + 1..lines.len())
        .find(|&at| lines[at].trim_start().starts_with("```"))
        .unwrap_or(lines.len())
}

/// `quoted` returns the text of every backticked span of a line. A span with a
/// blank in it is a command or an expression, never a name of a file.
fn quoted(line: &str) -> Vec<&str> {
    let mut spans = Vec::new();
    let mut start: Option<usize> = None;
    for (at, byte) in line.bytes().enumerate() {
        if byte != b'`' {
            continue;
        }
        match start {
            None => start = Some(at + 1),
            Some(from) => {
                let span = &line[from..at];
                if !span.is_empty() && !span.contains(' ') {
                    spans.push(span);
                }
                start = None;
            }
        }
    }
    spans
}

/// `is_path` tells whether a name is a file or a folder of this repository:
/// something with a folder in it, or a document at the root. A name below a
/// folder a command writes is not the manual's to keep true: `cargo xtask
/// lower` fills `target/`, and `cargo xtask gen` fills `generated/`.
fn is_path(name: &str) -> bool {
    if name.is_empty()
        || name.starts_with("target/")
        || name.starts_with("generated/")
        || !name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-' | '/' | '+'))
    {
        return false;
    }
    name.contains('/') || name.ends_with(".md")
}

/// `inside_repository` tells whether a name stays below the repository root: it
/// has no root, no drive and no `..` part. The checks join a name to the root
/// only after it passes. The manual then cannot make a check read a file outside
/// the repository, which another machine may not have.
fn inside_repository(name: &str) -> bool {
    Path::new(name)
        .components()
        .all(|part| matches!(part, Component::Normal(_) | Component::CurDir))
}

/// `check_blocks` compares every block with the test file its mark names, and
/// returns what is wrong. A block must hold a line, name a file, and hold lines
/// that sit together in that file.
fn check_blocks(root: &Path, manual: &Manual) -> Vec<String> {
    let mut problems = Vec::new();
    if manual.blocks.is_empty() {
        problems.push(format!("{MANUAL}: holds no block marked with {TEST_MARK}"));
    }
    for block in &manual.blocks {
        if block.test.is_empty() {
            problems.push(format!("{MANUAL}:{}: marks no test file", block.marker));
            continue;
        }
        if block.lines.is_empty() {
            problems.push(format!(
                "{MANUAL}:{}: the block marked with {} holds no line",
                block.marker, block.test
            ));
            continue;
        }
        if !inside_repository(&block.test) {
            problems.push(format!(
                "{MANUAL}:{}: {} leaves the repository",
                block.marker, block.test
            ));
            continue;
        }
        let path = root.join(&block.test);
        if !path.is_file() {
            problems.push(format!(
                "{MANUAL}:{}: {} is no file",
                block.marker, block.test
            ));
            continue;
        }
        let Ok(raw) = fs::read_to_string(&path) else {
            problems.push(format!("{}: cannot be read", block.test));
            continue;
        };
        let text = raw.replace("\r\n", "\n");
        let held: Vec<&str> = text.split('\n').map(str::trim).collect();
        let found = held.windows(block.lines.len()).any(|window| {
            window
                .iter()
                .zip(&block.lines)
                .all(|(held, want)| *held == want.as_str())
        });
        if !found {
            problems.push(format!(
                "{MANUAL}:{}: the block of {} lines is not the text of {}",
                block.marker,
                block.lines.len(),
                block.test
            ));
        }
    }
    problems
}

/// `check_names` walks the files and functions the manual marks and the paths it
/// names, and returns what is wrong beside the list it read.
fn check_names(root: &Path, manual: &Manual) -> (Vec<String>, Vec<String>) {
    let mut problems = Vec::new();
    let mut listed = Vec::new();
    if manual.entries.is_empty() {
        problems.push(format!("{MANUAL}: holds no entry marked with {CODE_MARK}"));
    }
    for entry in &manual.entries {
        if !inside_repository(&entry.file) {
            problems.push(format!(
                "{MANUAL}:{}: {} leaves the repository",
                entry.marker, entry.file
            ));
            continue;
        }
        let path = root.join(&entry.file);
        if !path.is_file() {
            problems.push(format!(
                "{MANUAL}:{}: {} is no file",
                entry.marker, entry.file
            ));
            continue;
        }
        if entry.symbol.is_empty() {
            problems.push(format!(
                "{MANUAL}:{}: {} names no function",
                entry.marker, entry.file
            ));
            continue;
        }
        match fs::read_to_string(&path) {
            Ok(text) if text.contains(entry.symbol.as_str()) => {
                listed.push(format!("{}: {}", entry.file, entry.symbol));
            }
            Ok(_) => problems.push(format!(
                "{MANUAL}:{}: {} holds no {}",
                entry.marker, entry.file, entry.symbol
            )),
            Err(_) => problems.push(format!("{}: cannot be read", entry.file)),
        }
    }
    for name in &manual.paths {
        if !inside_repository(name) {
            problems.push(format!("{MANUAL}: {name} leaves the repository"));
        } else if root.join(name).exists() {
            listed.push(name.clone());
        } else {
            problems.push(format!("{MANUAL}: {name} is nothing"));
        }
    }
    (problems, listed)
}

#[cfg(test)]
mod tests {
    use super::{CODE_MARK, MANUAL, TEST_MARK, check_blocks, check_names, lines, parse, read};
    use crate::repository_root;

    /// Every block of the manual is the text of the test file that marks it, so
    /// that a toolchain move which changes how `mlir-opt` prints an op fails
    /// here rather than leaving the manual to teach syntax that no longer builds.
    #[test]
    fn the_manual_quotes_the_mlir_of_the_test_file_each_block_names() {
        let root = repository_root();
        let text = read(&root).unwrap_or_else(|e| panic!("{e}"));
        let problems = check_blocks(&root, &parse(&text));
        assert!(
            problems.is_empty(),
            "{MANUAL} holds blocks that are not their test files:\n{}",
            problems.join("\n")
        );
    }

    /// One character of a block, and a mark that names a file the repository
    /// does not hold, are the two ways a block goes stale. Each must fail the
    /// check, or the check guards nothing.
    #[test]
    fn a_manual_block_that_does_not_match_its_named_test_file_fails_the_check() {
        let root = repository_root();
        let text = read(&root).unwrap_or_else(|e| panic!("{e}"));
        let manual = parse(&text);
        let block = manual
            .blocks
            .iter()
            .find(|block| block.lines.len() >= 3)
            .expect("the manual holds a block of three lines or more");
        let changed_line = block.first + 1;

        let mut changed = lines(&text);
        let before = changed[changed_line].clone();
        changed[changed_line].pop();
        assert_ne!(
            changed[changed_line], before,
            "the copy of the manual changed nothing, so the copy proves nothing"
        );
        let problems = check_blocks(&root, &parse(&changed.join("\n")));
        assert!(
            problems.iter().any(|p| p.contains(&block.test)),
            "a block changed by one character still passed:\n{}",
            problems.join("\n")
        );

        let mut moved = lines(&text);
        moved[block.marker - 1] =
            moved[block.marker - 1].replace(&block.test, "dialect/test/no-such-test-file.mlir");
        let problems = check_blocks(&root, &parse(&moved.join("\n")));
        assert!(
            problems
                .iter()
                .any(|p| p.contains("dialect/test/no-such-test-file.mlir")),
            "a mark that names no file still passed:\n{}",
            problems.join("\n")
        );
    }

    /// Every file and function the manual marks, and every path it names in
    /// prose, is in the repository. The list it read prints for the reader who
    /// asks for it: `cargo test -p xtask -- --nocapture`.
    #[test]
    fn the_files_and_functions_the_manual_names_all_exist() {
        let root = repository_root();
        let text = read(&root).unwrap_or_else(|e| panic!("{e}"));
        let manual = parse(&text);
        let (problems, listed) = check_names(&root, &manual);
        println!(
            "{MANUAL}: {} blocks, {} entries, {} names",
            manual.blocks.len(),
            manual.entries.len(),
            manual.paths.len()
        );
        for name in &listed {
            println!("  {name}");
        }
        assert!(
            problems.is_empty(),
            "{MANUAL} names things that are not there:\n{}",
            problems.join("\n")
        );
    }

    /// The two comments the manual shows its reader are shape and not mark: a
    /// fence keeps them out of both checks, so that the manual can print a mark
    /// without the checks reading it as one.
    #[test]
    fn a_mark_inside_a_fence_is_shape_and_not_a_name() {
        let shape = format!(
            "```text\n{TEST_MARK}dialect/test/whatever.mlir -->\n```\n\
             ```text\n{CODE_MARK}dialect/lib/Nope.h nothing -->\n```\n\
             `docs/no-such-file.md`\n"
        );
        let manual = parse(&shape);
        assert!(manual.blocks.is_empty());
        assert!(manual.entries.is_empty());
        assert!(manual.paths.contains("docs/no-such-file.md"));
    }

    /// A file of a folder a command writes is absent until that command has
    /// run, so the manual may name one and no reader may be asked to keep it
    /// there. Every other named path must exist, or the check says so.
    #[test]
    fn a_path_of_a_folder_the_build_writes_passes_and_a_path_of_nothing_fails() {
        let root = repository_root();
        let text = String::from(
            "<!-- code: dialect/lib/Facets.h ElementKind::minimum -->\n\
             Decide with `generated/selection.md`, then read `target/lower/out.s`.\n\
             The rule is in `docs/a-document-the-repository-does-not-hold.md`.\n",
        );
        let manual = parse(&text);
        assert!(
            manual
                .paths
                .contains("docs/a-document-the-repository-does-not-hold.md"),
            "a name the check must walk was not walked: {:?}",
            manual.paths
        );
        let (problems, listed) = check_names(&root, &manual);
        assert!(
            !problems
                .iter()
                .any(|problem| problem.contains("generated/") || problem.contains("target/")),
            "a path a command writes was reported as missing:\n{}",
            problems.join("\n")
        );
        assert!(
            listed.iter().all(|name| !name.starts_with("generated/")),
            "a path below generated/ was walked as a name of the manual: {listed:?}"
        );
        assert!(
            problems
                .iter()
                .any(|problem| problem.contains("a-document-the-repository-does-not-hold")),
            "a named path that is nothing passed the check:\n{}",
            problems.join("\n")
        );
    }

    /// A name with a root or a `..` part points outside the repository, and no
    /// check may join it to the root. The probe name leads out of the repository
    /// and back into a file that exists, so a check that joined it would find the
    /// file and pass. Each of the three places that join a name must report it.
    #[test]
    fn a_name_that_leaves_the_repository_fails_every_check() {
        let root = repository_root();
        let folder = root
            .file_name()
            .and_then(|name| name.to_str())
            .expect("the repository root has a name");
        let probe = format!("../{folder}/Cargo.toml");
        assert!(
            root.join(&probe).is_file(),
            "the probe names no file, so it proves nothing"
        );
        let text = format!(
            "<!-- code: {probe} anything -->\n\
             Read `{probe}` and `/Cargo.toml`.\n\
             <!-- test: {probe} -->\n\
             ```mlir\n\
             func.func @probe()\n\
             ```\n"
        );
        let manual = parse(&text);
        let (named, listed) = check_names(&root, &manual);
        let blocks = check_blocks(&root, &manual);
        let leaving = |problems: &[String]| {
            problems
                .iter()
                .filter(|problem| problem.contains("leaves the repository"))
                .count()
        };
        assert_eq!(
            leaving(&named),
            3,
            "the code mark and the two prose names must each be reported:\n{}",
            named.join("\n")
        );
        assert_eq!(
            leaving(&blocks),
            1,
            "the test mark must be reported:\n{}",
            blocks.join("\n")
        );
        assert!(
            listed.is_empty(),
            "a name outside the repository was walked: {listed:?}"
        );
    }
}
