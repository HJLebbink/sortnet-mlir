//! `cargo xtask test-mlir` builds the dialect, runs the `// RUN:` lines of the
//! MLIR tests, and checks the output of the lines with FileCheck (design decision
//! D8). The project holds no Python, which is why the runner is Rust.
//!
//! A RUN line is a pipeline of commands joined by ` | `. The words of a line are
//! split at blanks, and a word in double quotes keeps the blanks inside the word.
//! A pass takes the options of the pass in one word, as the generator hands the
//! options to `sortnet-opt`, so a test that sets two options writes
//! `"--pass=one=1 two=2"`. A first word that names `sortnet-opt` runs the freshly
//! built driver, and a first word that names a toolchain tool, such as `mlir-opt`
//! or `FileCheck`, runs the named tool. The substitutions below apply:
//!
//! - `%s` stands for the test file, and `%S` for the folder of the test file.
//! - `%mlir-to-llvm` stands for the passes that `cargo xtask gen` runs to
//!   reach the LLVM dialect.
//! - `%llc-<feature_set>` stands for `llc` with the flags of one CPU feature set, such as
//!   `%llc-avx512`, `%llc-sse42` or `%llc-sve2`. Each feature set names the target
//!   of the instruction set of the feature set, so an Arm line lowers the IR for
//!   AArch64.
//!
//! The pass list and the `llc` flags therefore live once, in
//! `generation.rs`, and a test checks the lowering that the listings come from
//! (`docs/design-rules.md` rule 8).

use std::path::{Path, PathBuf};

use crate::cli::LlvmRoot;
use crate::generation::{FEATURE_SETS, MLIR_TO_LLVM, llc_flags};
use crate::toolchain::{Toolchain, run_command};

/// The folders that hold MLIR tests.
const TEST_DIRS: [&str; 1] = ["dialect/test"];

pub(crate) fn run(root: &Path, args: &LlvmRoot) -> Result<(), String> {
    let toolchain = Toolchain::find(args.llvm_root.as_deref())?;
    let dialect_bin = crate::dialect::build(root, toolchain.root())?;
    check_format(&toolchain, root)?;
    let substitutions = substitutions();
    let mut tests = Vec::new();
    for dir in TEST_DIRS {
        collect(&root.join(dir), &mut tests)?;
    }
    tests.sort();
    // The test files share nothing, and each test file spends time inside the
    // tools of a RUN line, so one thread runs one test file. The line of a test
    // file is printed in the order of the files, after every thread has finished,
    // and not in the order the threads finish.
    let outcomes: Vec<(String, Result<usize, String>)> = std::thread::scope(|scope| {
        let (tools, driver, names) = (&toolchain, &dialect_bin, &substitutions);
        let running: Vec<_> = tests
            .iter()
            .map(|test| {
                let shown = crate::shown(test.strip_prefix(root).unwrap_or(test));
                scope.spawn(move || (shown, run_test(tools, driver, names, test)))
            })
            .collect();
        running
            .into_iter()
            .map(|handle| handle.join().expect("an MLIR test thread does not panic"))
            .collect()
    });
    let mut failures = Vec::new();
    for (shown, outcome) in &outcomes {
        match outcome {
            Ok(0) => failures.push(format!("{shown}: no RUN line")),
            Ok(_) => println!("PASS {shown}"),
            Err(message) => {
                println!("FAIL {shown}");
                failures.push(format!("{shown}: {message}"));
            }
        }
    }
    if failures.is_empty() {
        println!("{} MLIR tests passed", tests.len());
        Ok(())
    } else {
        Err(format!(
            "{} of {} MLIR tests failed:\n{}",
            failures.len(),
            tests.len(),
            failures.join("\n")
        ))
    }
}

/// `substitutions` returns each substitution name with the text that stands for
/// the name, apart from `%s` and `%S`.
fn substitutions() -> Vec<(String, String)> {
    let mut list = vec![("%mlir-to-llvm".to_string(), MLIR_TO_LLVM.join(" "))];
    for feature_set in &FEATURE_SETS {
        list.push((
            format!("%llc-{}", feature_set.name),
            format!("llc {}", llc_flags(feature_set).join(" ")),
        ));
    }
    list
}

fn collect(dir: &Path, tests: &mut Vec<PathBuf>) -> Result<(), String> {
    if !dir.is_dir() {
        return Ok(());
    }
    tests.extend(crate::files_below(dir, &["mlir"])?);
    Ok(())
}

/// The folders that hold the C++ files of the dialect.
const CPP_DIRS: [&str; 3] = [
    "dialect/lib",
    "dialect/include/sortnet",
    "dialect/sortnet-opt",
];

/// `check_format` fails when a C++ file of the dialect differs from the output of
/// `clang-format`, which reads the style from `dialect/.clang-format`
/// (`docs/code-style.md`). `check_format` fixes nothing: run `clang-format -i` on
/// the files that the error names.
fn check_format(toolchain: &Toolchain, root: &Path) -> Result<(), String> {
    let mut files = Vec::new();
    for dir in CPP_DIRS {
        files.extend(crate::files_below(&root.join(dir), &["cpp", "h"])?);
    }
    files.sort();
    let shown: Vec<String> = files.iter().map(|file| crate::shown(file)).collect();
    let mut args = vec!["--style=file", "--dry-run", "--Werror"];
    args.extend(shown.iter().map(String::as_str));
    toolchain
        .run("clang-format", &args, &[])
        .map(|_| ())
        .map_err(|message| format!("a C++ file differs from clang-format:\n{message}"))
}

/// `run_test` runs every RUN line of `test` and returns the number of lines that
/// the run executed.
fn run_test(
    toolchain: &Toolchain,
    dialect_bin: &Path,
    substitutions: &[(String, String)],
    test: &Path,
) -> Result<usize, String> {
    let text = std::fs::read_to_string(test).map_err(|e| e.to_string())?;
    let file = crate::shown(test);
    let dir = test.parent().map_or_else(String::new, crate::shown);
    let mut count = 0;
    for line in text.lines() {
        let Some(command) = line.trim_start().strip_prefix("// RUN:") else {
            continue;
        };
        let mut command = command.to_string();
        for (name, value) in substitutions {
            command = command.replace(name.as_str(), value);
        }
        let command = command.replace("%s", &file).replace("%S", &dir);
        let mut input = String::new();
        for stage in command.split(" | ") {
            let words = words(stage);
            let (program, args) = words
                .split_first()
                .ok_or("an empty command in a RUN line")?;
            let built = dialect_bin.join(format!("{program}{}", std::env::consts::EXE_SUFFIX));
            let tool = toolchain.path(program);
            let program = if built.is_file() {
                built
            } else if tool.is_file() {
                tool
            } else {
                PathBuf::from(program)
            };
            input = run_command(&program, args, input.as_bytes(), None)?;
        }
        count += 1;
    }
    Ok(count)
}

/// `words` returns the words of `command`, one of a RUN line. A blank splits two
/// words. A word that starts with a double quote runs to the next double quote,
/// blanks included, and the two quote characters are dropped: a pass names the
/// options of the pass in one such word, which is the shape that the generator
/// hands to `sortnet-opt` (`generation::pass_flags`). An unterminated quote ends
/// the command.
fn words(command: &str) -> Vec<&str> {
    let mut list = Vec::new();
    let mut rest = command.trim_start();
    while !rest.is_empty() {
        let (word, tail) = if let Some(quoted) = rest.strip_prefix('"') {
            match quoted.find('"') {
                Some(end) => (&quoted[..end], &quoted[end + 1..]),
                None => (quoted, ""),
            }
        } else {
            match rest.find(char::is_whitespace) {
                Some(end) => (&rest[..end], &rest[end..]),
                None => (rest, ""),
            }
        };
        list.push(word);
        rest = tail.trim_start();
    }
    list
}

#[cfg(test)]
mod tests {
    use super::words;

    /// A blank splits two words of one command of a RUN line, and the blanks inside a
    /// quoted word do not, so a RUN line can hand a pass the several options of the
    /// pass in one word, the way the generator does (`docs/design-rules.md` rule 9).
    #[test]
    fn a_quoted_word_of_a_run_line_keeps_its_blanks() {
        assert_eq!(
            words("sortnet-opt %s --sortnet-to-vector --mlir-use-nameloc-as-prefix"),
            [
                "sortnet-opt",
                "%s",
                "--sortnet-to-vector",
                "--mlir-use-nameloc-as-prefix"
            ]
        );
        assert_eq!(
            words(
                r#"sortnet-opt %s "--sortnet-to-vector=register-bits=512 share-select-masks=true""#
            ),
            [
                "sortnet-opt",
                "%s",
                "--sortnet-to-vector=register-bits=512 share-select-masks=true"
            ]
        );
        assert_eq!(
            words(r#"  llc "-O3 -mcpu=x86-64-v4" out "#),
            ["llc", "-O3 -mcpu=x86-64-v4", "out"]
        );
        assert!(words("   ").is_empty());
    }
}
