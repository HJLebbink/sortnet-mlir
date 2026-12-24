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
//! - `%llc-<feature_set>` stands for `llc` with the flags of one CPU feature set, such as
//!   `%llc-avx512`, `%llc-sse42` or `%llc-sve2`. Each feature set names the target
//!   of the instruction set of the feature set, so an Arm line lowers the IR for
//!   AArch64.
//! - `%lower-cpu-<feature_set>` stands for the run of the pass pipeline of design
//!   decision D14 that `cargo xtask gen` runs for the aligned form of a listing of
//!   one CPU feature set, such as `%lower-cpu-avx512`. The run holds the options of
//!   one pass and is therefore one word, so a RUN line that uses the substitution
//!   holds the name in double quotes. A test that checks another answer of an option
//!   writes the run out itself, because the answer is the thing the test pins.
//!
//! The `llc` flags and the pipeline run therefore live once, in
//! `generation/feature_sets.rs` and `generation/tools.rs`, and a test checks the
//! lowering that the listings come from
//! (`docs/design-rules.md` rule 8).
//!
//! The run also holds the copy of the routing limits of design decision D5 that the
//! generator keeps, [`limits_track`], to the limits of the built pass: see
//! [`check_routes`]. The last check of the run, [`check_batches`], holds the output
//! of a tool for many functions in one run to the output of a run per function, which
//! is what lets the generator lower in batches.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::cache::Stage;
use crate::catalog::{self, Element, Order};
use crate::cli::LlvmRoot;
use crate::generation::batch::{self, Input};
use crate::generation::{
    FEATURE_SETS, FeatureSet, ForcedLowering, Ordering, TO_LLVM_IR, limits_track, llc_flags,
    pipeline_run,
};
use crate::threads;
use crate::toolchain::{Toolchain, run_command};

/// The folder of the MLIR tests.
const TEST_DIR: &str = "dialect/test";

pub(crate) fn run(root: &Path, args: &LlvmRoot) -> Result<(), String> {
    let toolchain = Toolchain::find(args.llvm_root.as_deref())?;
    let dialect_bin = crate::dialect::build(root, toolchain.root())?;
    check_format(&toolchain, root)?;
    let substitutions = substitutions();
    let mut tests = crate::files::files_below(&root.join(TEST_DIR), &["mlir"])?;
    tests.sort();
    // The test files share nothing, and each test file spends time inside the
    // tools of a RUN line, so one thread runs one test file. The line of a test
    // file is printed in the order of the files, after every thread has finished,
    // and not in the order the threads finish.
    let cores = threads::at_most(usize::MAX);
    let outcomes = threads::in_order(cores, tests.len(), |at| {
        let test = &tests[at];
        let shown = crate::shown(test.strip_prefix(root).unwrap_or(test));
        let lines = run_test(&toolchain, &dialect_bin, &substitutions, test);
        (shown, lines)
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
        let sortnet_opt = crate::toolchain::exe_path(&dialect_bin, "sortnet-opt");
        let functions = catalog::functions(&mut catalog::Inputs::new(root)?)?;
        let cases = route_cases(&functions);
        let routes = check_routes(&sortnet_opt, &cases)?;
        println!(
            "the routing limits of the generator name the route of the pass for {routes} arrays"
        );
        let batched = check_batches(&toolchain, &sortnet_opt, &cases)?;
        println!(
            "a batch of sortnet-opt and of mlir-translate writes the output of a single run \
             for {batched} inputs"
        );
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

/// The feature sets whose register widths the routing check covers: one per width of
/// the limits of design decision D5, 512, 256 and 128 bits.
const ROUTE_FEATURE_SETS: [&str; 3] = ["avx512", "avx2", "sse42"];

/// The element types whose sorts the routing check lowers: one per width of an element,
/// because the limits read the width of the key and nothing else of the type.
const ROUTE_ELEMENTS: [Element; 4] = [Element::U8, Element::U16, Element::U32, Element::U64];

/// One array of the routing check: a sort, a feature set of [`ROUTE_FEATURE_SETS`], and
/// the first network of the sort at the feature set.
type RouteCase<'a> = (
    &'a catalog::Function,
    &'static FeatureSet,
    &'a catalog::Variant,
);

/// `route_cases` returns the arrays of the routing check: the ascending sort of every
/// length of [`ROUTE_ELEMENTS`] at every feature set of [`ROUTE_FEATURE_SETS`], in the
/// order of the feature sets and then of `functions`.
fn route_cases(functions: &[catalog::Function]) -> Vec<RouteCase<'_>> {
    let mut cases = Vec::new();
    for name in ROUTE_FEATURE_SETS {
        let feature_set = FeatureSet::row(name);
        for function in functions {
            let Some(at) = function
                .feature_sets()
                .iter()
                .position(|candidate| std::ptr::eq(*candidate, feature_set))
            else {
                continue;
            };
            if function.order != Order::Ascending || !ROUTE_ELEMENTS.contains(&function.element()) {
                continue;
            }
            cases.push((function, feature_set, &function.candidates()[at][0]));
        }
    }
    cases
}

/// `check_routes` returns how many arrays the routing check compared. The check lowers
/// every array of [`route_cases`] three times: with the route the limits of the pass
/// take, and forced to each of the two routes. The route the limits took is the forced
/// route whose text equals the text of the limits. An array whose two forced routes
/// write one text has no route to tell apart and is skipped. The check fails at every
/// array where [`limits_track`], the copy of the limits that the generator keeps to
/// offer the second route of design decision D5, names another route than the pass
/// took.
fn check_routes(sortnet_opt: &Path, cases: &[RouteCase<'_>]) -> Result<usize, String> {
    let answers = threads::in_order(threads::at_most(usize::MAX), cases.len(), |at| {
        let (function, feature_set, variant) = cases[at];
        route_differs(sortnet_opt, function, feature_set, variant)
    });
    let mut compared = 0;
    let mut differing = Vec::new();
    for answer in answers {
        match answer? {
            Route::Agrees => compared += 1,
            Route::Untold => {}
            Route::Differs(difference) => differing.push(difference),
        }
    }
    if differing.is_empty() {
        Ok(compared)
    } else {
        Err(format!(
            "the routing limits of the generator name another route than the pass for {} \
             arrays:\n{}",
            differing.len(),
            differing.join("\n")
        ))
    }
}

/// The most arrays of one feature set that the batch check lowers. One batch of the
/// generator holds as many inputs or more, and a batch of that length already shows
/// that the outputs keep the order and the text of the inputs.
const BATCH_CASES: usize = 16;

/// `check_batches` returns how many outputs the batch check compared. The generator
/// hands `sortnet-opt` and `mlir-translate` many functions in one run and keeps each
/// output as the output of a run of that function alone (`generation::batch`). The
/// check lowers the first arrays of [`route_cases`] of each feature set with the order
/// pass, and translates the results, each time alone and in one batch, and fails
/// where an output of the batch differs from the output of the single run. A release
/// of LLVM that changes what a tool writes for a batch therefore fails the check and
/// not the generated listings.
fn check_batches(
    toolchain: &Toolchain,
    sortnet_opt: &Path,
    cases: &[RouteCase<'_>],
) -> Result<usize, String> {
    let mut compared = 0;
    for name in ROUTE_FEATURE_SETS {
        let feature_set = FeatureSet::row(name);
        let sources: Vec<(String, &str)> = cases
            .iter()
            .filter(|(_, at, _)| std::ptr::eq(*at, feature_set))
            .take(BATCH_CASES)
            .map(|(function, _, variant)| {
                (
                    function.stage1(variant, catalog::Form::Aligned),
                    function.symbol.as_str(),
                )
            })
            .collect();
        let pipeline = pipeline_run(feature_set, Ordering::Trips, false, None);
        let stage1: Vec<Input<'_>> = sources
            .iter()
            .map(|(text, symbol)| Input { text, symbol })
            .collect();
        let lowered = same_alone_and_batched(&stage1, &[pipeline.as_str()], |args, text| {
            run_command(sortnet_opt, args, text.as_bytes(), None)
        })?;
        let dialect: Vec<Input<'_>> = lowered
            .iter()
            .zip(&sources)
            .map(|(text, (_, symbol))| Input { text, symbol })
            .collect();
        let translated = same_alone_and_batched(&dialect, &[TO_LLVM_IR], |args, text| {
            toolchain.run(Stage::Translate.program(), args, text.as_bytes())
        })?;
        compared += lowered.len() + translated.len();
    }
    Ok(compared)
}

/// `same_alone_and_batched` returns what `tool` writes under `args` for each input of
/// `inputs`, run alone, after `tool` wrote an equal text for the input in one batch of
/// all `inputs`. A batch that fails a check of [`batch::run`] fails here too, because
/// the run of one input that [`batch::run`] falls back on answers with a failure.
fn same_alone_and_batched(
    inputs: &[Input<'_>],
    args: &[&str],
    tool: impl Fn(&[&str], &str) -> Result<String, String>,
) -> Result<Vec<String>, String> {
    let alone: Vec<String> = inputs
        .iter()
        .map(|input| tool(args, input.text))
        .collect::<Result<_, _>>()?;
    let batch_args: Vec<&str> = args.iter().copied().chain(batch::FLAGS).collect();
    let batched = batch::run(
        inputs,
        |text| tool(&batch_args, text),
        |_| Err("the run of the batch failed a check of the generator".to_string()),
    );
    for ((input, alone), batched) in inputs.iter().zip(&alone).zip(batched) {
        let batched =
            batched.map_err(|e| format!("{} under {}: {e}", input.symbol, args.join(" ")))?;
        if batched != *alone {
            return Err(format!(
                "{} under {}: the output in a batch differs from the output of a single run",
                input.symbol,
                args.join(" ")
            ));
        }
    }
    Ok(alone)
}

/// What the routing check found for one array.
enum Route {
    /// The copy of the limits names the route the pass took.
    Agrees,
    /// The two forced routes write one text, so no route can be told apart.
    Untold,
    /// The copy of the limits names another route than the pass took, in words.
    Differs(String),
}

/// `route_differs` lowers the sort `function` with `variant` at `feature_set` with the
/// route of the limits and with each forced route, and answers a line that names the
/// array where [`limits_track`] names another route than the pass took.
fn route_differs(
    sortnet_opt: &Path,
    function: &catalog::Function,
    feature_set: &FeatureSet,
    variant: &catalog::Variant,
) -> Result<Route, String> {
    let stage1 = function.stage1(variant, catalog::Form::Aligned);
    let lowered = |forcing: Option<ForcedLowering>| {
        let pipeline = pipeline_run(feature_set, Ordering::Machine, false, forcing);
        run_command(sortnet_opt, &[pipeline.as_str()], stage1.as_bytes(), None)
    };
    let limits = lowered(None)?;
    let tracked = lowered(Some(ForcedLowering::Tracked))?;
    let whole = lowered(Some(ForcedLowering::Whole))?;
    if tracked == whole {
        return Ok(Route::Untold);
    }
    let pass_tracks = if limits == tracked {
        true
    } else if limits == whole {
        false
    } else {
        return Ok(Route::Differs(format!(
            "{} at {}: the route of the limits writes a text of neither forced route",
            function.symbol, feature_set.name
        )));
    };
    let copy_tracks = limits_track(function.element(), feature_set, variant);
    if pass_tracks == copy_tracks {
        return Ok(Route::Agrees);
    }
    Ok(Route::Differs({
        format!(
            "{} at {}: the pass takes the {} route",
            function.symbol,
            feature_set.name,
            if pass_tracks {
                "tracked"
            } else {
                "whole-vector"
            }
        )
    }))
}

/// `substitutions` returns the text that stands for each `%` name of a RUN line, apart from
/// `%s` and `%S`. The aligned form and the machine ordering stand for the listing that
/// `cargo xtask gen` writes first for a function, which a RUN line compares its `llc` output
/// against.
fn substitutions() -> BTreeMap<String, String> {
    let of_row = |row: &FeatureSet| {
        let llc = format!("llc {}", llc_flags(row).join(" "));
        let lower = pipeline_run(row, Ordering::Machine, false, None);
        [
            (format!("llc-{}", row.name), llc),
            (format!("lower-cpu-{}", row.name), lower),
        ]
    };
    FEATURE_SETS.iter().flat_map(of_row).collect()
}

/// `substituted` returns `command` with the text of each `%` name, which `text_of` returns.
fn substituted<'a>(
    command: &str,
    text_of: impl Fn(&str) -> Option<&'a str>,
) -> Result<String, String> {
    let mut parts = command.split('%');
    let mut out = parts.next().unwrap_or_default().to_string();
    for part in parts {
        let ends_name = |c: char| !c.is_ascii_alphanumeric() && c != '-';
        let (name, rest) = part.split_at(part.find(ends_name).unwrap_or(part.len()));
        let text = text_of(name).ok_or_else(|| format!("no text stands for %{name}"))?;
        out.push_str(text);
        out.push_str(rest);
    }
    Ok(out)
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
        files.extend(crate::files::files_below(&root.join(dir), &["cpp", "h"])?);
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
/// the run executed. The path that stands for `%s` goes in between double quotes, so a folder
/// with a blank in the name stays one word of [`words`]. A RUN line names `%s` as a whole word.
fn run_test(
    toolchain: &Toolchain,
    dialect_bin: &Path,
    substitutions: &BTreeMap<String, String>,
    test: &Path,
) -> Result<usize, String> {
    let text = crate::files::read_file(test)?;
    let file = quoted(test);
    let dir = test.parent().map_or_else(String::new, crate::shown);
    let mut count = 0;
    for line in text.lines() {
        let Some(command) = line.trim_start().strip_prefix("// RUN:") else {
            continue;
        };
        let command = substituted(command, |name| match name {
            "s" => Some(file.as_str()),
            "S" => Some(dir.as_str()),
            name => substitutions.get(name).map(String::as_str),
        })?;
        let mut input = String::new();
        for stage in command.split(" | ") {
            let words = words(stage);
            let (program, args) = words
                .split_first()
                .ok_or("an empty command in a RUN line")?;
            let built = crate::toolchain::exe_path(dialect_bin, program);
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

/// `quoted` returns `path` as one word of a RUN line.
fn quoted(path: &Path) -> String {
    format!("\"{}\"", crate::shown(path))
}

/// `words` returns the words of `command`, one of a RUN line. A blank splits two
/// words. A word that starts with a double quote runs to the next double quote,
/// blanks included, and the two quote characters are dropped: a pass names the
/// options of the pass in one such word, which is the shape that the generator
/// hands to `sortnet-opt` (`generation::pipeline_run`). An unterminated quote ends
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
    use std::path::Path;

    use super::{quoted, substituted, words};

    /// The path of a test file stays one word, also in a folder with a blank in the name.
    #[test]
    fn a_path_with_a_blank_stays_one_word_of_a_run_line() {
        let file = quoted(Path::new("my clones/test.mlir"));
        let command =
            substituted("FileCheck %s --check-prefix=A", |_| Some(file.as_str())).unwrap();
        assert_eq!(
            words(&command),
            ["FileCheck", "my clones/test.mlir", "--check-prefix=A"]
        );
    }

    /// A RUN line takes the text of the whole name behind `%`, also where the name of another
    /// feature set opens the name, and a name without a text is an error.
    #[test]
    fn a_run_line_takes_the_text_of_the_whole_name() {
        let text_of = |name: &str| match name {
            "s" => Some("a.mlir"),
            "llc-avx512" => Some("llc -one"),
            "llc-avx512fp16" => Some("llc -two"),
            _ => None,
        };
        let run = |command| substituted(command, text_of);
        assert_eq!(
            run("opt %s | %llc-avx512"),
            Ok("opt a.mlir | llc -one".into())
        );
        assert_eq!(run("%llc-avx512fp16 -o -"), Ok("llc -two -o -".into()));
        assert!(run("%llc-avx521").is_err());
    }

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
                r#"sortnet-opt %s "--sortnet-to-vector=register-bits=512 share-select-masks=shared""#
            ),
            [
                "sortnet-opt",
                "%s",
                "--sortnet-to-vector=register-bits=512 share-select-masks=shared"
            ]
        );
        assert_eq!(
            words(r#"  llc "-O3 -mcpu=x86-64-v4" out "#),
            ["llc", "-O3 -mcpu=x86-64-v4", "out"]
        );
        assert!(words("   ").is_empty());
    }
}
