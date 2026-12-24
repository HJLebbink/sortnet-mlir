//! `fixtures` holds the catalogs that the tests of `cargo xtask` read. Building a
//! family means reading `data/` and proving every network a construction appends,
//! which is the work a test would otherwise pay for a second time. Each family
//! stands in one [`LazyLock`], so a test run builds the family once, on the
//! first call, and every later call borrows the value of the first call.
//!
//! A test that changes a catalog keeps a copy of the catalog: the test calls the
//! builder of [`crate::catalog`] directly, as the tests of a hand-made function do.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use crate::catalog::{self, Element, Function, Order, Variant};
use crate::generation::FeatureSet;

/// `root` returns the repository root, which holds the `data/` folder that the
/// tests read networks from.
pub(crate) fn root() -> &'static Path {
    static ROOT: LazyLock<PathBuf> = LazyLock::new(crate::repository_root);
    ROOT.as_path()
}

// The families of the catalog, each built once per test run. The builders prove
// every network that a builder constructs, so the work stands here rather than in
// the test that reads the family.
static SORTS: LazyLock<Vec<Function>> = LazyLock::new(|| built(catalog::functions(&mut inputs())));
static KEY_VALUES: LazyLock<Vec<Function>> =
    LazyLock::new(|| built(catalog::kv_functions(&mut inputs())));
static TOPKS: LazyLock<Vec<Function>> =
    LazyLock::new(|| built(catalog::topk_functions(&mut inputs())));
static TOPK_CHECKS: LazyLock<Vec<Function>> =
    LazyLock::new(|| built(catalog::topk_check_functions(&mut inputs())));
static TOPK_KEY_VALUES: LazyLock<Vec<Function>> =
    LazyLock::new(|| built(catalog::topk_kv_functions(&mut inputs())));
static STABLE_KEY_VALUES: LazyLock<Vec<Function>> =
    LazyLock::new(|| built(catalog::stable_kv_functions(&mut inputs())));
static GPUS: LazyLock<Vec<Function>> = LazyLock::new(|| built(catalog::gpu_functions(root())));
static MERGES: LazyLock<Vec<Function>> = LazyLock::new(|| built(catalog::merge_functions()));

/// `inputs` returns the networks and the caches a family builder reads, for a test
/// that builds one family of the catalog a second time.
pub(crate) fn inputs() -> catalog::Inputs {
    catalog::Inputs::new(root()).expect("data/ holds the networks the catalog reads")
}

/// `built` unwraps what a family builder answers. A family that will not build
/// means a file of `data/` that cannot be read, which no test can fix.
fn built(functions: Result<Vec<Function>, String>) -> Vec<Function> {
    functions.expect("data/ holds the networks the catalog reads")
}

/// `at_feature_set` returns the CPU feature set of `function` named `name`, beside the
/// candidate networks the function has there. The order of
/// [`crate::generation::FEATURE_SETS`] is the order of [`Function::feature_sets`] and
/// so of [`Function::candidates`], so a test that counts the entries of the two
/// lists instead of naming a feature set reads the listings of another feature set
/// as soon as a row of the table moves.
pub(crate) fn at_feature_set<'a>(
    function: &'a Function,
    name: &str,
) -> (&'static FeatureSet, &'a [Variant]) {
    let at = function
        .feature_sets()
        .iter()
        .position(|feature_set| feature_set.name == name)
        .unwrap_or_else(|| {
            panic!(
                "{} builds nothing at the {name} feature set",
                function.symbol
            )
        });
    (function.feature_sets()[at], &function.candidates()[at])
}

/// `find` returns the function named `symbol`.
pub(crate) fn find<'a>(functions: &'a [Function], symbol: &str) -> &'a Function {
    functions
        .iter()
        .find(|function| function.symbol == symbol)
        .unwrap_or_else(|| panic!("the catalog has no function {symbol}"))
}

/// `descending_twin` returns the descending function of `functions` that sorts the types and
/// the count of values of the ascending `function`.
pub(crate) fn descending_twin<'a>(functions: &'a [Function], function: &Function) -> &'a Function {
    let facts = |function: &Function| (function.element(), function.carried(), function.length());
    functions
        .iter()
        .find(|other| other.order == Order::Descending && facts(other) == facts(function))
        .unwrap_or_else(|| panic!("{} has no descending twin", function.symbol))
}

/// `first_at` returns the first candidate network of `function` at the CPU feature
/// set named `name`: the network of the rule of design decision D1, which the run
/// lists before the candidate networks of design decision D22.
pub(crate) fn first_at<'a>(function: &'a Function, name: &str) -> &'a Variant {
    &at_feature_set(function, name).1[0]
}

/// `sorts` returns the sort family of design decision D15: one function per length
/// that `data/` holds a network for, per element type and per end of the order,
/// with the candidate networks of design decision D22.
pub(crate) fn sorts() -> &'static [Function] {
    &SORTS
}

/// `drop_in_plan` returns the answer of the picker of design decision D21 of the run that
/// wrote `generated/`: the size each length of each type goes to. The release rule, the
/// checks of the listing folder and the package all read one answer for the sizes
/// that a dispatcher of the drop-in sort calls, which are the modelled cycles
/// `cargo xtask package` reads too (design decisions D21 and D25).
#[cfg(test)]
pub(crate) fn drop_in_plan() -> &'static crate::bindings::DropInPlan {
    static PLAN: LazyLock<crate::bindings::DropInPlan> = LazyLock::new(|| {
        let cycles = crate::generation::modelled_cycles_of_last_run()
            .expect("cargo xtask gen wrote the instruction counts a package reads");
        crate::bindings::DropInPlan::of(sorts(), &cycles)
            .expect("every masked listing of the sort family holds a modelled row")
    });
    &PLAN
}

/// `key_values` returns the key-value family of design decision D18, which moves a
/// value beside every key that the family sorts.
pub(crate) fn key_values() -> &'static [Function] {
    &KEY_VALUES
}

/// `topks` returns the top-k family of design decision D24, which keeps the `k`
/// largest values of an array on the last `k` positions of the array.
pub(crate) fn topks() -> &'static [Function] {
    &TOPKS
}

/// `topk_checks` returns the two shapes the parameter check of
/// `crates/sort-functions/sortnet-mlir/tests/topk.rs` builds beside the rows of the family table.
pub(crate) fn topk_checks() -> &'static [Function] {
    &TOPK_CHECKS
}

/// `topk_key_values` returns the family that keeps the `k` largest values and the
/// values beside the keys (design decisions D24 and D18).
pub(crate) fn topk_key_values() -> &'static [Function] {
    &TOPK_KEY_VALUES
}

/// `stable_key_values` returns the stable key-value family of design decision D18: a
/// value leaves beside the key that entered beside the value, a promise that the
/// carried form of [`key_values`] does not make.
pub(crate) fn stable_key_values() -> &'static [Function] {
    &STABLE_KEY_VALUES
}

/// `gpus` returns the GPU kernel family of design decision D11: one kernel per case
/// that the `--sortnet-to-gpu` pass answers.
pub(crate) fn gpus() -> &'static [Function] {
    &GPUS
}

/// `merges` returns the merge family: the functions of Batcher's odd-even merge of
/// two sorted parts, where a construction proves the network rather than a file of
/// `data/`. The family reads no network of `data/`.
pub(crate) fn merges() -> &'static [Function] {
    &MERGES
}

/// `cpu_families` returns every family of the catalog with CPU listings.
pub(crate) fn cpu_families() -> [&'static [Function]; 7] {
    [
        sorts(),
        topks(),
        topk_checks(),
        key_values(),
        stable_key_values(),
        topk_key_values(),
        merges(),
    ]
}

/// `arms` returns the arms of the picker of the drop-in sort of the type `name` in
/// `order`, read from `text`, the Rust text of the dispatchers: the first length of
/// an arm, the last length of the arm, and the size that the arm calls.
pub(crate) fn arms(text: &str, name: &str, order: Order) -> Vec<(u16, u16, u16)> {
    let head = format!("        (Order::{}, ", order.variant());
    let called = format!("=> sort_{name}_");
    let mut arms = Vec::new();
    for line in text
        .lines()
        .filter(|line| line.starts_with(&head) && line.contains(&called))
    {
        let (pattern, call) = line.split_once("=>").expect("an arm of a picker");
        let pattern = pattern[head.len()..].trim_end().trim_end_matches(')');
        let (first, last) = match pattern.split_once("..=") {
            Some((first, last)) => (
                first.parse().expect("the first of an arm"),
                last.parse().expect("the last of an arm"),
            ),
            None => (
                pattern.parse().expect("a length of an arm"),
                pattern.parse().expect("a length of an arm"),
            ),
        };
        let size = call
            .trim()
            .strip_prefix(&format!("sort_{name}_"))
            .and_then(|rest| rest.split('(').next())
            .and_then(|size| size.parse().ok())
            .unwrap_or_else(|| panic!("{} calls no size: {line}", name));
        arms.push((first, last, size));
    }
    arms
}

/// `called_sizes` returns the sizes that the arms of the dispatcher `text` call for `element`,
/// in both orders.
pub(crate) fn called_sizes(text: &str, element: Element) -> BTreeSet<u16> {
    Order::ALL
        .into_iter()
        .flat_map(|order| arms(text, element.name(), order))
        .map(|(_, _, size)| size)
        .collect()
}

/// `temp_folder` returns a folder of the system's temporary folder for one test,
/// named `<prefix>-<name>`, with what an earlier run of the test left there
/// removed. The folder does not exist yet, so a test can check that the code under
/// test makes the folder or leaves the folder absent.
pub(crate) fn temp_folder(prefix: &str, name: &str) -> PathBuf {
    let folder = std::env::temp_dir().join(format!("{prefix}-{name}"));
    let _ = std::fs::remove_dir_all(&folder);
    folder
}
