//! Checks on the text of the generated listings. A listing calls no function that the target
//! lacks, and an Arm listing names only registers and instructions that the token of the feature
//! set proves. The test `each_folder_holds_exactly_the_listings_that_a_run_writes` of xtask
//! checks which listings exist.

use std::path::{Path, PathBuf};

/// The names of the CPU feature sets, one array per instruction set. `cargo xtask gen` writes
/// the arrays from the table that the listings come from.
#[allow(dead_code)]
mod feature_sets {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../../generated/rust/feature_set_names.rs"
    ));
}

use feature_sets::{ARM_SETS, X86_SETS};

fn listing_dir(feature_set: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../generated/asm")
        .join(feature_set)
}

/// The path of every listing of a feature set, beside the file stem of the listing without
/// the feature set name after the stem, in the order of the stems.
fn listing_paths(feature_set: &str) -> Vec<(String, PathBuf)> {
    let mut paths: Vec<(String, PathBuf)> = std::fs::read_dir(listing_dir(feature_set))
        .expect("the listing folder is readable")
        .map(|entry| entry.expect("a readable folder entry").path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "s"))
        .map(|path| {
            let name = path.file_stem().unwrap().to_string_lossy().into_owned();
            (name.rsplit_once('_').unwrap().0.to_string(), path)
        })
        .collect();
    paths.sort();
    assert!(
        !paths.is_empty(),
        "generated/asm/{feature_set} holds no listing"
    );
    paths
}

/// Every listing of a feature set, as the file stem of [`listing_paths`] and the text.
fn listings(feature_set: &str) -> impl Iterator<Item = (String, String)> {
    listing_paths(feature_set).into_iter().map(|(name, path)| {
        let text = std::fs::read_to_string(&path).expect("the listing is readable");
        (name, text)
    })
}

/// The instruction lines of one listing text: a line that starts with a blank
/// and whose first word is lowercase, which is how `xtask/src/counts.rs` picks
/// an instruction out of a listing.
fn instructions(text: &str) -> impl Iterator<Item = &str> {
    text.lines().filter(|line| {
        line.starts_with([' ', '\t'])
            && line
                .split_whitespace()
                .next()
                .is_some_and(|word| word.starts_with(|c: char| c.is_ascii_lowercase()))
    })
}

/// The first word of an instruction line: the mnemonic of the instruction.
fn mnemonic(line: &str) -> &str {
    line.split_whitespace().next().unwrap_or_default()
}

/// `names_sve_register` tells whether `line` names an SVE vector register
/// (`z0.s`) or a predicate register (`p0` or `p2.s`), which only an SVE CPU
/// reads.
fn names_sve_register(line: &str) -> bool {
    line.split([' ', '\t', ',', '{', '}', '[', ']', '('])
        .filter(|word| word.len() > 1)
        .any(|word| {
            word.strip_prefix(['z', 'p'])
                .is_some_and(|rest| rest.starts_with(|c: char| c.is_ascii_digit()))
        })
}

/// A listing may call only `__chkstk`, the stack probe of a frame above one
/// page: Windows provides the probe, and the core crate
/// (`crates/sort-functions/sortnet-mlir-core/src/lib.rs`) defines the probe for Linux. A call of
/// any other
/// function would not link on one of the two systems.
#[test]
fn every_call_in_an_x86_listing_is_the_stack_probe() {
    let mut calls = Vec::new();
    for feature_set in X86_SETS {
        for (name, text) in listings(feature_set) {
            for (number, line) in call_lines(&text) {
                if callee(&line) != Some("__chkstk") {
                    calls.push(format!("{name}.s:{number}: {line}"));
                }
            }
        }
    }
    assert!(
        calls.is_empty(),
        "calls of other functions:\n{}",
        calls.join("\n")
    );
}

/// An AArch64 listing calls no function at all: `llc` builds the whole frame in
/// the prologue, so there is no stack probe to call, and a call of a runtime
/// helper would have no symbol to link inside a `global_asm!` unit.
#[test]
fn an_arm_listing_calls_no_function() {
    let mut calls = Vec::new();
    for feature_set in ARM_SETS {
        for (name, text) in listings(feature_set) {
            for (number, line) in call_lines(&text) {
                calls.push(format!("{name}.s:{number}: {line}"));
            }
        }
    }
    assert!(
        calls.is_empty(),
        "a call in an AArch64 listing:\n{}",
        calls.join("\n")
    );
}

/// `call_lines` returns the number of every line of `text` that makes a call, counting the
/// lines from one, and the code of the line: `call` at x86, `bl` or `blr` at AArch64.
fn call_lines(text: &str) -> Vec<(usize, String)> {
    text.lines()
        .enumerate()
        .map(|(number, line)| {
            // Everything after `#` or `//` is a comment to the assembler.
            let code = line.split('#').next().unwrap_or_default();
            let code = code.split("//").next().unwrap_or_default();
            (number + 1, code.trim().to_string())
        })
        .filter(|(_, code)| {
            matches!(
                code.split_whitespace().next().unwrap_or_default(),
                "call" | "bl" | "blr"
            )
        })
        .collect()
}

/// `callee` returns the name that a call line calls, or `None` for a line that calls
/// nothing.
fn callee(code: &str) -> Option<&str> {
    let mut words = code.split_whitespace();
    match words.next()? {
        "call" | "bl" | "blr" => words.next(),
        _ => None,
    }
}

/// The NEON feature set is built for the baseline AArch64 CPU, and the NEON token
/// proves no SVE feature, so a NEON listing may name no SVE register.
#[test]
fn a_neon_listing_names_no_sve_register() {
    let mut named = Vec::new();
    for (name, text) in listings("neon") {
        for line in instructions(&text) {
            if names_sve_register(line) {
                named.push(format!("{name}.s: {line}"));
            }
        }
    }
    assert!(
        named.is_empty(),
        "an SVE register in a NEON listing needs a CPU the token does not prove:\n{}",
        named.join("\n")
    );
}

/// An SVE2 listing leaves the baseline only where the SVE2 token proves the leave: every
/// mnemonic that no NEON listing uses names an SVE register, or scales by the
/// vector length (`addvl`), which is the SVE feature that the token tests.
#[test]
fn an_sve2_listing_leaves_the_baseline_only_where_the_token_proves_it() {
    let mut neon_mnemonics = std::collections::BTreeSet::new();
    for (_, text) in listings("neon") {
        neon_mnemonics.extend(instructions(&text).map(|line| mnemonic(line).to_string()));
    }
    let mut unproven = Vec::new();
    for (name, text) in listings("sve2") {
        for line in instructions(&text) {
            let name_of_mnemonic = mnemonic(line);
            if neon_mnemonics.contains(name_of_mnemonic) || names_sve_register(line) {
                continue;
            }
            if !name_of_mnemonic.ends_with("vl") {
                unproven.push(format!("{name}.s: {line}"));
            }
        }
    }
    assert!(
        unproven.is_empty(),
        "an instruction that is neither baseline nor SVE2:\n{}",
        unproven.join("\n")
    );
}
