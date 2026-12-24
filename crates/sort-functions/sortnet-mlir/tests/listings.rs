//! Checks on the text of the generated listings. A listing calls no function that the target
//! lacks, and an Arm listing names only registers and instructions that the token of the feature
//! set proves. The test `each_folder_holds_exactly_the_listings_that_a_run_writes` of xtask
//! checks which listings exist.

use std::collections::BTreeSet;
use std::path::Path;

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

/// `each_instruction` hands `each` every instruction line of every listing of `feature_set`,
/// beside the name of the listing. The line of an instruction starts with a blank, and the
/// first word of the line, the mnemonic, is lowercase (`xtask/src/counts.rs`).
fn each_instruction(feature_set: &str, mut each: impl FnMut(&str, &str)) {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../generated/asm")
        .join(feature_set);
    let mut listings = 0;
    for entry in std::fs::read_dir(&folder).expect("the listing folder is readable") {
        let path = entry.expect("a readable folder entry").path();
        if path.extension().is_none_or(|extension| extension != "s") {
            continue;
        }
        listings += 1;
        let name = path
            .file_name()
            .expect("a listing has a name")
            .to_string_lossy();
        let text = std::fs::read_to_string(&path).expect("the listing is readable");
        for line in text.lines().filter(|line| line.starts_with([' ', '\t'])) {
            if mnemonic(line).starts_with(|c: char| c.is_ascii_lowercase()) {
                each(&name, line);
            }
        }
    }
    assert!(listings > 0, "{} holds no listing", folder.display());
}

/// The first word of an instruction line.
fn mnemonic(line: &str) -> &str {
    line.split_whitespace().next().unwrap_or_default()
}

/// `refuse` fails with every instruction of `feature_set` that `wrong` picks, behind `what`.
fn refuse(what: &str, feature_set: &str, wrong: impl Fn(&str) -> bool) {
    let mut lines = Vec::new();
    each_instruction(feature_set, |listing, line| {
        if wrong(line) {
            lines.push(format!("{listing}: {line}"));
        }
    });
    assert!(
        lines.is_empty(),
        "{what} in {feature_set}:\n{}",
        lines.join("\n")
    );
}

/// `names_sve_register` tells whether `line` names an SVE vector register
/// (`z0.s`) or a predicate register (`p0` or `p2.s`), which only an SVE CPU
/// reads.
fn names_sve_register(line: &str) -> bool {
    line.split([' ', '\t', ',', '{', '}', '[', ']', '('])
        .any(|word| {
            word.strip_prefix(['z', 'p'])
                .is_some_and(|rest| rest.starts_with(|c: char| c.is_ascii_digit()))
        })
}

/// A listing may call only `__chkstk`, the stack probe of a frame above one
/// page: Windows provides the probe, and the core crate
/// (`crates/sort-functions/sortnet-mlir-core/src/lib.rs`) defines the probe for Linux. A call of
/// any other function would not link on one of the two systems.
#[test]
fn every_call_in_an_x86_listing_is_the_stack_probe() {
    for feature_set in X86_SETS {
        refuse("a call of another function", feature_set, |line| {
            let mut words = line.split_whitespace();
            words.next() == Some("call") && words.next() != Some("__chkstk")
        });
    }
}

/// An AArch64 listing calls no function at all: `llc` builds the whole frame in
/// the prologue, so there is no stack probe to call, and a call of a runtime
/// helper would have no symbol to link inside a `global_asm!` unit.
#[test]
fn an_arm_listing_calls_no_function() {
    for feature_set in ARM_SETS {
        refuse("a call", feature_set, |line| {
            matches!(mnemonic(line), "bl" | "blr")
        });
    }
}

/// The NEON feature set is built for the baseline AArch64 CPU, and the NEON token
/// proves no SVE feature, so a NEON listing may name no SVE register.
#[test]
fn a_neon_listing_names_no_sve_register() {
    refuse("an SVE register", "neon", names_sve_register);
}

/// An SVE2 listing leaves the baseline only where the SVE2 token proves the leave: every
/// mnemonic that no NEON listing uses names an SVE register, or scales by the
/// vector length (`addvl`), which is the SVE feature that the token tests.
#[test]
fn an_sve2_listing_leaves_the_baseline_only_where_the_token_proves_it() {
    let mut baseline = BTreeSet::new();
    each_instruction("neon", |_, line| {
        if !baseline.contains(mnemonic(line)) {
            baseline.insert(mnemonic(line).to_string());
        }
    });
    refuse(
        "an instruction that is neither baseline nor SVE2",
        "sve2",
        |line| {
            let word = mnemonic(line);
            !(baseline.contains(word) || names_sve_register(line) || word.ends_with("vl"))
        },
    );
}
