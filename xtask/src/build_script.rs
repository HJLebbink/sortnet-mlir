//! The build script of every crate that gates a call to a generated listing on the build
//! target, which `cargo xtask gen` writes into `crates/<crate>/build.rs`. A published crate
//! reads no file outside its own folder, so each script holds its own copy of the rule, and
//! the scripts stay checked in because a clone builds its crates before anyone runs
//! `cargo xtask gen`. A test below fails while a checked-in script is not the text this module
//! writes, which is what keeps the two the same.
//!
//! A script is its header, the shared sources it needs and its own program, unchanged and in
//! that order, so two scripts of one kind differ in their header alone. The program stands
//! once per kind of script in the Rust files of `xtask/src/build_script/`; this module writes
//! the header, which answers for one row of [`generation`] or for one crate. The rule that
//! names the target whose assembler takes the listings of an instruction set stands once in
//! [`ASM_CFG`], and a build script sets a `cfg` for its own crate alone, which is why each of
//! those crates carries a script of its own.

use std::path::PathBuf;

use crate::generation::{Arch, FEATURE_SETS, FeatureSet, delegate_row};
use crate::listing;
use crate::release::packaged_feature_sets;

/// The program every feature set script carries.
const PROGRAM: &str = include_str!("build_script/program.rs");

/// The rule that names the target whose assembler takes the listings of an instruction set,
/// with the two `cfg` names that carry that answer into a crate. Every script carries it.
const ASM_CFG: &str = include_str!("build_script/asm_cfg.rs");

/// The shared answer to where the generated files lie.
const GENERATED_DIR: &str = include_str!("build_script/generated_dir.rs");

/// The shared answer to how the listings of a CPU feature set become the one unit that crate,
/// or the one package, assembles.
const UNIT: &str = include_str!("build_script/unit.rs");

/// The shared check of the stamp that names the run which wrote the generated files, and the
/// shared copy of one of them into `OUT_DIR`.
const GENERATED_STAMP: &str = include_str!("build_script/generated_stamp.rs");

/// The program of the crate of the drop-in sort, which copies the dispatchers.
const DROPIN_PROGRAM: &str = include_str!("build_script/sortnet_program.rs");

/// The program of the test kit, which copies the table of the CPU feature sets.
const TESTKIT_PROGRAM: &str = include_str!("build_script/testkit_program.rs");

/// The program of the benchmark, which builds the two libraries it times beside.
const BENCH_PROGRAM: &str = include_str!("build_script/bench_program.rs");

/// The program of a crate that reads no generated file and needs the two `cfg` names alone.
const ASM_ONLY_PROGRAM: &str = include_str!("build_script/asm_cfg_program.rs");

// The items above hold the files below as text. These keep the same files out of the build
// with a condition that never holds, which leaves them to the formatter and to a reader.
#[cfg(any())]
#[path = "build_script/asm_cfg.rs"]
mod asm_cfg;
#[cfg(any())]
#[path = "build_script/asm_cfg_program.rs"]
mod asm_cfg_program;
#[cfg(any())]
#[path = "build_script/bench_program.rs"]
mod bench_program;
#[cfg(any())]
#[path = "build_script/generated_dir.rs"]
mod generated_dir;
#[cfg(any())]
#[path = "build_script/generated_stamp.rs"]
mod generated_stamp;
#[cfg(any())]
#[path = "build_script/program.rs"]
mod program;
#[cfg(any())]
#[path = "build_script/sortnet_program.rs"]
mod sortnet_program;
#[cfg(any())]
#[path = "build_script/testkit_program.rs"]
mod testkit_program;
#[cfg(any())]
#[path = "build_script/unit.rs"]
mod unit;

/// The shared answer to where the generated files lie, compiled for the tests, which run the
/// rule on a crate folder of their own. The script of a crate calls the rule as a sibling of
/// its `main`, so the item stays private there, and `folder` hands it to the test of the rule,
/// which sits outside this module.
#[cfg(test)]
mod generated_dir_rule {
    include!("build_script/generated_dir.rs");

    /// `folder` returns what `generated_dir` answers for a crate whose folder is `manifest`.
    pub(crate) fn folder(manifest: &std::path::Path, probe: Option<&str>) -> std::path::PathBuf {
        generated_dir(manifest, probe)
    }
}

/// The column a comment of a generated script breaks at.
const DOC_WIDTH: usize = 86;

/// A build script of a crate that is not one CPU feature set: where it sits, the `//!` comment
/// it opens with, the shared sources of `xtask/src/build_script/` it reads besides [`ASM_CFG`],
/// the program it carries, and whether the script also holds the items of the one package of the
/// release. A source reaches a whole script at once, so a script never carries an item it leaves
/// unused.
struct Script {
    path: &'static str,
    doc: &'static str,
    shared: &'static [&'static str],
    program: &'static str,
    package: bool,
}

/// The build scripts of the crates that are not of one CPU feature set.
const SCRIPTS: [Script; 5] = [
    Script {
        path: "crates/sort-functions/sortnet-mlir/build.rs",
        doc: DROPIN_DOC,
        shared: &[GENERATED_DIR, GENERATED_STAMP, UNIT],
        program: DROPIN_PROGRAM,
        package: true,
    },
    Script {
        path: "crates/tools/sortnet-testkit/build.rs",
        doc: TESTKIT_DOC,
        shared: &[GENERATED_DIR],
        program: TESTKIT_PROGRAM,
        package: false,
    },
    Script {
        path: "crates/tools/sortnet-bench/build.rs",
        doc: BENCH_DOC,
        shared: &[],
        program: BENCH_PROGRAM,
        package: false,
    },
    Script {
        path: "crates/tools/sortnet-select/build.rs",
        doc: SELECT_DOC,
        shared: &[],
        program: ASM_ONLY_PROGRAM,
        package: false,
    },
    Script {
        path: "crates/sort-functions/sortnet-mlir-core/build.rs",
        doc: CORE_DOC,
        shared: &[],
        program: ASM_ONLY_PROGRAM,
        package: false,
    },
];

/// `scripts` returns every build script `cargo xtask gen` writes, as a path under the
/// repository root beside the text it writes there.
pub(crate) fn scripts() -> Vec<(PathBuf, String)> {
    let mut out: Vec<(PathBuf, String)> = FEATURE_SETS
        .iter()
        .map(|row| (script_path(row), script(row)))
        .collect();
    out.extend(
        SCRIPTS
            .iter()
            .map(|job| (PathBuf::from(job.path), extra_script(job))),
    );
    out
}

/// `script_path` returns the path of the build script of `row`. The crate of a feature set
/// takes its name, as the `include` list of its `Cargo.toml` spells it.
fn script_path(row: &FeatureSet) -> PathBuf {
    PathBuf::from(format!(
        "crates/sort-functions/sortnet-mlir-{}/build.rs",
        row.name
    ))
}

/// `script` returns the whole text of the build script of `row`.
fn script(row: &FeatureSet) -> String {
    let stand_in = delegate_row(row);
    joined(&[
        &banner(&format!(
            "Generated by cargo xtask gen from the row of the {} feature set of \
             `xtask/src/generation/feature_sets.rs`. Do not edit by hand.",
            row.title
        )),
        &module_comment(row, stand_in),
        &constants(row, stand_in),
        ASM_CFG,
        GENERATED_DIR,
        GENERATED_STAMP,
        UNIT,
        PROGRAM,
    ])
}

/// `extra_script` returns the whole text of one of the build scripts of [`SCRIPTS`].
fn extra_script(job: &Script) -> String {
    let banner = banner(
        "Generated by cargo xtask gen from the sources of `xtask/src/build_script/`. \
         Do not edit by hand.",
    );
    let doc = wrapped(job.doc, "//! ");
    let constants = if job.package {
        packaged_constants()
    } else {
        String::new()
    };
    let mut parts: Vec<&str> = vec![banner.as_str(), doc.as_str(), ASM_CFG];
    if !constants.is_empty() {
        parts.push(constants.as_str());
    }
    parts.extend_from_slice(job.shared);
    parts.push(job.program);
    joined(&parts)
}

/// `banner` returns the comment that opens a script and names the run that wrote it.
fn banner(text: &str) -> String {
    wrapped(text, "// ")
}

/// `joined` returns the parts of a script as one text: each with the blank lines its end
/// carries removed, one blank line between two of them, and the newline that ends a file after
/// the last.
fn joined(parts: &[&str]) -> String {
    let mut out = String::new();
    for part in parts {
        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str(part.trim_end_matches('\n'));
        out.push('\n');
    }
    out
}

/// `module_comment` returns the `//!` comment a script opens with: what the script does with
/// the listings of its feature set, where it reads them from, and which lines of a listing the
/// assembler of the target rejects.
fn module_comment(row: &FeatureSet, stand_in: Option<&'static FeatureSet>) -> String {
    let decisions = match row.arch {
        Arch::X86 => "(design decision D6, step 4)",
        Arch::Arm => {
            "(design decision D6, step 4, and design decision D23 for the Arm feature sets)"
        }
    };
    let mut out = wrapped(
        &format!(
            "Joins the generated listings of the {} feature set of the build target from \
             `generated/asm/{}/`, in file name order, into one file in `OUT_DIR`, which \
             `src/asm.rs` assembles {}. It also copies into `OUT_DIR` the bindings of the \
             feature set, `generated/rust/{}.rs`, which the same module includes.",
            row.title, row.name, decisions, row.name
        ),
        "//! ",
    );
    out.push_str(SEPARATOR);
    out.push_str(PARA_GENERATED_ROOT);
    if let Some(other) = stand_in {
        out.push_str(SEPARATOR);
        out.push_str(&wrapped(
            &format!(
                "`cargo xtask gen` keeps the {} listing of a form only where `llvm-mca` \
                 models it with fewer cycles per call than the {} listing of that form, so \
                 the method of a form without one calls the {} listing (design decision D23). \
                 The unit holds those listings too, so the crate needs no other feature set \
                 crate to link. The {} crate defines the same symbols in its own unit, which \
                 holds the strong copies, and the linker keeps one of the two.",
                row.title, other.title, other.title, other.title
            ),
            "//! ",
        ));
    }
    out.push_str(SEPARATOR);
    out.push_str(match row.arch {
        Arch::X86 => PARA_COFF,
        Arch::Arm => PARA_SEH,
    });
    out.push('\n');
    out
}

/// The line that separates two paragraphs of a comment.
const SEPARATOR: &str = "//!\n";

/// `constants` returns the items a script opens with, before the program. The program reads
/// these and nothing else that names a feature set.
fn constants(row: &FeatureSet, stand_in: Option<&'static FeatureSet>) -> String {
    let mut out = String::new();
    out.push_str(&wrapped(
        "The CPU feature set whose listings and bindings the crate holds: the folder of \
         listings it reads, the bindings file it copies, and the unit this script writes.",
        "/// ",
    ));
    out.push_str(&format!(
        "const FEATURE_SET: &str = {};\n\n",
        quoted(row.name)
    ));
    out.push_str(&wrapped(
        &match stand_in {
            Some(_) => format!(
                "The feature set whose listing a method of the `{}` token calls when the \
                 form has no listing of its own: every CPU with {} has Advanced SIMD, \
                 because {} is an Armv9 feature and Armv9 includes it (design decision D23).",
                row.token, row.title, row.title
            ),
            None => format!(
                "The feature set whose listing a method of the `{}` token calls when the \
                 form has no listing of its own; the folder of this feature set holds one \
                 of every form it builds, so none stands in.",
                row.token
            ),
        },
        "/// ",
    ));
    out.push_str(&format!(
        "const DELEGATE_SET: Option<&str> = {};\n\n",
        match stand_in {
            Some(other) => format!("Some({})", quoted(other.name)),
            None => "None".to_string(),
        }
    ));
    out.push_str(&wrapped(
        &match stand_in {
            Some(_) => format!(
                "The assembler directive that turns {} on: rustc reads a `global_asm!` \
                 unit with the crate's own target features, and the crate builds for the \
                 baseline AArch64 CPU, which has no {}.",
                row.title, row.title
            ),
            None => format!(
                "The assembler directive that turns on an extension the crate's own \
                 target features do not name. The listings of the {} feature set ask the \
                 assembler for no extension beside their own lines, so this is empty.",
                row.title
            ),
        },
        "/// ",
    ));
    let extension = arch_extension(row).unwrap_or_default();
    out.push_str(&format!(
        "const ARCH_EXTENSION: &str = {};\n\n",
        quoted(&extension)
    ));
    let asm = match row.arch {
        Arch::X86 => "Asm::X86",
        Arch::Arm => "Asm::Arm",
    };
    out.push_str(&wrapped(
        "The instruction set whose listings this crate assembles, as the row this script \
         is written from names it. `Asm` holds the target that runs them, and `main` \
         writes no unit where that target does not.",
        "/// ",
    ));
    out.push_str(&format!("const ASM_TARGET: Asm = {asm};\n\n"));
    out.push_str(&section_consts());
    out
}

/// The `//!` comment of the script of the crate of the drop-in sort, which copies the dispatchers
/// and, in a package, assembles the listings of the package too.
const DROPIN_DOC: &str = "Copies the generated files of the drop-in sort of design decision D21 \
into `OUT_DIR`, which `src/dropin.rs` and `src/kvdropin.rs` include: the dispatcher of the sort \
beside the list of the element types it sorts, and the two of the key-value sort beside the list \
of the key and value pairs it sorts. In a package it also writes one unit and copies one \
bindings file per CPU feature set of the package whose target runs here, because the package \
compiles the sources of the feature set crates as modules of the package, which leaves their \
listings to this crate to assemble (design decision D25). The dispatchers call the drop-in entry \
points those modules define, and the folder this script reads holds every listing of the run that \
wrote them, so the methods the dispatchers name are there to link.";

/// The `//!` comment of the script of the test kit.
const TESTKIT_DOC: &str = "`build.rs` copies the table of the CPU feature sets into \
`OUT_DIR`, where the module `offer` includes it. `cargo xtask gen` writes \
`generated/rust/offer_table.rs` from the rows of `xtask/src/generation/feature_sets.rs`, and the program \
that writes that file builds this crate, so it cannot read a table that no run has written \
yet. While the file is missing, this script writes the table that `NO_TABLE` names, which \
names no CPU feature set: the items of this crate that the generator needs stay intact, \
and a check that asks for a feature set stops the build with its message.";

/// The `//!` comment of the script of the benchmark, which builds two C++ libraries.
const BENCH_DOC: &str = "Compiles Intel's x86-simd-sort, through `cpp/xss.cpp`, for the \
AVX-512 feature set of the benchmark (design decision D9), and Google Highway's VQSort, \
through `cpp/vqsort.cpp`, for the two Arm feature sets of design decision D23.";

/// The `//!` comment of a script that hands its crate the two `cfg` names and reads no
/// generated file, of the crate that times the candidate listings.
const SELECT_DOC: &str = "Hands this crate the two `cfg` names that say whose listings the \
build target assembles, which the timing rows of `src/lib.rs` read before they name a \
candidate. `Asm` holds that rule once for every crate that asks it, and a name that answers \
to no instruction set is a compile error rather than a run that times no row.";

/// The `//!` comment of the same script, of the crate that defines the stack probe the
/// listings call.
const CORE_DOC: &str = "Hands this crate the two `cfg` names that say whose listings the \
build target assembles, which the module of the stack probe the listings call reads before \
it defines that routine. `Asm` holds that rule once for every crate that asks it.";

/// `section_consts` returns the two spellings of the line that opens one function in a
/// section of its own and the flags and the end an ELF assembler reads behind the name of the
/// section. [`listing`] writes its section lines from the same three constants, so a listing
/// of `llc` and the line a script writes for it cannot stop answering each other.
fn section_consts() -> String {
    let mut out = String::new();
    out.push_str(&wrapped(
        "The start of the line that opens one function in a section of its own, as the \
         COFF assembler spells it. `llc` lowers the x86 listings for Windows, so those \
         listings carry this line; an Arm listing comes from an ELF triple and holds \
         none.",
        "/// ",
    ));
    out.push_str(&format!(
        "const COFF_SECTION: &str = {};\n\n",
        quoted(listing::COFF_SECTION)
    ));
    out.push_str(&wrapped(
        "The start of the same line in the spelling an ELF assembler reads. The name of \
         the function follows it, because the linker takes that symbol as the root of \
         the section it keeps or discards.",
        "/// ",
    ));
    out.push_str(&format!(
        "const ELF_SECTION: &str = {};\n\n",
        quoted(listing::ELF_SECTION)
    ));
    out.push_str(&wrapped(
        "The flags an ELF assembler reads behind the name of the section, and the end of \
         the line.",
        "/// ",
    ));
    out.push_str(&format!(
        "const ELF_SECTION_TAIL: &str = {};\n\n",
        quoted(&format!("{}\n", listing::ELF_SECTION_TAIL))
    ));
    out
}

/// `packaged_constants` returns the items the script of the crate of the drop-in sort opens with
/// before the shared sources: the three spellings of the section line a listing carries, which
/// the units of both instruction sets read from the same source, and the CPU feature sets whose
/// listings the one package assembles, each with the instruction set whose assembler takes them
/// and the directive that turns the feature of the set on (design decisions D20 and D25).
fn packaged_constants() -> String {
    let mut out = section_consts();
    out.push_str(&wrapped(
        "The CPU feature sets whose listings the one package of the release carries, each with \
         the instruction set whose assembler takes them and the directive that turns the feature \
         of the set on for that assembler, which the baseline CPU of the build does not have.",
        "/// ",
    ));
    let rows: Vec<String> = packaged_feature_sets()
        .map(|row| {
            let asm = match row.arch {
                Arch::X86 => "Asm::X86",
                Arch::Arm => "Asm::Arm",
            };
            let extension = arch_extension(row).unwrap_or_default();
            format!("    ({}, {asm}, {}),", quoted(row.name), quoted(&extension))
        })
        .collect();
    out.push_str(&format!(
        "const PACKAGED_SETS: [(&str, Asm, &str); {}] = [\n{}\n];\n",
        rows.len(),
        rows.join("\n")
    ));
    out
}

/// `arch_extension` returns the assembler line that turns on the feature that the `-mattr=`
/// flag of an Arm row turns on for `llc`, the feature that the run-time check of the row
/// tests. An x86 assembler takes every instruction, and an Arm row without such a flag runs
/// the baseline, so neither needs a line.
pub(crate) fn arch_extension(row: &FeatureSet) -> Option<String> {
    if row.arch != Arch::Arm {
        return None;
    }
    let names: Vec<&str> = row
        .mattr_entries()
        .filter_map(|entry| entry.strip_prefix('+'))
        .collect();
    match names.as_slice() {
        [] => None,
        [name] => Some(format!(".arch_extension {name}\n")),
        _ => panic!(
            "{} names {} features behind -mattr=, and the unit of a feature set asks \
             the assembler for the one its flag turns on",
            row.name,
            names.len()
        ),
    }
}

/// `wrapped` returns `text` as the lines of a comment: `marker` at the start of each of them,
/// with the words of `text` broken so that no line passes [`DOC_WIDTH`] columns.
fn wrapped(text: &str, marker: &str) -> String {
    let mut out = String::new();
    let mut line = String::from(marker);
    for word in text.split_whitespace() {
        if line.len() > marker.len() && line.len() + word.len() + 1 > DOC_WIDTH {
            out.push_str(&line);
            out.push('\n');
            line = String::from(marker);
        }
        if line.len() > marker.len() {
            line.push(' ');
        }
        line.push_str(word);
    }
    out.push_str(&line);
    out.push('\n');
    out
}

/// `quoted` returns `text` as a Rust string literal of the same text, so that the literals of
/// a script and the text [`listing`] writes a listing with cannot drift apart.
fn quoted(text: &str) -> String {
    let mut out = String::from('"');
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            other => out.push(other),
        }
    }
    out.push('"');
    out
}

/// The module comment of the folder a feature set script reads, which every such script carries
/// in the same words.
const PARA_GENERATED_ROOT: &str = "//! The generated files lie in `generated/` at the root of the repository,\n\
                                   //! where `cargo xtask gen` writes them. A program that needs a listing\n\
                                   //! a package leaves out builds the crates of a checkout of the\n\
                                   //! repository (design decisions D7 and D25).\n";

/// The module comment of the two lines a listing carries for a COFF object alone, which the
/// scripts of the x86 feature sets carry.
const PARA_COFF: &str = "//! `llc` lowers for Windows, so the listings carry two lines that only a COFF\n\
                        //! object takes. The `.seh_` lines describe the frame of a function to the\n\
                        //! Windows exception handling, and the ELF assembler rejects them, so a build\n\
                        //! for a target whose objects are ELF drops them. The other line opens one\n\
                        //! function in a section of its own and names that function the COFF way, which\n\
                        //! that assembler does not read; such a build writes the line in the ELF\n\
                        //! spelling, with the same name.\n";

/// The module comment of the Windows unwind lines, which the scripts of the Arm feature sets
/// carry.
const PARA_SEH: &str = "//! The `.seh_` lines of a listing written for Windows describe its frame to the\n\
                        //! Windows exception handling. The ELF assembler rejects them, so a build for\n\
                        //! another target drops them. The Arm listings come from an ELF triple and hold\n\
                        //! none.\n";

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::path::Path;

    use super::*;

    /// The script of a CPU feature set sits in the crate of that feature set and names it,
    /// which is what lets one run write seven files under seven folders.
    #[test]
    fn a_script_sits_in_the_crate_of_the_feature_set_it_names() {
        for row in FEATURE_SETS.iter() {
            let path = script_path(row);
            assert!(
                script(row).contains(&format!("const FEATURE_SET: &str = {};", quoted(row.name))),
                "{} names another feature set than {}, whose folder holds its crate",
                crate::shown(&path),
                row.name
            );
        }
    }

    /// The seven scripts are the header of their own row and the one program: the text behind
    /// the header answers for every feature set at once, so a fact of one row that reached the
    /// program would sit in six other scripts.
    #[test]
    fn every_script_ends_with_the_program_the_seven_scripts_share() {
        for row in FEATURE_SETS.iter() {
            assert!(
                script(row).ends_with(PROGRAM),
                "the script of {} does not end with the program of \
                 xtask/src/build_script/program.rs",
                row.name
            );
        }
    }

    /// The unit of a feature set that turns one feature on for `llc` asks the assembler of the
    /// target for that same feature, which the baseline CPU of its crate does not have.
    #[test]
    fn the_unit_of_a_feature_set_asks_for_the_feature_its_row_turns_on() {
        let row = FeatureSet::row("sve2");
        assert!(
            script(row).contains("const ARCH_EXTENSION: &str = \".arch_extension sve2\\n\";"),
            "the unit of {} asks the assembler for no SVE2",
            row.title
        );
    }

    /// A script reads the folder of listings of another feature set only where that row hands a
    /// listing over, which is the one case a unit holds code of a second crate.
    #[test]
    fn a_script_reads_a_second_folder_only_where_its_row_stands_in() {
        for row in FEATURE_SETS.iter() {
            let text = script(row);
            match delegate_row(row) {
                Some(other) => assert!(
                    text.contains(&format!(
                        "const DELEGATE_SET: Option<&str> = Some({});",
                        quoted(other.name)
                    )),
                    "the script of {} names no stand-in, though its row calls the {} \
                     listing",
                    row.name,
                    other.name
                ),
                None => assert!(
                    text.contains("const DELEGATE_SET: Option<&str> = None;"),
                    "the script of {} reads the listings of another feature set, though \
                     its row hands none over",
                    row.name
                ),
            }
        }
    }

    /// The unit of a feature set that calls the listing of another holds it weakly, so that the
    /// crate of that feature set can hold the strong copy of the same listing and the linker
    /// keeps one of the two.
    #[test]
    fn a_standing_in_listing_is_marked_weak_where_the_other_crate_marks_it_global() {
        let row = FeatureSet::row("sve2");
        let text = script(row);
        assert!(
            text.contains(".weak")
                && text.contains("append(&mut unit, &listing, coff, false)")
                && text.contains("append(&mut unit, &listing, coff, true)"),
            "the unit of {} holds the listings it stands in for otherwise than weakly",
            row.title
        );
    }

    /// A build script takes the `generated/` copy that stands inside the crate before the
    /// folder at the root of the repository, which is what lets a package build without
    /// reading a file outside its own folder. The probe file is the copy itself, so a crate
    /// that carries none reads the root folder, where every listing of the last
    /// `cargo xtask gen` run lies.
    #[test]
    fn a_script_reads_the_packaged_copy_before_the_root_folder() {
        let crate_folder =
            crate::fixtures::temp_folder("sortnet-build-script-test", "packaged-copy");
        let packaged = crate_folder.join("generated").join("rust");
        std::fs::create_dir_all(&packaged).expect("the test folder can be made");
        std::fs::write(packaged.join("dispatch.rs"), "").expect("the copy can be made");
        assert_eq!(
            generated_dir_rule::folder(&crate_folder, Some("dispatch.rs")),
            crate_folder.join("generated"),
            "a crate that carries its copy was sent to another folder"
        );
        assert_eq!(
            generated_dir_rule::folder(&crate_folder, Some("avx512.rs")),
            crate_folder.join("../../../generated"),
            "a crate that carries no such copy was kept from the root folder"
        );
        assert_eq!(
            generated_dir_rule::folder(&crate_folder, None),
            crate_folder.join("../../../generated"),
            "a crate whose generated file is never packaged was kept from the root folder"
        );
        let _ = std::fs::remove_dir_all(&crate_folder);
    }

    /// A checked-in script is the text this module writes, which is what lets a clone and a
    /// package build a crate before anyone runs `cargo xtask gen`.
    #[test]
    fn a_checked_in_script_is_the_one_gen_writes() {
        let root = crate::repository_root();
        for (path, text) in scripts() {
            let kept = crate::files::read_file(&root.join(&path))
                .unwrap_or_else(|e| panic!("{}: {e}", crate::shown(&path)));
            assert!(
                kept == text,
                "{} differs from the script `cargo xtask gen` writes: run that command \
                 and commit the file it writes there",
                crate::shown(&path)
            );
        }
    }

    /// Every crate whose own code reads a `cfg` word of the rule owns the script that declares
    /// it, and every script belongs to such a crate. A `cfg` a build script does not declare is
    /// a word the compiler reports rather than one it answers, and a crate that never runs the
    /// rule compiles none of its listings.
    #[test]
    fn every_crate_that_reads_a_word_of_the_rule_owns_a_script_that_declares_it() {
        let root = crate::repository_root();
        let mut owners: BTreeSet<String> = BTreeSet::new();
        for (path, text) in scripts() {
            let folder = folder_of(&path);
            owners.insert(folder.clone());
            let code = crate_code(&root.join("crates").join(&folder));
            let shown = crate::shown(&path);
            assert!(
                text.contains("cargo::rustc-check-cfg=cfg(") && text.contains("cargo::rustc-cfg="),
                "{shown} prints no word of the rule to its crate, so the crate would name the \
                 target tuple by hand"
            );
            for word in ASM_WORDS {
                if code.contains(word) {
                    assert!(
                        text.contains(&format!("\"{word}\"")),
                        "{shown} holds no word {word}, so the listings of one instruction set \
                         would be named by nothing"
                    );
                }
            }
        }
        let readers: BTreeSet<String> = crate_folders(&root)
            .into_iter()
            .filter(|folder| {
                let code = crate_code(&root.join("crates").join(folder));
                ASM_WORDS.iter().any(|word| code.contains(word))
            })
            .collect();
        assert_eq!(
            readers, owners,
            "a crate reads one of the words {:?} only where it owns a build script that \
             declares them",
            ASM_WORDS
        );
    }

    /// `ASM_WORDS` holds the two words of the rule that a crate reads to ask whose listings its
    /// build target assembles.
    const ASM_WORDS: [&str; 2] = ["sortnet_asm_x86", "sortnet_asm_arm"];

    /// `crate_folders` returns the folder of every crate below `crates/`, as `role/name`,
    /// sorted.
    fn crate_folders(root: &Path) -> Vec<String> {
        let dir = root.join("crates");
        let folders = |dir: &Path| -> Vec<std::fs::DirEntry> {
            std::fs::read_dir(dir)
                .unwrap_or_else(|e| panic!("{}: {e}", crate::shown(dir)))
                .flatten()
                .filter(|entry| entry.path().is_dir())
                .collect()
        };
        let mut out: Vec<String> = folders(&dir)
            .iter()
            .flat_map(|role| {
                let role_name = role.file_name().to_string_lossy().into_owned();
                folders(&role.path())
                    .iter()
                    .map(|entry| format!("{role_name}/{}", entry.file_name().to_string_lossy()))
                    .collect::<Vec<_>>()
            })
            .collect();
        out.sort();
        out
    }

    /// `crate_code` returns the text of every Rust file of the crate folder, its build script
    /// aside: the script hands the words to the code and is not the code that reads them.
    fn crate_code(crate_dir: &Path) -> String {
        crate::files::files_below(crate_dir, &["rs"])
            .unwrap_or_else(|e| panic!("{e}"))
            .into_iter()
            .filter(|path| path.file_name().is_none_or(|name| name != "build.rs"))
            .map(|path| crate::files::read_file(&path).unwrap_or_else(|e| panic!("{e}")))
            .collect()
    }

    /// `folder_of` returns the folder of the crate that holds a script path, as `role/name`
    /// below `crates/`.
    fn folder_of(path: &Path) -> String {
        path.parent()
            .and_then(|parent| parent.strip_prefix("crates").ok())
            .map(|folder| folder.to_string_lossy().replace('\\', "/"))
            .expect("every script sits in the folder of its crate")
    }

    /// The target an instruction set names in [`ASM_CFG`] is the one `llc` lowers its listings
    /// for, which the `-mtriple=` flag of [`Arch`] spells. A rule that drifted from that flag
    /// would assemble a listing where the object file of the target refuses it, and would
    /// refuse one where the listing fits.
    #[test]
    fn the_rule_of_an_instruction_set_names_the_target_its_listings_are_lowered_for() {
        for arch in [Arch::X86, Arch::Arm] {
            let triple = arch.triple().trim_start_matches("-mtriple=").to_string();
            let fields: Vec<&str> = triple.split('-').collect();
            let rule = match arch {
                Arch::X86 => format!(
                    "Self::X86 => (\"sortnet_asm_x86\", \"{}\", None, Some(\"apple\")),",
                    fields.first().expect("a triple names its processor")
                ),
                Arch::Arm => format!(
                    "Self::Arm => (\"sortnet_asm_arm\", \"{}\", Some(\"{}\"), None),",
                    fields.first().expect("a triple names its processor"),
                    fields.get(2).expect("a triple names its system")
                ),
            };
            assert!(
                ASM_CFG.contains(&rule),
                "the listings of {arch:?} are lowered for {triple}, and the rule of \
                 asm_cfg.rs does not name that target"
            );
        }
    }

    /// The unit of a feature set is written where the rule of its own instruction set holds and
    /// nowhere else, which is how one program serves both instruction sets.
    #[test]
    fn a_script_gates_its_unit_on_the_instruction_set_of_its_row() {
        for row in FEATURE_SETS.iter() {
            let want = match row.arch {
                Arch::X86 => "const ASM_TARGET: Asm = Asm::X86;",
                Arch::Arm => "const ASM_TARGET: Asm = Asm::Arm;",
            };
            let text = script(row);
            assert!(
                text.contains(want) && text.contains("if !ASM_TARGET.runs_here()"),
                "{} gates its unit on no instruction set, though its listings are lowered \
                 for {}",
                crate::shown(&script_path(row)),
                row.title
            );
        }
    }
}
