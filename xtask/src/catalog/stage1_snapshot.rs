//! `stage1_snapshot` holds the whole-text check of the stage-1 writer.
//!
//! `cargo xtask gen` writes one stage-1 file per function, CPU feature set, candidate
//! network and form. The writer decides the text of a listing before a tool of the
//! toolchain sees the text, and a later run names the cache entry of the run by a hash
//! of that text (`cache::key`), so one changed byte is another listing. The assertions
//! beside the writer check single lines of one file; the check here compares the whole
//! text of every file the writer makes.
//!
//! `xtask/tests/stage1-digests.tsv` holds the expected texts in the small form the repository can
//! carry: one line per stage-1 file, keyed by the name that [`each_text`] gives, with the byte
//! count of the text and a 64-bit digest of the text. A digest cannot be read, so the check prints
//! the whole text of the first file whose digest differs, which the reader compares with the text
//! that file held before the change.
//!
//! The ignored test [`write_the_recorded_digests`] rewrites the checked-in file with the
//! text the writer makes now. Run that test only for a change that is meant to move the
//! text of a listing.

use super::*;
use crate::fixtures;

/// The file, below the repository root, that holds one digest per stage-1 file.
const RECORDED: &str = "xtask/tests/stage1-digests.tsv";

/// The lines that open the digest file: what the file holds and which test writes the
/// file.
const HEADER: &str = concat!(
    "# One line per stage-1 file that `cargo xtask gen` writes.\n",
    "# Columns: the name of the file, its byte count, a 64-bit FNV-1a hash of its\n",
    "# text. The test `write_the_recorded_digests` of\n",
    "# `xtask/src/catalog/stage1_snapshot.rs` writes this file.\n",
);

/// The command that rewrites [`RECORDED`] with the text the writer makes now.
const RECORD: &str = "cargo test -p xtask -- --ignored write_the_recorded_digests";

/// `each_text` hands `take` the name and the text of every stage-1 file that
/// `cargo xtask gen` writes. The name holds the symbol of the function, the CPU feature set or
/// the GPU architecture, the word of the form, and the index of the candidate network, each
/// part behind a slash. [`crate::generation::catalog_functions`] holds the seven CPU
/// families, and the GPU route of [`crate::gpu`] writes the kernel of the eighth: the multi
/// form under the symbol of the function.
fn each_text(mut take: impl FnMut(String, String)) {
    let mut each_candidate = |function: &Function, place: (usize, &str), form: Form, name: &str| {
        let (at, place) = place;
        for (candidate, variant) in function.candidates()[at].iter().enumerate() {
            let id = format!("{}/{place}/{}/{candidate}", function.symbol, form.name());
            take(id, function.stage1_named(variant, form, name));
        }
    };
    for function in fixtures::cpu_families().into_iter().flatten() {
        for (at, feature_set) in function.feature_sets().iter().enumerate() {
            for form in function.forms(feature_set) {
                let name = if form == Form::Aligned {
                    function.name_at(feature_set)
                } else {
                    function.form_symbol(form)
                };
                each_candidate(function, (at, feature_set.name), form, &name);
            }
        }
    }
    for function in fixtures::gpus() {
        each_candidate(function, (0, GPU_ARCH), Form::Multi, &function.symbol);
    }
}

/// `facts` returns what [`RECORDED`] holds of `text`: the byte count, then a 64-bit FNV-1a
/// hash as 16 hexadecimal digits. A changed text of an equal length has to fool
/// 64 bits of hash to pass for the recorded text.
fn facts(text: &str) -> String {
    let hash = sortnet_testkit::fnv1a(sortnet_testkit::FNV_BASIS, text.as_bytes());
    format!("{}\t{hash:016x}", text.len())
}

/// Every stage-1 file that `cargo xtask gen` writes holds the byte count and the
/// digest recorded in `xtask/tests/stage1-digests.tsv`, so a change to the writer
/// that moves one byte of any file fails here. The check names the first file that
/// differs and prints the whole text of that file.
#[test]
fn every_stage1_file_of_the_catalog_holds_the_bytes_of_its_recorded_digest() {
    let recorded = crate::files::read_file(&crate::repository_root().join(RECORDED))
        .expect("the digest file of the stage-1 writer is checked in");
    let lines = recorded.lines().filter(|line| !line.starts_with('#'));
    let mut held: BTreeMap<&str, &str> = lines.filter_map(|line| line.split_once('\t')).collect();
    each_text(|id, text| {
        let written = facts(&text);
        let recorded = held.remove(id.as_str());
        assert!(
            recorded == Some(&written),
            "{id}: {RECORDED} holds {recorded:?}, and the writer gives {written:?}:\n\n{text}\n\n\
             Read the text above against the text the file held before the change, or \
             rewrite the file with: {RECORD}"
        );
    });
    assert!(
        held.is_empty(),
        "{RECORDED} holds digests of files the catalog no longer writes: {:?}. Rewrite the \
         file with: {RECORD}",
        held.keys()
    );
}

/// `write_the_recorded_digests` writes [`RECORDED`] again, with the text the stage-1
/// writer makes now. The ignored test is the command that records a change that is
/// meant to move the text of a listing:
///
/// ```text
/// cargo test -p xtask -- --ignored write_the_recorded_digests
/// ```
#[test]
#[ignore = "writes the checked-in digest file of the stage-1 writer"]
fn write_the_recorded_digests() {
    let mut text = String::from(HEADER);
    let mut count = 0;
    each_text(|id, body| {
        let _ = writeln!(text, "{id}\t{}", facts(&body));
        count += 1;
    });
    let path = crate::repository_root().join(RECORDED);
    crate::files::write_file(&text, &path).unwrap_or_else(|e| panic!("{e}"));
    println!("{count} digests written to {}", crate::shown(&path));
}
