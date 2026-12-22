//! `stage1_snapshot` holds the whole-text check of the stage-1 writer.
//!
//! `cargo xtask gen` writes one stage-1 file per function, CPU feature set, candidate
//! network and form. The writer decides the text of a listing before a tool of the
//! toolchain sees it, and a later run names its cache entry by a hash of that text
//! (`cache::key`), so one changed byte is another listing. The assertions beside the
//! writer check single lines of one file; this check compares the whole text of every
//! file the writer makes.
//!
//! `xtask/tests/stage1-digests.tsv` holds the expected texts in the small form the
//! repository can carry: one line per stage-1 file, keyed by [`Item::id`], with the
//! byte count of the text and a 64-bit digest of it. A digest cannot be read, so the
//! check prints the whole text of the first file whose digest differs, which the reader
//! compares with the text that file held before the change.
//!
//! The ignored test [`write_the_recorded_digests`] rewrites the checked-in file with the
//! text the writer makes now. Run that test only for a change that is meant to move the
//! text of a listing.

use super::*;
use crate::fixtures;

/// The file, below the repository root, that holds one digest per stage-1 file.
const RECORDED: &str = "xtask/tests/stage1-digests.tsv";

/// The word the digest file holds for the aligned form, whose listing carries the
/// symbol of the function alone and no word of the form ([`Form::word`]).
const ALIGNED: &str = "aligned";

/// The lines that open the digest file: what the file holds and which test writes it.
const HEADER: &str = concat!(
    "# One line per stage-1 file that `cargo xtask gen` writes.\n",
    "# Columns: the name of the file, its byte count, a 64-bit FNV-1a hash of its\n",
    "# text. The test `write_the_recorded_digests` of\n",
    "# `xtask/src/catalog/stage1_snapshot.rs` writes this file.\n",
);

/// The command that rewrites [`RECORDED`] with the text the writer makes now.
const RECORD: &str = "cargo test -p xtask -- --ignored write_the_recorded_digests";

/// One stage-1 file that `cargo xtask gen` writes.
struct Item {
    /// The function whose values the file sorts.
    function: &'static Function,
    /// The CPU feature set the listing stands at, and `None` for the stage 1 of a
    /// GPU kernel, which is the multi form under the symbol of the function and
    /// which no CPU feature set builds.
    feature_set: Option<&'static FeatureSet>,
    /// The candidate networks of [`Item::feature_set`], or the single network of a
    /// GPU kernel.
    variants: &'static [Variant],
    /// The index of the candidate network the file applies.
    candidate: usize,
    /// How the function reaches the array.
    form: Form,
}

impl Item {
    /// `id` returns the name the digest file holds for the file: the symbol of the
    /// function, the CPU feature set or the GPU architecture, the word of the form,
    /// and the index of the candidate network, each part behind a slash.
    fn id(&self) -> String {
        let place = self
            .feature_set
            .map_or(GPU_ARCH, |feature_set| feature_set.name);
        let form = self.form.word().unwrap_or(ALIGNED);
        format!(
            "{}/{}/{}/{}",
            self.function.symbol, place, form, self.candidate
        )
    }

    /// `text` returns the stage-1 text the writer makes for the file, asked for the
    /// way the lowering of [`crate::generation::lower_all`] asks for it.
    fn text(&self) -> String {
        let variant = &self.variants[self.candidate];
        match self.form {
            Form::Aligned => {
                let feature_set = self
                    .feature_set
                    .expect("the aligned form is a listing of a CPU feature set");
                self.function
                    .stage1(variant, &self.function.name_at(feature_set))
            }
            Form::Pointer => self.function.stage1_masked(variant),
            Form::Parts => self.function.stage1_parts(variant),
            Form::Multi => match self.feature_set {
                Some(_) => self.function.stage1_multi(variant),
                None => self.function.stage1_kernel(variant),
            },
        }
    }
}

/// `items` returns one item per stage-1 file that `cargo xtask gen` writes, in the
/// order of the families of the catalog, the functions of each family, the CPU
/// feature sets of each function, the candidate networks of each feature set, and the
/// forms of each feature set. [`crate::generation::catalog_functions`] holds the same
/// seven families, and the GPU route of [`crate::gpu`] writes the kernel of the
/// eighth.
fn items() -> Vec<Item> {
    let mut items = Vec::new();
    for family in [
        fixtures::sorts(),
        fixtures::topks(),
        fixtures::topk_checks(),
        fixtures::key_values(),
        fixtures::stable_key_values(),
        fixtures::topk_key_values(),
        fixtures::merges(),
    ] {
        for function in family {
            for (at, feature_set) in function.feature_sets().iter().copied().enumerate() {
                let variants = &function.candidates()[at];
                for form in function.forms(feature_set) {
                    for candidate in 0..variants.len() {
                        items.push(Item {
                            function,
                            feature_set: Some(feature_set),
                            variants,
                            candidate,
                            form,
                        });
                    }
                }
            }
        }
    }
    for function in fixtures::gpus() {
        let variants = &function.candidates()[0];
        items.push(Item {
            function,
            feature_set: None,
            variants,
            candidate: 0,
            form: Form::Multi,
        });
    }
    items
}

/// `digest` returns a 64-bit FNV-1a hash of `text` as 16 hexadecimal digits. The
/// byte count of the text stands beside the digest in [`RECORDED`], so a text that
/// keeps its length and loses bytes has to fool 64 bits of hash to pass for the
/// text it replaces.
fn digest(text: &str) -> String {
    let hash = sortnet_testkit::fnv1a(sortnet_testkit::FNV_BASIS, text.as_bytes());
    format!("{hash:016x}")
}

/// `recorded` returns [`RECORDED`] as a map from the name of a file to the two facts
/// recorded for it: the byte count of its text and the digest of its text.
fn recorded() -> Result<BTreeMap<String, (usize, String)>, String> {
    let path = crate::repository_root().join(RECORDED);
    let text = crate::files::read_file(&path)?;
    let mut entries = BTreeMap::new();
    for (number, line) in text.lines().enumerate() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let fields = line.split_whitespace().collect::<Vec<_>>();
        let [name, bytes, digest] = fields.as_slice() else {
            return Err(format!(
                "{RECORDED}:{}: its three columns are a name, a byte count and a digest: \
                 {line}",
                number + 1
            ));
        };
        let Ok(bytes) = bytes.parse::<usize>() else {
            return Err(format!(
                "{RECORDED}:{}: {bytes} is not a byte count",
                number + 1
            ));
        };
        entries.insert((*name).to_string(), (bytes, (*digest).to_string()));
    }
    Ok(entries)
}

/// Every stage-1 file that `cargo xtask gen` writes holds the byte count and the
/// digest recorded in `xtask/tests/stage1-digests.tsv`, so a change to the writer
/// that moves one byte of any file fails here. The check names the first file that
/// differs and prints the whole text of that file.
#[test]
fn every_stage1_file_of_the_catalog_holds_the_bytes_of_its_recorded_digest() {
    let entries = recorded().expect("the digest file of the stage-1 writer is checked in");
    let items = items();
    assert!(!items.is_empty(), "the catalog writes no stage-1 file");
    let mut seen = BTreeSet::new();
    for item in &items {
        let id = item.id();
        let text = item.text();
        let Some((bytes, held)) = entries.get(&id) else {
            panic!(
                "{id}: {RECORDED} holds no digest for this file, so the writer gained a \
                 file. Rewrite the file with: {RECORD}"
            );
        };
        if *bytes != text.len() || *held != digest(&text) {
            panic!(
                "{id}: its text differs from the text recorded in {RECORDED}.\n  recorded: \
                 {bytes} bytes, digest {held}\n  written:  {} bytes, digest {}\n\n{text}\n\n\
                 Read the text above against the text the file held before the change, or \
                 rewrite the file with: {RECORD}",
                text.len(),
                digest(&text),
            );
        }
        seen.insert(id);
    }
    let gone = entries
        .keys()
        .filter(|id| !seen.contains(*id))
        .collect::<Vec<_>>();
    assert!(
        gone.is_empty(),
        "{RECORDED} holds {} digest(s) of files the catalog no longer writes, the first \
         being {}; rewrite the file with: {RECORD}",
        gone.len(),
        gone.first().map_or_else(String::new, |id| (*id).clone()),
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
    for item in &items() {
        let body = item.text();
        let _ = writeln!(text, "{}\t{}\t{}", item.id(), body.len(), digest(&body));
        count += 1;
    }
    let path = crate::repository_root().join(RECORDED);
    crate::files::write_file(&text, &path).unwrap_or_else(|e| panic!("{e}"));
    println!("{count} digests written to {}", crate::shown(&path));
}
