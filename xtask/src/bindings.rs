//! Writes the Rust side of the listings:
//!
//! - `generated/rust/<feature_set>.rs`, one file per CPU feature set, which the build script
//!   of that feature set's crate copies: the declarations of the feature set's listings,
//!   the methods of its capability token that call them, and, at an x86 feature set, the
//!   run-time feature test that token's `detect` runs
//!   (`docs/design-rules.md` rule 10). The x86 feature sets are declared
//!   `extern "sysv64"`, which their crate assembles, and the Arm feature sets
//!   `extern "C"`, which is AAPCS64; each file carries the `cfg` that compiles it
//!   only where its listings run. The AVX-512 file also holds the drop-in entry
//!   points of every sort function, which take a slice and read and write exactly
//!   its values with masked moves (design decision D21). The SVE2 file declares the
//!   NEON listing of every form that has no SVE2 listing of its own, which its
//!   methods call and its crate assembles (design decision D23).
//! - `generated/rust/sort_functions.rs`: one line per function, which names
//!   it, its element type, its length and its order. The execution checks
//!   (`crates/sort-functions/sortnet-mlir/tests/execution.rs`) and the benchmark
//!   (`crates/tools/sortnet-bench`) include it, each with its own `sort_functions!` macro.
//! - `generated/rust/multi_functions.rs`: one line per function that has a
//!   multi form, which names its three multi methods, its element type, its
//!   length and its order. The execution checks include it with their own
//!   `multi_functions!` macro.
//! - `generated/rust/topk_functions.rs`: one line per function of the top-k
//!   family of design decision D24, which names its method, its element type, the
//!   length of its array and the count of values it answers with. The execution
//!   checks include it with their own `topk_functions!` macro. The two shapes of
//!   the parameter check stand in no row of the family table, so the list holds
//!   none of them.
//! - `generated/rust/topk_smallest_functions.rs`: one line per function of the
//!   same family that answers with the `k` smallest values, with the same fields,
//!   which the execution checks include with their own
//!   `topk_smallest_functions!` macro.
//! - `generated/rust/kv_functions.rs`: one line per key-value function of design
//!   decision D18 that sorts integer keys, which names its method, the two
//!   element types, the length of its arrays, its order and the network its
//!   listing applies. The execution checks include it with their own
//!   `kv_functions!` macro, and so does the benchmark, whose row beside the listing
//!   sorts `(key, value)` pairs with Rust and therefore needs keys that are `Ord`.
//! - `generated/rust/kv_float_functions.rs`: one line per key-value function of
//!   design decision D18 that sorts float keys, with the same fields. A float key
//!   reaches its listing through the key map of design decision D3, so its checks
//!   compare a key by its bits. The benchmark builds no row of these, because
//!   Rust's comparison sort of pairs needs `Ord`, which a float does not have. The
//!   execution checks include it with their own `kv_float_functions!` macro.
//! - `generated/rust/kvs_functions.rs`: one line per stable key-value function of
//!   design decision D18, which names its method, the two element types, the length of
//!   its arrays, its order and the CPU feature sets that build it. The stability
//!   checks (`crates/sort-functions/sortnet-mlir/tests/kvs.rs`) include it with their own
//!   `kvs_functions!` macro. The release holds no listing of the family
//!   (design decision D25), so no package carries the file.
//! - `generated/rust/kv_form_functions.rs`: one line per key-value function of
//!   design decision D18 whose two extra forms the run builds, which names the
//!   pointer method, the three multi methods, the two element types, the length of
//!   each array and the order. The execution checks include it with their own
//!   `kv_form_functions!` macro
//!   (`crates/sort-functions/sortnet-mlir/tests/kv_forms.rs`, design decisions D17 and D21).
//! - `generated/rust/topk_kv_functions.rs`: one line per function of the top-k
//!   family that carries values and answers with its `k` largest keys, the meeting of
//!   design decisions D24 and D18, which names its method, the two element types, the
//!   length of the arrays it reads, the count of values it answers with and the
//!   network its listing applies. The execution checks include it with their own
//!   `topk_kv_functions!` macro.
//! - `generated/rust/topk_kv_smallest_functions.rs`: the same lines per function of
//!   the same family that answers with its `k` smallest keys, which the execution
//!   checks of those forms include with their `topk_kv_smallest_functions!` macro.
//! - `generated/rust/dispatch.rs`: the dispatchers of the drop-in sort of design
//!   decision D21, which `crates/sort-functions/sortnet-mlir/src/dropin.rs` includes. They hold
//!   the sizes, so the crate never names one.
//! - `generated/rust/drop_in_calls.rs`: one line per element type and size that an arm
//!   of those dispatchers calls. The checks of the listings include it with their own
//!   `drop_in_calls!` macro.
//! - `generated/rust/offer_table.rs`: one arm per CPU feature set, which hands the
//!   feature set's own facts to the macro `sortnet_testkit::offer!`, so that the checks
//!   of a family name a token, a printed name and a register width by reading the row
//!   the listing came from (`crates/tools/sortnet-testkit/src/offer.rs`).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::catalog::{self, ARRAY_BYTES, Element, Form, Function, Kind, Order};
use crate::counts::ModelledCycles;
use crate::generation::{
    Arch, Comment, FEATURE_SETS, FeatureSet, Origin, banner, delegate_row, link_name, listing_row,
    token_features,
};
use crate::release::Scope;

/// The declarations of the listings and the methods that call the listings.
mod methods;

/// The lists of functions that the checks and the benchmark include.
mod lists;

/// The drop-in sort: the padded sorts, the plan and the dispatchers.
mod dispatch;

#[cfg(test)]
mod tests;

pub(crate) use crate::bindings::dispatch::*;
pub(crate) use crate::bindings::lists::*;
use crate::bindings::methods::*;

/// `listing_link` returns the name of the listing that the method of `feature_set` runs
/// for `form` of `function`. The name follows the row [`listing_row`] answers for that
/// form, so a declaration and the method that calls it name one listing (design decision
/// D23).
fn listing_link(function: &Function, form: Form, feature_set: &FeatureSet) -> String {
    link_name(
        &function.form_symbol(form),
        listing_row(function, form, feature_set),
    )
}

/// `safety_tail` returns the closing sentences of a method's `// SAFETY:` comment, which
/// say what the token proves about the listing the method calls. The method that runs the
/// listing of the other Arm feature set says why its own token proves enough for that
/// listing too: SVE2 is an Armv9 feature, and Armv9 includes Advanced SIMD, so every CPU
/// that proves SVE2 runs the NEON code (design decision D23).
fn safety_tail(function: &Function, form: Form, feature_set: &FeatureSet) -> String {
    if !std::ptr::eq(listing_row(function, form, feature_set), feature_set) {
        return "The listing is the NEON one: SVE2 is an Armv9 feature, and\n\
                    // Armv9 includes Advanced SIMD, so every CPU that proves SVE2\n\
                    // runs the NEON code."
            .to_string();
    }
    format!(
        "The token proves that the CPU has the {} extensions the listing\n\
             // uses.",
        feature_set.title
    )
}

/// `drop_in_feature_set` returns the one CPU feature set that has the drop-in form of every
/// sort function, because only it can move a slice with a mask
/// (design decision D21).
pub(crate) fn drop_in_feature_set() -> &'static FeatureSet {
    FEATURE_SETS
        .iter()
        .find(|feature_set| feature_set.masked_move)
        .expect("a CPU feature set holds the masked move the drop-in form needs")
}

/// `bound_feature_sets` returns the CPU feature sets that have a crate and a bindings file:
/// every feature set, because `sortnet-mlir` depends on the crates of the x86 feature sets on
/// x86-64 and on the crates of the Arm feature sets on AArch64 Linux.
pub(crate) fn bound_feature_sets() -> impl Iterator<Item = &'static FeatureSet> {
    FEATURE_SETS.iter()
}

/// The `cfg` that compiles the declarations of a feature set only where its listings run. The
/// word is the one the build script of the crate hands its own crate, which keeps the target of
/// an instruction set in the one rule of `xtask/src/build_script/asm_cfg.rs`.
const X86_CFG: &str = "#[cfg(sortnet_asm_x86)]\n";
const ARM_CFG: &str = "#[cfg(sortnet_asm_arm)]\n";

/// `cfg_of` returns the `cfg` of the instruction-set family of `feature_set`. The feature set
/// crate holds the file in a module that carries it already, and every item of
/// the file carries it too, so that the file reads as a unit on its own.
fn cfg_of(feature_set: &FeatureSet) -> &'static str {
    match feature_set.arch {
        Arch::X86 => X86_CFG,
        Arch::Arm => ARM_CFG,
    }
}

/// The name of the run-time feature test that [`feature_check`] writes. The `detect`
/// method of the capability token of an x86 feature set crate runs it.
const FEATURE_CHECK: &str = "has_features";

/// `feature_check` returns the text of the run-time feature test of the x86 feature set
/// `feature_set`: one check of every name [`token_features`] names. The macro asks the
/// processor about one feature, and its path stands in full at each call because the file
/// carries the `cfg` of its own instruction set and imports no name of the other. `llc`
/// lowers the listings of the feature set with exactly these features on, so a listing
/// holds no instruction the test leaves unproven (design decision D6).
fn feature_check(feature_set: &FeatureSet) -> String {
    let checks: Vec<String> = token_features(feature_set)
        .into_iter()
        .map(|name| format!("std::arch::is_x86_feature_detected!(\"{name}\")"))
        .collect();
    let mut text = String::new();
    text.push_str(cfg_of(feature_set));
    // Writing to a String cannot fail.
    let _ = write!(
        text,
        "\
/// `{FEATURE_CHECK}` returns whether the processor has every feature that the listings
/// of this feature set may use. `cargo xtask gen` writes these checks from the `llc`
/// flags of the feature set.
pub(super) fn {FEATURE_CHECK}() -> bool {{
    {}
}}

",
        checks.join("\n    && ")
    );
    text
}

/// `extern_header` returns the comment and the opening line of the extern block of
/// `feature_set`, which name the calling convention its listings follow.
fn extern_header(feature_set: &FeatureSet) -> String {
    match feature_set.arch {
        Arch::X86 => "// The listings follow the System V calling convention on every target,\n\
                       // which leaves every vector register to the caller, so a listing saves\n\
                       // none of them (design decision D6).\n\
                       unsafe extern \"sysv64\" {\n"
            .to_string(),
        Arch::Arm => "// The Arm listings are lowered for AArch64 Linux and follow the\n\
                       // AArch64 calling convention, AAPCS64 (design decision D23).\n\
                       unsafe extern \"C\" {\n"
            .to_string(),
    }
}

/// `feature_set_rs` returns the Rust text of the bindings of `feature_set`, before rustfmt:
/// the declarations of that feature set's listings, the methods of its capability
/// token that call them, and, for an x86 feature set, the feature test of [`feature_check`]
/// that token's `detect` runs. The feature set crate includes the file into the one
/// module that may use unsafe code (`docs/design-rules.md` rule 10).
///
/// A function of the Arm pair records which of its forms have a listing of their own at
/// the SVE2 feature set; the `Sve2` method of another one calls its NEON listing, which
/// the crate of the SVE2 feature set assembles as well (design decision D23).
/// [`crate::generation::listing_row`] reads that record, and every name this file gives a
/// listing comes from its answer.
///
/// `scope` is the listings the file declares: every one of the feature set, or the
/// ones the release holds (design decision D25). A declaration names the listing
/// its method calls, so a listing that `scope` leaves out leaves both its
/// declaration and its method out of the file. The package therefore needs no
/// `cfg` to hide a method whose listing it does not carry.
pub(crate) fn feature_set_rs(
    functions: &[Function],
    feature_set: &'static FeatureSet,
    scope: Scope,
) -> String {
    // The feature set holds the functions whose element its `llc` flags can compare.
    // The two 16-bit floats need the instructions of one feature set each, and an
    // element that needs no extra instruction reaches no listing at those two
    // feature sets (see [`FeatureSet::builds`]), so a feature set names only some functions.
    let built: Vec<&Function> = functions
        .iter()
        .filter(|function| function.builds_at(feature_set))
        .collect();
    // The types of `sortnet-mlir-core` that the signatures name: `Aligned` only where a
    // method of the file takes one, and the two newtypes of the 16-bit floats only
    // where a function of the feature set sorts one of them. A package holds the
    // masked listings alone, so a file that declares no aligned method must not import
    // the type either, or the package warns about an import it never uses.
    // One walk of a function answers both halves of its entry, so a family cannot be
    // declared at a feature set without its method, nor the reverse.
    let entries: Vec<(String, String)> = built
        .iter()
        .map(|function| emitters(function, feature_set, scope))
        .collect();
    let mut names: Vec<&str> = Vec::new();
    // The method of the aligned form takes an `Aligned` array, and a multi form has a
    // method that takes a slice of them. The methods of the pointer form take plain
    // slices.
    let takes_aligned = |form: &Form| match form {
        Form::Aligned | Form::Multi => true,
        Form::Pointer | Form::Parts => false,
    };
    if built.iter().any(|function| {
        kept_forms(function, feature_set, scope)
            .iter()
            .any(takes_aligned)
    }) {
        names.push("Aligned");
    }
    for newtype in ["BF16", "F16"] {
        if built
            .iter()
            .any(|function| function.element().rust_type() == newtype)
        {
            names.push(newtype);
        }
    }
    let mut text = banner(Comment::Line("//"), None);
    // Writing to a String cannot fail.
    let _ = writeln!(text, "\nuse crate::{};", feature_set.token);
    if !names.is_empty() {
        // Writing to a String cannot fail.
        let _ = writeln!(text, "use sortnet_mlir_core::{{{}}};", names.join(", "));
    }
    text.push('\n');
    // An Arm feature set holds no generated feature test: no flag of its row turns on a
    // feature, so the check its own crate makes of the one feature of its instruction set
    // is enough (design decision D23).
    if feature_set.arch == Arch::X86 {
        text.push_str(&feature_check(feature_set));
    }
    text.push_str(cfg_of(feature_set));
    text.push_str(&extern_header(feature_set));
    for (declaration, _) in &entries {
        text.push_str(declaration);
    }
    text.push_str("}\n\n");
    text.push_str(cfg_of(feature_set));
    // Writing to a String cannot fail.
    let _ = writeln!(text, "impl {} {{", feature_set.token);
    for (_, method) in &entries {
        text.push_str(method);
    }
    text.push_str("}\n");
    if feature_set.masked_move {
        text.push_str(&drop_in_module(functions, feature_set, scope));
    }
    text
}

/// `feature_set_names_rs` returns the Rust text of the CPU feature set facts that the
/// checks of the listings read, before rustfmt: the two arrays of names, one per
/// instruction-set family, of the [`FEATURE_SETS`] that build a type with no hardware
/// minimum and maximum, which are the feature sets that hold every sort of the library;
/// and one row per feature set, which states what the folder of `generated/asm/` of that
/// set must hold. The checks of the listings walk the folder of each one
/// (`crates/sort-functions/sortnet-mlir/tests/listings.rs`).
pub(crate) fn feature_set_names_rs() -> String {
    let mut text = banner(Comment::Line("//"), None);
    for (array, comment, arch) in [
        (
            "X86_SETS",
            "The x86 feature sets, which the crate assembles on x86-64",
            Arch::X86,
        ),
        (
            "ARM_SETS",
            "The Arm feature sets, which the crate assembles on AArch64 Linux \
             (design decision D23)",
            Arch::Arm,
        ),
    ] {
        let names: Vec<String> = FEATURE_SETS
            .iter()
            .filter(|feature_set| feature_set.arch == arch && feature_set.builds(Element::U32))
            .map(|feature_set| format!("\"{}\"", feature_set.name))
            .collect();
        // Writing to a String cannot fail.
        let _ = write!(
            text,
            "\n/// {comment}.\npub(crate) const {array}: [&str; {}] = [{}];\n",
            names.len(),
            names.join(", ")
        );
    }
    text.push_str(SET_TABLE_HEADER);
    // Writing to a String cannot fail.
    let _ = write!(
        text,
        "/// One row per CPU feature set of the table of `xtask/src/generation/feature_sets.rs`, in its \
         order.\npub(crate) const SETS: [Set; {}] = [\n",
        FEATURE_SETS.len(),
    );
    for feature_set in &FEATURE_SETS {
        // Writing to a String cannot fail.
        let _ = writeln!(
            text,
            "    Set {{ name: \"{name}\", masked_move: {masked_move}, \
             stands_in: \"{stands_in}\" }},",
            name = feature_set.name,
            masked_move = feature_set.masked_move,
            stands_in = delegate_row(feature_set).map_or("", |other| other.name),
        );
    }
    text.push_str("];\n");
    text
}

/// `SET_TABLE_HEADER` holds the doc comments of the row type that
/// [`feature_set_names_rs`] writes after the two arrays of names.
const SET_TABLE_HEADER: &str = r#"
/// `Set` states what the listings of one CPU feature set must hold. `cargo xtask gen`
/// writes one row per line of the table of `xtask/src/generation/feature_sets.rs`, which is where a
/// listing is lowered from, so a check of the listings asks its feature set instead of
/// naming one.
pub(crate) struct Set {
    /// The word the folder of `generated/asm/` and the generated lists carry.
    pub(crate) name: &'static str,
    /// Whether the row holds the masked move of design decisions D21 and D4: a load and a
    /// store that a mask register selects. The pointer form of a family, the drop-in
    /// module, and the two extra forms of the key-value family stand at such a feature
    /// set alone, because LLVM has no masked load at another.
    pub(crate) masked_move: bool,
    /// The feature set whose listing stands in for this set's own where `llvm-mca`
    /// models it the cheaper of the two, empty where the set writes every listing itself
    /// (design decision D23). A set that has one ships a listing of a form only where it
    /// beats the other, so it holds a subset of what the rows of a family say, and every
    /// listing it ships has that set's own beside it.
    pub(crate) stands_in: &'static str,
}
"#;

/// `offer_table_rs` returns the Rust text of the table that `sortnet_testkit::offer_at!`
/// reads, before rustfmt: one arm per row of [`FEATURE_SETS`], which hands that row's own
/// facts to `offer!`. An arm names the target that assembles its listing with
/// [`Arch::word`], the capability token of [`FeatureSet::token`], the name an assertion
/// prints from [`FeatureSet::title`], the width of one register from
/// [`FeatureSet::register_bits`], and the word of [`FeatureSet::name`] that the generated
/// lists carry. A check names a feature set by that word, so a word that no row carries
/// stops its build (`crates/tools/sortnet-testkit/src/offer.rs`).
pub(crate) fn offer_table_rs() -> String {
    let mut text = banner(Comment::Line("//"), None);
    text.push_str(
        r#"
/// `offer_table!` is the table of the CPU feature sets that `sortnet_testkit::offer_at!`
/// hands its work to. `cargo xtask gen` writes one arm per row of the table of
/// `xtask/src/generation/feature_sets.rs`, so the token, the printed name and the width of a register
/// are the row's own. The last arm answers a word that no row carries, which stops the
/// build of a check whose list names a feature set that no listing was written for.
#[macro_export]
macro_rules! offer_table {
"#,
    );
    for feature_set in &FEATURE_SETS {
        // Writing to a String cannot fail.
        let _ = writeln!(
            text,
            "    ({name}, $($work:tt)*) => {{\n        $crate::offer!(@of {target}, \
             ::sortnet_mlir::{token}, \"{title}\", {bits}, {name}, $($work)*);\n    }};",
            name = feature_set.name,
            target = feature_set.arch.word(),
            token = feature_set.token,
            title = feature_set.title,
            bits = feature_set.register_bits,
        );
    }
    text.push_str(
        r#"    ($other:ident, $($work:tt)*) => {
        compile_error!(
            "the table of sortnet-testkit holds no CPU feature set of that name, so a \
             generated list names one that no check of a family can run"
        );
    };
}
"#,
    );
    text
}
