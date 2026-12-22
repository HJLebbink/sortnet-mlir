//! Checks on the generated listings. Every CPU feature set has a
//! listing of every sort function, so that the picker of design decision D6 can
//! choose the fastest listing that the processor runs. The SVE2 feature set is the exception:
//! the SVE2 feature set ships the listing of a form only where `llvm-mca` models the
//! listing with fewer cycles per call than the NEON listing of the form, and the `Sve2` token
//! calls the NEON listing otherwise (design decision D23). The instruction counts
//! of a listing are not checked here: `cargo xtask gen` writes the counts into
//! `generated/instruction-counts.md`. The capability token of an x86 feature set
//! tests every feature that the `llc` flags of the feature set turn on, which the xtask
//! test `every_feature_the_llc_flags_turn_on_reaches_a_check_of_the_token` guards.

use std::path::{Path, PathBuf};

/// The CPU feature set facts that the checks ask about: the two arrays of names, one per
/// instruction-set family, and the table of what each feature set must hold. `cargo xtask gen`
/// writes both the arrays and the table from the table that the listings come from, so a
/// feature set joins the checks with the listings of the feature set and needs no edit in the
/// file.
mod feature_sets {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../../generated/rust/feature_set_names.rs"
    ));
}

use feature_sets::{ARM_SETS, SETS, X86_SETS};

/// `feature_sets` returns the feature set names of every instruction set.
fn feature_sets() -> impl Iterator<Item = &'static str> {
    X86_SETS.into_iter().chain(ARM_SETS)
}

/// `row` returns the row that `cargo xtask gen` wrote for `feature_set`: the statement of
/// what the folder of the listings of the feature set must hold. The rows carry every feature
/// set that the listings are lowered from, so a name without a row is a mistake in a check.
fn row(feature_set: &str) -> &'static feature_sets::Set {
    SETS.iter()
        .find(|row| row.name == feature_set)
        .unwrap_or_else(|| panic!("{feature_set} carries no row of the generated table"))
}

/// `masked_move` returns the name of the single CPU feature set whose row holds the masked
/// move of design decisions D21 and D4. The pointer form of a family, the drop-in module,
/// and the two extra forms of the key-value family stand at the feature set alone, because
/// LLVM has no masked move at another feature set, and a listing of such a form at another
/// feature set would read a slice one value at a time.
fn masked_move() -> &'static str {
    let mut holders = SETS
        .iter()
        .filter(|row| row.masked_move)
        .map(|row| row.name);
    let name = holders
        .next()
        .expect("one CPU feature set holds the masked move");
    assert!(
        holders.next().is_none(),
        "two CPU feature sets hold the masked move, so the extra forms of a family stand \
         at both of them",
    );
    name
}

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

/// Every listing of a feature set, as the name of [`names`] and the text of the listing.
fn listings(feature_set: &str) -> impl Iterator<Item = (String, String)> {
    listing_paths(feature_set).into_iter().map(|(name, path)| {
        let text = std::fs::read_to_string(&path).expect("the listing is readable");
        (name, text)
    })
}

/// The file stem of every listing of a feature set, without the feature set name after the
/// stem.
fn names(feature_set: &str) -> Vec<String> {
    listing_paths(feature_set)
        .into_iter()
        .map(|(name, _)| name)
        .collect()
}

/// The start of the name of every listing of the top-k family of design decision
/// D24, which the checks of the sorts leave out: the family stands at the feature
/// sets whose instructions compare the values of the family, and the pointer form and the
/// multi form of the family stand beside the plain listing of a row of the table of the
/// family at the AVX-512
/// feature set alone, which the check below of the family holds.
const TOP_K: &str = "sortnet_topk_";

/// The listings of the two shapes that the check of the parameter builds: the 4 largest
/// and the 16 largest of 64 `u32` (`xtask/src/catalog/families.rs` names the two shapes
/// `TOPK_CHECKS`).
/// `cargo xtask gen` writes the two listings beside the family, and no row of the family table
/// holds the two listings, so the checks of the family listings count the two listings in the
/// file alone.
const TOP_K_CHECKS: [&str; 2] = ["sortnet_topk_u32_64_k16", "sortnet_topk_u32_64_k4"];

/// The start of the name of every listing of the key-value family of design decision
/// D18, which the checks of the sorts leave out: the carried vector has checks of the
/// family's own in `tests/kv.rs`, and the two extra forms of design decisions D21 and
/// D17 stand at the feature set with the masked move alone, where `tests/kv_forms.rs`
/// runs the two forms. The rows of the two key-value bindings lists hold the feature sets and
/// the counts of keys of the family.
const KEY_VALUE: &str = "sortnet_kv_";

/// The start of the name of every listing of the stable key-value family of design
/// decision D18, which the checks of the sorts leave out for one reason: the family
/// holds the aligned form alone, at three sizes outside the AVX-512 feature set.
const STABLE_KEY_VALUE: &str = "sortnet_kvs_";

/// The start of the name of every listing of the top-k family that answers beside
/// the values of the family, the meeting of the two families above (design decisions D24 and
/// D18), which the checks of the sorts and of the plain top-k family leave out: the family
/// has one feature set, and the family has neither the drop-in nor the multi form.
const TOP_K_KV: &str = "sortnet_topk_kv_";

/// The start of every symbol of the catalog, before the method of the function.
const SYMBOL: &str = "sortnet_";

/// The start of the name of every listing of the merge family, which the checks of the
/// sorts leave out: the family merges two sorted arrays into an answer array of the
/// caller. The family has neither the pointer form of design decision
/// D21 nor the multi form of design decision D17, and the execution checks of the family are
/// in
/// `tests/merge.rs`. The rows of the bindings list of the family hold the feature sets and
/// the sizes of the family.
const MERGE: &str = "sortnet_merge_";

/// `listing_rows!` writes the rows of one generated bindings list into the constant
/// `$rows`: the method of each function, the end of the order that a row stands in, and the CPU
/// feature sets that build the function. Each generated list names the macro that the list
/// calls, so the three
/// macros below pass the name of the constant that holds the rows of the list.
macro_rules! listing_rows {
    ($rows:ident, $($method:ident, $order:ident, [$($feature_set:ident),* $(,)?];)*) => {
        /// The rows of the bindings list, in the order that the list holds the rows.
        const $rows: &[(&str, &str, &[&str])] = &[$((
            stringify!($method),
            stringify!($order),
            &[$(stringify!($feature_set)),*],
        ),)*];
    };
}

/// `merge_functions!` holds the rows of the list of the merge family. A row carries the
/// element type and the two counts of the row beside the method, which the execution checks of
/// the
/// family read and the checks of the file leave to the name of the listing.
macro_rules! merge_functions {
    ($($method:ident, $ty:ty, $half:literal, $length:literal, $order:ident,
      [$($feature_set:ident),* $(,)?];)*) => {
        listing_rows! { MERGE_ROWS, $($method, $order, [$($feature_set),*];)* }
    };
}

/// `kv_functions!` holds the rows of the list of the key-value family that sorts integer
/// keys, and [`kv_float_functions!`] the rows of the list that sorts float keys. The two
/// lists together hold the whole family. A row carries the network that each feature set
/// applies beside the name of the row, which the checks of the file leave to the checks of the
/// network.
macro_rules! kv_functions {
    ($($method:ident, $key:ty, $carried:ty, $length:literal, $order:ident,
      [$($feature_set:ident $spec:literal),* $(,)?];)*) => {
        listing_rows! { KV_ROWS, $($method, $order, [$($feature_set),*];)* }
    };
}

/// `kv_float_functions!` holds the rows of the list of the key-value family that sorts
/// float keys.
macro_rules! kv_float_functions {
    ($($method:ident, $key:ty, $carried:ty, $length:literal, $order:ident,
      [$($feature_set:ident $spec:literal),* $(,)?];)*) => {
        listing_rows! { KV_FLOAT_ROWS, $($method, $order, [$($feature_set),*];)* }
    };
}

include!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../generated/rust/merge_functions.rs"
));

include!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../generated/rust/kv_functions.rs"
));

include!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../generated/rust/kv_float_functions.rs"
));

/// `KEY_VALUE_ROWS` holds the rows of the two key-value bindings lists, which one check
/// walks as one family: the list of the integer keys and the list of the float keys.
const KEY_VALUE_ROWS: &[&[(&str, &str, &[&str])]] = &[KV_ROWS, KV_FLOAT_ROWS];

/// `SORT` is the start of the method of a function whose listing drops the start from the name
/// of
/// the listing: the method `sort_kv_u32_i32_16` answers to the listing
/// `sortnet_kv_u32_i32_16_asc`.
const SORT: &str = "sort_";

/// `listed_stems` returns the listing stems that the rows of the generated bindings lists
/// name at `feature_set`, in order: the method of every row that names the feature set,
/// with the [`SORT`] of a method of the crate swapped for the [`SYMBOL`] that every listing
/// starts at, and the word of the order behind a method that leaves the word out. The name of
/// a
/// row pins the order that the row stands in, because a listing of one order carries the word
/// of the order.
fn listed_stems(lists: &[&[(&str, &str, &[&str])]], feature_set: &str) -> Vec<String> {
    let mut stems: Vec<String> = lists
        .iter()
        .flat_map(|rows| rows.iter())
        .filter(|(_, _, feature_sets)| feature_sets.contains(&feature_set))
        .map(|(method, order, _)| {
            let descending = match *order {
                "Ascending" => false,
                "Descending" => true,
                other => panic!("{method} names the order {other}, which no family has"),
            };
            assert_eq!(
                method.ends_with("_desc"),
                descending,
                "{method} stands in the {order} order and names another in its name",
            );
            let symbol = method.strip_prefix(SORT).unwrap_or(method);
            let order_word = if descending || symbol.ends_with("_asc") {
                ""
            } else {
                "_asc"
            };
            format!("{SYMBOL}{symbol}{order_word}")
        })
        .collect();
    stems.sort();
    stems
}

/// `stands_beside` checks that `feature_set` holds a listing of a family, and checks the
/// listings of the feature set against the stems that the rows of the family name at the
/// feature set.
fn stands_beside(
    feature_set: &str,
    family: &str,
    held: &[String],
    lists: &[&[(&str, &str, &[&str])]],
) {
    assert!(
        !held.is_empty(),
        "{feature_set} holds no {family} listing, where the rows of the family build a \
         function at it",
    );
    holds_what_the_rows_name(feature_set, family, held, &listed_stems(lists, feature_set));
}

/// `holds_what_the_rows_name` checks the listings that a family holds at `feature_set`
/// against `expected`, the sorted stems that the rows of the family name at the feature set,
/// which is the single place
/// the checks ask what a feature set must hold. A feature set that writes every listing
/// holds every listing of the rows of the feature set and no other. A feature set that lets
/// the listing of `stands_in` stand in for the listing of the feature set ships a form only
/// where the model makes the form the cheaper of the two, so the feature set holds a subset of
/// the rows, and every listing that the feature set ships has the listing of `stands_in` of
/// the matching stem beside the listing, which is what the token of the feature set calls
/// where the feature set ships none of the form (design decision D23).
fn holds_what_the_rows_name(feature_set: &str, family: &str, held: &[String], expected: &[String]) {
    let stands_in = row(feature_set).stands_in;
    if stands_in.is_empty() {
        assert_eq!(
            held, expected,
            "{feature_set} holds another set of listings of the {family} family",
        );
        return;
    }
    assert!(
        held.iter().all(|name| expected.binary_search(name).is_ok()),
        "{feature_set} holds a {family} listing of a shape its rows do not build",
    );
    let other = names(stands_in);
    for name in held {
        assert!(
            other.binary_search(name).is_ok(),
            "{name} stands at {feature_set} with no listing of {stands_in} of the same stem \
             beside it, which the token calls where {feature_set} ships none of its own",
        );
    }
}

/// `sort_names` without the merge family: the merge listings are plain listings of a
/// separate family, which no multi form and no pointer form of the checks below stands
/// beside.
fn plain_sort_names(feature_set: &str) -> Vec<String> {
    sort_names(feature_set)
        .into_iter()
        .filter(|name| !name.starts_with(MERGE))
        .collect()
}

/// Every merge listing stands at a feature set whose row of the merge bindings list builds
/// the function, at one of the sizes that the list names, and in a single form: the family has
/// no pointer form and no multi form, because the first would need a count per array and
/// the second is a loop over a shape the checks of the family have to see unlooped first.
/// The family stands at none of the two feature sets that exist for the types the hardware
/// compares, which the family hands to no function.
#[test]
fn a_merge_listing_stands_at_a_feature_set_of_the_family_and_at_one_of_its_sizes() {
    for feature_set in feature_sets() {
        let family = names(feature_set)
            .into_iter()
            .filter(|name| name.starts_with(MERGE))
            .collect::<Vec<_>>();
        stands_beside(feature_set, "merge", &family, &[MERGE_ROWS]);
    }
}

/// The aligned listings of the sorts, which every feature set that takes part in
/// the picker of design decision D6 has.
fn sort_names(feature_set: &str) -> Vec<String> {
    names(feature_set)
        .into_iter()
        .filter(|name| {
            !name.starts_with(TOP_K)
                && !name.starts_with(KEY_VALUE)
                && !name.starts_with(STABLE_KEY_VALUE)
        })
        .collect()
}

/// `has_another_form` tells whether the listing `name` has another form than the aligned form:
/// the masked form, the multi form or the parts form.
fn has_another_form(name: &str) -> bool {
    ["_ptr", "_multi", "_parts"]
        .iter()
        .any(|form| name.ends_with(form))
}

/// The aligned listings of the key-value family of one feature set. A check of one of
/// the two extra forms takes the family alone: both forms stand at the AVX-512
/// feature set alone, where the masked move of design decision D21 exists and where the
/// family of design decision D18 has the measurements of the widest arrays of the family.
fn kv_names(feature_set: &str) -> Vec<String> {
    names(feature_set)
        .into_iter()
        .filter(|name| name.starts_with(KEY_VALUE) && !has_another_form(name))
        .collect()
}

/// `topk_rows!` writes the rows of one top-k bindings list of design decision D24
/// into the constant `$rows`: the method of each function, the number of values of
/// the array of the function, the number of values that the function hands back, and the CPU
/// feature sets that
/// hold a listing of the function. Each generated list names the macro that the list calls, so
/// the two
/// macros below pass the name of the constant that holds the rows of the list.
macro_rules! topk_rows {
    ($rows:ident, $($method:ident, $ty:ty, $n:literal, $kept:literal,
      [$($feature_set:ident),* $(,)?];)*) => {
        /// The rows of the bindings list, in the order that the list holds the rows.
        const $rows: &[(&str, u16, u16, &[&str])] = &[$((
            stringify!($method),
            $n,
            $kept,
            &[$(stringify!($feature_set)),*],
        ),)*];
    };
}

/// `topk_functions!` holds the rows of the list of the form that answers with the
/// largest values.
macro_rules! topk_functions {
    ($($tokens:tt)*) => { topk_rows! { TOP_K_ROWS, $($tokens)* } };
}

/// `topk_smallest_functions!` holds the rows of the list of the form that answers
/// with the smallest values.
macro_rules! topk_smallest_functions {
    ($($tokens:tt)*) => { topk_rows! { TOP_K_SMALLEST_ROWS, $($tokens)* } };
}

include!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../generated/rust/topk_functions.rs"
));

include!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../generated/rust/topk_smallest_functions.rs"
));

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

/// The aligned listings of every feature set cover one set of functions, so that the picker
/// of design decision D6 has one listing of each function to choose among. A feature set that
/// lets the listing of another feature set stand in holds a subset: the listing of a form
/// goes into the package only where the model makes the listing faster than the listing that
/// the listing stands in for (design decision D23).
#[test]
fn every_feature_set_has_the_same_functions() {
    let aligned = |feature_set: &str| -> Vec<String> {
        sort_names(feature_set)
            .into_iter()
            .filter(|name| !has_another_form(name))
            .collect()
    };
    let own: Vec<&str> = feature_sets()
        .filter(|feature_set| row(feature_set).stands_in.is_empty())
        .collect();
    assert!(
        !own.is_empty(),
        "no CPU feature set writes a listing of every form itself, so the picker of design \
         decision D6 has nothing to choose among",
    );
    let expected = aligned(own[0]);
    for feature_set in &own {
        assert_eq!(
            expected,
            aligned(feature_set),
            "another set of functions in {feature_set}"
        );
    }
    for feature_set in feature_sets() {
        if row(feature_set).stands_in.is_empty() {
            continue;
        }
        let held = aligned(feature_set);
        assert!(
            held.iter().all(|name| expected.binary_search(name).is_ok()),
            "a listing of {feature_set} of a function no other feature set has",
        );
    }
}

/// The token of a feature set that lets the listing of another feature set stand in offers
/// every function of the crate: where the feature set ships no listing of a form, the method
/// calls the listing that the feature set stands in for, because a CPU that runs the feature
/// set runs the other feature set too (design
/// decision D23). The listings of the feature set that stands in therefore cover every
/// function at
/// every form, and a listing of the other feature set never stands alone.
#[test]
fn every_sve2_listing_stands_beside_a_neon_listing_of_the_same_name() {
    for feature_set in feature_sets() {
        let stands_in = row(feature_set).stands_in;
        if stands_in.is_empty() {
            continue;
        }
        for form in ["", "_multi"] {
            let other: Vec<String> = names(stands_in)
                .into_iter()
                .filter(|name| name.ends_with(form))
                .collect();
            for name in names(feature_set)
                .into_iter()
                .filter(|name| name.ends_with(form))
            {
                assert!(
                    other.binary_search(&name).is_ok(),
                    "{name} has no listing of {stands_in} for its token to call",
                );
            }
        }
    }
}

/// The multi form of design decision D17 exists for every function of the sorts at every
/// feature set that writes every listing in person, and at a feature set that lets the listing
/// of another feature set stand in only where the model makes the form the cheaper of the
/// two (design decision D23). A multi
/// sorts the arrays of the function one after another, which every feature set can do, and the
/// moves
/// of a multi need no mask, so no feature set is left out the way the drop-in form leaves the
/// other x86 feature sets. The key-value family holds the multi form of the family at the
/// feature set
/// with the masked move alone, beside the masked listing of the pointer form of design
/// decision D21, the single feature set where the family has the measurements of the widest
/// arrays of the family.
#[test]
fn the_multi_form_exists_for_every_function_at_every_feature_set() {
    let multi = |feature_set: &str| -> Vec<String> {
        names(feature_set)
            .into_iter()
            // The two families of design decision D24 are counted by the check below of
            // the listings of the two families: the top-k family holds a multi form at the
            // feature set with
            // the masked move alone, the feature set that the family is built at and the
            // feature set whose masked move
            // writes the form, and the family beside the top-k family that carries a value
            // beside every key holds neither form.
            .filter(|name| !name.starts_with(TOP_K))
            .filter(|name| name.ends_with("_multi"))
            .collect()
    };
    let masked = masked_move();
    let expected: Vec<String> = plain_sort_names(masked)
        .into_iter()
        .filter(|name| !has_another_form(name))
        .map(|name| format!("{name}_multi"))
        .collect();
    for feature_set in feature_sets() {
        if feature_set == masked {
            continue;
        }
        let held = multi(feature_set);
        assert!(
            held.iter().all(|name| !name.starts_with(KEY_VALUE)),
            "{feature_set} has a multi form of the key-value family, which stands at the \
             feature set with the masked move alone",
        );
        if row(feature_set).stands_in.is_empty() {
            assert_eq!(expected, held, "{feature_set} has another multi form");
        } else {
            assert!(
                held.iter().all(|name| expected.binary_search(name).is_ok()),
                "{feature_set} has a multi form of a function whose multi form stands at no \
                 feature set",
            );
        }
    }
    let mut wide = expected.clone();
    wide.extend(
        kv_names(masked)
            .into_iter()
            .map(|name| format!("{name}_multi")),
    );
    wide.sort();
    assert_eq!(wide, multi(masked), "{masked} has another multi form");
}

/// The parts form stands at the four feature sets below AVX-512 that the drop-in sort calls,
/// for one set of functions, beside the aligned form of every such function. The feature set
/// with the masked move has no parts form, and neither has a feature set of a 16-bit float.
#[test]
fn the_parts_form_stands_where_no_masked_form_stands() {
    let parts = |feature_set: &str| -> Vec<String> {
        let names = names(feature_set).into_iter();
        names.filter(|name| name.ends_with("_parts")).collect()
    };
    let expected = parts("neon");
    let neon = names("neon");
    assert!(!expected.is_empty(), "no function has the parts form");
    for name in &expected {
        let aligned = name.trim_end_matches("_parts").to_string();
        assert!(
            neon.contains(&aligned),
            "{name} has no aligned form beside it"
        );
    }
    assert_eq!(parts("sse42"), expected);
    // AVX2 alone sorts 128 pairs of 32-bit keys.
    let mut avx2 = parts("avx2");
    avx2.retain(|name| !(name.starts_with(KEY_VALUE) && name.contains("_128_")));
    assert_eq!(avx2, expected);
    assert!(parts("sve2").iter().all(|name| expected.contains(name)));
    for feature_set in [masked_move(), "avx512fp16", "avx102"] {
        assert!(
            parts(feature_set).is_empty(),
            "{feature_set} has a parts form"
        );
    }
}

/// Every key-value listing stands at a feature set whose row of the two key-value bindings
/// lists builds the function, and at none other. Below the feature set with the masked move
/// the family reaches only the counts of keys that the rows name, because a longer array of a
/// lower feature set spends the registers of the lower feature set on the carried vector
/// (design
/// decision D18).
/// Neither of the two feature sets that exist for the types the hardware compares holds one,
/// because no key of the family is such a type.
#[test]
fn a_key_value_listing_stands_at_a_feature_set_the_plan_opens_and_a_size_it_allows() {
    for feature_set in feature_sets() {
        stands_beside(
            feature_set,
            "key-value",
            &kv_names(feature_set),
            KEY_VALUE_ROWS,
        );
    }
}

/// `drop_in_calls!` writes the element type and size of every masked listing that an arm of
/// a drop-in dispatcher calls, in either end of the order, into `DROP_IN_CALLS`. The
/// dispatchers of the key-value family stand in no line: the checks of `tests/kv_forms.rs`
/// hold the listings of the key-value dispatchers.
macro_rules! drop_in_calls {
    ($($name:ident, $size:literal;)*) => {
        /// The element type and size of every masked listing a drop-in dispatcher calls.
        const DROP_IN_CALLS: &[(&str, u16)] = &[$((stringify!($name), $size),)*];
    };
}

include!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../generated/rust/drop_in_calls.rs"
));

/// The listing stems of the masked sort family that the drop-in pickers call: the size that
/// an arm of either dispatcher names, in both ends of the order. The picker of design decision
/// D21 sends every length of one type and one order to the size of the fewest modelled cycles
/// among the sizes that hold the length, so a size that no arm names stands behind no call, and
/// the run writes neither listing of the size. A size that one end names holds both listings in
/// a package too, which is the answer `cargo xtask package` gives under design decision D25, so
/// the folder of the run and a package hold an equal set of masked listings. `cargo xtask gen`
/// writes the list of the called sizes from the answer that the arms come from, which is why the
/// file states what the drop-in form must cover and not the folder of the listings.
fn called_drop_in_stems() -> Vec<String> {
    let mut stems: Vec<String> = DROP_IN_CALLS
        .iter()
        .flat_map(|(name, size)| {
            ["asc", "desc"].map(|order| format!("{SYMBOL}sort_{name}_{size}_{order}"))
        })
        .collect();
    stems.sort();
    stems
}

/// The drop-in form of design decision D21 stands at the feature set whose row holds the
/// masked move, and at no other feature set. The form stands at the feature set for both ends
/// of the order of every size that an arm of either dispatcher calls, and for no other masked
/// size: the drop-in sort calls only the feature set, and a lower feature set has no masked
/// move, so a listing of the drop-in form at the lower feature set would read a slice
/// one value at a time, while a size that no arm names stands behind no call of the crate
/// (design decision D25). The key-value family of design decision D18 has the form at the
/// single feature set too, because the masked listing of a longer array sorts a pair of slices
/// shorter than the longer array.
#[test]
fn the_drop_in_form_exists_for_every_size_an_arm_calls_at_the_avx512_feature_set_only() {
    let drop_in = |feature_set: &str| -> Vec<String> {
        names(feature_set)
            .into_iter()
            // The top-k family of design decision D24 has a pointer form at the very
            // feature set, which the check of the family below counts, and the family beside
            // the top-k family
            // holds neither form.
            .filter(|name| !name.starts_with(TOP_K))
            .filter(|name| name.ends_with("_ptr"))
            .collect()
    };
    let masked = masked_move();
    for feature_set in feature_sets() {
        if !row(feature_set).masked_move {
            assert!(
                drop_in(feature_set).is_empty(),
                "only a masked move reaches the first values of a slice, so {feature_set} \
                 has no drop-in form",
            );
        }
    }
    let mut expected: Vec<String> = called_drop_in_stems()
        .into_iter()
        .map(|stem| format!("{stem}_ptr"))
        .collect();
    expected.extend(
        kv_names(masked)
            .into_iter()
            .map(|name| format!("{name}_ptr")),
    );
    expected.sort();
    assert_eq!(drop_in(masked), expected);
}

/// The top-k family of design decision D24 has one listing per function and per CPU
/// feature set whose bindings row builds the shape, and holds no listing at any other feature
/// set: the feature sets whose instructions compare the type and whose registers pay for
/// the shape. Both forms of a shape are in the list: the form that answers with the largest
/// values and the form that answers with the smallest values of the array. A feature set that
/// lets the
/// listing of another feature set stand in holds a listing of a shape beside the listing of
/// the other feature set, and may go without a listing of the shape, in which case the method
/// calls the listing of the other feature set (design
/// decision D23). The family
/// has neither the drop-in nor the multi form, because a function that hands the answers of
/// the function to an array of the caller needs no masked move and no loop over
/// arrays. Every other shape of the family holds the pointer form and the multi form at
/// the feature set with the masked move alone: the pointer form reads the whole count of
/// values of the form with a masked move, which no lower feature set has (design decision
/// D21), and
/// the multi form walks the arrays at a stride behind the single masked move that writes the
/// answer (design decisions D17 and D26).
#[test]
fn the_top_k_family_has_one_listing_per_function_and_feature_set() {
    assert!(
        !TOP_K_ROWS.is_empty() && !TOP_K_SMALLEST_ROWS.is_empty(),
        "the bindings lists hold no function of the top-k family"
    );
    let masked = masked_move();
    // The listings that the bindings list names at one feature set, the two shapes the
    // check of the parameter builds standing beside the listings at the feature set with the
    // masked move alone, where the check builds the two shapes.
    let expected = |feature_set: &str| -> Vec<String> {
        let mut expected: Vec<String> = TOP_K_ROWS
            .iter()
            .chain(TOP_K_SMALLEST_ROWS)
            .filter(|(_, _, _, feature_sets)| feature_sets.contains(&feature_set))
            .map(|(method, _, kept, _)| {
                // The descending form hands back an equal count of values, the
                // name of the form only carries `_desc` behind that count.
                let counted = method.strip_suffix("_desc").unwrap_or(method);
                assert!(
                    counted.ends_with(&format!("_k{kept}")),
                    "{method} does not name the {kept} values it hands back"
                );
                format!("{SYMBOL}{method}")
            })
            .collect();
        if feature_set == masked {
            assert!(
                !expected.is_empty(),
                "the bindings lists name no function of the {masked} feature set, which \
                 design decision D24 built the family at"
            );
            expected.extend(TOP_K_CHECKS.iter().map(|name| (*name).to_string()));
            // The pointer form and the multi form stand beside every row of the
            // family table that the feature set builds. A row of the narrower feature sets alone
            // holds no form, because both forms are written with the masked
            // move that only the feature set has.
            expected.extend(
                TOP_K_ROWS
                    .iter()
                    .chain(TOP_K_SMALLEST_ROWS)
                    .filter(|(_, _, _, feature_sets)| feature_sets.contains(&feature_set))
                    .flat_map(|(method, _, _, _)| {
                        [
                            format!("{SYMBOL}{method}_ptr"),
                            format!("{SYMBOL}{method}_multi"),
                        ]
                    }),
            );
        }
        expected.sort();
        expected
    };
    let held = |feature_set: &str| -> Vec<String> {
        let mut held: Vec<String> = names(feature_set)
            .into_iter()
            .filter(|name| name.starts_with(TOP_K) && !name.starts_with(TOP_K_KV))
            .collect();
        held.sort();
        held
    };
    for feature_set in feature_sets() {
        holds_what_the_rows_name(
            feature_set,
            "top-k",
            &held(feature_set),
            &expected(feature_set),
        );
    }
}

/// `topk_kv_rows!` writes the rows of one top-k bindings list of the family that
/// answers beside the values of the family into the constant `$rows`: the method of each
/// function, the count of keys of the arrays of the function, the count of values that the
/// function hands back,
/// and the CPU feature set of the listing of the function. Each generated list names the macro
/// that
/// the list calls, so the two macros below pass the name of the constant that holds the rows of
/// the list.
macro_rules! topk_kv_rows {
    ($rows:ident, $($method:ident, $key:ty, $value:ty, $n:literal, $kept:literal, $spec:literal,
      [$($feature_set:ident),* $(,)?];)*) => {
        /// The rows of the bindings list, in the order that the list holds the rows.
        const $rows: &[(&str, u16, u16, &str)] = &[$((
            stringify!($method),
            $n,
            $kept,
            stringify!($($feature_set),*),
        ),)*];
    };
}

/// `topk_kv_functions!` holds the rows of the list of the form that answers with
/// the largest values of the arrays.
macro_rules! topk_kv_functions {
    ($($tokens:tt)*) => { topk_kv_rows! { TOP_K_KV_ROWS, $($tokens)* } };
}

/// `topk_kv_smallest_functions!` holds the rows of the list of the form of the
/// family that answers with the smallest values, whose methods carry `_desc`
/// behind the count of values that the methods hand back.
macro_rules! topk_kv_smallest_functions {
    ($($tokens:tt)*) => { topk_kv_rows! { TOP_K_KV_SMALLEST_ROWS, $($tokens)* } };
}

include!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../generated/rust/topk_kv_functions.rs"
));

include!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../generated/rust/topk_kv_smallest_functions.rs"
));

/// The top-k family that answers beside the values of the family (design decisions D24 and
/// D18) has one listing per function, at the single CPU feature set whose instructions compare
/// the keys of the family and move a carried value: the feature set whose row holds the masked
/// move.
/// No other feature set
/// has a listing of the family, and the family has neither the drop-in nor the multi form,
/// because a
/// function that reads two arrays and hands the answers of the function to two arrays of the
/// caller needs no masked move and no loop over arrays. Both forms of a shape,
/// the form that answers with the largest values of the arrays and the form that answers
/// with the smallest values of the arrays, are in the lists.
#[test]
fn the_top_k_family_that_carries_values_has_its_listing_at_the_avx512_feature_set_only() {
    assert!(
        !TOP_K_KV_ROWS.is_empty() && !TOP_K_KV_SMALLEST_ROWS.is_empty(),
        "the bindings lists hold no function of the family that answers beside its keys"
    );
    let masked = masked_move();
    let mut expected: Vec<String> = TOP_K_KV_ROWS
        .iter()
        .chain(TOP_K_KV_SMALLEST_ROWS)
        .map(|(method, _, kept, feature_set_name)| {
            assert_eq!(
                *feature_set_name, masked,
                "the bindings list {method} at another feature set than {masked}, the one \
                 whose masked move moves a carried value"
            );
            // The smallest form hands back an equal count of values, the name of the
            // form only carries `_desc` behind that count.
            let counted = method.strip_suffix("_desc").unwrap_or(method);
            assert!(
                counted.ends_with(&format!("_k{kept}")),
                "{method} does not name the {kept} values it hands back"
            );
            format!("{SYMBOL}{method}")
        })
        .collect();
    expected.sort();
    for feature_set in feature_sets() {
        let family: Vec<String> = names(feature_set)
            .into_iter()
            .filter(|name| name.starts_with(TOP_K_KV))
            .collect();
        if feature_set == masked {
            assert_eq!(
                family, expected,
                "another set of listings of the family that answers beside its keys"
            );
        } else {
            assert!(
                family.is_empty(),
                "{feature_set} has a listing of the family that answers beside its keys, \
                 whose carried value needs the mask that only the masked move of design \
                 decision D21 has"
            );
        }
    }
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
