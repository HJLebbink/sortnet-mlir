//! Checks on the generated listings.  Every CPU feature set has a
//! listing of every sort function, so that the picker of design decision D6 can
//! choose the fastest one the processor runs. The SVE2 feature set is the exception:
//! it ships the listing of a form only where `llvm-mca` models it with fewer
//! cycles per call than the NEON listing of that form, and the `Sve2` token
//! calls the NEON listing otherwise (design decision D23). The instruction counts
//! of a listing are not checked here: `cargo xtask gen` writes them into
//! `generated/instruction-counts.md`. The capability token of an x86 feature set
//! tests every feature the `llc` flags of the feature set turn on, which the xtask
//! test `every_feature_the_llc_flags_turn_on_reaches_a_check_of_the_token` guards.

use std::path::{Path, PathBuf};

/// The CPU feature set facts the checks ask about: the two arrays of names, one per
/// instruction-set family, and the table of what each set must hold. `cargo xtask gen`
/// writes both from the table the listings come from, so a feature set joins these
/// checks with its listings and needs no edit here.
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
/// what the folder of its listings must hold. The rows carry every feature set of the
/// table the listings are lowered from, so a name without one is a mistake in a check.
fn row(feature_set: &str) -> &'static feature_sets::Set {
    SETS.iter()
        .find(|row| row.name == feature_set)
        .unwrap_or_else(|| panic!("{feature_set} carries no row of the generated table"))
}

/// `masked_move` returns the name of the one CPU feature set whose row holds the masked
/// move of design decisions D21 and D4. The pointer form of a family, the drop-in module,
/// and the two extra forms of the key-value family stand at that set alone, because LLVM
/// has no masked move at another and its listing of one of those forms would read a
/// slice one value at a time.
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

/// Every listing of one feature set, as its file stem without the feature set after it and
/// its text.
fn listings(feature_set: &str) -> Vec<(String, String)> {
    let mut listings: Vec<(String, String)> = std::fs::read_dir(listing_dir(feature_set))
        .expect("the listing folder is readable")
        .map(|entry| entry.expect("a readable folder entry").path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "s"))
        .map(|path| {
            let name = path.file_stem().unwrap().to_string_lossy().into_owned();
            let text = std::fs::read_to_string(&path).expect("the listing is readable");
            (name.rsplit_once('_').unwrap().0.to_string(), text)
        })
        .collect();
    listings.sort();
    assert!(
        !listings.is_empty(),
        "generated/asm/{feature_set} holds no listing"
    );
    listings
}

/// The file stem of every listing of one feature set, without the feature set after it.
fn names(feature_set: &str) -> Vec<String> {
    listings(feature_set)
        .into_iter()
        .map(|(name, _)| name)
        .collect()
}

/// The start of the name of every listing of the top-k family of design decision
/// D24, which the checks of the sorts leave out: the family stands at the feature
/// sets whose instructions compare its values, and its pointer form and its multi
/// form stand beside the plain listing of a row of its table at the AVX-512
/// feature set alone, which the check below of the family holds.
const TOP_K: &str = "sortnet_topk_";

/// The listings of the two shapes the check of the parameter builds: the 4 largest
/// and the 16 largest of 64 `u32` (`xtask/src/catalog.rs` names them `TOPK_CHECKS`).
/// `cargo xtask gen` writes them beside the family, and no row of the family table
/// holds them, so the checks of the family listings count them here alone.
const TOP_K_CHECKS: [&str; 2] = ["sortnet_topk_u32_64_k16", "sortnet_topk_u32_64_k4"];

/// The start of the name of every listing of the key-value family of design decision
/// D18, which the checks of the sorts leave out: the family has its own checks of the
/// carried vector in `tests/kv.rs`, and its two extra forms of design decisions D21 and
/// D17 stand at the feature set with the masked move alone, where `tests/kv_forms.rs`
/// runs them. The rows of the two key-value bindings lists hold its feature sets and
/// its counts of keys.
const KEY_VALUE: &str = "sortnet_kv_";

/// The start of the name of every listing of the stable key-value family of design
/// decision D18, which the checks of the sorts leave out for the same reason: it
/// holds the aligned form alone, at three sizes outside the AVX-512 feature set.
const STABLE_KEY_VALUE: &str = "sortnet_kvs_";

/// The start of the name of every listing of the top-k family that answers beside
/// its values, the meeting of the two families above (design decisions D24 and D18),
/// which the checks of the sorts and of the plain top-k family leave out: this
/// family has one feature set, and it has neither the drop-in nor the multi form.
const TOP_K_KV: &str = "sortnet_topk_kv_";

/// The start of every symbol of the catalog, before the method of its function.
const SYMBOL: &str = "sortnet_";

/// The start of the name of every listing of the merge family, which the checks of the
/// sorts leave out: the family merges two sorted arrays into an answer array of the
/// caller. It has neither the pointer form of design decision
/// D21 nor the multi form of design decision D17, and its own execution checks are in
/// `tests/merge.rs`. The rows of its bindings list hold its feature sets and its sizes.
const MERGE: &str = "sortnet_merge_";

/// `listing_rows!` writes the rows of one generated bindings list into the constant
/// `$rows`: the method of each function, the end of the order it stands in, and the CPU
/// feature sets that build it. Each generated list names the macro it calls, so the three
/// macros below pass the name of the constant that holds their rows.
macro_rules! listing_rows {
    ($rows:ident, $($method:ident, $order:ident, [$($feature_set:ident),* $(,)?];)*) => {
        /// The rows of the bindings list, in the order the list holds them.
        const $rows: &[(&str, &str, &[&str])] = &[$((
            stringify!($method),
            stringify!($order),
            &[$(stringify!($feature_set)),*],
        ),)*];
    };
}

/// `merge_functions!` holds the rows of the list of the merge family. A row carries its
/// element type and its two counts beside the method, which the execution checks of the
/// family read and these checks leave to the name of the listing.
macro_rules! merge_functions {
    ($($method:ident, $ty:ty, $half:literal, $length:literal, $order:ident,
      [$($feature_set:ident),* $(,)?];)*) => {
        listing_rows! { MERGE_ROWS, $($method, $order, [$($feature_set),*];)* }
    };
}

/// `kv_functions!` holds the rows of the list of the key-value family that sorts integer
/// keys, and [`kv_float_functions!`] those of the list that sorts float keys. The two
/// lists together hold the whole family. A row carries the network each feature set applies
/// beside its name, which these checks leave to the checks of the network.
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

/// `SORT` is the start of the method of a function whose listing drops it from the name of
/// the listing: the method `sort_kv_u32_i32_16` answers to the listing
/// `sortnet_kv_u32_i32_16_asc`.
const SORT: &str = "sort_";

/// `listed_stems` returns the listing stems that the rows of the generated bindings lists
/// name at `feature_set`, in order: the method of every row that names that feature set,
/// with the [`SORT`] of a method of the crate swapped for the [`SYMBOL`] every listing
/// starts at, and the word of the order behind a method that leaves it out. The name of a
/// row pins the order it says it stands in, because a listing of one order carries the word
/// of that order.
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
/// listings it holds against the stems the rows of that family name there.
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

/// `holds_what_the_rows_name` checks the listings a family holds at `feature_set` against
/// `expected`, the sorted stems the rows of that family name there, which is the one place
/// the checks ask what a feature set must hold. A feature set that writes every listing
/// itself holds every listing of its rows and no other. A feature set that lets the listing
/// of `stands_in` stand in for its own ships one of a form only where the model makes it
/// the cheaper of the two, so it holds a subset of its rows, and every listing it ships has
/// the listing of `stands_in` of the same stem beside it, which is what its token calls
/// where it ships none of its own (design decision D23).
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

/// `sort_names` without the merge family: the merge listings are plain ones of a family
/// of their own, which no multi form and no pointer form of the checks below stands beside.
fn plain_sort_names(feature_set: &str) -> Vec<String> {
    sort_names(feature_set)
        .into_iter()
        .filter(|name| !name.starts_with(MERGE))
        .collect()
}

/// Every merge listing stands at a feature set whose row of the merge bindings list builds
/// the function, at one of the sizes that list names, and in its one form: the family has
/// no pointer form and no multi form, because the first would need a count per array and
/// the second is a loop over a shape the checks of the family have to see unlooped first.
/// It stands at none of the two feature sets that exist for the types the hardware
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

/// The aligned listings of the key-value family of one feature set. A check of one of
/// the two extra forms takes the family by itself: both of them stand at the AVX-512
/// feature set alone, where the masked move of design decision D21 exists and where the
/// family of design decision D18 is measured at its widest arrays.
fn kv_names(feature_set: &str) -> Vec<String> {
    names(feature_set)
        .into_iter()
        .filter(|name| {
            name.starts_with(KEY_VALUE) && !name.ends_with("_ptr") && !name.ends_with("_multi")
        })
        .collect()
}

/// `topk_rows!` writes the rows of one top-k bindings list of design decision D24
/// into the constant `$rows`: the method of each function, the number of values of
/// its array, the number of values it hands back, and the CPU feature sets that
/// hold a listing of it. Each generated list names the macro it calls, so the two
/// macros below pass the name of the constant that holds their rows.
macro_rules! topk_rows {
    ($rows:ident, $($method:ident, $ty:ty, $n:literal, $kept:literal,
      [$($feature_set:ident),* $(,)?];)*) => {
        /// The rows of the bindings list, in the order the list holds them.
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

/// The first word of an instruction line: its mnemonic.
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

/// The aligned listings of every feature set are the same functions, so that the picker of
/// design decision D6 has one listing of each function to choose among. A feature set that
/// lets the listing of another stand in for its own holds a subset: its listing of a form
/// goes into the package only where the model makes it faster than the listing it stands
/// in for (design decision D23).
#[test]
fn every_feature_set_has_the_same_functions() {
    let aligned = |feature_set: &str| -> Vec<String> {
        sort_names(feature_set)
            .into_iter()
            .filter(|name| !name.ends_with("_ptr") && !name.ends_with("_multi"))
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

/// The token of a feature set that lets the listing of another stand in for its own offers
/// every function of the crate: where the set ships no listing of a form, the method calls
/// the listing it stands in for, because a CPU that runs the set runs that one too (design
/// decision D23). The listings of the set that stands in therefore cover every function at
/// every form, and a listing of the other set never stands alone.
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
/// feature set that writes every listing itself, and at a feature set that lets the listing
/// of another stand in for its own only where the model makes that form the cheaper of the
/// two (design decision D23). A multi
/// sorts its arrays one after another, which every feature set can do, and its moves
/// need no mask, so no feature set is left out the way the drop-in form leaves the
/// other x86 feature sets. The key-value family holds its multi form at the feature set
/// with the masked move alone, beside the masked listing of the pointer form of design
/// decision D21, the one feature set where the family is measured with its widest arrays.
#[test]
fn the_multi_form_exists_for_every_function_at_every_feature_set() {
    let multi = |feature_set: &str| -> Vec<String> {
        names(feature_set)
            .into_iter()
            // The two families of design decision D24 are counted by the check below of
            // their listings: the top-k family holds a multi form at the feature set with
            // the masked move alone, the one it is built at and the one whose masked move
            // that form is written with, and the family beside it that carries a value
            // beside every key holds neither form.
            .filter(|name| !name.starts_with(TOP_K))
            .filter(|name| name.ends_with("_multi"))
            .collect()
    };
    let masked = masked_move();
    let expected: Vec<String> = plain_sort_names(masked)
        .into_iter()
        .filter(|name| !name.ends_with("_ptr") && !name.ends_with("_multi"))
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

/// Every key-value listing stands at a feature set whose row of the two key-value bindings
/// lists builds the function, and at none other. Below the feature set with the masked move
/// the family reaches only the counts of keys those rows name, because a longer array of one
/// of those feature sets spends its registers on the carried vector (design decision D18).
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
/// hold their listings.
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
/// among the sizes that hold it, so a size no arm names stands behind no call, and the run
/// writes neither of its two listings. A size that one end names holds both listings in a
/// package too, which is the answer `cargo xtask package` gives under design decision D25, so
/// the folder of the run and a package hold the same masked listings. `cargo xtask gen`
/// writes the list of the called sizes from the answer the arms come from, which is why this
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

/// The drop-in form of design decision D21 stands at the feature set whose row holds the masked
/// move, and at no other. It stands there for both ends of the order of every size an arm of
/// either dispatcher calls, and for no other masked size: the drop-in sort calls only that
/// feature set, and a lower feature set has no masked move, so its listing would read a slice
/// one value at a time, while a size no arm names stands behind no call of the crate (design
/// decision D25). The key-value family of design decision D18 has the form at the same single
/// feature set, the masked listing of a longer array being what a pair of slices shorter than
/// its own is sorted with.
#[test]
fn the_drop_in_form_exists_for_every_size_an_arm_calls_at_the_avx512_feature_set_only() {
    let drop_in = |feature_set: &str| -> Vec<String> {
        names(feature_set)
            .into_iter()
            // The top-k family of design decision D24 has a pointer form at this very
            // feature set, which its own check below counts, and the family beside it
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
/// feature set whose bindings row builds the shape, and holds none at any other feature
/// set: the feature sets whose instructions compare the type and whose registers pay for
/// the shape. Both forms of a shape, the one that answers with the largest values and
/// the one that answers with its smallest, are in the list. A feature set that lets the
/// listing of another stand in for its own holds a listing of a shape beside that set's
/// own, and may go without one of its own, whose method then calls that listing (design
/// decision D23). The family
/// has neither the drop-in nor the multi form, because a function that hands its
/// answers to an array of the caller's own needs no masked move and no loop over
/// arrays. Every other shape of the family holds the pointer form and the multi form at
/// the feature set with the masked move alone: the pointer form reads its whole count of
/// values with a masked move, which no lower feature set has (design decision D21), and the
/// multi form walks the arrays at a stride behind the one masked move that writes the
/// answer alone (design decisions D17 and D26).
#[test]
fn the_top_k_family_has_one_listing_per_function_and_feature_set() {
    assert!(
        !TOP_K_ROWS.is_empty() && !TOP_K_SMALLEST_ROWS.is_empty(),
        "the bindings lists hold no function of the top-k family"
    );
    let masked = masked_move();
    // The listings the bindings list names at one feature set, the two shapes the
    // check of the parameter builds standing beside them at the feature set with the
    // masked move alone, where the check builds them.
    let expected = |feature_set: &str| -> Vec<String> {
        let mut expected: Vec<String> = TOP_K_ROWS
            .iter()
            .chain(TOP_K_SMALLEST_ROWS)
            .filter(|(_, _, _, feature_sets)| feature_sets.contains(&feature_set))
            .map(|(method, _, kept, _)| {
                // The descending form hands back the same count of values, its
                // name only carries `_desc` behind that count.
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
            // family table that this feature set builds. A row of the narrower feature sets alone
            // holds no form, because both forms are written with the masked
            // move only this feature set has.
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
/// answers beside its values into the constant `$rows`: the method of each
/// function, the count of keys of its arrays, the count of values it hands back,
/// and the CPU feature set of its listing. Each generated list names the macro it
/// calls, so the two macros below pass the name of the constant that holds their
/// rows.
macro_rules! topk_kv_rows {
    ($rows:ident, $($method:ident, $key:ty, $value:ty, $n:literal, $kept:literal, $spec:literal,
      [$($feature_set:ident),* $(,)?];)*) => {
        /// The rows of the bindings list, in the order the list holds them.
        const $rows: &[(&str, u16, u16, &str)] = &[$((
            stringify!($method),
            $n,
            $kept,
            stringify!($($feature_set),*),
        ),)*];
    };
}

/// `topk_kv_functions!` holds the rows of the list of the form that answers with
/// the largest values of its arrays.
macro_rules! topk_kv_functions {
    ($($tokens:tt)*) => { topk_kv_rows! { TOP_K_KV_ROWS, $($tokens)* } };
}

/// `topk_kv_smallest_functions!` holds the rows of the list of the form of the
/// same family that answers with its smallest values, whose methods carry `_desc`
/// behind the count of values they hand back.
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

/// The top-k family that answers beside its values (design decisions D24 and D18) has
/// one listing per function, at the one CPU feature set whose instructions compare
/// its keys and move a carried value: the feature set whose row holds the masked move.
/// No other feature set
/// has a listing of it, and it has neither the drop-in nor the multi form, because a
/// function that reads two arrays and hands its answers to two arrays of the
/// caller's own needs no masked move and no loop over arrays. Both forms of a shape,
/// the one that answers with the largest values of its arrays and the one that answers
/// with its smallest, are in the lists.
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
            // The smallest form hands back the same count of values, its name only
            // carries `_desc` behind that count.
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
/// page: Windows provides it, and the core crate
/// (`crates/sort-functions/sortnet-mlir-core/src/lib.rs`) defines it for Linux. A call of any other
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

/// `call_lines` returns the one-based line number and the code of every line of
/// `text` that makes a call: `call` at x86, `bl` or `blr` at AArch64.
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

/// `callee` returns the name a call line calls, or `None` for a line that calls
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

/// An SVE2 listing leaves the baseline only where the SVE2 token proves it: every
/// mnemonic that no NEON listing uses names an SVE register, or scales by the
/// vector length (`addvl`), which is the SVE feature the token tests.
#[test]
fn an_sve2_listing_leaves_the_baseline_only_where_the_token_proves_it() {
    let neon_mnemonics: std::collections::BTreeSet<String> = listings("neon")
        .iter()
        .flat_map(|(_, text)| instructions(text))
        .map(|line| mnemonic(line).to_string())
        .collect();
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
