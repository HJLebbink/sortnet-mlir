//! The rule that says which generated listings the release holds, and which
//! listings a user generates (design decision D25).
//!
//! The repository generates and tests every combination of the dimensions. A
//! package holds a selection of the combinations, and the selection answers to
//! five: the family, the element type, the form, the CPU feature set, and the
//! sizes a dispatcher of the drop-in sort calls.
//! [`holds`] answers for one listing, and names each part of the answer once, so
//! that the package step and the test of the package read one rule.
//!
//! `cargo xtask package` applies the answer twice, and both times to the same
//! facts. The package step copies only the kept listings into a crate, and writes
//! the bindings of that crate from the same answer. A package therefore holds no
//! method whose listing the rule left out, and the crate needs no `cfg` switch to
//! hide one.
//!
//! What the rule leaves out stays reachable: `cargo xtask gen` writes every
//! listing into `generated/` at the root of the repository, and a program that
//! needs one builds the crates of a checkout of the repository, whose build
//! scripts read that folder.

use std::collections::BTreeMap;

use crate::bindings::{DropInPlan, KV_DROP_IN_PAIRS};
use crate::catalog::{self, Element, Form, Function, ListingId, ListingKind};
use crate::generation::{FEATURE_SETS, FeatureSet};

/// The listings the catalog builds, each held by the name of the file that holds
/// the listing. The one writer of the names is [`ListingId::stem`], so a name
/// outside a `Listings` is the name of no listing of the build.
/// `cargo xtask package` reads one set for both directions of that check: a file
/// whose name no listing has is an error that names the file, and a listing the
/// release keeps whose file is gone is an error that names the listing (design
/// decision D25).
pub(crate) struct Listings {
    map: BTreeMap<String, ListingId>,
}

impl Listings {
    /// `built` holds every CPU listing of `functions`, each by the name of the
    /// file that holds the listing, which is the answer of
    /// [`catalog::listing_map`].
    pub(crate) fn built(functions: &[Function]) -> Listings {
        Listings {
            map: catalog::listing_map(functions),
        }
    }

    /// `named` returns the listing that the file stem `stem` states at
    /// `feature_set`, and nothing when the catalog builds no listing of that name
    /// at that feature set. The folder of a listing states the feature set of the
    /// listing, and the name of the listing states the feature set too, so a file
    /// that one feature set owns in the folder of a second feature set states no
    /// listing there.
    pub(crate) fn named(&self, stem: &str, feature_set: &'static FeatureSet) -> Option<&ListingId> {
        let listing = self.map.get(stem)?;
        std::ptr::eq(listing.feature_set, feature_set).then_some(listing)
    }

    /// `held` returns every listing of `feature_set` that the release keeps, in
    /// the order of the file names of the listings. The bindings of a crate name
    /// one method for each kept listing, and the build script of the crate
    /// assembles the file that defines the symbol the method calls, so each kept
    /// listing needs a file (design decision D25). `plan` is the drop-in picker's
    /// answer, which the bindings of the package are written from too, so a crate
    /// carries a masked listing exactly where one dispatcher of the crate calls
    /// the listing.
    pub(crate) fn held(
        &self,
        feature_set: &'static FeatureSet,
        plan: &DropInPlan,
    ) -> impl Iterator<Item = &ListingId> {
        self.map.values().filter(move |listing| {
            std::ptr::eq(listing.feature_set, feature_set) && holds(listing, plan)
        })
    }
}

/// Whether a generated file declares every listing, or only the ones the release
/// holds (design decision D25). A build script of the repository asks for
/// [`Scope::All`], and `cargo xtask package` asks for [`Scope::Release`] of the
/// crate the package step stages.
///
/// Both variants carry [`DropInPlan`], the answer of the picker of design decision
/// D21 about the sizes the dispatchers of the drop-in sort call, so a file that
/// asks the scope what the scope keeps holds one decision in hand rather than a
/// copy of the dispatch file that already states the decision. The two scopes of
/// the repository read the plan of the run that writes `generated/`; a scope that
/// keeps everything answers yes before the scope looks at the plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Scope<'a> {
    /// Every listing the repository generates.
    All(&'a DropInPlan),

    /// Only the listings the release holds.
    Release(&'a DropInPlan),
}

impl<'a> Scope<'a> {
    /// `keeps` tells whether bindings of the scope declare the listing of
    /// `function` in `form` at `feature_set`.
    pub(crate) fn keeps(
        self,
        function: &Function,
        form: Form,
        feature_set: &'static FeatureSet,
    ) -> bool {
        match self {
            Scope::All(_) => true,
            Scope::Release(plan) => ListingId::of_function(function, form, feature_set)
                .is_some_and(|listing| holds(&listing, plan)),
        }
    }

    /// `plan` is the answer of the drop-in picker, which the dispatchers write their arms
    /// from and the release rule reads through [`holds`].
    pub(crate) fn plan(self) -> &'a DropInPlan {
        match self {
            Scope::All(plan) | Scope::Release(plan) => plan,
        }
    }
}

/// `holds` answers whether the release holds `listing` (design decision D25). Version
/// 0.1.0 holds the listings that the drop-in sorts call:
///
/// - at AVX-512, the masked plain sorts at the sizes that a dispatcher calls, and the
///   masked key-value sorts of the pairs of types that the key-value drop-in sort takes;
/// - at AVX2, SSE4.2, NEON and SVE2, the plain sorts up to
///   [`crate::bindings::longest_padded_sort`] of the type in both orders, and the ascending
///   key-value sorts of `KV_PADDED_PAIRS`, each in the form of [`catalog::padded_form`].
///
/// `cargo xtask gen` writes every other listing in a checkout of the repository.
///
/// `plan` is the answer of the picker of design decision D21, the same answer
/// [`crate::bindings::dispatch_rs`] writes the arms of the dispatch file from, so
/// the rule reads the decision rather than a copy of the file that states the
/// decision.
pub(crate) fn holds(listing: &ListingId, plan: &DropInPlan) -> bool {
    listing.feature_set.packaged
        && holds_kind(listing, plan)
        && holds_form(listing)
        && listing.feature_set.builds(listing.element())
}

/// `holds_any` answers whether `function` has a listing of any form at any CPU
/// feature set that the release keeps. `cargo xtask package` reads the answer for
/// the functions whose bindings the package step writes, so a family the rule
/// keeps nothing of reaches no bindings file, and a family the rule later takes
/// brings the functions of the family along (design decision D25). `plan` is the
/// drop-in picker's answer, as in [`holds`].
pub(crate) fn holds_any(function: &Function, plan: &DropInPlan) -> bool {
    FEATURE_SETS.iter().any(|feature_set| {
        Form::ALL.into_iter().any(|form| {
            ListingId::of_function(function, form, feature_set)
                .is_some_and(|listing| holds(&listing, plan))
        })
    })
}

/// `packaged_feature_sets` returns the rows of the CPU feature sets whose listings the package
/// carries ([`FeatureSet::packaged`]), in the order of [`FEATURE_SETS`].
pub(crate) fn packaged_feature_sets() -> impl Iterator<Item = &'static FeatureSet> {
    FEATURE_SETS
        .iter()
        .filter(|feature_set| feature_set.packaged)
}

/// The pairs of a key type and a carried type that the padded key-value sort of design decision
/// D21 calls. A float key sorts as the signed integer of equal width, so no pair has a float key
/// (`crates/sort-functions/sortnet-mlir/src/pairs.rs`).
const KV_PADDED_PAIRS: [(Element, Element); 4] = [
    (Element::U32, Element::U32),
    (Element::I32, Element::U32),
    (Element::U64, Element::U64),
    (Element::I64, Element::U64),
];

/// The release holds the plain sorts and the key-value sorts, which are the families of design
/// decision D25 whose functions the drop-in sorts offer. A key-value listing is kept only for a
/// pair of a key type and a carried type that the drop-in sort of the feature set names: the family
/// generates and tests many more pairs than the drop-in sort names, and no method of a package
/// calls the listings of the pairs left out. The padded key-value sort sorts ascending alone,
/// because the split rounds hand every longer pair of slices to the ascending listing. Every other
/// family of the plan has no listing in a package, because the release holds no function of the
/// family: no top-k selection of design decision D24, no stable key-value sort, no top-k selection
/// that answers beside the carried values, and no merge.
///
/// The masked listing of a plain sort stays in only at a size a dispatcher of the drop-in sort
/// calls, which is where `plan` says the run writes the listing. The picker of design decision D21
/// sends every length to one size, so a listing of another size answers to no arm of no dispatcher,
/// and a package that carried such a listing would carry a listing nothing calls. The aligned
/// listing stays in up to [`crate::bindings::longest_padded_sort`] of the type, because a longer
/// slice goes to another route than an aligned array (design decision D25).
fn holds_kind(listing: &ListingId, plan: &DropInPlan) -> bool {
    match &listing.kind {
        ListingKind::Sort { .. } => holds_reaches(listing, plan),
        ListingKind::KeyValue { key, carried, .. } => {
            if listing.feature_set.masked_move {
                KV_DROP_IN_PAIRS.contains(&(*key, *carried))
            } else {
                KV_PADDED_PAIRS.contains(&(*key, *carried))
                    && listing.order == catalog::Order::Ascending
            }
        }
        // The listing of a network that `cargo xtask lower` named after a data file is no
        // sort of the catalog, and no dispatcher of the drop-in sort calls the listing.
        ListingKind::Experiment { .. }
        | ListingKind::TopK { .. }
        | ListingKind::StableKeyValue { .. }
        | ListingKind::TopKKeyValue { .. }
        | ListingKind::Merge { .. }
        | ListingKind::GpuSort { .. } => false,
    }
}

/// `holds_reaches` tells whether the drop-in sort of the feature set of a plain
/// sort reaches the size of the listing: the masked sort reaches the sizes the
/// dispatcher of the masked sort calls, and the padded sort the sizes up to the
/// longest slice of the type.
fn holds_reaches(listing: &ListingId, plan: &DropInPlan) -> bool {
    match listing.feature_set.masked_move {
        true => plan.writes(listing),
        false => {
            listing.kind.length() <= crate::bindings::longest_padded_sort(listing.element().bits())
        }
    }
}

/// The release holds the pointer form of the feature set with a masked move, and at the four
/// without one the form of [`catalog::padded_form`]: the drop-in sort of the first reads and
/// writes exactly the values of a slice under a mask of their own count, and the drop-in sort
/// of the other four copies the last values of a slice into an array (design decisions D6,
/// D17, D20, D21 and D25). A multi form is a caller's layout decision rather
/// than one array, and no module of a package calls one.
fn holds_form(listing: &ListingId) -> bool {
    let want = match listing.feature_set.masked_move {
        true => Some(Form::Pointer),
        false => catalog::padded_form(listing.element(), listing.kind.length()),
    };
    want == Some(listing.form)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::Order::{self, Ascending, Descending};
    use std::collections::BTreeSet;
    use std::sync::LazyLock;

    /// Every listing of the CPU families, by file name.
    fn listings() -> &'static Listings {
        static LISTINGS: LazyLock<Listings> = LazyLock::new(|| {
            let mut map = BTreeMap::new();
            for family in crate::fixtures::cpu_families() {
                map.extend(catalog::listing_map(family));
            }
            Listings { map }
        });
        &LISTINGS
    }

    /// The answer of the drop-in picker of the run that wrote `generated/`, which `cargo xtask
    /// package` reads too.
    fn plan() -> &'static DropInPlan {
        crate::fixtures::drop_in_plan()
    }

    /// `keeps` tells whether the release holds the listing of `kind` at the feature set `name`.
    fn keeps(kind: ListingKind, order: Order, form: Form, name: &str) -> bool {
        let feature_set = FeatureSet::row(name);
        let listing = ListingId {
            kind,
            order,
            form,
            feature_set,
        };
        holds(&listing, plan())
    }

    /// The sort of `length` values.
    fn sort(element: Element, length: u16) -> ListingKind {
        ListingKind::Sort { element, length }
    }

    /// The sort of `length` pairs.
    fn key_value((key, carried): (Element, Element), length: u16) -> ListingKind {
        ListingKind::KeyValue {
            key,
            carried,
            length,
        }
    }

    /// One feature set of the build has the masked move that the drop-in form needs. A second
    /// row of [`FeatureSet::masked_move`] would publish a feature set whose listings the
    /// drop-in sorts never call.
    #[test]
    fn one_feature_set_has_a_masked_move() {
        let holding = FEATURE_SETS.iter().filter(|row| row.masked_move);
        assert_eq!(
            holding.map(|row| row.name).collect::<Vec<_>>(),
            ["avx512"],
            "the feature sets with a masked move"
        );
    }

    /// The feature set with the masked move holds the pointer form of 16 values of every type
    /// that the feature set builds, in both orders, because the descending listing is faster
    /// than an ascending sort and a reversal (design decision D25). No other feature set holds
    /// a pointer form, and no feature set holds a multi form (design decision D17).
    #[test]
    fn the_masked_move_decides_who_holds_the_pointer_form() {
        for row in FEATURE_SETS.iter() {
            for element in Element::ALL {
                for order in Order::ALL {
                    let case = format!("{} {element:?} {order:?}", row.name);
                    assert_eq!(
                        keeps(sort(element, 16), order, Form::Pointer, row.name),
                        row.masked_move && row.builds(element),
                        "{case}: the pointer form of 16 values"
                    );
                    for size in [16, 128, 512] {
                        let held = |form| keeps(sort(element, size), order, form, row.name);
                        assert!(!held(Form::Multi), "{case}: the multi form of {size}");
                        assert!(
                            row.masked_move || !held(Form::Pointer),
                            "{case}: the pointer form of {size}"
                        );
                    }
                }
            }
        }
    }

    /// The release holds the masked listing of the largest generated size, because the drop-in
    /// sort reaches 512 values (design decisions D20 and D21).
    #[test]
    fn the_package_holds_the_drop_in_listing_of_512_values() {
        for kind in [sort(Element::ALL[0], 512), sort(Element::U32, 256)] {
            assert!(keeps(kind, Ascending, Form::Pointer, "avx512"));
        }
    }

    /// The package of a CPU feature set without a masked move holds the plain sort of every
    /// type the feature set builds, in both orders: the aligned form of one register and the
    /// parts form of the longest slice that the padded route of design decision D21 sorts. No
    /// padded route reads a listing of the feature set with a masked move.
    #[test]
    fn a_padded_listing_goes_into_the_package_of_a_feature_set_without_a_masked_move() {
        for name in ["avx2", "sse42", "neon", "sve2", "avx512"] {
            let row = FeatureSet::row(name);
            for element in Element::ALL {
                let longest = crate::bindings::longest_padded_sort(element.bits());
                let register = 256 / element.bits();
                for order in Order::ALL {
                    for length in [register, longest, longest + register, longest - 1] {
                        for form in [Form::Aligned, Form::Parts] {
                            let held = [(register, Form::Aligned), (longest, Form::Parts)];
                            let wanted = !row.masked_move
                                && row.builds(element)
                                && held.contains(&(length, form));
                            assert_eq!(
                                keeps(sort(element, length), order, form, name),
                                wanted,
                                "{name}: the {form:?} form of {length} {element:?} values"
                            );
                        }
                    }
                }
            }
        }
    }

    /// A feature set without a masked move holds the ascending key-value sorts of the pairs
    /// that the split rounds call, and no other key-value sort.
    #[test]
    fn a_key_value_listing_goes_into_the_package_of_a_feature_set_without_a_masked_move() {
        for name in ["avx2", "sse42", "neon", "sve2"] {
            for pair in KV_PADDED_PAIRS {
                for (order, wanted) in [(Ascending, true), (Descending, false)] {
                    assert_eq!(
                        keeps(key_value(pair, 16), order, Form::Parts, name),
                        wanted,
                        "{name}: the {order:?} key-value sort of {pair:?}"
                    );
                }
            }
            let other = key_value((Element::U16, Element::U16), 16);
            assert!(!keeps(other, Ascending, Form::Parts, name), "{name}");
        }
    }

    /// The two feature sets of the 16-bit float compare hold no listing, because no drop-in
    /// sort takes a 16-bit float (design decision D25).
    #[test]
    fn a_feature_set_built_for_a_16_bit_float_holds_no_listing() {
        for name in ["avx512fp16", "avx102"] {
            for element in Element::ALL {
                for order in Order::ALL {
                    for form in Form::ALL {
                        for size in [16, 128, 512] {
                            assert!(
                                !keeps(sort(element, size), order, form, name),
                                "{name} holds the {form:?} form of {size} {element:?} values"
                            );
                        }
                    }
                }
            }
        }
    }

    /// No package holds a listing of the GPU family or of a top-k family, whose functions no
    /// drop-in sort calls (design decision D25).
    #[test]
    fn a_gpu_sort_and_a_top_k_listing_stay_out_of_every_package() {
        let gpu = ListingKind::GpuSort {
            key: Element::U32,
            length: 16,
        };
        assert!(!keeps(gpu, Ascending, Form::Pointer, "avx512"));
        for row in FEATURE_SETS.iter() {
            for element in [Element::U32, Element::I32, Element::F32] {
                for length in [32, 512] {
                    let kind = ListingKind::TopK {
                        element,
                        length,
                        k: 8,
                    };
                    assert!(
                        !keeps(kind, Ascending, Form::Pointer, row.name),
                        "{} holds a top-k listing of {length} {element:?} values",
                        row.name
                    );
                }
            }
        }
    }

    /// The masked key-value listings of the release are the pairs of the drop-in sort.
    #[test]
    fn the_release_holds_the_pairs_of_the_key_value_drop_in_sort() {
        for pair in KV_DROP_IN_PAIRS {
            for order in Order::ALL {
                for size in [16, 64, 256] {
                    assert!(
                        keeps(key_value(pair, size), order, Form::Pointer, "avx512"),
                        "the release leaves the {order:?} listing of {size} {pair:?} out"
                    );
                }
            }
        }
        for pair in [
            (Element::U8, Element::U8),
            (Element::U16, Element::U16),
            (Element::U64, Element::U32),
            (Element::I64, Element::U32),
            (Element::F64, Element::U32),
        ] {
            assert!(
                !KV_DROP_IN_PAIRS.contains(&pair),
                "{pair:?} is a drop-in pair"
            );
            for row in FEATURE_SETS.iter() {
                assert!(
                    !keeps(key_value(pair, 64), Ascending, Form::Pointer, row.name),
                    "{} holds a key-value listing of {pair:?}",
                    row.name
                );
            }
        }
    }

    /// The name of a listing file states the family, the type of the keys, the count of values,
    /// the order and the form of the listing. The release holds one of the listings below: the
    /// pointer form of the plain sort.
    #[test]
    fn the_name_of_a_listing_states_what_the_listing_sorts() {
        for row in [
            "sort_u32_16_asc_avx512: Sort U32 16 Ascending Aligned",
            "sort_u32_16_asc_ptr_avx512: Sort U32 16 Ascending Pointer",
            "sort_u32_16_asc_multi_avx512: Sort U32 16 Ascending Multi",
            "sort_f16_16_asc_avx512fp16: Sort F16 16 Ascending Aligned",
            "kv_u64_u32_256_asc_avx512: KeyValue U64 256 Ascending Aligned",
            "topk_u32_512_k8_avx512: TopK U32 512 Ascending Aligned",
            "topk_u32_512_k8_desc_avx512: TopK U32 512 Descending Aligned",
            "topk_u32_512_k8_ptr_avx512: TopK U32 512 Ascending Pointer",
            "topk_u32_512_k8_multi_avx512: TopK U32 512 Ascending Multi",
            "topk_u32_512_k8_desc_ptr_avx512: TopK U32 512 Descending Pointer",
            "topk_u32_512_k8_desc_multi_avx512: TopK U32 512 Descending Multi",
            "topk_kv_u64_u32_256_k8_avx512: TopKKeyValue U64 256 Ascending Aligned",
            "topk_kv_u64_u32_256_k8_desc_avx512: TopKKeyValue U64 256 Descending Aligned",
        ] {
            let (stem, facts) = row.split_once(": ").expect("a name and the facts");
            let (_, name) = stem.rsplit_once('_').expect("the name of a feature set");
            let listing = listings()
                .named(&format!("sortnet_{stem}"), FeatureSet::row(name))
                .unwrap_or_else(|| panic!("{stem} is no listing of {name}"));
            let (family, element) = (listing.kind.family(), listing.element());
            let (values, order, form) = (listing.values(), listing.order, listing.form);
            assert_eq!(
                format!("{family:?} {element:?} {values} {order:?} {form:?}"),
                facts,
                "{stem}"
            );
            let drop_in = stem == "sort_u32_16_asc_ptr_avx512";
            assert_eq!(holds(listing, plan()), drop_in, "{stem}");
        }
    }

    /// A name with a missing, a repeated or a misplaced part, or with the name of another
    /// feature set, is the name of no listing.
    #[test]
    fn a_name_that_is_not_a_listing_of_its_feature_set_is_no_listing() {
        for stem in [
            "sort_u32_16_asc_avx2",
            "sort_u32_16_asc_interleaved_avx512",
            "sort_u33_16_asc_avx512",
            "sort_u32_16_avx512",
            "select_512_avx512",
            "kv_u64_largest_256_asc_avx512",
            "kv_u64_256_asc_avx512",
            "kv_u64_asc_u32_256_avx512",
            "kv_u64_u32_256_asc_avx512_extra",
            "topk_u32_512_k8_ptr_desc_avx512",
            "topk_u32_512_k8_ptr_ptr_avx512",
            "topk_u32_512_k8_desc_ptr_multi_avx512",
            "topk_u32_512_8_avx512",
            "topk_u32_512_k_avx512",
            "topk_u32_512_avx512",
            "topk_u32_512_asc_avx512",
            "topk_u32_512_k8_avx512_avx512",
            "topk_u32_512_k8_avx2",
            "topk_u32_512_k8_asc_avx512",
            "topk_u32_512_desc_k8_avx512",
            "topk_u32_512_k8_desc_desc_avx512",
            "topk_kv_u64_256_k8_avx512",
            "topk_kv_u64_largest_256_k8_avx512",
            "topk_kv_u64_u32_256_asc_k8_avx512",
            "topk_kv_u64_u32_256_desc_k8_avx512",
            "topk_kv_u64_u32_256_8_avx512",
            "topk_kv_u64_u32_256_avx512",
            "topk_kv_u64_u32_256_k8_multi_avx512",
            "topk_kv_u64_u32_256_k8_desc_ptr_avx512",
            "topk_kv_u64_u32_256_k8_avx2",
        ] {
            let named = listings().named(&format!("sortnet_{stem}"), FeatureSet::row("avx512"));
            assert!(named.is_none(), "{stem} is a listing of AVX-512");
        }
        // The feature set holds the function, under the name of the type in small letters.
        let fp16 = FeatureSet::row("avx512fp16");
        let named = listings().named("sortnet_sort_F16_16_asc_avx512fp16", fp16);
        assert!(named.is_none(), "F16 is a listing of AVX-512 FP16");
    }

    /// The name of a file and the function of the catalog that the file came from describe one
    /// listing, so the walk of a folder and the bindings ask the release rule one question.
    #[test]
    fn a_file_name_and_a_function_of_the_catalog_answer_the_same() {
        let feature_set = FeatureSet::row("avx512");
        let name = "sortnet_sort_u32_16_asc_ptr_avx512";
        let from_name = listings().named(name, feature_set).expect("a listing");
        let from_function = crate::fixtures::sorts()
            .iter()
            .filter_map(|function| function.listing(Form::Pointer, feature_set))
            .find(|listing| listing.stem() == name)
            .expect("the catalog holds the sort of 16 values of u32 at the AVX-512 feature set");
        let facts = |listing: &ListingId| {
            assert!(std::ptr::eq(listing.feature_set, feature_set));
            (
                listing.values(),
                listing.element(),
                listing.order,
                listing.form,
            )
        };
        assert_eq!(facts(from_name), facts(&from_function));
        assert!(holds(from_name, plan()));
    }

    /// `cargo xtask lower` writes the listing of a network that the catalog does not hold, and
    /// no package carries such a listing.
    #[test]
    fn the_listing_of_an_experiment_stays_out_of_the_release() {
        let pair = sortnet_network::Pair::new(0, 1).unwrap();
        let network = sortnet_network::Network::new(16, vec![vec![pair]]).unwrap();
        let function = Function::experiment(
            sortnet_network::data::DataNetwork::Plain(network),
            Element::U32,
            Ascending,
            "sort_u32_16",
            "test".into(),
        );
        let listing = ListingId::of_form(&function, Form::Pointer, FeatureSet::row("avx512"));
        assert!(!holds(&listing, plan()));
    }

    /// The package writes the bindings of the functions with a listing that the release keeps:
    /// the sorts that a dispatcher calls and the pairs of the key-value drop-in sort.
    #[test]
    fn the_package_writes_the_bindings_of_the_functions_it_holds_a_listing_of() {
        let sort = crate::fixtures::sorts()
            .iter()
            .find(|sort| {
                sort.element() == Element::U32 && plan().calls(Element::U32, sort.length())
            })
            .expect("an arm of the dispatcher of u32 calls a size of the catalog");
        assert!(holds_any(sort, plan()), "a sort that a dispatcher calls");
        for function in crate::fixtures::key_values() {
            let pair = (function.element(), function.carried().unwrap());
            // A count that AVX-512 lacks has the ascending listing alone in the package.
            let called = function.builds_at(FeatureSet::row("avx512"))
                || function.order == catalog::Order::Ascending;
            assert_eq!(
                holds_any(function, plan()),
                KV_DROP_IN_PAIRS.contains(&pair) && called,
                "{pair:?} {}",
                function.symbol
            );
        }
        let others = [crate::fixtures::topks(), crate::fixtures::merges()];
        for function in others.into_iter().flatten() {
            assert!(!holds_any(function, plan()), "{}", function.symbol);
        }
    }

    /// The sizes that the arms of `generated/rust/dispatch.rs` call, by the name of the type.
    fn called_sizes() -> BTreeMap<&'static str, BTreeSet<u16>> {
        let path = crate::fixtures::root().join("generated/rust/dispatch.rs");
        let text = crate::files::read_file(&path).unwrap_or_else(|e| {
            panic!("{e}. cargo xtask gen writes the dispatchers of the drop-in sort")
        });
        Element::ALL
            .into_iter()
            .map(|element| {
                (
                    element.name(),
                    crate::fixtures::called_sizes(&text, element),
                )
            })
            .filter(|(_, sizes)| !sizes.is_empty())
            .collect()
    }

    /// The release holds the masked listing of a size exactly when an arm of a drop-in
    /// dispatcher calls the size (design decision D25).
    #[test]
    fn the_release_holds_the_masked_listing_of_every_size_a_drop_in_arm_calls() {
        let feature_set = FeatureSet::row("avx512");
        let called = called_sizes();
        let mut held = 0;
        let mut left_out = 0;
        for listing in listings().map.values().filter(|listing| {
            matches!(listing.kind, ListingKind::Sort { .. })
                && std::ptr::eq(listing.feature_set, feature_set)
                && listing.form == Form::Pointer
        }) {
            let calls = called
                .get(listing.element().name())
                .is_some_and(|sizes| sizes.contains(&listing.values()));
            assert_eq!(holds(listing, plan()), calls, "{}", listing.stem());
            held += usize::from(calls);
            left_out += usize::from(!calls);
        }
        let arms: usize = called.values().map(BTreeSet::len).sum();
        assert_eq!(
            held,
            arms * 2,
            "every size of an arm has a listing per order"
        );
        assert!(held > 0 && left_out > 0, "{held} held, {left_out} left out");
    }
}
