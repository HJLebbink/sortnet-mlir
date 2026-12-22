//! The rule that says which generated listings the release holds, and which it
//! leaves for a user to generate (design decision D25).
//!
//! The repository generates and tests every combination of the dimensions. A
//! package holds a selection of them, and the selection answers to five: the
//! family, the element type, the form, the CPU feature set, and the sizes a
//! dispatcher of the drop-in sort calls.
//! [`holds`] answers for one listing, and names each part of its answer once,
//! so that the package step and the test of the package read one rule.
//!
//! `cargo xtask package` applies the answer twice, and both times to the same
//! facts. It copies only the kept listings into a crate, and it writes the
//! bindings of that crate from the same answer. A package therefore holds no
//! method whose listing it left out, and the crate needs no `cfg` switch to
//! hide one.
//!
//! What the rule leaves out stays reachable: `cargo xtask gen` writes every
//! listing into `generated/` at the root of the repository, and a program that
//! needs one builds the crates of a checkout of this repository, whose build
//! scripts read that folder.

use std::collections::BTreeMap;

use crate::bindings::{DropInPlan, KV_DROP_IN_PAIRS};
use crate::catalog::{self, Element, Form, Function, ListingId, ListingKind};
use crate::generation::{FEATURE_SETS, FeatureSet};

/// The listings the catalog builds, each held by the name of the file that holds it. The
/// one writer of these names is [`ListingId::stem`], so a name outside a `Listings` is the
/// name of no listing of the build. `cargo xtask package` reads one set for both directions
/// of that check: a file whose name no listing has is an error that names the file, and a
/// listing the release keeps whose file is gone is an error that names the listing (design
/// decision D25).
pub(crate) struct Listings {
    map: BTreeMap<String, ListingId>,
}

impl Listings {
    /// `built` holds every CPU listing of `functions`, each by the name of the file that
    /// holds it, which is the answer of [`catalog::listing_map`].
    pub(crate) fn built(functions: &[Function]) -> Listings {
        Listings {
            map: catalog::listing_map(functions),
        }
    }

    /// `named` returns the listing that the file stem `stem` states at `feature_set`, and
    /// nothing when the catalog builds no listing of that name at that feature set. The
    /// folder of a listing states its feature set and its name states it too, so a file
    /// that one feature set owns in the folder of another states no listing there.
    pub(crate) fn named(&self, stem: &str, feature_set: &'static FeatureSet) -> Option<&ListingId> {
        let listing = self.map.get(stem)?;
        std::ptr::eq(listing.feature_set, feature_set).then_some(listing)
    }

    /// `held` returns every listing of `feature_set` that the release keeps, in the order
    /// of their file names. The bindings of a crate name one method for each of them, and
    /// its build script assembles the file that defines the symbol the method calls, so
    /// each of them needs a file (design decision D25). `plan` is the drop-in picker's
    /// answer, which the bindings of the package are written from too, so a crate carries
    /// a masked listing exactly where one of its dispatchers calls it.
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
/// crate it stages.
///
/// Both variants carry [`DropInPlan`], the answer of the picker of design decision D21 about
/// the sizes its dispatchers call, so a file that asks its scope what it keeps holds one
/// decision in hand rather than a copy of the dispatch file that already states it. The
/// two scopes of the repository read the plan of the run that writes `generated/`; a scope
/// that keeps everything answers yes before it looks at it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Scope<'a> {
    /// Every listing the repository generates.
    All(&'a DropInPlan),

    /// Only the listings the release holds.
    Release(&'a DropInPlan),
}

impl<'a> Scope<'a> {
    /// `keeps` tells whether bindings of this scope declare the listing of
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
/// [`crate::bindings::dispatch_rs`] writes its arms from, so the rule reads that decision
/// rather than a copy of the file which states it.
pub(crate) fn holds(listing: &ListingId, plan: &DropInPlan) -> bool {
    listing.feature_set.packaged
        && holds_kind(listing, plan)
        && holds_form(listing)
        && holds_element(listing.element(), listing.feature_set)
}

/// `holds_any` answers whether `function` has a listing of any form at any CPU feature
/// set that the release keeps. `cargo xtask package` reads it for the functions whose
/// bindings it writes, so a family the rule keeps nothing of reaches no bindings file,
/// and a family the rule later takes brings its functions along by itself (design
/// decision D25). `plan` is the drop-in picker's answer, as in [`holds`].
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

/// The release holds the plain sorts and the key-value sorts, which are the families
/// of design decision D25 whose functions the drop-in sorts offer. A key-value listing
/// is kept only for a pair of a key type and a carried type that the drop-in sort of the
/// feature set names: the family generates and tests many more pairs than that, and no
/// method of a package calls their listings. The padded key-value sort sorts ascending
/// alone, because the split rounds hand every longer pair of slices to the ascending
/// listing. Every other family of the plan has no listing in
/// a package, because the release holds no function of it: no top-k selection of design
/// decision D24, no stable key-value sort, no top-k selection that answers beside its
/// values, and no merge.
///
/// The masked listing of a plain sort stays in only at a size a dispatcher of the drop-in
/// sort calls, which is where `plan` says the run writes it. The picker of design decision
/// D21 sends every length to one size, so a listing of another size answers to no arm of
/// no dispatcher, and a package that carried it would carry a listing nothing calls. The
/// aligned listing stays in up to [`crate::bindings::longest_padded_sort`] of the type,
/// because a longer slice goes to another route than an aligned array (design decision D25).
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

/// `holds_reaches` tells whether the drop-in sort of the feature set of a plain sort reaches
/// the size of the listing: the masked sort reaches the sizes its dispatcher calls, and the
/// padded sort the sizes up to the longest slice of the type.
fn holds_reaches(listing: &ListingId, plan: &DropInPlan) -> bool {
    match listing.feature_set.masked_move {
        true => plan.writes(listing),
        false => {
            listing.kind.length() <= crate::bindings::longest_padded_sort(listing.element().bits())
        }
    }
}

/// The release holds no listing of an element type the CPU feature set does not build.
/// Such a listing exists neither in `generated/` nor in a package: a feature set
/// builds a type only when its `llc` flags turn on the feature that type's
/// hardware minimum and maximum need (`FeatureSet::builds`, design decision D6), so
/// meeting one means the folder holds a file that no run of this build wrote.
fn holds_element(element: Element, feature_set: &FeatureSet) -> bool {
    feature_set.builds(element)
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
    use crate::catalog::{Element, Kind, Order};
    use crate::generation::FEATURE_SETS;
    use std::collections::BTreeSet;
    use std::sync::LazyLock;

    /// Every listing the catalog builds, by the name of the file that holds it. Each
    /// family comes from [`crate::fixtures`], which builds it once for the whole test
    /// run, so the set costs the suite one build of the catalog and no test pays for it
    /// again. The GPU kernels are left out: their function answers through one PTX
    /// file and no crate assembles a listing of it.
    fn listings() -> &'static Listings {
        static LISTINGS: LazyLock<Listings> = LazyLock::new(|| {
            let mut map = BTreeMap::new();
            for family in [
                crate::fixtures::sorts(),
                crate::fixtures::topks(),
                crate::fixtures::topk_checks(),
                crate::fixtures::key_values(),
                crate::fixtures::topk_key_values(),
                crate::fixtures::merges(),
            ] {
                map.extend(catalog::listing_map(family));
            }
            Listings { map }
        });
        &LISTINGS
    }

    /// The drop-in picker's answer of the run that wrote `generated/`, which is what the
    /// rule below reads for the sizes a dispatcher calls. `cargo xtask package` reads the
    /// same rows, and the arms of `generated/rust/dispatch.rs` state the same answer.
    fn plan() -> &'static DropInPlan {
        crate::fixtures::drop_in_plan()
    }

    /// `holds` is [`super::holds`] read at the plan of the last run, so that every test of
    /// the module asks the rule the same question `cargo xtask package` asks it.
    fn holds(listing: &ListingId) -> bool {
        super::holds(listing, plan())
    }

    /// `holds_any` is [`super::holds_any`] read at the same plan.
    fn holds_any(function: &Function) -> bool {
        super::holds_any(function, plan())
    }

    fn listing(
        element: Element,
        size: u16,
        order: Order,
        form: Form,
        feature_set: &str,
    ) -> ListingId {
        let feature_set = FeatureSet::row(feature_set);
        ListingId {
            kind: ListingKind::Sort {
                element,
                length: size,
            },
            order,
            form,
            feature_set,
        }
    }

    /// The listing of the family that answers with the `k` values `order` names of
    /// `size` values of `element`, in `form`, at the feature set named `feature_set`.
    fn topk_listing(
        element: Element,
        size: u16,
        k: u16,
        order: Order,
        form: Form,
        feature_set: &str,
    ) -> ListingId {
        ListingId {
            kind: ListingKind::TopK {
                element,
                length: size,
                k,
            },
            order,
            form,
            feature_set: FeatureSet::row(feature_set),
        }
    }

    /// The key-value listing of `size` keys of `key` that carries a value of `carried`
    /// beside every key, in `form`, at the feature set named `feature_set`.
    fn key_value_listing(
        key: Element,
        carried: Element,
        size: u16,
        order: Order,
        form: Form,
        feature_set: &str,
    ) -> ListingId {
        ListingId {
            kind: ListingKind::KeyValue {
                key,
                carried,
                length: size,
            },
            order,
            form,
            feature_set: FeatureSet::row(feature_set),
        }
    }

    /// The listing of one case of the GPU family, which is the family of design decision
    /// D25 that `generated/asm/` holds no listing of at all.
    fn gpu_listing(element: Element, size: u16, order: Order, form: Form) -> ListingId {
        ListingId {
            kind: ListingKind::GpuSort {
                key: element,
                length: size,
                arch: crate::catalog::GPU_ARCH,
                version: crate::catalog::GPU_VERSION,
            },
            order,
            form,
            feature_set: FeatureSet::row("avx512"),
        }
    }

    /// Every feature set of the build except the one that runs the masked listings the
    /// drop-in sorts call.
    fn feature_sets_below_avx512() -> Vec<&'static str> {
        FEATURE_SETS
            .iter()
            .filter(|feature_set| !feature_set.masked_move)
            .map(|feature_set| feature_set.name)
            .collect()
    }

    /// One feature set of this build has the masked move that the drop-in form needs,
    /// and the release holds the listings of that one alone. A second row of
    /// [`FeatureSet::masked_move`] would publish a feature set whose listings the
    /// drop-in sorts never call, and no row would leave every package without the
    /// listings it does call.
    #[test]
    fn the_feature_set_with_a_masked_move_is_the_one_the_release_keeps() {
        let holding: Vec<&str> = FEATURE_SETS
            .iter()
            .filter(|feature_set| feature_set.masked_move)
            .map(|feature_set| feature_set.name)
            .collect();
        assert_eq!(
            holding,
            ["avx512"],
            "the release keeps the listings of the feature set with a masked move, and \
             exactly one feature set has one"
        );
    }

    /// The release holds both orders of a masked listing: the descending listing is
    /// faster than the ascending sort followed by a reversal of the slice, so a
    /// package answers a descending call with the generated sort and not with Rust's
    /// sort (design decision D25).
    #[test]
    fn the_release_holds_both_orders_of_a_drop_in_listing() {
        for order in Order::ALL {
            assert!(
                holds(&listing(Element::U32, 16, order, Form::Pointer, "avx512")),
                "the release leaves the {order:?} drop-in listing out"
            );
        }
    }

    /// No package holds a multi listing, of either order or any feature set (design
    /// decisions D17 and D25).
    #[test]
    fn a_multi_listing_stays_out_of_the_release() {
        for feature_set in FEATURE_SETS.iter().map(|feature_set| feature_set.name) {
            assert!(
                !holds(&listing(
                    Element::U32,
                    16,
                    Order::Ascending,
                    Form::Multi,
                    feature_set
                )),
                "{feature_set} holds a multi listing"
            );
        }
    }

    /// The release holds the masked listing of the largest generated size, because the
    /// drop-in sort reaches 512 values, and at the one feature set that has a masked
    /// move (design decisions D20, D21 and D25). Each feature set is read with a type it
    /// builds, so that the size is what would keep a listing out and not the type.
    #[test]
    fn the_package_holds_the_drop_in_listing_of_512_values() {
        for feature_set in FEATURE_SETS.iter() {
            let element = Element::ALL
                .iter()
                .copied()
                .find(|element| feature_set.builds(*element))
                .unwrap_or_else(|| panic!("{} builds no type of the catalog", feature_set.name));
            assert_eq!(
                holds(&listing(
                    element,
                    512,
                    Order::Ascending,
                    Form::Pointer,
                    feature_set.name
                )),
                feature_set.masked_move,
                "{} holds a drop-in sort of 512 {} values",
                feature_set.name,
                element.name()
            );
        }
        assert!(holds(&listing(
            Element::U32,
            256,
            Order::Ascending,
            Form::Pointer,
            "avx512"
        )));
    }

    /// The package of a CPU feature set without a masked move holds the aligned plain sort of
    /// every type the feature set builds, in both orders, up to the longest slice of the type,
    /// which is where the padded route of design decision D21 still calls an aligned listing.
    /// A longer slice goes to another route, and no padded route reads an aligned listing of
    /// the feature set with a masked move (design decisions D21 and D25).
    #[test]
    fn a_padded_listing_goes_into_the_package_of_a_feature_set_without_a_masked_move() {
        for feature_set in ["avx2", "sse42", "neon", "sve2"] {
            for element in Element::ALL {
                if !FeatureSet::row(feature_set).builds(element) {
                    continue;
                }
                let longest = crate::bindings::longest_padded_sort(element.bits());
                let register = 256 / element.bits();
                for order in Order::ALL {
                    for (length, form) in [
                        (register, Form::Aligned),
                        (longest, Form::Parts),
                        (longest + register, Form::Parts),
                        (longest - 1, Form::Parts),
                    ] {
                        for asked in [Form::Aligned, Form::Parts] {
                            let held = holds(&listing(element, length, order, asked, feature_set));
                            let wanted = asked == form && (length == register || length == longest);
                            assert_eq!(
                                held,
                                wanted,
                                "{feature_set}: the {asked:?} form of {length} {} values",
                                element.name()
                            );
                        }
                    }
                }
            }
        }
        for feature_set in ["avx512", "avx512fp16", "avx102"] {
            for form in [Form::Aligned, Form::Parts] {
                assert!(
                    !holds(&listing(
                        Element::U32,
                        16,
                        Order::Ascending,
                        form,
                        feature_set
                    )),
                    "{feature_set} holds a padded sort, where no padded route reads one"
                );
            }
        }
    }

    /// The package of a CPU feature set without a masked move holds the ascending
    /// key-value sort of every pair the padded key-value sort offers, and no other listing of
    /// the key-value family: no descending listing, because the split rounds hand every longer
    /// pair of slices to the ascending listing, and no pair beside the four of the padded sort
    /// (design decisions D18 and D25).
    #[test]
    fn a_key_value_listing_goes_into_the_package_of_a_feature_set_without_a_masked_move() {
        for feature_set in ["avx2", "sse42", "neon", "sve2"] {
            for (key, carried) in KV_PADDED_PAIRS {
                assert!(
                    holds(&key_value_listing(
                        key,
                        carried,
                        16,
                        Order::Ascending,
                        Form::Parts,
                        feature_set
                    )),
                    "{feature_set} holds no ascending key-value sort of {} keys with \
                     {} values",
                    key.name(),
                    carried.name()
                );
                assert!(
                    !holds(&key_value_listing(
                        key,
                        carried,
                        16,
                        Order::Descending,
                        Form::Parts,
                        feature_set
                    )),
                    "{feature_set} holds a descending key-value sort, which no split round calls"
                );
            }
            assert!(
                !holds(&key_value_listing(
                    Element::U16,
                    Element::U16,
                    16,
                    Order::Ascending,
                    Form::Parts,
                    feature_set
                )),
                "{feature_set} holds a key-value sort of a pair the padded sort does not offer"
            );
        }
    }

    /// The release holds the masked listing of every type the AVX-512 feature set
    /// builds, in both orders: those are the element types of the drop-in sort, and the
    /// two 16-bit floats are compared by the instructions of two later feature sets,
    /// whose crates the release does not publish (design decisions D3, D6 and D21).
    #[test]
    fn the_release_holds_a_drop_in_listing_of_every_type_the_feature_set_builds() {
        let feature_set = FeatureSet::row("avx512");
        for element in Element::ALL {
            for order in Order::ALL {
                assert_eq!(
                    holds(&listing(element, 16, order, Form::Pointer, "avx512")),
                    feature_set.builds(element),
                    "the release holds a drop-in sort of 16 {} values in {order:?} order: \
                     {}",
                    element.name(),
                    feature_set.builds(element)
                );
            }
        }
    }

    /// The drop-in form goes into the AVX-512 package alone, because only its
    /// register has a masked move (design decisions D21 and D25).
    #[test]
    fn the_drop_in_form_goes_into_the_avx512_package_only() {
        for feature_set in FEATURE_SETS.iter() {
            let kept = holds(&listing(
                Element::U32,
                16,
                Order::Ascending,
                Form::Pointer,
                feature_set.name,
            ));
            assert_eq!(
                kept, feature_set.masked_move,
                "{} holds a drop-in listing",
                feature_set.name
            );
        }
    }

    /// A package holds no listing of a type its feature set does not build, so the
    /// bindings of a feature set name no method that assembles nothing: the AVX-512
    /// package holds no `f16`, whose hardware compare needs the FP16 feature set, and
    /// the FP16 package holds nothing else, which exists for that compare
    /// (design decision D6).
    #[test]
    fn a_package_holds_no_listing_of_a_type_its_feature_set_does_not_build() {
        assert!(!holds(&listing(
            Element::F16,
            16,
            Order::Ascending,
            Form::Aligned,
            "avx512"
        )));
        assert!(!holds(&listing(
            Element::BF16,
            16,
            Order::Ascending,
            Form::Aligned,
            "avx512"
        )));
        assert!(!holds(&listing(
            Element::U32,
            16,
            Order::Ascending,
            Form::Aligned,
            "avx512fp16"
        )));
        assert!(!holds(&listing(
            Element::U32,
            16,
            Order::Ascending,
            Form::Aligned,
            "avx102"
        )));
    }

    /// A CPU feature set without a masked move holds no listing of the drop-in form and none of
    /// the multi-register form: the two dispatchers of the drop-in sort call the masked listings
    /// of the one feature set that has the masked move, and the padded route reads the aligned
    /// listing alone (design decisions D20, D21 and D25).
    #[test]
    fn a_feature_set_without_a_masked_move_holds_no_listing_of_another_form() {
        for feature_set in feature_sets_below_avx512() {
            let row = FeatureSet::row(feature_set);
            for element in Element::ALL {
                for order in Order::ALL {
                    for form in [Form::Pointer, Form::Multi] {
                        for size in [16_u16, 128, 512] {
                            assert!(
                                !holds(&listing(element, size, order, form, feature_set)),
                                "{feature_set} holds a {size} {} value listing of the {form:?} \
                                 form in {order:?} order",
                                element.name()
                            );
                        }
                    }
                }
            }
            assert!(
                !row.masked_move,
                "{feature_set} has no masked move, so no dispatcher calls its listings"
            );
        }
    }

    /// The two feature sets that exist for the hardware compare of a 16-bit float hold no
    /// listing at all, of any type, size, order or form: no drop-in sort reaches the one type
    /// either of them builds, so no package carries a file of theirs (design decisions D3, D6
    /// and D25).
    #[test]
    fn a_feature_set_built_for_a_16_bit_float_holds_no_listing() {
        for feature_set in ["avx512fp16", "avx102"] {
            for element in Element::ALL {
                for order in Order::ALL {
                    for form in Form::ALL {
                        for size in [16_u16, 128, 512] {
                            assert!(
                                !holds(&listing(element, size, order, form, feature_set)),
                                "{feature_set} holds a {size} {} value listing of the {form:?} \
                                 form in {order:?} order",
                                element.name()
                            );
                        }
                    }
                }
            }
        }
    }

    /// A listing of the GPU family has no place in a package: the family answers through
    /// one PTX file, no crate assembles a listing of it, and the drop-in sorts call no
    /// kernel (design decisions D11 and D25).
    #[test]
    fn a_listing_of_the_gpu_family_stays_out_of_the_release() {
        assert!(!holds(&gpu_listing(
            Element::U32,
            16,
            Order::Ascending,
            Form::Pointer
        )));
    }

    /// The top-k family of design decision D24 is generated and tested, and no
    /// package holds a listing of it, of any form: the release publishes no function of
    /// the family. One rule answers for every size, type and feature set, so the
    /// size of a package does not move with the family.
    #[test]
    fn a_top_k_listing_stays_out_of_every_package() {
        for name in FEATURE_SETS.iter().map(|feature_set| feature_set.name) {
            for element in [Element::U32, Element::I32, Element::F32] {
                for size in [32_u16, 512] {
                    let listing =
                        topk_listing(element, size, 8, Order::Ascending, Form::Pointer, name);
                    assert!(
                        !holds(&listing),
                        "{name} holds a top-k listing of {size} {} values",
                        element.name()
                    );
                }
            }
        }
    }

    /// The name of a top-k listing says its element type, its size and the `k` it
    /// answers with, then the order of the smallest form and the word of the
    /// pointer form or of the multi form, and the symbol carries the CPU feature
    /// set that the folder of the file also states. A name with a word more or
    /// less than that is no listing, so `cargo xtask package` stops on it rather
    /// than carry it.
    #[test]
    fn the_name_of_a_top_k_listing_names_its_element_its_size_and_its_k() {
        let feature_set = FeatureSet::row("avx512");
        let listing = listings()
            .named("sortnet_topk_u32_512_k8_avx512", feature_set)
            .expect("the top-k listing of the 8 largest of 512 u32 values is a listing");
        assert_eq!(listing.kind.family(), Kind::TopK);
        assert_eq!(listing.element(), Element::U32);
        assert_eq!(listing.values(), 512);
        assert_eq!(listing.order, Order::Ascending);
        assert_eq!(listing.form, Form::Aligned);
        assert!(!holds(listing), "the release holds a top-k listing");
        // The smallest form of the family names its order after the `k`, the way a
        // value sort names it.
        let smallest = listings()
            .named("sortnet_topk_u32_512_k8_desc_avx512", feature_set)
            .expect("the top-k listing of the 8 smallest of 512 u32 values is a listing");
        assert_eq!(smallest.kind.family(), Kind::TopK);
        assert_eq!(smallest.element(), Element::U32);
        assert_eq!(smallest.values(), 512);
        assert_eq!(smallest.order, Order::Descending);
        assert_eq!(smallest.form, Form::Aligned);
        assert!(!holds(smallest), "the release holds a top-k listing");
        // The pointer form and the multi form follow the `k` of the largest form
        // and the order of the smallest form.
        for (stem, order, form) in [
            (
                "sortnet_topk_u32_512_k8_ptr_avx512",
                Order::Ascending,
                Form::Pointer,
            ),
            (
                "sortnet_topk_u32_512_k8_multi_avx512",
                Order::Ascending,
                Form::Multi,
            ),
            (
                "sortnet_topk_u32_512_k8_desc_ptr_avx512",
                Order::Descending,
                Form::Pointer,
            ),
            (
                "sortnet_topk_u32_512_k8_desc_multi_avx512",
                Order::Descending,
                Form::Multi,
            ),
        ] {
            let listing = listings()
                .named(stem, feature_set)
                .unwrap_or_else(|| panic!("{stem} is a listing of the AVX-512 feature set"));
            assert_eq!(listing.kind.family(), Kind::TopK, "{stem}");
            assert_eq!(listing.values(), 512, "{stem}");
            assert_eq!(listing.order, order, "{stem}");
            assert_eq!(listing.form, form, "{stem}");
            assert!(!holds(listing), "the release holds {stem}");
        }
        // A symbol holds the feature set alone and the `k` of its answers after
        // the size, and no word after its order and its form.
        for stem in [
            // The form stands behind the order, not before it, and a form stands once.
            "sortnet_topk_u32_512_k8_ptr_desc_avx512",
            "sortnet_topk_u32_512_k8_ptr_ptr_avx512",
            "sortnet_topk_u32_512_k8_desc_ptr_multi_avx512",
            // The word after the size names no `k`.
            "sortnet_topk_u32_512_8_avx512",
            // The `k` holds no count.
            "sortnet_topk_u32_512_k_avx512",
            // The name leaves the `k` out, as the family name did before the count
            // became a parameter.
            "sortnet_topk_u32_512_avx512",
            "sortnet_topk_u32_512_asc_avx512",
            "sortnet_topk_u32_512_k8_avx512_avx512",
            // The feature set of the file is not the one its name ends in.
            "sortnet_topk_u32_512_k8_avx2",
            // The largest form carries no order marker, so `asc` names no listing.
            "sortnet_topk_u32_512_k8_asc_avx512",
            // The order of the smallest form stands after the `k`, not before it.
            "sortnet_topk_u32_512_desc_k8_avx512",
            "sortnet_topk_u32_512_k8_desc_desc_avx512",
        ] {
            assert!(
                listings().named(stem, feature_set).is_none(),
                "{stem} is no listing of the AVX-512 feature set"
            );
        }
    }

    /// The release holds the masked key-value listing of every pair of a key type and a
    /// carried type that the key-value drop-in sort of design decision D21 offers, in both
    /// orders and at every generated size, at the AVX-512 feature set: those are the
    /// pairs a caller of `sort_kv` reaches, and a package that left one out would sort
    /// it as Rust's sort does (design decisions D18, D21 and D25).
    #[test]
    fn the_release_holds_the_pairs_of_the_key_value_drop_in_sort() {
        for (key, carried) in KV_DROP_IN_PAIRS {
            for order in Order::ALL {
                for size in [16_u16, 64, 256] {
                    assert!(
                        holds(&key_value_listing(
                            key,
                            carried,
                            size,
                            order,
                            Form::Pointer,
                            "avx512"
                        )),
                        "the release leaves the {order:?} masked listing of {size} {} keys \
                         beside {} values out",
                        key.name(),
                        carried.name()
                    );
                }
            }
        }
    }

    /// The key-value family generates and tests many more pairs than the drop-in sort
    /// offers, and no package holds the listing of another pair: no method of a packaged
    /// crate calls it, and a package holds no listing nothing calls (design decision D25).
    #[test]
    fn a_key_value_pair_outside_the_drop_in_sort_stays_out_of_every_package() {
        for (key, carried) in [
            (Element::U8, Element::U8),
            (Element::U16, Element::U16),
            (Element::U64, Element::U32),
            (Element::I64, Element::U32),
            (Element::F64, Element::U32),
        ] {
            assert!(
                !KV_DROP_IN_PAIRS.contains(&(key, carried)),
                "{} keys beside {} values are a pair of the key-value drop-in sort, so the \
                 pair list above and this test disagree",
                key.name(),
                carried.name()
            );
            for name in FEATURE_SETS.iter().map(|feature_set| feature_set.name) {
                assert!(
                    !holds(&key_value_listing(
                        key,
                        carried,
                        64,
                        Order::Ascending,
                        Form::Pointer,
                        name
                    )),
                    "{name} holds a key-value listing of {} keys beside {} values",
                    key.name(),
                    carried.name()
                );
            }
        }
    }

    /// The name of a listing of the top-k family that answers beside its values
    /// names the key type, the type of a value, the count of keys and the `k` it
    /// answers with, and nothing else: the family has the one form, and its symbol
    /// holds the CPU feature set the folder of the file states too. A name with a
    /// word more or less than that is no listing, so `cargo xtask package` stops on
    /// it rather than carry it. The family is generated and tested, and no package
    /// holds a listing of it: its release core set is chosen when the family is
    /// released, like every family of design decision D25 beside the value sorts.
    #[test]
    fn the_name_of_a_top_k_key_value_listing_names_both_types_its_size_and_its_k() {
        let feature_set = FeatureSet::row("avx512");
        let listing = listings()
            .named("sortnet_topk_kv_u64_u32_256_k8_avx512", feature_set)
            .expect(
                "the listing of the 8 largest of 256 u64 keys beside their u32 values is a listing",
            );
        assert_eq!(listing.kind.family(), Kind::TopKKeyValue);
        assert_eq!(listing.element(), Element::U64);
        assert_eq!(listing.values(), 256);
        assert_eq!(listing.order, Order::Ascending);
        assert_eq!(listing.form, Form::Aligned);
        assert!(
            !holds(listing),
            "the release holds a listing of the family that answers beside its keys"
        );
        // The smallest form of the family names its order behind the `k`, the way the
        // plain family does, and holds no other word (design decision D24).
        let smallest = listings()
            .named("sortnet_topk_kv_u64_u32_256_k8_desc_avx512", feature_set)
            .expect(
                "the listing of the 8 smallest of 256 u64 keys beside their u32 values is a \
                 listing",
            );
        assert_eq!(smallest.kind.family(), Kind::TopKKeyValue);
        assert_eq!(smallest.order, Order::Descending);
        assert_eq!(smallest.form, Form::Aligned);
        assert!(!holds(smallest));
        for stem in [
            // The value type is missing, and the count stands in its place.
            "sortnet_topk_kv_u64_256_k8_avx512",
            // The word between the two types names no type.
            "sortnet_topk_kv_u64_largest_256_k8_avx512",
            // The answers come in any order, so the name holds no order.
            "sortnet_topk_kv_u64_u32_256_asc_k8_avx512",
            // The order of the smallest form stands after the `k`, not before it.
            "sortnet_topk_kv_u64_u32_256_desc_k8_avx512",
            // The word after the count names no `k`.
            "sortnet_topk_kv_u64_u32_256_8_avx512",
            // The `k` of the answers is missing.
            "sortnet_topk_kv_u64_u32_256_avx512",
            // The family has no multi form.
            "sortnet_topk_kv_u64_u32_256_k8_multi_avx512",
            // The family has no pointer form.
            "sortnet_topk_kv_u64_u32_256_k8_desc_ptr_avx512",
            // The feature set of the file is not the one its name ends in.
            "sortnet_topk_kv_u64_u32_256_k8_avx2",
        ] {
            assert!(
                listings().named(stem, feature_set).is_none(),
                "{stem} is no listing of the AVX-512 feature set"
            );
        }
    }

    /// The name of a key-value listing names its key type, the type of its carried
    /// array, and the count of keys, in that order, and then its order and its
    /// form like a value sort does. The carried type has to name a type: nothing of
    /// the release rule reads it, and a name that holds a word instead of a type is
    /// no listing, so `cargo xtask package` stops on it rather than carry it.
    #[test]
    fn the_name_of_a_key_value_listing_names_its_key_its_carried_type_and_its_size() {
        let feature_set = FeatureSet::row("avx512");
        let listing = listings()
            .named("sortnet_kv_u64_u32_256_asc_avx512", feature_set)
            .expect("the key-value listing of 256 u64 keys and a u32 carried vector is a listing");
        assert_eq!(listing.kind.family(), Kind::KeyValue);
        assert_eq!(listing.element(), Element::U64);
        assert_eq!(listing.values(), 256);
        assert_eq!(listing.order, Order::Ascending);
        assert_eq!(listing.form, Form::Aligned);
        assert!(!holds(listing), "the release holds a key-value listing");
        for stem in [
            // The word between the key type and the count names no type.
            "sortnet_kv_u64_largest_256_asc_avx512",
            // The carried type is missing, and the count stands in its place.
            "sortnet_kv_u64_256_asc_avx512",
            // The count follows the carried type, not the other way round.
            "sortnet_kv_u64_asc_u32_256_avx512",
            // The name holds a word more than the form allows.
            "sortnet_kv_u64_u32_256_asc_avx512_extra",
        ] {
            assert!(
                listings().named(stem, feature_set).is_none(),
                "{stem} is no listing of the AVX-512 feature set"
            );
        }
    }

    /// The name of a listing says its element type, its size, its order and its
    /// form. The catalog builds one listing per name, and the release rule answers for
    /// the listing that a file name states. The three forms of one function differ
    /// only in what follows the order.
    #[test]
    fn the_name_of_a_listing_names_its_size_its_order_and_its_form() {
        let feature_set = FeatureSet::row("avx512");
        let aligned = listings()
            .named("sortnet_sort_u32_16_asc_avx512", feature_set)
            .expect("the aligned form of 16 u32 values is a listing");
        let drop_in = listings()
            .named("sortnet_sort_u32_16_asc_ptr_avx512", feature_set)
            .expect("the drop-in form of 16 u32 values is a listing");
        let multi = listings()
            .named("sortnet_sort_u32_16_asc_multi_avx512", feature_set)
            .expect("the multi form of 16 u32 values is a listing");
        for listing in [&aligned, &drop_in, &multi] {
            assert_eq!(listing.kind.family(), Kind::Sort);
            assert_eq!(listing.element(), Element::U32);
            assert_eq!(listing.values(), 16);
            assert_eq!(listing.order, Order::Ascending);
            assert!(std::ptr::eq(listing.feature_set, feature_set));
        }
        assert_eq!(aligned.form, Form::Aligned);
        assert_eq!(drop_in.form, Form::Pointer);
        assert_eq!(multi.form, Form::Multi);
    }

    /// The name of a listing of a 16-bit float holds the name of the type in a
    /// symbol, `f16` or `bf16`, and not the name of the Rust newtype that the
    /// bindings of its feature set write into a signature.
    #[test]
    fn the_name_of_a_listing_names_a_16_bit_float_as_its_symbol_does() {
        let fp16 = FeatureSet::row("avx512fp16");
        let listing = listings()
            .named("sortnet_sort_f16_16_asc_avx512fp16", fp16)
            .expect("the aligned form of 16 f16 values is a listing");
        assert_eq!(listing.element(), Element::F16);
        assert_ne!(listing.element().rust_type(), listing.element().name());
        assert!(
            !holds(listing),
            "the aligned listing of a 16-bit float is no part of a package"
        );
        assert!(
            listings()
                .named("sortnet_sort_F16_16_asc_avx512fp16", fp16)
                .is_none(),
            "a name built from the Rust type of the element is no listing"
        );
    }

    /// A name that holds no listing of the feature set it sits under is no listing:
    /// `cargo xtask gen` prunes such a file, and a package holds none of it.
    #[test]
    fn a_name_that_is_not_a_listing_of_its_feature_set_is_no_listing() {
        let feature_set = FeatureSet::row("avx512");
        for stem in [
            // The feature set of the file is not the feature set its name ends in.
            "sortnet_sort_u32_16_asc_avx2",
            // No form of the function ends in this word.
            "sortnet_sort_u32_16_asc_interleaved_avx512",
            // No element type of the build carries this name.
            "sortnet_sort_u33_16_asc_avx512",
            // The order is missing.
            "sortnet_sort_u32_16_avx512",
            // A listing of the ktop program, which is no sort function.
            "select_512_avx512",
        ] {
            assert!(
                listings().named(stem, feature_set).is_none(),
                "{stem} is no listing of the AVX-512 feature set"
            );
        }
    }

    /// A file name and a function of the catalog answer the same, because both
    /// build one [`ListingId`].
    #[test]
    fn a_file_name_and_a_function_of_the_catalog_answer_the_same() {
        let feature_set = FeatureSet::row("avx512");
        let name = "sortnet_sort_u32_16_asc_ptr_avx512";
        let from_name = listings().named(name, feature_set).expect("a listing");
        let from_function = crate::fixtures::sorts()
            .iter()
            .find_map(|function| {
                function
                    .listing(Form::Pointer, feature_set)
                    .filter(|listing| listing.stem() == name)
            })
            .expect("the catalog holds the sort of 16 values of u32 at the AVX-512 feature set");
        assert_eq!(from_name.values(), from_function.values());
        assert_eq!(from_name.element(), from_function.element());
        assert_eq!(from_name.order, from_function.order);
        assert_eq!(from_name.form, from_function.form);
        assert!(std::ptr::eq(
            from_name.feature_set,
            from_function.feature_set
        ));
        assert!(holds(from_name));
    }

    /// A listing of the one form the release keeps, of a network that `cargo xtask
    /// lower` named after a data file, is no sort of the catalog and stays out of a
    /// package: no dispatcher of the drop-in sort calls it (design decision D25).
    #[test]
    fn the_listing_of_an_experiment_stays_out_of_the_release() {
        let network = sortnet_network::Network::new(
            16,
            vec![vec![sortnet_network::Pair::new(0, 1).unwrap()]],
        )
        .unwrap();
        let function = Function::experiment(
            sortnet_network::data::DataNetwork::Plain(network),
            Element::U32,
            Order::Ascending,
            "sort_u32_16",
            "test".into(),
        );
        let feature_set = FeatureSet::row("avx512");
        let listing = ListingId::of_form(&function, Form::Pointer, feature_set);
        assert!(
            !holds(&listing),
            "the release holds a listing that `cargo xtask lower` wrote for a network of its own"
        );
    }

    /// The functions whose bindings `cargo xtask package` writes are exactly those with
    /// a listing the rule keeps: a sort and a key-value sort of a pair the drop-in sorts
    /// offer answer yes, and a function of a family no package holds a function of
    /// answers no (design decision D25).
    #[test]
    fn the_package_writes_the_bindings_of_the_functions_it_holds_a_listing_of() {
        let sort = crate::fixtures::sorts()
            .iter()
            .find(|function| {
                function.element() == Element::U32 && plan().calls(Element::U32, function.length())
            })
            .expect("an arm of the dispatcher of u32 calls a size of the catalog");
        assert!(
            holds_any(sort),
            "a sort of the catalog has a drop-in listing in a package"
        );
        for function in crate::fixtures::key_values() {
            let pair = (function.element(), function.carried().unwrap());
            assert_eq!(
                holds_any(function),
                KV_DROP_IN_PAIRS.contains(&pair),
                "{} keys beside a value of {} hold no listing that the release keeps",
                function.element().name(),
                function.carried().unwrap().name()
            );
        }
        for function in crate::fixtures::topks() {
            assert!(
                !holds_any(function),
                "a top-k function of the catalog holds a listing the release keeps"
            );
        }
        for function in crate::fixtures::merges() {
            assert!(
                !holds_any(function),
                "a merge of the catalog holds a listing the release keeps"
            );
        }
    }

    /// The sizes the arms of `generated/rust/dispatch.rs` call, by the type they sort, in
    /// either order. An arm is one line of a picker, and the name of the function it calls
    /// is the only place the file states the size behind that arm. A type whose pickers
    /// hold no arm has no entry.
    fn called_sizes() -> BTreeMap<&'static str, BTreeSet<u16>> {
        let path = crate::fixtures::root().join("generated/rust/dispatch.rs");
        let text = crate::files::read_file(&path).unwrap_or_else(|e| {
            panic!("{e}. cargo xtask gen writes the dispatchers of the drop-in sort")
        });
        let mut called: BTreeMap<&'static str, BTreeSet<u16>> = BTreeMap::new();
        for element in Element::ALL {
            let sizes: BTreeSet<u16> = Order::ALL
                .into_iter()
                .flat_map(|order| crate::fixtures::arms(&text, element.name(), order))
                .map(|(_, _, size)| size)
                .collect();
            if !sizes.is_empty() {
                called.insert(element.name(), sizes);
            }
        }
        called
    }

    /// A size an arm of a picker calls stands behind at least one length of a caller, so
    /// the dispatcher of that type calls its masked listing in both orders, and the release
    /// holds both of those listings: a package that dropped one would leave the arm calling
    /// a method its own crate declares nothing for (design decisions D21 and D25). Read this
    /// test with the one below it: together they pin the rule to the arms of the dispatch
    /// file, in both directions (rule 9).
    #[test]
    fn the_release_holds_the_masked_listing_of_every_size_a_drop_in_arm_calls() {
        let mut checked = 0;
        for (name, sizes) in called_sizes() {
            let element = crate::lower::parse_element(name).unwrap_or_else(|e| panic!("{e}"));
            for size in sizes {
                for order in Order::ALL {
                    let kept = listing(element, size, order, Form::Pointer, "avx512");
                    assert!(
                        holds(&kept),
                        "an arm of the dispatcher of {name} calls the {order:?} listing of \
                         {size} values, and the release leaves it out"
                    );
                    checked += 1;
                }
            }
        }
        assert!(
            checked > 0,
            "the dispatch file calls no size, so this test checks nothing"
        );
    }

    /// A size no arm calls answers to no length of no caller, so the release holds no
    /// masked listing of it: a package carries the listings its own methods call, and the
    /// 104 masked listings no arm named cost 801 KiB before the rule read the plan (design
    /// decisions D20, D21 and D25).
    #[test]
    fn the_release_holds_no_masked_listing_of_a_size_no_drop_in_arm_calls() {
        let feature_set = FeatureSet::row("avx512");
        let called = called_sizes();
        let mut checked = 0;
        for listing in listings().map.values() {
            if !matches!(listing.kind, ListingKind::Sort { .. })
                || !std::ptr::eq(listing.feature_set, feature_set)
                || listing.form != Form::Pointer
            {
                continue;
            }
            let reaches_an_arm = called
                .get(listing.element().name())
                .is_some_and(|sizes| sizes.contains(&listing.values()));
            if !reaches_an_arm {
                assert!(
                    !holds(listing),
                    "the release holds {}, of a size no arm of a dispatcher calls",
                    listing.stem()
                );
                checked += 1;
            }
        }
        assert!(
            checked > 0,
            "every masked listing of the catalog stands behind an arm, so this test checks \
             nothing"
        );
    }
}
