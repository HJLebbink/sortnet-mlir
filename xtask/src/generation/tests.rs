use super::*;
use crate::counts;
use crate::fixtures;
use crate::listing::Align;
use sortnet_cli::Filter;

mod delegation;
mod forms;
mod llc_flags;
mod ranking;
mod run;

/// `sort` returns the sort function of the catalog that carries `symbol`, for a
/// test that names one row of the family by the name its listing wears.
fn sort(symbol: &str) -> &'static catalog::Function {
    fixtures::sorts()
        .iter()
        .find(|function| function.symbol == symbol)
        .unwrap_or_else(|| panic!("the sort family of data/ holds no {symbol}"))
}

/// `units_of` returns the listings `function` makes, counting each candidate
/// that `lowered` names at its feature set in each of its forms: the sort itself,
/// the pointer form at the feature set that has a mask for it, and the multi form
/// (design decisions D21 and D17). The count follows those decisions for a value
/// sort, which is the family [`fixtures::sorts`] holds, and does not read
/// [`catalog::Function::forms`], so the two answer independently.
fn units_of(
    function: &catalog::Function,
    lowered: impl Fn(&FeatureSet, &[catalog::Variant]) -> usize,
) -> usize {
    assert_eq!(
        function.family(),
        catalog::Kind::Sort,
        "{}: the counter of the progress line reads the value sorts alone",
        function.symbol
    );
    function
        .feature_sets()
        .iter()
        .copied()
        .zip(function.candidates())
        .map(|(feature_set, candidates)| {
            assert!(
                !candidates.is_empty(),
                "{} has no candidate at {}",
                function.symbol,
                feature_set.name
            );
            let pointer = usize::from(function.extra_forms && feature_set.masked_move);
            let parts = usize::from(function.front().is_some() && !feature_set.masked_move);
            let multi = usize::from(function.extra_forms);
            lowered(feature_set, candidates) * (1 + pointer + parts + multi)
        })
        .sum()
}

/// `listings_of` is the pairing rule of [`candidates_to_lower`] written beside the
/// call to it, so that the three counters read the number of listings of a network
/// from the two options it is offered: it stands once, once more where the feature
/// set charges for a written select mask, and a second time with the other answer
/// of the `lowering` option where one measured limit decides the route alone.
fn listings_of(
    function: &catalog::Function,
    feature_set: &FeatureSet,
    networks: &[catalog::Variant],
) -> usize {
    let answers = 1 + usize::from(feature_set.shares_masks());
    networks
        .iter()
        .map(|variant| {
            let forced = another_lowering_pays(function.element(), feature_set, variant).is_some();
            answers * (1 + usize::from(forced))
        })
        .sum()
}

/// The listing of the function of the Arm tests, which both Arm feature sets share
/// verbatim, as `llc` writes it: the same code at both feature sets is the same
/// text, because the name of the feature set reaches the file name only later.
const TWO_LISTING: &str = "sortnet_lower_two_u32_asc:\n\tret\n";

/// `two` is the function of the Arm tests: two `u32` values, ascending.
fn two() -> catalog::Function {
    catalog::two(catalog::Order::Ascending)
}

/// `arm_feature_sets` returns the two Arm feature sets of `two()`, one candidate each,
/// with the given listing and the given cycles per call.
fn arm_feature_sets<'a>(
    function: &'a catalog::Function,
    neon: &str,
    neon_cycles: Option<f64>,
    sve2: &str,
    sve2_cycles: Option<f64>,
) -> Vec<FeatureSetBuild<'a>> {
    let build = |name: &'static str, listing: &str, cycles| {
        // The feature set and its candidate list come from the function, so the two
        // cannot drift apart when a feature set builds only some element types.
        let (index, feature_set) = function
            .feature_sets()
            .iter()
            .enumerate()
            .find(|(_, feature_set)| feature_set.name == name)
            .unwrap_or_else(|| panic!("the function is not built at {name}"));
        FeatureSetBuild::of_modelled_listings(
            feature_set,
            &function.candidates()[index][0],
            &[listing],
            cycles,
        )
    };
    vec![
        build(NEON_SET, neon, neon_cycles),
        build(SVE2_SET, sve2, sve2_cycles),
    ]
}

/// `writes` tells whether `lowered` holds a listing of `symbol` at `feature_set`.
fn writes(lowered: &Lowered, feature_set: &str, symbol: &str) -> bool {
    let path = Path::new(ASM_DIR)
        .join(feature_set)
        .join(format!("{symbol}_{feature_set}.s"));
    lowered.outputs.iter().any(|output| output.path == path)
}

/// `listing_of` returns the text of the listing `lowered` writes for
/// `symbol` at `feature_set`, or `None` when it writes no such listing.
fn listing_of<'a>(lowered: &'a Lowered, feature_set: &str, symbol: &str) -> Option<&'a str> {
    let path = Path::new(ASM_DIR)
        .join(feature_set)
        .join(format!("{symbol}_{feature_set}.s"));
    lowered
        .outputs
        .iter()
        .find(|output| output.path == path)
        .map(|output| output.text.as_str())
}

/// The plain listing of the `u32` function of the width tests at the
/// AVX-512 feature set, and at the AVX2 feature set. The codes differ in one way: one
/// register of sixteen lanes, or two registers of eight.
const OWN_512: &str = "sortnet_lower_two_u32_asc:\n\tvpminud\tzmm0, zmm0, zmm1\n\tret\n";
const PLAIN_256: &str = "sortnet_lower_two_u32_asc:\n\tvpminud\tymm0, ymm0, ymm1\n\tret\n";

/// `x86_feature_sets` returns the AVX-512 and the AVX2 feature set of `function`, one
/// candidate each, with the given listings and modelled costs. `own_multi`
/// and `plain_multi` add the multi form at their feature set.
fn x86_feature_sets<'a>(
    function: &'a catalog::Function,
    own: &str,
    own_cycles: Option<f64>,
    own_multi: Option<&str>,
    plain: &str,
    plain_cycles: Option<f64>,
    plain_multi: Option<&str>,
) -> Vec<FeatureSetBuild<'a>> {
    let build = |name: &str, listing: &str, cycles: Option<f64>, multi: Option<&str>| {
        let (index, feature_set) = function
            .feature_sets()
            .iter()
            .enumerate()
            .find(|(_, feature_set)| feature_set.name == name)
            .unwrap_or_else(|| panic!("the function is not built at {name}"));
        let variant = &function.candidates()[index][0];
        let mut build =
            FeatureSetBuild::of_modelled_listings(feature_set, variant, &[listing], cycles);
        *build.forms.get_mut(Form::Multi) = multi
            .iter()
            .map(|raw| Built::fake(variant, raw, cycles, false, None))
            .collect();
        build
    };
    vec![
        build(AVX512_SET, own, own_cycles, own_multi),
        build(AVX2_SET, plain, plain_cycles, plain_multi),
    ]
}
