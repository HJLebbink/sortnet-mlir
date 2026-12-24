use super::*;

/// `ranked` returns what a run writes for `function` at the feature set `name` where each form
/// has two candidates: a listing with a `zip1` that makes the first count of memory trips, and
/// a listing with an `add` that makes the second count.
fn ranked<const N: usize>(
    function: &catalog::Function,
    name: &'static str,
    trips: [(Form, [usize; 2]); N],
) -> Lowered {
    let build = trips.map(|(form, [light, heavy])| {
        let candidate = |line, trips| made(function, name, form, line, None).with_trips(trips);
        let zip = candidate("zip1\tv0.16b, v1.16b, v2.16b", light);
        (form, vec![zip, candidate("add\tx0, x0, #1", heavy)])
    });
    emitted(
        function,
        &[FeatureSetBuild::new(FeatureSet::row(name), build)],
    )
}

/// The multi form ranks the candidates of the multi form by the counts of the multi listings:
/// the two listings of one function sort two networks where the counts differ, and
/// `generated/selection.md` holds a row that names the candidate of the multi form (design
/// decision D22). The pointer form and the parts form of a drop-in sorter sort the network of
/// the aligned form, whatever the counts of the two forms say, and get no row: the drop-in
/// plan of design decision D21 ties the two forms to the listing of the aligned form.
#[test]
fn the_multi_form_ranks_its_own_list_and_the_drop_in_forms_follow_the_aligned_form() {
    let at_neon = |function: &&catalog::Function| {
        function.front().is_some() && function.feature_set_names().any(|name| name == NEON_SET)
    };
    let parts = fixtures::sorts().iter().find(at_neon);
    let parts = parts.expect("a plain sort whose parts form stands at NEON");
    let masked = fixtures::find(fixtures::sorts(), "sortnet_sort_u32_16_asc");
    for (function, name, form) in [
        (parts, NEON_SET, Form::Parts),
        (masked, AVX512_SET, Form::Pointer),
        (parts, NEON_SET, Form::Multi),
    ] {
        let lowered = ranked(function, name, [(Form::Aligned, [1, 9]), (form, [9, 1])]);
        let heavy = |form| {
            let listing = listing_of(&lowered, name, function, form);
            listing.expect("the form is written").contains("add\tx0")
        };
        let own = form == Form::Multi;
        assert_eq!(
            (heavy(Form::Aligned), heavy(form)),
            (false, own),
            "{form:?}"
        );
        let id = catalog::ListingId::of_form(function, form, FeatureSet::row(name));
        let row = kept_of(&lowered, FeatureSet::row(name).title, &id.symbol());
        assert_eq!(row, own.then_some(1), "{form:?}");
    }
}

/// The drop-in plan of design decision D21 ties the pointer form and the parts form of
/// the two drop-in sorters to the aligned form, and no other form is tied: the multi
/// form of design decision D17 sorts the arrays in a separate loop, and the pointer
/// form of a family below the drop-in sorters, such as the top-k family of design
/// decision D24, is a method of the token.
#[test]
fn a_design_decision_ties_only_the_two_forms_of_the_drop_in_sorters() {
    let tied = |function| Form::ALL.map(|form| follows_the_aligned_form(function, form));
    let drop_in = Form::ALL.map(|form| matches!(form, Form::Pointer | Form::Parts));
    assert_eq!(tied(&fixtures::sorts()[0]), drop_in);
    assert_eq!(tied(&fixtures::key_values()[0]), drop_in);
    assert_eq!(tied(&fixtures::topks()[0]), [false; 4]);
}
