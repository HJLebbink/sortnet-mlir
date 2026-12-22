use super::*;

/// The two bodies of the tests that read one form's own candidates, one instruction
/// apart, so that a test can tell the listing of one candidate from the listing of
/// the other after [`emit`] wrote them.
const LIGHT_BODY: &str = "zip1\tv0.16b, v1.16b, v2.16b\n\tret\n";
const HEAVY_BODY: &str = "zip1\tv0.16b, v1.16b, v2.16b\n\tadd\tx0, x0, #1\n\tret\n";

/// `form_candidates` returns the two candidates of one form of the function of the
/// Arm tests, whose listings of `name` hold the light body and `trips[0]` memory
/// trips, or the heavy body and `trips[1]` trips. The candidate of the light listing
/// stands first, so a test that hands the two lists opposite trip counts asks two
/// forms of one function to choose two networks.
fn form_candidates<'a>(
    variant: &'a catalog::Variant,
    name: &str,
    trips: [usize; 2],
) -> Vec<Built<'a>> {
    [LIGHT_BODY, HEAVY_BODY]
        .into_iter()
        .zip(trips)
        .map(|(body, trips)| {
            let raw = format!("{name}:\n\t{body}");
            Built::fake(variant, &raw, None, false, None).with_trips(trips)
        })
        .collect()
}

/// The multi form ranks the candidates of its own list by the counts of its own
/// listings: the aligned listing of the first network makes the fewest trips and the
/// multi listing of the second makes the fewest, so the two listings of one function
/// sort two networks, and `generated/selection.md` holds a row of the multi listing
/// that names the candidate the multi form kept (design decision D22).
#[test]
fn the_multi_form_ranks_the_candidates_of_its_own_list() {
    let mut function = two();
    function.extra_forms = true;
    let (feature_set, candidates) = fixtures::at_feature_set(&function, NEON_SET);
    let variant = &candidates[0];
    let build = FeatureSetBuild::new(
        feature_set,
        [
            (
                Form::Aligned,
                form_candidates(variant, "sortnet_lower_two_u32_asc", [1, 9]),
            ),
            (
                Form::Multi,
                form_candidates(variant, "sortnet_lower_two_u32_asc_multi", [9, 1]),
            ),
        ],
    );
    let lowered = emit(&function, &[build], &select::TimedWinners::new());
    let aligned = listing_of(&lowered, "neon", &function.symbol).expect("the aligned listing");
    let multi = listing_of(&lowered, "neon", &function.form_symbol(Form::Multi))
        .expect("the multi listing");
    assert!(
        !aligned.contains("add\tx0"),
        "the aligned listing keeps the candidate of its own fewest trips: {aligned}"
    );
    assert!(
        multi.contains("add\tx0"),
        "the multi listing keeps the candidate of the fewest trips of the multi form: \
         {multi}"
    );
    let row = lowered
        .choices
        .iter()
        .find(|row| row.function == function.form_symbol(Form::Multi))
        .expect("a form that keeps another candidate than the aligned form gets a row");
    assert_eq!(row.kept, 1, "the row names the candidate of the multi form");
}

/// `a_parts_sort` returns a plain sort whose parts form stands at NEON, which is the
/// function of the test that reads the two tied forms: the padded sort of design
/// decision D21 calls the parts listing beside the array of the last values, and only
/// a function whose shortest slice leaves a whole register behind has that form.
fn a_parts_sort() -> &'static catalog::Function {
    fixtures::sorts()
        .iter()
        .find(|function| {
            function.front().is_some()
                && function
                    .feature_sets()
                    .iter()
                    .any(|feature_set| feature_set.name == NEON_SET)
        })
        .expect("a plain sort whose parts form stands at NEON")
}

/// The parts form of a drop-in sorter sorts the network of the aligned form, whatever
/// its own counts say, because the padded sort of design decision D21 fills the array
/// of the last values beside that one listing: the parts listing of the candidate with
/// the fewest trips of its own is not the listing the run writes, and the form gets no
/// row of `generated/selection.md`.
#[test]
fn the_parts_form_of_a_drop_in_sort_follows_the_aligned_form() {
    let function = a_parts_sort();
    let (feature_set, candidates) = fixtures::at_feature_set(function, NEON_SET);
    let variant = &candidates[0];
    let build = FeatureSetBuild::new(
        feature_set,
        [
            (
                Form::Aligned,
                form_candidates(variant, function.symbol.as_str(), [1, 9]),
            ),
            (
                Form::Multi,
                form_candidates(variant, function.form_symbol(Form::Multi).as_str(), [1, 1]),
            ),
            (
                Form::Parts,
                form_candidates(variant, function.form_symbol(Form::Parts).as_str(), [9, 1]),
            ),
        ],
    );
    let lowered = emit(function, &[build], &select::TimedWinners::new());
    let parts = listing_of(&lowered, NEON_SET, &function.form_symbol(Form::Parts))
        .expect("the parts listing");
    assert!(
        !parts.contains("add\tx0"),
        "the parts listing follows the network of the aligned form: {parts}"
    );
    assert!(
        lowered
            .choices
            .iter()
            .all(|row| row.function != function.form_symbol(Form::Parts)),
        "a form the drop-in plan ties to the aligned form gets no row"
    );
}

/// The pointer form of a drop-in sorter follows the same network: the masked listing
/// that the drop-in dispatcher of design decision D21 calls for a length that fills
/// whole registers is the listing of the network the aligned form kept, although the
/// masked listing of the other candidate makes the fewer trips of its own (design
/// decision D21).
#[test]
fn the_pointer_form_of_a_drop_in_sort_follows_the_aligned_form() {
    let function = sort("sortnet_sort_u32_16_asc");
    let (feature_set, candidates) = fixtures::at_feature_set(function, AVX512_SET);
    let variant = &candidates[0];
    let build = FeatureSetBuild::new(
        feature_set,
        [
            (
                Form::Aligned,
                form_candidates(variant, function.symbol.as_str(), [1, 9]),
            ),
            (
                Form::Pointer,
                form_candidates(
                    variant,
                    function.form_symbol(Form::Pointer).as_str(),
                    [9, 1],
                ),
            ),
            (
                Form::Multi,
                form_candidates(variant, function.form_symbol(Form::Multi).as_str(), [1, 1]),
            ),
        ],
    );
    assert_eq!(
        masked_candidate(function, &build, 0, build.feature_set),
        0,
        "sixteen 32-bit values fill the register of the feature set, so the padding \
         rule of design decision D21 leaves the masked listing at the aligned candidate"
    );
    let lowered = emit(function, &[build], &select::TimedWinners::new());
    let pointer = listing_of(&lowered, AVX512_SET, &function.form_symbol(Form::Pointer))
        .expect("the masked listing");
    assert!(
        !pointer.contains("add\tx0"),
        "the masked listing follows the network of the aligned form: {pointer}"
    );
    assert!(
        lowered
            .choices
            .iter()
            .all(|row| row.function != function.form_symbol(Form::Pointer)),
        "a form the drop-in plan ties to the aligned form gets no row"
    );
}

/// The drop-in plan of design decision D21 ties the pointer form and the parts form of
/// the two drop-in sorters to the aligned form, and no other form is tied: the multi
/// form of design decision D17 sorts its arrays in a loop of its own, and the pointer
/// form of a family below the drop-in sorters, such as the top-k family of design
/// decision D24, is a method of the token.
#[test]
fn a_design_decision_ties_only_the_two_forms_of_the_drop_in_sorters() {
    let sort = sort("sortnet_sort_u32_16_asc");
    assert!(
        follows_the_aligned_form(sort, Form::Pointer),
        "the masked listing of a plain sort is the listing that the drop-in sort calls"
    );
    assert!(
        follows_the_aligned_form(sort, Form::Parts),
        "the parts listing of a plain sort is the listing that the padded sort calls"
    );
    assert!(
        !follows_the_aligned_form(sort, Form::Multi),
        "the loop of the multi form is code of its own"
    );
    assert!(
        !follows_the_aligned_form(sort, Form::Aligned),
        "the aligned form ranks the candidates of its own list"
    );
    let key_value = fixtures::key_values()
        .iter()
        .next()
        .expect("the key-value family holds a function");
    assert!(
        follows_the_aligned_form(key_value, Form::Pointer),
        "the masked listing of a key-value sort is the listing that the drop-in \
         key-value sort calls"
    );
    let top_k = fixtures::topks()
        .iter()
        .next()
        .expect("the top-k family holds a function");
    assert!(
        !follows_the_aligned_form(top_k, Form::Pointer),
        "the pointer form of the top-k family is a method of the token"
    );
    assert!(
        !follows_the_aligned_form(top_k, Form::Multi),
        "the multi form of the top-k family ranks the candidates of its own list"
    );
}
