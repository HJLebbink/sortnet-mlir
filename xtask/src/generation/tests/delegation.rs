use super::*;

/// The AVX-512 feature set sorts with the AVX2 listing when the model makes it
/// clearly the cheaper of the two: the listing of the feature set is the 256-bit
/// code under the AVX-512 name, its counts row says `AVX2 used`, and
/// `generated/selection.md` records the choice (design decision D27).
#[test]
fn the_avx512_feature_set_borrows_a_clearly_faster_avx2_listing() {
    let function = two();
    let lowered = emit(
        &function,
        &x86_feature_sets(
            &function,
            OWN_512,
            Some(100.0),
            None,
            PLAIN_256,
            Some(60.0),
            None,
        ),
        &select::TimedWinners::new(),
    );
    let listing = listing_of(&lowered, "avx512", &function.symbol)
        .expect("the AVX-512 feature set writes a listing");
    assert!(
        listing.contains("ymm"),
        "the listing is the 256-bit code:\n{listing}"
    );
    assert!(
        !listing.contains("zmm"),
        "no 512-bit register remains:\n{listing}"
    );
    assert!(
        listing.contains(&format!(
            "{}:",
            link_name(&function.symbol, FeatureSet::row("avx512"))
        )),
        "the listing answers to the AVX-512 name:\n{listing}"
    );
    let row = lowered
        .counts
        .iter()
        .find(|counts| counts.function == function.symbol && counts.feature_set == "AVX-512")
        .expect("the plain form has a counts row");
    let table = counts::rows_table(std::slice::from_ref(row));
    assert!(
        table.contains("AVX2 used"),
        "the row says the AVX2 listing stands:\n{table}"
    );
    let choice = lowered
        .choices
        .iter()
        .find(|choice| choice.feature_set == X86_SETS_TITLE)
        .expect("the pair of listings gets a row");
    assert_eq!(
        choice.kept, 1,
        "the AVX2 listing stands at the AVX-512 feature set"
    );
}

/// The multi form follows the plain form: a borrowed plain listing is
/// matched by the AVX2 multi listing, so that one call of the function
/// runs one width through both codes (design decision D27).
#[test]
fn the_multi_form_follows_a_borrowed_plain_listing() {
    let function = two();
    let lowered = emit(
        &function,
        &x86_feature_sets(
            &function,
            OWN_512,
            Some(100.0),
            Some("sortnet_lower_two_u32_asc_multi:\n\tvpminud\tzmm0, zmm0, zmm1\n\tret\n"),
            PLAIN_256,
            Some(60.0),
            Some("sortnet_lower_two_u32_asc_multi:\n\tvpminud\tymm0, ymm0, ymm1\n\tret\n"),
        ),
        &select::TimedWinners::new(),
    );
    let multi = listing_of(&lowered, "avx512", &function.form_symbol(Form::Multi))
        .expect("the multi form is written at the AVX-512 feature set");
    assert!(
        multi.contains("ymm"),
        "the multi listing follows the plain form:\n{multi}"
    );
    assert!(
        !multi.contains("zmm"),
        "no 512-bit register remains:\n{multi}"
    );
}

/// The drop-in form keeps the 512-bit code even when the plain form is
/// borrowed: the dispatcher of the drop-in sort needs the masked moves of
/// AVX-512 to read a slice (design decision D21).
#[test]
fn a_borrowed_plain_form_leaves_the_drop_in_form_alone() {
    let function = two();
    let mut feature_sets = x86_feature_sets(
        &function,
        OWN_512,
        Some(100.0),
        None,
        PLAIN_256,
        Some(60.0),
        None,
    );
    let masked = Built::fake(
        feature_sets[0].form(Form::Aligned)[0].variant,
        "sortnet_lower_two_u32_asc_ptr:\n\tvmovdqu32\tzmm0{k1}{z}, [rcx]\n\tvpminud\tzmm0, zmm0, zmm1\n\tret\n",
        Some(110.0),
        false,
        None,
    );
    *feature_sets[0].forms.get_mut(Form::Pointer) = vec![masked];
    let lowered = emit(&function, &feature_sets, &select::TimedWinners::new());
    let drop_in = listing_of(&lowered, "avx512", &function.form_symbol(Form::Pointer))
        .expect("the drop-in form is written at the AVX-512 feature set");
    assert!(
        drop_in.contains("zmm") && drop_in.contains("vmovdqu32"),
        "the drop-in form keeps its masked 512-bit code:\n{drop_in}"
    );
}

/// `masked_listing` returns the listing one padding test reads: no code, the given
/// count of instructions in every ordering method of it, and the cycles the model
/// gives one call.
fn masked_listing(instructions: usize, cycles: f64) -> Built<'static> {
    masked_listing_at(instructions, Some(cycles))
}

/// `masked_listing_at` is [`masked_listing`] with the cycles the model gave, which
/// are `None` where the model measured no listing of the feature set.
fn masked_listing_at(instructions: usize, cycles: Option<f64>) -> Built<'static> {
    let mut built = Built::fake(
        &fixtures::sorts()[0].candidates()[0][0],
        "",
        cycles,
        false,
        None,
    );
    for listing in &mut built.listings {
        listing.instructions = instructions;
    }
    built
}

/// The padded listing is taken where it holds clearly fewer instructions than the
/// straddling one, which is what the permutes over both sources cost: the model
/// measures the straddling listing of 40 values of a 16-bit type the cheaper of the
/// two and the processor disagrees, so the instructions of the two listings have
/// the last word.
#[test]
fn a_padded_listing_that_holds_fewer_instructions_is_the_one_taken() {
    let straddling = masked_listing(180, 90.0);
    let padded = masked_listing(145, 99.0);
    assert!(
        worth_the_padding(&straddling, &padded),
        "a listing that takes back a fifth of its instructions pads, modelled cost aside"
    );
    assert!(
        !worth_the_padding(&padded, &straddling),
        "the listing that adds the instructions is never the one padding asks for"
    );
}

/// A padded listing of the same size is taken only where the model makes it the
/// cheaper of the two, and never where it adds an instruction: lanes beyond the
/// slice that bring a instruction of their own are a loss the straddle did not have.
#[test]
fn a_padded_listing_of_the_same_size_leaves_the_answer_to_the_model() {
    assert!(worth_the_padding(
        &masked_listing(180, 100.0),
        &masked_listing(180, 90.0)
    ));
    assert!(!worth_the_padding(
        &masked_listing(180, 90.0),
        &masked_listing(180, 100.0)
    ));
    assert!(
        !worth_the_padding(&masked_listing(180, 100.0), &masked_listing(181, 90.0)),
        "a modelled saving does not pay for an instruction the padding adds"
    );
}

/// Where the model measured both masked listings of an array, the two are one pair
/// of lowerings, and the pair is decided by its memory trips before its modelled
/// cycles, as [`crate::cost::rank`] decides a pair. The instruction rule of
/// [`worth_the_padding`] keeps every case it decided before, and a listing the
/// model measured alone stays a case for that rule alone.
#[test]
fn the_pair_of_two_measured_masked_listings_is_decided_by_its_trips() {
    let straddling = masked_listing(180, 90.0).with_trips(4);
    let more_trips = masked_listing(150, 60.0).with_trips(6);
    assert!(
        takes_the_padding(&straddling, &more_trips),
        "the padded listing holds well over a sixteenth fewer instructions, which is \
         the case the instruction rule always took"
    );
    let fewer_trips = masked_listing(180, 99.0).with_trips(2);
    assert!(
        takes_the_padding(&straddling, &fewer_trips),
        "the padded listing makes half the trips and no instruction of its own, so \
         the model takes it although its cycles are dearer"
    );
    let dearer = masked_listing(180, 99.0).with_trips(4);
    assert!(
        !takes_the_padding(&straddling, &dearer),
        "as many trips, dearer cycles, and nothing the instruction rule counts"
    );
    let unmeasured = masked_listing_at(180, None).with_trips(4);
    assert!(
        !takes_the_padding(&unmeasured, &fewer_trips),
        "where the model measured only the padded listing, nothing prices the pair"
    );
}

/// A modelled saving smaller than what the model is known to get wrong
/// keeps the 512-bit listing: the margin decides, and the row says the
/// AVX-512 listing stands (design decision D27).
#[test]
fn a_small_modelled_saving_keeps_the_avx512_listing() {
    let function = two();
    let lowered = emit(
        &function,
        &x86_feature_sets(
            &function,
            OWN_512,
            Some(100.0),
            None,
            PLAIN_256,
            Some(98.0),
            None,
        ),
        &select::TimedWinners::new(),
    );
    let listing = listing_of(&lowered, "avx512", &function.symbol)
        .expect("the AVX-512 feature set writes a listing");
    assert!(
        listing.contains("zmm"),
        "the feature set keeps its own code:\n{listing}"
    );
    let choice = lowered
        .choices
        .iter()
        .find(|choice| choice.feature_set == X86_SETS_TITLE)
        .expect("the pair of listings gets a row");
    assert_eq!(choice.kept, 0);
}

/// The 16-lane sorts have one code at both feature sets. A listing that is the
/// same text at both feature sets is never called a borrow, whatever the model
/// says about it: no row claims a choice that did not happen.
#[test]
fn the_same_listing_at_both_feature_sets_is_not_called_a_borrow() {
    let function = two();
    let lowered = emit(
        &function,
        &x86_feature_sets(
            &function,
            OWN_512,
            Some(100.0),
            None,
            OWN_512,
            Some(60.0),
            None,
        ),
        &select::TimedWinners::new(),
    );
    assert!(
        !lowered
            .choices
            .iter()
            .any(|choice| choice.feature_set == X86_SETS_TITLE),
        "identical code gets no row"
    );
    let listing = listing_of(&lowered, "avx512", &function.symbol)
        .expect("the AVX-512 feature set writes a listing");
    assert!(
        listing.contains("zmm"),
        "the feature set keeps its own code:\n{listing}"
    );
}

/// The width choice needs both modelled costs: without the cost of its own
/// listing the feature set cannot know that the 256-bit code is cheaper, so it
/// keeps the listing it lowered.
#[test]
fn a_width_choice_needs_both_modelled_costs() {
    let function = two();
    let lowered = emit(
        &function,
        &x86_feature_sets(&function, OWN_512, None, None, PLAIN_256, Some(60.0), None),
        &select::TimedWinners::new(),
    );
    assert!(
        !lowered
            .choices
            .iter()
            .any(|choice| choice.feature_set == X86_SETS_TITLE),
        "no modelled cost, no row"
    );
    let listing = listing_of(&lowered, "avx512", &function.symbol)
        .expect("the AVX-512 feature set writes a listing");
    assert!(
        listing.contains("zmm"),
        "the feature set keeps its own code:\n{listing}"
    );
}

/// A function whose two Arm listings are the same code ships one listing and
/// not two: the model measures one listing once, the `Sve2` token runs the
/// NEON code on any SVE2 CPU, and the package keeps its room for the
/// listings that do differ (design decision D23).
#[test]
fn a_function_whose_two_arm_listings_are_the_same_code_gets_no_sve2_listing() {
    let function = two();
    let lowered = emit(
        &function,
        &arm_feature_sets(&function, TWO_LISTING, Some(10.0), TWO_LISTING, Some(10.0)),
        &select::TimedWinners::new(),
    );
    assert!(
        writes(&lowered, "neon", &function.symbol),
        "the NEON listing is the one the crate builds"
    );
    assert!(
        !writes(&lowered, "sve2", &function.symbol),
        "the package holds the same code twice"
    );
    assert_eq!(lowered.counts.len(), 2, "both rows keep their counts");
}

/// An SVE2 listing the model does not make cheaper than the NEON listing of
/// the same function goes unshipped too, even when the two are different
/// code: the choice is by cycles per call, not by a difference in text.
#[test]
fn an_sve2_listing_the_model_does_not_make_faster_gets_no_listing() {
    let function = two();
    let lowered = emit(
        &function,
        &arm_feature_sets(
            &function,
            TWO_LISTING,
            Some(10.0),
            "sortnet_lower_two_u32_asc:\n\text\tv0.16b, v1.16b, v2.16b, #8\n\tret\n",
            Some(10.4),
        ),
        &select::TimedWinners::new(),
    );
    assert!(!writes(&lowered, "sve2", &function.symbol));
    assert_eq!(lowered.choices.last().expect("the pair gets a row").kept, 0);
}

/// An SVE2 listing the model makes cheaper than the NEON listing keeps its own
/// listing, and the selection table names it as the kept one (design decision
/// D23).
#[test]
fn an_sve2_listing_the_model_makes_faster_keeps_its_own_listing() {
    let function = two();
    let lowered = emit(
        &function,
        &arm_feature_sets(
            &function,
            TWO_LISTING,
            Some(10.4),
            "sortnet_lower_two_u32_asc:\n\text\tv0.16b, v1.16b, v2.16b, #8\n\tret\n",
            Some(10.0),
        ),
        &select::TimedWinners::new(),
    );
    assert!(writes(&lowered, "sve2", &function.symbol));
    assert!(writes(&lowered, "neon", &function.symbol));
    let choice = lowered.choices.last().expect("the pair gets a row");
    assert_eq!(choice.feature_set, ARM_SETS_TITLE);
    assert_eq!(choice.kept, 1);
}

/// The timings give the sorts of 64 pairs of 64-bit fields to NEON, and no other
/// function: an SVE2 listing that the model makes cheaper does not ship for such a
/// sort (design decision D23).
#[test]
fn the_timings_give_the_64_pairs_of_64_bit_fields_to_neon() {
    let by_time: Vec<&str> = fixtures::key_values()
        .iter()
        .filter(|function| neon_by_time(function))
        .map(|function| function.symbol.as_str())
        .collect();
    let mut wanted = Vec::new();
    for key in ["f64", "i64", "u64"] {
        for order in ["asc", "desc"] {
            wanted.push(format!("sortnet_kv_{key}_u64_64_{order}"));
        }
    }
    assert_eq!(by_time, wanted);
    let delegate = delegation(
        FeatureSet::named(SVE2_SET).expect("the run lowers SVE2"),
        StandsIn::Call,
    )
    .expect("NEON stands in for SVE2");
    for neon_by_time in [false, true] {
        let pair = ArmPair {
            cycles: (Some(10.4), Some(10.0)),
            same_code: false,
            neon_by_time,
        };
        assert_eq!(pair.ships(delegate), !neon_by_time);
    }
}

/// The multi form is chosen by its own cycles: a function whose plain form
/// ships an SVE2 listing still ships the NEON multi listing when the model
/// makes the SVE2 multi form the slower of that pair (design decision D23).
#[test]
fn the_multi_form_is_chosen_by_its_own_cycles() {
    let mut function = two();
    function.extra_forms = true;
    let ext = "sortnet_lower_two_u32_asc:\n\text\tv0.16b, v1.16b, v2.16b, #8\n\tret\n";
    let neon_multi = "sortnet_lower_two_u32_asc_multi:\n\tzip1\tv0.16b, v1.16b, v2.16b\n\tret\n";
    let sve2_multi = "sortnet_lower_two_u32_asc_multi:\n\tzip1\tv0.16b, v1.16b, v2.16b\n\tret\n\tadd\tx0, x0, #1\n";
    let mut feature_sets = arm_feature_sets(&function, TWO_LISTING, Some(10.0), ext, Some(9.0));
    for (index, build) in feature_sets.iter_mut().enumerate() {
        let (raw, cycles) = match index {
            0 => (neon_multi, Some(20.0)),
            _ => (sve2_multi, Some(30.0)),
        };
        *build.forms.get_mut(Form::Multi) = vec![Built::fake(
            &function.candidates()[index][0],
            raw,
            cycles,
            false,
            None,
        )];
    }
    let lowered = emit(&function, &feature_sets, &select::TimedWinners::new());
    assert!(writes(&lowered, "sve2", &function.symbol), "plain");
    assert!(
        !writes(&lowered, "sve2", &function.form_symbol(Form::Multi)),
        "the model makes the SVE2 multi form the slower of the pair"
    );
    assert!(writes(&lowered, "neon", &function.form_symbol(Form::Multi)));
}
