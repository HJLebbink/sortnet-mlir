use super::*;

/// At a feature set with a model, the listings of one network stand by the two
/// answers of the options of the pass: first the listing of the run that leaves
/// [`SHARE_SELECT_MASKS`] off and the listing of the run that sets it, and behind
/// them the same two with the other answer of the `lowering` option, where one
/// measured limit decides the route of the array on its own. Elsewhere no
/// candidate shares, and none forces a route (design decision D22).
#[test]
fn the_candidates_of_a_network_stand_by_the_answers_of_both_options() {
    let timed = select::TimedWinners::new();
    let mut tracked = 0;
    let mut whole = 0;
    for function in fixtures::sorts() {
        for (feature_set, candidates) in function
            .feature_sets()
            .iter()
            .copied()
            .zip(function.candidates())
        {
            let list = candidates_to_lower(
                function,
                feature_set,
                candidates,
                Coverage::Compared,
                &timed,
            );
            let networks = if feature_set.mca.is_some() {
                candidates.len()
            } else {
                1
            };
            let answers = 1 + usize::from(feature_set.shares_masks());
            assert_eq!(
                list.len(),
                listings_of(function, feature_set, &candidates[..networks]),
                "{} at {} lowers another number of listings",
                function.symbol,
                feature_set.name
            );
            let mut of = 0;
            for variant in &candidates[..networks] {
                let group = answers
                    * (1 + usize::from(
                        another_lowering_pays(function.element(), feature_set, variant).is_some(),
                    ));
                let group = &list[of..of + group];
                if let Some(forcing) =
                    another_lowering_pays(function.element(), feature_set, variant)
                {
                    match forcing {
                        ForcedLowering::Tracked => tracked += 1,
                        ForcedLowering::Whole => whole += 1,
                    }
                }
                assert!(
                    group
                        .iter()
                        .all(|candidate| std::ptr::eq(candidate.variant, variant)),
                    "one network stands behind the listings of one group"
                );
                assert!(!group[0].shares, "the plain listing stands first");
                let (limits, forced) = group.split_at(answers);
                assert!(
                    limits.iter().all(|candidate| candidate.forcing.is_none()),
                    "the listings of the limits lead the group"
                );
                assert!(
                    forced.iter().all(|candidate| candidate.forcing.is_some()),
                    "the listings that force a route follow those of the limits"
                );
                for pair in [limits, forced] {
                    if pair.is_empty() {
                        continue;
                    }
                    assert!(!pair[0].shares, "the plain listing of a pair stands first");
                    assert!(
                        pair.iter().skip(1).all(|candidate| candidate.shares),
                        "the sharing listing follows the plain one of its pair"
                    );
                }
                of += group.len();
            }
            assert_eq!(
                of,
                list.len(),
                "every listing of the run is a listing of a network of the run"
            );
        }
    }
    assert!(
        tracked > 0 && whole > 0,
        "the fixtures offer no listing of the tracked rules ({tracked}) or of the \
         whole-vector lowering ({whole}), so the pair of a limit is never lowered"
    );
}

/// The three measured limits that decide a route on their own, and the answer of
/// the `lowering` option the run offers beside the answer of the limits:
///
/// - the exclusion of an 8-bit element, which offers the tracked rules where the
///   limits keep the array as one vector,
/// - the window of eight registers at the 256-bit level, for a 32- or 64-bit
///   element, which offers the same, and
/// - the exception for a 64-bit array of one and a half registers, which offers
///   the whole-vector lowering where the exception hands the array to the tracked
///   rules.
///
/// A row that two limits keep out of the tracked lowering, or that a limit the
/// run leaves alone keeps out, stands with the answer of the limits alone: the
/// model would price a lowering no change of one limit could bring about.
#[test]
fn one_measured_limit_offers_the_other_route_of_the_lowering() {
    for (symbol, feature_set, expected) in [
        // Four registers of 8-bit values: only the 8-bit limit keeps them whole.
        (
            "sortnet_sort_u8_256_asc",
            "avx512",
            Some(ForcedLowering::Tracked),
        ),
        // One and a half registers, and one register of 8-bit values: the count of
        // registers keeps those whole too, so no pair stands.
        ("sortnet_sort_u8_96_asc", "avx512", None),
        ("sortnet_sort_u8_16_asc", "avx512", None),
        // Four registers of 32-bit values at the 256-bit level: only the window of
        // the level keeps them whole.
        (
            "sortnet_sort_u32_32_asc",
            "avx2",
            Some(ForcedLowering::Tracked),
        ),
        // Eight registers stand inside the window, and two registers are below the
        // count of registers the pass tracks whatever the level is.
        ("sortnet_sort_u32_64_asc", "avx2", None),
        ("sortnet_sort_u32_16_asc", "avx2", None),
        // Two registers of 16-bit values at the 256-bit level: the window of the
        // level and the count of registers keep them whole together, and the bound
        // of sixteen registers on a 16-bit element stays a limit of its own.
        ("sortnet_sort_u16_32_asc", "avx2", None),
        ("sortnet_sort_u16_512_asc", "avx2", None),
        // Two registers of 64-bit values: the exception for one and a half
        // registers hands the array to the tracked rules, so the pair below it
        // shows the whole-vector lowering.
        (
            "sortnet_sort_u64_16_asc",
            "avx512",
            Some(ForcedLowering::Whole),
        ),
        // Three registers pay by the plain count, and one register is one register.
        ("sortnet_sort_u64_24_asc", "avx512", None),
        ("sortnet_sort_u64_8_asc", "avx512", None),
        // Below eight registers at a 128-bit level: the limit of the level stays.
        ("sortnet_sort_u32_16_asc", "sse42", None),
    ] {
        let function = sort(symbol);
        let (feature_set, candidates) = fixtures::at_feature_set(function, feature_set);
        assert_eq!(
            another_lowering_pays(function.element(), feature_set, &candidates[0]),
            expected,
            "{} at {} is offered another answer of the lowering option than the \
             limits of the pass call for",
            symbol,
            feature_set.name
        );
    }
    // The network of the rule for 17 values of a 64-bit type fills four registers
    // and stands alone; the exact network of 17 values needs one and a half
    // registers, which is the case the exception of the pass was measured for.
    let function = sort("sortnet_sort_u64_17_asc");
    let (feature_set, candidates) = fixtures::at_feature_set(function, "avx512");
    assert!(
        candidates.iter().any(|candidate| another_lowering_pays(
            function.element(),
            feature_set,
            candidate
        ) == Some(ForcedLowering::Whole)),
        "no candidate of 17 values of a 64-bit type stands on the exception of the \
         pass at {}",
        feature_set.name
    );
}

/// The pair of one network is decided before the model of design decision D22
/// speaks: the listing that makes fewer memory trips stays, and where the two make
/// as many trips, the one the model measures cheaper, because `llvm-mca`
/// underrates the cost of a trip. A pair that neither rule tells apart keeps the
/// listing of the measured limits of the pass, whichever of the two routes that is.
#[test]
fn the_pair_of_one_network_is_decided_by_its_trips_then_its_modelled_cycles() {
    let function = two();
    let variant = &function.candidates()[0][0];
    let avx512 = FeatureSet::row(AVX512_SET);
    let few_trips = "sortnet_lower_two_u32_asc:\n\tvpminud\tzmm0, zmm0, zmm1\n\tret\n";
    let many_trips = "sortnet_lower_two_u32_asc:\n\tvmovdqu64\tzmm0, [rcx]\n\tvmovdqu64\tzmm1, [rcx]\n\tvpminud\tzmm0, zmm0, zmm1\n\tret\n";
    assert_eq!(
        FeatureSetBuild::of_forced_pair(
            avx512,
            variant,
            (few_trips, 2, 20.0),
            ForcedLowering::Tracked,
            (many_trips, 4, 5.0),
        )
        .static_choice(),
        0,
        "the tracked listing makes more trips, so the listing of the limits stays"
    );
    assert_eq!(
        FeatureSetBuild::of_forced_pair(
            avx512,
            variant,
            (many_trips, 4, 20.0),
            ForcedLowering::Tracked,
            (few_trips, 2, 5.0),
        )
        .static_choice(),
        1,
        "the tracked listing saves a trip the model does not price"
    );
    assert_eq!(
        FeatureSetBuild::of_forced_pair(
            avx512,
            variant,
            (few_trips, 2, 12.0),
            ForcedLowering::Whole,
            (many_trips, 2, 9.0),
        )
        .static_choice(),
        1,
        "as many trips, so the model pays for the whole-vector lowering"
    );
    assert_eq!(
        FeatureSetBuild::of_forced_pair(
            avx512,
            variant,
            (few_trips, 2, 10.0),
            ForcedLowering::Whole,
            (many_trips, 2, 10.0),
        )
        .static_choice(),
        0,
        "neither trips nor cycles tell the pair apart, so today's listing stays"
    );
}

/// A candidate that shares select masks and gives the code of the plain candidate
/// of its own network in every form is a second copy of that listing, so it leaves
/// the list: the model of design decision D22, the table it writes into
/// `generated/selection.md`, and the timing of `cargo xtask search`
/// then see one listing where the pass answered the sharing option with the same
/// code. A listing that differs in any form keeps both candidates, because
/// something has to choose between them.
#[test]
fn the_sharing_candidate_that_copies_its_plain_candidate_leaves_the_list() {
    let function = two();
    let variant = &function.candidates()[0][0];
    let candidates = [
        Candidate {
            variant,
            shares: false,
            forcing: None,
        },
        Candidate {
            variant,
            shares: true,
            forcing: None,
        },
    ];
    let plain = earlier_of_network(&candidates);
    let other = "sortnet_lower_two_u32_asc:\n\tvpminud\tzmm0, zmm0, zmm1\n\tret\n";
    let same = vec![
        Built::fake(variant, TWO_LISTING, None, false, None),
        Built::fake(variant, TWO_LISTING, None, true, None),
    ];
    let differs = vec![
        Built::fake(variant, TWO_LISTING, None, false, None),
        Built::fake(variant, other, None, true, None),
    ];
    let none: Vec<Built> = Vec::new();
    assert_eq!(
        drops_shared(&candidates, &plain, &[&same, &none, &none]),
        [false, true],
        "the run writes the plain listing of every form alone"
    );
    assert_eq!(
        drops_shared(&candidates, &plain, &[&differs, &none, &none]),
        [false, false],
        "the model has two listings of the sort to choose between"
    );
    assert_eq!(
        drops_shared(&candidates, &plain, &[&same, &none, &differs]),
        [false, false],
        "the multi listings differ, so both candidates stay although the sort \
         listings are alike"
    );
}

/// At equal modelled cycles the listing with the fewer instructions is kept, and
/// at those the listing that shares no select mask: a borrowed mask has to earn
/// its keep in the model, because LLVM may answer a new mask constant with other
/// shuffles of its own.
#[test]
fn a_tie_of_cycles_keeps_the_fewer_instructions_and_then_the_plain_mask() {
    let function = two();
    let variant = &function.candidates()[0][0];
    let avx512 = FeatureSet::row(AVX512_SET);
    let fewer = "sortnet_lower_two_u32_asc:\n\tvpminud\tzmm0, zmm0, zmm1\n\tret\n";
    let more = "sortnet_lower_two_u32_asc:\n\tvpminud\tzmm0, zmm0, zmm1\n\tkmovd\tk1, eax\n\tret\n";
    assert_eq!(
        FeatureSetBuild::of_shared_pair(avx512, variant, (more, 10.0), (fewer, 10.0))
            .static_choice(),
        1,
        "the shared listing saves the mask write"
    );
    assert_eq!(
        FeatureSetBuild::of_shared_pair(avx512, variant, (fewer, 10.0), (more, 10.0))
            .static_choice(),
        0,
        "the plain listing already holds the fewer instructions"
    );
    assert_eq!(
        FeatureSetBuild::of_shared_pair(avx512, variant, (more, 10.0), (more, 10.0))
            .static_choice(),
        0,
        "the model saw no gain, so the listing keeps the plain masks"
    );
    assert_eq!(
        FeatureSetBuild::of_shared_pair(avx512, variant, (fewer, 9.0), (more, 10.0))
            .static_choice(),
        0,
        "the cycles decide before the instructions do"
    );
    assert_eq!(
        FeatureSetBuild::of_shared_pair(avx512, variant, (more, 11.0), (fewer, 10.0))
            .static_choice(),
        1,
        "the model paid for the borrowing"
    );
}

/// A function the model measured nowhere is chosen by the counts of its candidates.
/// Where no count separates two of them, the earlier stands: the network of the rule
/// of design decision D1 with the plain select masks, which is the listing of the run
/// that leaves [`SHARE_SELECT_MASKS`] off.
#[test]
fn a_function_without_modelled_cycles_keeps_the_plain_select_masks() {
    let function = two();
    let variant = &function.candidates()[0][0];
    let avx512 = FeatureSet::row(AVX512_SET);
    let build = FeatureSetBuild::of_modelled_listings(
        avx512,
        variant,
        &["sortnet_lower_two_u32_asc:\n\tret\n", "same:\n\tret\n"],
        None,
    );
    assert_eq!(build.static_choice(), 0);
    assert!(
        !build
            .listing(
                Kept {
                    candidate: 0,
                    listing: 0,
                    align: crate::listing::Align::WIDE,
                },
                Form::Aligned
            )
            .expect("the first")
            .0
            .shares,
        "a function with no cycles keeps the plain masks"
    );
}

/// The case the model of design decision D22 used to decide alone among the candidate
/// networks of one function at one feature set: of the two answers of the sharing
/// option, the model measured the plain listing at 848.54 cycles per call with 124
/// memory trips and the shared listing at 849.66 cycles with 82 trips. The one ranking
/// keeps the listing of the fewer trips, because `llvm-mca` underrates the cost of a
/// trip (design decision D5).
#[test]
fn the_network_choice_keeps_the_fewer_trips_of_two_modelled_costs() {
    let function = two();
    let variant = &function.candidates()[0][0];
    let avx512 = FeatureSet::row(AVX512_SET);
    let fewer = "sortnet_lower_two_u32_asc:\n\tvpminud\tzmm0, zmm0, zmm1\n\tret\n";
    let mut build =
        FeatureSetBuild::of_shared_pair(avx512, variant, (fewer, 848.54), (fewer, 849.66));
    build.built[0] = Built::fake(variant, fewer, Some(848.54), false, None).with_trips(124);
    build.built[1] = Built::fake(variant, fewer, Some(849.66), true, None).with_trips(82);
    assert_eq!(
        build.static_choice(),
        1,
        "1.12 modelled cycles no longer pay for 42 memory trips"
    );
}

/// The case the pair of memory trips and modelled cycles used to decide alone among
/// the ordering methods of one network: two methods of as many trips and the same
/// modelled cycles, the later of them holding one instruction fewer. The earlier
/// method used to stand, because neither of the two keys above said anything of the
/// two. The instructions decide now.
#[test]
fn the_method_choice_keeps_the_fewer_instructions_of_two_equal_listings() {
    let function = two();
    let variant = &function.candidates()[0][0];
    let one_instruction = "sortnet_lower_two_u32_asc:\n\tvpminud\tzmm0, zmm0, zmm1\n\tret\n";
    let mut built = Built::fake(variant, one_instruction, Some(40.0), false, None);
    let first = built.listings[0].clone();
    assert_eq!(first.instructions, 1, "the listing holds one instruction");
    built.listings = Method::ALL
        .iter()
        .enumerate()
        .map(|(at, &method)| Listing {
            method,
            instructions: usize::from(at != 3),
            ..first.clone()
        })
        .collect();
    assert_eq!(
        built.kept(),
        3,
        "the last method saves the instruction the trips and the model leave uncounted"
    );
}

/// The case the pair of memory trips and modelled cycles used to decide alone among
/// the timed rows that a stale timing leaves standing: two rows of one network of as
/// many trips, the same modelled cycles and the same instructions, the earlier of them
/// sharing select masks. The earlier row used to stand. The plain masks decide now.
#[test]
fn the_stale_timing_choice_keeps_the_plain_masks_of_two_equal_rows() {
    let function = two();
    let variant = &function.candidates()[0][0];
    let avx512 = FeatureSet::row(AVX512_SET);
    let shared = Built::fake(variant, TWO_LISTING, Some(40.0), true, None);
    let plain = Built::fake(variant, TWO_LISTING, Some(40.0), false, None);
    let build = FeatureSetBuild {
        feature_set: avx512,
        built: vec![shared, plain],
        masked: Vec::new(),
        multi: Vec::new(),
        parts: Vec::new(),
    };
    assert_eq!(
        static_kept_among(&build, Form::Aligned, &[0, Align::ALL.len()]),
        Some(Kept {
            candidate: 1,
            listing: 0,
            align: Align::WIDE,
        }),
        "the row that shares no select mask stands, wherever the two stand in order"
    );
}

/// The candidate list of a form holds three rows of every listing: one for each ask of
/// [`Align::ALL`], the widest first, beside the candidate and the ordering method the
/// listing belongs to. The timing program assembles one function of its own per row of
/// that list, which is why the three asks of one code are three rows
/// ([`crate::dynamic::files`], design decision D22).
#[test]
fn the_candidate_list_holds_the_three_asks_of_every_method() {
    let function = two();
    let variant = &function.candidates()[0][0];
    let avx512 = FeatureSet::row(AVX512_SET);
    let mut all = Built::fake(variant, TWO_LISTING, Some(40.0), false, None);
    let first = all.listings[0].clone();
    all.listings = Method::ALL
        .iter()
        .map(|&method| Listing {
            method,
            ..first.clone()
        })
        .collect();
    let plain = Built::fake(variant, TWO_LISTING, Some(40.0), false, None);
    let build = FeatureSetBuild {
        feature_set: avx512,
        built: vec![all, plain],
        masked: Vec::new(),
        multi: Vec::new(),
        parts: Vec::new(),
    };
    let rows = build.timed_rows(Form::Aligned);
    let asked: Vec<(usize, Method, &str)> = rows
        .iter()
        .map(|row| (row.candidate, row.method, row.align.word()))
        .collect();
    let expect: Vec<(usize, Method, &str)> = (0..2)
        .flat_map(|candidate| {
            let methods: &[Method] = if candidate == 0 {
                &Method::ALL
            } else {
                &[Method::Plain]
            };
            methods.iter().flat_map(move |method| {
                Align::ALL
                    .iter()
                    .map(move |align| (candidate, *method, align.word()))
            })
        })
        .collect();
    assert_eq!(
        asked, expect,
        "every listing stands at every ask, in the order of the candidates, the methods \
         and the asks"
    );
    assert_eq!(
        rows.len(),
        expect.len(),
        "the list holds no row beside the three asks"
    );
    assert_eq!(
        rows[..Align::ALL.len()]
            .iter()
            .map(|row| row.cost.trips)
            .collect::<Vec<_>>(),
        vec![rows[0].cost.trips; Align::ALL.len()],
        "the three asks of one listing are one code, so the counts of the one code stand \
         in the three rows"
    );
}

/// The three rows of one listing carry one cost, so the ranking of
/// [`crate::cost::rank`] cannot tell them apart and keeps the first of them, which is
/// the widest ask because [`Align::ALL`] names that ask first. A narrower start has to
/// beat the widest one by the margin of [`crate::cost::MARGIN`] to take the function,
/// because the widest start is the only one a build of the program cannot move.
#[test]
fn the_ranking_breaks_a_tie_of_asks_in_favour_of_the_widest() {
    let function = two();
    let variant = &function.candidates()[0][0];
    let avx512 = FeatureSet::row(AVX512_SET);
    let build = FeatureSetBuild {
        feature_set: avx512,
        built: vec![Built::fake(variant, TWO_LISTING, Some(40.0), false, None)],
        masked: Vec::new(),
        multi: Vec::new(),
        parts: Vec::new(),
    };
    let asks: Vec<usize> = (0..Align::ALL.len()).collect();
    assert_eq!(
        static_kept_among(&build, Form::Aligned, &asks),
        Some(Kept {
            candidate: 0,
            listing: 0,
            align: Align::WIDE,
        }),
        "a tie of the three asks keeps the widest"
    );
    assert_eq!(
        static_kept_among(&build, Form::Aligned, &[1, 2]).map(|kept| kept.align),
        Some(Align::Bytes32),
        "of the asks that stand, the widest stands first"
    );
}

/// The row of `generated/selection.md` shows the counts of the listing that its own
/// search file timed: the cycles of a row are read from the listing the row names, and
/// not from the row that stands at the same place in the list of today.
#[test]
fn the_table_shows_the_cycles_of_the_listing_the_row_timed() {
    let function = two();
    let variant = &function.candidates()[0][0];
    let avx512 = FeatureSet::row(AVX512_SET);
    let cheap = Built::fake(variant, TWO_LISTING, Some(40.0), false, None);
    let dear = Built::fake(variant, TWO_LISTING, Some(400.0), false, None);
    let build = FeatureSetBuild {
        feature_set: avx512,
        built: vec![cheap, dear],
        masked: Vec::new(),
        multi: Vec::new(),
        parts: Vec::new(),
    };
    let named = |candidate: usize, ns: f64| select::TimedRow {
        candidate,
        method: Method::Plain,
        align: Align::WIDE,
        ns,
        network: format!("data/sort-0{candidate}.txt"),
    };
    let timed = select::Timed {
        rows: vec![named(1, 8.0), named(0, 12.0)],
        kept: 0,
        fingerprint: build.fingerprint(Form::Aligned),
    };
    let row = choice_row(
        &function,
        &build,
        avx512,
        Form::Aligned,
        &Timing::Timed(timed),
        0,
    );
    assert_eq!(
        row.candidates
            .iter()
            .map(|(_, cycles)| *cycles)
            .collect::<Vec<_>>(),
        [Some(400.0), Some(40.0)],
        "the first row of the file named the candidate of 400 cycles, wherever the list of \
         today stands"
    );
}

/// The candidates of one network differ by an option answer alone: the run of
/// [`PIPELINE`] of a candidate is the run of its feature set with that option on
/// it, so the candidate that leaves both answers out asks for exactly the run of
/// the row, which names neither option.
#[test]
fn a_candidate_adds_its_option_to_the_run_of_the_pipeline() {
    let function = two();
    let variant = &function.candidates()[0][0];
    let avx512 = FeatureSet::row(AVX512_SET);
    assert!(avx512.shares_masks());
    let run = |feature_set: &FeatureSet,
               method: Method,
               shares: bool,
               forcing: Option<ForcedLowering>| {
        pipeline_flags(
            feature_set,
            method,
            &Candidate {
                variant,
                shares,
                forcing,
            },
        )
    };
    let plain = run(avx512, Method::Plain, false, None);
    assert_eq!(
        plain,
        format!("{PIPELINE}=feature-set=avx512 ordering=machine")
    );
    assert_eq!(
        run(avx512, Method::Plain, true, None),
        format!("{plain} {SHARE_SELECT_MASKS}")
    );
    assert_eq!(
        run(avx512, Method::Plain, false, Some(ForcedLowering::Tracked)),
        format!("{plain} {}", ForcedLowering::Tracked.flag())
    );
    assert_eq!(
        run(avx512, Method::Plain, false, Some(ForcedLowering::Whole)),
        format!("{plain} {}", ForcedLowering::Whole.flag())
    );
    assert_eq!(
        run(avx512, Method::Plain, true, Some(ForcedLowering::Tracked)),
        format!(
            "{plain} {SHARE_SELECT_MASKS} {}",
            ForcedLowering::Tracked.flag()
        )
    );
}

/// Each [`Method`] lowers with the ordering answer of [`PIPELINE`] that its name
/// promises. The two orderings of the two
/// order-based methods that share a module must be one answer, or the pinned
/// listing would be built from code the search never timed.
#[test]
fn every_method_asks_the_pipeline_for_one_answer() {
    let function = two();
    let variant = &function.candidates()[0][0];
    let no_answers = Candidate {
        variant,
        shares: false,
        forcing: None,
    };
    let avx512 = FeatureSet::row(AVX512_SET);
    let orderings = [
        (Method::Plain, "machine"),
        (Method::Ordered, "trips"),
        (Method::Pinned, "trips"),
        (Method::Overlap, "overlap"),
    ];
    for (method, ordering) in orderings {
        assert_eq!(
            pipeline_flags(avx512, method, &no_answers),
            format!("{PIPELINE}=feature-set=avx512 ordering={ordering}"),
            "{method:?} lowers with another ordering answer of the pipeline",
        );
    }
}

/// Every row of [`FEATURE_SETS`] asks the pipeline for its own feature set and
/// nothing else. The register width, the register counts and the LLVM workarounds
/// of a feature set live in the table of the dialect, so the generator names none
/// of them, and no row of [`FEATURE_SETS`] can name a width that the `llvm-mca`
/// run of the same feature set (design decision D22) did not measure.
#[test]
fn the_run_of_every_feature_set_names_its_feature_set_and_no_option_answer() {
    let function = two();
    let variant = &function.candidates()[0][0];
    let expected = [
        ("avx512", "--sortnet-lower-cpu=feature-set=avx512"),
        ("avx512fp16", "--sortnet-lower-cpu=feature-set=avx512fp16"),
        ("avx102", "--sortnet-lower-cpu=feature-set=avx102"),
        ("avx2", "--sortnet-lower-cpu=feature-set=avx2"),
        ("sse42", "--sortnet-lower-cpu=feature-set=sse42"),
        ("neon", "--sortnet-lower-cpu=feature-set=neon"),
        ("sve2", "--sortnet-lower-cpu=feature-set=sve2"),
    ];
    for feature_set in &FEATURE_SETS {
        let (name, want) = expected
            .iter()
            .find(|(name, _)| *name == feature_set.name)
            .unwrap_or_else(|| {
                panic!(
                    "{} holds no expected feature-set answer, so its row is checked \
                     against nothing",
                    feature_set.name
                )
            });
        let own = pipeline_flags(
            feature_set,
            Method::Ordered,
            &Candidate {
                variant,
                shares: false,
                forcing: None,
            },
        );
        assert!(
            own.starts_with(want) && own.ends_with(" ordering=trips"),
            "{} asks the pipeline for {own}, which is not its own run",
            feature_set.name,
        );
        assert!(
            !own.contains(SHARE_SELECT_MASKS) && !own.contains("lowering="),
            "{name}: a run without a candidate answer names one anyway",
        );
    }
    assert_eq!(
        expected.len(),
        FEATURE_SETS.len(),
        "the expected feature-set answers name another set of feature sets than \
         FEATURE_SETS holds",
    );
}
