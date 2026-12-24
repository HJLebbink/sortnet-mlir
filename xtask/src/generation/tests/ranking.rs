use super::*;

/// `with` returns `built` as the candidate of the answers `shares` and `forcing`.
fn with(built: Built<'static>, shares: bool, forcing: Option<ForcedLowering>) -> Built<'static> {
    Built {
        shares,
        forcing,
        ..built
    }
}

/// `at_avx512` returns the AVX-512 feature set with `candidates` of the aligned form.
fn at_avx512(candidates: Vec<Built<'static>>) -> FeatureSetBuild<'static> {
    FeatureSetBuild::new(FeatureSet::row(AVX512_SET), [(Form::Aligned, candidates)])
}

/// At a feature set with a model, the listings of one network stand by the two
/// answers of the options of the pass: first the listing of the run that leaves
/// [`SHARE_SELECT_MASKS`] off and the listing of the run that sets the option, and behind
/// the two listings again with the other answer of the `lowering` option, where one
/// measured limit alone decides the route of the array. Elsewhere no candidate shares,
/// and the first network stands alone (design decision D22).
#[test]
fn the_candidates_of_a_network_stand_by_the_answers_of_both_options() {
    let timed = select::TimedWinners::new();
    let mut routes = Vec::new();
    for function in fixtures::sorts() {
        for (&feature_set, networks) in function.feature_sets().iter().zip(function.candidates()) {
            let mut wanted = Vec::new();
            for network in &networks[..compared(feature_set, networks)] {
                let other = another_lowering_pays(function.element(), feature_set, network);
                routes.extend(other);
                for forcing in std::iter::once(None).chain(other.map(Some)) {
                    wanted.push((network.spec(), false, forcing));
                    if feature_set.shares_masks() {
                        wanted.push((network.spec(), true, forcing));
                    }
                }
            }
            let list =
                candidates_to_lower(function, feature_set, networks, Coverage::Compared, &timed);
            let list = list
                .iter()
                .map(|one| (one.variant.spec(), one.shares, one.forcing));
            assert!(
                list.eq(wanted),
                "{} at {}",
                function.symbol,
                feature_set.name
            );
        }
    }
    for route in [ForcedLowering::Tracked, ForcedLowering::Whole] {
        assert!(routes.contains(&route), "no sort is offered {route:?}");
    }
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
    for (name, sorts, wanted) in [
        ("avx512", "u8_256", Some(ForcedLowering::Tracked)),
        ("avx512", "u64_16 u64_17", Some(ForcedLowering::Whole)),
        ("avx512", "u8_96 u8_16 u64_24 u64_8", None),
        ("avx2", "u32_32", Some(ForcedLowering::Tracked)),
        ("avx2", "u32_64 u32_16 u16_32 u16_512", None),
        ("sse42", "u32_16", None),
    ] {
        for sort in sorts.split(' ') {
            let symbol = format!("sortnet_sort_{sort}_asc");
            let function = fixtures::find(fixtures::sorts(), &symbol);
            let (feature_set, networks) = fixtures::at_feature_set(function, name);
            let offered = |network| another_lowering_pays(function.element(), feature_set, network);
            // The network of 17 inputs is a candidate beside the matrix network, and the
            // exception of the pass holds for one of the two.
            if sort == "u64_17" {
                assert!(networks.iter().map(offered).any(|other| other == wanted));
            } else {
                assert_eq!(offered(&networks[0]), wanted, "{symbol} at {name}");
            }
        }
    }
}

/// The static rule keeps the listing of the fewest memory trips, then of the fewest modelled
/// cycles, because `llvm-mca` underrates the cost of a trip (design decision D5), then of the
/// fewest instructions, and then the listing that shares no select mask: a shared mask has to
/// earn the place in the model, because LLVM may answer a new mask constant with other
/// shuffles. Where nothing separates two candidates, the earlier stands. Of a pair of one
/// network that differs in the route, the forced route stays only for fewer trips or fewer
/// modelled cycles.
#[test]
fn the_static_choice_reads_trips_cycles_instructions_and_masks_in_that_order() {
    let choice = |candidates| at_avx512(candidates).static_choice();
    let cost = |trips, cycles, instructions| priced(trips, Some(cycles), instructions);
    let shared = |trips, cycles, count| with(cost(trips, cycles, count), true, None);
    assert_eq!(choice(vec![cost(124, 848.54, 1), shared(82, 849.66, 1)]), 1);
    assert_eq!(choice(vec![cost(0, 11.0, 2), shared(0, 10.0, 2)]), 1);
    assert_eq!(choice(vec![cost(0, 9.0, 2), shared(0, 10.0, 1)]), 0);
    assert_eq!(choice(vec![cost(0, 10.0, 2), shared(0, 10.0, 1)]), 1);
    assert_eq!(choice(vec![cost(0, 10.0, 1), shared(0, 10.0, 2)]), 0);
    assert_eq!(choice(vec![cost(0, 10.0, 2), shared(0, 10.0, 2)]), 0);
    assert_eq!(choice(vec![priced(0, None, 1), priced(0, None, 1)]), 0);
    for route in [ForcedLowering::Tracked, ForcedLowering::Whole] {
        let forced = |trips, cycles, count| with(cost(trips, cycles, count), false, Some(route));
        assert_eq!(choice(vec![cost(2, 20.0, 1), forced(4, 5.0, 1)]), 0);
        assert_eq!(choice(vec![cost(4, 20.0, 1), forced(2, 50.0, 1)]), 1);
        assert_eq!(choice(vec![cost(2, 12.0, 1), forced(2, 9.0, 3)]), 1);
        assert_eq!(choice(vec![cost(2, 10.0, 3), forced(2, 10.0, 1)]), 0);
    }
}

/// A candidate that shares select masks and gives the code of the plain candidate
/// of the network in every form is a second copy of the listing, so the candidate leaves
/// the list: the model of design decision D22, the table `generated/selection.md`, and the
/// timing of `cargo xtask search` then see one listing where the pass answered the sharing
/// option with equal code. A listing that differs in any form keeps both candidates, because
/// something has to choose between the two.
#[test]
fn the_sharing_candidate_that_copies_its_plain_candidate_leaves_the_list() {
    let function = two();
    let variant = &function.candidates()[0][0];
    let candidates = [false, true].map(|shares| Candidate {
        variant,
        shares,
        forcing: None,
    });
    let earlier = earlier_of_network(&candidates);
    let list =
        |lines: [&str; 2]| lines.map(|line| made(&function, AVX512_SET, Form::Aligned, line, None));
    let (same, differs) = (list([ZMM, ZMM]), list([ZMM, YMM]));
    assert_eq!(drops_shared(&earlier, &[&same, &[], &[]]), [false, true]);
    assert_eq!(
        drops_shared(&earlier, &[&differs, &[], &[]]),
        [false, false]
    );
    assert_eq!(
        drops_shared(&earlier, &[&same, &[], &differs]),
        [false, false]
    );
}

/// Of the ordering methods of one network, equal trips and equal modelled cycles leave the
/// choice to the instructions.
#[test]
fn the_method_choice_keeps_the_fewer_instructions_of_two_equal_listings() {
    let mut built = priced(0, Some(40.0), 1);
    let first = built.listings[0].clone();
    built.listings = Method::ALL
        .map(|method| Listing {
            method,
            instructions: usize::from(method != Method::Overlap),
            ..first.clone()
        })
        .to_vec();
    assert_eq!(built.kept_listing().method, Method::Overlap);
}

/// The candidate list of a form holds three rows of every listing: one for each ask of
/// [`Align::ALL`], the widest first, beside the candidate and the ordering method the
/// listing belongs to. The timing program assembles one function per row of
/// the list, which is why the three asks of one code are three rows
/// ([`crate::dynamic::files`], design decision D22). The three rows of one listing carry one
/// cost, so the ranking of [`crate::cost::rank`] keeps the first of the rows, the widest ask: a
/// narrower start has to beat the widest start by the margin of [`crate::cost::MARGIN`],
/// because no build of the program can move the widest start. Of two rows that a stale timing
/// leaves standing, equal in every count, the row that shares no select mask stands.
#[test]
fn the_candidate_list_holds_the_three_asks_of_every_method() {
    let mut all = with(priced(0, Some(40.0), 1), true, None);
    let first = all.listings[0].clone();
    all.listings = Method::ALL
        .map(|method| Listing {
            method,
            ..first.clone()
        })
        .to_vec();
    let build = at_avx512(vec![all, priced(0, Some(40.0), 1)]);
    let mut wanted = Vec::new();
    for (candidate, methods) in [(0, &Method::ALL[..]), (1, &[Method::Plain])] {
        for &method in methods {
            wanted.extend(Align::ALL.map(|align| (candidate, method, align)));
        }
    }
    let rows = build.timed_rows(Form::Aligned);
    let rows = rows
        .iter()
        .map(|row| (row.candidate, row.method, row.align));
    assert!(rows.eq(wanted.iter().copied()));
    let kept = |among: &[usize]| static_kept_among(&build, Form::Aligned, among);
    let row = |candidate, align| {
        Some(Kept {
            candidate,
            listing: 0,
            align,
        })
    };
    assert_eq!(kept(&[0, 1, 2]), row(0, Align::WIDE));
    assert_eq!(kept(&[1, 2]), row(0, Align::Bytes32));
    let plain = Method::ALL.len() * Align::ALL.len();
    assert_eq!(kept(&[0, plain]), row(1, Align::WIDE));
}

/// The row of `generated/selection.md` shows the counts of the listing that the search file
/// timed: the cycles of a row are read from the listing the row names, and
/// not from the row that stands at the same place in the list of today.
#[test]
fn the_table_shows_the_cycles_of_the_listing_the_row_timed() {
    let build = at_avx512(vec![priced(0, Some(40.0), 1), priced(0, Some(400.0), 1)]);
    let named = |candidate: usize, ns: f64| select::TimedRow {
        candidate,
        method: Method::Plain,
        align: Align::WIDE,
        ns,
        network: format!("data/sort-0{candidate}.txt"),
    };
    let timed = Timing::Timed(select::Timed {
        rows: vec![named(1, 8.0), named(0, 12.0)],
        kept: 0,
        fingerprint: build.fingerprint(Form::Aligned),
    });
    let row = choice_row(&two(), &build, Form::Aligned, &timed, 0);
    let cycles = row.candidates.iter().map(|(_, cycles)| *cycles);
    assert!(cycles.eq([Some(400.0), Some(40.0)]));
}

/// The run of the pipeline names the feature set, the ordering answer that the name of the
/// [`Method`] promises, and the answers of the candidate alone. The two methods that share
/// one module ask for one answer, or the pinned listing would be built from code the search
/// never timed. The register width, the register counts and the LLVM workarounds of a feature
/// set live in the table of the dialect, so no run names a width that the `llvm-mca` run of
/// the feature set did not measure (design decisions D14 and D22).
#[test]
fn a_run_of_the_pipeline_names_the_feature_set_the_order_and_the_answers() {
    let variant = &fixtures::sorts()[0].candidates()[0][0];
    for feature_set in &FEATURE_SETS {
        for (method, ordering) in [
            (Method::Plain, "machine"),
            (Method::Ordered, "trips"),
            (Method::Pinned, "trips"),
            (Method::Overlap, "overlap"),
        ] {
            for (shares, sharing) in [(false, ""), (true, " share-select-masks=shared")] {
                for (forcing, route) in [
                    (None, ""),
                    (Some(ForcedLowering::Tracked), " lowering=tracked"),
                    (Some(ForcedLowering::Whole), " lowering=whole"),
                ] {
                    let candidate = Candidate {
                        variant,
                        shares,
                        forcing,
                    };
                    let name = feature_set.name;
                    let run = "--sortnet-lower-cpu=feature-set=";
                    assert_eq!(
                        pipeline_flags(feature_set, method, &candidate),
                        format!("{run}{name} ordering={ordering}{sharing}{route}")
                    );
                }
            }
        }
    }
}
