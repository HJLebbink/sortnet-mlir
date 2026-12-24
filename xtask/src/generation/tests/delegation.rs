use super::*;

/// `pair` returns two feature sets of `function`, each with one candidate of the aligned form
/// that holds one instruction at the given cycles.
fn pair<'a>(
    function: &'a catalog::Function,
    names: [&'static str; 2],
    listings: [(&str, Option<f64>); 2],
) -> Vec<FeatureSetBuild<'a>> {
    let build = |(name, (line, cycles)): (&'static str, (&str, Option<f64>))| {
        let built = made(function, name, Form::Aligned, line, cycles);
        FeatureSetBuild::new(FeatureSet::row(name), [(Form::Aligned, vec![built])])
    };
    names.into_iter().zip(listings).map(build).collect()
}

/// The AVX-512 feature set sorts with the AVX2 listing when the model makes the AVX2 listing
/// clearly the cheaper of the two: the listing of the feature set is the 256-bit code under
/// the AVX-512 name, the counts row says `AVX2 used`, and `generated/selection.md` records
/// the choice (design decision D27). A saving below the margin of the model keeps the 512-bit
/// listing. Equal code at both feature sets is no borrow, and without both modelled costs
/// there is no choice, so neither case has a row.
#[test]
fn the_avx512_feature_set_borrows_a_clearly_faster_avx2_listing() {
    let function = two();
    for (own, narrow, kept) in [
        ((ZMM, Some(100.0)), (YMM, Some(60.0)), Some(1)),
        ((ZMM, Some(100.0)), (YMM, Some(98.0)), Some(0)),
        ((ZMM, Some(100.0)), (ZMM, Some(60.0)), None),
        ((ZMM, None), (YMM, Some(60.0)), None),
    ] {
        let builds = pair(&function, [AVX512_SET, AVX2_SET], [own, narrow]);
        let lowered = emitted(&function, &builds);
        let listing = listing_of(&lowered, "avx512", &function, Form::Aligned).unwrap();
        let borrows = kept == Some(1);
        assert_eq!(listing.contains("ymm"), borrows, "{listing}");
        assert_eq!(listing.contains("zmm"), !borrows, "{listing}");
        let label = link_name(&function.symbol, FeatureSet::row("avx512"));
        assert!(listing.contains(&format!("{label}:")), "{listing}");
        assert_eq!(kept_of(&lowered, X86_SETS_TITLE, &function.symbol), kept);
        let table = counts::rows_table(&lowered.counts[..1]);
        assert!(table.contains("AVX-512"), "{table}");
        assert_eq!(table.contains("AVX2 used"), borrows, "{table}");
    }
}

/// The multi form follows a borrowed plain listing with the AVX2 multi listing, so one call of
/// the function runs one width through both codes (design decision D27). The drop-in form keeps
/// the 512-bit code, because the dispatcher of the drop-in sort needs the masked moves of
/// AVX-512 to read a slice (design decision D21).
#[test]
fn the_multi_form_follows_a_borrowed_listing_and_the_drop_in_form_does_not() {
    let function = two();
    let listings = [(ZMM, Some(100.0)), (YMM, Some(60.0))];
    let mut builds = pair(&function, [AVX512_SET, AVX2_SET], listings);
    for (build, (line, cycles)) in builds.iter_mut().zip(listings) {
        let multi = made(&function, build.feature_set.name, Form::Multi, line, cycles);
        *build.forms.get_mut(Form::Multi) = vec![multi];
    }
    let masked = "vmovdqu32\tzmm0{k1}{z}, [rcx]";
    let masked = made(&function, AVX512_SET, Form::Pointer, masked, Some(110.0));
    *builds[0].forms.get_mut(Form::Pointer) = vec![masked];
    let lowered = emitted(&function, &builds);
    let multi = listing_of(&lowered, "avx512", &function, Form::Multi).unwrap();
    assert!(multi.contains("ymm") && !multi.contains("zmm"), "{multi}");
    let drop_in = listing_of(&lowered, "avx512", &function, Form::Pointer).unwrap();
    assert!(drop_in.contains("vmovdqu32\tzmm0"), "{drop_in}");
}

/// The padded listing is taken where the listing holds clearly fewer instructions than the
/// straddling listing, which is what the permutes over both sources cost: the model measures
/// the straddling listing of 40 values of a 16-bit type the cheaper of the two and the
/// processor disagrees. A padded listing of equal size is taken only where the model makes
/// the listing the cheaper of the two, and never where the padding adds an instruction.
#[test]
fn the_instructions_decide_the_padding_before_the_model_does() {
    let straddling = |cycles| priced(0, Some(cycles), 180);
    let taken = |cycles, padded| worth_the_padding(&straddling(cycles), &padded);
    // A sixteenth of 180 instructions is 11.25.
    assert!(taken(90.0, priced(0, Some(99.0), 168)));
    assert!(!taken(90.0, priced(0, Some(99.0), 169)));
    assert!(!worth_the_padding(
        &priced(0, Some(99.0), 145),
        &straddling(90.0)
    ));
    assert!(taken(100.0, priced(0, Some(90.0), 180)));
    assert!(!taken(90.0, priced(0, Some(100.0), 180)));
    assert!(!taken(100.0, priced(0, Some(90.0), 181)));
}

/// Where the model measured both masked listings of an array, the memory trips decide the pair
/// before the modelled cycles, as [`crate::cost::rank`] decides a pair. The instruction rule
/// of [`worth_the_padding`] keeps every case of that rule, and a listing that the model
/// measured alone stays a case for that rule alone.
#[test]
fn the_pair_of_two_measured_masked_listings_is_decided_by_its_trips() {
    let straddling = priced(4, Some(90.0), 180);
    let fewer_trips = priced(2, Some(99.0), 180);
    assert!(takes_the_padding(&straddling, &priced(6, Some(60.0), 150)));
    assert!(takes_the_padding(&straddling, &fewer_trips));
    assert!(!takes_the_padding(&straddling, &priced(4, Some(99.0), 180)));
    assert!(!takes_the_padding(&priced(4, None, 180), &fewer_trips));
}

/// An SVE2 listing ships where the model makes the listing cheaper than the NEON listing of
/// the function, and `generated/selection.md` names the kept listing. Equal code ships once,
/// because the `Sve2` token runs the NEON code on any SVE2 CPU. The NEON listing always ships,
/// and both feature sets keep a counts row (design decision D23).
#[test]
fn an_sve2_listing_ships_where_the_model_makes_it_faster() {
    let function = two();
    let (add, ext) = ("add\tx0, x0, #1", "ext\tv0.16b, v1.16b, v2.16b, #8");
    for (neon, sve2, kept) in [
        ((add, Some(10.0)), (add, Some(10.0)), 0),
        ((add, Some(10.0)), (ext, Some(10.4)), 0),
        ((add, Some(10.4)), (ext, Some(10.0)), 1),
    ] {
        let builds = pair(&function, [NEON_SET, SVE2_SET], [neon, sve2]);
        let lowered = emitted(&function, &builds);
        let ships = |name| listing_of(&lowered, name, &function, Form::Aligned).is_some();
        assert_eq!(
            (ships("neon"), ships("sve2")),
            (true, kept == 1),
            "{sve2:?}"
        );
        assert_eq!(
            kept_of(&lowered, ARM_SETS_TITLE, &function.symbol),
            Some(kept)
        );
        assert_eq!(lowered.counts.len(), 2);
    }
}

/// The timings give the sorts of 64 pairs of 64-bit fields to NEON, and no other
/// function: an SVE2 listing that the model makes cheaper does not ship for such a
/// sort (design decision D23).
#[test]
fn the_timings_give_the_64_pairs_of_64_bit_fields_to_neon() {
    let by_time = fixtures::key_values()
        .iter()
        .filter(|function| neon_by_time(function));
    let by_time: Vec<&str> = by_time.map(|function| function.symbol.as_str()).collect();
    let wanted = ["f64", "i64", "u64"]
        .map(|key| ["asc", "desc"].map(|order| format!("sortnet_kv_{key}_u64_64_{order}")));
    assert_eq!(by_time, wanted.concat());
    let delegate = delegation(FeatureSet::row(SVE2_SET), StandsIn::Call);
    let delegate = delegate.expect("NEON stands in for SVE2");
    for neon_by_time in [false, true] {
        let pair = ArmPair {
            cycles: (Some(10.4), Some(10.0)),
            same_code: false,
            neon_by_time,
        };
        assert_eq!(pair.ships(delegate), !neon_by_time);
    }
}

/// The multi form is chosen by the cycles of the multi listings: a function whose plain form
/// ships an SVE2 listing still ships the NEON multi listing alone when the model makes the
/// SVE2 multi form the slower of the pair (design decision D23).
#[test]
fn the_multi_form_is_chosen_by_its_own_cycles() {
    let function = two();
    let (add, ext) = ("add\tx0, x0, #1", "ext\tv0.16b, v1.16b, v2.16b, #8");
    let listings = [(add, Some(10.0)), (ext, Some(9.0))];
    let mut builds = pair(&function, [NEON_SET, SVE2_SET], listings);
    for (build, (line, cycles)) in builds.iter_mut().zip([(add, 20.0), (ext, 30.0)]) {
        let name = build.feature_set.name;
        let multi = made(&function, name, Form::Multi, line, Some(cycles));
        *build.forms.get_mut(Form::Multi) = vec![multi];
    }
    let lowered = emitted(&function, &builds);
    let ships = |name, form| listing_of(&lowered, name, &function, form).is_some();
    assert!(ships("neon", Form::Multi) && !ships("sve2", Form::Multi));
    assert!(ships("sve2", Form::Aligned));
}
