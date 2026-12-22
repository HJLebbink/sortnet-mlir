use super::*;

/// The progress counter counts one unit per listing the lowering runs: every
/// candidate of a feature set the model chooses among, and the network of the rule
/// alone at the other feature sets, each in the forms the function has. The rule
/// lives in [`candidates_to_lower`] and [`catalog::Function::forms`], which the
/// lowering reads too, so this pins what a run counts against what it does.
#[test]
fn the_progress_counts_one_unit_per_listing_of_a_function() {
    let timed = select::TimedWinners::new();
    for function in fixtures::sorts() {
        let expected: usize = units_of(function, |feature_set, candidates| {
            let networks = if feature_set.mca.is_some() {
                candidates
            } else {
                &candidates[..1]
            };
            listings_of(function, feature_set, networks)
        });
        assert_eq!(
            listing_units(function, Coverage::Compared, &timed, &[]),
            expected,
            "{}: the counter counts another number of listings than the lowering writes",
            function.symbol
        );
    }
}

/// A run that names feature sets with `--feature-set` lowers only theirs, and the
/// counter counts only theirs. The AVX-512 feature set and the AVX2 feature set
/// are the pair this matters for: the model may let one listing stand at both
/// (design decision D27), so a filtered run must count neither more nor less than
/// the listings it was asked for.
#[test]
fn a_run_that_names_feature_sets_counts_only_their_listings() {
    let timed = select::TimedWinners::new();
    for kept in FEATURE_SETS.iter() {
        let only = [kept];
        for function in fixtures::sorts() {
            let expected: usize = units_of(function, |feature_set, candidates| {
                if feature_set.name != kept.name {
                    0
                } else {
                    let networks = if feature_set.mca.is_some() {
                        candidates
                    } else {
                        &candidates[..1]
                    };
                    listings_of(function, feature_set, networks)
                }
            });
            assert_eq!(
                listing_units(function, Coverage::Compared, &timed, only.as_slice()),
                expected,
                "{}: a run at {} counts another number of listings than it lowers",
                function.symbol,
                kept.name
            );
        }
    }
}

/// `--feature-set` takes the name of a row of `FEATURE_SETS` or its title, in any
/// case and with or without the `-` of the title, and an unknown name is an error
/// that lists the names there are.
#[test]
fn the_feature_set_flag_takes_a_name_or_a_title() {
    for (asked, name) in [
        ("avx512", "avx512"),
        ("AVX512", "avx512"),
        ("AVX-512", "avx512"),
        ("avx-512 fp16", "avx512fp16"),
        ("avx10.2", "avx102"),
        ("SSE4.2", "sse42"),
        ("neon", "neon"),
        ("SVE2", "sve2"),
    ] {
        assert_eq!(
            feature_set_of(asked).map(|feature_set| feature_set.name),
            Ok(name),
            "{asked}"
        );
    }
    let error = feature_set_of("sse4")
        .err()
        .expect("sse4 is no feature set");
    assert!(error.contains("sse42"), "the error lists sse42: {error}");
}

/// A search run times every candidate on the machine, so it has no
/// model to trust and lowers every one of them at every feature set
/// (design decision D22). The counter counts them all, both answers of the sharing
/// option and the other answer of the `lowering` option included, because a timed
/// winner can be any of the listings.
#[test]
fn a_run_that_times_every_candidate_lowers_every_candidate() {
    let timed = select::TimedWinners::new();
    for function in fixtures::sorts() {
        let expected: usize = units_of(function, |feature_set, candidates| {
            listings_of(function, feature_set, candidates)
        });
        assert_eq!(
            listing_units(function, Coverage::All, &timed, &[]),
            expected,
            "{}: a run that times the candidates lowers another number of listings \
             than it counts",
            function.symbol
        );
    }
}

/// Versions that semver treats as compatible give the same link name, and
/// incompatible ones give different names.
#[test]
fn the_link_name_holds_the_part_of_the_version_semver_compares() {
    assert_eq!(compatible_version("0.0.3"), "0_0_3");
    assert_eq!(compatible_version("0.1.0"), "0_1");
    assert_eq!(compatible_version("0.1.7"), "0_1");
    assert_eq!(compatible_version("0.2.0-rc.1"), "0_2");
    assert_eq!(compatible_version("1.4.2"), "1");
    assert_eq!(compatible_version("2.0.0+build"), "2");
}

/// `--filter` matches a symbol with a case-insensitive regular expression,
/// matches anywhere in it, and rejects an invalid one before lowering. A
/// symbol reads `sortnet_sort_u32_16_asc`, so an anchored pattern names that
/// prefix.
#[test]
fn the_filter_is_a_case_insensitive_regular_expression() {
    let u32_16 = Filter::new("u32_16").expect("a plain symbol is a valid regex");
    assert!(u32_16.selects("sortnet_sort_u32_16_asc"));
    assert!(u32_16.selects("sortnet_Sort_U32_16_desc"));
    assert!(!u32_16.selects("sortnet_sort_u64_16_asc"));

    let anchored = Filter::new(r"^sortnet_sort_u\d+_16_asc$").expect("an anchored regex is valid");
    assert!(anchored.selects("sortnet_sort_u32_16_asc"));
    assert!(!anchored.selects("sortnet_sort_u32_16_desc"));

    assert!(Filter::new("(u32").is_err());
}

/// The name of a listing names its CPU feature set once. A symbol that already
/// ends with that name keeps it as it is: the symbol of the top-k family names
/// the feature set it sits at, because the family exists at that one feature
/// set (design decision D24).
#[test]
fn the_name_of_a_listing_names_its_feature_set_once() {
    let avx512 = FeatureSet::row("avx512");
    assert_eq!(
        listing_name("sortnet_sort_u32_32_asc", avx512),
        "sortnet_sort_u32_32_asc_avx512"
    );
    assert_eq!(
        listing_name("sortnet_topk_u32_32_k8_avx512", avx512),
        "sortnet_topk_u32_32_k8_avx512"
    );
    assert_eq!(
        link_name("sortnet_topk_u32_32_k8_avx512", avx512),
        "sortnet_topk_u32_32_k8_avx512_v0_1"
    );
}
