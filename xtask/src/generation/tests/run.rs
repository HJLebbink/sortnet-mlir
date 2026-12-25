use super::*;

/// `listings` returns the listings that a run makes of `function` at `feature_set` from
/// `networks`: each network with both answers of the sharing option where the feature set
/// charges for a written select mask, and with both answers of the `lowering` option where one
/// measured limit decides the route, each in the forms of the function (design decisions D17
/// and D21). The count reads neither [`candidates_to_lower`] nor [`catalog::Function::forms`],
/// so the two answer independently.
fn listings(
    function: &catalog::Function,
    feature_set: &FeatureSet,
    networks: &[catalog::Variant],
) -> usize {
    let two_routes = |network: &&catalog::Variant| {
        another_lowering_pays(function.element(), feature_set, network).is_some()
    };
    let routes = networks.len() + networks.iter().filter(two_routes).count();
    let answers = 1 + usize::from(feature_set.shares_masks());
    let pointer = usize::from(function.extra_forms && feature_set.masked_move);
    let parts = usize::from(function.front().is_some() && !feature_set.masked_move);
    let multi = usize::from(function.extra_forms);
    routes * answers * (1 + pointer + parts + multi)
}

/// A run of the whole catalog deletes a file below `generated/` that the run did not make, and
/// keeps the stage files, which the lowering writes before the end of the run. A filtered run
/// deletes nothing.
#[test]
fn a_full_run_deletes_stale_files_alone() {
    let root = fixtures::temp_folder("sortnet-generation-test", "stale");
    let output = |name: &str| Output {
        path: Path::new(files::GENERATED).join(name),
        text: name.to_string(),
    };
    let stage = output("mlir/stage.sortnet.mlir");
    let stale = output("asm/avx2/stale.s");
    for early in [&stage, &stale] {
        crate::files::write_file(&early.text, &root.join(&early.path)).unwrap();
    }
    let made = files::Made {
        outputs: vec![output("asm/avx2/made.s")],
        written: vec![stage.path],
        stale: 0,
    };
    for full in [false, true] {
        files::write_outputs(&root, &made, full, false, true).unwrap();
        for path in [&made.outputs[0].path, &made.written[0]] {
            assert!(root.join(path).is_file(), "{path:?} is gone, full {full}");
        }
        assert_eq!(root.join(&stale.path).is_file(), !full);
    }
    std::fs::remove_dir_all(&root).unwrap();
}

/// The progress counter counts one unit per listing the lowering runs: every
/// candidate of a feature set the model chooses among, and the network of the rule
/// alone at the other feature sets. A search run times every candidate on the machine, so
/// the run lowers every candidate at every feature set (design decision D22). A run that names
/// feature sets with `--feature-set` lowers and counts the listings of the named sets alone.
#[test]
fn the_progress_counts_one_unit_per_listing_of_a_function() {
    let timed = select::TimedWinners::new();
    for function in fixtures::sorts() {
        let units = |coverage, only: &[&'static FeatureSet]| {
            listing_units(function, coverage, &timed, only)
        };
        let count = |all: bool, only: Option<&str>| -> usize {
            let sets = function.feature_sets().iter().zip(function.candidates());
            let sets = sets.filter(|(set, _)| only.is_none_or(|name| set.name == name));
            sets.map(|(set, networks)| {
                let lowered = if all {
                    networks.len()
                } else {
                    compared(set, networks)
                };
                listings(function, set, &networks[..lowered])
            })
            .sum()
        };
        let symbol = &function.symbol;
        assert_eq!(
            units(Coverage::Compared, &[]),
            count(false, None),
            "{symbol}"
        );
        assert_eq!(units(Coverage::All, &[]), count(true, None), "{symbol}");
        for kept in &FEATURE_SETS {
            let wanted = count(false, Some(kept.name));
            assert_eq!(
                units(Coverage::Compared, &[kept]),
                wanted,
                "{symbol} at {}",
                kept.name
            );
        }
    }
}

/// `--feature-set` takes the name of a row of `FEATURE_SETS` or the title of the row,
/// in any case and with or without the `-` of the title, and an unknown name is an
/// error that lists the names there are.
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

/// `--filter` matches a symbol with a case-insensitive regular expression, matches
/// anywhere in the symbol, and rejects an invalid expression before lowering. A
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

/// The name of a listing names the CPU feature set once. A symbol that already ends with
/// the name of the feature set keeps the ending: the symbol of the top-k family names
/// the feature set where the family sits, because the family exists at that one feature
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
