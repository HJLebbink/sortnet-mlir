use super::*;

/// Every feature the `llc` flags of an x86 feature set turn on reaches one of the
/// two lists its capability token proves it with: a check `cargo xtask gen` writes
/// from [`token_features`], or a read of `CPUID` that [`FeatureSet::token_reads`]
/// names. A feature that reaches neither lets a listing hold an instruction no check
/// of the token covers, and a CPU too old for the code would pass `detect` and fault.
/// The call of [`token_features`] also holds that the `-mcpu=` of every row names a
/// level [`X86_64_LEVELS`] knows, since a baseline the table leaves out stands for
/// features no check asks the processor about.
#[test]
fn every_feature_the_llc_flags_turn_on_reaches_a_check_of_the_token() {
    for feature_set in FEATURE_SETS.iter().filter(|set| set.arch == Arch::X86) {
        let checked = token_features(feature_set);
        let added = added_feature_names(feature_set);
        for name in &added {
            assert!(
                checked.contains(name) || feature_set.token_reads.contains(name),
                "{}: its llc flags turn on {name}, which reaches neither a check that \
                 gen writes for its token nor the CPUID reads that list names",
                feature_set.name
            );
        }
        for name in feature_set.token_reads {
            assert!(
                added.contains(name),
                "{}: its token reads {name} from CPUID, which no flag of its row \
                 turns on",
                feature_set.name
            );
        }
        let mut once = checked.clone();
        once.sort_unstable();
        once.dedup();
        assert_eq!(
            once.len(),
            checked.len(),
            "{}: the levels and the -mattr= flags name one feature twice, so its token \
             would ask about it twice",
            feature_set.name
        );
    }
}

/// The three feature sets with 512-bit registers keep `-prefer-256-bit`, because the
/// tuning of their CPU can otherwise split a 512-bit vector into two 256-bit halves.
/// A listing of two halves moves the same values with twice the instructions.
#[test]
fn the_512_bit_feature_sets_keep_the_512_bit_vectors_whole() {
    for feature_set in FEATURE_SETS.iter().filter(|set| set.register_bits == 512) {
        assert!(
            feature_set
                .llc
                .iter()
                .any(|flag| flag.contains("-prefer-256-bit")),
            "{} leaves -prefer-256-bit out, so tuning may split every \
             512-bit vector into halves",
            feature_set.name
        );
    }
}

/// `added_feature_names` returns the names that a `-mattr=+name` entry of the `llc`
/// flags of `feature_set` turns on, in the order of the flags. An entry that turns a
/// feature off names a tuning choice, such as `-prefer-256-bit`, and turns on nothing.
fn added_feature_names(feature_set: &FeatureSet) -> Vec<&'static str> {
    feature_set
        .mattr_entries()
        .filter_map(|entry| entry.strip_prefix('+'))
        .collect()
}

/// `arm_feature_set` returns the AArch64 feature set named `name`.
fn arm_feature_set(name: &str) -> &'static FeatureSet {
    FeatureSet::named(name)
        .filter(|feature_set| feature_set.arch == Arch::Arm)
        .unwrap_or_else(|| panic!("FEATURE_SETS holds no {name} feature set"))
}

/// Both Arm feature sets lower the 128-bit networks of the SSE4.2 feature set, which is
/// the code design decision D23 measured, and ask the pipeline for it the same way:
/// the two runs differ by the feature-set answer alone.
#[test]
fn the_arm_feature_sets_lower_the_networks_of_the_128_bit_feature_set() {
    let function = two();
    let variant = &function.candidates()[0][0];
    let no_answers = Candidate {
        variant,
        shares: false,
        forcing: None,
    };
    let sse42 = FeatureSet::row("sse42");
    let answers = |feature_set: &FeatureSet| {
        let run = pipeline_flags(feature_set, Method::Plain, &no_answers);
        let (_, rest) = run
            .split_once(" ordering=")
            .unwrap_or_else(|| panic!("{run} names no ordering answer"));
        format!("ordering={rest}")
    };
    for name in ["neon", "sve2"] {
        let feature_set = arm_feature_set(name);
        assert_eq!(
            feature_set.register_bits, 128,
            "{name} has a 128-bit register"
        );
        assert_eq!(
            feature_set.register_bits, sse42.register_bits,
            "{name} lanes"
        );
        assert_eq!(
            answers(feature_set),
            answers(sse42),
            "{name} asks the pipeline in another way than SSE4.2 does"
        );
    }
}

/// The NEON feature set builds for the baseline of AArch64, so its code runs on
/// every 64-bit Arm CPU: its `llc` flags name the baseline CPU and no
/// extension, because NEON is always there.
#[test]
fn the_neon_llc_flags_name_no_extension() {
    let feature_set = arm_feature_set("neon");
    let cpu = feature_set
        .llc
        .iter()
        .find(|flag| flag.starts_with("-mcpu="))
        .copied();
    assert_eq!(
        cpu,
        Some("-mcpu=generic"),
        "the NEON feature set names no CPU"
    );
    assert!(
        !feature_set
            .llc
            .iter()
            .any(|flag| flag.starts_with("-mattr=")),
        "the NEON feature set names an extension, so a listing could use an \
         instruction the baseline CPU does not have"
    );
}

/// The SVE2 feature set turns on SVE2 and no other feature, as the AVX-512 feature set
/// names exactly the set `Avx512::detect` tests: the run-time check of the
/// feature set tests SVE2 alone, so a listing can hold no instruction that check
/// leaves unproven.
#[test]
fn the_sve2_llc_flags_enable_only_the_feature_the_token_will_test() {
    let feature_set = arm_feature_set("sve2");
    let features: Vec<&str> = feature_set
        .llc
        .iter()
        .filter_map(|flag| flag.strip_prefix("-mattr="))
        .flat_map(|attr| attr.split(','))
        .collect();
    assert_eq!(
        features,
        ["+sve2"],
        "the SVE2 feature set names another feature"
    );
    assert!(
        !feature_set
            .llc
            .iter()
            .any(|flag| flag.starts_with("-mcpu=")),
        "-mcpu= would name the features of one CPU, which no token proves"
    );
}

/// Every feature set names the target of its own instruction set, in the `llc` run
/// that writes the listing and in the `llvm-mca` run that models it, so a
/// listing is never written for one target and modelled as another.
#[test]
fn a_feature_set_names_one_target_for_its_listing_and_its_model() {
    for feature_set in &FEATURE_SETS {
        let llc = llc_flags(feature_set);
        let triples: Vec<&str> = llc
            .iter()
            .filter(|flag| flag.starts_with("-mtriple="))
            .copied()
            .collect();
        assert_eq!(
            triples,
            [feature_set.arch.triple()],
            "{} lowered for two targets",
            feature_set.name
        );
        if let Some(model) = feature_set.mca {
            assert_eq!(
                mca_flags(feature_set, model).first().copied(),
                Some(feature_set.arch.triple()),
                "{} modelled for another target",
                feature_set.name
            );
        }
    }
}
