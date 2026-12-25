use super::*;

/// Every feature the `llc` flags of an x86 feature set turn on reaches one of the two
/// lists that prove the feature through the capability token of the feature set: a
/// check `cargo xtask gen` writes from [`token_features`], or a read of `CPUID` that
/// [`FeatureSet::token_reads`] names. A feature that reaches neither lets a listing hold
/// an instruction no check of the token covers, and a CPU too old for the code would
/// pass `detect` and fault.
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
        let mut entries = feature_set.mattr_entries();
        assert!(
            entries.any(|entry| entry == "-prefer-256-bit"),
            "{}",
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

/// Both Arm feature sets lower networks of 128-bit registers (design decision D23). The NEON
/// feature set builds for the baseline of AArch64, so the code runs on every 64-bit Arm CPU: the
/// `llc` flags name the baseline CPU and no extension, because NEON is always there. The SVE2
/// feature set turns on SVE2 and names no CPU, because the run-time check of the feature set
/// tests SVE2 alone, so a listing can hold no instruction that the check leaves unproven.
#[test]
fn the_arm_llc_flags_enable_only_what_a_token_proves() {
    for (name, wanted) in [("neon", "-mcpu=generic"), ("sve2", "-mattr=+sve2")] {
        let feature_set = FeatureSet::row(name);
        assert_eq!(
            (feature_set.arch, feature_set.register_bits),
            (Arch::Arm, 128)
        );
        let flags = feature_set.llc.iter().copied();
        let flags = flags.filter(|flag| flag.starts_with("-mcpu=") || flag.starts_with("-mattr="));
        assert!(flags.eq([wanted]), "{name}: {:?}", feature_set.llc);
    }
}

/// Every feature set names the target of the instruction set of the feature set, in the `llc` run
/// that writes the listing and in the `llvm-mca` run that models the listing, so a listing is never
/// written for one target and modelled as another.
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
