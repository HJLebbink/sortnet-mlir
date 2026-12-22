//! The listing of another CPU feature set that stands in for the own listing of a feature
//! set: the NEON listing that the `Sve2` token calls (design decision D23), and the AVX2
//! listing that the AVX-512 feature set writes under the own name of the feature set
//! (design decision D27).

use super::*;

/// The listings of one form of a function at the two Arm feature sets
/// (design decision D23). The two feature sets lower the same 128-bit networks, so for
/// most functions the SVE2 listing is the NEON listing under another name, and
/// the package would carry the same code twice against the 10 MiB that
/// crates.io allows (design decision D20). The `Sve2` token may call the NEON
/// listing: SVE2 is an Armv9 feature, and Armv9 includes Advanced SIMD.
#[derive(Clone, Copy)]
pub(crate) struct ArmPair {
    /// The cycles one call costs in the `llvm-mca` model of each listing, the
    /// NEON listing first, or `None` for a listing nothing modelled.
    pub(crate) cycles: (Option<f64>, Option<f64>),
    /// Whether the two listings are the same code.
    pub(crate) same_code: bool,
    /// Whether the timings give the pair to NEON, whatever the model says.
    pub(crate) neon_by_time: bool,
}

impl ArmPair {
    /// `ships` tells whether the run writes the SVE2 listing of the pair, which the
    /// substitution of the Arm row decides. An unmodelled feature set, or a listing
    /// the model cannot tell apart from the NEON one, keeps only the NEON listing.
    pub(crate) fn ships(self, delegate: Delegate) -> bool {
        !self.neon_by_time && delegate.stands_in(self.cycles.0, self.cycles.1, self.same_code)
    }
}

/// `neon_by_time` tells whether the NEON listing of `function` takes less time than the SVE2
/// listing against the order of the model: the sort of 64 pairs of 64-bit fields. On an Arm
/// Cortex-X925, 64 random `u64` pairs take 195 ns in the NEON listing and 220 ns in the SVE2
/// listing, and the model gives 842 and 815 cycles. Both listings keep most values on the
/// stack, and `llvm-mca` counts no wait of a load for the store of the value.
pub(crate) fn neon_by_time(function: &catalog::Function) -> bool {
    function.family() == catalog::Kind::KeyValue
        && function.length() == 64
        && function.element().bits() == 64
        && function
            .carried()
            .is_some_and(|carried| carried.bits() == 64)
}

/// The choice between the two Arm listings of every form of one function
/// (design decision D23).
#[derive(Clone, Copy)]
pub(super) struct ArmListings {
    /// The substitution the Arm feature set made with the NEON listing, or `None`
    /// when the run lowers no listing of it.
    delegate: Option<Delegate>,
    /// The pair of the plain form, or `None` when a feature set holds no plain form.
    plain: Option<ArmPair>,
    /// The pair of the multi form, or `None` for a function without that form.
    multi: Option<ArmPair>,
}

impl ArmListings {
    /// `of` pairs the kept listing of each form at the two Arm feature sets of one
    /// `function`.
    pub(super) fn of(
        function: &catalog::Function,
        feature_sets: &[FeatureSetBuild],
        kept_of: &[Choices],
    ) -> ArmListings {
        let pair = |form: Form| -> Option<ArmPair> {
            let at = |name: &str| {
                feature_sets
                    .iter()
                    .zip(kept_of)
                    .find(|(build, _)| build.feature_set.name == name)
                    .and_then(|(build, picks)| build.listing(*picks.get(form), form))
                    .map(|(_, listing)| listing)
            };
            let neon = at(NEON_SET)?;
            let sve2 = at(SVE2_SET)?;
            Some(ArmPair {
                cycles: (neon.cycles, sve2.cycles),
                same_code: neon.raw == sve2.raw,
                neon_by_time: neon_by_time(function),
            })
        };
        ArmListings {
            delegate: feature_sets
                .iter()
                .find_map(|build| delegation(build.feature_set, StandsIn::Call)),
            plain: pair(Form::Aligned),
            multi: pair(Form::Multi),
        }
    }

    /// `ships` tells whether the run writes the listing of `form` at `feature_set`.
    /// A feature set that does not run another one's listing always writes its own.
    pub(super) fn ships(&self, feature_set: &FeatureSet, form: Form) -> bool {
        let Some(delegate) = delegation(feature_set, StandsIn::Call) else {
            return true;
        };
        let pair = match form {
            // The parts form holds the code of the plain form beside two moves per array.
            Form::Aligned | Form::Parts => self.plain,
            // The pointer form stands at the one feature set that has a masked
            // move, which is never an Arm feature set, so nothing stands in for it.
            Form::Pointer => return true,
            Form::Multi => self.multi,
        };
        pair.is_some_and(|pair| pair.ships(delegate))
    }

    /// `choices` returns the rows of `generated/selection.md` that name which
    /// listing of each pair the package ships. A form a feature set does not hold gets
    /// no row.
    pub(super) fn choices(&self, plain_symbol: &str, multi_symbol: &str) -> Vec<select::Choice> {
        let Some(delegate) = self.delegate else {
            return Vec::new();
        };
        let row = |function: &str, pair: ArmPair| select::Choice {
            function: function.to_string(),
            feature_set: delegate.pair_title,
            candidates: vec![
                (delegate.candidates[0].to_string(), pair.cycles.0),
                (delegate.candidates[1].to_string(), pair.cycles.1),
            ],
            times: None,
            kept: usize::from(pair.ships(delegate)),
        };
        let mut rows = Vec::new();
        if let Some(pair) = self.plain {
            rows.push(row(plain_symbol, pair));
        }
        if let Some(pair) = self.multi {
            rows.push(row(multi_symbol, pair));
        }
        rows
    }
}

/// The plain listing of the AVX-512 feature set, which may be the AVX2 listing of
/// the function (design decision D27). One 512-bit minimum or maximum reaches
/// one port of the modelled CPU, while a 256-bit one reaches two of them, so
/// for some shapes the narrower code is the cheaper one even though it does
/// twice the compare instructions for a value. The AVX-512 machine runs the
/// AVX2 listing as it runs any other: its capability token proves a superset
/// of the instructions.
pub(super) struct BorrowedListing<'a> {
    /// The substitution the AVX-512 feature set made with the AVX2 listing: the
    /// listing that stands in, the saving it must bring, and the words of the
    /// pair's row of `generated/selection.md`.
    pub(super) delegate: Delegate,
    /// The kept listing of the plain form at the AVX-512 feature set, which `plain`
    /// may stand in for.
    pub(super) own: &'a Listing,
    /// The kept listing of the plain form at the AVX2 feature set, beside the candidate
    /// network and the stage 1 it was lowered from.
    pub(super) plain: (&'a Built<'a>, &'a Listing),
    /// The kept listing of the multi form at the AVX2 feature set, or `None` for a
    /// function without that form. The multi form follows the plain form
    /// unmeasured: its loop is the same code either way, so the plain form's
    /// margin carries it.
    pub(super) multi: Option<(&'a Built<'a>, &'a Listing)>,
    /// Whether the two plain listings are the same code, which leaves the pair with
    /// no borrow and no row of `generated/selection.md`.
    pub(super) same_code: bool,
    /// Whether the AVX-512 feature set runs `plain` in place of `own`, which
    /// [`Delegate::stands_in`] decides.
    pub(super) borrowed: bool,
}

impl<'a> BorrowedListing<'a> {
    /// `of` compares the kept listings of the plain form at the two x86 feature sets
    /// of one function. It returns `None` when either feature set holds no plain
    /// form, or when `llvm-mca` left either cost unmeasured: a missing cost is no
    /// comparison, and the pair then gets neither a borrow nor a row.
    pub(super) fn of(feature_sets: &'a [FeatureSetBuild<'a>], kept_of: &[Choices]) -> Option<Self> {
        let at = |name: &str| {
            feature_sets
                .iter()
                .zip(kept_of)
                .find(|(build, _)| build.feature_set.name == name)
        };
        let (high, high_picks) = at(AVX512_SET)?;
        let delegate = delegation(high.feature_set, StandsIn::Rename)?;
        let (low, low_picks) = at(delegate.to)?;
        let (_, own) = high.listing(*high_picks.get(Form::Aligned), Form::Aligned)?;
        let plain = low.listing(*low_picks.get(Form::Aligned), Form::Aligned)?;
        let (own_cycles, plain_cycles) = (own.cycles?, plain.1.cycles?);
        let multi = if high.form(Form::Multi).is_empty() {
            None
        } else {
            low.listing(*low_picks.get(Form::Multi), Form::Multi)
        };
        let same_code = own.raw == plain.1.raw;
        Some(BorrowedListing {
            delegate,
            own,
            plain,
            multi,
            same_code,
            borrowed: delegate.stands_in(Some(own_cycles), Some(plain_cycles), same_code),
        })
    }
}

/// `fewer_trips_then_cycles` tells whether the listing of `trips` memory trips and
/// `cycles` modelled cycles is the better of two listings, beside the listing of
/// `other_trips` and `other_cycles` (design decision D5): fewer memory trips first,
/// and fewer modelled cycles where both listings make as many trips. The model of
/// `llvm-mca` underrates the cost of a trip, so the model does not rank listings that
/// differ in trips. Two listings of which the model measured neither, or only one,
/// cost the same to this rule, because no model ranked them.
pub(super) fn fewer_trips_then_cycles(
    trips: usize,
    cycles: Option<f64>,
    other_trips: usize,
    other_cycles: Option<f64>,
) -> bool {
    let cycles = match (cycles, other_cycles) {
        (Some(cost), Some(other_cost)) => cost.total_cmp(&other_cost),
        _ => std::cmp::Ordering::Equal,
    };
    trips.cmp(&other_trips).then(cycles) == std::cmp::Ordering::Less
}
