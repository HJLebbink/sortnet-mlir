//! The listing that each form of a function keeps at one CPU feature set: the winner of
//! a timing of `cargo xtask search` where the timing still matches the listings, else the
//! candidate that the ranking of [`crate::cost::rank`] puts first (design decision D22).

use super::*;

/// What the search file of the processor answers for one form of one function at one
/// CPU feature set (design decision D22).
#[derive(Clone)]
pub(crate) enum Timing {
    /// The file timed the listings of today. The row the file kept names the winning
    /// listing, and the ordering method of that listing.
    Timed(select::Timed),
    /// The file timed other listings of the same networks. `rows` holds the indexes of the rows of
    /// today that hold the timed network, as [`select::Timed::stale_winners`] returns the indexes.
    Stale(Vec<usize>),
    /// The file timed another number of candidates, or candidates of networks that
    /// today's candidates do not hold, so the rows of the file say nothing about the
    /// listings of today.
    Changed,
    /// The file holds no rows of the function, feature set and form.
    Nothing,
}

/// `timing_of` returns what the search file answers for `form`. A row whose fingerprint
/// still matches the listings of today names the winner ([`select::Timed::winner`]), and
/// a row whose listings have since changed names at least the network that came out
/// fast ([`select::Timed::stale_winners`]).
pub(crate) fn timing_of(
    timed: &select::TimedWinners,
    symbol: &str,
    build: &FeatureSetBuild<'_>,
    form: Form,
) -> Timing {
    let key = select::timing_key(symbol, build.feature_set.name, form.name());
    let Some(entry) = timed.get(&key) else {
        return Timing::Nothing;
    };
    let today = build.timed_rows(form);
    if today.is_empty() {
        return Timing::Nothing;
    }
    if entry
        .winner(&build.fingerprint(form), today.len())
        .is_some()
    {
        return Timing::Timed(entry.clone());
    }
    let words: Vec<&str> = today.iter().map(|row| row.network.as_str()).collect();
    match entry.stale_winners(&words) {
        rows if rows.is_empty() => Timing::Changed,
        rows => Timing::Stale(rows),
    }
}

/// `static_kept_among` returns the candidate and the listing of `form` that the one
/// ranking of [`crate::cost::rank`] keeps among the timed rows that `among` names. The
/// rows carry no timing, because the timing that named the network no longer describes
/// the listings the timing timed. The rows stand in the order of the candidates and then of
/// [`Method::ALL`], so a tie keeps the earlier candidate,
/// which is the one that leaves the route of the lowering to the measured limits of the
/// pass, and then the earlier ordering method, which is the plain one.
pub(crate) fn static_kept_among(
    build: &FeatureSetBuild<'_>,
    form: Form,
    among: &[usize],
) -> Option<Kept> {
    let rows = build.timed_rows(form);
    let costs: Vec<Cost> = among.iter().map(|&at| rows[at].cost).collect();
    let best = cost::pick(&costs)?;
    let row = &rows[among[best]];
    Some(Kept::of(build, form, row.candidate, row.method, row.align))
}

/// Where the candidate of a form comes from when no search file times the listings of
/// that form ([`pick_of`]).
pub(super) enum Fallback {
    /// The form ranks the candidates of the list of the form by the counts of the
    /// listings of the form, which is the one ranking of design decision D22.
    OwnForm,
    /// The form keeps the candidate `usize` of the aligned form and takes the listing that
    /// [`Built::kept`] finds cheapest among the ordering methods of the listing. The doc comment of
    /// [`follows_the_aligned_form`] names the design decision behind the tie.
    AlignedForm(usize),
}

/// `follows_the_aligned_form` tells whether a design decision ties `form` of `function`
/// to the candidate that the aligned form keeps.
///
/// The pointer form and the parts form of a drop-in sorter stay tied. The drop-in plan of
/// design decision D21 hands a slice to one listing of one size: at a feature set with a
/// masked move the masked listing of that size sorts the slice, and at the other feature
/// sets the parts form of that size sorts the front of the slice beside the array of the
/// last values, which the padded sort fills with the value that sorts last. The two
/// listings read the same values as the aligned listing of the same function, so the two
/// listings sort the same network as that aligned listing. The masked listing of a
/// straddling length still goes to the padded network where the padding pays, which is
/// the rule of [`masked_candidate`].
///
/// Every other form runs different code over the network and ranks the candidates of the list of
/// the form: the multi form of design decision D17 sorts the arrays inside a loop, and the pointer
/// form of a family below the drop-in sorters, such as the top-k family of design decision D24, is
/// a method of the token rather than a step of the drop-in plan.
pub(crate) fn follows_the_aligned_form(function: &catalog::Function, form: Form) -> bool {
    matches!(form, Form::Pointer | Form::Parts)
        && matches!(
            function.family(),
            catalog::Kind::Sort | catalog::Kind::KeyValue
        )
}

/// `fallback_of` returns where the candidate of `form` comes from with no timing of the
/// form. The tied forms follow `aligned`, which is the candidate that the aligned form
/// keeps; at the feature set with a masked move the padding rule of design decision D21
/// ([`masked_candidate`]) may still widen the pointer form to a register-filling network.
/// Every other form, the aligned form among the rest, ranks the candidates of the list of
/// the form.
pub(super) fn fallback_of(
    function: &catalog::Function,
    build: &FeatureSetBuild<'_>,
    form: Form,
    aligned: usize,
) -> Fallback {
    if form == Form::Aligned || !follows_the_aligned_form(function, form) {
        return Fallback::OwnForm;
    }
    let candidate = if form == Form::Pointer {
        masked_candidate(function, build, aligned, build.feature_set)
    } else {
        aligned
    };
    Fallback::AlignedForm(candidate)
}

/// `pick_of` returns the candidate and the listing that `form` keeps. The timing of the form
/// answers when the fingerprint of the timing still matches the listings, and then the row names
/// the ordering method too. A timing whose listings have since changed names only the network that
/// came out fast, and the listing of that network is the one the ranking of [`crate::cost::rank`]
/// finds cheapest among the rows of that network. A form whose listings no search file times takes
/// `fallback`: the tied forms follow the candidate of the aligned form, and every other form ranks
/// the candidates of the list of the form by the counts of the listings of the form, which is the
/// ranking of design decision D22.
pub(super) fn pick_of(
    build: &FeatureSetBuild<'_>,
    form: Form,
    timing: &Timing,
    fallback: Fallback,
) -> Kept {
    match timing {
        Timing::Timed(rows) => {
            let row = &rows.rows[rows.kept];
            return Kept::of(build, form, row.candidate, row.method, row.align);
        }
        Timing::Stale(rows) => {
            if let Some(kept) = static_kept_among(build, form, rows) {
                return kept;
            }
        }
        Timing::Changed | Timing::Nothing => {}
    }
    let candidates = build.form(form);
    match fallback {
        Fallback::OwnForm => build
            .static_kept_form(form)
            .expect("a form that is chosen has a candidate"),
        Fallback::AlignedForm(candidate) => {
            let candidate = candidate.min(candidates.len() - 1);
            Kept {
                candidate,
                listing: candidates[candidate].kept(),
                align: Align::WIDE,
            }
        }
    }
}

/// `row_name` returns the name that the tables of a run give the listing of `form` of
/// `function` at `feature_set`. Each form is a listing with a separate symbol, so the row of
/// the form names the listing a reader finds under `generated/asm/`. The aligned listing
/// carries the name of the function.
fn row_name(function: &catalog::Function, form: Form, feature_set: &'static FeatureSet) -> String {
    match form {
        Form::Aligned => function.name_at(feature_set),
        Form::Pointer | Form::Multi | Form::Parts => {
            catalog::ListingId::of_form(function, form, feature_set).symbol()
        }
    }
}

/// `choice_row` returns the row of `generated/selection.md` that names the candidates of
/// `form` of `function` at the feature set and the candidate the run keeps. `kept` is the
/// index of that candidate, which the row uses where no timing chose. A timing of today's
/// listings names each candidate by the network of the candidate and by the ordering
/// method of the listing the timing timed, hands the row the timed nanoseconds, and names
/// the kept entry by the place of the entry among the timed rows. A timing that no longer
/// matches the listings of today kept a network and not a listing, so the row falls back to
/// one entry per candidate, the listing of which the static rule of design decision D5
/// keeps.
pub(crate) fn choice_row(
    function: &catalog::Function,
    build: &FeatureSetBuild<'_>,
    form: Form,
    timing: &Timing,
    kept: usize,
) -> select::Choice {
    let (candidates, times, kept_row) = match timing {
        Timing::Timed(timed) => {
            let today = build.timed_rows(form);
            // The row of the file names the listing of the row, and the row of today holds the
            // counts of that listing, so the names of the listings match the two lists, not the
            // positions of the rows.
            let words = timed
                .rows
                .iter()
                .map(|row| {
                    let modelled = today
                        .iter()
                        .find(|modelled| {
                            modelled.candidate == row.candidate
                                && modelled.method == row.method
                                && modelled.align == row.align
                        })
                        .expect("a timed row names a listing of today");
                    (
                        format!("{}, {}", row.network, row.method.word()),
                        modelled.cost.cycles,
                    )
                })
                .collect();
            (
                words,
                Some(timed.rows.iter().map(|row| row.ns).collect()),
                timed.kept,
            )
        }
        Timing::Stale(_) | Timing::Changed | Timing::Nothing => {
            let of_form = build.form(form);
            let words = of_form
                .iter()
                .map(Built::words)
                .zip(of_form.iter().map(|built| built.kept_listing().cycles))
                .collect();
            (words, None, kept)
        }
    };
    select::Choice {
        function: row_name(function, form, build.feature_set),
        feature_set: build.feature_set.title,
        candidates,
        times,
        kept: kept_row,
    }
}

/// `emit` keeps one candidate and one ordering method of `function` at each feature set and makes
/// the generated files of the function (design decision D22). Each form keeps a winner: a form
/// whose timing still matches the listings of today keeps the winner of the timing, and a form
/// without a timing keeps the candidate that the ranking of [`crate::cost::rank`] puts first among
/// the candidates of that form, read by the counts of the listings of that form. The two exceptions
/// are the pointer form and the parts form of the drop-in sorters, which the drop-in plan of design
/// decision D21 ties to the network that the aligned form keeps; see [`follows_the_aligned_form`].
pub(crate) fn emit(
    function: &catalog::Function,
    feature_sets: &[FeatureSetBuild],
    timed: &select::TimedWinners,
) -> Lowered {
    let symbol = &function.symbol;
    let mut lowered = Lowered::default();
    // The kept listing of every form of every feature set, with the times of the timed rows of the
    // aligned form that chose the candidate. The choice between the two Arm listings reads the
    // listings of two feature sets at once, so both have to be chosen before either listing goes
    // out (design decision D23).
    let mut chosen: Vec<Choices> = Vec::with_capacity(feature_sets.len());
    let mut timings: Vec<PerForm<Timing>> = Vec::with_capacity(feature_sets.len());
    for build in feature_sets {
        let timing = PerForm::from_fn(|form| timing_of(timed, symbol, build, form));
        lowered.stale += Form::ALL
            .iter()
            .filter(|&&form| matches!(timing.get(form), Timing::Stale(_) | Timing::Changed))
            .count();
        // The aligned form decides which network the two tied forms follow, so the aligned
        // form is resolved first. A form without a listing keeps an entry that no step reads.
        let aligned = pick_of(
            build,
            Form::Aligned,
            timing.get(Form::Aligned),
            Fallback::OwnForm,
        );
        chosen.push(PerForm::from_fn(|form| {
            if form == Form::Aligned || build.form(form).is_empty() {
                return aligned;
            }
            let fallback = fallback_of(function, build, form, aligned.candidate);
            pick_of(build, form, timing.get(form), fallback)
        }));
        timings.push(timing);
    }
    let arm = ArmListings::of(function, feature_sets, &chosen);
    // Only a value sort lets the AVX-512 feature set run the AVX2 listing of the function (design
    // decision D27). The symbol of a top-k function of one feature set names the feature set, so a
    // listing of such a function stays the listing of the feature set the symbol names.
    //
    // The merge family reads two arrays and answers through a third, and D27 measured the
    // margin between the two listings of a value sort alone; the borrow stays closed there
    // until the model is read at a merge listing as well.
    let x86 = (function.family() == catalog::Kind::Sort)
        .then(|| BorrowedListing::of(feature_sets, &chosen))
        .flatten();
    for (build, (picks, timing)) in feature_sets.iter().zip(chosen.iter().zip(&timings)) {
        let feature_set = build.feature_set;
        let aligned = *picks.get(Form::Aligned);
        let networks = build.form(Form::Aligned);
        lowered
            .networks
            .push(networks[aligned.candidate].variant.spec());
        // The AVX-512 feature set sorts with the AVX2 listing when the model makes
        // that code the cheaper of the two (design decision D27).
        let borrowed = x86.as_ref().filter(|borrow| {
            borrow.borrowed && delegation(feature_set, StandsIn::Rename).is_some()
        });
        for form in Form::ALL {
            let pick = *picks.get(form);
            let Some(own) = build.listing(pick, form) else {
                continue;
            };
            // A form that keeps another candidate than the aligned form gets a row in the table,
            // because the table otherwise names one network per function and feature set while the
            // package holds two (design decision D22).
            let another = form == Form::Aligned || pick.candidate != aligned.candidate;
            if another && networks.len() > 1 && build.form(form).len() > 1 {
                let row = choice_row(function, build, form, timing.get(form), pick.candidate);
                lowered.choices.push(row);
            }
            let lent = borrowed.and_then(|borrow| match form {
                Form::Aligned => Some(borrow.plain),
                Form::Multi => borrow.multi,
                Form::Pointer | Form::Parts => None,
            });
            let (built, listing) = lent.unwrap_or(own);
            let id = catalog::ListingId::of_form(function, form, feature_set);
            let ships = arm.ships(feature_set, form);
            let name = row_name(function, form, feature_set);
            let (files, mut row) = form_files(&id, &name, built, listing, pick.align, ships);
            lowered.outputs.extend(files);
            if form == Form::Aligned {
                if borrowed.is_some() {
                    row = row.standing_in(StandsIn::Rename);
                }
                // The aligned listing of a plain sort is the listing whose trips the table of
                // memory trips records, both with the order of LLVM and with the order that the
                // search of the order pass found (design decision D5).
                let trips = built.trips_without_order();
                let row = crate::trips::row_of(&id, ships, trips, listing.trips);
                lowered.trips.extend(row);
            }
            // The multi listing sorts the arrays inside a loop, so the instruction counts
            // of one call say nothing about the listing: `generated/instruction-counts.md`
            // keeps no row for the form (design decision D17).
            if form != Form::Multi {
                lowered.counts.push(row);
            }
        }
    }
    let of_arm = arm.choices(symbol, &function.form_symbol(Form::Multi));
    lowered.choices.extend(of_arm);
    if let Some(borrow) = x86.filter(|borrow| !borrow.same_code) {
        // The row compares the two listings a function has across the x86 feature
        // sets and names the function by the symbol of the function, as the row of the
        // two Arm listings does: neither row names one listing.
        lowered.choices.push(borrow.delegate.choice(
            symbol,
            [borrow.own.cycles, borrow.plain.1.cycles],
            borrow.borrowed,
        ));
    }
    lowered
}
