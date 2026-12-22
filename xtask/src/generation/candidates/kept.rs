//! The listing that each form of a function keeps at one CPU feature set: the winner of
//! a timing of `cargo xtask search` where the timing still matches the listings, else the
//! candidate that the ranking of [`crate::cost::rank`] puts first (design decision D22).

use super::*;

/// `kept_of_row` turns the row a search file keeps into the candidate and the listing
/// of it that the row names. A row of one form and a listing of another are two lists
/// that never meet: the row came from [`FeatureSetBuild::timed_rows`] of its own form.
fn kept_of_row(build: &FeatureSetBuild<'_>, form: Form, row: &select::TimedRow) -> Kept {
    let built = &build.form(form)[row.candidate];
    Kept {
        candidate: row.candidate,
        listing: built.listing_of(row.method),
        align: row.align,
    }
}

/// What the search file of the processor answers for one form of one function at one
/// CPU feature set (design decision D22).
#[derive(Clone)]
pub(crate) enum Timing {
    /// The file timed the listings of today. The row it kept names the winning listing,
    /// and the ordering method of that listing.
    Timed(select::Timed),
    /// The file timed other listings of the same networks. `rows` holds the indexes of
    /// the rows of today that hold the timed network, as
    /// [`select::Timed::stale_winners`] returns them.
    Stale(Vec<usize>),
    /// The file timed another number of candidates, or candidates of networks that
    /// today's candidates do not hold, so its rows say nothing about these listings.
    Changed,
    /// The file holds no rows of this function, feature set and form.
    Nothing,
}

/// `timing_of` returns what the search file answers for `form`. A row whose fingerprint
/// still matches the listings of today names its winner ([`select::Timed::winner`]), and
/// a row whose listings have since changed names at least the network that came out
/// fast ([`select::Timed::stale_winners`]).
pub(crate) fn timing_of(
    timed: &select::TimedWinners,
    symbol: &str,
    build: &FeatureSetBuild<'_>,
    form: Form,
) -> Timing {
    let Some(entry) = timed.get(&(
        symbol.to_string(),
        build.feature_set.name.to_string(),
        form.name().to_string(),
    )) else {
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
/// rows carry no timing, because the timing that named this network no longer describes
/// the listings it timed. The rows stand in the order of the candidates and then of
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
    let candidate = &build.form(form)[row.candidate];
    Some(Kept {
        candidate: row.candidate,
        listing: candidate.listing_of(row.method),
        align: row.align,
    })
}

/// Where the candidate of a form comes from when no search file times the listings of
/// that form ([`pick_of`]).
pub(super) enum Fallback {
    /// The form ranks the candidates of its own list by the counts of its own listings,
    /// which is the one ranking of design decision D22.
    OwnForm,
    /// The form keeps the candidate `usize` of the aligned form and takes the listing of
    /// it that [`Built::kept`] finds cheapest among the ordering methods of that listing.
    /// A design decision that writes the tie names it in the doc comment of
    /// [`follows_the_aligned_form`].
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
/// Every other form runs code of its own over the network and ranks the candidates of its
/// own list: the multi form of design decision D17 sorts its arrays inside a loop, and the
/// pointer form of a family below the drop-in sorters, such as the top-k family of design
/// decision D24, is a method of the token rather than a step of the drop-in plan.
pub(crate) fn follows_the_aligned_form(function: &catalog::Function, form: Form) -> bool {
    matches!(form, Form::Pointer | Form::Parts)
        && matches!(
            function.family(),
            catalog::Kind::Sort | catalog::Kind::KeyValue
        )
}

/// `fallback_of` returns where the candidate of `form` comes from with no timing of its
/// own. The tied forms follow `aligned`, which is the candidate that the aligned form
/// keeps; at the feature set with a masked move the padding rule of design decision D21
/// ([`masked_candidate`]) may still widen the pointer form to a register-filling network.
/// Every other form, the aligned form among them, ranks the candidates of its own list.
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

/// `pick_of` returns the candidate and the listing that `form` keeps. The timing of the
/// form answers when its fingerprint still matches the listings, and then the row names
/// the ordering method too. A timing whose listings have since changed names only the
/// network that came out fast, and the listing of that network is the one the ranking of
/// [`crate::cost::rank`] finds cheapest among the rows of that network. A form with no
/// timing of its own takes `fallback`: the tied forms follow the candidate of the aligned
/// form, and every other form ranks the candidates of its own list by the counts of its
/// own listings, which is the ranking of design decision D22.
pub(super) fn pick_of(
    build: &FeatureSetBuild<'_>,
    form: Form,
    timing: &Timing,
    fallback: Fallback,
) -> Kept {
    match timing {
        Timing::Timed(rows) => return kept_of_row(build, form, &rows.rows[rows.kept]),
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

/// `choice_row` returns the row of `generated/selection.md` that names the candidates of
/// `form` of `function` at the feature set and the candidate the run keeps. `kept` is the
/// index of that candidate, which the row uses where no timing chose. A timing of today's
/// listings names each candidate by its network and by the ordering method of the listing
/// it timed, hands the row the timed nanoseconds, and names the kept entry by its place
/// among the timed rows. A timing that no longer matches its listings kept a network and
/// not a listing, so the row falls back to one entry per candidate, the listing of which
/// the static rule of design decision D5 keeps.
pub(crate) fn choice_row(
    function: &catalog::Function,
    build: &FeatureSetBuild<'_>,
    feature_set: &'static FeatureSet,
    form: Form,
    timing: &Timing,
    kept: usize,
) -> select::Choice {
    // A form is a listing of its own with a symbol of its own, so its row names the
    // listing a reader finds under `generated/asm/`. The aligned listing carries the name
    // of the function alone.
    let named = match form {
        Form::Aligned => function.name_at(feature_set),
        Form::Pointer | Form::Multi | Form::Parts => {
            catalog::ListingId::of_form(function, form, feature_set).symbol()
        }
    };
    let (candidates, times, kept_row) = match timing {
        Timing::Timed(timed) => {
            let today = build.timed_rows(form);
            // The row of the file names its listing, and the row of today holds the counts
            // of that listing, so the two lists are read by the listing they name and not
            // by their position.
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
        function: named,
        feature_set: feature_set.title,
        candidates,
        times,
        kept: kept_row,
    }
}

/// `emit` keeps one candidate and one ordering method of `function` at each feature
/// set and makes its generated files (design decision D22). Each form keeps a winner of
/// its own: a form whose timing still matches its listings keeps that timing's winner,
/// and a form without a timing of its own keeps the candidate that the ranking of
/// [`crate::cost::rank`] puts first among the candidates of that form, read by the counts
/// of the listings of that form. The two exceptions are the pointer form and the parts
/// form of the drop-in sorters, which the drop-in plan of design decision D21 ties to the
/// network that the aligned form keeps; see [`follows_the_aligned_form`].
pub(crate) fn emit(
    function: &catalog::Function,
    feature_sets: &[FeatureSetBuild],
    timed: &select::TimedWinners,
) -> Lowered {
    let symbol = &function.symbol;
    let mut outputs = Vec::new();
    let mut counts = Vec::new();
    let mut trip_rows = Vec::new();
    let mut choices = Vec::new();
    let mut networks = Vec::new();
    let mut stale = 0;
    // The kept listing of every form of every feature set, with the times of the timed
    // rows of the aligned form that chose it. The choice between the two Arm listings
    // reads the listings of two feature sets at once, so it needs both before either of
    // them goes out (design decision D23).
    let mut chosen: Vec<Choices> = Vec::with_capacity(feature_sets.len());
    let mut timings: Vec<PerForm<Timing>> = Vec::with_capacity(feature_sets.len());
    for build in feature_sets {
        let timing = PerForm::from_fn(|form| timing_of(timed, symbol, build, form));
        stale += Form::ALL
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
    // Only a value sort lets the AVX-512 feature set run the AVX2 listing of the
    // function (design decision D27). The families below it name a CPU feature set in
    // their symbol, so a listing of one of them stays the listing of the feature set
    // the symbol names.
    let x86 = match function.family() {
        catalog::Kind::Sort => BorrowedListing::of(feature_sets, &chosen),
        // The merge family reads two arrays and answers through a third, and D27
        // measured its margin between the two listings of a value sort alone; the
        // borrow stays closed here until the model is read at a merge listing as
        // well.
        catalog::Kind::Merge
        | catalog::Kind::TopK
        | catalog::Kind::KeyValue
        | catalog::Kind::StableKeyValue
        | catalog::Kind::TopKKeyValue
        | catalog::Kind::GpuSort => None,
    };
    for (build, (picks, timing)) in feature_sets.iter().zip(chosen.iter().zip(&timings)) {
        let feature_set = build.feature_set;
        let aligned = *picks.get(Form::Aligned);
        let kept = &build.form(Form::Aligned)[aligned.candidate];
        networks.push(kept.variant.spec());
        if build.built.len() > 1 {
            choices.push(choice_row(
                function,
                build,
                feature_set,
                Form::Aligned,
                timing.get(Form::Aligned),
                aligned.candidate,
            ));
            // A form that keeps another candidate than the aligned form gets a row of its
            // own, because the table otherwise names one network per function and feature
            // set while the package holds two (design decision D22).
            for form in [Form::Pointer, Form::Multi, Form::Parts] {
                let of_form = picks.get(form);
                if of_form.candidate != aligned.candidate && build.form(form).len() > 1 {
                    choices.push(choice_row(
                        function,
                        build,
                        feature_set,
                        form,
                        timing.get(form),
                        of_form.candidate,
                    ));
                }
            }
        }
        // The AVX-512 feature set sorts with the AVX2 listing when the model makes
        // that code the cheaper of the two (design decision D27).
        let borrowed = x86.as_ref().filter(|borrow| {
            borrow.borrowed && delegation(feature_set, StandsIn::Rename).is_some()
        });
        let aligned_id = catalog::ListingId::of_form(function, Form::Aligned, feature_set);
        let (own_built, own_listing) = build
            .listing(aligned, Form::Aligned)
            .expect("every function has the aligned form");
        // The listing that the feature set runs, which is the AVX2 listing of the
        // function at the AVX-512 feature set when the model makes that code the cheaper
        // of the two (design decision D27).
        let (shipped, shipped_listing) =
            borrowed.map_or((own_built, own_listing), |borrow| borrow.plain);
        let ships = arm.ships(feature_set, Form::Aligned);
        let (files, row) = form_files(
            &aligned_id,
            &function.name_at(feature_set),
            shipped,
            shipped_listing,
            aligned.align,
            ships,
        );
        outputs.extend(files);
        counts.push(match borrowed {
            Some(_) => row.standing_in(StandsIn::Rename),
            None => row,
        });
        // The aligned listing of a plain sort is the listing whose trips the table of
        // memory trips records, both with the order of LLVM and with the order that the
        // search of the order pass found (design decision D5).
        if let Some(trip) = crate::trips::row_of(
            &aligned_id,
            ships,
            shipped.trips_without_order(),
            shipped_listing.trips,
        ) {
            trip_rows.push(trip);
        }
        for form in [Form::Pointer, Form::Multi, Form::Parts] {
            let pick = *picks.get(form);
            let Some(own) = build.listing(pick, form) else {
                continue;
            };
            let (built, listing) = borrowed
                .filter(|_| form == Form::Multi)
                .and_then(|borrow| borrow.multi)
                .unwrap_or(own);
            let id = catalog::ListingId::of_form(function, form, feature_set);
            let ships = arm.ships(feature_set, form);
            let (files, row) = form_files(&id, &id.symbol(), built, listing, pick.align, ships);
            outputs.extend(files);
            // The multi listing sorts its arrays inside a loop, so the instruction counts
            // of one call say nothing about it: `generated/instruction-counts.md` keeps no
            // row for the form (design decision D17).
            if form != Form::Multi {
                counts.push(row);
            }
        }
    }
    choices.extend(arm.choices(symbol, &function.multi_symbol()));
    if let Some(borrow) = x86.filter(|borrow| !borrow.same_code) {
        // The row compares the two listings a function has across the x86 feature
        // sets and names the function by its symbol, as the row of the two Arm
        // listings does: neither names one listing.
        choices.push(select::Choice {
            function: symbol.clone(),
            feature_set: borrow.delegate.pair_title,
            candidates: vec![
                (borrow.delegate.candidates[0].to_string(), borrow.own.cycles),
                (
                    borrow.delegate.candidates[1].to_string(),
                    borrow.plain.1.cycles,
                ),
            ],
            times: None,
            kept: usize::from(borrow.borrowed),
        });
    }
    Lowered {
        outputs,
        written: Vec::new(),
        counts,
        trips: trip_rows,
        networks,
        choices,
        stale,
    }
}
