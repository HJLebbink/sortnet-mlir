//! One cost of one candidate listing, and the one ranking every choice of the generator
//! reads (design decision D22).
//!
//! The generator picks a listing in five places: among the candidate networks of one
//! function at one CPU feature set
//! ([`crate::generation::FeatureSetBuild::static_choice`]), among the candidates of one
//! form of a function, which every form of a function that no design decision ties to
//! another form reads to pick the network of the listings of the form
//! ([`crate::generation::FeatureSetBuild::static_kept_form`]), among the ordering methods
//! of one network ([`crate::generation::Built::kept`]), among the timed rows of a form
//! whose listings changed since the timing
//! ([`crate::generation::static_kept_among`]), and among the timed rows a search run just
//! measured ([`crate::select::timed_choice`]). One rule serves the five places, so no two
//! of the places read one pair of listings differently. [`rank`] holds the rule, and each
//! of the five choices calls [`rank`].
//!
//! The keys follow one after the other. A timing decides first, and only where the faster
//! of the two listings holds the margin of [`MARGIN`] over the slower, because a smaller
//! gap is noise (design decision D9). The memory trips come next: `llvm-mca` underrates
//! the cost of a trip, so no modelled cycle outranks a trip (design decision D5). The
//! modelled cycles come behind the trips, then the instructions, then the plain select
//! masks, because a borrowed mask has to show a saving in the model. Where no key
//! separates two costs, the caller keeps the earlier one, which is the candidate that
//! leaves the route of design decision D5 to the measured limits of the pass and then the
//! plain ordering method.
//!
//! A key decides nothing where the run holds no number for the key. A feature set without
//! a model measures no cycles, and a form that no search file times holds no timing, so
//! both keys are inert there and the next key answers.

use std::cmp::Ordering;

/// The factor the faster of two timed listings has to hold over the slower before the
/// timing decides. Two runs of one row differ by 3% to 19% on an idle machine (design
/// decision D9), so a smaller gap is noise, and the counts of the two listings say which
/// listing the generator would have kept without any timing at all.
pub(crate) const MARGIN: f64 = 1.05;

/// The nanoseconds of one cycle at 4 GHz. The time of a sort that takes a few cycles moves
/// in steps of whole cycles from one run to the next, so a gap below one cycle is noise
/// even where the gap holds [`MARGIN`]. The two margins meet at 5 ns.
const CYCLE_NS: f64 = 0.25;

/// What one choice knows of one candidate listing. Every choice reads the same five numbers and
/// hands over the numbers the choice knows: the ordering methods of one network hold no timing, and
/// a listing of a feature set without a model holds no cycles.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Cost {
    /// The memory trips of the listing ([`crate::counts::trips]), which the model of
    /// `llvm-mca` underrates (design decision D5).
    pub(crate) trips: usize,
    /// The cycles one call costs in the model of the feature set, or `None` at a feature
    /// set that holds no model.
    pub(crate) cycles: Option<f64>,
    /// The instructions of the listing ([`crate::counts::instructions]).
    pub(crate) instructions: usize,
    /// Whether the candidate takes the bits no pair of the layer of the candidate decides
    /// from a select mask the candidate already wrote, which is the answer of the pass
    /// option `share-select-masks`.
    pub(crate) shares: bool,
    /// The time one call costs on the machine that timed the listing, or `None` where no
    /// search file timed the listing.
    pub(crate) time: Option<f64>,
}

/// `rank` orders two candidate listings by the one rule of design decision D22 that every
/// choice of the generator reads.
///
/// The timing of both decides first, and only where the slower listing costs at least
/// [`MARGIN`] times the faster and at least one processor cycle more. The counts decide the
/// two listings that the timing leaves alike, and the counts decide two listings of which
/// the search timed neither: fewer memory trips, then fewer modelled cycles, then fewer
/// instructions, then the plain select masks. Two costs that no key separates are equal,
/// which leaves the earlier cost to the caller.
pub(crate) fn rank(a: &Cost, b: &Cost) -> Ordering {
    if let Some(decisive) = decisive(a, b) {
        return decisive;
    }
    a.trips
        .cmp(&b.trips)
        .then_with(|| match (a.cycles, b.cycles) {
            // A listing that no model measured brings no price for the cycles of the
            // listing, so the model cannot separate the listing from any other listing.
            (Some(cost), Some(other_cost)) => cost.total_cmp(&other_cost),
            (None, None) | (Some(_), None) | (None, Some(_)) => Ordering::Equal,
        })
        .then_with(|| a.instructions.cmp(&b.instructions))
        .then_with(|| a.shares.cmp(&b.shares))
}

/// `pick` returns the index of the cost that [`rank`] puts before every other cost of
/// `costs`, and `None` for a list that holds no cost. A tie keeps the earlier index.
pub(crate) fn pick(costs: &[Cost]) -> Option<usize> {
    (0..costs.len()).min_by(|&a, &b| rank(&costs[a], &costs[b]))
}

/// `decisive` returns the order that the timings of two costs give the two costs, and
/// `None` where the timings leave the two alike: either cost holds no timing, or the
/// faster of the two costs holds less than the margin of [`MARGIN`] or less than
/// [`CYCLE_NS`] over the slower.
fn decisive(a: &Cost, b: &Cost) -> Option<Ordering> {
    let (a_ns, b_ns) = (a.time?, b.time?);
    let beats = |fast: f64, slow: f64| slow >= fast * MARGIN && slow >= fast + CYCLE_NS;
    if beats(a_ns, b_ns) {
        Some(Ordering::Less)
    } else if beats(b_ns, a_ns) {
        Some(Ordering::Greater)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `cost` returns the cost of the given numbers. `None` of `cycles` says that no model
    /// measured the listing, and `None` of `time` that no search file timed the listing.
    fn cost(
        trips: usize,
        cycles: Option<f64>,
        instructions: usize,
        shares: bool,
        time: Option<f64>,
    ) -> Cost {
        Cost {
            trips,
            cycles,
            instructions,
            shares,
            time,
        }
    }

    /// A cost that only the memory trips say something about.
    fn trips_only(trips: usize) -> Cost {
        cost(trips, None, 0, false, None)
    }

    /// A cost of a listing the model measured, in a form no search file times.
    fn modelled(trips: usize, cycles: f64, instructions: usize, shares: bool) -> Cost {
        cost(trips, Some(cycles), instructions, shares, None)
    }

    /// A cost of a listing the search timed, at a feature set the model holds none for.
    fn timed(trips: usize, ns: f64) -> Cost {
        cost(trips, None, 0, false, Some(ns))
    }

    /// The timing of two listings decides the two only where the faster holds the margin
    /// over the slower, because a smaller gap is noise (design decision D9).
    #[test]
    fn a_timing_decides_by_the_margin_it_holds() {
        assert_eq!(
            rank(&timed(0, 10.0), &timed(0, 12.0)),
            Ordering::Less,
            "the faster of the two holds 20%"
        );
        assert_eq!(
            rank(&timed(0, 12.0), &timed(0, 10.0)),
            Ordering::Greater,
            "the slower of the two reads the other way"
        );
        assert_eq!(
            rank(&timed(0, 10.0), &timed(0, 10.5)),
            Ordering::Less,
            "the faster of the two holds exactly the margin of 5%"
        );
        assert_eq!(
            rank(&timed(0, 10.0), &timed(0, 10.4)),
            Ordering::Equal,
            "4% is noise, so the timing says nothing of the two"
        );
    }

    /// Two sorts of a few cycles need a whole cycle between the times, because the time of
    /// one sort moves by a cycle from run to run.
    #[test]
    fn a_gap_below_one_cycle_decides_nothing() {
        assert_eq!(
            rank(&timed(0, 2.0), &timed(0, 2.2)),
            Ordering::Equal,
            "10% of 2 ns is less than one cycle"
        );
        assert_eq!(rank(&timed(0, 2.0), &timed(0, 2.25)), Ordering::Less);
    }

    /// A timing of one listing alone decides nothing, because the counts of an unmeasured
    /// listing still stand. A form that no search file timed is chosen by the counts.
    #[test]
    fn a_timing_of_one_listing_alone_leaves_the_counts_to_decide() {
        assert_eq!(
            rank(&timed(4, 3.0), &trips_only(2)),
            Ordering::Greater,
            "a timed listing of more trips loses to a listing nobody timed"
        );
        assert_eq!(
            rank(&trips_only(2), &timed(4, 3.0)),
            Ordering::Less,
            "the trips decide where one listing of the two holds a timing"
        );
    }

    /// The memory trips outrank the modelled cycles, because `llvm-mca` underrates the
    /// cost of a trip (design decision D5).
    #[test]
    fn the_trips_outrank_the_modelled_cycles() {
        assert_eq!(
            rank(&modelled(2, 500.0, 0, false), &modelled(4, 100.0, 0, false),),
            Ordering::Less,
            "five times the modelled cycles do not pay for two more trips"
        );
        assert_eq!(
            rank(&modelled(4, 100.0, 0, false), &modelled(2, 500.0, 0, false),),
            Ordering::Greater,
            "the listing the model measures cheaper reads the other way"
        );
    }

    /// At as many trips the modelled cycles outrank the instructions, because the model
    /// prices the work between the trips and the counts alone do not.
    #[test]
    fn the_modelled_cycles_outrank_the_instructions() {
        assert_eq!(
            rank(&modelled(3, 20.0, 1, false), &modelled(3, 21.0, 0, false),),
            Ordering::Less,
            "one cycle of the model outranks one instruction of the listing"
        );
    }

    /// A listing that no model measured brings no price for the cycles of the listing, so
    /// the model separates the listing from no other listing and the keys behind the
    /// cycles answer.
    #[test]
    fn an_unmeasured_listing_ties_with_every_listing_of_the_model() {
        assert_eq!(
            rank(&trips_only(3), &modelled(3, 21.0, 9, false)),
            Ordering::Less,
            "the instructions decide where the model priced one listing alone"
        );
        assert_eq!(
            rank(&trips_only(3), &modelled(3, 21.0, 0, true)),
            Ordering::Less,
            "the plain select masks decide where the model priced one listing alone"
        );
    }

    /// The instructions outrank the sharing answer, and the plain select masks win a tie of the
    /// counts, because a borrowed mask has to show a saving in the model.
    #[test]
    fn the_instructions_outrank_the_shared_select_masks() {
        assert_eq!(
            rank(&modelled(3, 9.0, 5, false), &modelled(3, 9.0, 4, true),),
            Ordering::Greater,
            "the shared mask saves an instruction, which weighs more than the plain mask"
        );
        assert_eq!(
            rank(&modelled(3, 9.0, 5, false), &modelled(3, 9.0, 5, true),),
            Ordering::Less,
            "the counts tie, so the plain masks stand"
        );
    }

    /// Two costs that no key separates are equal, which is what leaves the earlier of two
    /// listings to the caller.
    #[test]
    fn a_cost_no_key_separates_is_equal() {
        assert_eq!(
            rank(&trips_only(3), &trips_only(3)),
            Ordering::Equal,
            "as many trips and no other number"
        );
        assert_eq!(
            rank(
                &cost(3, Some(9.0), 5, true, Some(11.0)),
                &cost(3, Some(9.0), 5, true, Some(11.4)),
            ),
            Ordering::Equal,
            "the same cost in every key, and a timing inside the margin"
        );
    }

    /// `pick` keeps the earlier of two equal costs, which is the candidate that leaves the
    /// route of design decision D5 to the measured limits of the pass and then the plain
    /// ordering method.
    #[test]
    fn pick_keeps_the_earlier_of_two_equal_costs() {
        assert_eq!(
            pick(&[trips_only(4), trips_only(2), trips_only(2)]),
            Some(1)
        );
        assert_eq!(pick(&[]), None);
    }

    /// The case the model of design decision D22 used to decide alone: of the two answers
    /// of the sharing option of one top-k network, the model measured the plain listing
    /// 1.12 cycles cheaper, and the shared listing was cheaper by 42 memory trips. The
    /// trips decide now, so the shared listing stands.
    #[test]
    fn the_case_the_model_of_the_network_choice_used_to_decide() {
        let plain = modelled(124, 848.54, 6_900, false);
        let shared = modelled(82, 849.66, 6_900, true);
        assert_eq!(
            rank(&plain, &shared),
            Ordering::Greater,
            "1.12 modelled cycles no longer pay for 42 memory trips"
        );
    }

    /// The case the pair of trips and modelled cycles used to decide alone among the
    /// ordering methods of one network: two methods of as many trips and the same modelled
    /// cycles, one method shorter than the other by one instruction. The shorter method
    /// stands now, wherever the two stand in the order of the methods.
    #[test]
    fn the_case_the_trips_and_cycles_rule_used_to_decide() {
        let earlier = modelled(6, 40.0, 6, false);
        let later = modelled(6, 40.0, 5, false);
        assert_eq!(
            rank(&earlier, &later),
            Ordering::Greater,
            "the later method saves an instruction the trips and the model leave uncounted"
        );
    }

    /// The case the pair of trips and modelled cycles used to decide alone among the timed
    /// rows of a stale timing: two rows of one network of as many trips, the same modelled
    /// cycles and the same instructions, one row sharing select masks. The row with
    /// the plain masks stands now, wherever the two stand in the order of the rows.
    #[test]
    fn the_case_the_stale_timing_rule_used_to_decide() {
        let earlier = modelled(6, 40.0, 12, true);
        let later = modelled(6, 40.0, 12, false);
        assert_eq!(
            rank(&earlier, &later),
            Ordering::Greater,
            "the later row holds the plain masks the counts leave uncounted"
        );
    }

    /// The case the band of the fastest timed row used to decide alone: a listing that
    /// holds the margin over another listing keeps the faster listing whatever the counts
    /// of the faster listing are, and a listing inside the margin loses to the equally fast
    /// listing of the fewer trips.
    #[test]
    fn the_case_the_band_of_the_fastest_used_to_decide() {
        assert_eq!(
            rank(&timed(30, 10.0), &timed(10, 12.0)),
            Ordering::Less,
            "20% of the processor is no gap the counts cross"
        );
        assert_eq!(
            rank(&timed(30, 10.0), &timed(10, 9.6)),
            Ordering::Greater,
            "4% of the processor is noise, so the trips of the two decide"
        );
    }
}
