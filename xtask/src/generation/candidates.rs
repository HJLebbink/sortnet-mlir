//! The candidates a function offers at one CPU feature set, and the choice among
//! them.
//!
//! A candidate is one network of the function beside the two answers the network gives
//! the pass: whether a layer may take the bits no pair of its layer decides from a
//! select mask the run already writes, and which route the array takes through the
//! pass (design decision D5). The run lowers the candidates a comparison needs and
//! keeps one of them for every form of the function (design decision D22).
//!
//! One ranking decides every choice (design decision D22, [`crate::cost::rank`]): the
//! fewest memory trips, then the cheapest modelled listing, then the fewer
//! instructions, then the plain select masks, then the earlier candidate. A timing of
//! a search run of [`crate::select`] answers before the ranking wherever the listings
//! it timed are still today's listings, and a form that no design decision ties to
//! another form ranks the candidates of its own list by the counts of its own
//! listings.

use std::sync::Arc;

use crate::catalog::Form;
use crate::cost::{self, Cost};
use crate::listing::Align;
use crate::{catalog, select};
// The counts of a fake listing are read only by the test constructor of [`Built`].
#[cfg(test)]
use crate::counts;

use crate::generation::{
    Delegate, FeatureSet, Lowered, PassOutput, StandsIn, delegation, form_files,
};

/// The listing that each form of a function keeps.
mod kept;

/// The listing of another CPU feature set that stands in for the own listing of a feature
/// set.
mod standing_in;

pub(crate) use crate::generation::candidates::kept::*;
pub(crate) use crate::generation::candidates::standing_in::*;

/// The two choices among candidate networks that compare the listings of two feature
/// sets, each with the pair of feature sets it needs.
const CHOICES_ACROSS_FEATURE_SETS: [(&str, &str, &str); 2] = [
    (
        AVX2_SET,
        AVX512_SET,
        "the AVX2 listing at the AVX-512 feature set (design decision D27)",
    ),
    (
        NEON_SET,
        SVE2_SET,
        "the two Arm listings that share one file (design decision D23)",
    ),
];

/// `warn_unmade_choices` warns about a choice between two listings that the run
/// cannot make, because [`CHOICES_ACROSS_FEATURE_SETS`] names two feature sets and
/// `only` leaves one of them out. The run still writes the listings of the feature
/// sets it lowers, and the generated files keep the answer of the last full run. A
/// warning, so it goes to standard error and survives `--quiet`: the reader may
/// otherwise take a partial run for a full one.
pub(crate) fn warn_unmade_choices(only: &[&'static FeatureSet]) {
    if only.is_empty() {
        return;
    }
    let holds = |name: &str| only.iter().any(|feature_set| feature_set.name == name);
    let unanswered: Vec<&str> = CHOICES_ACROSS_FEATURE_SETS
        .iter()
        .filter(|(first, second, _)| {
            (holds(first) || holds(second)) && !(holds(first) && holds(second))
        })
        .map(|(_, _, decision)| *decision)
        .collect();
    if unanswered.is_empty() {
        return;
    }
    anstream::eprintln!(
        "warning: this run makes no choice between {}, because it lowers one feature set \
         of each pair. The generated files keep the answer of the last full run. Run \
         cargo xtask gen without --feature-set to make {} again.",
        unanswered.join(" and "),
        if unanswered.len() == 1 { "it" } else { "them" },
    );
}

/// The answer a run gives to the `lowering` option of the pipeline when it
/// lowers the route the measured limits of the pass did not take, beside the listing
/// that keeps their answer. [`another_lowering_pays`] names the answer where a limit
/// decides the route on its own, and [`pipeline_flags`] puts it on the run. A run
/// that leaves the option out lowers with the limits, which is the answer every
/// listing of a run keeps.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum ForcedLowering {
    /// Split the array into registers with the tracked rules of design decision D5,
    /// where the limits keep the array as one vector.
    Tracked,
    /// Lower the array as one vector, where the limits hand it to the tracked rules.
    Whole,
}

impl ForcedLowering {
    /// `flag` returns the option with the value of this answer, which is the text
    /// [`pipeline_flags`] joins to the run of the pipeline.
    pub(crate) fn flag(self) -> &'static str {
        match self {
            ForcedLowering::Tracked => "lowering=tracked",
            ForcedLowering::Whole => "lowering=whole",
        }
    }

    /// `words` names the route in the candidate list of
    /// [`FeatureSetBuild::networks`].
    fn words(self) -> &'static str {
        match self {
            ForcedLowering::Tracked => "the tracked rules of design decision D5",
            ForcedLowering::Whole => "the whole-vector lowering of design decision D5",
        }
    }
}

/// One candidate the run lowers at one CPU feature set: a candidate network of
/// the function beside the answer it gives to [`SHARE_SELECT_MASKS`] and the answer
/// it gives to the `lowering` option of the pass. A feature set whose
/// [`FeatureSet::shares_masks`] says false lowers the plain answer alone; one
/// with a model lowers both, so that the choice of design decision D22 reads the
/// two listings of the network. The forced answer of the lowering option stands only
/// at the listings where one measured limit of the pass decides the route on its own,
/// which [`another_lowering_pays`] tells.
#[derive(Clone, Copy)]
pub(crate) struct Candidate<'a> {
    pub(crate) variant: &'a catalog::Variant,
    pub(crate) shares: bool,
    pub(crate) forcing: Option<ForcedLowering>,
}

/// The Arm feature set that every 64-bit Arm CPU runs, and whose listing the package
/// always ships (design decision D23).
pub(crate) const NEON_SET: &str = "neon";

/// The Arm feature set that only a CPU with SVE2 runs, and whose listing the package
/// ships only where it beats the NEON listing (design decision D23).
pub(crate) const SVE2_SET: &str = "sve2";

/// The `FeatureSet::title` of a row of `generated/selection.md` that chooses between
/// the two Arm listings of one form of a function.
pub(crate) const ARM_SETS_TITLE: &str = "NEON and SVE2";

/// The x86 feature set of 256-bit registers, named by its [`FeatureSet::name`]. Its
/// listing may stand at the AVX-512 feature set, where the model makes it the faster
/// of the two (design decision D27).
pub(crate) const AVX2_SET: &str = "avx2";

/// The AVX-512 feature set, named by its [`FeatureSet::name`]. The choice of design
/// decision D27 weighs its listing against that of [`AVX2_SET`], and a listing the
/// model makes the cheaper of the two stands at this feature set.
pub(crate) const AVX512_SET: &str = "avx512";

/// The `FeatureSet::title` of a row of `generated/selection.md` that chooses which
/// of the two x86 listings stands at the AVX-512 feature set.
pub(crate) const X86_SETS_TITLE: &str = "AVX-512 and AVX2";

/// How the operations of a listing reach their order in the machine code: which
/// ordering answer of [`PIPELINE`] produced them and whether `llc` may order them
/// again (design decision D5). One candidate network gives one listing per method, and
/// [`cargo xtask search`](crate::search) times each of them (design decision D22).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Method {
    /// The code of the `machine` ordering of [`PIPELINE`], under the machine scheduler
    /// of `llc`. No pass of the dialect orders the operations here.
    Plain,
    /// The code of the `trips` ordering of [`PIPELINE`], under the machine scheduler.
    Ordered,
    /// The code of the `trips` ordering, with the machine scheduler off ([`KEEP_ORDER`]),
    /// which pins the order the pass chose.
    Pinned,
    /// The code of the `overlap` ordering of [`PIPELINE`], under the machine scheduler.
    /// The ordering lets two independent chains of compares take turns while the registers
    /// hold a value, which breaks a tie of the memory trips by the wait for a result.
    Overlap,
}

impl Method {
    /// Every method a run lowers, in the order a search file lists the listings of one
    /// candidate network. The order is part of the fingerprint of the candidates, so it
    /// stays fixed for a given search file.
    pub(crate) const ALL: [Method; 4] = [
        Method::Plain,
        Method::Ordered,
        Method::Pinned,
        Method::Overlap,
    ];

    /// `word` is the name of the method in the `method` column of a search file.
    pub(crate) fn word(self) -> &'static str {
        match self {
            Method::Plain => "plain",
            Method::Ordered => "ordered",
            Method::Pinned => "pinned",
            Method::Overlap => "overlap",
        }
    }

    /// `from_word` returns the method that `word` names, for a search file that is read
    /// back. An unknown word is an error at the edge of the run (rule 2).
    pub(crate) fn from_word(word: &str) -> Result<Self, String> {
        Method::ALL
            .into_iter()
            .find(|method| method.word() == word)
            .ok_or_else(|| format!("no ordering method is named {word}"))
    }
}

/// `timed_row_order` returns the place of the row of the ordering method `method` and
/// the ask `align` within the rows that [`FeatureSetBuild::timed_rows`] gives one
/// candidate network: the methods in the order of [`Method::ALL`], each method with the
/// asks of [`Align::ALL`]. The rows of one candidate network of a search file follow one
/// another in this order, so a file that lists them otherwise says nothing about the
/// listings of today.
pub(crate) fn timed_row_order(method: Method, align: Align) -> usize {
    let of_method = Method::ALL
        .iter()
        .position(|named| *named == method)
        .expect("every ordering method stands in Method::ALL");
    let of_align = Align::ALL
        .iter()
        .position(|named| *named == align)
        .expect("every ask stands in Align::ALL");
    of_method * Align::ALL.len() + of_align
}

/// One listing of one candidate network at one CPU feature set: the code that one
/// [`Method`] gave, with what the model and the counts say about it.
#[derive(Clone)]
pub(crate) struct Listing {
    /// The ordering method that wrote `raw`.
    pub(crate) method: Method,
    /// The LLVM dialect and the LLVM IR of the listing.
    pub(crate) code: Arc<PassOutput>,
    /// The listing as `llc` writes it, before `listing::clean_for`.
    pub(crate) raw: String,
    /// The cycles one call costs in the `llvm-mca` model, or `None` at a
    /// feature set without a model.
    pub(crate) cycles: Option<f64>,
    /// The memory trips of the listing ([`counts::trips`]), which the choice among the
    /// listings reads first (design decision D5). The trips of the plain method are the
    /// trips of the candidate that the order pass left alone, which the section of
    /// `README.md` shows beside the trips of the kept listing ([`Built::trips_without_order`]).
    pub(crate) trips: usize,
    /// The instructions of the listing, which the choice among the listings reads
    /// where two of them cost the same number of modelled cycles.
    pub(crate) instructions: usize,
}

/// One candidate network of a function at one CPU feature set, lowered to one listing
/// per [`Method`]. Two methods that give the very same code share one entry, so
/// `listings` holds the code the run has, each named by the earliest method that wrote
/// it, in the order of [`Method::ALL`].
pub(crate) struct Built<'a> {
    pub(crate) variant: &'a catalog::Variant,
    /// The name the function in these listings carries, which is the name `llc` wrote
    /// into `raw` and the name [`listing::clean_for`] renames. A listing borrowed
    /// from another feature set (design decision D27) carries the name of that one, so
    /// the name cannot be rebuilt from the destination.
    pub(crate) name: String,
    pub(crate) stage1: String,
    /// The listings of the candidate, one per distinct code that a method of
    /// [`Method::ALL`] gave.
    pub(crate) listings: Vec<Listing>,
    /// Whether the run took the bits no pair of a layer decides from a select mask it
    /// already wrote, which is the one thing [`SHARE_SELECT_MASKS`] answers.
    pub(crate) shares: bool,
    /// The route the run forced on the array, or `None` for the listing of the run
    /// that left the route to the measured limits of the pass. The listing that left
    /// the route to the limits is the one a listing stays when the model cannot tell
    /// the two of a pair apart.
    pub(crate) forcing: Option<ForcedLowering>,
}

impl Built<'_> {
    /// `cost` returns what [`crate::cost::rank`] reads of the listing of `index`: the
    /// counts of that listing, the sharing answer of this candidate, and no timing. The
    /// ordering methods of one network are chosen before any machine times them, and the
    /// rows that a search run times carry their own timing
    /// ([`FeatureSetBuild::timed_rows`]).
    fn cost(&self, index: usize) -> Cost {
        let listing = &self.listings[index];
        Cost {
            trips: listing.trips,
            cycles: listing.cycles,
            instructions: listing.instructions,
            shares: self.shares,
            time: None,
        }
    }

    /// `kept` returns the index in [`Built::listings`] of the listing that the one ranking
    /// of [`crate::cost::rank`] keeps of the ordering methods of this network. An earlier
    /// method wins a tie, so the run keeps the code of the plain candidate where nothing
    /// tells the listings apart.
    pub(crate) fn kept(&self) -> usize {
        (0..self.listings.len())
            .min_by(|&a, &b| cost::rank(&self.cost(a), &self.cost(b)))
            .unwrap_or(0)
    }

    /// `listing` returns the listing of `index`, the answer of [`Built::kept`] or of a
    /// timed winner, and of the plain listing when the list holds one listing.
    pub(crate) fn listing(&self, index: usize) -> &Listing {
        &self.listings[index.min(self.listings.len() - 1)]
    }

    /// `listing_of` returns the index of the listing that the method `method` wrote,
    /// which is the listing a timed winner names.
    pub(crate) fn listing_of(&self, method: Method) -> usize {
        self.listings
            .iter()
            .position(|listing| listing.method == method)
            .unwrap_or(0)
    }

    /// `kept_listing` returns the listing that [`Built::kept`] keeps.
    pub(crate) fn kept_listing(&self) -> &Listing {
        self.listing(self.kept())
    }

    /// `kept_cost` returns the cost of the listing that [`Built::kept`] keeps, which is
    /// what the choice among the candidate networks of one feature set reads.
    pub(crate) fn kept_cost(&self) -> Cost {
        self.cost(self.kept())
    }

    /// `trips_without_order` returns the memory trips of the listing of the plain
    /// method, which is the listing the order pass of design decision D5 left alone. The
    /// plain method stands first in [`Method::ALL`], so the kept listing never makes
    /// more trips than this count, and the section of `README.md` shows the two counts
    /// beside each other.
    pub(crate) fn trips_without_order(&self) -> usize {
        self.listings
            .first()
            .expect("every candidate has the listing of the plain method")
            .trips
    }

    /// `words` returns the candidate in words: its network, the sharing of
    /// [`SHARE_SELECT_MASKS`] that set it apart, and the route of design decision D5
    /// that set it apart. A timed search row names its candidate by these words and by
    /// its index.
    fn words(&self) -> String {
        let words = self.variant.describe();
        let words = if self.shares {
            format!("{words}, {}", select::SHARED_MASKS)
        } else {
            words
        };
        match self.forcing {
            Some(forcing) => format!("{words}, with {}", forcing.words()),
            None => words,
        }
    }

    /// `same_code` tells whether the two candidates kept the text `llc` wrote for one
    /// of them. The model measures such a pair as one cost, so a choice between the
    /// two is a choice that did not happen.
    pub(crate) fn same_code(&self, other: &Built) -> bool {
        self.kept_listing().raw == other.kept_listing().raw
    }

    /// `covered_by` tells whether every listing of this candidate is code that `other`
    /// also wrote. A candidate that asks a question the run already asked of its plain
    /// candidate and gets no code of its own anywhere adds nothing to the search.
    pub(crate) fn covered_by(&self, other: &Built) -> bool {
        self.listings
            .iter()
            .all(|listing| other.listings.iter().any(|other| other.raw == listing.raw))
    }
}

#[cfg(test)]
impl<'a> Built<'a> {
    /// `fake` returns a listing of `variant` whose `llc` text is `raw`, for tests: it
    /// holds the instructions and the memory trips of `raw`, the cycles `cycles`, the
    /// answer `shares`, the forced route `forcing`, and no text of the stages before
    /// `llc`.
    pub(crate) fn fake(
        variant: &'a catalog::Variant,
        raw: &str,
        cycles: Option<f64>,
        shares: bool,
        forcing: Option<ForcedLowering>,
    ) -> Self {
        Built {
            variant,
            name: String::new(),
            stage1: String::new(),
            listings: vec![Listing {
                method: Method::Plain,
                code: Arc::default(),
                raw: raw.to_string(),
                cycles,
                trips: counts::trips(raw),
                instructions: counts::instructions(raw),
            }],
            shares,
            forcing,
        }
    }

    /// `with_trips` returns this candidate with every listing of it set to `trips`
    /// memory trips, for a test that asks the rule of design decision D5 a question the
    /// code of `raw` cannot answer.
    pub(crate) fn with_trips(mut self, trips: usize) -> Self {
        for listing in &mut self.listings {
            listing.trips = trips;
        }
        self
    }
}

/// The candidate, the listing and the alignment that a run keeps of one form of a
/// function at one CPU feature set (design decision D22).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Kept {
    /// The index of the candidate network in the list of candidates of the feature set.
    pub(crate) candidate: usize,
    /// The index in [`Built::listings`] of the listing that the ordering method of that
    /// name wrote.
    pub(crate) listing: usize,
    /// The start that the generated listing is asked to stand at. A timing of the three
    /// asks of [`Align::ALL`] names the start of a kept listing, and
    /// [`Align::WIDE`] stands where no timing names one.
    pub(crate) align: Align,
}

impl Kept {
    /// `of` returns the listing of `form` that the ordering method `method` wrote for the
    /// network `candidate`, asked to stand at `align`. A timed row and a ranked row name a
    /// listing by the network, the method and the start.
    pub(crate) fn of(
        build: &FeatureSetBuild<'_>,
        form: Form,
        candidate: usize,
        method: Method,
        align: Align,
    ) -> Kept {
        Kept {
            candidate,
            listing: build.form(form)[candidate].listing_of(method),
            align,
        }
    }
}

/// `PerForm` holds one value for every [`Form`] of a function.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PerForm<T>([T; Form::ALL.len()]);

impl<T> PerForm<T> {
    /// `from_fn` returns the value that `value` gives for each form.
    pub(crate) fn from_fn(value: impl FnMut(Form) -> T) -> PerForm<T> {
        PerForm(Form::ALL.map(value))
    }

    /// `place` returns the place of `form` in [`Form::ALL`].
    fn place(form: Form) -> usize {
        let at = Form::ALL.iter().position(|&each| each == form);
        at.expect("every form stands in Form::ALL")
    }

    /// `get` returns the value of `form`.
    pub(crate) fn get(&self, form: Form) -> &T {
        &self.0[Self::place(form)]
    }

    /// `get_mut` is [`PerForm::get`] of a value to change.
    pub(crate) fn get_mut(&mut self, form: Form) -> &mut T {
        &mut self.0[Self::place(form)]
    }
}

/// The kept listing of every form of one function at one CPU feature set. Each form
/// keeps a winner of its own, because the search times each form separately
/// (design decision D22).
pub(crate) type Choices = PerForm<Kept>;

/// The lowered candidates of one function at one CPU feature set.
pub(crate) struct FeatureSetBuild<'a> {
    pub(crate) feature_set: &'static FeatureSet,
    /// The candidates of each form, in one order for every form, or no candidate of a form
    /// that the feature set does not write: the pointer form stands at the feature set with a
    /// [`FeatureSet::masked_move`], the parts form at the others for a function with
    /// [`catalog::Function::front`] (design decision D21), and an experiment function of
    /// `cargo xtask lower` has the aligned form alone (design decision D17).
    pub(crate) forms: PerForm<Vec<Built<'a>>>,
}

impl<'a> FeatureSetBuild<'a> {
    /// `new` returns the build of the `given` forms, and no candidate of another form.
    #[cfg(test)]
    pub(crate) fn new<const N: usize>(
        feature_set: &'static FeatureSet,
        given: [(Form, Vec<Built<'a>>); N],
    ) -> FeatureSetBuild<'a> {
        let mut forms = PerForm::from_fn(|_| Vec::new());
        for (form, built) in given {
            *forms.get_mut(form) = built;
        }
        FeatureSetBuild { feature_set, forms }
    }

    /// `drop_stages` frees the texts of the stages before `llc` of every candidate, for a
    /// run that reads the listings alone.
    pub(crate) fn drop_stages(&mut self) {
        for built in self.forms.0.iter_mut().flatten() {
            built.stage1 = String::new();
            for listing in &mut built.listings {
                listing.code = Arc::default();
            }
        }
    }

    /// `form` returns the candidates of `form`, or an empty list at a feature set that writes
    /// no such listing.
    pub(crate) fn form(&self, form: Form) -> &[Built<'a>] {
        self.forms.get(form)
    }

    /// `timed` returns the rows that `cargo xtask search` writes for the candidates of
    /// `form`, timed in the order of [`timed_rows`]: the winner that
    /// [`select::timed_choice`] keeps beside the time of every row, each row's candidate
    /// in words and its ordering method, and the fingerprint of the listings the timing
    /// program ran. The cost of a row is the cost of its listing with the time of this
    /// timing added, which is the one number the counts of a candidate do not carry.
    pub(crate) fn timed(&self, form: Form, times: Vec<f64>) -> select::Timed {
        let rows = self.timed_rows(form);
        let costs: Vec<Cost> = rows
            .iter()
            .zip(&times)
            .map(|(row, ns)| Cost {
                time: Some(*ns),
                ..row.cost
            })
            .collect();
        select::Timed {
            kept: select::timed_choice(&costs),
            rows: rows
                .into_iter()
                .zip(&times)
                .map(|(row, ns)| select::TimedRow {
                    candidate: row.candidate,
                    method: row.method,
                    align: row.align,
                    ns: *ns,
                    network: row.network,
                })
                .collect(),
            fingerprint: self.fingerprint(form),
        }
    }

    /// `timed_rows` returns every timed candidate of `form`: one entry per alignment of
    /// every listing of every candidate, in the order of the candidates, then of
    /// [`Method::ALL`], then of [`Align::ALL`], each naming its candidate, its ordering
    /// method, its ask of the assembler, its cost, and the candidate in words.
    /// [`dynamic::files`] hands the timing program exactly these rows in this order, so
    /// the two read one list. The three asks of one listing are one code at three
    /// starts, which is what the timing of design decision D22 compares.
    pub(crate) fn timed_rows(&self, form: Form) -> Vec<TimedRow> {
        self.form(form)
            .iter()
            .enumerate()
            .flat_map(|(candidate, built)| {
                let words = built.words();
                built
                    .listings
                    .iter()
                    .enumerate()
                    .flat_map(move |(at, listing)| {
                        let words = words.clone();
                        Align::ALL.into_iter().map(move |align| TimedRow {
                            candidate,
                            method: listing.method,
                            align,
                            network: words.clone(),
                            cost: built.cost(at),
                        })
                    })
            })
            .collect()
    }

    /// `static_choice` returns the candidate network of the feature set that the one
    /// ranking of [`crate::cost::rank`] keeps: the network whose kept listing makes the
    /// fewest memory trips, and among those the one the model of `llvm-mca` measures
    /// cheapest, then the one with the fewer instructions, then the one that shares no
    /// select mask, then the earlier candidate, which is the plain form of the network of
    /// the rule of design decision D1. A feature set that holds no model, or a candidate
    /// the model measured nowhere, is chosen by the counts alone.
    ///
    /// The two answers of the `lowering` option decide their pair before the ranking
    /// speaks, by the rule of [`Self::forced_pair_stays`]. The keys behind the trips keep
    /// the change of a listing a decision the ranking made: where the ranking sees no
    /// gain, the listing stays the code the pass writes with both options off.
    pub(crate) fn static_choice(&self) -> usize {
        let every: Vec<usize> = (0..self.form(Form::Aligned).len()).collect();
        self.static_choice_among(&every, Form::Aligned).unwrap_or(0)
    }

    /// `static_choice_among` returns the candidate of `form` that [`Self::static_choice`]
    /// keeps when only the candidates of `among` stand, and nothing for an empty `among`.
    /// A stale timing names the candidates of its network this way (design decision D22).
    /// The cost of a candidate is the kept listing of the list of `form`, so each form
    /// ranks the candidates of its own listings (design decision D22).
    pub(crate) fn static_choice_among(&self, among: &[usize], form: Form) -> Option<usize> {
        let candidates_of_form = self.form(form);
        let stays = self.forced_pair_stays(form);
        let (candidates, costs): (Vec<usize>, Vec<Cost>) = among
            .iter()
            .copied()
            .filter(|&index| stays[index])
            .map(|index| (index, candidates_of_form[index].kept_cost()))
            .unzip();
        cost::pick(&costs)
            .map(|at| candidates[at])
            .or_else(|| among.first().copied())
    }

    /// `static_kept_form` returns the candidate and the listing of `form` that the one
    /// ranking of [`crate::cost::rank`] keeps among the candidates of the list of `form`,
    /// each read by the counts of its own listing. The answer is what a run that times
    /// nothing keeps for a form that no design decision ties to another form.
    pub(crate) fn static_kept_form(&self, form: Form) -> Option<Kept> {
        let every: Vec<usize> = (0..self.form(form).len()).collect();
        let candidate = self.static_choice_among(&every, form)?;
        Some(Kept {
            candidate,
            listing: self.form(form)[candidate].kept(),
            align: Align::WIDE,
        })
    }

    /// `forced_pair_stays` answers, per candidate of the list of `form`, whether the
    /// candidate joins the choice that [`Self::static_choice`] makes.
    ///
    /// The two answers of the `lowering` option of one network, each with one answer
    /// of [`SHARE_SELECT_MASKS`], are one pair that the run decides first: the listing
    /// with the fewer memory trips stays, and where the two make as many trips the one
    /// the model measures cheaper, because `llvm-mca` underrates the cost of a trip
    /// (design decision D5, the first two keys of [`crate::cost::rank`], which
    /// [`fewer_trips_then_cycles`] answers). The pair is two routings of one array
    /// through one pass rather than two listings of two networks, so the keys behind the
    /// cycles stay out of it. Each of the two
    /// brings the listing that [`Built::kept`] keeps of its own methods. A pair whose
    /// two listings differ in neither trips nor cycles keeps the candidate that leaves
    /// the route to the measured limits of the pass, so a listing the model cannot tell
    /// apart from today's listing stays today's listing. Every other candidate stays,
    /// because the ranking decides among networks (design decision D22).
    fn forced_pair_stays(&self, form: Form) -> Vec<bool> {
        let built = self.form(form);
        (0..built.len())
            .map(|index| {
                let partner = (0..built.len()).find(|&other| {
                    other != index
                        && built[other].forcing.is_some() != built[index].forcing.is_some()
                        && built[other].shares == built[index].shares
                        && std::ptr::eq(built[other].variant, built[index].variant)
                });
                let Some(partner) = partner else {
                    return true;
                };
                let (forced, other) = if built[index].forcing.is_some() {
                    (index, partner)
                } else {
                    (partner, index)
                };
                let forced_stays = fewer_trips_then_cycles(
                    built[forced].kept_listing().trips,
                    built[forced].kept_listing().cycles,
                    built[other].kept_listing().trips,
                    built[other].kept_listing().cycles,
                );
                // One listing of the pair joins the choice of the ranking, so the rule
                // answers the pair once and hands it to the two candidates.
                if built[index].forcing.is_some() {
                    forced_stays
                } else {
                    !forced_stays
                }
            })
            .collect()
    }

    /// `static_kept` returns the listing of `form` that the ranking of
    /// [`crate::cost::rank`] keeps for `function` at the feature set, which is what a run
    /// that times nothing ships. `cargo xtask search` counts the rows whose timed winner
    /// is another listing than this one (design decision D22). The answer reads the
    /// listings of `form` and is the answer of [`pick_of`] for a form with no timing.
    pub(crate) fn static_kept(&self, function: &catalog::Function, form: Form) -> Kept {
        let aligned = self.static_choice();
        pick_of(
            self,
            form,
            &Timing::Nothing,
            fallback_of(function, self, form, aligned),
        )
    }

    /// `listing` returns the candidate and the listing of `form` that `kept` names, or
    /// `None` when the feature set holds no such form. The pointer form exists at the
    /// one feature set whose [`FeatureSet::masked_move`] says so, so its list is empty
    /// elsewhere.
    pub(crate) fn listing(&self, kept: Kept, form: Form) -> Option<(&Built<'_>, &Listing)> {
        let built = self.form(form).get(kept.candidate)?;
        Some((built, built.listing(kept.listing)))
    }

    /// `fingerprint` returns the fingerprint of the candidate listings of `form`: the
    /// code of every listing of every candidate beside the ask that the timing of that
    /// listing stood at, in the order of [`timed_rows`]. The ask takes part in the hash
    /// because the rows of a search file time one code at three asks: a file that named
    /// no ask timed another set of rows than the file that names one.
    pub(crate) fn fingerprint(&self, form: Form) -> String {
        select::fingerprint(
            self.form(form)
                .iter()
                .flat_map(|built| built.listings.iter())
                .flat_map(|listing| {
                    Align::ALL
                        .iter()
                        .flat_map(|align| [listing.raw.as_str(), align.word()])
                }),
        )
    }
}

/// One row of a timed search: what the timing program was asked to time, beside the cost
/// that [`crate::cost::rank`] reads of the listing when two of them come out alike.
pub(crate) struct TimedRow {
    /// The index of the candidate network in the list of candidates.
    pub(crate) candidate: usize,
    /// The ordering method that wrote the timed listing.
    pub(crate) method: Method,
    /// The start that the timed listing was asked to stand at.
    pub(crate) align: Align,
    /// The candidate network in words.
    pub(crate) network: String,
    /// The memory trips, the modelled cycles, the instructions and the sharing answer of
    /// the listing, without a timing until the timing program hands one over.
    pub(crate) cost: Cost,
}

#[cfg(test)]
impl<'a> FeatureSetBuild<'a> {
    /// `of_listings` returns candidates of `variant` at `feature_set` that have the
    /// given listings and no cycles, for tests.
    pub(crate) fn of_listings(
        feature_set: &'static FeatureSet,
        variant: &'a catalog::Variant,
        listings: &[&str],
    ) -> Self {
        Self::of_modelled_listings(feature_set, variant, listings, None)
    }

    /// `of_named_listings` is [`Self::of_listings`] with the name every listing carries,
    /// which is the name `llc` wrote into the raw text. A test that reads the link names
    /// of [`crate::dynamic::files`] back needs the name, because the renaming starts from
    /// it.
    pub(crate) fn of_named_listings(
        feature_set: &'static FeatureSet,
        variant: &'a catalog::Variant,
        name: &str,
        listings: &[&str],
    ) -> Self {
        let mut build = Self::of_listings(feature_set, variant, listings);
        for built in build.forms.get_mut(Form::Aligned) {
            built.name = name.to_string();
        }
        build
    }

    /// `of_modelled_listings` returns candidates of `variant` at `feature_set` that
    /// have the given listings and the given cycles per call, `None` for a
    /// listing that no model measured, for tests.
    pub(crate) fn of_modelled_listings(
        feature_set: &'static FeatureSet,
        variant: &'a catalog::Variant,
        listings: &[&str],
        cycles: Option<f64>,
    ) -> Self {
        let built = listings
            .iter()
            .map(|raw| Built::fake(variant, raw, cycles, false, None))
            .collect();
        FeatureSetBuild::new(feature_set, [(Form::Aligned, built)])
    }

    /// `of_shared_pair` returns the two candidates of one network at `feature_set`:
    /// the listing of the run that leaves the option off, and the listing of the run
    /// that lets a layer take the bits no pair of its layer decides from a select
    /// mask it already wrote, each with the cycles the model gave it, for tests.
    pub(crate) fn of_shared_pair(
        feature_set: &'static FeatureSet,
        variant: &'a catalog::Variant,
        plain: (&str, f64),
        shared: (&str, f64),
    ) -> Self {
        let built = [(plain, false), (shared, true)]
            .into_iter()
            .map(|((raw, cycles), shares)| Built::fake(variant, raw, Some(cycles), shares, None))
            .collect();
        FeatureSetBuild::new(feature_set, [(Form::Aligned, built)])
    }

    /// `of_forced_pair` returns the two candidates of one network at
    /// `feature_set` that answer the `lowering` option of the pass differently and
    /// share no select mask: the listing of the run that left the route to the
    /// measured limits of the pass, and the listing of the run that forced
    /// `forcing` on the array. Each holds the memory trips and the cycles the model
    /// gave it, for tests.
    pub(crate) fn of_forced_pair(
        feature_set: &'static FeatureSet,
        variant: &'a catalog::Variant,
        limits: (&str, usize, f64),
        forcing: ForcedLowering,
        forced: (&str, usize, f64),
    ) -> Self {
        let built = [(limits, None), (forced, Some(forcing))]
            .into_iter()
            .map(|((raw, trips, cycles), forcing)| {
                Built::fake(variant, raw, Some(cycles), false, forcing).with_trips(trips)
            })
            .collect();
        FeatureSetBuild::new(feature_set, [(Form::Aligned, built)])
    }
}

/// A function, the feature set at which `cargo xtask search` times its candidates, and
/// the form whose listings the run times. Each form keeps a winner of its own, so each
/// form is one row of the timing program and one entry of the search file
/// (design decision D22).
pub(crate) type TimingRow<'a> = (&'a catalog::Function, &'a FeatureSetBuild<'a>, Form);

/// `earlier_of_network` returns, for each candidate of `candidates`, the indexes of
/// the candidates before it that lower the same network. [`candidates_to_lower`] puts
/// the candidates of one network next to each other, the one that asks neither option
/// first, which its test pins.
pub(crate) fn earlier_of_network(candidates: &[Candidate]) -> Vec<Vec<usize>> {
    candidates
        .iter()
        .enumerate()
        .map(|(index, candidate)| {
            (0..index)
                .filter(|&earlier| std::ptr::eq(candidates[earlier].variant, candidate.variant))
                .collect()
        })
        .collect()
}

/// `drops_shared` answers, per candidate of `candidates`, whether the run leaves it
/// out of the list of candidates. A candidate that answers one of the two options of
/// the pass goes when every listing it gave is the code an earlier candidate of its
/// own network gave. Two listings that read alike through every tool are one listing:
/// nothing chooses between them, neither the model of design decision D22, nor the
/// table it writes into `generated/selection.md`, nor the timing of
/// `cargo xtask search`.
///
/// `earlier` is the answer of [`earlier_of_network`] for the same candidates.
/// `listings` holds the listing of every candidate in each of the forms the feature
/// set writes, each list in the order of `candidates`. A form the feature set writes
/// nothing for holds an empty list and says nothing.
pub(crate) fn drops_shared(
    candidates: &[Candidate],
    earlier: &[Vec<usize>],
    listings: &[&[Built]],
) -> Vec<bool> {
    candidates
        .iter()
        .enumerate()
        .map(|(index, _)| {
            earlier[index].iter().any(|&at| {
                listings
                    .iter()
                    .all(|list| list.is_empty() || list[index].covered_by(&list[at]))
            })
        })
        .collect()
}

/// Which candidates of a function a run lowers at one CPU feature set. A run that
/// writes files lowers the candidates that something compares, and a run that times
/// the candidates needs every one of them to compare at all
/// (`docs/design-rules.md` rule 4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Coverage {
    /// Only the candidates of a comparison: at a feature set whose [`FeatureSet::mca`]
    /// model ranks the candidates of a function, every candidate of the function; at a
    /// feature set whose function has a timing in a search file, the same again;
    /// elsewhere the network of the rule of design decision D1 alone, which is the
    /// only candidate that no run reads. `cargo xtask gen` runs this coverage.
    Compared,
    /// Every candidate of the function at every feature set, which is what
    /// `cargo xtask search` times against each other (design decision D22).
    All,
}

/// `candidates_to_lower` returns the candidates of `function` that the run lowers
/// at `feature_set`: every one of them where a choice is actually made, which is a
/// feature set with an `llvm-mca` model or a feature set with a timed winner.
/// Elsewhere nothing reads the other candidates, so the run lowers the network of the
/// rule alone (design decision D22). A run of [`Coverage::All`] lowers every candidate
/// at every feature set, because the timing of the search is the comparison there.
///
/// At a feature set whose written select mask costs an operation of its own, each
/// network stands twice: the listing of the run that leaves [`SHARE_SELECT_MASKS`]
/// off, then the listing of the run that sets it and so lets a layer take the bits
/// no pair of its layer decides from a mask it already writes. The model of the
/// feature set chooses among all of them, as it chooses among the networks
/// ([`FeatureSetBuild::static_choice`]). A feature set without a model is offered
/// no sharing candidate, because nothing there could tell whether the borrowing
/// paid. The plain listing stands first in each pair, so a pair the model sees as
/// alike keeps it.
///
/// Beside those, a network whose array one measured limit of the pass decides on
/// its own stands a second time with the other answer of the `lowering` option on
/// the pass, which is [`another_lowering_pays`] telling. The limit is then a
/// candidate the model of the feature set prices against the listing the limit
/// keeps, the way design decision D22 prices two networks, except that the pair of
/// one network is decided by its memory trips first
/// ([`FeatureSetBuild::forced_pair_stays`]). The listing of the run that leaves the
/// option out stands first in the pair, so a pair the model and the trips cannot
/// tell apart keeps the listing of the limits.
///
/// A network the pass keeps as one vector for two reasons at once is offered no
/// second listing. Relaxing either of the two limits would leave the answer of the
/// pass where it is, so the pair of such a network measures a lowering no change of
/// one limit could ever bring about.
pub(crate) fn candidates_to_lower<'a>(
    function: &catalog::Function,
    feature_set: &FeatureSet,
    candidates: &'a [catalog::Variant],
    coverage: Coverage,
    timed: &select::TimedWinners,
) -> Vec<Candidate<'a>> {
    let chooses = coverage == Coverage::All
        || feature_set.mca.is_some()
        || select::holds(timed, &function.symbol, feature_set.name);
    let networks: &[catalog::Variant] = if chooses {
        candidates
    } else {
        &candidates[..1]
    };
    let shares = feature_set.shares_masks();
    let mut list = Vec::with_capacity(networks.len() * 4);
    for variant in networks {
        list.push(Candidate {
            variant,
            shares: false,
            forcing: None,
        });
        if shares {
            list.push(Candidate {
                variant,
                shares: true,
                forcing: None,
            });
        }
        if let Some(forcing) = another_lowering_pays(function.element(), feature_set, variant) {
            list.push(Candidate {
                variant,
                shares: false,
                forcing: Some(forcing),
            });
            if shares {
                list.push(Candidate {
                    variant,
                    shares: true,
                    forcing: Some(forcing),
                });
            }
        }
    }
    list
}

/// The register width of the 256-bit feature set, named here because its eight-
/// register window is one of the three limits the run prices with a second candidate.
const AVX2_REGISTER_BITS: u16 = 256;

/// The register width the three 128-bit feature sets share, named because the count
/// of registers its own window asks for stays a limit of the pass.
const NARROW_REGISTER_BITS: u16 = 128;

/// `another_lowering_pays` names the route of design decision D5 that the run offers
/// beside the one the measured limits of `--sortnet-to-vector` take for the array of
/// `variant` at `feature_set`, and answers `None` where the limits stand alone. The
/// route is offered where one of the three measured limits decides it on its own:
///
/// - An element of 8 bits, which the pass lowers whole because a shuffle of a whole
///   register of such values costs several instructions instead of one.
/// - An element of 32 or 64 bits at the 256-bit feature set below eight registers,
///   where the models of the level disagree on a group.
/// - A 64-bit array that the pass tracks only because of its exception for an array
///   of at least one and a half registers; without the exception, the plain count of
///   registers would have kept the array whole.
///
/// The first two answer [`ForcedLowering::Tracked`], because their limits keep the
/// array as one vector, and the third [`ForcedLowering::Whole`], because its exception
/// hands the array to the tracked rules. Every other limit of the pass stays a limit,
/// because an array that fits one register, an array of fewer than three registers, an
/// array of 16-bit values outside the window of the 256-bit level, and an array below
/// eight registers at a 128-bit level stay out of the tracked lowering, because there
/// the models of the feature sets disagree with the processor. An array that two limits keep whole
/// gets no pair, because relaxing one limit leaves the answer of the pass unchanged.
///
/// The rule reads the three facts the pass reads: the width of the key, the width of
/// one register, and how many values the network takes, which the element types of a
/// width stand in for. A wrong answer costs one listing no choice needs, or leaves one
/// candidate out; it never changes a listing, because the pass sorts every network
/// under either answer.
pub(crate) fn another_lowering_pays(
    element: catalog::Element,
    feature_set: &FeatureSet,
    variant: &catalog::Variant,
) -> Option<ForcedLowering> {
    let Limits {
        refuses,
        two_registers_pay,
        lone_exception,
    } = limits(element, feature_set, variant)?;
    let [_, _, too_narrow_an_element, outside_the_avx2_range, _] = refuses;
    let bits = element.bits();
    match refuses.iter().filter(|refuses| **refuses).count() {
        // Nothing keeps the array out of the tracked lowering, so the pair stands
        // only when the tracked answer itself rests on the exception for a 64-bit
        // array of one and a half registers: without the exception, the count of registers
        // would have kept the array whole.
        0 if two_registers_pay && lone_exception => Some(ForcedLowering::Whole),
        // One limit is the whole of the pass's answer, so the model of the feature
        // set can settle that one. A row two limits keep out stays a limit of the
        // pass: relaxing either one of the two limits leaves the answer of the pass unchanged.
        1 if too_narrow_an_element => Some(ForcedLowering::Tracked),
        1 if outside_the_avx2_range && (bits == 32 || bits == 64) => Some(ForcedLowering::Tracked),
        _ => None,
    }
}

/// `limits_track` tells whether the limits of `--sortnet-to-vector` give the array of
/// `variant` at `feature_set` to the tracked rules of design decision D5, which is the
/// route the pass takes when no `lowering` option forces one. `cargo xtask test-mlir`
/// holds the answer to the route that the built pass takes.
pub(crate) fn limits_track(
    element: catalog::Element,
    feature_set: &FeatureSet,
    variant: &catalog::Variant,
) -> bool {
    limits(element, feature_set, variant).is_some_and(|limits| !limits.refuses.contains(&true))
}

/// What the limits of `--sortnet-to-vector` answer for one array at one feature set.
struct Limits {
    /// The five answers the pass weighs, in the order of the pass: the array
    /// fits one register, holds too few registers, holds an element narrower than 16
    /// bits, stands outside the window of the 256-bit level, or stands outside the
    /// window of the 128-bit levels. The tracked lowering stands only where no answer
    /// holds.
    refuses: [bool; 5],
    /// Whether the exception for a 64-bit array of at least one and a half registers
    /// holds.
    two_registers_pay: bool,
    /// Whether the array holds fewer than three registers, so that the exception alone
    /// keeps the array out of the count of registers.
    lone_exception: bool,
}

/// `limits` returns what the limits of `--sortnet-to-vector` answer for the array of
/// `variant` at `feature_set`, or `None` for a feature set of no register width. The
/// rule reads the three facts the pass reads: the width of the key, the width of one
/// register, and how many values the network takes.
fn limits(
    element: catalog::Element,
    feature_set: &FeatureSet,
    variant: &catalog::Variant,
) -> Option<Limits> {
    let bits = u64::from(element.bits());
    let lanes = u64::from(feature_set.register_bits) / bits;
    if lanes == 0 {
        return None;
    }
    let width = u64::from(variant.inputs());
    let fits_one_register = width <= lanes;
    // The saturating subtraction covers the array narrower than one register, which
    // the line below rejects anyway: the pass subtracts the same two counts of a
    // signed type.
    let two_registers_pay = bits == 64 && width.saturating_sub(lanes) >= lanes / 2;
    let too_few_registers = !two_registers_pay && width < 3 * lanes;
    let too_narrow_an_element = bits < 16;
    let outside_the_avx2_range = feature_set.register_bits == AVX2_REGISTER_BITS
        && if bits == 16 {
            width < 3 * lanes || width > 16 * lanes
        } else {
            width < 8 * lanes
        };
    let outside_the_128_bit_range =
        feature_set.register_bits == NARROW_REGISTER_BITS && width < 8 * lanes;
    Some(Limits {
        refuses: [
            fits_one_register,
            too_few_registers,
            too_narrow_an_element,
            outside_the_avx2_range,
            outside_the_128_bit_range,
        ],
        two_registers_pay,
        lone_exception: width < 3 * lanes,
    })
}

/// `masked_candidate` returns the index of the candidate whose network the masked
/// listing of `build` takes. A masked listing reads, sorts and writes one vector, so a
/// vector that ends in the middle of a register is split by the toolchain into a
/// register and a tail, and every pair of its network that straddles that split costs a
/// permute over both sources. The network of a candidate that fills whole registers
/// needs none of them, so a masked listing of that network can be the cheaper of the
/// two even though it sorts the lanes no caller holds. The moves stay within the slice
/// either way (design decision D4), and both forms see the same candidates, the model and
/// the instruction counts (design decisions D1, D21 and D22).
///
/// The padded form is therefore taken only where the listing says it is worth it:
/// see [`takes_the_padding`]. A listing shorter than one register cannot straddle, one
/// that already fills whole registers has nothing to gain, and a function whose
/// candidates hold no register-filling network wider than the kept one keeps that
/// network. Where the model measured the two listings, the padded listing is one more
/// candidate of the function, priced the way the two answers of the `lowering` option
/// are priced; the instruction-count rule of [`worth_the_padding`] stays where no
/// model measured the pair.
pub(crate) fn masked_candidate(
    function: &catalog::Function,
    build: &FeatureSetBuild<'_>,
    kept: usize,
    feature_set: &FeatureSet,
) -> usize {
    if function.family() != catalog::Kind::Sort {
        return kept;
    }
    let Some(own) = build.form(Form::Aligned).get(kept) else {
        return kept;
    };
    let Some(straddling) = build.form(Form::Pointer).get(kept) else {
        return kept;
    };
    let lanes = u64::from(feature_set.register_bits) / u64::from(function.element().bits());
    let inputs = u64::from(own.variant.inputs());
    if inputs <= lanes || inputs % lanes == 0 {
        return kept;
    }
    let fills = |built: &Built<'_>| {
        let wider = u64::from(built.variant.inputs());
        wider >= inputs && wider % lanes == 0
    };
    build
        .form(Form::Aligned)
        .iter()
        .enumerate()
        .filter(|(_, padded)| fills(padded))
        .filter_map(|(index, _)| {
            let padded = build.form(Form::Pointer).get(index)?;
            takes_the_padding(straddling, padded).then_some((index, padded))
        })
        .min_by(|(_, padded), (_, other)| {
            let (kept, other_kept) = (padded.kept_listing(), other.kept_listing());
            kept.trips
                .cmp(&other_kept.trips)
                .then_with(|| match (kept.cycles, other_kept.cycles) {
                    (Some(cost), Some(other_cost)) => cost.total_cmp(&other_cost),
                    // A listing no model measured stands behind every measured
                    // listing: nothing priced its cycles.
                    (None, None) => std::cmp::Ordering::Equal,
                    (None, Some(_)) => std::cmp::Ordering::Greater,
                    (Some(_), None) => std::cmp::Ordering::Less,
                })
                .then_with(|| kept.instructions.cmp(&other_kept.instructions))
                .then_with(|| padded.variant.inputs().cmp(&other.variant.inputs()))
        })
        .map_or(kept, |(index, _)| index)
}

/// `takes_the_padding` tells whether the masked listing `padded` of a
/// register-filling network is worth taking in place of the masked listing
/// `straddling` of the network the choice kept. The rule of [`worth_the_padding`]
/// stands, because the model misprices the permutes over both sources of a straddling
/// listing and the instruction counts are the truth about them. Beside it, the two
/// listings are one pair of lowerings of one array where the model measured both. The
/// pair is then decided as [`crate::cost::rank`] decides a pair: the memory trips first,
/// the modelled cycles next, because `llvm-mca` underrates the cost of a trip (design
/// decision D5). The pair holds one condition that the instruction rule also holds:
/// the padding adds no instruction of its own. A listing the model measured alone is
/// priced by the instruction rule alone, because nothing measured the array it would
/// sort. Each of the two brings the listing that [`Built::kept`] keeps of its methods.
pub(crate) fn takes_the_padding(straddling: &Built<'_>, padded: &Built<'_>) -> bool {
    if worth_the_padding(straddling, padded) {
        return true;
    }
    let (straddling, padded) = (straddling.kept_listing(), padded.kept_listing());
    padded.instructions <= straddling.instructions
        && matches!((straddling.cycles, padded.cycles), (Some(_), Some(_)))
        && fewer_trips_then_cycles(
            padded.trips,
            padded.cycles,
            straddling.trips,
            straddling.cycles,
        )
}

/// `worth_the_padding` tells whether the masked listing of a wider network is worth
/// padding the vector of `straddling` up to. It is where the padding takes back more
/// instructions than the extra lanes cost: the padded listing holds at least a
/// sixteenth fewer instructions, or the model measures it cheaper and adds no
/// instruction. The model cannot decide this on its own: of the two masked listings of
/// 40 values of a 16-bit type it gives the padded one, which holds no permute over both
/// sources, more cycles than the straddling one, while the processor sorts the same
/// slice in less time with it — a `vpermi2w` over a `zmm` costs more here than
/// `llvm-mca` models, and the instruction counts of the two listings tell the truth
/// about it.
pub(crate) fn worth_the_padding(straddling: &Built<'_>, padded: &Built<'_>) -> bool {
    let (straddling, padded) = (straddling.kept_listing(), padded.kept_listing());
    let (before, after) = (straddling.instructions, padded.instructions);
    after * 16 <= before * 15
        || padded.cycles.is_some_and(|padded| {
            straddling
                .cycles
                .is_some_and(|straddling| padded < straddling && after <= before)
        })
}
