//! The timing program of the dynamic selection of design decision D22.
//!
//! `cargo xtask gen --dynamic-select` writes the listing of every candidate
//! network of a function, each under a name of its own, and builds this
//! program around them. The program times each candidate in the throughput
//! mode of design decision D9, at every CPU feature set the processor has. It prints
//! one CSV row per candidate, with the columns of [`HEADER`]: the floor of its
//! repetitions over all the passes, which [`floor`] keeps to a duration the code
//! can take. It alternates the candidates of one function from one pass to the
//! next, so that a slow phase of the machine slows them all alike. Its progress
//! goes to stderr.

use sortnet_testkit::Rng;
use sortnet_testkit::timing::SEED;

#[cfg(sortnet_asm_x86)]
use sortnet_mlir::Aligned;
#[cfg(sortnet_asm_x86)]
use sortnet_testkit::timing;
#[cfg(sortnet_asm_x86)]
use sortnet_testkit::{Element, Order};

/// The candidate listings and the list of them, which `cargo xtask gen` writes
/// into `generated/select/` (design decision D22). Each candidate is the listing
/// of one x86 CPU feature set, reached through the Win64 convention, so the timing
/// program has candidates to time on x86-64 alone.
#[cfg(sortnet_asm_x86)]
#[allow(unsafe_code)]
mod candidates;

/// A build for another target assembles no x86 listing, so it holds no candidate
/// to time and needs no linker. The program prints its header and no row.
#[cfg(not(sortnet_asm_x86))]
mod candidates {
    /// `time_all` times nothing, because the build holds no candidate listing.
    pub(crate) fn time_all(_rng: &mut ::sortnet_testkit::Rng) {}
}

/// The columns this program prints. `cargo xtask gen` reads them in this
/// order.
const HEADER: &str = "function,feature_set,candidate,min_ns";

/// The repetitions of one candidate inside one pass. Design decision D22 lets the
/// measured winner overrule the `llvm-mca` model, and the winner then ships in
/// every sort of that size, so its floor comes from many more repetitions than a
/// row of the benchmark takes.
#[cfg(sortnet_asm_x86)]
const REPETITIONS: usize = 500;

/// The passes over the candidates of a function. A pass times every candidate
/// once, and [`pass_order`] alternates them from one pass to the next, so that a
/// slow phase of the machine slows all of them alike.
#[cfg(sortnet_asm_x86)]
const PASSES: usize = 5;

/// The factor a candidate's floor may sit below the middle of its own
/// repetitions and still be the time of its code.
///
/// The 2,140 rows of `bench/results/xeon-w5-2455x.csv` that time one of our
/// listings never place the middle repetition more than 1.8 times above the
/// fastest one, and their mean ratio is 1.04. Three leaves room for a machine
/// that was busy through part of a candidate and still refuses a reading no sort
/// of these values can take.
#[cfg(sortnet_asm_x86)]
const GUARD_FACTOR: f64 = 3.0;

/// The shortest time per call the timer is able to show, in nanoseconds. A timed
/// repetition holds at most [`timing::MAX_CALLS`] calls, and the clock ticks
/// every 100 ns (see [`timing::MIN_REPETITION`]), so a time per call below the
/// two divided means the elapsed of that repetition fell under one tick. No
/// listing comes near it: the fastest floor of the checked-in benchmark rows is
/// 0.983 ns, the two `i8` values at AVX2.
#[cfg(sortnet_asm_x86)]
const RESOLUTION_NS: f64 = 100.0 / timing::MAX_CALLS as f64;

/// What [`floor`] makes of the repetitions of one candidate.
#[cfg(sortnet_asm_x86)]
enum Floor {
    /// The fastest repetition is a time the code can take, so it is the floor.
    Trusted(f64),
    /// The fastest repetition, `rejected`, is not, so the row prints `used`: the
    /// middle of the lowest quarter of the repetitions, or of all of them when a
    /// quarter of them read under the resolution. The program says so when it
    /// prints the row.
    Replaced {
        /// The time per call printed for the candidate.
        used: f64,
        /// The fastest repetition, which the guard did not trust.
        rejected: f64,
    },
}

/// `floor` returns the time per call to trust as the floor of one candidate,
/// given the repetitions of all its passes. The fastest of them is the floor as
/// long as it is a duration the code can really take: at least
/// [`RESOLUTION_NS`], and no more than [`GUARD_FACTOR`] below the middle of the
/// repetitions. When it is not, the middle of the lowest quarter of them stands
/// in, which a handful of bad readings cannot move, or the middle of all of them
/// when even a quarter of the repetitions read under the resolution. `times`
/// holds at least one repetition, because every candidate is timed in every
/// pass.
///
/// The floor decides the choice of design decision D22, so a single reading too
/// fast would otherwise hand the function to a network that is not faster.
#[cfg(sortnet_asm_x86)]
fn floor(times: &mut [f64]) -> Floor {
    times.sort_by(f64::total_cmp);
    let fastest = times[0];
    let middle = times[times.len() / 2];
    if fastest >= RESOLUTION_NS && fastest * GUARD_FACTOR >= middle {
        return Floor::Trusted(fastest);
    }
    let quarter = times[times.len() / 8];
    Floor::Replaced {
        used: if quarter >= RESOLUTION_NS {
            quarter
        } else {
            middle
        },
        rejected: fastest,
    }
}

/// `pass_order` returns the candidate indices of pass `pass` of a function that
/// has `candidates` candidates. The pass starts where the pass before it stopped
/// and wraps around, so every candidate is first in the same number of passes,
/// within one. A slow phase of the machine slows the candidates of one pass
/// alike, and each candidate meets such a phase in the same number of passes
/// (design decision D22).
#[cfg(sortnet_asm_x86)]
fn pass_order(pass: usize, candidates: usize) -> impl Iterator<Item = usize> {
    (0..candidates).map(move |step| (pass + step) % candidates)
}

/// `time_row` checks that every candidate of `function` at `feature_set` sorts, then
/// times them over [`PASSES`] passes in the order of [`pass_order`], and prints
/// the floor of each, which [`floor`] guards against a reading the code cannot
/// have taken.
#[cfg(sortnet_asm_x86)]
#[allow(
    dead_code,
    reason = "the candidate list calls it, and the list is empty unless xtask is timing"
)]
fn time_row<T: Element, const N: usize>(
    rng: &mut Rng,
    function: &str,
    feature_set: &str,
    order: Order,
    candidates: &[fn(&mut Aligned<[T; N]>)],
) {
    eprintln!("{function} {feature_set}");
    for (index, sort) in candidates.iter().enumerate() {
        let checked = timing::check(rng, order, N, |input: [T; N]| {
            let mut values = Aligned(input);
            sort(&mut values);
            values.0
        });
        if let Err(problem) = checked {
            panic!("candidate {index} of {function} at {feature_set} does not sort:\n{problem}");
        }
    }
    let empty = Aligned([T::zero_one(false); N]);
    let mut fill = |values: &mut Aligned<[T; N]>, rng: &mut Rng| {
        values.0 = std::array::from_fn(|_| T::random(rng));
    };
    let mut repetitions: Vec<Vec<f64>> = (0..candidates.len())
        .map(|_| Vec::with_capacity(PASSES * REPETITIONS))
        .collect();
    for pass in 0..PASSES {
        for index in pass_order(pass, candidates.len()) {
            let mut sort = candidates[index];
            let times = timing::throughput(REPETITIONS, empty, &mut fill, &mut sort);
            repetitions[index].extend(times);
        }
    }
    for (index, mut times) in repetitions.into_iter().enumerate() {
        let ns = match floor(&mut times) {
            Floor::Trusted(ns) => ns,
            Floor::Replaced { used, rejected } => {
                eprintln!(
                    "warn: {function} {feature_set} candidate {index}: the fastest of {} \
                     repetitions read {rejected:.3} ns per call, which this code cannot take, \
                     so the row prints {used:.3} ns",
                    times.len(),
                );
                used
            }
        };
        println!("{function},{feature_set},{index},{ns:.3}");
    }
}

fn main() {
    let mut rng = Rng::new(SEED);
    println!("{HEADER}");
    candidates::time_all(&mut rng);
}

#[cfg(sortnet_asm_x86)]
#[cfg(test)]
mod tests {
    use super::{Floor, PASSES, REPETITIONS, RESOLUTION_NS, floor, pass_order};

    /// A pass times every candidate exactly once, so the floor of each candidate
    /// is the fastest of the same number of repetitions.
    #[test]
    fn every_pass_times_each_candidate_once() {
        for count in 0..=4 {
            for pass in 0..PASSES * 2 {
                let mut indexes = pass_order(pass, count).collect::<Vec<_>>();
                assert_eq!(indexes.len(), count);
                indexes.sort_unstable();
                assert_eq!(indexes, (0..count).collect::<Vec<_>>(), "pass {pass}");
            }
        }
    }

    /// A pass starts where the pass before it stopped and wraps around, so the
    /// candidate that leads one pass is the last of the next one.
    #[test]
    fn a_pass_starts_where_the_pass_before_it_stopped() {
        assert_eq!(pass_order(0, 2).collect::<Vec<_>>(), [0, 1]);
        assert_eq!(pass_order(1, 2).collect::<Vec<_>>(), [1, 0]);
        assert_eq!(pass_order(2, 2).collect::<Vec<_>>(), [0, 1]);
        assert_eq!(pass_order(1, 3).collect::<Vec<_>>(), [1, 2, 0]);
        assert_eq!(pass_order(4, 3).collect::<Vec<_>>(), [1, 2, 0]);
    }

    /// Over all the passes of one function, no candidate leads another by more
    /// than one pass, which is what keeps a slow phase of the machine from
    /// slowing one candidate more than another.
    #[test]
    fn every_candidate_leads_the_same_number_of_passes() {
        for count in 1..=4 {
            let mut leads = vec![0usize; count];
            for pass in 0..PASSES {
                let first = pass_order(pass, count).next().unwrap_or_default();
                leads[first] += 1;
            }
            let fewest = leads.iter().copied().min().unwrap();
            let most = leads.iter().copied().max().unwrap();
            assert!(most - fewest <= 1, "{count} candidates lead {leads:?}");
        }
    }

    /// The repetitions of one candidate: every pass times [`REPETITIONS`] of them.
    const SAMPLES: usize = PASSES * REPETITIONS;

    /// The repetitions of a candidate that runs steady: the middle of them sits
    /// at `ns`, and the fastest a little under it, as it does when the machine
    /// does nothing else.
    fn steady(count: usize, ns: f64) -> Vec<f64> {
        (0..count)
            .map(|step| ns + (step % 5) as f64 * 0.01)
            .collect()
    }

    /// The floor of a candidate whose repetitions the guard trusted: the fastest of them.
    fn trusted(times: &mut [f64]) -> f64 {
        match floor(times) {
            Floor::Trusted(ns) => ns,
            Floor::Replaced { used, rejected } => {
                panic!("the guard refused {rejected} ns and used {used} ns of its own");
            }
        }
    }

    /// The floor of a candidate whose fastest repetition the guard refused: the time the row
    /// prints, and the repetition it refused.
    fn refused(times: &mut [f64]) -> (f64, f64) {
        match floor(times) {
            Floor::Trusted(ns) => panic!("the guard trusted {ns} ns per call"),
            Floor::Replaced { used, rejected } => (used, rejected),
        }
    }

    /// A floor of no time at all says nothing about the code, so the guard
    /// refuses it and the row prints a time the repetitions really show.
    #[test]
    fn a_floor_of_no_time_never_counts() {
        let mut times = steady(SAMPLES, 4.3);
        times[0] = 0.0;
        let (used, rejected) = refused(&mut times);
        assert_eq!(rejected, 0.0);
        assert!((4.25..4.35).contains(&used), "the guard used {used} ns");
    }

    /// The fastest repetition is the floor of a candidate whose repetitions
    /// agree, which is the case of every honest row.
    #[test]
    fn the_fastest_repetition_counts_when_the_repetitions_agree() {
        let mut times = steady(SAMPLES, 4.3);
        let ns = trusted(&mut times);
        assert!((4.29..4.31).contains(&ns), "{ns} ns");
    }

    /// A machine that was busy through part of a candidate slows some of its
    /// repetitions and leaves the fastest of them alone, so the guard keeps it.
    #[test]
    fn a_slow_phase_leaves_the_floor_where_it_was() {
        let mut times = steady(SAMPLES, 4.3);
        for ns in times.iter_mut().skip(2000) {
            *ns *= 3.0;
        }
        let ns = trusted(&mut times);
        assert!((4.29..4.31).contains(&ns), "{ns} ns");
    }

    /// A repetition far below the rest of them is a bad reading even when it is
    /// a duration the timer can show.
    #[test]
    fn a_repetition_far_below_the_rest_does_not_set_the_floor() {
        let mut times = steady(SAMPLES, 4.3);
        times[0] = 0.43;
        let (used, rejected) = refused(&mut times);
        assert_eq!(rejected, 0.43);
        assert!((4.25..4.35).contains(&used), "the guard used {used} ns");
    }

    /// A repetition under the shortest time the timer can show is not a
    /// duration, whatever the rest of the row says.
    #[test]
    fn a_repetition_below_the_resolution_of_the_timer_does_not_count() {
        let mut times = steady(SAMPLES, 4.3);
        times[0] = RESOLUTION_NS / 2.0;
        let (used, rejected) = refused(&mut times);
        assert_eq!(rejected, RESOLUTION_NS / 2.0);
        assert!((4.25..4.35).contains(&used), "the guard used {used} ns");
    }

    /// The fastest floor of the checked-in benchmark rows stays trusted, so the
    /// guard stays clear of the sorts that really are that quick.
    #[test]
    fn the_fastest_genuine_floor_stays_trusted() {
        let mut times = steady(SAMPLES, 0.983);
        let ns = trusted(&mut times);
        assert!((0.98..1.0).contains(&ns), "{ns} ns");
    }

    /// A whole stretch of bad readings still leaves a floor, because the middle
    /// of the lowest quarter sits past them.
    #[test]
    fn a_stretch_of_bad_readings_still_leaves_a_floor() {
        let mut times = steady(SAMPLES, 4.3);
        for ns in times.iter_mut().take(250) {
            *ns = 0.0;
        }
        let (used, rejected) = refused(&mut times);
        assert_eq!(rejected, 0.0);
        assert!((4.25..4.35).contains(&used), "the guard used {used} ns");
    }

    /// When bad readings reach past the lowest quarter, the middle of all of
    /// them stands in, so the guard cannot hand back a reading it just refused.
    #[test]
    fn a_guard_past_the_bad_readings_falls_back_to_the_middle() {
        let mut times = steady(SAMPLES, 4.3);
        for ns in times.iter_mut().take(400) {
            *ns = 0.0;
        }
        let (used, rejected) = refused(&mut times);
        assert_eq!(rejected, 0.0);
        assert!(
            used >= RESOLUTION_NS,
            "the guard used its own refusal: {used} ns"
        );
        assert!((4.29..4.35).contains(&used), "the guard used {used} ns");
    }
}
