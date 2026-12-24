//! Times the candidate listings of one function in one form, and keeps the floor of each. The
//! candidate list calls [`time_values`] and [`time_pairs`].

use sortnet_mlir::Aligned;
use sortnet_testkit::{Element, Order, Rng, agree, carried, expected, timing};

/// The arrays the multi form sorts in one call. Four is the count that the check of
/// `crates/sort-functions/sortnet-mlir/tests/multi.rs` uses, and a call that sorts more
/// arrays of one length spends its time inside the same loop, so four asks the question
/// the form answers (design decision D17).
pub(crate) const MULTI_COUNT: usize = 4;

/// The repetitions of one candidate inside one pass. Design decision D22 lets the
/// measured winner overrule the `llvm-mca` model, and the winner then ships in
/// every sort of that size. `cargo xtask search` starts 16 processes, so a candidate gets
/// 16 times 5 times 32 repetitions, 2,560 in all.
const REPETITIONS: usize = 32;

/// The passes over the candidates of a function. A pass times every candidate
/// once, and [`pass_order`] alternates them from one pass to the next, so that a
/// slow phase of the machine slows all of them alike.
const PASSES: usize = 5;

/// The factor a candidate's floor may sit below the middle of its own
/// repetitions and still be the time of its code.
///
/// The 2,140 rows of `bench/results/xeon-w5-2455x.csv` that time one of our
/// listings never place the middle repetition more than 1.8 times above the
/// fastest one, and their mean ratio is 1.04. Three leaves room for a machine
/// that was busy through part of a candidate and still refuses a reading no sort
/// of these values can take.
const GUARD_FACTOR: f64 = 3.0;

/// The shortest time per call the timer is able to show, in nanoseconds. A timed
/// repetition holds at most [`timing::MAX_CALLS`] calls, and the clock ticks
/// every 100 ns (see [`timing::MIN_REPETITION`]), so a time per call below the
/// two divided means the elapsed of that repetition fell under one tick. No
/// listing comes near it: the fastest floor of the checked-in benchmark rows is
/// 0.983 ns, the two `i8` values at AVX2.
const RESOLUTION_NS: f64 = 100.0 / timing::MAX_CALLS as f64;

/// What [`floor`] makes of the repetitions of one candidate.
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
fn floor(times: &mut [f64]) -> Floor {
    times.sort_by(f64::total_cmp);
    let fastest = times[0];
    let middle = timing::middle(times);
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
fn pass_order(pass: usize, candidates: usize) -> impl Iterator<Item = usize> {
    (0..candidates).map(move |step| (pass + step) % candidates)
}

/// One candidate: a sort of `COUNT` arrays of `N` values, one array behind another.
type SortArrays<T, const N: usize, const COUNT: usize> = fn(&mut Aligned<[[T; N]; COUNT]>);

/// `time_values` checks that every candidate of `function` at `feature_set` and in `form` sorts
/// the arrays of one call, and prints one row per candidate. The check draws every array of a
/// call on its own, so a candidate that reads or writes the values of another array of the call
/// fails. `COUNT` is 1 for the forms that take one array, and [`MULTI_COUNT`] for the multi form
/// of design decision D17.
pub(crate) fn time_values<T: Element, const N: usize, const COUNT: usize>(
    rng: &mut Rng,
    function: &str,
    feature_set: &str,
    form: &str,
    order: Order,
    candidates: &[SortArrays<T, N, COUNT>],
) {
    eprintln!("{function} {feature_set} {form}");
    for (index, sort) in candidates.iter().enumerate() {
        let mut values = Aligned([[T::zero_one(false); N]; COUNT]);
        for place in values.0.iter_mut().flatten() {
            *place = T::ordinary(rng);
        }
        let drawn = values;
        sort(&mut values);
        for (at, (was, now)) in drawn.0.iter().zip(&values.0).enumerate() {
            let wanted = expected(was, order);
            assert!(
                agree(now, &wanted),
                "candidate {index} of {function} at {feature_set} does not sort array {at} of \
                 {N} values in the {form} form:\ninput    {was:?}\nresult   {now:?}\nexpected \
                 {wanted:?}"
            );
        }
    }
    let empty = Aligned([[T::zero_one(false); N]; COUNT]);
    let mut fill = |values: &mut Aligned<[[T; N]; COUNT]>, rng: &mut Rng| {
        values.0 = std::array::from_fn(|_| std::array::from_fn(|_| T::random(rng)));
    };
    print_floors(
        function,
        feature_set,
        form,
        passes(rng.next_u64(), candidates, empty, &mut fill),
    );
}

/// The two arrays of one row of the key-value family of design decision D18: `COUNT`
/// arrays of `N` keys, each with the array of `N` values that stand beside them.
/// [`Aligned`] keeps every array of either kind inside an object whose first byte sits at
/// the 64-byte boundary that the aligned moves of a listing need (design decision D6), and
/// the arrays of one kind stand back to back at one pointer, which is what the multi form
/// of design decision D17 reads.
#[derive(Clone, Copy)]
#[repr(C)]
pub(crate) struct Pairs<T, C, const N: usize, const COUNT: usize> {
    /// The keys of the pairs.
    pub(crate) keys: Aligned<[[T; N]; COUNT]>,
    /// The values that stand beside the keys.
    pub(crate) values: Aligned<[[C; N]; COUNT]>,
}

/// `empty_pairs` returns the buffer of the key-value family with no values in it: every
/// place of both kinds holds [`Element::zero_one`].
fn empty_pairs<T, C, const N: usize, const COUNT: usize>() -> Pairs<T, C, N, COUNT>
where
    T: Element,
    C: Element,
{
    Pairs {
        keys: Aligned([[T::zero_one(false); N]; COUNT]),
        values: Aligned([[C::zero_one(false); N]; COUNT]),
    }
}

/// `time_pairs` is [`time_values`] for the key-value family of design decision D18: a
/// candidate sorts `N` keys in place and moves every value to the place that the key of
/// the pair takes. The check hands the values the positions of the pairs, which is the one
/// input whose answer names the source of every sorted key, and reads the answer back with
/// [`sortnet_testkit::carried::holds_the_pairs`], the promise of design decision D18. The
/// timed rows draw both kinds at random, because the time of a listing must not depend on
/// how many keys of the row come out equal. `COUNT` is 1 for the aligned form, the pointer
/// form and the parts form, and [`MULTI_COUNT`] for the multi form of design decision D17,
/// where every array of keys is sorted with its own array of values and never with the
/// pairs of another array.
pub(crate) fn time_pairs<T, C, const N: usize, const COUNT: usize>(
    rng: &mut Rng,
    function: &str,
    feature_set: &str,
    form: &str,
    order: Order,
    candidates: &[fn(&mut Pairs<T, C, N, COUNT>)],
) where
    T: Element,
    C: Element + TryFrom<usize>,
{
    eprintln!("{function} {feature_set} {form}");
    for (index, sort) in candidates.iter().enumerate() {
        let mut pairs = empty_pairs::<T, C, N, COUNT>();
        for (keys, values) in pairs.keys.0.iter_mut().zip(pairs.values.0.iter_mut()) {
            for place in keys.iter_mut() {
                *place = T::ordinary(rng);
            }
            *values = carried::indices::<C, N>();
        }
        let drawn = pairs;
        sort(&mut pairs);
        for at in 0..COUNT {
            let (was, now) = (&drawn.keys.0[at], &pairs.keys.0[at]);
            let values = &pairs.values.0[at];
            if !carried::holds_the_pairs(was, now, values, order) {
                panic!(
                    "candidate {index} of {function} at {feature_set} does not keep every \
                     pair of array {at} of {N} values in the {form} form: the keys {now:?} \
                     left beside the values {values:?}, where the keys of {was:?} entered in \
                     the order the positions name"
                );
            }
        }
    }
    let empty = empty_pairs::<T, C, N, COUNT>();
    let mut fill = |pairs: &mut Pairs<T, C, N, COUNT>, rng: &mut Rng| {
        for (keys, values) in pairs.keys.0.iter_mut().zip(pairs.values.0.iter_mut()) {
            *keys = std::array::from_fn(|_| T::random(rng));
            *values = std::array::from_fn(|_| C::random(rng));
        }
    };
    print_floors(
        function,
        feature_set,
        form,
        passes(rng.next_u64(), candidates, empty, &mut fill),
    );
}

/// `passes` returns the repetitions of every candidate. Each candidate sorts the arrays
/// that the row drew, once per pass, in the order of [`pass_order`], so that no candidate
/// is always the first to run. `empty` is a buffer with no values in it, and `fill` draws
/// the values of one generator into a buffer. The generator starts at `seed` for every
/// candidate and every pass, so all candidates sort equal arrays.
fn passes<A: Copy, S: FnMut(&mut A) + Copy>(
    seed: u64,
    candidates: &[S],
    empty: A,
    fill: &mut impl FnMut(&mut A, &mut Rng),
) -> Vec<Vec<f64>> {
    let mut repetitions: Vec<Vec<f64>> = (0..candidates.len())
        .map(|_| Vec::with_capacity(PASSES * REPETITIONS))
        .collect();
    for pass in 0..PASSES {
        for index in pass_order(pass, candidates.len()) {
            let mut sort = candidates[index];
            let mut arrays = Rng::new(seed);
            let mut draw = |values: &mut A, _: &mut Rng| fill(values, &mut arrays);
            let times = timing::throughput(REPETITIONS, empty, &mut draw, &mut sort);
            repetitions[index].extend(times);
        }
    }
    repetitions
}

/// `print_floors` prints one row per candidate, with the floor of its repetitions as
/// [`floor`] trusts them.
fn print_floors(function: &str, feature_set: &str, form: &str, repetitions: Vec<Vec<f64>>) {
    for (index, mut times) in repetitions.into_iter().enumerate() {
        let ns = match floor(&mut times) {
            Floor::Trusted(ns) => ns,
            Floor::Replaced { used, rejected } => {
                eprintln!(
                    "warn: {function} {feature_set} {form} candidate {index}: the fastest of {} \
                     repetitions read {rejected:.3} ns per call, which this code cannot take, \
                     so the row prints {used:.3} ns",
                    times.len(),
                );
                used
            }
        };
        println!("{function},{feature_set},{form},{index},{ns:.3}");
    }
}

#[cfg(test)]
mod tests {
    use sortnet_testkit::{Order, Rng, timing};

    use super::{
        Floor, PASSES, REPETITIONS, RESOLUTION_NS, SortArrays, floor, pass_order, time_values,
    };

    /// Every array of one call holds values of its own, so a candidate of the multi form that
    /// sorts each array and hands the arrays back in another order fails the check.
    #[test]
    #[should_panic(expected = "does not sort array 0 of 8 values in the multi form")]
    fn a_candidate_that_mixes_the_arrays_of_one_call_fails_the_check() {
        let mixes: SortArrays<u32, 8, 2> = |values| {
            for array in values.0.iter_mut() {
                array.sort_unstable();
            }
            values.0.swap(0, 1);
        };
        let mut rng = Rng::new(timing::SEED);
        time_values(
            &mut rng,
            "mixes",
            "none",
            "multi",
            Order::Ascending,
            &[mixes],
        );
    }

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
        for ns in times.iter_mut().skip(SAMPLES * 4 / 5) {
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
        for ns in times.iter_mut().take(SAMPLES / 10) {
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
        for ns in times.iter_mut().take(SAMPLES * 4 / 25) {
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
