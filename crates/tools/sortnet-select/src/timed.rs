//! Times the candidate listings of one function in one form, and keeps the floor of each. The
//! candidate list calls [`time_values`] and [`time_pairs`].

use sortnet_mlir::Aligned;
use sortnet_testkit::{Element, Order, Rng, agree, carried, expected, timing};

/// The arrays the multi form sorts in one call. A call that sorts more arrays of one length
/// spends the time of the call inside one loop, so four arrays ask the question that the form
/// answers (design decision D17).
pub(crate) const MULTI_COUNT: usize = 4;

/// The repetitions of one candidate inside one pass. Design decision D22 lets the
/// measured winner overrule the `llvm-mca` model, and the winner then ships in
/// every sort of that size. `cargo xtask search` starts 16 processes, so a candidate gets
/// 16 times 5 times 32 repetitions, 2,560 in all.
const REPETITIONS: usize = 32;

/// The passes over the candidates of a function. A pass times every candidate
/// once, and [`pass_order`] alternates the candidates from one pass to the next, so that a
/// slow phase of the machine slows every candidate alike.
const PASSES: usize = 5;

/// The factor the floor of a candidate may sit below the middle of the
/// repetitions of the candidate and still be the time of the code.
///
/// The 2,140 rows of `bench/results/xeon-w5-2455x.csv` that time one of our
/// listings never place the middle repetition more than 1.8 times above the
/// fastest one, and their mean ratio is 1.04. Three leaves room for a machine
/// that was busy through part of a candidate and still refuses a reading no sort
/// of the values can take.
const GUARD_FACTOR: f64 = 3.0;

/// The shortest time per call the timer is able to show, in nanoseconds. A timed
/// repetition holds at most [`timing::MAX_CALLS`] calls, and the clock ticks
/// every 100 ns (see [`timing::MIN_REPETITION`]), so a time per call below the
/// two divided means the elapsed of that repetition fell under one tick. No
/// listing comes near the resolution: the fastest floor of the checked-in benchmark rows is
/// 0.983 ns, the two `i8` values at AVX2.
const RESOLUTION_NS: f64 = 100.0 / timing::MAX_CALLS as f64;

/// `floor` returns the time per call to trust as the floor of one candidate,
/// given the repetitions of all the passes of the candidate. The fastest repetition is the floor
/// as long as the code can really take that duration: at least [`RESOLUTION_NS`], and no more than
/// [`GUARD_FACTOR`] below the middle of the repetitions. When the code cannot take the fastest
/// repetition, the middle of the lowest quarter of the repetitions stands in, which a handful of
/// bad readings cannot move, or the middle of all the repetitions when even a quarter of the
/// repetitions read under the resolution. The second value is the fastest repetition when the guard
/// refuses that repetition, for the warning. `times` holds at least one repetition, because every
/// candidate is timed in every pass.
///
/// The floor decides the choice of design decision D22, so a single reading too
/// fast would otherwise hand the function to a network that is not faster.
fn floor(times: &mut [f64]) -> (f64, Option<f64>) {
    times.sort_by(f64::total_cmp);
    let fastest = times[0];
    let middle = timing::middle(times);
    if fastest >= RESOLUTION_NS && fastest * GUARD_FACTOR >= middle {
        return (fastest, None);
    }
    let quarter = times[times.len() / 8];
    let used = if quarter >= RESOLUTION_NS {
        quarter
    } else {
        middle
    };
    (used, Some(fastest))
}

/// `pass_order` returns the candidate indices of pass `pass` of a function that
/// has `candidates` candidates. The pass starts where the earlier pass stopped
/// and wraps around, so every candidate is first in the same number of passes,
/// within one. A slow phase of the machine slows the candidates of one pass
/// alike, and each candidate meets such a phase in the same number of passes
/// (design decision D22).
fn pass_order(pass: usize, candidates: usize) -> impl Iterator<Item = usize> {
    (0..candidates).map(move |step| (pass + step) % candidates)
}

/// One candidate: a sort of `COUNT` arrays of `N` values, one array behind another.
type SortArrays<T, const N: usize, const COUNT: usize> = fn(&mut Aligned<[[T; N]; COUNT]>);

/// `time_values` checks that every candidate of `row` sorts the arrays of one call, and prints
/// one row per candidate. The check draws every array of a call separately, so a candidate that
/// reads or writes the values of another array of the call fails. `COUNT` is 1 for the forms
/// that take one array, and [`MULTI_COUNT`] for the multi form
/// of design decision D17. `row` holds the first three columns of a printed row: the function,
/// the CPU feature set and the form.
pub(crate) fn time_values<T: Element, const N: usize, const COUNT: usize>(
    rng: &mut Rng,
    row: &str,
    order: Order,
    candidates: &[SortArrays<T, N, COUNT>],
) {
    eprintln!("{row}");
    let empty = Aligned([[T::zero_one(false); N]; COUNT]);
    for (index, sort) in candidates.iter().enumerate() {
        let mut values = empty;
        for place in values.0.iter_mut().flatten() {
            *place = T::ordinary(rng);
        }
        let drawn = values;
        sort(&mut values);
        for (at, (was, now)) in drawn.0.iter().zip(&values.0).enumerate() {
            let wanted = expected(was, order);
            assert!(
                agree(now, &wanted),
                "candidate {index} of {row} does not sort array {at} of {N} values:\ninput    {was:?}\nresult   {now:?}\nexpected \
                 {wanted:?}"
            );
        }
    }
    let mut fill = |values: &mut Aligned<[[T; N]; COUNT]>, rng: &mut Rng| {
        values.0 = std::array::from_fn(|_| std::array::from_fn(|_| T::random(rng)));
    };
    print_floors(row, passes(rng.next_u64(), candidates, empty, &mut fill));
}

/// The two arrays of one row of the key-value family of design decision D18: `COUNT`
/// arrays of `N` keys, each with the array of `N` values that stand beside the keys.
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

/// `time_pairs` is [`time_values`] for the key-value family of design decision D18: a
/// candidate sorts `N` keys in place and moves every value to the place that the key of
/// the pair takes. The check hands the values the positions of the pairs, which is the one
/// input whose answer names the source of every sorted key, and reads the answer back with
/// [`sortnet_testkit::carried::holds_the_pairs`], the promise of design decision D18. The
/// timed rows draw both kinds at random, because the time of a listing must not depend on
/// how many keys of the row come out equal. `COUNT` is 1 for the aligned form, the pointer
/// form and the parts form, and [`MULTI_COUNT`] for the multi form of design decision D17,
/// where every array of keys is sorted with the array of values beside the keys and never with the
/// pairs of another array.
pub(crate) fn time_pairs<T, C, const N: usize, const COUNT: usize>(
    rng: &mut Rng,
    row: &str,
    order: Order,
    candidates: &[fn(&mut Pairs<T, C, N, COUNT>)],
) where
    T: Element,
    C: Element + TryFrom<usize>,
{
    eprintln!("{row}");
    let empty = Pairs {
        keys: Aligned([[T::zero_one(false); N]; COUNT]),
        values: Aligned([[C::zero_one(false); N]; COUNT]),
    };
    for (index, sort) in candidates.iter().enumerate() {
        let mut pairs = empty;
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
                    "candidate {index} of {row} does not keep every pair of array {at} of \
                     {N} values: the keys {now:?} \
                     left beside the values {values:?}, where the keys of {was:?} entered in \
                     the order the positions name"
                );
            }
        }
    }
    let mut fill = |pairs: &mut Pairs<T, C, N, COUNT>, rng: &mut Rng| {
        for (keys, values) in pairs.keys.0.iter_mut().zip(pairs.values.0.iter_mut()) {
            *keys = std::array::from_fn(|_| T::random(rng));
            *values = std::array::from_fn(|_| C::random(rng));
        }
    };
    print_floors(row, passes(rng.next_u64(), candidates, empty, &mut fill));
}

/// `passes` returns the repetitions of every candidate. Each candidate sorts the arrays
/// that the row drew, once per pass, in the order of [`pass_order`], so that no candidate
/// is always the first to run. `empty` is a buffer with no values in the buffer, and `fill` draws
/// the values of one generator into a buffer. The generator starts at `seed` for every
/// candidate and every pass, so all candidates sort equal arrays.
fn passes<A: Copy, S: FnMut(&mut A) + Copy>(
    seed: u64,
    candidates: &[S],
    empty: A,
    fill: &mut impl FnMut(&mut A, &mut Rng),
) -> Vec<Vec<f64>> {
    let mut repetitions = vec![Vec::new(); candidates.len()];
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

/// `print_floors` prints one row per candidate, with the floor of the repetitions as
/// [`floor`] trusts the repetitions.
fn print_floors(row: &str, repetitions: Vec<Vec<f64>>) {
    for (index, mut times) in repetitions.into_iter().enumerate() {
        let (ns, rejected) = floor(&mut times);
        if let Some(rejected) = rejected {
            eprintln!(
                "warn: {row} candidate {index}: the fastest of {} repetitions read {rejected:.3} \
                 ns per call, which this code cannot take, so the row prints {ns:.3} ns",
                times.len(),
            );
        }
        println!("{row},{index},{ns:.3}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The arrays of one call hold different values, so a candidate of the multi form that sorts
    /// each array and hands the arrays back in another order fails the check.
    #[test]
    #[should_panic(expected = "candidate 0 of mixes,none,multi does not sort array 0 of 8 values")]
    fn a_candidate_that_mixes_the_arrays_of_one_call_fails_the_check() {
        let mixes: SortArrays<u32, 8, 2> = |values| {
            for array in values.0.iter_mut() {
                array.sort_unstable();
            }
            values.0.swap(0, 1);
        };
        let mut rng = Rng::new(timing::SEED);
        time_values(&mut rng, "mixes,none,multi", Order::Ascending, &[mixes]);
    }

    /// A pass times every candidate once, starts where the pass before stopped, and wraps
    /// around. So the floor of each candidate is the fastest of one number of repetitions, and
    /// a slow phase of the machine slows no candidate more than another.
    #[test]
    fn a_pass_starts_where_the_pass_before_it_stopped() {
        assert_eq!(pass_order(3, 0).count(), 0);
        for count in 1..=4 {
            for pass in 0..PASSES * 2 {
                let first = pass % count;
                let order: Vec<usize> = pass_order(pass, count).collect();
                let expected: Vec<usize> = (first..count).chain(0..first).collect();
                assert_eq!(order, expected, "pass {pass} of {count} candidates");
            }
        }
    }

    /// The fastest repetition is the floor when the machine could take the time: the rest of the
    /// repetitions agree, a part of the repetitions ran in a slow phase, or the sort is as fast as
    /// the fastest row of the checked-in results. The guard refuses a repetition of no time, below
    /// the resolution of the timer, or far below the rest. The floor is then a time that the
    /// repetitions really show, also behind a whole stretch of bad readings.
    #[test]
    fn the_floor_is_the_fastest_time_that_the_code_can_take() {
        const SAMPLES: usize = PASSES * REPETITIONS;
        let below = RESOLUTION_NS / 2.0;
        for (steady, changed, reading, refused, floor_range) in [
            (4.3, 0..0, 0.0, false, 4.29..4.31),
            (4.3, SAMPLES * 4 / 5..SAMPLES, 12.9, false, 4.29..4.31),
            (0.983, 0..0, 0.0, false, 0.98..1.0),
            (4.3, 0..1, 0.0, true, 4.25..4.35),
            (4.3, 0..1, 0.43, true, 4.25..4.35),
            (4.3, 0..1, below, true, 4.25..4.35),
            (4.3, 0..SAMPLES / 10, 0.0, true, 4.25..4.35),
            // The bad readings reach past the lowest quarter, so the middle of all stands in.
            (4.3, 0..SAMPLES * 4 / 25, 0.0, true, 4.29..4.35),
        ] {
            let steps = (0..SAMPLES).map(|step| steady + (step % 5) as f64 * 0.01);
            let mut times: Vec<f64> = steps.collect();
            times[changed.clone()].fill(reading);
            let (ns, rejected) = floor(&mut times);
            assert_eq!(
                rejected,
                refused.then_some(reading),
                "{changed:?} at {reading}"
            );
            assert!(
                floor_range.contains(&ns),
                "{changed:?} at {reading}: {ns} ns"
            );
        }
    }
}
