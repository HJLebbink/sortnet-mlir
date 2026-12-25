//! The timing loop of design decision D9. The benchmark and the dynamic
//! selection of design decision D22 both use the timing loop, so the benchmark and the
//! dynamic selection time code alike.

use std::fmt::Debug;
use std::hint::black_box;
use std::time::{Duration, Instant};

use crate::{Element, Order, Rng};

/// `MIN_REPETITION` is the least duration of one timed repetition. The Windows clock ticks
/// every 100 ns, so the rounding error of a repetition stays under 0.2%. The count of calls
/// a repetition holds is never a number that the caller sets: a block that lasts less than
/// `MIN_REPETITION` sorts the arrays of the block again and again until the block lasts
/// `MIN_REPETITION`.
pub const MIN_REPETITION: Duration = Duration::from_micros(50);

/// `MAX_CALLS` is the most calls in one timed repetition. `MAX_CALLS` bounds the buffer of
/// the throughput mode and the passes that a block makes over the buffer.
pub const MAX_CALLS: usize = 1 << 16;

/// `BLOCK_BYTES` is the number of bytes that one pass of a timed block of the throughput
/// mode holds in arrays, beside the same number of bytes in the arrays that the sort works
/// on. A block of `BLOCK_BYTES` bytes stays within the L2 cache of the core that runs the
/// block, which is where a sort of a few hundred values belongs: a block that reaches past
/// the cache measures the memory controller beside the code, and the block costs a row of
/// the sweep time that no sort of 32 values can pay for.
const BLOCK_BYTES: usize = 256 << 10;

/// The fewest arrays one timed block of the throughput mode sorts. A block of one array
/// leaves the fastest block of a row holding the easiest input that sort was ever given,
/// which says nothing about the code. Sixteen arrays tell a comparison sort of a long
/// slice apart.
const MIN_ARRAYS: usize = 16;

/// `MAX_BLOCK_BYTES` is the most bytes that one timed block of the throughput mode holds,
/// counting the arrays that the block drew once and the arrays that the sort works on. The
/// count of arrays of a block stops at `MAX_BLOCK_BYTES`, so an array larger than 1 MiB is
/// timed over fewer than [`MIN_ARRAYS`] arrays. The largest array that a program of the
/// repository times holds a million values of eight bytes.
const MAX_BLOCK_BYTES: usize = 32 << 20;

/// `arrays_of` returns the count of arrays that one timed block of the throughput mode sorts:
/// as many arrays of `bytes` as [`BLOCK_BYTES`] holds, at least [`MIN_ARRAYS`] arrays,
/// at most [`MAX_CALLS`] arrays, and few enough that the drawn arrays and the arrays that the
/// sort works on stay within [`MAX_BLOCK_BYTES`]. `arrays_of` follows from the size of one
/// array alone, so every implementation of one element type and one length sorts the same
/// count of arrays.
fn arrays_of(bytes: usize) -> usize {
    let bytes = bytes.max(1);
    let count = (BLOCK_BYTES / bytes).clamp(MIN_ARRAYS, MAX_CALLS);
    count.min((MAX_BLOCK_BYTES / (2 * bytes)).max(1))
}

/// `REPETITIONS` is the default number of repetitions of a row. The repetitions of the row
/// are the samples of the row: the fastest sample is the floor of the code, and the spread of the
/// samples is the spread of the row. Another process on the machine can slow every repetition that
/// runs beside the process, which one repetition cannot show. One process streaming 32 MB on any of
/// the twelve cores took the AVX2 sort of 128 `u32` from 80 ns to 190 ns. Design decision D9 asks
/// for five before a choice rests on a time, and `cargo xtask bench -r` asks for more.
pub const REPETITIONS: usize = 5;

/// `SEED` is the seed of the random input. `SEED` is fixed, so two runs time the same input.
/// A test that draws random input takes the seed of `SEED` and prints the seed in the message
/// of the assertion of the test, so a failing run can be repeated (`docs/design-rules.md` rule 12).
/// A benchmark program of `crates/tools/sortnet-bench` starts from `SEED` too, and `--seed` on the
/// command line of the benchmark program names another seed.
pub const SEED: u64 = 0x5EED;

/// `SeedError` says that the text of a seed option is not a seed: the text holds neither a
/// decimal number nor a `0x` hexadecimal one. The message names the option, because that is
/// where a reader meets the words.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("{option} takes a number, decimal or 0x hex, not {text}")]
pub struct SeedError {
    option: String,
    text: String,
}

/// `seed_of` reads the seed of a run out of `text`: a decimal number, or a hexadecimal
/// number that starts with `0x` or `0X`. A benchmark program takes the seed of the run from
/// `--seed <n>` on the command line of the benchmark program, and falls back to [`SEED`] when
/// the option is absent (`docs/design-rules.md` rules 12 and 13). The words that say what a
/// rejected value holds name the option, because the reader meets the option there.
pub fn seed_of(option: &str, text: &str) -> Result<u64, SeedError> {
    let number = match text.strip_prefix("0x").or_else(|| text.strip_prefix("0X")) {
        Some(digits) => u64::from_str_radix(digits, 16),
        None => text.parse(),
    };
    number.map_err(|_| SeedError {
        option: option.to_string(),
        text: text.to_string(),
    })
}

/// `PINNED_CORE` is the logical processor that a timed run pins the run to. `PINNED_CORE` is 2,
/// because Windows sends most interrupts to processor 0, where a timed row would measure the
/// interrupts beside the work of the row. The affinity mask that `cargo xtask bench` passes and
/// the process affinity that a timed program sets for the program are both built from
/// `PINNED_CORE`.
pub const PINNED_CORE: usize = 2;

/// How a measurement calls a sort function (design decision D9).
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// Sort many independent arrays, one after the other. A processor can
    /// overlap one call with the next, as in a loop over many arrays.
    Throughput,
    /// Sort one array again and again in place, so that each call waits for the result of the
    /// preceding call. `Mode::Latency` gives the cost of a single sort, including the load and the
    /// store of the array.
    Latency,
}

impl Mode {
    /// `word` is the name of the mode in the `mode` column of a benchmark row.
    pub fn word(self) -> &'static str {
        match self {
            Mode::Throughput => "throughput",
            Mode::Latency => "latency",
        }
    }

    /// `suits` tells whether the mode times what a library sort of `length` values costs.
    /// `network_limit` is the greatest length that the library sorts with sorting networks
    /// alone. The time of a longer sort depends on the input, and the latency mode sorts an
    /// array that the call before already left sorted, so only the throughput mode times a
    /// longer sort.
    pub fn suits(self, length: usize, network_limit: usize) -> bool {
        match self {
            Mode::Throughput => true,
            Mode::Latency => length <= network_limit,
        }
    }
}

/// `throughput` returns the time per call, in nanoseconds, of each of `repetitions` timed
/// blocks that sort many independent arrays. `empty` is one array with no values, `draw`
/// writes the values of one generator into one array, and `sort` is the code timed. A processor
/// can overlap one call with the next, as in a loop over many arrays. `sort` is an `FnMut`
/// because `sort` holds the scratch array that the row made once, which is what keeps the
/// zeroing of a large scratch array out of the timed code.
///
/// The row draws the arrays of the row once, from a generator that [`SEED`] seeds, and every block
/// sorts the drawn arrays, so the fastest block of the row is one work done with the least
/// disturbance, and not the easiest input that the sort was ever given. Two implementations of
/// one element type and one length draw the same arrays from the same seed. The count of arrays
/// comes from `arrays_of`, so the count is the same for both implementations too. A block that
/// lasts less than [`MIN_REPETITION`] copies the drawn arrays over the arrays that the sort works
/// on and sorts the arrays again, outside the timed time of every pass, until the block lasts
/// that long, which keeps the 100 ns ticks of the clock a rounding error and every pass sorting
/// the same arrays.
pub fn throughput<A: Copy>(
    repetitions: usize,
    empty: A,
    draw: &mut impl FnMut(&mut A, &mut Rng),
    sort: &mut impl FnMut(&mut A),
) -> Vec<f64> {
    let arrays = arrays_of(size_of::<A>());
    let mut drawn = vec![empty; arrays];
    let mut rng = Rng::new(SEED);
    for array in drawn.iter_mut() {
        draw(array, &mut rng);
    }
    let mut working = vec![empty; arrays];
    let mut passes = 1;
    while arrays * passes < MAX_CALLS && block(&mut working, &drawn, passes, sort) < MIN_REPETITION
    {
        passes *= 2;
    }
    let calls = (arrays * passes) as f64;
    (0..repetitions)
        .map(|_| block(&mut working, &drawn, passes, sort).as_secs_f64() * 1e9 / calls)
        .collect()
}

/// `block` sorts every array of `working` `passes` times and returns the time of the sorts.
/// Before every pass the `drawn` arrays are copied over `working`, outside the timed time, which
/// is what keeps a pass sorting the arrays that the row drew and not the arrays that the preceding
/// pass left sorted.
fn block<A: Copy>(
    working: &mut [A],
    drawn: &[A],
    passes: usize,
    sort: &mut impl FnMut(&mut A),
) -> Duration {
    let mut elapsed = Duration::ZERO;
    for _ in 0..passes {
        working.copy_from_slice(drawn);
        elapsed += many(working, sort);
    }
    elapsed
}

/// `many` returns the time to sort every array of `buffer` once.
fn many<A>(buffer: &mut [A], sort: &mut impl FnMut(&mut A)) -> Duration {
    let buffer = black_box(buffer);
    let start = Instant::now();
    for values in buffer.iter_mut() {
        sort(values);
    }
    let elapsed = start.elapsed();
    black_box(buffer);
    elapsed
}

/// `latency` returns the time per call, in nanoseconds, of each of `repetitions` timed blocks
/// that sort one array again and again in place. Each call then waits for the result of the
/// preceding call, so `latency` gives the cost of a single sort, with the load and the store of
/// the array. `draw` writes the values of one generator into the array before every block, outside
/// the timed time.
pub fn latency<A: Copy>(
    repetitions: usize,
    empty: A,
    draw: &mut impl FnMut(&mut A, &mut Rng),
    sort: &mut impl FnMut(&mut A),
) -> Vec<f64> {
    let mut values = empty;
    let mut rng = Rng::new(SEED);
    let mut calls = 1;
    while calls < MAX_CALLS && again(&mut values, calls, &mut rng, draw, sort) < MIN_REPETITION {
        calls *= 2;
    }
    (0..repetitions)
        .map(|_| again(&mut values, calls, &mut rng, draw, sort).as_secs_f64() * 1e9 / calls as f64)
        .collect()
}

/// `timed` returns the time per call, in nanoseconds, of each of `repetitions` timed blocks
/// of `sort` in `mode`, which says whether a block sorts many independent arrays or one array
/// again and again in place (design decision D9). `empty` is one array with no values, and `draw`
/// writes the values of one generator into one array before every block, outside the timed time.
/// A row of a program times one mode and prints the report of the row.
pub fn timed<A: Copy>(
    repetitions: usize,
    mode: Mode,
    empty: A,
    draw: &mut impl FnMut(&mut A, &mut Rng),
    sort: &mut impl FnMut(&mut A),
) -> Vec<f64> {
    match mode {
        Mode::Throughput => throughput(repetitions, empty, draw, sort),
        Mode::Latency => latency(repetitions, empty, draw, sort),
    }
}

/// `again` draws `values` with `rng`, untimed, and returns the time to sort `values` `calls`
/// times. A sorting network runs the same instructions on sorted and on unsorted input, so the
/// calls after the first cost the same as the first call.
fn again<A>(
    values: &mut A,
    calls: usize,
    rng: &mut Rng,
    draw: &mut impl FnMut(&mut A, &mut Rng),
    sort: &mut impl FnMut(&mut A),
) -> Duration {
    draw(values, rng);
    let values = black_box(values);
    let start = Instant::now();
    for _ in 0..calls {
        sort(values);
    }
    let elapsed = start.elapsed();
    black_box(values);
    elapsed
}

/// `REPORT_SPREAD` is the factor from which a row says out loud how far apart the repetitions of
/// the row were, because a machine that was busy throughout cannot be trusted.
pub const REPORT_SPREAD: f64 = 1.25;

/// The factor from which the mean of several processes lies too far above the middle process
/// to stand for the time of the code.
pub const MEAN_ABOVE_MIDDLE: f64 = 1.03;

/// What a row says about the times of the row. A program reports one time per repetition,
/// and `cargo xtask bench` reports one time per process, the fastest repetition of the
/// process (design decision D9).
#[derive(Clone, Copy, Debug)]
pub struct Report {
    /// The fastest time.
    pub fastest: f64,
    /// The middle time.
    pub middle: f64,
    /// The mean of the times.
    pub mean: f64,
    /// The sample standard deviation of the times.
    pub sd: f64,
    /// The slowest divided by the fastest.
    pub spread: f64,
}

impl Report {
    /// `of` sorts `times`, which holds one time at least, and returns the report of the
    /// times. The deviation of a single time is not a number, because a deviation of 0 would
    /// say that several times agree.
    pub fn of(times: &mut [f64]) -> Report {
        times.sort_by(f64::total_cmp);
        let fastest = times[0];
        let mean = times.iter().sum::<f64>() / times.len() as f64;
        let squares: f64 = times.iter().map(|time| (time - mean) * (time - mean)).sum();
        let degrees = times.len() - 1;
        Report {
            fastest,
            middle: middle(times),
            mean,
            sd: (squares / degrees as f64).sqrt(),
            spread: times[times.len() - 1] / fastest,
        }
    }

    /// `busy` tells whether the repetitions of the row differ by more than
    /// [`REPORT_SPREAD`], so that the machine was busy while the row ran and the row says
    /// nothing about the code.
    pub fn busy(&self) -> bool {
        self.spread > REPORT_SPREAD
    }

    /// `unsteady` is [`Report::busy`] for a report that holds one time per process. One slow
    /// process among many moves neither the fastest nor the middle process, so the slowest
    /// process decides nothing. A mean that lies more than [`MEAN_ABOVE_MIDDLE`] above the
    /// middle describes the slow processes and not the code.
    pub fn unsteady(&self) -> bool {
        self.middle > REPORT_SPREAD * self.fastest || self.mean > MEAN_ABOVE_MIDDLE * self.middle
    }
}

/// `mean_and_sd` returns the cell of a time in a table: the mean and the sample standard
/// deviation of the repetitions, each with two decimals, as in `6.09 ± 0.03`.
pub fn mean_and_sd(mean: f64, sd: f64) -> String {
    format!("{mean:.2} ± {sd:.2}")
}

/// `middle` returns the middle value of `sorted`, which holds one value at least, in
/// ascending order. Between two middle values `middle` returns the mean of the two.
pub fn middle(sorted: &[f64]) -> f64 {
    let half = sorted.len() / 2;
    if sorted.len().is_multiple_of(2) {
        (sorted[half - 1] + sorted[half]) / 2.0
    } else {
        sorted[half]
    }
}

/// `report` returns [`Report::of`] for the nanosecond `times` of one row. `report` warns on
/// standard error when the spread passes [`REPORT_SPREAD`], because a row from a busy
/// machine cannot be trusted. `row` names the row in the warning, and `mode` names the
/// measurement. A program with one mode passes an empty `mode`, which leaves the word out.
pub fn report(times: &mut [f64], row: &str, mode: &str) -> Report {
    let report = Report::of(times);
    if report.busy() {
        let row = format!("{row} {mode}");
        eprintln!(
            "warn: {}: the repetitions of this row differ by a factor of \
             {:.2}, so the machine was busy",
            row.trim_end(),
            report.spread
        );
    }
    report
}

/// `CheckError` holds the input a sort did not sort, the answer the sort gave, and the
/// answer the reference sort gave, so that the failing run can be repeated (rule 11 of
/// `docs/design-rules.md`).
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("input    {input:?}\nresult   {answer:?}\nexpected {expected:?}")]
pub struct CheckError<T: Debug> {
    /// The values the check drew for the run.
    pub input: Vec<T>,
    /// What the sort under the check answered.
    pub answer: Vec<T>,
    /// What the reference sort answered.
    pub expected: Vec<T>,
}

/// `check` draws `length` ordinary random values, sorts the values with `sort` and fails when
/// the answer differs from the reference sort in `order`, because the time of a wrong sort means
/// nothing. `sort` takes an array of `N` values, the form that a fixed-size listing takes, so a
/// run that sorts whole arrays passes `N` and a row of one length passes that length. Only the
/// first `length` values are drawn and only the first `length` values are compared; the places
/// behind the first `length` values hold [`Element::zero_one`], so a listing that reads the places
/// can answer with a value that no reference sort produced. On ordinary values every
/// implementation agrees with the reference sort; the execution checks of the `sortnet` crate
/// cover the edge values.
pub fn check<T: Element, const N: usize>(
    rng: &mut Rng,
    order: Order,
    length: usize,
    sort: impl FnOnce([T; N]) -> [T; N],
) -> Result<(), CheckError<T>> {
    assert!(length <= N, "an array of {N} holds no {length} values");
    let mut array = [T::zero_one(false); N];
    for place in array[..length].iter_mut() {
        *place = T::ordinary(rng);
    }
    let input = array[..length].to_vec();
    let expected = crate::expected(&input, order);
    let answer = sort(array)[..length].to_vec();
    if crate::agree(&answer, &expected) {
        Ok(())
    } else {
        Err(CheckError {
            input,
            answer,
            expected,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Between two middle values stands the mean of the two.
    #[test]
    fn the_middle_of_an_even_count_lies_between_the_two_middle_values() {
        assert_eq!(middle(&[1.0, 2.0, 4.0]), 2.0);
        assert_eq!(middle(&[1.0, 2.0, 3.0, 4.0]), 2.5);
    }

    /// A report describes the times in whatever order the times come. The deviation of a
    /// single time is not a number, so a reader of the row can tell the single time from
    /// times that agree.
    #[test]
    fn a_report_describes_its_times() {
        let report = Report::of(&mut [4.0, 1.0, 1.0]);
        assert_eq!(
            (report.fastest, report.middle, report.mean),
            (1.0, 1.0, 2.0)
        );
        assert!((report.sd - 3f64.sqrt()).abs() < 1e-12, "{report:?}");
        assert_eq!(report.spread, 4.0);
        assert_eq!(Report::of(&mut [7.0, 7.0]).sd, 0.0);
        assert!(Report::of(&mut [7.0]).sd.is_nan());
    }

    /// One slow process among many leaves a row steady while the mean stays near the middle.
    /// A slow process that moves the mean, and a middle far above the fastest process, both
    /// make the row unsteady.
    #[test]
    fn a_row_of_processes_is_unsteady_when_the_mean_or_the_middle_moves() {
        let mut times = [10.0; 16];
        assert!(!Report::of(&mut times).unsteady());
        times[15] = 13.0;
        let report = Report::of(&mut times);
        assert!(report.busy() && !report.unsteady(), "{report:?}");
        times[15] = 20.0;
        assert!(Report::of(&mut times).unsteady());
        let mut half = [10.0, 13.0, 13.0, 13.0];
        assert!(Report::of(&mut half).unsteady());
    }

    /// Each mode returns one time per repetition, and no time is negative or
    /// not a number. A time is one call, not one block, so the time of a call of
    /// four values stays well under a microsecond.
    #[test]
    fn each_mode_returns_one_time_per_repetition() {
        let mut draw = |values: &mut [u32; 4], rng: &mut Rng| {
            *values = std::array::from_fn(|_| rng.next_u64() as u32)
        };
        let mut sort = |values: &mut [u32; 4]| values.sort_unstable();
        let times = throughput(3, [0; 4], &mut draw, &mut sort);
        assert_eq!(times.len(), 3);
        assert!(times.iter().all(|&ns| ns.is_finite() && ns >= 0.0));
        assert!(
            times.iter().all(|&ns| ns < 1_000.0),
            "one call of four values took {times:?} ns"
        );
        assert_eq!(latency(2, [0; 4], &mut draw, &mut sort).len(), 2);
    }

    /// `timed` sends each mode to the calls of the mode: a call of the throughput mode sorts an
    /// array that the draw filled, and a call of the latency mode sorts what the preceding call
    /// left in the array of the latency mode.
    #[test]
    fn timed_gives_each_mode_the_calls_of_that_mode() {
        const MARKER: u32 = 0xA5A5_A5A5;
        for (mode, sorts_again) in [(Mode::Throughput, false), (Mode::Latency, true)] {
            let mut marked = false;
            let mut draw = |values: &mut [u32; 4], _: &mut Rng| *values = [1; 4];
            let mut sort = |values: &mut [u32; 4]| {
                marked |= values[0] == MARKER;
                values[0] = MARKER;
            };
            assert_eq!(timed(1, mode, [0; 4], &mut draw, &mut sort).len(), 1);
            assert_eq!(marked, sorts_again, "{}", mode.word());
        }
    }

    /// `seen` returns every array that a row of three blocks hands to `sort`. An array of
    /// 1,024 values is long enough that one call takes some time, and short enough to copy a
    /// block of arrays around.
    fn seen(sort: fn(&mut [u32; 1024])) -> Vec<Vec<u32>> {
        let mut seen = Vec::new();
        let mut draw = |values: &mut [u32; 1024], rng: &mut Rng| {
            *values = std::array::from_fn(|_| u32::random(rng));
        };
        throughput(3, [0; 1024], &mut draw, &mut |values: &mut [u32; 1024]| {
            seen.push(values.to_vec());
            sort(values);
        });
        seen
    }

    /// Every block of a row sorts the arrays that the block before sorted, which is what
    /// makes the fastest block of a row the quietest block of one work and not the block that
    /// drew the easiest input. The arrays of a block all differ, so no easy array sets the
    /// floor of a row. Two implementations of one element type and one length receive equal
    /// arrays, so a row of one implementation answers for the other.
    #[test]
    fn every_block_of_every_implementation_sorts_the_same_arrays() {
        let arrays = arrays_of(size_of::<[u32; 1024]>());
        let mut drawn: Vec<Vec<u32>> = Vec::new();
        for sort in [
            |_: &mut [u32; 1024]| {},
            |values: &mut [u32; 1024]| values.sort_unstable(),
        ] {
            let seen = seen(sort);
            if drawn.is_empty() {
                drawn = seen[..arrays].to_vec();
            }
            assert!(seen.len() >= 3 * arrays, "{} arrays", seen.len());
            assert!(seen.chunks(arrays).all(|pass| pass == drawn));
        }
        drawn.sort_unstable();
        drawn.dedup();
        assert_eq!(drawn.len(), arrays);
    }

    /// No block of any array size holds more bytes than [`MAX_BLOCK_BYTES`], holds no array at
    /// all, or holds more calls than [`MAX_CALLS`]. A block of an array small enough to stay well
    /// within the limit holds at least [`MIN_ARRAYS`] arrays.
    #[test]
    fn a_block_holds_no_more_bytes_than_one_block_may_hold() {
        for bytes in [1usize, 64, 2048, 4096, 1 << 20, 8 << 20] {
            let arrays = arrays_of(bytes);
            assert!(arrays >= 1, "{bytes} bytes held no array");
            assert!(arrays <= MAX_CALLS, "{bytes} bytes held {arrays} arrays");
            assert!(
                2 * arrays * bytes <= MAX_BLOCK_BYTES,
                "{bytes} bytes held {arrays} arrays, which is more bytes than one block \
                 may hold"
            );
            if 2 * MIN_ARRAYS * bytes <= MAX_BLOCK_BYTES {
                assert!(arrays >= MIN_ARRAYS, "{bytes} bytes held {arrays} arrays");
            }
        }
    }

    /// A sort that sorts passes the check, in both orders, and a sort that returns the input of
    /// the sort unchanged fails the check.
    #[test]
    fn the_check_tells_a_sort_from_a_copy() {
        let mut rng = Rng::new(2);
        let ascending = |mut values: [u32; 8]| {
            values.sort_unstable();
            values
        };
        let descending = |mut values: [u32; 8]| {
            values.sort_unstable_by(|a, b| b.cmp(a));
            values
        };
        assert!(check(&mut rng, Order::Ascending, 8, ascending).is_ok());
        assert!(check(&mut rng, Order::Descending, 8, descending).is_ok());
        assert!(check(&mut rng, Order::Ascending, 8, |values: [u32; 8]| values).is_err());
    }

    /// The check reads the `length` values that a sort is asked for and nothing else: a sort of
    /// four values that fills the four places behind the `length` values with the choice of the
    /// sort still passes, and a sort that leaves a wanted value behind fails.
    #[test]
    fn the_check_reads_the_length_it_is_given_and_no_further() {
        let mut rng = Rng::new(2);
        let four = |mut values: [u32; 8]| {
            values[..4].sort_unstable();
            values
        };
        assert!(check(&mut rng, Order::Ascending, 4, four).is_ok());
        assert!(
            check(&mut rng, Order::Ascending, 4, |mut values: [u32; 8]| {
                values[..4].sort_unstable();
                values[..4].swap(0, 3);
                values
            })
            .is_err()
        );
    }

    /// The two modes keep the words the `mode` column of a results row holds,
    /// because `cargo xtask bench` compares a new row against a stored one by that
    /// column.
    #[test]
    fn the_two_modes_are_named_as_the_results_file_keeps_them() {
        assert_eq!(Mode::Throughput.word(), "throughput");
        assert_eq!(Mode::Latency.word(), "latency");
    }

    /// A library sort above the network limit has no latency row, because the row would time
    /// a sorted array.
    #[test]
    fn the_latency_mode_ends_at_the_network_limit_of_a_library() {
        assert!(Mode::Latency.suits(256, 256));
        assert!(!Mode::Latency.suits(257, 256));
        assert!(Mode::Throughput.suits(257, 256));
    }
}
