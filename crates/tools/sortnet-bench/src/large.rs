//! Times the block-and-merge sort of a large array: sort blocks with the
//! generated sorts, then merge the sorted runs. The question is how fast
//! networks sort 1,000 to 10,000 values against Rust's `sort_unstable` and
//! Intel's x86-simd-sort.
//!
//! Every scheme sorts blocks of 128, 256 or 512 values with the generated
//! AVX-512 sort of that size, then merges the sorted runs pairwise from the
//! bottom up until one run is left. Two merges are measured:
//!
//! - `branchless-merge`: the scalar merge of two runs, where each value is
//!   chosen by a compare and a conditional move, and each cursor moves by the
//!   compare, so the loop holds no data-dependent branch.
//! - `network-merge`: `window` values at a time, taken as the smallest
//!   `window` of the `2 * window` values that the two runs hold ahead of their
//!   cursors. The generated sort of `2 * window` values finds them, and it is a
//!   merge network over two sorted parts.
//!
//! A third row, `blocks-only`, times the block sort on its own. It is not a
//! sort: it says what the blocks cost before any merge.
//!
//! The method is that of the benchmark program (design decision D9, see
//! `bench/README.md`): one timed batch lasts at least 50 microseconds, a
//! measurement keeps the fastest of its batches, and a row keeps the fastest of
//! five measurements. A batch sorts many independent arrays, every one filled
//! with fresh random values before the batch, so each timed sort sees unsorted
//! input. Every row is checked against `sort_unstable` before it is timed.
//!
//! Arguments:
//!
//! - `--filter REGEX` times only the rows whose scheme name matches `REGEX`, a
//!   case-insensitive regular expression.
//! - `--repetitions N` sets how many batches each measurement times.
//! - `--seed N` draws the random input of every row from the seed `N`, a decimal number
//!   or a hexadecimal one that starts with `0x`. A run without the option draws from
//!   `SEED`, so two runs of one command sort the same input.
//!
//! Every row here is code for x86-64 with AVX-512: the generated sorts of the
//! blocks and the candidates, and the AVX-512 build of x86-simd-sort. Another
//! architecture compiles none of that code, so `bin/large.rs` holds the one gate
//! naming this module, beside the fallback `main` for such an architecture.

use std::process::ExitCode;

use std::hint::black_box;
use std::time::Instant;

use sortnet_mlir::{Aligned, Avx512, SortElement};
use sortnet_testkit::timing;
use sortnet_testkit::{Element, Rng};

use xss::{Xss, XssElement};

// The module is the shared x86-simd-sort interface of rule 10. It also declares
// the key-value and the argsort entry points, which the rows of this program
// never call but `main.rs` does, so they are not dead code here.
#[allow(dead_code, unsafe_code)]
#[path = "xss.rs"]
mod xss;

/// The `--filter` and `--repetitions` loop, the pattern that reads a row name, and
/// the words of a run whose line does not parse, which every program of this crate
/// includes beside its own. The rows of this program are AVX-512 code, so elsewhere
/// there is no run to parse a line for.
#[path = "args.rs"]
mod args;

/// The number of values in an array that a row sorts.
const SIZES: [usize; 4] = [1_000, 2_000, 5_000, 10_000];

/// The block sizes a row sorts, in values. Each is a generated sort.
const BLOCKS: [usize; 3] = [128, 256, 512];

/// The windows the network merge produces at a time, in values. The merge sorts
/// twice the window with a generated network.
const WINDOWS: [usize; 3] = [16, 32, 64];

/// The default number of timed batches per measurement.
const REPETITIONS: usize = 500;

/// How many measurements a row makes, of which it keeps the fastest (design
/// decision D9).
const ATTEMPTS: usize = 5;

/// The most independent arrays in one batch.
const MAX_ARRAYS: usize = 64;

/// The bytes of array and scratch data one batch may hold. A batch stays in the
/// L2 cache of the pinned core, so a row measures an array in cache.
const MEMORY_BUDGET: usize = 4 << 20;

/// The element types of the experiment, with the generated sorts they need.
trait Large: Element + Ord + SortElement + XssElement {
    /// The name of the type in the report.
    const NAME: &'static str;

    /// `last` returns the value that sorts behind every other value of the
    /// type: its maximum. The block sort writes it into the places that a
    /// partial block has over, and `Array::fill` writes it behind the values.
    fn last() -> Self;

    /// `sort_block_128`, `sort_block_256` and `sort_block_512` sort one block
    /// of that many values with the generated AVX-512 sort of the size.
    fn sort_block_128(cpu: Avx512, values: &mut Aligned<[Self; 128]>);
    /// `sort_block_256` sorts one block of 256 values.
    fn sort_block_256(cpu: Avx512, values: &mut Aligned<[Self; 256]>);
    /// `sort_block_512` sorts one block of 512 values.
    fn sort_block_512(cpu: Avx512, values: &mut Aligned<[Self; 512]>);

    /// `sort_candidates_32`, `sort_candidates_64` and `sort_candidates_128`
    /// sort the candidates of a network merge whose window is half the size.
    fn sort_candidates_32(cpu: Avx512, values: &mut Aligned<[Self; 32]>);
    /// `sort_candidates_64` sorts 64 candidates.
    fn sort_candidates_64(cpu: Avx512, values: &mut Aligned<[Self; 64]>);
    /// `sort_candidates_128` sorts 128 candidates.
    fn sort_candidates_128(cpu: Avx512, values: &mut Aligned<[Self; 128]>);
}

impl Large for u32 {
    const NAME: &'static str = "u32";

    fn last() -> Self {
        <Self>::MAX
    }

    fn sort_block_128(cpu: Avx512, values: &mut Aligned<[Self; 128]>) {
        cpu.sort_u32_128_asc(values);
    }
    fn sort_block_256(cpu: Avx512, values: &mut Aligned<[Self; 256]>) {
        cpu.sort_u32_256_asc(values);
    }
    fn sort_block_512(cpu: Avx512, values: &mut Aligned<[Self; 512]>) {
        cpu.sort_u32_512_asc(values);
    }
    fn sort_candidates_32(cpu: Avx512, values: &mut Aligned<[Self; 32]>) {
        cpu.sort_u32_32_asc(values);
    }
    fn sort_candidates_64(cpu: Avx512, values: &mut Aligned<[Self; 64]>) {
        cpu.sort_u32_64_asc(values);
    }
    fn sort_candidates_128(cpu: Avx512, values: &mut Aligned<[Self; 128]>) {
        cpu.sort_u32_128_asc(values);
    }
}

impl Large for u64 {
    const NAME: &'static str = "u64";

    fn last() -> Self {
        <Self>::MAX
    }

    fn sort_block_128(cpu: Avx512, values: &mut Aligned<[Self; 128]>) {
        cpu.sort_u64_128_asc(values);
    }
    fn sort_block_256(cpu: Avx512, values: &mut Aligned<[Self; 256]>) {
        cpu.sort_u64_256_asc(values);
    }
    fn sort_block_512(cpu: Avx512, values: &mut Aligned<[Self; 512]>) {
        cpu.sort_u64_512_asc(values);
    }
    fn sort_candidates_32(cpu: Avx512, values: &mut Aligned<[Self; 32]>) {
        cpu.sort_u64_32_asc(values);
    }
    fn sort_candidates_64(cpu: Avx512, values: &mut Aligned<[Self; 64]>) {
        cpu.sort_u64_64_asc(values);
    }
    fn sort_candidates_128(cpu: Avx512, values: &mut Aligned<[Self; 128]>) {
        cpu.sort_u64_128_asc(values);
    }
}

/// The code that builds and reads the aligned buffers a scheme works on. This
/// is the only module of this program that uses `unsafe`, as
/// `docs/design-rules.md` rule 10 asks.
#[allow(unsafe_code)]
mod aligned {
    use sortnet_mlir::Aligned;

    /// `blocks` returns `count` blocks of `B` values each, every value `zero`,
    /// in one allocation that the generated sort can read.
    pub(super) fn blocks<T: Copy, const B: usize>(count: usize, zero: T) -> Box<[Aligned<[T; B]>]> {
        assert!(
            (B * size_of::<T>()).is_multiple_of(64),
            "a block of {B} values of {} does not fill a whole number of 64-byte lines",
            std::any::type_name::<T>()
        );
        (0..count).map(|_| Aligned([zero; B])).collect()
    }

    /// `flat` returns the values of `blocks` as one slice. The blocks of one
    /// `Box` slice lie end to end, and each begins at a 64-byte boundary, so
    /// the values are one aligned array.
    pub(super) fn flat<T, const B: usize>(blocks: &mut [Aligned<[T; B]>]) -> &mut [T] {
        assert!(
            (B * size_of::<T>()).is_multiple_of(64),
            "a block of {B} values of {} does not fill a whole number of 64-byte lines",
            std::any::type_name::<T>()
        );
        // SAFETY: the blocks are the elements of one slice, so they lie end to
        // end, and each holds B values of T and begins at a 64-byte boundary,
        // which `blocks` checked when it built them. The slice spans exactly
        // `blocks.len() * B` values.
        unsafe { std::slice::from_raw_parts_mut(blocks.as_mut_ptr().cast::<T>(), blocks.len() * B) }
    }

    /// `block` returns the `B` values as the aligned block the generated sort
    /// asks for.
    pub(super) fn block<T, const B: usize>(values: &mut [T]) -> &mut Aligned<[T; B]> {
        assert_eq!(values.len(), B);
        assert!(
            (B * size_of::<T>()).is_multiple_of(64),
            "a block of {B} values of {} does not fill a whole number of 64-byte lines",
            std::any::type_name::<T>()
        );
        assert!(
            (values.as_ptr() as usize).is_multiple_of(64),
            "a block does not start at a 64-byte boundary"
        );
        // SAFETY: `Aligned` is a `repr(C, align(64))` newtype of the array, so
        // the two types have the same layout. The values number B and start at
        // a 64-byte boundary, which is what the generated sort of B values asks
        // for (`docs/design-rules.md` rule 3: the alignment and the length are
        // both part of the type it receives).
        unsafe { &mut *values.as_mut_ptr().cast::<Aligned<[T; B]>>() }
    }
}

/// What a row checks before it times a scheme.
#[derive(Clone, Copy)]
enum Check {
    /// The result is one sorted run, as `sort_unstable` leaves it.
    Sorted,
    /// Every block of the given width is sorted, which is all that the block
    /// sort by itself delivers.
    Blocks { block: usize },
}

/// One row of the report.
struct Row {
    element: &'static str,
    size: usize,
    scheme: &'static str,
    block: usize,
    window: usize,
    min_ns: f64,
    median_ns: f64,
}

/// One array a scheme sorts: two aligned buffers of `cap` values each, of which
/// a scheme uses the first `size`.
struct Array<T, const B: usize> {
    values: Box<[Aligned<[T; B]>]>,
    scratch: Box<[Aligned<[T; B]>]>,
}

impl<T, const B: usize> Array<T, B> {
    /// `new` returns a buffer pair of `cap` values each, every value `zero`.
    /// `cap` is a multiple of `B`.
    fn new(cap: usize, zero: T) -> Self
    where
        T: Copy,
    {
        assert_eq!(
            cap % B,
            0,
            "{cap} values is not a whole number of blocks of {B}"
        );
        Self {
            values: aligned::blocks::<T, B>(cap / B, zero),
            scratch: aligned::blocks::<T, B>(cap / B, zero),
        }
    }
}

impl<T: Large, const B: usize> Array<T, B> {
    /// `space` returns the values of the value buffer as one aligned slice. Only
    /// the tests call it, because a timed row reaches its buffer through
    /// `timed_batches`.
    #[cfg(test)]
    fn space(&mut self) -> &mut [T] {
        aligned::flat::<T, B>(&mut self.values)
    }

    /// `fill` writes fresh random values into the first `size` places of the
    /// value buffer and the value that sorts last behind them, so that the
    /// places a partial block has over hold only padding.
    fn fill(&mut self, size: usize, cap: usize, rng: &mut Rng, ordinary: bool) {
        let values = aligned::flat::<T, B>(&mut self.values);
        assert_eq!(values.len(), cap, "the buffer holds cap values");
        let last = T::last();
        for (index, place) in values.iter_mut().enumerate() {
            *place = if index < size {
                if ordinary {
                    T::ordinary(rng)
                } else {
                    T::random(rng)
                }
            } else {
                last
            };
        }
    }
}

/// The settings of a run, its random generator, and the rows it measured.
struct Bench {
    /// The `--filter` pattern and the `--repetitions` count, read from the command
    /// line by the module every program of this crate shares.
    args: args::Args,
    rng: Rng,
    rows: Vec<Row>,
}

impl Bench {
    /// `baseline_row` times a sort of a whole array that needs no scratch. The
    /// baselines are timed as one array, which is how a caller uses them.
    fn baseline_row<T: Large>(
        &mut self,
        size: usize,
        scheme: &'static str,
        sort: impl Fn(&mut [T]),
    ) {
        if !self.args.selects(scheme) {
            return;
        }
        eprintln!("{scheme} {}", T::NAME);
        let mut rng = std::mem::replace(&mut self.rng, Rng::new(self.args.seed));
        let mut values = random_values(&mut rng, size);
        let input = values.clone();
        let mut expected = values.clone();
        T::reference(&mut expected);
        let mut check = values.clone();
        sort(&mut check);
        let same = check.iter().zip(&expected).all(|(a, b)| T::same(*a, *b));
        assert!(
            same,
            "{scheme} does not sort {size} {}:\ninput  {input:?}\nresult {check:?}",
            T::NAME
        );
        let mut best: Option<timing::Report> = None;
        let mut slowest = f64::MIN;
        for _ in 0..ATTEMPTS {
            let mut times = Vec::with_capacity(self.args.repetitions);
            for _ in 0..self.args.repetitions {
                fill_values(&mut values, size, &mut rng);
                let array = black_box(&mut *values);
                let start = Instant::now();
                sort(array);
                times.push(start.elapsed().as_secs_f64() * 1e9);
                black_box(array);
            }
            let measured = timing::report(&mut times, &format!("{} {size} {scheme}", T::NAME), "");
            slowest = slowest.max(measured.fastest);
            if best.is_none_or(|row| measured.fastest < row.fastest) {
                best = Some(measured);
            }
        }
        let best = best.expect("every attempt of a row times at least one batch");
        let median_ns = best.middle;
        print_row(T::NAME, size, scheme, 0, 0, best.fastest, median_ns);
        self.rows.push(Row {
            element: T::NAME,
            size,
            scheme,
            block: 0,
            window: 0,
            min_ns: best.fastest,
            median_ns,
        });
        let spread = slowest / best.fastest;
        if spread > timing::REPORT_SPREAD {
            eprintln!(
                "warn: {} {size} {scheme}: the attempts of this row differ by a factor of \
                 {spread:.2}, so the machine was busy",
                T::NAME
            );
        }
        self.rng = rng;
    }

    /// `row` checks `sort` on arrays of `size` values, times it, and prints the
    /// row. It is never inlined, so that each scheme's timing loop compiles as
    /// a small function of its own.
    #[inline(never)]
    fn row<T: Large, const B: usize>(
        &mut self,
        size: usize,
        scheme: &'static str,
        block: usize,
        window: usize,
        check: Check,
        sort: impl Fn(&mut [T], &mut [T]),
    ) {
        if !self.args.selects(scheme) {
            return;
        }
        let cap = size.div_ceil(B) * B;
        let repetitions = self.args.repetitions;
        eprintln!("{scheme} block={block} window={window} {}", T::NAME);
        let mut rng = std::mem::replace(&mut self.rng, Rng::new(self.args.seed));
        self.check::<T, B>(size, cap, scheme, check, &sort, &mut rng);
        let mut probe = Array::<T, B>::new(cap, T::zero_one(false));
        probe.fill(size, cap, &mut rng, false);
        let estimate = time_of_one_sort(&mut probe, &sort);
        let wanted = (timing::MIN_REPETITION.as_nanos() as f64 / estimate.max(1.0)).ceil() as usize;
        let budget = MEMORY_BUDGET / (2 * cap * size_of::<T>()).max(1);
        let arrays = wanted.clamp(1, MAX_ARRAYS).min(budget.max(1));
        let mut arrays: Vec<Array<T, B>> = (0..arrays)
            .map(|_| {
                let mut array = Array::<T, B>::new(cap, T::zero_one(false));
                array.fill(size, cap, &mut rng, false);
                array
            })
            .collect();
        let mut best: Option<timing::Report> = None;
        let mut slowest = f64::MIN;
        for _ in 0..ATTEMPTS {
            let mut times = timed_batches(&mut arrays, size, cap, repetitions, &mut rng, &sort);
            let measured = timing::report(
                &mut times,
                &format!("{} {size} {scheme} block={block} window={window}", T::NAME),
                "",
            );
            slowest = slowest.max(measured.fastest);
            if best.is_none_or(|row| measured.fastest < row.fastest) {
                best = Some(measured);
            }
        }
        let best = best.expect("every attempt of a row times at least one batch");
        let median_ns = best.middle;
        print_row(
            T::NAME,
            size,
            scheme,
            block,
            window,
            best.fastest,
            median_ns,
        );
        self.rows.push(Row {
            element: T::NAME,
            size,
            scheme,
            block,
            window,
            min_ns: best.fastest,
            median_ns,
        });
        let spread = slowest / best.fastest;
        if spread > timing::REPORT_SPREAD {
            eprintln!(
                "warn: {} {size} {scheme} block={block} window={window}: the attempts of this \
                 row differ by a factor of {spread:.2}, so the machine was busy",
                T::NAME
            );
        }
        self.rng = rng;
    }

    /// `check` stops the run when `sort` does not sort, because the time of a
    /// wrong sort means nothing. `Check::Sorted` compares against
    /// `sort_unstable`, on ordinary values, which every implementation orders
    /// the same way; `Check::Blocks` looks at the blocks of the block sort.
    fn check<T: Large, const B: usize>(
        &mut self,
        size: usize,
        cap: usize,
        scheme: &str,
        check: Check,
        sort: &impl Fn(&mut [T], &mut [T]),
        rng: &mut Rng,
    ) {
        for attempt in 0..3 {
            let mut array = Array::<T, B>::new(cap, T::zero_one(false));
            array.fill(size, cap, rng, true);
            let input = aligned::flat::<T, B>(&mut array.values)[..size].to_vec();
            let mut expected = input.clone();
            T::reference(&mut expected);
            sort(
                aligned::flat::<T, B>(&mut array.values),
                aligned::flat::<T, B>(&mut array.scratch),
            );
            let got = &aligned::flat::<T, B>(&mut array.values)[..size];
            match check {
                Check::Sorted => {
                    let same = got.iter().zip(&expected).all(|(a, b)| T::same(*a, *b));
                    assert!(
                        same,
                        "{scheme} does not sort {size} {} (attempt {attempt}):\ninput  \
                         {input:?}\nresult {got:?}",
                        T::NAME
                    );
                }
                Check::Blocks { block } => {
                    for part in got.chunks(block) {
                        let sorted = part.windows(2).all(|pair| pair[0] <= pair[1]);
                        assert!(
                            sorted,
                            "{scheme} leaves a block of {block} of {} unsorted (attempt \
                             {attempt}):\ninput {input:?}",
                            T::NAME
                        );
                    }
                }
            }
        }
    }
}

impl Bench {
    /// `block_rows` times the block sort on its own, and the same blocks merged
    /// pairwise by the branchless merge.
    fn block_rows<T: Large, const B: usize>(
        &mut self,
        size: usize,
        cpu: Avx512,
        block_sort: impl Fn(Avx512, &mut Aligned<[T; B]>) + Copy,
    ) {
        self.row::<T, B>(
            size,
            "blocks-only",
            B,
            0,
            Check::Blocks { block: B },
            |values, _scratch| sort_blocks::<T, B>(values, size, cpu, block_sort),
        );
        self.row::<T, B>(
            size,
            "branchless-merge",
            B,
            0,
            Check::Sorted,
            |values, scratch| sort_branchless::<T, B>(values, scratch, size, cpu, block_sort),
        );
    }

    /// `network_row` times the same blocks merged `W` values at a time by the
    /// generated sort of the `C` candidates, where `C` is `2 * W`.
    fn network_row<T: Large, const B: usize, const W: usize, const C: usize>(
        &mut self,
        size: usize,
        cpu: Avx512,
        block_sort: impl Fn(Avx512, &mut Aligned<[T; B]>) + Copy,
        candidate_sort: impl Fn(Avx512, &mut Aligned<[T; C]>) + Copy,
    ) {
        assert_eq!(
            C,
            2 * W,
            "a window of {W} values reads twice as many candidates"
        );
        self.row::<T, B>(
            size,
            "network-merge",
            B,
            W,
            Check::Sorted,
            |values, scratch| {
                sort_network_merge::<T, B, W, C>(
                    values,
                    scratch,
                    size,
                    cpu,
                    block_sort,
                    candidate_sort,
                )
            },
        );
    }
}

/// `timed_batches` refills every array before each batch and returns the time
/// of each batch per sort, in nanoseconds. The refill is outside the timed part.
fn timed_batches<T: Large, const B: usize>(
    arrays: &mut [Array<T, B>],
    size: usize,
    cap: usize,
    repetitions: usize,
    rng: &mut Rng,
    sort: &impl Fn(&mut [T], &mut [T]),
) -> Vec<f64> {
    let calls = arrays.len().max(1) as f64;
    (0..repetitions)
        .map(|_| {
            for array in arrays.iter_mut() {
                array.fill(size, cap, rng, false);
            }
            let start = Instant::now();
            for array in arrays.iter_mut() {
                sort(
                    aligned::flat::<T, B>(&mut array.values),
                    aligned::flat::<T, B>(&mut array.scratch),
                );
            }
            let elapsed = start.elapsed();
            black_box(&arrays);
            elapsed.as_secs_f64() * 1e9 / calls
        })
        .collect()
}

/// `time_of_one_sort` returns the nanoseconds of one sort, from eight sorts of
/// one filled array. It only picks how many arrays go into a batch.
fn time_of_one_sort<T: Large, const B: usize>(
    array: &mut Array<T, B>,
    sort: &impl Fn(&mut [T], &mut [T]),
) -> f64 {
    let start = Instant::now();
    for _ in 0..8 {
        sort(
            aligned::flat::<T, B>(&mut array.values),
            aligned::flat::<T, B>(&mut array.scratch),
        );
    }
    start.elapsed().as_secs_f64() * 1e9 / 8.0
}

/// `sort_blocks` sorts every block of `B` values within the first `size` values
/// with the generated sort. The places behind `size` hold the value that sorts
/// last, so a partial block brings its own values to the front.
fn sort_blocks<T: Large, const B: usize>(
    values: &mut [T],
    size: usize,
    cpu: Avx512,
    block_sort: impl Fn(Avx512, &mut Aligned<[T; B]>) + Copy,
) {
    for start in (0..size).step_by(B) {
        let end = (start + B).min(size);
        values[end..start + B].fill(T::last());
        block_sort(cpu, aligned::block(&mut values[start..start + B]));
    }
}

/// `sort_branchless` sorts the first `size` values: each block of `B` goes to
/// the generated sort, then the sorted runs are merged pairwise bottom up with
/// the branchless merge. `scratch` holds `values.len()` values. The result ends
/// in `values`.
fn sort_branchless<T: Large, const B: usize>(
    values: &mut [T],
    scratch: &mut [T],
    size: usize,
    cpu: Avx512,
    block_sort: impl Fn(Avx512, &mut Aligned<[T; B]>) + Copy,
) {
    sort_blocks(values, size, cpu, block_sort);
    if merge_levels(values, scratch, size, B, merge_branchless) {
        values[..size].copy_from_slice(&scratch[..size]);
    }
}

/// `sort_network_merge` sorts the first `size` values the same way, but merges
/// `W` values at a time with the generated sort of the `C` candidates that the
/// two runs hold ahead of their cursors, where `C` is `2 * W`.
fn sort_network_merge<T: Large, const B: usize, const W: usize, const C: usize>(
    values: &mut [T],
    scratch: &mut [T],
    size: usize,
    cpu: Avx512,
    block_sort: impl Fn(Avx512, &mut Aligned<[T; B]>) + Copy,
    candidate_sort: impl Fn(Avx512, &mut Aligned<[T; C]>) + Copy,
) {
    assert_eq!(
        C,
        2 * W,
        "a window of {W} values reads twice as many candidates"
    );
    sort_blocks(values, size, cpu, block_sort);
    if merge_levels(values, scratch, size, B, |left, right, out| {
        merge_network::<T, W, C>(left, right, out, cpu, candidate_sort)
    }) {
        values[..size].copy_from_slice(&scratch[..size]);
    }
}

/// `merge_levels` merges the sorted runs of `src` bottom up until one run of
/// `size` values is left, two runs at a time, with `merge` for each pair. Runs
/// are `width` values wide to start with, and double every level; a run of the
/// last pair can be shorter. `dst` holds as many values as `src`. It returns
/// whether the result is in `dst`, so that the caller knows where to read it.
fn merge_levels<T: Copy, F>(
    src: &mut [T],
    dst: &mut [T],
    size: usize,
    width: usize,
    merge: F,
) -> bool
where
    F: Fn(&[T], &[T], &mut [T]),
{
    assert!(width > 0, "a merge level needs a run width, not {width}");
    let mut src = src;
    let mut dst = dst;
    let mut width = width;
    let mut levels = 0;
    while width < size {
        let mut start = 0;
        while start < size {
            let middle = (start + width).min(size);
            let end = (start + 2 * width).min(size);
            if middle == end {
                dst[start..end].copy_from_slice(&src[start..end]);
            } else {
                merge(&src[start..middle], &src[middle..end], &mut dst[start..end]);
            }
            start += 2 * width;
        }
        std::mem::swap(&mut src, &mut dst);
        width *= 2;
        levels += 1;
    }
    levels % 2 == 1
}

/// `merge_branchless` merges the two sorted runs into `out`, which holds their
/// total. Each value is chosen by a compare and a conditional move, and each
/// cursor moves by the compare, so the loop holds no data-dependent branch.
fn merge_branchless<T: Copy + Ord>(left: &[T], right: &[T], out: &mut [T]) {
    debug_assert_eq!(out.len(), left.len() + right.len());
    let (mut i, mut j) = (0, 0);
    let mut k = 0;
    while i < left.len() && j < right.len() {
        let take_left = left[i] <= right[j];
        out[k] = if take_left { left[i] } else { right[j] };
        i += usize::from(take_left);
        j += usize::from(!take_left);
        k += 1;
    }
    debug_assert_eq!(k, i + j);
    let rest_left = left.len() - i;
    out[k..k + rest_left].copy_from_slice(&left[i..]);
    out[k + rest_left..].copy_from_slice(&right[j..]);
}

/// `merge_network` merges the two sorted runs into `out`, which holds their
/// total. It produces `W` values at a time from the `C` values that the two
/// runs hold ahead of their cursors, which are the next `W` of the merge: the
/// two windows go into `out` as they are read, the generated sort of `C` values
/// sorts them where they lie, and their front becomes the output. Behind the
/// cursors the branchless merge takes over, because the step needs two whole
/// windows.
///
/// The step may take all `W` values from one run, and each cursor moves by how
/// many the step took from its run. No value behind a window can be among the
/// `W` smallest: the `W` smallest of the candidates are at or below the last
/// value of each window, and the values behind a window rise from it.
///
/// The two windows and the `W` places the step fills make `out[k..k + C]`, so
/// `C` values of the element type must fill a whole number of 64-byte lines and
/// `out` must start at one: the generated sort sorts them in place.
fn merge_network<T: Large, const W: usize, const C: usize>(
    left: &[T],
    right: &[T],
    out: &mut [T],
    cpu: Avx512,
    candidate_sort: impl Fn(Avx512, &mut Aligned<[T; C]>) + Copy,
) {
    debug_assert_eq!(out.len(), left.len() + right.len());
    debug_assert_eq!(C, 2 * W);
    let mut i = 0;
    let mut j = 0;
    let mut k = 0;
    while i + W <= left.len() && j + W <= right.len() {
        out[k..k + W].copy_from_slice(&left[i..i + W]);
        out[k + W..k + C].copy_from_slice(&right[j..j + W]);
        candidate_sort(cpu, aligned::block(&mut out[k..k + C]));
        // The left window rises and the reversed right window falls, so the
        // candidates are bitonic: the pairs (left[i + x], right[j + W - 1 - x])
        // decide the W smallest, and each pair whose left value wins hands one
        // value to the output from the left run.
        let from_left = left[i..i + W]
            .iter()
            .zip(right[j..j + W].iter().rev())
            .filter(|(l, r)| **l <= **r)
            .count();
        i += from_left;
        j += W - from_left;
        k += W;
    }
    merge_branchless(&left[i..], &right[j..], &mut out[k..]);
}

/// `print_row` prints one measured row as CSV.
fn print_row(
    element: &str,
    size: usize,
    scheme: &str,
    block: usize,
    window: usize,
    min_ns: f64,
    median_ns: f64,
) {
    println!(
        "{element},{size},{scheme},{},{},{:.3},{:.3},{:.4}",
        dash(block),
        dash(window),
        min_ns,
        median_ns,
        min_ns / size as f64
    );
}

/// `print_table` prints the rows again, each with its time beside the times of
/// the two baselines of the same element type and size.
fn print_table(rows: &[Row]) {
    println!();
    println!(
        "{:<6} {:>6}  {:<18} {:>5} {:>6} {:>10} {:>10} {:>9} {:>8} {:>8}",
        "elem",
        "size",
        "scheme",
        "block",
        "window",
        "min ns",
        "median ns",
        "ns/value",
        "vs rust",
        "vs xss"
    );
    for row in rows {
        let ratio = |scheme: &str| match baseline(rows, row.element, row.size, scheme) {
            Some(min_ns) => format!("{:.2}", min_ns / row.min_ns),
            None => "-".to_string(),
        };
        println!(
            "{:<6} {:>6}  {:<18} {:>5} {:>6} {:>10.1} {:>10.1} {:>9.3} {:>8} {:>8}",
            row.element,
            row.size,
            row.scheme,
            dash(row.block),
            dash(row.window),
            row.min_ns,
            row.median_ns,
            row.min_ns / row.size as f64,
            ratio("rust-sort_unstable"),
            ratio("x86-simd-sort"),
        );
    }
}

/// `baseline` returns the fastest time of one baseline row, or `None` when the
/// run did not time it.
fn baseline(rows: &[Row], element: &str, size: usize, scheme: &str) -> Option<f64> {
    rows.iter()
        .find(|row| row.element == element && row.size == size && row.scheme == scheme)
        .map(|row| row.min_ns)
}

/// `dash` prints a column of a row that does not use it.
fn dash(value: usize) -> String {
    if value == 0 {
        "-".to_string()
    } else {
        value.to_string()
    }
}

/// `random_values` returns `size` random values in one vector.
fn random_values<T: Large>(rng: &mut Rng, size: usize) -> Vec<T> {
    (0..size).map(|_| T::random(rng)).collect()
}

/// `fill_values` writes `size` fresh random values into `values`, which holds
/// at least that many places.
fn fill_values<T: Large>(values: &mut [T], size: usize, rng: &mut Rng) {
    for place in values.iter_mut().take(size) {
        *place = T::random(rng);
    }
}

/// The run of the program: the rows of the two element types at every size.
pub(super) fn start() -> ExitCode {
    let parsed = match args::Args::parse(std::env::args().skip(1), REPETITIONS) {
        Ok(settings) => settings,
        Err(problem) => return usage(&problem),
    };
    let seed = parsed.seed;
    let mut bench = Bench {
        args: parsed,
        rng: Rng::new(seed),
        rows: Vec::new(),
    };
    let Some(cpu) = Avx512::detect() else {
        eprintln!("sortnet-large: this processor has no AVX-512, so the sorts cannot run");
        return ExitCode::FAILURE;
    };
    let xss = Xss::detect(Some(cpu));
    println!("element,size,scheme,block,window,min_ns,median_ns,ns_per_value");
    for size in SIZES {
        run_element::<u32>(&mut bench, size, cpu, xss);
        run_element::<u64>(&mut bench, size, cpu, xss);
    }
    print_table(&bench.rows);
    ExitCode::SUCCESS
}

/// `run_element` times the two baselines and every block size of both merges,
/// for one element type at one array size.
fn run_element<T: Large>(bench: &mut Bench, size: usize, cpu: Avx512, xss: Option<Xss>) {
    bench.baseline_row::<T>(size, "rust-sort_unstable", |values| T::reference(values));
    if let Some(token) = xss
        && T::supported(token)
    {
        bench.baseline_row::<T>(size, "x86-simd-sort", |values| {
            T::sort(token, values);
        });
    }
    for block in BLOCKS {
        match block {
            128 => bench.block_rows::<T, 128>(size, cpu, T::sort_block_128),
            256 => bench.block_rows::<T, 256>(size, cpu, T::sort_block_256),
            512 => bench.block_rows::<T, 512>(size, cpu, T::sort_block_512),
            _ => unreachable!("{block} is not a block size of this program"),
        }
    }
    for block in BLOCKS {
        for window in WINDOWS {
            match (block, window) {
                (128, 16) => bench.network_row::<T, 128, 16, 32>(
                    size,
                    cpu,
                    T::sort_block_128,
                    T::sort_candidates_32,
                ),
                (128, 32) => bench.network_row::<T, 128, 32, 64>(
                    size,
                    cpu,
                    T::sort_block_128,
                    T::sort_candidates_64,
                ),
                (128, 64) => bench.network_row::<T, 128, 64, 128>(
                    size,
                    cpu,
                    T::sort_block_128,
                    T::sort_candidates_128,
                ),
                (256, 16) => bench.network_row::<T, 256, 16, 32>(
                    size,
                    cpu,
                    T::sort_block_256,
                    T::sort_candidates_32,
                ),
                (256, 32) => bench.network_row::<T, 256, 32, 64>(
                    size,
                    cpu,
                    T::sort_block_256,
                    T::sort_candidates_64,
                ),
                (256, 64) => bench.network_row::<T, 256, 64, 128>(
                    size,
                    cpu,
                    T::sort_block_256,
                    T::sort_candidates_128,
                ),
                (512, 16) => bench.network_row::<T, 512, 16, 32>(
                    size,
                    cpu,
                    T::sort_block_512,
                    T::sort_candidates_32,
                ),
                (512, 32) => bench.network_row::<T, 512, 32, 64>(
                    size,
                    cpu,
                    T::sort_block_512,
                    T::sort_candidates_64,
                ),
                (512, 64) => bench.network_row::<T, 512, 64, 128>(
                    size,
                    cpu,
                    T::sort_block_512,
                    T::sort_candidates_128,
                ),
                _ => unreachable!("({block}, {window}) is not a row of this program"),
            }
        }
    }
}

fn usage(problem: &str) -> ExitCode {
    args::usage(
        problem,
        "sortnet-large",
        "large [--filter REGEX] [--repetitions N] [--seed N]",
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `token` returns the AVX-512 token, which every generated sort needs.
    fn token() -> Avx512 {
        Avx512::detect().expect("the generated sorts need AVX-512")
    }

    /// `run` returns `count` values that rise from `first` by `step`.
    fn run<T: Copy + std::ops::AddAssign + PartialOrd>(first: T, step: T, count: usize) -> Vec<T> {
        let mut values = Vec::with_capacity(count);
        let mut value = first;
        for _ in 0..count {
            values.push(value);
            value += step;
        }
        values
    }

    /// `sorted_union` is what a merge of two runs must return.
    fn sorted_union<T: Large>(left: &[T], right: &[T]) -> Vec<T> {
        let mut expected = [left, right].concat();
        T::reference(&mut expected);
        expected
    }

    #[test]
    fn a_branchless_merge_of_two_sorted_runs_holds_the_sorted_union() {
        let left = run::<u32>(0, 2, 40);
        let right = run::<u32>(1, 2, 33);
        let mut out = vec![0; left.len() + right.len()];
        merge_branchless(&left, &right, &mut out);
        assert_eq!(out, sorted_union(&left, &right));
    }

    #[test]
    fn a_branchless_merge_of_runs_that_do_not_overlap_keeps_both_whole() {
        let left = run::<u64>(0, 1, 20);
        let right = run::<u64>(1_000, 1, 20);
        let mut out = vec![0; 40];
        merge_branchless(&left, &right, &mut out);
        assert_eq!(out, [left, right].concat());
    }

    /// `aligned_buffer` returns a zeroed aligned buffer of at least `count`
    /// values, for a merge that sorts its output where the values lie.
    fn aligned_buffer<T: Large, const B: usize>(count: usize) -> Array<T, B> {
        Array::<T, B>::new(count.div_ceil(B) * B, T::zero_one(false))
    }

    #[test]
    fn a_network_merge_sorts_two_runs_from_every_pair_of_cursors() {
        let cpu = token();
        let left = run::<u32>(0, 1, 64);
        let right = run::<u32>(0, 1, 64);
        for skip in [0usize, 1, 3, 5, 15, 16, 17, 31, 33, 47, 48, 63] {
            let a = &left[skip..];
            let b = &right[..right.len() - skip];
            let expected = sorted_union(a, b);
            let mut holder = aligned_buffer::<u32, 32>(a.len() + b.len());
            let buffer = holder.space();
            let total = a.len() + b.len();
            let out = &mut buffer[..total];
            merge_network::<u32, 16, 32>(a, b, out, cpu, u32::sort_candidates_32);
            assert_eq!(
                out,
                expected,
                "cursors at {skip} and {}",
                right.len() - skip
            );
        }
    }

    #[test]
    fn a_network_merge_finishes_a_run_shorter_than_the_window_by_merging_branchlessly() {
        let cpu = token();
        let left: Vec<u32> = (0..7).collect();
        let right: Vec<u32> = (3..40).collect();
        let mut holder = aligned_buffer::<u32, 32>(left.len() + right.len());
        let buffer = holder.space();
        let total = left.len() + right.len();
        let out = &mut buffer[..total];
        merge_network::<u32, 16, 32>(&left, &right, out, cpu, u32::sort_candidates_32);
        assert_eq!(out, sorted_union(&left, &right));
    }

    #[test]
    fn a_network_merge_that_takes_every_value_of_one_window_moves_only_that_cursor() {
        let cpu = token();
        let left: Vec<u32> = (0..16).collect();
        let right: Vec<u32> = (1_000..1_040).collect();
        let mut holder = aligned_buffer::<u32, 32>(left.len() + right.len());
        let buffer = holder.space();
        let total = left.len() + right.len();
        let out = &mut buffer[..total];
        merge_network::<u32, 16, 32>(&left, &right, out, cpu, u32::sort_candidates_32);
        assert_eq!(out, sorted_union(&left, &right));
    }

    #[test]
    fn the_block_sort_sorts_each_block_and_leaves_the_padding_behind_the_values() {
        let cpu = token();
        let mut rng = Rng::new(timing::SEED);
        let size = 1_000;
        let mut array = Array::<u32, 512>::new(1_024, 0);
        array.fill(size, 1_024, &mut rng, true);
        let input = aligned::flat::<u32, 512>(&mut array.values)[..size].to_vec();
        sort_blocks::<u32, 512>(
            aligned::flat::<u32, 512>(&mut array.values),
            size,
            cpu,
            u32::sort_block_512,
        );
        let got = aligned::flat::<u32, 512>(&mut array.values);
        // Each block holds the values of that block of the input, sorted, and
        // the last block holds the padding behind them.
        let mut first_block = input[..512].to_vec();
        first_block.sort_unstable();
        assert_eq!(&got[..512], &first_block[..], "the first block");
        let mut last_block = input[512..].to_vec();
        last_block.sort_unstable();
        assert_eq!(
            &got[512..size],
            &last_block[..],
            "the last block, before its padding"
        );
        assert!(
            got[size..].iter().all(|&value| value == u32::MAX),
            "the places behind the values hold the value that sorts last"
        );
    }

    #[test]
    fn a_merge_level_doubles_the_run_width_once_and_returns_the_result_buffer() {
        let mut src: Vec<u32> = Vec::with_capacity(2_048);
        for block in 0..16 {
            src.extend((0..128).map(|value| block * 128 + value));
        }
        let mut dst = vec![0; src.len()];
        let in_dst = merge_levels(&mut src, &mut dst, 1_024, 128, merge_branchless);
        assert!(in_dst, "one level leaves the result in the second buffer");
        let expected: Vec<u32> = (0..1_024).collect();
        assert_eq!(&dst[..1_024], &expected[..], "eight runs of 128 in one");
        let in_dst = merge_levels(&mut dst, &mut src, 1_024, 1_024, merge_branchless);
        assert!(!in_dst, "a level that has no pair to merge moves nothing");
    }

    #[test]
    fn a_merge_level_of_an_odd_number_of_runs_copies_the_short_run_across() {
        // Five runs of 128 and one of 64: the last pair of the first level has
        // no second run, and so has the last pair of the second level.
        let mut src: Vec<u32> = Vec::with_capacity(704);
        for block in 0..5 {
            src.extend((0..128).map(|value| block * 128 + value));
        }
        src.extend((640..704).collect::<Vec<u32>>());
        let mut expected = src.clone();
        expected.sort_unstable();
        let mut dst = vec![0; src.len()];
        let in_dst = merge_levels(&mut src, &mut dst, 704, 128, merge_branchless);
        assert_eq!(dst, expected, "five runs of 128 and one of 64 in one run");
        assert!(in_dst, "three levels leave the result in the second buffer");
    }

    #[test]
    fn both_merges_sort_every_size_of_array_the_report_times() {
        let cpu = token();
        let mut rng = Rng::new(timing::SEED);
        for size in SIZES {
            for block in BLOCKS {
                let cap = size.div_ceil(block) * block;
                // The test holds every block size in one buffer of blocks of
                // 512, which needs room for a whole number of them.
                let buffer = cap.next_multiple_of(512);
                let mut values = Array::<u32, 512>::new(buffer, 0);
                values.fill(size, buffer, &mut rng, true);
                let input = aligned::flat::<u32, 512>(&mut values.values)[..size].to_vec();
                let mut expected = input.clone();
                expected.sort_unstable();
                match block {
                    128 => sort_branchless::<u32, 128>(
                        aligned::flat::<u32, 512>(&mut values.values),
                        aligned::flat::<u32, 512>(&mut values.scratch),
                        size,
                        cpu,
                        u32::sort_block_128,
                    ),
                    256 => sort_branchless::<u32, 256>(
                        aligned::flat::<u32, 512>(&mut values.values),
                        aligned::flat::<u32, 512>(&mut values.scratch),
                        size,
                        cpu,
                        u32::sort_block_256,
                    ),
                    _ => sort_branchless::<u32, 512>(
                        aligned::flat::<u32, 512>(&mut values.values),
                        aligned::flat::<u32, 512>(&mut values.scratch),
                        size,
                        cpu,
                        u32::sort_block_512,
                    ),
                }
                let got = aligned::flat::<u32, 512>(&mut values.values);
                assert_eq!(
                    &got[..size],
                    &expected[..],
                    "branchless merge, {block} blocks, \
                     size {size}"
                );
                values.fill(size, buffer, &mut rng, true);
                let input = aligned::flat::<u32, 512>(&mut values.values)[..size].to_vec();
                let mut expected = input.clone();
                expected.sort_unstable();
                match block {
                    128 => sort_network_merge::<u32, 128, 16, 32>(
                        aligned::flat::<u32, 512>(&mut values.values),
                        aligned::flat::<u32, 512>(&mut values.scratch),
                        size,
                        cpu,
                        u32::sort_block_128,
                        u32::sort_candidates_32,
                    ),
                    256 => sort_network_merge::<u32, 256, 32, 64>(
                        aligned::flat::<u32, 512>(&mut values.values),
                        aligned::flat::<u32, 512>(&mut values.scratch),
                        size,
                        cpu,
                        u32::sort_block_256,
                        u32::sort_candidates_64,
                    ),
                    _ => sort_network_merge::<u32, 512, 64, 128>(
                        aligned::flat::<u32, 512>(&mut values.values),
                        aligned::flat::<u32, 512>(&mut values.scratch),
                        size,
                        cpu,
                        u32::sort_block_512,
                        u32::sort_candidates_128,
                    ),
                }
                let got = aligned::flat::<u32, 512>(&mut values.values);
                assert_eq!(
                    &got[..size],
                    &expected[..],
                    "network merge, {block} blocks, \
                     size {size}"
                );
            }
        }
    }

    #[test]
    fn both_merges_sort_an_array_of_repeated_values() {
        let cpu = token();
        let mut rng = Rng::new(timing::SEED);
        let size = 5_000;
        let mut array = Array::<u64, 256>::new(5_120, 0);
        let values = aligned::flat::<u64, 256>(&mut array.values);
        for (index, place) in values.iter_mut().enumerate() {
            *place = if index < size {
                u64::small(&mut rng)
            } else {
                u64::MAX
            };
        }
        let input = values[..size].to_vec();
        let mut expected = input.clone();
        expected.sort_unstable();
        sort_network_merge::<u64, 256, 16, 32>(
            aligned::flat::<u64, 256>(&mut array.values),
            aligned::flat::<u64, 256>(&mut array.scratch),
            size,
            cpu,
            u64::sort_block_256,
            u64::sort_candidates_32,
        );
        let got = aligned::flat::<u64, 256>(&mut array.values);
        assert_eq!(
            &got[..size],
            &expected[..],
            "values drawn from a narrow range"
        );
    }

    #[test]
    fn a_scheme_leaves_the_sorted_values_where_the_caller_can_re_read_them() {
        let cpu = token();
        let mut rng = Rng::new(timing::SEED);
        let size = 2_000;
        let mut array = Array::<u64, 256>::new(2_048, 0);
        array.fill(size, 2_048, &mut rng, false);
        sort_branchless::<u64, 256>(
            aligned::flat::<u64, 256>(&mut array.values),
            aligned::flat::<u64, 256>(&mut array.scratch),
            size,
            cpu,
            u64::sort_block_256,
        );
        let got = &aligned::flat::<u64, 256>(&mut array.values)[..size];
        assert!(
            got.windows(2).all(|pair| pair[0] <= pair[1]),
            "an odd number of levels still leaves the result in the value buffer"
        );
        assert!(
            got.iter().all(|&value| value != u64::MAX),
            "the padding of the last block never reaches the values"
        );
    }

    /// The rows print the fastest batch and the middle batch of the attempt that
    /// held them. `timing::report` now sorts the batch times and returns both, so
    /// the test calls it and the lines it took over on one fixed list of times,
    /// once of an odd count and once of an even count, because the middle of an
    /// even list is the value above the middle and not the mean of two.
    #[test]
    fn the_testkit_report_gives_the_fastest_and_the_middle_of_a_list_of_batch_times() {
        let took_them = |mut times: Vec<f64>| -> (f64, f64) {
            times.sort_by(f64::total_cmp);
            (times[0], times[times.len() / 2])
        };
        let odd = [912.0, 1043.5, 878.25, 1010.0, 890.0, 1050.0, 899.0];
        let even = [912.0, 1043.5, 878.25, 1010.0, 890.0, 1050.0];
        for (times, fastest, middle) in [
            (odd.as_slice(), 878.25, 912.0),
            (even.as_slice(), 878.25, 1010.0),
        ] {
            let hand = took_them(times.to_vec());
            let measured = timing::report(&mut times.to_vec(), "u32 1000 blocks-only", "");
            assert_eq!(hand, (fastest, middle), "the list of {times:?}");
            assert_eq!(
                (measured.fastest, measured.middle),
                hand,
                "the list of {times:?}"
            );
        }
    }

    /// `--filter` reads a row name as a regular expression, so a scheme name that
    /// held a regular expression character need not match itself, and the run
    /// that means to time that one scheme would time nothing.
    #[test]
    fn every_scheme_name_selects_itself() {
        let schemes = [
            "rust-sort_unstable",
            "x86-simd-sort",
            "blocks-only",
            "branchless-merge",
            "network-merge",
        ];
        assert_eq!(
            args::names_that_do_not_select_themselves(&schemes),
            Vec::<String>::new()
        );
    }
}
