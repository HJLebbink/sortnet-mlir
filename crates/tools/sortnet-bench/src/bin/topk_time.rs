//! Does a small top-k listing of design decision D24 beat the other ways to reach
//! the answer? The family has 82 listings below AVX-512: 38 at NEON, 28 at AVX2
//! and 16 at SSE4.2 (`generated/rust/topk_functions.rs` and
//! `generated/rust/topk_smallest_functions.rs`). A listing answers with the `k`
//! largest values of an array of `N`, or, in the smallest form, with the `k`
//! smallest, in any order. A listing has no reason to exist when sorting the whole
//! array and reading the `k` values off one end of the array is as fast.
//!
//! The three rows of every listing:
//!
//! - `topk`: one call of the generated top-k listing, aligned form, at the feature
//!   set of the listing.
//! - `sort-take`: one call of the generated sort of the `N` of the listing, at the
//!   feature set of the listing, ascending, then a copy of the `k` wanted values
//!   into the answer array.
//! - `rust-select`: Rust's `select_nth_unstable` on a copy of the array, then the
//!   `k` values taken out.
//!
//! The `Sve2` token calls the NEON listing of every shape of the family, so SVE2
//! holds no listing of the SVE2 name and has no rows beside the NEON ones (design
//! decision D23). The AVX-512 feature set holds the rest of the family and is the
//! work of `cargo xtask bench`, so the program leaves the AVX-512 rows out.
//!
//! The largest form of a shape takes the answers from the end where an ascending
//! sort puts the biggest values, and the smallest form takes the answers from the
//! other end. The `sort-take` row therefore sorts ascending and reads the `k`
//! values from that end, which is how `crates/sort-functions/sortnet-mlir/tests/topk.rs`
//! builds the answer that the reference compares a listing with. The run checks every
//! row against the reference before the run times the row: the `k` values of the row,
//! sorted, must be the `k` values that the reference sort keeps at the end of the row,
//! and a listing may not write into the array that the listing only reads. A row that
//! fails stops the run, because the time of a wrong answer means nothing.
//!
//! The method is that of design decision D9, through `sortnet_testkit::timing`: one
//! timed block lasts at least 50 microseconds, and the repetitions of a row are the
//! samples of the row. The throughput mode times many independent arrays. The latency
//! mode times one array again and again.
//!
//! The two modes read the three rows differently, so a reader must know how before
//! comparing the modes. The `topk` row reads the input array and writes only the
//! answer, so one call does not wait for the call before. The `sort-take` row sorts
//! the input array in place, so every call waits for the store of the previous call.
//! The `rust-select` row copies the array first, which is what a caller that does not
//! own the input must pay, so the row hands `select_nth_unstable` unsorted input on
//! every call of both modes. The time of a select depends on the input, which is why
//! `crates/tools/sortnet-bench/src/sorts.rs` times Rust's sort in the throughput mode
//! only.
//!
//! On Windows the program pins the process to one logical processor at high priority,
//! as `cargo xtask bench` pins the benchmark program. Elsewhere the runner pins the
//! process, for example with `taskset`.
//!
//! Arguments:
//!
//! - `--filter REGEX` times only the listings whose name matches `REGEX`, a
//!   case-insensitive regular expression.
//! - `--repetitions N` times each row `N` independent times. The repetitions are the
//!   samples of the row: the fastest repetition is the floor of the row, and the
//!   spread of the repetitions is the spread of the row.
//! - `--seed N` draws the random input of the checks from the seed `N`, a decimal
//!   number or a hexadecimal number that starts with `0x`. A run without the option
//!   draws from `SEED`, so two runs of one command check an identical input. The
//!   arrays a row times always start at `SEED`, so two builds of one row time an
//!   identical input.
//!
//! The rows go to stdout as CSV: the header line of [`HEADER`] and one line per row
//! and mode. The progress of the run and the seed of the run go to stderr.

use std::any::type_name;
use std::hint::black_box;
use std::process::ExitCode;
use std::time::{Duration, Instant};

use clap::Parser;
use sortnet_mlir::{Aligned, N64};
use sortnet_testkit::timing::{self, Mode};
use sortnet_testkit::{Element, End, Order, Rng, agree, columns, expected, keeps, kept};

use sortnet_bench::args::Args;

/// The columns the program prints. `min_ns` is the fastest repetition of the row and
/// `median_ns` the middle repetition, as the benchmark program prints the two
/// columns, and `mean_ns` and `sd_ns` are the mean and the sample standard deviation
/// of the repetitions. `spread_pct` is the slowest repetition above the fastest, in
/// percent.
const HEADER: &str = "element,size,k,end,listing,implementation,row,mode,min_ns,median_ns,\
                      mean_ns,sd_ns,spread_pct";

/// Random inputs per listing that the run checks every row on before the run times
/// the row.
const CHECK_INPUTS: usize = 3;

/// How long the run works before the run times anything. A core that woke from idle
/// runs at the lowest speed of the core for milliseconds, and a timed block is only 50
/// microseconds long, so the first rows of a cold run would time slow code.
const WARM_UP: Duration = Duration::from_millis(200);

/// The generated sort of `N` values of the implementing type in the order `Sorted`, at one CPU
/// feature set. The `sort-take` row calls the ascending sort, so the compiler checks that every
/// listing the program times has a sort of the matching type, size and feature set
/// beside the listing: a shape whose line `generated/rust/sort_functions.rs` does not hold
/// does not build.
trait GeneratedSort<const N: usize, Sorted, Token>: Element {
    /// `sort` sorts `values` with the generated sort of `N` values of the
    /// type, which the `token` proves the processor runs.
    fn sort(token: Token, values: &mut Aligned<[Self; N]>);
}

/// The order of a [`GeneratedSort`], by the word of the generated list.
struct Ascending;
/// The other order of a [`GeneratedSort`].
struct Descending;

/// The select the `rust-select` row calls: Rust's own, in the order
/// `Element::reference` sorts with, which for `f32` is `total_cmp` (design decision
/// D3). The baseline row of `crates/tools/sortnet-bench/src/sorts.rs` selects in the
/// order too.
trait Select: Element {
    /// `select_nth` puts the value that an ascending sort keeps at position `nth` at
    /// position `nth`, with every smaller value before the position and every larger
    /// value after the position.
    fn select_nth(values: &mut [Self], nth: usize);
}

/// `sort_functions!` writes the [`GeneratedSort`] implementation of one generated
/// sort, for every CPU feature set that the line of the sort names.
macro_rules! sort_functions {
    ($($method:ident, $ty:ty, $n:literal, $order:ident, [$($feature_set:ident),* $(,)?],
       $drop_in:ident;)*) => {
        $($(timed_feature_set!(
            $feature_set,
            on_target sort_impl!(($method, $ty, $n, $order))
        );)*)*
    };
}

/// `timed_feature_set!` hands one CPU feature set word of a generated list and the work
/// that names the word to the table of `sortnet_testkit::offer_at`. The table gives the
/// token type of the word and the target that assembles the listing of the word, and
/// the macro writes nothing of the four feature sets whose listings the program calls
/// none. AVX-512 holds the rest of the family, and `cargo xtask bench` times the rows of
/// AVX-512. The two 16-bit floats stand at AVX-512 FP16 and AVX10.2 alone, and the
/// program times no sort of the two floats (design decision D3). The `Sve2` token calls
/// the NEON listing of every shape of the family, so a row of the `Sve2` feature set
/// would time one listing twice (design decision D23). A word that the four arms leave
/// is timed, and a word that the table of `offer_at` holds no entry for is a compile
/// error, so no feature set of a list can go missing from the rows in silence.
macro_rules! timed_feature_set {
    (avx512, $($work:tt)*) => {};
    (avx512fp16, $($work:tt)*) => {};
    (avx102, $($work:tt)*) => {};
    (sve2, $($work:tt)*) => {};
    ($feature_set:ident, $($work:tt)*) => {
        sortnet_testkit::offer_at!($feature_set, $($work)*);
    };
}

/// `sort_impl!` writes the [`GeneratedSort`] implementation of the type and size of a
/// sort, for the token that proves the feature set of the sort.
macro_rules! sort_impl {
    ($token:path, $word:ident, ($method:ident, $ty:ty, $n:literal, $order:ident)) => {
        impl GeneratedSort<$n, $order, $token> for $ty {
            fn sort(cpu: $token, values: &mut Aligned<[Self; $n]>) {
                cpu.$method(values);
            }
        }
    };
}

include!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../generated/rust/sort_functions.rs"
));

/// `family!` writes the function `$walk`, which checks and times every listing of one
/// generated list, at every CPU feature set that the line of the listing names. The
/// listings answer from the end `$end`.
macro_rules! family {
    ($walk:ident, $end:expr,
     $($method:ident, $ty:ty, $n:literal, $k:literal, [$($feature_set:ident),* $(,)?];)*) => {
        fn $walk(run: &mut Run) {
            // An architecture that assembles no listing of the family leaves the body empty.
            let _ = &run;
            $($(timed_feature_set!(
                $feature_set,
                on_target listing!((run, $ty, $n, $k, $end, $method))
            );)*)*
        }
    };
}

/// `topk_functions!` takes the list of the listings that answer with the largest values.
macro_rules! topk_functions {
    ($($line:tt)*) => {
        family!(walk_largest, End::Largest, $($line)*);
    };
}

/// `topk_smallest_functions!` takes the list of the listings that answer with the smallest
/// values.
macro_rules! topk_smallest_functions {
    ($($line:tt)*) => {
        family!(walk_smallest, End::Smallest, $($line)*);
    };
}

/// `listing!` checks and times the three rows of the listing of one feature set, where the
/// processor runs the listing. The name of the listing in the `implementation` column is the
/// word of the generated list, prefixed by the name of the program.
macro_rules! listing {
    ($token:path, $word:ident,
     ($run:ident, $ty:ty, $n:literal, $k:literal, $end:expr, $method:ident)) => {
        if let Some(cpu) = <$token>::detect() {
            $run.listing::<$ty, $n, $k>(
                stringify!($method),
                concat!("sortnet-", stringify!($word)),
                $end,
                |values, answer| cpu.$method(values, answer),
                |values| <$ty as GeneratedSort<$n, Ascending, $token>>::sort(cpu, values),
            );
        }
    };
}

/// The arrays one timed call of a row works on: the aligned array the call reads, and the
/// answer that the call writes. The answer stands inside the timed array, because a block has
/// to keep the store of every call.
#[derive(Clone, Copy)]
struct Take<T, const N: usize, const K: usize> {
    /// The values a call reads, at a 64-byte boundary (design decision D6).
    values: Aligned<[T; N]>,
    /// The `K` values the call answers with.
    answer: [T; K],
}

/// `named` returns the columns of a row that name the listing of `n` values of `T` which keeps
/// the `k` values at `end`.
fn named<T>(n: usize, k: usize, end: End, listing: &str, implementation: &str) -> String {
    let (element, word) = (type_name::<T>(), end.word());
    format!("{element},{n},k{k},{word},{listing},{implementation}")
}

/// `printed` returns the printed line of the row whose first eight columns are `name`: the four
/// times of `report` behind the name, and the spread in percent.
fn printed(name: &str, report: &timing::Report) -> String {
    let times = columns::times(report).join(",");
    format!("{name},{times},{:.2}", (report.spread - 1.0) * 100.0)
}

/// The run: the settings of the run and the generator of the checked inputs.
struct Run {
    /// The `--filter` pattern and the `--repetitions` count, read from the command
    /// line by the module that every program of the crate shares.
    args: Args,
    rng: Rng,
    /// How many listings the run timed.
    listings: usize,
}

impl Run {
    /// `listing` checks and times the three rows of one listing. `topk` calls the
    /// listing and `sort` the generated sort of the type, size and feature set of the
    /// listing. `listing` is never inlined, so that the compiler compiles the timing loops of
    /// every listing as the small functions of the shape of the listing.
    #[inline(never)]
    fn listing<T: Select, const N: usize, const K: usize>(
        &mut self,
        listing: &str,
        implementation: &str,
        end: End,
        mut topk: impl FnMut(&Aligned<[T; N]>, &mut [T; K]),
        mut sort: impl FnMut(&mut Aligned<[T; N]>),
    ) {
        if !self.args.selects(listing) {
            return;
        }
        let name = named::<T>(N, K, end, listing, implementation);
        let (front, nth) = (end.front(N, K), end.nth(N, K));
        self.row(
            &format!("{name},topk"),
            end,
            false,
            |case: &mut Take<T, N, K>| {
                topk(&case.values, &mut case.answer);
            },
        );
        self.row(
            &format!("{name},sort-take"),
            end,
            true,
            |case: &mut Take<T, N, K>| {
                sort(&mut case.values);
                (case.answer).copy_from_slice(&case.values.0[front..front + K]);
            },
        );
        let mut copy = [T::zero_one(false); N];
        self.row(
            &format!("{name},rust-select"),
            end,
            false,
            |case: &mut Take<T, N, K>| {
                copy.copy_from_slice(&case.values.0);
                T::select_nth(&mut copy, nth);
                case.answer.copy_from_slice(&copy[front..front + K]);
            },
        );
        self.listings += 1;
    }

    /// `row` checks `call` on random inputs, times `call` in both modes and prints the two
    /// rows. The run stops when `call` does not answer with the values that the reference sort
    /// keeps at `end`, so a wrong answer is never timed. `sorts` tells whether `call` leaves the
    /// array sorted. The other rows only read the array, so the check asks that such a row left
    /// the array alone.
    fn row<T: Element, const N: usize, const K: usize>(
        &mut self,
        name: &str,
        end: End,
        sorts: bool,
        mut call: impl FnMut(&mut Take<T, N, K>),
    ) {
        eprintln!("{name}");
        let mut case = Take {
            values: Aligned([T::zero_one(false); N]),
            answer: [T::zero_one(false); K],
        };
        for _ in 0..CHECK_INPUTS {
            let input: [T; N] = std::array::from_fn(|_| T::ordinary(&mut self.rng));
            case.values.0 = input;
            call(&mut case);
            let sorted = expected(&input, Order::Ascending);
            let left = if sorts { &sorted[..] } else { &input };
            assert!(
                keeps(&case.answer, &kept::<T, K>(&input, end)) && agree(&case.values.0, left),
                "{name} answers wrong (seed {:#X})\ninput  {input:?}\nanswer {:?}\narray  {:?}",
                self.args.seed,
                case.answer,
                case.values.0,
            );
        }
        let mut fill = |case: &mut Take<T, N, K>, rng: &mut Rng| {
            case.values.0 = std::array::from_fn(|_| T::random(rng));
        };
        for mode in [Mode::Throughput, Mode::Latency] {
            let name = format!("{name},{}", mode.word());
            let repetitions = self.args.repetitions;
            let mut times = timing::timed(repetitions, mode, case, &mut fill, &mut call);
            println!("{}", printed(&name, &timing::report(&mut times, &name, "")));
        }
    }
}

include!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../generated/rust/topk_functions.rs"
));
include!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../generated/rust/topk_smallest_functions.rs"
));

/// `warm_up` sorts arrays of 128 `u32` with Rust's sort until [`WARM_UP`] has passed, so that the
/// pinned core reaches the speed that the core will hold while the rows are timed. The drop-in
/// sort can run AVX-512 code, which no row runs, and a processor may lower the speed of the core
/// for such code.
fn warm_up(rng: &mut Rng) {
    let start = Instant::now();
    while start.elapsed() < WARM_UP {
        let mut values: [u32; 128] = std::array::from_fn(|_| u32::random(rng));
        black_box(&mut values).sort_unstable();
        black_box(&values);
    }
}

/// `select_nth_unstable` of the integers, which compare directly.
macro_rules! integer_select {
    ($($ty:ty),* $(,)?) => {
        $(impl Select for $ty {
            fn select_nth(values: &mut [Self], nth: usize) {
                values.select_nth_unstable(nth);
            }
        })*
    };
}

integer_select!(u8, i8, u16, i16, u32, i32, u64, i64);

impl Select for f32 {
    fn select_nth(values: &mut [Self], nth: usize) {
        values.select_nth_unstable_by(nth, f32::total_cmp);
    }
}

fn main() -> ExitCode {
    let args = Args::parse().repeat(timing::REPETITIONS);
    let mut run = Run {
        rng: Rng::new(args.seed),
        args,
        listings: 0,
    };
    if !pinned::pin() {
        eprintln!(
            "warn: the program is not pinned to one processor, so another process can move \
             its rows"
        );
    }
    eprintln!("seed {:#X}", run.args.seed);
    warm_up(&mut run.rng);
    println!("{HEADER}");
    walk_largest(&mut run);
    walk_smallest(&mut run);
    eprintln!("{} listings timed", run.listings);
    ExitCode::SUCCESS
}

/// The program runs the rows of the program on one logical processor at high priority,
/// which is what `cargo xtask bench` arranges for the benchmark program from outside. A process
/// inherits the affinity of the process that starts the process, so pinning the process
/// here covers every thread of the run.
#[cfg(windows)]
#[allow(
    unsafe_code,
    reason = "pinning the process asks the kernel, which is an unsafe call"
)]
mod pinned {
    use std::ffi::c_void;

    use sortnet_testkit::timing::PINNED_CORE;

    /// The affinity mask of the run: the bit of [`PINNED_CORE`] alone.
    const AFFINITY_MASK: usize = 1 << PINNED_CORE;

    /// The priority class `HIGH_PRIORITY_CLASS`, which `cargo xtask bench` also asks
    /// PowerShell for, so that the timed thread stays ahead of the ordinary work of the
    /// machine.
    const HIGH_PRIORITY_CLASS: u32 = 0x0080;

    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn SetProcessAffinityMask(process: *mut c_void, affinity_mask: usize) -> i32;
        fn SetPriorityClass(process: *mut c_void, priority_class: u32) -> i32;
    }

    /// `pin` puts the process on one logical processor at high priority, and returns
    /// whether both calls took.
    pub(super) fn pin() -> bool {
        // SAFETY: `GetCurrentProcess` returns the pseudo handle of the running process,
        // which every kernel32 function that takes a process handle accepts. The two
        // calls change nothing but the running process: the calls set the affinity of
        // the process to one of the processors of the machine, and the priority class
        // of the process to one of the classes that a normal process may hold.
        unsafe {
            let process = GetCurrentProcess();
            let affinity = SetProcessAffinityMask(process, AFFINITY_MASK);
            let priority = SetPriorityClass(process, HIGH_PRIORITY_CLASS);
            affinity != 0 && priority != 0
        }
    }
}

/// Outside Windows the program that starts the run pins the run, as `cargo xtask
/// bench` pins the benchmark program with `taskset`.
#[cfg(not(windows))]
mod pinned {
    /// `pin` has nothing to do, because the runner of the run pins the process.
    pub(super) fn pin() -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The header names the columns of a printed row, in the order of the row (rule 9 of
    /// `docs/design-rules.md`).
    #[test]
    fn the_header_names_the_columns_of_a_row() {
        let report = timing::Report {
            fastest: 12.0,
            middle: 12.5,
            mean: 12.75,
            sd: 0.25,
            spread: 1.05,
        };
        let name = named::<u32>(32, 8, End::Largest, "topk_u32_32_k8", "sortnet-avx2");
        let line = printed(&format!("{name},topk,throughput"), &report);
        let columns: [(&str, &str); 13] = [
            ("element", "u32"),
            ("size", "32"),
            ("k", "k8"),
            ("end", "largest"),
            ("listing", "topk_u32_32_k8"),
            ("implementation", "sortnet-avx2"),
            ("row", "topk"),
            ("mode", "throughput"),
            ("min_ns", "12.000"),
            ("median_ns", "12.500"),
            ("mean_ns", "12.750"),
            ("sd_ns", "0.250"),
            ("spread_pct", "5.00"),
        ];
        assert_eq!(HEADER, columns.map(|(name, _)| name).join(","));
        assert_eq!(line, columns.map(|(_, field)| field).join(","));
    }

    /// The check of a row accepts the `K` values of the end in any order, and refuses the values
    /// of the other end, an answer with a value missing, and a call that writes into an
    /// input array.
    #[test]
    fn the_check_of_a_row_refuses_a_wrong_answer() {
        let passes = |end, sorts, wrong: fn(&mut Take<u32, 16, 4>)| {
            let args = Args::parse_from(["topk_time", "--repetitions", "1"]).repeat(1);
            let (rng, listings) = (Rng::new(args.seed), 0);
            let mut run = Run {
                args,
                rng,
                listings,
            };
            let row = std::panic::AssertUnwindSafe(|| run.row("a row", end, sorts, wrong));
            std::panic::catch_unwind(row).is_ok()
        };
        let sort_take: fn(&mut Take<u32, 16, 4>) = |case| {
            case.values.0.sort_unstable();
            case.answer.copy_from_slice(&case.values.0[12..]);
            case.answer.reverse();
        };
        assert!(passes(End::Largest, true, sort_take));
        assert!(!passes(End::Smallest, true, sort_take));
        assert!(!passes(End::Largest, false, sort_take));
        assert!(!passes(End::Largest, true, |case| {
            case.values.0.sort_unstable();
            case.answer.copy_from_slice(&case.values.0[11..15]);
        }));
    }

    /// The select row keeps the values that the reference sort keeps, at both ends. For `f32`
    /// that is the order of `total_cmp`: NaN above every number, and the two zeros apart.
    #[test]
    fn the_select_row_keeps_the_values_of_the_reference_sort() {
        let input = f32::edges();
        for end in [End::Largest, End::Smallest] {
            let mut values = input.clone();
            f32::select_nth(&mut values, end.nth(input.len(), 5));
            let front = end.front(input.len(), 5);
            let wanted = kept::<f32, 5>(&input, end);
            assert!(keeps(&values[front..front + 5], &wanted), "{}", end.word());
        }
    }
}
