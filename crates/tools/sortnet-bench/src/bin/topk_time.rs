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
//! timed block lasts at least 50 microseconds, a measurement keeps the fastest block,
//! and a row keeps the fastest of the five repetitions. The throughput mode times many
//! independent arrays. The latency mode times one array again and again.
//!
//! The two modes read the three rows differently, so a reader must know how before
//! comparing the modes. The `topk` row reads the input array and writes only the
//! answer, so one call does not wait for the call before. The `sort-take` row sorts
//! the input array in place, so every call waits for the store of the previous call.
//! The `rust-select` row copies the array first, which is what a caller that does not
//! own the input must pay, so the row hands `select_nth_unstable` unsorted input on
//! every call of both modes. The time of a select depends on the input, which is why
//! `crates/tools/sortnet-bench/src/main.rs` times Rust's sort in the throughput mode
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

use std::hint::black_box;
use std::process::ExitCode;
use std::time::{Duration, Instant};

use sortnet_mlir::Aligned;
use sortnet_testkit::timing::{self, Mode, Report};
use sortnet_testkit::{Element, End, Order, Rng, expected, keeps, kept};

/// The `--filter` and `--repetitions` loop, the pattern that reads a listing name,
/// and the words of a run whose line does not parse, which every program of the
/// crate includes beside the words of the program.
#[path = "../args.rs"]
mod args;

/// The fields and the initializers that hold the capability tokens of a run, which
/// every program of the crate shares beside the fields of the program.
#[macro_use]
#[path = "../feature_sets.rs"]
mod feature_sets;

/// The columns the program prints. `min_ns` is the fastest repetition of the row and
/// `median_ns` the middle repetition, as the benchmark program prints the two
/// columns, and `mean_ns` and `sd_ns` are the mean and the sample standard deviation
/// of the repetitions. `spread_pct` is the slowest repetition above the fastest, in
/// percent. `ratio_to_sort_take` and `ratio_to_rust_select` divide the `min_ns` of
/// the row by the `min_ns` of the row with the matching name, listing and mode.
const HEADER: &str = "element,size,k,end,listing,implementation,row,mode,min_ns,median_ns,\
                      mean_ns,sd_ns,spread_pct,ratio_to_sort_take,ratio_to_rust_select";

/// The row of one generated top-k listing.
const TOPK: &str = "topk";

/// The row of the generated sort of the shape of the listing and the copy of the `k`
/// values of the sort.
const SORT_TAKE: &str = "sort-take";

/// The baseline row of Rust's own select.
const RUST_SELECT: &str = "rust-select";

/// Random inputs per listing that the run checks every row on before the run times
/// the row.
const CHECK_INPUTS: usize = 3;

/// How long the run works before the run times anything. A core that woke from idle
/// runs at the lowest speed of the core for milliseconds, and a timed block is only 50
/// microseconds long, so the first rows of a cold run would time slow code.
const WARM_UP: Duration = Duration::from_millis(200);

/// The alignment that every aligned form of the family asks the array for (design
/// decision D6).
const ALIGNMENT: usize = 64;

/// What one listing is, as the columns name the listing.
#[derive(Clone, Copy)]
struct Naming {
    /// The type of the values, as the benchmark program names the type.
    element: &'static str,
    /// The name of the listing, as the generated list names the listing.
    listing: &'static str,
    /// The CPU feature set whose listing the rows call.
    implementation: &'static str,
    /// The end of the order the listing answers from.
    end: End,
    /// The count of values of the array.
    size: usize,
    /// The count of values the listing answers with.
    k: usize,
}

feature_sets! {
    struct FeatureSets;

    /// The CPU feature sets whose listings the program times. The family stands at
    /// the AVX-512 feature set too, and `cargo xtask bench` times the AVX-512 rows.
    x86 [avx2, sse42]
        fields {}

    /// NEON, the baseline of the Arm architecture of design decision D23. NEON is the
    /// only feature set with a listing of the family below AVX-512: the `Sve2` token calls
    /// the NEON listing of every shape, because the model of the choice never made an
    /// SVE2 listing of one faster.
    arm [neon]
        fields {}
}

/// The generated ascending sort of `N` values of the implementing type, at one CPU
/// feature set. The `sort-take` row calls the sort, so the compiler checks that every
/// listing the program times has a sort of the matching type, size and feature set
/// beside the listing: a shape whose line `generated/rust/sort_functions.rs` does not hold
/// does not build.
trait GeneratedSort<const N: usize, Token>: Element {
    /// `sort` sorts `values` with the generated ascending sort of `N` values of the
    /// type, which the `token` proves the processor runs.
    fn sort(token: Token, values: &mut Aligned<[Self; N]>);
}

/// The select the `rust-select` row calls: Rust's own, in the order
/// `Element::reference` sorts with, which for `f32` is `total_cmp` (design decision
/// D3). The baseline row of `crates/tools/sortnet-bench/src/main.rs` selects in the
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
    ($($method:ident, $ty:ty, $n:literal, $order:ident, [$($feature_set:ident),* $(,)?], $drop_in:ident;)*) => {
        $(push_sort_feature_sets!($method, $ty, $n, $order, [$($feature_set),*]);)*
    };
}

/// `push_sort_feature_sets!` writes the implementations of an ascending sort, and
/// nothing at all of a descending one, whose answers stand at the other end.
macro_rules! push_sort_feature_sets {
    ($method:ident, $ty:ty, $n:literal, Ascending, [$($feature_set:ident),* $(,)?]) => {
        $(
            timed_feature_set!($feature_set, facts sort_impl_at!(($method, $ty, $n)));
        )*
    };
    ($method:ident, $ty:ty, $n:literal, Descending, [$($feature_set:ident),* $(,)?]) => {};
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

/// `sort_impl_at!` is the handler of that table for an implementation, which stands on
/// the target that assembles the listing of the feature set of the implementation.
macro_rules! sort_impl_at {
    (x86, $token:path, $label:literal, $bits:literal, $word:ident, $shape:tt) => {
        #[cfg(sortnet_asm_x86)]
        sort_impl!($token, $shape);
    };
    (arm, $token:path, $label:literal, $bits:literal, $word:ident, $shape:tt) => {
        #[cfg(sortnet_asm_arm)]
        sort_impl!($token, $shape);
    };
}

/// `sort_impl!` writes the [`GeneratedSort`] implementation of the type and size of a
/// sort, for the token that proves the feature set of the sort.
macro_rules! sort_impl {
    ($token:path, ($method:ident, $ty:ty, $n:literal)) => {
        impl GeneratedSort<$n, $token> for $ty {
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

/// `topk_functions!` writes [`walk_largest`], which checks and times every listing
/// that answers with the largest values, at every CPU feature set that the line of the
/// listing names.
macro_rules! topk_functions {
    ($($method:ident, $ty:ty, $n:literal, $k:literal, [$($feature_set:ident),* $(,)?];)*) => {
        /// `walk_largest` checks and times the three rows of every listing of the
        /// family that answers with the `K` largest values of the array of the
        /// listing, in the order of the generated list.
        #[allow(unused_mut, reason = "an architecture that assembles no listing keeps no arm")]
        fn walk_largest(run: &mut Run, mut rng: &mut Rng) {
            // An architecture that assembles no listing of the family keeps no arm of
            // `topk_row!`, and the body then holds no statement at all.
            let _ = (&*run, &*rng);
            $($(topk_row!(run, rng, $ty, $n, $k, End::Largest, $method, $feature_set);)*)*
        }

        /// Every listing of the end that answers with the largest values, by name, as
        /// the generated list names the listing. The test of the filter reads the
        /// names.
        #[cfg(test)]
        const LARGEST_LISTINGS: &[&str] = &[$(stringify!($method),)*];
    };
}

/// `topk_smallest_functions!` writes [`walk_smallest`], from the line shape of
/// [`topk_functions!`].
macro_rules! topk_smallest_functions {
    ($($method:ident, $ty:ty, $n:literal, $k:literal, [$($feature_set:ident),* $(,)?];)*) => {
        /// `walk_smallest` checks and times the three rows of every listing of the
        /// family that answers with the `K` smallest values of the array of the
        /// listing, in the order of the generated list.
        #[allow(unused_mut, reason = "an architecture that assembles no listing keeps no arm")]
        fn walk_smallest(run: &mut Run, mut rng: &mut Rng) {
            // [`walk_largest`] states the reason above the body of that macro.
            let _ = (&*run, &*rng);
            $($(topk_row!(run, rng, $ty, $n, $k, End::Smallest, $method, $feature_set);)*)*
        }

        /// Every listing of the end that answers with the smallest values, by name, as
        /// the generated list names the listing. The test of the filter reads the
        /// names.
        #[cfg(test)]
        const SMALLEST_LISTINGS: &[&str] = &[$(stringify!($method),)*];
    };
}

/// `topk_row!` checks and times the three rows of one listing at one CPU feature set,
/// through the list of arms of [`timed_feature_set!`].
macro_rules! topk_row {
    ($run:ident, $rng:ident, $ty:ty, $n:literal, $k:literal, $end:expr, $method:ident,
     $feature_set:ident) => {
        timed_feature_set!(
            $feature_set,
            facts topk_row_at!(($run, $rng, $ty, $n, $k, $end, $method))
        );
    };
}

/// `topk_row_at!` is the handler of that table for one row, which stands on the target
/// that assembles the listing of the feature set of the row.
macro_rules! topk_row_at {
    (x86, $token:path, $label:literal, $bits:literal, $word:ident, $row:tt) => {
        #[cfg(sortnet_asm_x86)]
        topk_row_body!($token, $word, $row);
    };
    (arm, $token:path, $label:literal, $bits:literal, $word:ident, $row:tt) => {
        #[cfg(sortnet_asm_arm)]
        topk_row_body!($token, $word, $row);
    };
}

/// `topk_row_body!` reads the three rows of the listing of one feature set whose field
/// of `FeatureSets` holds the token that proves the processor runs the listing. The name of the
/// listing in the `implementation` column is the word of the generated list, prefixed by
/// the name of the program.
macro_rules! topk_row_body {
    ($token:path, $word:ident,
     ($run:ident, $rng:ident, $ty:ty, $n:literal, $k:literal, $end:expr, $method:ident)) => {
        if let Some(cpu) = $run.feature_sets.$word {
            $run.listing::<$ty, $n, $k>(
                &mut $rng,
                &Naming {
                    element: stringify!($ty),
                    listing: stringify!($method),
                    implementation: concat!("sortnet-", stringify!($word)),
                    end: $end,
                    size: $n,
                    k: $k,
                },
                |values, out| cpu.$method(values, out),
                |values| <$ty as GeneratedSort<$n, $token>>::sort(cpu, values),
            );
        }
    };
}

/// The run: the settings of the run, the feature sets that the run times, and the rows
/// that the run measured.
struct Run {
    /// The `--filter` pattern and the `--repetitions` count, read from the command
    /// line by the module that every program of the crate shares.
    args: args::Args,
    /// The feature sets that the processor of the run runs.
    feature_sets: FeatureSets,
    /// The rows measured so far, in the order that the run timed the rows.
    rows: Vec<Row>,
    /// How many rows the run checked before the run timed the rows.
    checked: usize,
    /// How many listings the run timed.
    listings: usize,
}

impl Run {
    /// `listing` checks the three rows of one listing and then times each row in both
    /// modes, so that no row of a wrong answer is timed at all. `topk` calls the
    /// listing and `sort` the generated sort of the type, size and feature set of the
    /// listing. The check runs the very closure that the two modes time, so a row that
    /// passes the check is a row whose timed code answered right. `listing` is never
    /// inlined, so that the compiler compiles the timing loops of every listing as the
    /// small functions of the shape of the listing.
    #[inline(never)]
    fn listing<T, const N: usize, const K: usize>(
        &mut self,
        rng: &mut Rng,
        naming: &Naming,
        mut topk: impl FnMut(&Aligned<[T; N]>, &mut [T; K]),
        mut sort: impl FnMut(&mut Aligned<[T; N]>),
    ) where
        T: Select,
    {
        if !self.args.selects(naming.listing) {
            return;
        }
        eprintln!(
            "{} {} of {} values, {} end",
            naming.implementation,
            naming.listing,
            naming.size,
            naming.end.word(),
        );
        let front = naming.end.front(N, K);
        let nth = naming.end.nth(N, K);
        let mut listed = |case: &mut Take<T, N, K>| topk(&case.values, &mut case.answer);
        let mut sorted = |case: &mut Take<T, N, K>| {
            sort(&mut case.values);
            case.answer
                .copy_from_slice(&case.values.0[front..front + K]);
        };
        let mut selected = |case: &mut Chooser<T, N, K>| {
            case.copy.copy_from_slice(&case.values);
            T::select_nth(&mut case.copy, nth);
            case.answer.copy_from_slice(&case.copy[front..front + K]);
        };
        for _ in 0..CHECK_INPUTS {
            self.checked_row::<T, N, K>(rng, naming, &mut listed, &mut sorted, &mut selected);
            self.checked += 3;
        }
        let mut fill_take = |case: &mut Take<T, N, K>, rng: &mut Rng| {
            case.values.0 = std::array::from_fn(|_| T::random(rng));
        };
        let mut fill_chooser = |case: &mut Chooser<T, N, K>, rng: &mut Rng| {
            case.values = std::array::from_fn(|_| T::random(rng));
        };
        for mode in [Mode::Throughput, Mode::Latency] {
            self.measured(
                naming,
                TOPK,
                mode,
                empty_take(),
                &mut fill_take,
                &mut listed,
            );
            self.measured(
                naming,
                SORT_TAKE,
                mode,
                empty_take(),
                &mut fill_take,
                &mut sorted,
            );
            self.measured(
                naming,
                RUST_SELECT,
                mode,
                empty_chooser(),
                &mut fill_chooser,
                &mut selected,
            );
        }
        self.listings += 1;
    }

    /// `checked_row` runs the three rows of one listing on one random input and stops
    /// the run when a row does not answer with the values that the reference of
    /// `crates/sort-functions/sortnet-mlir/tests/topk.rs` keeps at the end of the listing. The
    /// `sort-take` row is a sort, so the check checks the whole array of the row, not
    /// only the `k` values that the row reads out of the array. The `topk` row and the
    /// `rust-select` row only read the array, so the check checks that both rows left
    /// the array alone.
    fn checked_row<T, const N: usize, const K: usize>(
        &self,
        rng: &mut Rng,
        naming: &Naming,
        listed: &mut impl FnMut(&mut Take<T, N, K>),
        sorted: &mut impl FnMut(&mut Take<T, N, K>),
        selected: &mut impl FnMut(&mut Chooser<T, N, K>),
    ) where
        T: Select,
    {
        let input: [T; N] = std::array::from_fn(|_| T::ordinary(rng));
        let wanted = kept::<T, K>(&input, naming.end);

        let mut case = empty_take::<T, N, K>();
        case.values.0 = input;
        assert!(
            case.values.0.as_ptr().align_offset(ALIGNMENT) == 0,
            "{} takes its array at a {ALIGNMENT}-byte boundary, and this one does not \
             start at one",
            naming.listing,
        );
        listed(&mut case);
        expect_answer(TOPK, naming, &input, &case.answer, &wanted, self.args.seed);
        assert!(
            case.values
                .0
                .iter()
                .zip(&input)
                .all(|(&there, &here)| T::same(there, here)),
            "{} wrote into the {} values it only reads: {input:?} against {:?}",
            naming.listing,
            naming.size,
            case.values.0,
        );

        let mut case = empty_take::<T, N, K>();
        case.values.0 = input;
        sorted(&mut case);
        let sorted_array = expected(&case.values.0, Order::Ascending);
        assert!(
            case.values
                .0
                .iter()
                .zip(&sorted_array)
                .all(|(&there, &here)| T::same(there, here)),
            "{}: the sort of the {SORT_TAKE} row does not sort the {} {} values as the \
             reference does: {:?}",
            naming.listing,
            naming.size,
            naming.element,
            case.values.0,
        );
        expect_answer(
            SORT_TAKE,
            naming,
            &input,
            &case.answer,
            &wanted,
            self.args.seed,
        );

        let mut case = empty_chooser::<T, N, K>();
        case.values = input;
        selected(&mut case);
        expect_answer(
            RUST_SELECT,
            naming,
            &input,
            &case.answer,
            &wanted,
            self.args.seed,
        );
        assert!(
            case.values
                .iter()
                .zip(&input)
                .all(|(&there, &here)| T::same(there, here)),
            "{} partitioned the {} values it only reads, instead of the copy of them: \
             {input:?} against {:?}",
            naming.listing,
            naming.size,
            case.values,
        );
    }

    /// `measured` times one row of one listing, keeps the time of the row, and says
    /// what the time measured.
    /// `fill` writes the values of one generator into one array before every block,
    /// outside the timed part, and `call` is the code the row times.
    fn measured<A: Copy>(
        &mut self,
        naming: &Naming,
        row: &'static str,
        mode: Mode,
        empty: A,
        fill: &mut impl FnMut(&mut A, &mut Rng),
        call: &mut impl FnMut(&mut A),
    ) {
        let name = format!(
            "{} {} {} {}",
            naming.implementation,
            naming.listing,
            naming.end.word(),
            row
        );
        let mut times = timing::timed(self.args.repetitions, mode, empty, fill, call);
        let report = timing::report(&mut times, &name, mode.word());
        eprintln!(
            "  {row} {}: {:.1} ns, {:.1} % over its fastest repetition",
            mode.word(),
            report.fastest,
            (report.spread - 1.0) * 100.0,
        );
        self.rows.push(Row {
            naming: *naming,
            row,
            mode,
            report,
        });
    }

    /// `print` writes the header line and one line per measured row.
    fn print(&self) {
        println!("{HEADER}");
        for row in &self.rows {
            println!(
                "{}",
                row.line(self.ratio(row, SORT_TAKE), self.ratio(row, RUST_SELECT))
            );
        }
    }

    /// `ratio` returns the fastest time of `row` over that of the row named `other` of
    /// listing of `row`, the end of `row` and the mode of `row`, or `None` when the
    /// run measured no such row.
    fn ratio(&self, row: &Row, other: &str) -> Option<f64> {
        self.rows
            .iter()
            .find(|sibling| {
                sibling.naming.listing == row.naming.listing
                    && sibling.naming.implementation == row.naming.implementation
                    && sibling.naming.end == row.naming.end
                    && sibling.mode == row.mode
                    && sibling.row == other
            })
            .map(|other| row.report.fastest / other.report.fastest)
    }
}

/// One measured row, with what the repetitions of the row said.
struct Row {
    /// What the listing of the row is.
    naming: Naming,
    /// The name of the row.
    row: &'static str,
    /// The mode the row was timed in.
    mode: Mode,
    /// What the repetitions of the row said.
    report: Report,
}

impl Row {
    /// `line` returns the CSV line of the row. `to_sort_take` and `to_rust_select` are
    /// the time of the row over the time of the `sort-take` row and the `rust-select`
    /// row of the listing of the row, which [`Run::ratio`] finds.
    fn line(&self, to_sort_take: Option<f64>, to_rust_select: Option<f64>) -> String {
        let naming = self.naming;
        let report = self.report;
        format!(
            "{},{},k{},{},{},{},{},{},{:.3},{:.3},{:.3},{:.3},{:.2},{},{}",
            naming.element,
            naming.size,
            naming.k,
            naming.end.word(),
            naming.listing,
            naming.implementation,
            self.row,
            self.mode.word(),
            report.fastest,
            report.middle,
            report.mean,
            report.sd,
            (report.spread - 1.0) * 100.0,
            to_sort_take.map_or(String::new(), |ratio| format!("{ratio:.3}")),
            to_rust_select.map_or(String::new(), |ratio| format!("{ratio:.3}")),
        )
    }
}

/// The arrays one timed call of the `topk` row or the `sort-take` row works on: the
/// aligned array the listing reads, and the answer that the listing writes. The answer
/// stands inside the timed array, because a block has to keep the store of every call.
#[derive(Clone, Copy)]
struct Take<T, const N: usize, const K: usize> {
    /// The values a call reads, at a 64-byte boundary (design decision D6).
    values: Aligned<[T; N]>,
    /// The `K` values the call answers with.
    answer: [T; K],
}

/// The arrays one timed call of the `rust-select` row works on. The row owns the values
/// of the row, because the row copies the values before the row selects.
#[derive(Clone, Copy)]
struct Chooser<T, const N: usize, const K: usize> {
    /// The values a call reads, unsorted and left alone.
    values: [T; N],
    /// The copy `select_nth_unstable` works on.
    copy: [T; N],
    /// The `K` values the call answers with.
    answer: [T; K],
}

/// `empty_take` returns the arrays of the two listing rows, filled with a value no row
/// keeps: every row fills the array and writes every answer before the timing of the
/// row starts.
fn empty_take<T: Element, const N: usize, const K: usize>() -> Take<T, N, K> {
    Take {
        values: Aligned([T::zero_one(false); N]),
        answer: [T::zero_one(false); K],
    }
}

/// `empty_chooser` returns the arrays of the select row as [`empty_take`] returns the
/// arrays of the two listing rows.
fn empty_chooser<T: Element, const N: usize, const K: usize>() -> Chooser<T, N, K> {
    Chooser {
        values: [T::zero_one(false); N],
        copy: [T::zero_one(false); N],
        answer: [T::zero_one(false); K],
    }
}

/// `problem` returns the words of the case in which `answer` is not the `K` values the
/// reference sort keeps at the end of the listing, sorted as a listing may hand the
/// values back.
fn problem<T: Element, const N: usize, const K: usize>(
    row: &str,
    naming: &Naming,
    input: &[T; N],
    answer: &[T; K],
    wanted: &[T],
    seed: u64,
) -> Option<String> {
    if keeps(answer, wanted) {
        return None;
    }
    Some(format!(
        "{} at {} does not keep the {} {} {} values of the {} end at the {} row: (seed \
         {seed:#X})\ninput  {input:?}\nanswer {:?}\nwanted {wanted:?}",
        naming.listing,
        naming.implementation,
        naming.k,
        naming.element,
        naming.size,
        naming.end.word(),
        row,
        expected(answer, Order::Ascending),
    ))
}

/// `expect_answer` stops the run when `answer` is not what the listing of `naming`
/// promises, with the input that showed the missing answer.
#[allow(clippy::panic, reason = "a row that fails its check cannot be timed")]
fn expect_answer<T: Element, const N: usize, const K: usize>(
    row: &str,
    naming: &Naming,
    input: &[T; N],
    answer: &[T; K],
    wanted: &[T],
    seed: u64,
) {
    if let Some(problem) = problem(row, naming, input, answer, wanted, seed) {
        panic!("{problem}");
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

/// `walk` checks and times every listing of the family that stands below the AVX-512
/// feature set, both ends of every shape, in the order of the two generated lists.
fn walk(run: &mut Run, rng: &mut Rng) {
    walk_largest(run, rng);
    walk_smallest(run, rng);
}

/// `warm_up` sorts arrays of 128 `u32` with the generated sort of one feature set until
/// [`WARM_UP`] has passed, so that the pinned core reaches the speed that the core will
/// hold while the rows are timed. The work is the real work of a row: a listing of that feature
/// set on random values.
fn warm_up<Token>(cpu: Token, rng: &mut Rng)
where
    Token: Copy,
    u32: GeneratedSort<128, Token>,
{
    let mut values = Aligned([0_u32; 128]);
    let start = Instant::now();
    while start.elapsed() < WARM_UP {
        values.0 = std::array::from_fn(|_| u32::random(rng));
        let array = black_box(&mut values);
        <u32 as GeneratedSort<128, Token>>::sort(cpu, array);
        black_box(array);
    }
}

/// `warm_up_every` warms the pinned core on every feature set the run times, so that no
/// listing is timed on a core that has not reached the speed of the run.
fn warm_up_every(sets: &FeatureSets, rng: &mut Rng) {
    #[cfg(sortnet_asm_x86)]
    {
        if let Some(cpu) = sets.avx2 {
            warm_up(cpu, rng);
        }
        if let Some(cpu) = sets.sse42 {
            warm_up(cpu, rng);
        }
    }
    #[cfg(sortnet_asm_arm)]
    if let Some(cpu) = sets.neon {
        warm_up(cpu, rng);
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
    let parsed = match args::Args::parse(std::env::args().skip(1), timing::REPETITIONS) {
        Ok(settings) => settings,
        Err(problem) => return usage(&problem),
    };
    let run_seed = parsed.seed;
    let mut run = Run {
        args: parsed,
        feature_sets: FeatureSets::detect(),
        rows: Vec::new(),
        checked: 0,
        listings: 0,
    };
    if !pinned::pin() {
        eprintln!(
            "warn: the program is not pinned to one processor, so another process can move \
             its rows"
        );
    }
    eprintln!("seed {run_seed:#X}");
    let mut rng = Rng::new(run_seed);
    warm_up_every(&run.feature_sets, &mut rng);
    walk(&mut run, &mut rng);
    eprintln!(
        "{} listings timed, {} rows checked and timed",
        run.listings, run.checked
    );
    if run.listings == 0 {
        eprintln!(
            "warn: no listing of the family stands at a feature set this processor runs, so \
             nothing was timed"
        );
    }
    run.print();
    ExitCode::SUCCESS
}

fn usage(problem: &str) -> ExitCode {
    args::usage(
        problem,
        "sortnet-bench topk_time",
        "topk_time [--filter REGEX] [--repetitions N] [--seed N]",
    )
}

/// The program runs the rows of the program on one logical processor at high priority,
/// which is what `cargo xtask bench` arranges for the benchmark program from outside. A process
/// inherits the affinity of the process that starts the process, so pinning the process
/// here covers every thread of the run.
#[cfg(windows)]
#[allow(unsafe_code)]
mod pinned {
    use std::ffi::c_void;

    use sortnet_testkit::timing::PINNED_CORE;

    /// The affinity mask of the run: the bit of [`PINNED_CORE`] alone.
    const AFFINITY_MASK: usize = 1 << PINNED_CORE;

    /// The priority class `HIGH_PRIORITY_CLASS`, which `cargo xtask bench` also asks
    /// PowerShell for, so that the timed thread stays ahead of the ordinary work of the
    /// machine.
    const HIGH_PRIORITY_CLASS: u32 = 0x0040;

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
    use super::{
        Chooser, End, End::Largest, End::Smallest, HEADER, LARGEST_LISTINGS, Mode, Naming, Report,
        Row, Run, SMALLEST_LISTINGS, SORT_TAKE, Select, TOPK, Take, empty_chooser, empty_take,
        problem,
    };
    use crate::args::{self, Args};
    use sortnet_cli::Filter;
    use sortnet_testkit::timing::SEED;
    use sortnet_testkit::{Element, kept};

    /// The listing that the rows of the tests name.
    const NAMING: Naming = Naming {
        element: "u32",
        listing: "topk_u32_32_k8",
        implementation: "sortnet-avx2",
        end: Largest,
        size: 32,
        k: 8,
    };

    /// `row` returns a row of `name` whose repetitions all took `ns`.
    fn row(name: &'static str, end: End, mode: Mode, ns: f64) -> Row {
        Row {
            naming: Naming { end, ..NAMING },
            row: name,
            mode,
            report: Report {
                fastest: ns,
                middle: ns,
                mean: ns,
                sd: 0.0,
                spread: 1.0,
            },
        }
    }

    /// A printed row has one field for every column of the header, and the fields
    /// follow the order the header names.
    #[test]
    fn a_printed_row_has_one_field_per_header_column() {
        let row = row(TOPK, Largest, Mode::Throughput, 12.0);
        let line = row.line(Some(0.5), Some(2.0));
        assert_eq!(line.split(',').count(), HEADER.split(',').count());
        assert_eq!(
            line,
            "u32,32,k8,largest,topk_u32_32_k8,sortnet-avx2,topk,throughput,12.000,12.000,\
             12.000,0.000,0.00,0.500,2.000"
        );
    }

    /// The two ratios of a row divide by the rows of the listing of the row, with the
    /// end and the mode of the row, never by the rows of another listing, end or mode.
    #[test]
    fn a_ratio_divides_by_the_rows_of_the_same_listing_end_and_mode() {
        let mut run = Run {
            args: Args {
                filter: None,
                repetitions: 5,
                seed: SEED,
            },
            feature_sets: super::FeatureSets::detect(),
            rows: vec![
                row(SORT_TAKE, Largest, Mode::Throughput, 30.0), // The same listing at the other end, which must not answer.
                row(SORT_TAKE, Smallest, Mode::Throughput, 10.0),
                // A row of the other mode, which `ratio` must not pick either.
                row(SORT_TAKE, Largest, Mode::Latency, 5.0),
            ],
            checked: 0,
            listings: 0,
        };
        run.rows
            .insert(0, row(TOPK, Largest, Mode::Throughput, 12.0));
        assert_eq!(run.ratio(&run.rows[0], SORT_TAKE), Some(0.4));
        assert_eq!(run.ratio(&run.rows[0], "rust-select"), None);
    }

    /// The largest form wants the values that an ascending sort keeps at the end of the
    /// array, and the smallest form wants the values that the sort keeps at the front.
    #[test]
    fn each_end_wants_the_values_the_reference_sort_keeps_at_its_own_end() {
        let input: Vec<u32> = (0..16).map(|index| index as u32 * 3).rev().collect();
        // `kept` answers in the order of the reference sort, which is the order a
        // row is checked in. The listing writes the answers of the listing in any
        // order, so the check sorts the answers before the check compares the answers.
        assert_eq!(kept::<u32, 4>(&input, Largest), [36, 39, 42, 45]);
        assert_eq!(kept::<u32, 4>(&input, Smallest), [0, 3, 6, 9]);
    }

    /// An answer of the largest end is not the answer of the smallest end, so the check
    /// of one end rejects the answer of the other, which is what makes the two ends
    /// checked apart and not one.
    #[test]
    fn the_check_of_one_end_rejects_the_answer_of_the_other() {
        let input: [u32; 16] = std::array::from_fn(|index| index as u32 * 3);
        let largest = kept::<u32, 4>(&input, Largest);
        let smallest = kept::<u32, 4>(&input, Smallest);
        let answer: [u32; 4] = largest.clone().try_into().unwrap();
        assert!(
            problem(TOPK, &NAMING, &input, &answer, &smallest, SEED).is_some(),
            "the answer of the largest end passed the check of the smallest end, so the two \
             ends are not checked apart"
        );
        let smallest_answer: [u32; 4] = smallest.clone().try_into().unwrap();
        assert!(
            problem(SORT_TAKE, &NAMING, &input, &smallest_answer, &largest, SEED).is_some(),
            "an answer of the smallest end passed the check of a largest listing"
        );
        assert!(problem(TOPK, &NAMING, &input, &answer, &largest, SEED).is_none());
    }

    /// A row that leaves one answer out is caught, so a listing cannot be timed with an
    /// answer that holds only some of the `k` values of the row.
    #[test]
    fn the_check_of_a_row_rejects_an_answer_with_a_value_missing() {
        let input: [u32; 8] = [7, 3, 1, 8, 5, 2, 6, 4];
        let wanted = kept::<u32, 4>(&input, Largest);
        let answer: [u32; 4] = [8, 7, 6, 3];
        assert!(problem(TOPK, &NAMING, &input, &answer, &wanted, SEED).is_some());
        let exact: [u32; 4] = [6, 8, 5, 7];
        assert!(
            problem(TOPK, &NAMING, &input, &exact, &wanted, SEED).is_none(),
            "the answer of the four largest in any order failed its own check, which shows \
             that the check does not sort the answer before it compares"
        );
    }

    /// Every timed array of the throughput buffer starts the aligned array of the row
    /// at the boundary that the aligned form of the family asks for, and the select row
    /// owns the copy that the row partitions.
    #[test]
    fn every_timed_array_lies_at_the_boundary_the_listing_asks_for() {
        let buffer = vec![empty_take::<u32, 32, 8>(); 3];
        for case in &buffer {
            assert_eq!(case.values.0.as_ptr().align_offset(64), 0);
            assert_eq!(case.values.0.len(), 32);
            assert_eq!(case.answer.len(), 8);
        }
        let case: Chooser<u32, 32, 8> = empty_chooser();
        assert_eq!(case.values.len(), 32);
        assert_eq!(case.copy.len(), 32);
        assert_eq!(case.answer.len(), 8);
        assert_eq!(std::mem::align_of::<Take<u32, 32, 8>>(), 64);
    }

    /// The two ends ask `select_nth_unstable` for the position that leaves the `k`
    /// wanted values on one side of the position.
    #[test]
    fn the_select_position_leaves_the_wanted_values_on_one_side() {
        assert_eq!(Smallest.nth(32, 8), 7);
        assert_eq!(Smallest.front(32, 8), 0);
        assert_eq!(Largest.nth(32, 8), 24);
        assert_eq!(Largest.front(32, 8), 24);
    }

    /// The select row orders as `Element::reference` sorts, which for `f32` is the order
    /// of `total_cmp`: NaN above every number, and the two zeros apart.
    #[test]
    fn the_select_row_of_a_float_follows_the_order_of_total_cmp() {
        let mut values = [
            f32::NAN,
            1.0,
            -0.0,
            f32::NEG_INFINITY,
            0.0,
            f32::INFINITY,
            -1.0,
            2.5,
        ];
        let mut sorted = values;
        f32::reference(&mut sorted);
        // The largest end of a row of eight values that keeps three asks for the
        // position that leaves the three values behind the position.
        let kept = 3;
        let place = Largest.nth(values.len(), kept);
        f32::select_nth(&mut values, place);
        // `select_nth_unstable` partitions and does not sort, so the check compares the
        // answer as the check compares the reference: the values behind the position, in the
        // order of `total_cmp`, which puts NaN above every number and keeps the two
        // zeros apart.
        let mut taken = values[Largest.front(values.len(), kept)..].to_vec();
        let mut wanted = sorted[sorted.len() - kept..].to_vec();
        taken.sort_unstable_by(f32::total_cmp);
        wanted.sort_unstable_by(f32::total_cmp);
        assert!(
            taken
                .iter()
                .zip(&wanted)
                .all(|(&there, &here)| f32::same(there, here)),
            "the select and the reference sort do not keep the same values at the largest \
             end: {taken:?} against {wanted:?}"
        );
    }

    /// The filter keeps the listings that the pattern names and leaves the rest out, so
    /// that one listing can be timed again without the run of the family.
    #[test]
    fn the_filter_keeps_the_listings_it_names() {
        let mut run = Run {
            args: Args {
                filter: Filter::new("u8_128").ok(),
                repetitions: 5,
                seed: SEED,
            },
            feature_sets: super::FeatureSets::detect(),
            rows: Vec::new(),
            checked: 0,
            listings: 0,
        };
        assert!(run.args.selects("topk_u8_128_k8_desc"));
        assert!(!run.args.selects("topk_u8_64_k8"));
        run.args.filter = None;
        assert!(run.args.selects("topk_i16_16_k8"));
    }

    /// Every listing of the family can be timed alone by typing the name of the listing
    /// into `--filter`, which the run reads as a regular expression. A name that holds
    /// a regular expression character need not match the literal name.
    #[test]
    fn every_listing_name_selects_itself() {
        let names: Vec<&str> = LARGEST_LISTINGS
            .iter()
            .chain(SMALLEST_LISTINGS.iter())
            .copied()
            .collect();
        let alone = args::names_that_do_not_select_themselves(&names);
        assert!(
            alone.is_empty(),
            "these listing names do not select themselves: {alone:?}"
        );
    }
}
