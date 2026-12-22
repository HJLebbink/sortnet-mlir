//! The benchmark program of design decision D9. `cargo xtask bench` builds the program in
//! release mode, pins the run to one CPU core, and stores the rows that the run prints.
//!
//! The program times every generated sort function at every CPU feature set the processor
//! has, Rust's own sort as the baseline, and Intel's x86-simd-sort
//! (`third_party/x86-simd-sort`) as the fastest known AVX-512 code. One CSV row names one
//! function, one implementation and one mode, with the columns of [`header`], and the
//! progress of the run goes to stderr. xtask adds the columns that describe the run, such
//! as the commit.
//!
//! On x86-64 the feature sets are AVX-512, AVX2 and SSE4.2. On AArch64 Linux the feature
//! sets are the two Arm feature sets of design decision D23, NEON and SVE2. The tokens name
//! the feature set in the `implementation` column, so the rows of the two architectures
//! differ and the columns do not.
//!
//! The program times the key-value family of design decision D18 beside the baselines that
//! module `kv` names. `--filter` selects the names of the key-value rows as `--filter`
//! selects the names of the plain sorts, so `cargo xtask bench --filter kv` times the
//! family, the baselines of the family, and one plain sort as a control.
//!
//! Arguments:
//!
//! - `--filter REGEX` times only the functions whose name matches `REGEX`, a
//!   case-insensitive regular expression, such as `u32_32` or `^sort_u.*_asc$`.
//! - `--repetitions N` times each row N independent times. One repetition is one
//!   timed block, and the loop calibrates how many calls make a block long
//!   enough to measure. The repetitions are the samples of the row: the fastest
//!   is the floor of the code, and the spread of the repetitions is the spread of
//!   the row.
//! - `--lengths A-B` replaces the rows of the generated sizes with the rows of every
//!   length in that closed range: the drop-in sort, Rust's sort and Intel's library of the
//!   first `length` values of an array of the size that holds the values. `--filter` reads
//!   the name of such a row as `--filter` reads the name of a plain sort.
//! - `--seed N` draws the random input of the checks and the timed arrays of the run from the
//!   seed `N`, a decimal number or a hexadecimal number that starts with `0x`. A run without
//!   the option draws from `SEED`, so two runs of one command sort identical arrays.

use std::process::ExitCode;

use sortnet_mlir::Aligned;
use sortnet_mlir::{BF16, F16};
use sortnet_testkit::timing::{self, Mode, REPETITIONS};
use sortnet_testkit::{Element, Order, Rng, order_word};

#[cfg(all(sortnet_asm_arm, highway_vqsort))]
use crate::vqsort::{Vqsort, VqsortElement};
#[cfg(sortnet_asm_x86)]
use crate::xss::{Xss, XssElement};

/// The key-value rows of design decision D18 and the baselines of the family. The family
/// has a listing at every CPU feature set that builds the key of the family, so the rows
/// exist where a token of that feature set can call a listing: the AVX-512 listing on
/// x86-64 and the two Arm listings of design decision D23 on AArch64 Linux.
#[cfg(any(sortnet_asm_x86, sortnet_asm_arm))]
#[path = "kv.rs"]
mod kv;

use crate::args;

/// The rows of `--lengths`: the drop-in sort of design decision D21, Rust's sort and
/// Intel's library at a length the run names, each on the array of the size that holds
/// that length.
#[path = "lengths.rs"]
mod lengths;

/// The columns of the program, in the order that the program prints the columns. `cargo
/// xtask bench` finds the columns by name: the list is
/// [`sortnet_testkit::columns::MEASURED`], which the runner that stores the rows reads the
/// columns back by, so the header and the reader cannot fall apart. All four times come
/// from one set of repetitions of the row: `min_ns` is the fastest repetition and
/// `median_ns` the middle one, and `mean_ns` and `sd_ns` are the mean and the sample
/// standard deviation of the repetitions. Dividing `sd_ns` by the square root of the
/// number of repetitions gives the standard error of the mean, which is what a comparison
/// of two rows needs.
fn header() -> String {
    sortnet_testkit::columns::header(&sortnet_testkit::columns::MEASURED)
}

/// The fields and the initializers that hold the capability tokens of a run, which every
/// program of the crate shares beside the fields of the program.
#[macro_use]
#[path = "feature_sets.rs"]
mod feature_sets;

/// `xss_fill!` fills the field of Intel's library, which asks the AVX-512 token because
/// the build of the library uses AVX-512 instructions too.
#[cfg(sortnet_asm_x86)]
macro_rules! xss_fill {
    ($feature_sets:ident) => {
        $feature_sets.xss = Xss::detect($feature_sets.avx512);
    };
}

/// `vqsort_fill!` fills the field of Google Highway's `VQSort`, which asks the NEON token
/// because the build of the library uses NEON instructions too, and stands only where
/// `build.rs` compiled the library.
#[cfg(sortnet_asm_arm)]
macro_rules! vqsort_fill {
    ($feature_sets:ident) => {
        #[cfg(highway_vqsort)]
        {
            $feature_sets.vqsort = Vqsort::detect($feature_sets.neon);
        }
    };
}

feature_sets! {
    struct FeatureSets;

    /// The CPU feature sets that the processor has. A processor has the x86 listings, the
    /// Arm listings, or neither, so a build names the feature sets whose listings the
    /// architecture of the build runs, and Rust's sort is the baseline everywhere. AVX-512
    /// FP16 adds the instructions that compare `f16` and AVX10.2 the instructions that
    /// compare `bf16`, so only the two feature sets have listings of the two 16-bit floats
    /// (design decision D3).
    x86 [avx512, avx512fp16, avx102, avx2, sse42]
        fields {
            /// Intel's x86-simd-sort, the baseline of the architecture.
            xss: Option<Xss>,
        }
        fill xss_fill

    /// The two Arm feature sets of design decision D23. NEON is the baseline of the
    /// architecture, and SVE2 is the further feature that the listings of SVE2 need.
    /// `vqsort` is the baseline of design decision D23 that the library of Google Highway
    /// gives, which `build.rs` compiles only against a checkout of the library.
    arm [neon, sve2]
        fields {
            #[cfg(highway_vqsort)]
            vqsort: Option<Vqsort>,
        }
        fill vqsort_fill
}

/// The settings of a run and the random generator of the run.
struct Bench {
    /// The `--filter` pattern and the `--repetitions` count, read from the command
    /// line by the module that every program of the crate shares.
    args: args::Args,
    /// The closed range of lengths of a `--lengths` run, which replaces the rows of
    /// the generated sizes with the rows of every length in the range. `None` is the run
    /// of the sizes, which is what `cargo xtask bench` times.
    lengths: Option<(usize, usize)>,
    rng: Rng,
}

impl Bench {
    /// `measure` times `sort` in `mode` and prints one row. The function is never inlined,
    /// so the timing loop of each sort compiles as a small function of the sort.
    ///
    /// The array holds `N` values and `sort` sorts the first `length` of the values, which
    /// lets a row of a length between two generated sizes stand on the array of the size
    /// just above the length instead of on the largest array of the run. The values behind
    /// the length are never read, so no implementation is timed on work that the row does
    /// not ask for. [`timing::check`] draws the values, sorts the values once, and answers
    /// for every row of every program of the crate, because the time of a wrong sort means
    /// nothing.
    #[inline(never)]
    fn measure<T: Element, const N: usize>(
        &mut self,
        element: &str,
        length: usize,
        implementation: &str,
        order: Order,
        mode: Mode,
        mut sort: impl FnMut(&mut Aligned<[T; N]>),
    ) {
        assert!(
            length <= N,
            "{implementation} sorts {length} {element}, which an array of {N} cannot hold"
        );
        let word = order_word(order);
        let name = format!("{element} {length} {word} {implementation}");
        // The run of `--lengths` has no function name to select a row by, so the filter
        // reads the name of each row, the way the printed rows of a run read back.
        if self.lengths.is_some() && !self.args.selects(&format!("{name} {}", mode.word())) {
            return;
        }
        if let Err(problem) = timing::check(&mut self.rng, order, length, |array| {
            let mut values = Aligned(array);
            sort(&mut values);
            values.0
        }) {
            panic!(
                "{implementation} does not sort {length} {element} in the order of {word}: {problem}"
            );
        }
        let repetitions = self.args.repetitions;
        // Every row starts at the seed of the run, so the implementations of one array type
        // sort equal arrays, and another `--seed` times other arrays.
        let mut arrays = Rng::new(self.args.seed);
        let mut draw = |values: &mut Aligned<[T; N]>, _: &mut Rng| {
            for place in values.0[..length].iter_mut() {
                *place = T::random(&mut arrays);
            }
        };
        let empty = Aligned([T::zero_one(false); N]);
        let mut times = timing::timed(repetitions, mode, empty, &mut draw, &mut sort);
        let report = timing::report(&mut times, &name, mode.word());
        println!(
            "{}",
            sortnet_testkit::columns::printed_row(
                element,
                length,
                word,
                implementation,
                mode.word(),
                &report
            )
        );
    }
}

/// `sort_functions!` writes one function per generated sort function, which
/// times the function at every feature set of the function in both modes, and the list
/// [`FUNCTIONS`] of the functions. The line names the feature sets of a function, because
/// the feature sets differ by element type: only AVX-512 FP16 and AVX10.2 compare the two
/// 16-bit floats. Each timed function stands alone, because LLVM needs over ten minutes
/// to optimize one function that holds all of the listings.
///
/// The drop-in sort `sortnet-sort` is timed for both orders, at every size that has the
/// masked listing of the AVX-512 feature set, which the last word of the line says. The drop-in sort takes the order as an argument and the length
/// from the slice, and picks the smallest generated size that holds the length.
///
/// Rust's sort is timed once per element type and size, for the ascending order.
///
/// The drop-in sort and Rust's sort are timed in the throughput mode only: the time of
/// both sorts depends on the input, and the latency mode sorts input that is already
/// sorted after the first call.
/// x86-simd-sort is timed for the ascending order in both modes: for the sizes of the run
/// the library sorts with sorting networks only, whose time does not depend on the input.
///
/// The rows of the Arm feature sets of design decision D23 differ from the rows of the
/// x86 feature sets only in the feature set that the rows name.
/// Google Highway's `VQSort` has a row on Arm too, timed like x86-simd-sort: the
/// ascending order in both modes, for the eight types the library sorts
/// (`crates/tools/sortnet-bench/src/vqsort.rs`).
macro_rules! sort_functions {
    ($($method:ident, $ty:ty, $n:literal, $order:ident, [$($feature_set:ident),* $(,)?], $drop_in:ident;)*) => {
        $(
            fn $method(bench: &mut Bench, feature_sets: &FeatureSets) {
                    let element = stringify!($ty);
                    let order = Order::$order;
                    if let Order::Ascending = order {
                        bench.measure::<$ty, $n>(
                            element,
                            $n,
                            "rust-sort_unstable",
                            order,
                            Mode::Throughput,
                            |values| <$ty as Element>::reference(&mut values.0),
                        );
                    }
                    bench_drop_in!(bench, feature_sets, $ty, $n, element, order, $order, $drop_in);
                    for mode in [Mode::Throughput, Mode::Latency] {
                        // On AArch64 Linux the arms of `bench_row!` for x86 feature
                        // sets expand to nothing, so a function with x86 listings
                        // alone would leave both names unread.
                        let _ = (&*feature_sets, mode);
                        $(bench_row!(bench, feature_sets, $ty, $n, element, order, mode, $method, $feature_set);)*
                        #[cfg(sortnet_asm_x86)]
                        if let (Some(xss), Order::Ascending) = (feature_sets.xss, order) {
                            if <$ty as XssElement>::supported(xss) {
                                bench.measure::<$ty, $n>(element, $n, "x86-simd-sort", order, mode, |values| <$ty as XssElement>::sort(xss, &mut values.0));
                            }
                        }
                        #[cfg(all(sortnet_asm_arm, highway_vqsort))]
                        if let (Some(vqsort), Order::Ascending) = (feature_sets.vqsort, order) {
                            if <$ty as VqsortElement>::supported(vqsort) {
                                bench.measure::<$ty, $n>(element, $n, "highway-vqsort", order, mode, |values| <$ty as VqsortElement>::sort(vqsort, &mut values.0));
                            }
                        }
                    }
            }
        )*

        /// Every generated sort function, by name.
        const FUNCTIONS: &[(&str, fn(&mut Bench, &FeatureSets))] = &[$((stringify!($method), $method)),*];
    };
}

/// `bench_row!` writes the two timed calls of one function at one CPU feature set, and
/// names the feature set in the `implementation` column. The table of
/// `sortnet_testkit::offer_at` gives the token type of the word the generated list
/// carries, so a function is timed at the feature sets of the function alone: a method
/// that the crate of the feature set does not declare does not exist, and a word the
/// table lacks is a compile error.
macro_rules! bench_row {
    ($bench:expr, $feature_sets:expr, $ty:ty, $n:literal, $element:expr, $order:expr, $mode:expr,
     $method:ident, $feature_set:ident) => {
        sortnet_testkit::offer_at!(
            $feature_set,
            facts bench_at!((
                $bench, $feature_sets, $ty, $n, $element, $order, $mode, $method
            ))
        );
    };
}

/// `bench_at!` is the handler of that table for one row. Only the target that assembles
/// the listing times the listing. The program applies that gate here, because `Xss` and
/// `Vqsort` stand behind the cfg of the architecture that builds each library.
macro_rules! bench_at {
    (x86, $token:path, $label:literal, $bits:literal, $word:ident, $row:tt) => {
        #[cfg(sortnet_asm_x86)]
        bench_row_body!($word, $row);
    };
    (arm, $token:path, $label:literal, $bits:literal, $word:ident, $row:tt) => {
        #[cfg(sortnet_asm_arm)]
        bench_row_body!($word, $row);
    };
}

/// `bench_row_body!` times the listing of one feature set whose field of `FeatureSets`
/// holds the token that proves the processor runs the feature set of the token. The name
/// of the row is the word that the generated list carries, after the name of the program,
/// so one word names a listing, a row, and the `--filter` pattern that selects the row.
/// `sortnet_testkit::columns::listing_implementation` gives that name, which is how
/// `cargo xtask bench` looks the rows of a feature set up in the table of the run.
macro_rules! bench_row_body {
    ($word:ident,
     ($bench:expr, $feature_sets:expr, $ty:ty, $n:literal, $element:expr, $order:expr,
      $mode:expr, $method:ident)) => {
        if let Some(token) = $feature_sets.$word {
            $bench.measure::<$ty, $n>(
                $element,
                $n,
                &sortnet_testkit::columns::listing_implementation(stringify!($word)),
                $order,
                $mode,
                |values| token.$method(values),
            );
        }
    };
}

/// `bench_drop_in!` writes the row of the drop-in sort of design decision D21, for
/// the functions that have the masked listing of the AVX-512 feature set. The word `no_drop_in` writes nothing: the two 16-bit
/// floats reach the drop-in dispatcher no further than Rust's sort, because no listing of
/// the two 16-bit floats carries a mask.
macro_rules! bench_drop_in {
    ($bench:ident, $feature_sets:ident, $ty:ty, $n:literal, $element:expr, $order:expr,
     $sort_order:ident, drop_in) => {
        $bench.measure::<$ty, $n>(
            $element,
            $n,
            "sortnet-sort",
            $order,
            Mode::Throughput,
            |values| {
                sortnet_mlir::sort(&mut values.0, sortnet_mlir::Order::$sort_order);
            },
        );
    };
    ($bench:ident, $feature_sets:ident, $ty:ty, $n:literal, $element:expr, $order:expr,
     $sort_order:ident, no_drop_in) => {};
}

include!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../generated/rust/sort_functions.rs"
));

/// Times the generated sort functions against Rust's sort and the other libraries
/// (design decision D9).
#[derive(clap::Parser)]
struct Line {
    #[command(flatten)]
    args: args::Args,
    /// Time every length of the closed range `A-B` with the sweep instead of the rows.
    #[arg(long, value_parser = |text: &str| args::span("--lengths", text, lengths::MAX_LENGTH))]
    lengths: Option<(usize, usize)>,
}

/// `run` reads the command line, times the rows and prints the table.
pub fn run() -> ExitCode {
    let line = <Line as clap::Parser>::parse();
    let parsed = line.args.repeat(REPETITIONS);
    let seed = parsed.seed;
    let mut bench = Bench {
        args: parsed,
        lengths: line.lengths,
        rng: Rng::new(seed),
    };
    let feature_sets = FeatureSets::detect();
    println!("{}", header());
    if let Some(span) = bench.lengths {
        lengths::walk(&mut bench, &feature_sets, span);
        return ExitCode::SUCCESS;
    }
    for (name, function) in FUNCTIONS {
        if bench.args.selects(name) {
            eprintln!("{name}");
            function(&mut bench, &feature_sets);
        }
    }
    #[cfg(any(sortnet_asm_x86, sortnet_asm_arm))]
    kv::walk(&mut bench, &feature_sets);
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use sortnet_cli::Filter;
    use sortnet_testkit::timing::SEED;

    use clap::Parser;

    use super::lengths;
    use super::{FUNCTIONS, Line};
    use crate::args::{self, Args};

    /// `parse` reads `words`, the command line after the program name, as `main` reads
    /// the line of a program whose own count of repetitions is 5, or returns the message
    /// of `clap` for a line it refuses.
    fn parse(words: &[&str]) -> Result<Args, String> {
        Line::try_parse_from(std::iter::once("sortnet-bench").chain(words.iter().copied()))
            .map(|line| line.args.repeat(5))
            .map_err(|error| error.to_string())
    }

    #[test]
    fn filter_matches_the_function_name() {
        let u32_16 = Filter::new("u32_16").unwrap();
        assert!(u32_16.selects("sort_u32_16_asc"));
        assert!(u32_16.selects("sort_U32_16_desc"));
        assert!(!u32_16.selects("sort_u64_16_asc"));
    }

    #[test]
    fn filter_can_be_anchored() {
        let ascending = Filter::new(r"^sort_u\d+_16_asc$").unwrap();
        assert!(ascending.selects("sort_u32_16_asc"));
        assert!(!ascending.selects("sort_u32_16_desc"));
    }

    #[test]
    fn an_invalid_filter_is_rejected() {
        assert!(Filter::new("(u32").is_err());
    }

    /// The header line names the nine columns of a measured row, in the order a row
    /// prints them, because `cargo xtask bench --compare` and a spreadsheet read the line
    /// (rule 9 of `docs/design-rules.md`).
    #[test]
    fn the_header_line_names_the_columns_a_row_prints() {
        assert_eq!(
            super::header(),
            "element,size,order,implementation,mode,min_ns,median_ns,mean_ns,sd_ns"
        );
    }

    /// A run that names no option times every function, at the default count of
    /// repetitions, which is what `cargo xtask bench` rests a stored row on.
    #[test]
    fn a_run_that_names_no_option_times_every_function() {
        let settings = parse(&[]).unwrap();
        assert!(settings.selects("sort_u32_16_asc"));
        assert_eq!(settings.repetitions, 5);
    }

    /// The two options of the shared line reach the run together, and each keeps a
    /// separate meaning: the filter picks the rows, the count picks the samples.
    #[test]
    fn the_parser_keeps_the_filter_and_the_repetitions() {
        let settings = parse(&["--filter", "u32_16", "--repetitions", "3"]).unwrap();
        assert!(settings.selects("sort_u32_16_asc"));
        assert!(!settings.selects("sort_u64_16_asc"));
        assert_eq!(settings.repetitions, 3);
    }

    /// A line the parser does not understand stops the run with a message that names
    /// the word, rather than timing a row no one asked for.
    #[test]
    fn the_parser_reports_a_line_it_does_not_understand() {
        for (line, named) in [
            (&["--repetitions", "0"][..], "--repetitions"),
            (&["--feature-set", "avx2"][..], "--feature-set"),
            (&["--filter"][..], "--filter"),
            (&["--filter", "(u32"][..], "(u32"),
            (&["--lengths", "64-8"][..], "64-8"),
        ] {
            let message = parse(line).unwrap_err();
            assert!(message.contains(named), "{line:?}: {message}");
        }
    }

    /// `--seed` reads a decimal number and a hexadecimal one that starts with `0x`, a
    /// line without the option leaves the seed every run starts from, and a word that
    /// is no number is refused with the words of the seed reader.
    #[test]
    fn the_seed_option_reads_a_number_and_refuses_a_word_that_is_no_number() {
        assert_eq!(parse(&["--seed", "7"]).unwrap().seed, 7);
        assert_eq!(parse(&["--seed", "0x10"]).unwrap().seed, 16);
        assert_eq!(parse(&[]).unwrap().seed, SEED);
        let message = parse(&["--seed", "seven"]).unwrap_err();
        assert!(
            message.contains("--seed takes a number, decimal or 0x hex, not seven"),
            "{message}"
        );
    }

    /// Every function of the run can be timed alone by typing the name of the function
    /// into `--filter`, which the run reads as a regular expression. A name that holds a
    /// regular expression character need not match the literal name.
    #[test]
    fn every_function_name_selects_itself() {
        let names: Vec<&str> = FUNCTIONS.iter().map(|(name, _)| *name).collect();
        let alone = args::names_that_do_not_select_themselves(&names);
        assert!(
            alone.is_empty(),
            "these function names do not select themselves: {alone:?}"
        );
    }

    /// `--lengths` reads a closed range the sweep reaches, both ends included. A line
    /// that names no range, a range the other way round, or one that reaches past the
    /// rows that say anything is a line the run cannot time.
    #[test]
    fn the_lengths_option_reads_a_closed_range_the_sweep_reaches() {
        let span = |text: &str| args::span("--lengths", text, lengths::MAX_LENGTH);
        assert_eq!(span("8-64"), Ok((8, 64)));
        assert_eq!(span("0-0"), Ok((0, 0)));
        assert_eq!(
            span(&format!("0-{}", lengths::MAX_LENGTH)),
            Ok((0, lengths::MAX_LENGTH))
        );
        assert!(span("64-8").is_err());
        assert!(span("64").is_err());
        assert!(span("a-b").is_err());
        assert!(span(&format!("0-{}", lengths::MAX_LENGTH + 1)).is_err());
    }
}
