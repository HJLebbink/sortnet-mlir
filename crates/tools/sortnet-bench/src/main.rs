//! The benchmark program of design decision D9. `cargo xtask bench` builds it in
//! release mode, pins it to one CPU core, runs it and stores what it prints.
//!
//! It times every generated sort function at every CPU feature set the processor
//! has, Rust's own sort as the baseline, and Intel's x86-simd-sort
//! (`third_party/x86-simd-sort`) as the fastest known AVX-512 code. It prints
//! one CSV row per function, implementation and mode, with the columns of
//! [`header`], and its progress to stderr. xtask adds the columns that describe
//! the run, such as the commit.
//!
//! On x86-64 the feature sets are AVX-512, AVX2 and SSE4.2. On AArch64 Linux they are
//! the two Arm feature sets of design decision D23, NEON and SVE2. The tokens name the
//! feature set in the `implementation` column, so the rows of the two architectures
//! differ and the columns do not.
//!
//! The key-value family of design decision D18 is timed by the same program, beside
//! the baselines that module `kv` names. The filter selects their names as it
//! selects the names of the plain sorts, so `cargo xtask bench --filter kv` times
//! the family, its baselines, and one plain sort as a control.
//!
//! Arguments:
//!
//! - `--filter REGEX` times only the functions whose name matches `REGEX`, a
//!   case-insensitive regular expression, such as `u32_32` or `^sort_u.*_asc$`.
//! - `--repetitions N` times each row N independent times. One repetition is one
//!   timed block, and the loop calibrates how many calls make a block long
//!   enough to measure. The repetitions are the samples of the row: the fastest
//!   is the floor of the code, and their spread is the spread of the row.
//! - `--lengths A-B` replaces the rows of the generated sizes with the rows of every
//!   length in that closed range: the drop-in sort, Rust's sort and Intel's library of the
//!   first `length` values of an array of the size that holds them. `--filter` reads the
//!   name of such a row as it reads the name of a plain sort.
//! - `--seed N` draws the random input of its checks from the seed `N`, a decimal
//!   number or a hexadecimal one that starts with `0x`. A run without the option draws
//!   from `SEED`, so two runs of one command check the same input.

use std::process::ExitCode;

use sortnet_mlir::Aligned;
use sortnet_mlir::{BF16, F16};
use sortnet_testkit::timing::{self, Mode, REPETITIONS};
use sortnet_testkit::{Element, Order, Rng};

#[cfg(all(sortnet_asm_arm, highway_vqsort))]
use crate::vqsort::{Vqsort, VqsortElement};
#[cfg(sortnet_asm_x86)]
use crate::xss::{Xss, XssElement};

/// Intel's x86-simd-sort, the fastest known AVX-512 code. Its build lives in
/// `build.rs`, which builds it on x86-64 only.
#[cfg(sortnet_asm_x86)]
#[allow(unsafe_code)]
mod xss;

/// Google Highway's `VQSort`, a vectorized quicksort that the benchmark uses as
/// the Arm baseline. Its build lives in `build.rs`, which builds it on AArch64
/// Linux and only against the checkout of the library in `third_party/highway`.
#[cfg(all(sortnet_asm_arm, highway_vqsort))]
#[allow(unsafe_code)]
mod vqsort;

/// The key-value rows of design decision D18 and their baselines. The family has a
/// listing at every CPU feature set that builds its key, so its rows exist where a
/// token of that feature set can call one: the AVX-512 listing on x86-64 and the two
/// Arm listings of design decision D23 on AArch64 Linux.
#[cfg(any(sortnet_asm_x86, sortnet_asm_arm))]
mod kv;

/// The two aligned arrays of a key-value row, which `kvwindow` includes as well.
#[cfg(any(sortnet_asm_x86, sortnet_asm_arm))]
mod pair;

/// The `--filter` and `--repetitions` loop, the pattern that reads a row name, and
/// the words of a run whose line does not parse, which every program of this crate
/// includes beside its own.
mod args;

/// The rows of `--lengths`: the drop-in sort of design decision D21, Rust's sort and
/// Intel's library at a length the run names, each on the array of the size that holds
/// that length.
mod lengths;

/// The columns this program prints, in the order it prints them. `cargo xtask bench`
/// finds them by name: the list is [`sortnet_testkit::columns::MEASURED`], which the
/// runner that stores the rows reads them back by, so the header and the reader cannot
/// fall apart. All four times come from the same repetitions of the row: `min_ns` is
/// the fastest repetition and `median_ns` the middle one, and `mean_ns` and `sd_ns` are
/// their mean and their sample standard deviation. Dividing `sd_ns` by the square
/// root of the number of repetitions gives the standard error of the mean, which
/// is what a comparison of two rows needs.
fn header() -> String {
    sortnet_testkit::columns::header(&sortnet_testkit::columns::MEASURED)
}

/// The fields and the initializers that hold the capability tokens of a run, which every
/// program of this crate shares beside its own.
#[macro_use]
#[path = "feature_sets.rs"]
mod feature_sets;

/// `xss_fill!` fills the field of Intel's library, which asks the AVX-512 token because
/// the build of that library uses those instructions too.
#[cfg(sortnet_asm_x86)]
macro_rules! xss_fill {
    ($feature_sets:ident) => {
        $feature_sets.xss = Xss::detect($feature_sets.avx512);
    };
}

/// `vqsort_fill!` fills the field of Google Highway's `VQSort`, which asks the NEON token
/// for the same reason, and stands only where `build.rs` compiled the library.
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

    /// The CPU feature sets this processor has. A processor has the x86 listings, the Arm
    /// listings, or neither, so a build names the feature sets whose listings its
    /// architecture runs, and Rust's sort is the baseline everywhere. AVX-512 FP16
    /// adds the instructions that compare `f16` and AVX10.2 those that compare
    /// `bf16`, so only these two feature sets have listings of the two 16-bit floats
    /// (design decision D3).
    x86 [avx512, avx512fp16, avx102, avx2, sse42]
        fields {
            /// Intel's x86-simd-sort, the baseline of the architecture.
            xss: Option<Xss>,
        }
        fill xss_fill

    /// The two Arm feature sets of design decision D23. NEON is the baseline of the
    /// architecture, and SVE2 is the one feature its listings need. `vqsort` is the
    /// baseline of design decision D23 that the library of Google Highway gives, which
    /// `build.rs` compiles only against a checkout of the library.
    arm [neon, sve2]
        fields {
            #[cfg(highway_vqsort)]
            vqsort: Option<Vqsort>,
        }
        fill vqsort_fill
}

/// The settings of a run and its random generator.
struct Bench {
    /// The `--filter` pattern and the `--repetitions` count, read from the command
    /// line by the module every program of this crate shares.
    args: args::Args,
    /// The closed range of lengths of a `--lengths` run, which replaces the rows of
    /// the generated sizes with the rows of every length in it. `None` is the run of
    /// the sizes, which is what `cargo xtask bench` times.
    lengths: Option<(usize, usize)>,
    rng: Rng,
}

impl Bench {
    /// `measure` times `sort` in `mode` and prints one row. It is never
    /// inlined, so that each sort's timing loop compiles as a small function
    /// of its own.
    ///
    /// The array holds `N` values and `sort` sorts its first `length` of them, which
    /// lets a row of a length between two generated sizes stand on the array of the
    /// size just above it instead of on the largest array of the run. The values behind
    /// the length are never read, so no implementation is timed on work the row does not
    /// ask for. [`timing::check`] draws the values, sorts them once, and answers for every
    /// row of every program of this crate, because the time of a wrong sort means nothing.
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
        let word = match order {
            Order::Ascending => "ascending",
            Order::Descending => "descending",
        };
        let name = format!("{element} {length} {word} {implementation}");
        // The run of `--lengths` has no function name to select a row by: its rows
        // are picked by their own name, the way the printed rows of a run read back.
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
        let mut draw = |values: &mut Aligned<[T; N]>, rng: &mut Rng| {
            for place in values.0[..length].iter_mut() {
                *place = T::random(rng);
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
/// times it at every feature set of that function in both modes, and the list
/// [`FUNCTIONS`] of them. The line names those feature sets, because they differ by
/// element type: only AVX-512 FP16 and AVX10.2 compare the two 16-bit floats.
/// Each is a function of its own, because LLVM needs over ten minutes to
/// optimize one function that holds all of them.
///
/// The drop-in sort `sortnet-sort` is timed for both orders in both modes, at
/// every size that has the masked listing of the AVX-512 feature set, which the last
/// word of the line says: it takes the order as an argument and the length from
/// the slice, and picks the smallest generated size that holds it.
///
/// Rust's sort is timed once per element type and size, for the ascending
/// order and in the throughput mode only: its time depends on the input, and
/// the latency mode sorts input that is already sorted after the first call.
/// x86-simd-sort is timed for the ascending order in both modes: for these
/// sizes it sorts with sorting networks only, whose time does not depend on
/// the input.
///
/// The rows of the Arm feature sets of design decision D23 differ from those of the x86
/// feature sets only in the feature set they name. The drop-in sort has no row on Arm,
/// because it takes the AVX-512 listings only and would repeat the Rust row.
/// Google Highway's `VQSort` has a row there too, timed like x86-simd-sort: the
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
                    for mode in [Mode::Throughput, Mode::Latency] {
                        // On AArch64 Linux the arms of `bench_row!` for x86 feature
                        // sets expand to nothing, so a function with x86 listings
                        // alone would leave both names unread.
                        let _ = (&*feature_sets, mode);
                        $(bench_row!(bench, feature_sets, $ty, $n, element, order, mode, $method, $feature_set);)*
                        bench_drop_in!(bench, feature_sets, $ty, $n, element, order, mode, $order, $drop_in);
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
/// carries, so a function is timed at its own feature sets alone: a method that its
/// feature set crate does not declare does not exist, and a word the table lacks is a
/// compile error.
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
/// the listing times it, and this program keeps that gate itself because `Xss` and
/// `Vqsort` are gated the same way.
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
/// holds the token that proves this processor runs it. The name of the row is the word
/// that the generated list carries, after the name of this program, so the same words
/// name a listing, a row, and the `--filter` pattern that selects it.
/// `sortnet_testkit::columns::listing_implementation` gives that name, which is how
/// `cargo xtask bench` looks the rows of a feature set up in the table it prints.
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
/// the functions that have the masked listing of the AVX-512 feature set. The name
/// covers the copy into the aligned array and back, which the fixed-size
/// functions do not make. The word `no_drop_in` writes nothing: the two 16-bit
/// floats reach the drop-in dispatcher no further than Rust's sort, because no
/// listing of them carries a mask.
macro_rules! bench_drop_in {
    ($bench:ident, $feature_sets:ident, $ty:ty, $n:literal, $element:expr, $order:expr, $mode:expr,
     $sort_order:ident, drop_in) => {
        #[cfg(sortnet_asm_x86)]
        if $feature_sets.avx512.is_some() {
            $bench.measure::<$ty, $n>($element, $n, "sortnet-sort", $order, $mode, |values| {
                sortnet_mlir::sort(&mut values.0, sortnet_mlir::Order::$sort_order);
            });
        }
    };
    ($bench:ident, $feature_sets:ident, $ty:ty, $n:literal, $element:expr, $order:expr, $mode:expr,
     $sort_order:ident, no_drop_in) => {};
}

include!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../generated/rust/sort_functions.rs"
));

fn main() -> ExitCode {
    let mut sweep = None;
    let parsed = match args::Args::parse_with(
        std::env::args().skip(1),
        REPETITIONS,
        &mut |option, value| match (option, value) {
            ("--lengths", Some(text)) => {
                match args::span("--lengths", &text, lengths::MAX_LENGTH) {
                    Ok(span) => {
                        sweep = Some(span);
                        Some(Ok(()))
                    }
                    Err(problem) => Some(Err(problem)),
                }
            }
            _ => None,
        },
    ) {
        Ok(settings) => settings,
        Err(problem) => return usage(&problem),
    };
    let seed = parsed.seed;
    let mut bench = Bench {
        args: parsed,
        lengths: sweep,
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

fn usage(problem: &str) -> ExitCode {
    args::usage(
        problem,
        "sortnet-bench",
        "sortnet-bench [--filter REGEX] [--repetitions N] [--lengths A-B] [--seed N]",
    )
}

#[cfg(test)]
mod tests {
    use sortnet_cli::Filter;
    use sortnet_testkit::timing::SEED;

    use super::FUNCTIONS;
    use crate::args::{self, Args};
    use crate::lengths;

    /// The command line of a run, as `main` hands it to the parser: the words after
    /// the program name.
    fn words(words: &[&str]) -> std::vec::IntoIter<String> {
        words
            .iter()
            .map(|word| (*word).to_string())
            .collect::<Vec<_>>()
            .into_iter()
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

    /// A run that names no option times every function, at the default count of
    /// repetitions, which is what `cargo xtask bench` rests a stored row on.
    #[test]
    fn a_run_that_names_no_option_times_every_function() {
        let settings = Args::parse(std::iter::empty(), 5).unwrap();
        assert!(settings.selects("sort_u32_16_asc"));
        assert_eq!(settings.repetitions, 5);
    }

    /// The two options of the shared line reach the run together, and each keeps its
    /// own meaning: the filter picks the rows, the count picks the samples.
    #[test]
    fn the_parser_keeps_the_filter_and_the_repetitions() {
        let settings =
            Args::parse(words(&["--filter", "u32_16", "--repetitions", "3"]), 5).unwrap();
        assert!(settings.selects("sort_u32_16_asc"));
        assert!(!settings.selects("sort_u64_16_asc"));
        assert_eq!(settings.repetitions, 3);
    }

    /// A line the parser does not understand stops the run with the words that say
    /// why, rather than timing a row no one asked for.
    #[test]
    fn the_parser_reports_a_line_it_does_not_understand() {
        assert_eq!(
            Args::parse(words(&["--repetitions", "0"]), 5).unwrap_err(),
            "--repetitions takes a positive number, not 0"
        );
        assert_eq!(
            Args::parse(words(&["--feature-set", "avx2"]), 5).unwrap_err(),
            "unknown argument --feature-set"
        );
        // An option with nothing after it names no value to read.
        assert_eq!(
            Args::parse(words(&["--filter"]), 5).unwrap_err(),
            "unknown argument --filter"
        );
        assert!(Args::parse(words(&["--filter", "(u32"]), 5).is_err());
    }

    /// `--seed` reads a decimal number and a hexadecimal one that starts with `0x`, a
    /// line without the option leaves the seed every run starts from, and a word that
    /// is no number is refused with the name of the option in its words.
    #[test]
    fn the_seed_option_reads_a_number_and_refuses_a_word_that_is_no_number() {
        assert_eq!(Args::parse(words(&["--seed", "7"]), 5).unwrap().seed, 7);
        assert_eq!(Args::parse(words(&["--seed", "0x10"]), 5).unwrap().seed, 16);
        assert_eq!(Args::parse(words(&[]), 5).unwrap().seed, SEED);
        assert_eq!(
            Args::parse(words(&["--seed", "seven"]), 5).unwrap_err(),
            "--seed takes a number, decimal or 0x hex, not seven"
        );
    }

    /// Every function of the run can be timed on its own by typing its own name into
    /// `--filter`, which the run reads as a regular expression. A name that holds a
    /// regular expression character need not match itself.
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
