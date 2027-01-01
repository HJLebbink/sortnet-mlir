//! The benchmark program of design decision D9. `cargo xtask bench` builds the program in
//! release mode, pins the run to one CPU core, and stores the rows that the run prints.
//!
//! The program times every generated sort function at every CPU feature set the processor
//! has, Rust's own sort as the baseline, and Intel's x86-simd-sort
//! (`third_party/x86-simd-sort`) as the fastest known AVX-512 code. One CSV row names one
//! function, one implementation and one mode, with the columns of
//! [`sortnet_testkit::columns::MEASURED`], and the progress of the run goes to stderr. xtask adds
//! the columns that describe the run, such as the commit.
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
//!   length in that closed range: the drop-in sort, Rust's sort and the vector library of the
//!   architecture, on the first `length` values of an array of the size that holds the values.
//!   `--filter` reads the name of such a row as `--filter` reads the name of a plain sort.
//! - `--seed N` draws the random input of the checks and the timed arrays of the run from the
//!   seed `N`, a decimal number or a hexadecimal number that starts with `0x`. A run without
//!   the option draws from `SEED`, so two runs of one command sort identical arrays.

use std::collections::HashSet;
use std::process::ExitCode;

use sortnet_mlir::{Aligned, BF16, F16, N64};
use sortnet_testkit::timing::{self, Mode, REPETITIONS};
use sortnet_testkit::{Element, Order, Rng, columns, order_word};

use crate::args;
use crate::library::{self, Sorts, Token};

/// The key-value rows of design decision D18 and the baselines of the family. The family
/// has a listing at every CPU feature set that builds the key of the family, so the rows
/// exist where a token of that feature set can call a listing: the AVX-512 listing on
/// x86-64 and the two Arm listings of design decision D23 on AArch64 Linux.
#[cfg(any(sortnet_asm_x86, sortnet_asm_arm))]
#[path = "kv.rs"]
mod kv;

/// The rows of `--lengths`: the drop-in sort of design decision D21, Rust's sort and the
/// vector library of the architecture at a length the run names, each on the array of the
/// size that holds that length.
#[path = "lengths.rs"]
mod lengths;

/// The timed functions of a list, by name.
type Functions = &'static [(&'static str, fn(&mut Bench))];

/// The settings of a run, the random generator of the checks, and the rows printed so far.
struct Bench {
    /// The `--filter` pattern and the `--repetitions` count, read from the command
    /// line by the module that every program of the crate shares.
    args: args::Args,
    /// The closed range of lengths of a `--lengths` run, which replaces the rows of
    /// the generated sizes with the rows of every length in the range. `None` is the run
    /// of the sizes, which is what `cargo xtask bench` times.
    lengths: Option<(usize, usize)>,
    rng: Rng,
    /// The names of the printed rows.
    printed: HashSet<String>,
}

/// `named` returns the name of a row: the five columns that identify a measurement, with a
/// space between two columns.
fn named(element: &str, length: usize, order: Order, implementation: &str, mode: Mode) -> String {
    let (order, mode) = (order_word(order), mode.word());
    format!("{element} {length} {order} {implementation} {mode}")
}

/// `printed` returns the printed line of the row that [`named`] names `row`: a comma in place of
/// each space, and the four times of `report` behind the name.
fn printed(row: &str, report: &timing::Report) -> String {
    format!(
        "{},{}",
        row.replace(' ', ","),
        columns::times(report).join(",")
    )
}

impl Bench {
    /// `new` returns the run that the command line `line` asks for.
    fn new(line: Line) -> Bench {
        let args = line.args.repeat(REPETITIONS);
        Bench {
            rng: Rng::new(args.seed),
            args,
            lengths: line.lengths,
            printed: HashSet::new(),
        }
    }

    /// `run` calls every function of `functions` whose name the filter selects.
    fn run(&mut self, functions: Functions) {
        for (name, function) in functions {
            if self.args.selects(name) {
                eprintln!("{name}");
                function(self);
            }
        }
    }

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
        let row = named(element, length, order, implementation, mode);
        // The run of `--lengths` has no function name to select a row by, so the filter
        // reads the name of each row, the way the printed rows of a run read back.
        if self.lengths.is_some() && !self.args.selects(&row) {
            return;
        }
        if let Err(problem) = timing::check(&mut self.rng, order, length, |array| {
            let mut values = Aligned(array);
            sort(&mut values);
            values.0
        }) {
            panic!(
                "{row} does not sort (seed {:#X}): {problem}",
                self.args.seed
            );
        }
        let empty = Aligned([T::zero_one(false); N]);
        let draw = |values: &mut Aligned<[T; N]>, rng: &mut Rng| {
            values.0[..length].fill_with(|| T::random(rng));
        };
        self.time(&row, mode, empty, draw, sort);
    }

    /// `time` times `sort` in `mode` on the arrays that `draw` fills, and prints the row
    /// named `row`. Two rows of one name would overwrite each other in the results file, so
    /// the second one stops the run.
    fn time<A: Copy>(
        &mut self,
        row: &str,
        mode: Mode,
        empty: A,
        mut draw: impl FnMut(&mut A, &mut Rng),
        mut sort: impl FnMut(&mut A),
    ) {
        assert!(self.printed.insert(row.to_string()), "{row} stands twice");
        // Every row starts at the seed of the run, so the implementations of one array type
        // sort equal arrays, and another `--seed` times other arrays.
        let mut arrays = Rng::new(self.args.seed);
        let mut draw = |array: &mut A, _: &mut Rng| draw(array, &mut arrays);
        let repetitions = self.args.repetitions;
        let mut times = timing::timed(repetitions, mode, empty, &mut draw, &mut sort);
        println!("{}", printed(row, &timing::report(&mut times, row, "")));
    }

    /// `measure_library` times the vector library of the architecture on the first `length`
    /// values of an array of `N` of `T`, in ascending order, where the library sorts the
    /// type. The build may hold no library, and the processor may not run the library. The
    /// latency mode has a row up to the network limit of the library alone.
    fn measure_library<T: Element + Sorts, const N: usize>(
        &mut self,
        element: &str,
        length: usize,
    ) {
        let Some(library) = Token::detect().filter(|&library| T::supported(library)) else {
            return;
        };
        for mode in [Mode::Throughput, Mode::Latency] {
            if mode.suits(length, T::NETWORK_LIMIT) {
                self.measure::<T, N>(
                    element,
                    length,
                    library::WORD,
                    Order::Ascending,
                    mode,
                    |values| <T as Sorts>::sort(library, &mut values.0[..length]),
                );
            }
        }
    }

    /// `measure_rust` times Rust's sort of the first `length` values of an array of `N` of
    /// `T`, in ascending order. The time depends on the input, and the latency mode sorts an
    /// array that the call before already left sorted, so the row is a throughput row.
    fn measure_rust<T: Element, const N: usize>(&mut self, element: &str, length: usize) {
        self.measure::<T, N>(
            element,
            length,
            "rust-sort_unstable",
            Order::Ascending,
            Mode::Throughput,
            |values| T::reference(&mut values.0[..length]),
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
/// masked listing of the AVX-512 feature set, which the last word of the line says. The
/// drop-in sort takes the order as an argument and the length from the slice, and picks the
/// smallest generated size that holds the length. The time of the drop-in sort depends on
/// the input, as the time of Rust's sort does, so both have a throughput row alone.
///
/// Rust's sort and the vector library of the architecture are timed once per element type
/// and size, for the ascending order.
macro_rules! sort_functions {
    ($($method:ident, $ty:ty, $n:literal, $order:ident, [$($feature_set:ident),* $(,)?],
       $drop_in:ident;)*) => {
        $(
            fn $method(bench: &mut Bench) {
                let (element, order) = (stringify!($ty), Order::$order);
                if order == Order::Ascending {
                    bench.measure_rust::<$ty, $n>(element, $n);
                }
                $drop_in!(bench.measure::<$ty, $n>(
                    element,
                    $n,
                    "sortnet-sort",
                    order,
                    Mode::Throughput,
                    |values| sortnet_mlir::sort_unstable_with_order(&mut values.0, Order::$order),
                ));
                for mode in [Mode::Throughput, Mode::Latency] {
                    // A target that assembles none of the listings of a function reads no
                    // mode here.
                    let _ = mode;
                    $(sortnet_testkit::offer_at!(
                        $feature_set,
                        on_target bench_row!((bench, $ty, $n, element, order, mode, $method))
                    );)*
                }
                if order == Order::Ascending {
                    bench.measure_library::<$ty, $n>(element, $n);
                }
            }
        )*

        /// Every generated sort function, by name.
        const FUNCTIONS: Functions = &[$((stringify!($method), $method)),*];
    };
}

/// `bench_row!` times the listing of one feature set, where the processor runs the feature
/// set. The table of `sortnet_testkit::offer_at` gives the token type of the word that the
/// generated list carries, and a word the table lacks is a compile error. One word names a
/// listing, a row, and the `--filter` pattern that selects the row:
/// `sortnet_testkit::columns::listing_implementation` gives the name of the row, which is how
/// `cargo xtask bench` looks the rows of a feature set up in the table of the run.
macro_rules! bench_row {
    ($token:path, $word:ident,
     ($bench:ident, $ty:ty, $n:literal, $element:ident, $order:ident, $mode:ident,
      $method:ident)) => {
        if let Some(token) = <$token>::detect() {
            $bench.measure::<$ty, $n>(
                $element,
                $n,
                &columns::listing_implementation(stringify!($word)),
                $order,
                $mode,
                |values| token.$method(values),
            );
        }
    };
}

/// `drop_in!` writes the row of the drop-in sort of design decision D21, for a function that
/// has the masked listing of the AVX-512 feature set.
macro_rules! drop_in {
    ($($row:tt)*) => {
        $($row)*
    };
}

/// `no_drop_in!` writes nothing: the two 16-bit floats reach the drop-in dispatcher no
/// further than Rust's sort, because no listing of the two 16-bit floats carries a mask.
macro_rules! no_drop_in {
    ($($row:tt)*) => {};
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

/// `run` reads the command line, times the rows and prints the table. The columns of the
/// table are [`columns::MEASURED`], which `cargo xtask bench` reads the rows back by. All four
/// times come from one set of repetitions of the row: `min_ns` is the fastest repetition and
/// `median_ns` the middle one, and `mean_ns` and `sd_ns` are the mean and the sample
/// standard deviation of the repetitions. Dividing `sd_ns` by the square root of the
/// number of repetitions gives the standard error of the mean, which is what a comparison
/// of two rows needs.
pub fn run() -> ExitCode {
    let mut bench = Bench::new(<Line as clap::Parser>::parse());
    println!("{}", columns::header(&columns::MEASURED));
    if let Some(span) = bench.lengths {
        lengths::walk(&mut bench, span);
        return ExitCode::SUCCESS;
    }
    bench.run(FUNCTIONS);
    #[cfg(any(sortnet_asm_x86, sortnet_asm_arm))]
    kv::walk(&mut bench);
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use clap::Parser;
    use sortnet_testkit::timing::SEED;

    use super::*;

    /// The printed line of a row holds one field for every column that the header names, in the
    /// order of the header, so no time stands under the heading of another column
    /// (`docs/design-rules.md` rule 9).
    #[test]
    fn a_printed_row_holds_one_field_for_every_measured_column() {
        let report = timing::Report {
            fastest: 1.5,
            middle: 2.5,
            mean: 3.5,
            sd: 4.5,
            spread: 3.0,
        };
        let row = named("u32", 16, Order::Ascending, "sortnet-avx512", Mode::Latency);
        let (header, line) = (columns::header(&columns::MEASURED), printed(&row, &report));
        assert_eq!(
            header,
            "element,size,order,implementation,mode,min_ns,median_ns,mean_ns,sd_ns"
        );
        assert_eq!(
            line,
            "u32,16,ascending,sortnet-avx512,latency,1.500,2.500,3.500,4.500"
        );
    }

    /// `run_of` returns the run of `words`, the command line after the program name, or the
    /// message of `clap` for a line that `clap` refuses.
    fn run_of(words: &[&str]) -> Result<Bench, String> {
        Line::try_parse_from(std::iter::once("sortnet-bench").chain(words.iter().copied()))
            .map(Bench::new)
            .map_err(|error| error.to_string())
    }

    /// A line without an option takes the count of repetitions that `cargo xtask bench` rests a
    /// stored row on and the seed every run starts from, and each option changes one setting.
    /// `--lengths` includes both ends of the range.
    #[test]
    fn each_option_of_the_line_reaches_one_setting() {
        let every = format!("0-{}", lengths::MAX_LENGTH);
        for (words, settings) in [
            (&[][..], (REPETITIONS, SEED, None)),
            (&["--repetitions", "3"], (3, SEED, None)),
            (&["--seed", "7"], (REPETITIONS, 7, None)),
            (&["--seed", "0x10"], (REPETITIONS, 16, None)),
            (&["--lengths", "8-64"], (REPETITIONS, SEED, Some((8, 64)))),
            (
                &["--lengths", &every],
                (REPETITIONS, SEED, Some((0, lengths::MAX_LENGTH))),
            ),
        ] {
            let run = run_of(words).unwrap();
            let read = (run.args.repetitions, run.args.seed, run.lengths);
            assert_eq!(read, settings, "{words:?}");
        }
    }

    /// `--filter` reads a regular expression that ignores the case of a name, and a line
    /// without the option times every function.
    #[test]
    fn the_filter_selects_the_names_that_the_pattern_matches() {
        let anchored = &["--filter", r"^sort_u\d+_16_asc$"][..];
        for (words, name, selected) in [
            (&[][..], "sort_u32_16_asc", true),
            (&["--filter", "u32_16"], "sort_U32_16_desc", true),
            (&["--filter", "u32_16"], "sort_u64_16_asc", false),
            (anchored, "sort_u32_16_asc", true),
            (anchored, "sort_u32_16_desc", false),
        ] {
            let selects = run_of(words).unwrap().args.selects(name);
            assert_eq!(selects, selected, "{words:?} {name}");
        }
    }

    /// A line the parser does not understand stops the run with a message that names
    /// the word, rather than timing a row no one asked for.
    #[test]
    fn the_parser_reports_a_line_it_does_not_understand() {
        let past = format!("0-{}", lengths::MAX_LENGTH + 1);
        for (line, named) in [
            (&["--repetitions", "0"][..], "--repetitions"),
            (&["--feature-set", "avx2"], "--feature-set"),
            (&["--filter"], "--filter"),
            (&["--filter", "(u32"], "(u32"),
            (&["--seed", "seven"], "0x hex, not seven"),
            (&["--lengths", "64-8"], "not 64-8"),
            (&["--lengths", "64"], "not 64"),
            (&["--lengths", "a-b"], "not a-b"),
            (&["--lengths", &past], &past),
        ] {
            let message = run_of(line).err().unwrap_or_default();
            assert!(message.contains(named), "{line:?}: {message}");
        }
    }
}
