//! The steps the programs of the long tables share: `longsort`, `kvlongsort` and
//! `kvwindow`. Each of them includes this module beside its own and keeps its own options.
//! The module reads the lists an option names and the options the three tables share, runs a
//! table on a thread with a large stack, words the note of a row from a busy machine, and
//! walks the lengths and the pairs of types of a run.

use std::str::FromStr;

use sortnet_testkit::timing::{Report, SEED, seed_of};

/// The options the long tables share beside their own: the timed blocks of one row, the seed
/// a row draws its values from, and the check a row passes before it is timed.
pub(crate) struct Shared {
    /// The timed blocks of one row.
    pub(crate) repetitions: usize,
    /// The seed a row draws its values from.
    pub(crate) seed: u64,
    /// Whether a row is checked before it is timed.
    pub(crate) check: bool,
}

impl Shared {
    /// `new` starts the shared settings of a table: `repetitions` timed blocks of one row,
    /// the seed every run starts from, and the check that runs before the timing.
    pub(crate) fn new(repetitions: usize) -> Shared {
        Shared {
            repetitions,
            seed: SEED,
            check: true,
        }
    }

    /// `option` reads `name` and its `value` when they name one of the shared options, and
    /// answers whether it did. A value the option cannot read stops the run.
    pub(crate) fn option(&mut self, name: &str, value: &str) -> bool {
        match name {
            "--repetitions" => {
                self.repetitions = value.parse().expect("the repetitions are a number");
                true
            }
            "--seed" => {
                self.seed = seed_of("--seed", value).expect("the seed is a number");
                true
            }
            "--no-check" => {
                self.check = false;
                true
            }
            _ => false,
        }
    }
}

/// `listed` splits a comma separated option into its values.
pub(crate) fn listed<T: FromStr>(value: &str) -> Result<Vec<T>, T::Err> {
    value
        .split(',')
        .filter(|word| !word.is_empty())
        .map(str::parse)
        .collect()
}

/// `words` reads a comma separated option into the values of `all` whose name `name_of`
/// prints. A name that is none of them stops the run, with `what` and `option` in the words
/// that say so.
pub(crate) fn words<T: Copy>(
    value: &str,
    option: &str,
    all: &[T],
    name_of: fn(T) -> &'static str,
    what: &str,
) -> Vec<T> {
    value
        .split(',')
        .filter(|word| !word.is_empty())
        .map(|word| {
            all.iter()
                .copied()
                .find(|item| name_of(*item) == word)
                .unwrap_or_else(|| panic!("unknown {what} {word} of {option}"))
        })
        .collect()
}

/// `run_with_stack` runs `run` on a thread with a stack of `bytes` and waits for it. The
/// arrays of a row stand in the stack of the thread that times them, and the largest of
/// them need far more of it than the default.
pub(crate) fn run_with_stack(bytes: usize, run: impl FnOnce() + Send + 'static) {
    let worker = std::thread::Builder::new()
        .stack_size(bytes)
        .spawn(run)
        .expect("the run starts");
    worker.join().expect("the run finishes");
}

/// `reference_order` returns `order`, the order a row asks the library for, as the order of
/// the reference sort that a check compares the answer with.
pub(crate) fn reference_order(order: sortnet_mlir::Order) -> sortnet_testkit::Order {
    match order {
        sortnet_mlir::Order::Ascending => sortnet_testkit::Order::Ascending,
        sortnet_mlir::Order::Descending => sortnet_testkit::Order::Descending,
    }
}

/// `note` is the last column of a row: `not measured` when the repetitions of the row differ
/// so much that the machine was busy throughout, and nothing otherwise.
pub(crate) fn note(report: &Report) -> &'static str {
    if report.busy() { "not measured" } else { "" }
}

/// `by_length!` evaluates `$call` with `$n` naming, as a constant, the length `$length` of
/// the run, which must be one of the lengths of the list. The length of an array is a type,
/// so every length a program holds an array for stands in its list, and a length the list
/// lacks stops the run with `$unit` in the words that say so.
macro_rules! by_length {
    ($length:expr, $unit:literal, $n:ident => $call:expr; $($each:literal),* $(,)?) => {
        match $length {
            $($each => {
                const $n: usize = $each;
                $call
            })*
            other => panic!("no array for {other} {}", $unit),
        }
    };
}

/// `pair_types_run!` writes `run`, which calls `$walk` for every pair of types the settings
/// of the run name, in the order they name them. The six pairs are those the key-value
/// drop-in sort takes, each key beside a value of its own width.
#[allow(
    unused_macros,
    reason = "longsort sorts one type at a time and walks no pairs"
)]
macro_rules! pair_types_run {
    ($table:ty, $walk:ident) => {
        /// `run` walks the pairs of types the key-value drop-in sort takes.
        fn run(mut table: $table) {
            let names = table.settings.types.clone();
            for name in names {
                match name.as_str() {
                    "u32" => $walk::<u32, u32>(&mut table, "u32"),
                    "i32" => $walk::<i32, u32>(&mut table, "i32"),
                    "f32" => $walk::<f32, u32>(&mut table, "f32"),
                    "u64" => $walk::<u64, u64>(&mut table, "u64"),
                    "i64" => $walk::<i64, u64>(&mut table, "i64"),
                    "f64" => $walk::<f64, u64>(&mut table, "f64"),
                    other => panic!("unknown type {other}"),
                }
            }
        }
    };
}
