//! The steps the programs of the long tables share: `longsort`, `kvlongsort` and
//! `kvwindow`. Each of the three programs keeps options of the program beside the shared
//! options.
//! The module holds the options the three tables share and the parser of a word an option
//! names, runs a table on a thread with a large stack, words the note of a row from a busy
//! machine, and walks the lengths and the pairs of types of a run.

use sortnet_testkit::columns::long_times;
use sortnet_testkit::timing::{Report, SEED, seed_of};

/// The element types every long table can time, in the order a table times them.
pub const TYPES: [&str; 6] = ["u32", "i32", "f32", "u64", "i64", "f64"];

/// The options the long tables share beside their own: the seed a row draws its values from,
/// and the check a row passes before it is timed.
#[derive(clap::Args)]
pub struct Shared {
    /// The seed a row draws its values from, in decimal or in hexadecimal behind `0x`.
    #[arg(long, default_value_t = SEED, value_parser = |text: &str| seed_of("--seed", text))]
    pub seed: u64,
    /// Time the rows without checking the sorted answer of each row first.
    #[arg(long = "no-check", action = clap::ArgAction::SetFalse)]
    pub check: bool,
}

/// `one_of` returns the parser of one word of an option whose values are the items of `all`,
/// each named by the word that `name_of` prints. A word that names no item stops the run with
/// the words it could have named.
pub fn one_of<T: Copy + Send + Sync + 'static>(
    all: &'static [T],
    name_of: fn(T) -> &'static str,
) -> impl Fn(&str) -> Result<T, String> + Clone + Send + Sync + 'static {
    move |word| {
        all.iter()
            .copied()
            .find(|item| name_of(*item) == word)
            .ok_or_else(|| {
                let names: Vec<&str> = all.iter().map(|item| name_of(*item)).collect();
                format!("{word} is none of {}", names.join(", "))
            })
    }
}

/// `run_with_stack` runs `run` on a thread with a stack of `bytes` and waits for it. The
/// arrays of a row stand in the stack of the thread that times them, and the largest of
/// them need far more of it than the default.
pub fn run_with_stack(bytes: usize, run: impl FnOnce() + Send + 'static) {
    let worker = std::thread::Builder::new()
        .stack_size(bytes)
        .spawn(run)
        .expect("the run starts");
    worker.join().expect("the run finishes");
}

/// `report_columns` returns the last seven columns of a row of `longsort` and `kvlongsort`
/// for the repetitions of the row, with the note of [`note`]. [`long_times`] names the
/// columns.
pub fn report_columns(report: &Report, count: u32) -> String {
    long_times(report, count, note(report))
}

/// `note` is the last column of a row: `not measured` when the repetitions of the row differ
/// so much that the machine was busy throughout, and nothing otherwise.
pub fn note(report: &Report) -> &'static str {
    if report.busy() { "not measured" } else { "" }
}

/// `by_length!` evaluates `$call` with `$n` naming, as a constant, the length `$length` of
/// the run, which must be one of the lengths of the list. The length of an array is a type,
/// so every length a program holds an array for stands in its list, and a length the list
/// lacks stops the run with `$unit` in the words that say so.
#[macro_export]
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
#[macro_export]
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
