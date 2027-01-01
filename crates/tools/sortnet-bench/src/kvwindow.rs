//! Which of the two routes of the key-value drop-in sort sorts a count of pairs faster, and
//! what each route costs beside the two sorts a caller of two slices would otherwise reach
//! for: Rust's sort of the `(key, value)` pairs, and Intel's `keyvalue_qsort`.
//!
//! The masked listing of the largest size of the key-value family does the same work at 129
//! pairs as at 256, while the split rounds of the long-list sort cost more the more pairs the
//! split rounds split, so the two times cross once inside the counts that one listing covers.
//! Which side of the cross a count belongs on is a measured answer, and the program times both
//! routes of one count on one machine to give the answer. The rows named `listing` and `split`
//! are the two candidate routes; the row named `kvdropin` is the library call a program makes.
//!
//! One row is one implementation, one pair of types, one count of pairs, one order and one mode.
//! A row prints the fastest and the middle of `--repetitions` timed blocks, the spread of the
//! blocks, the nanoseconds one pair costs, and a note. A row whose blocks differ by a quarter or
//! more carries the note `not measured`, because a machine that was busy throughout says nothing
//! about the code. Intel's key-value sort answers the ascending order alone, as the rows of
//! `kvlongsort` time the sort, so the sort has no row of the descending order.
//!
//! The two arrays of a row are built as `crates/tools/sortnet-bench/src/kv.rs` builds the arrays
//! of the rows: each array is an aligned array, the keys drawn from the whole range of the type
//! and the value of each place holding the place that key entered at, which is the argsort input
//! of design decision D18. The value lets every row be checked before the row is timed: the keys
//! come out as the reference sort leaves the keys, and the key that stands at a place is the key
//! the value there names. The rows of one pair of types, one count, one order and one mode time
//! equal arrays, because the timed draws of every row start from one seed.
//!
//! Run the program pinned, on the logical processor the timings of the repository always name,
//! three times over, and keep the fastest block of each row:
//!
//! ```text
//! powershell -NoProfile -Command \
//!   "[System.Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity=[IntPtr]4; \
//!    [System.Diagnostics.Process]::GetCurrentProcess().PriorityClass='High'; \
//!    cargo +<toolchain> run --release --bin kvwindow -- --counts 161-200 --types u64"
//! ```
//!
//! `--help` lists the options, each a comma-separated list or one number. The pairs a row
//! times always start at the seed every run starts from, so two builds of one row time the
//! same pairs; `--seed` moves the pairs of the check alone.

use std::process::ExitCode;

use clap::Parser;

use sortnet_bench::longlist::{ORDERS, Shared, TYPES, note, one_of, run_with_stack};
use sortnet_bench::pair::{Pair, PairKey};
use sortnet_bench::xss::Xss;
use sortnet_bench::{args, by_length, by_type};
use sortnet_mlir::{Avx512, KvKey, Order, sort_kv_unstable_with_order};
use sortnet_testkit::carried::{kept_every_pair, position_of};
use sortnet_testkit::timing::{self, Mode};
use sortnet_testkit::{Rng, expected, order_word};

/// What one row calls.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Row {
    /// `Row::KvDropin` is the key-value drop-in sort of the library, which takes the route that
    /// the limits of the library choose for the count.
    KvDropin,
    /// Rust's sort of the `(key, value)` pairs.
    Rust,
    /// Intel's `keyvalue_qsort`, timed in the ascending order alone.
    Xss,
    /// The masked listing of the largest size of the key-value family.
    Listing,
    /// `Row::Split` is the split rounds of the long-list sort, which answer for a pair of a window
    /// by splitting the pair and handing each part to the listing of the size that holds the part.
    Split,
    /// `Row::Before` is the pair sorted by the largest size of the family alone: the masked listing
    /// of that size where the size holds the pair, and the split rounds above the size.
    /// [`Row::KvDropin`] may take a pair of a window instead, and the row says what that choice
    /// costs.
    Before,
}

impl Row {
    /// `word` is the name of the row in the table.
    fn word(self) -> &'static str {
        match self {
            Row::KvDropin => "kvdropin",
            Row::Rust => "rust-sort_pairs",
            Row::Xss => "x86-simd-sort-keyvalue",
            Row::Listing => "listing",
            Row::Split => "split",
            Row::Before => "before",
        }
    }
}

/// The rows `--rows` can name.
const ROWS: [Row; 6] = [
    Row::KvDropin,
    Row::Before,
    Row::Rust,
    Row::Xss,
    Row::Listing,
    Row::Split,
];

/// `DEFAULT_ROWS` holds the rows a run times when `--rows` names none, in the order the rows
/// print: the library call and the two sorts a caller would otherwise reach for.
const DEFAULT_ROWS: [Row; 3] = [Row::KvDropin, Row::Rust, Row::Xss];

/// `MODES` holds the modes of the table, in the order the modes print.
const MODES: [Mode; 2] = [Mode::Throughput, Mode::Latency];

/// `LARGEST_COUNT` is the largest count of pairs the program holds an array for, the last count
/// of the list of `walk`.
const LARGEST_COUNT: usize = 1_000;

/// Times the routes of the key-value drop-in sort for the counts of pairs of a window.
#[derive(Parser)]
struct Settings {
    /// The counts of pairs, as counts and ranges `A-B`, each a count the program holds an array
    /// for.
    #[arg(long, value_delimiter = ',', value_parser = counts_of, default_value = "129-256")]
    counts: Vec<(usize, usize)>,
    /// The key types, each beside a value of the width of the key.
    #[arg(long, value_delimiter = ',', value_parser = TYPES, default_values = TYPES)]
    types: Vec<String>,
    /// How the rows call their sort (design decision D9).
    #[arg(long, value_delimiter = ',', value_parser = one_of(&MODES, Mode::word),
          default_values = MODES.map(Mode::word))]
    modes: Vec<Mode>,
    /// The orders of the pairs.
    #[arg(long, value_delimiter = ',', value_parser = one_of(&ORDERS, order_word),
          default_values = ORDERS.map(order_word))]
    orders: Vec<Order>,
    /// The rows of each count. `before`, `listing` and `split` time the route of the largest
    /// size alone and the two candidate routes of a window, and run only when named here.
    #[arg(long, value_delimiter = ',', value_parser = one_of(&ROWS, Row::word),
          default_values = DEFAULT_ROWS.map(Row::word))]
    rows: Vec<Row>,
    /// The timed blocks of one row.
    #[arg(long, default_value_t = 3, value_parser = args::positive())]
    repetitions: usize,
    #[command(flatten)]
    shared: Shared,
}

/// `counts_of` reads one word of `--counts`, a count of pairs or a closed range `A-B` of counts,
/// and returns the words that say what is wrong with an unreadable word.
fn counts_of(word: &str) -> Result<(usize, usize), String> {
    args::span("--counts", word, LARGEST_COUNT).or_else(|problem| {
        word.parse()
            .map(|count| (count, count))
            .map_err(|_| problem)
    })
}

/// The largest count of pairs a generated key-value listing holds. The dispatcher of a pair
/// declines every longer pair, and the split rounds take a pair from one more on.
const LARGEST_LISTING: usize = 256;

/// The largest count of pairs a listing narrower than [`LARGEST_LISTING`] holds. A pair of that
/// count or of fewer goes to the listing of the size that holds the pair, which does less work
/// than the listing of 256 pairs does, so the two candidates of the sweep do not meet there.
const NARROWEST_LARGEST: usize = 128;

/// The program of a run: the tokens of the two baselines and the settings.
struct Table {
    cpu: Avx512,
    xss: Xss,
    settings: Settings,
}

impl Table {
    /// `call` sorts the two arrays of `call` with `row` in `order`. The row of Rust does what a
    /// caller of two slices does: the row builds the pairs, sorts the pairs and writes the arrays
    /// back.
    fn call<K: PairKey, const N: usize>(
        &self,
        row: Row,
        order: Order,
        call: &mut Pair<K, <K as KvKey>::Value, N>,
    ) {
        let (keys, values) = (&mut call.keys.0, &mut call.carried.0);
        let sorted = match row {
            Row::KvDropin => {
                sort_kv_unstable_with_order(keys, values, order);
                true
            }
            Row::Rust => {
                K::sort_reference(keys, values, order);
                true
            }
            Row::Xss => {
                K::keyvalue(self.xss, keys, values);
                true
            }
            Row::Listing => K::sort_generated(self.cpu, keys, values, order),
            Row::Split => K::sort_long_pairs(self.cpu, keys, values, order, LARGEST_LISTING),
            Row::Before => {
                K::sort_generated(self.cpu, keys, values, order)
                    || K::sort_long_pairs(self.cpu, keys, values, order, LARGEST_LISTING)
            }
        };
        assert!(sorted, "{} declined {N} pairs", row.word());
    }

    /// `timed` times one row and prints the row. The rows of one pair of types, count, order and
    /// mode time equal arrays, because the timed draws of every row start from one seed. The check
    /// draws every key of the type. The check of Intel's key-value sort draws ordinary keys alone,
    /// because that sort takes a NaN for the greatest value of the type where design decision D3
    /// takes a negative NaN for the least.
    fn timed<K: PairKey, const N: usize>(&self, element: &str, row: Row, order: Order, mode: Mode) {
        let (order_name, mode_name) = (order_word(order), mode.word());
        let columns = format!("{element},{N},{order_name},{},{mode_name}", row.word());
        let seed = self.settings.shared.seed;
        let draw = if row == Row::Xss {
            K::ordinary
        } else {
            K::random
        };
        let entered = Pair::drawn(&mut Rng::new(seed), draw);
        if self.settings.shared.check {
            let mut answer = entered;
            self.call(row, order, &mut answer);
            assert!(
                kept_every_pair(
                    &entered.keys.0,
                    &expected(&entered.keys.0, order),
                    Some(&answer.keys.0),
                    answer.carried.0.map(position_of),
                ),
                "{columns} does not keep every pair (seed {seed:#X})",
            );
        }
        let mut times = timing::timed(
            self.settings.repetitions,
            mode,
            entered,
            &mut |call: &mut Pair<K, _, N>, rng: &mut Rng| *call = Pair::drawn(rng, K::random),
            &mut |call: &mut Pair<K, _, N>| self.call(row, order, call),
        );
        let report = timing::report(&mut times, &columns, "");
        println!(
            "{columns},{:.3},{:.3},{:.3},{:.3},{}",
            report.fastest,
            report.middle,
            report.spread,
            report.fastest / N as f64,
            note(&report),
        );
    }

    /// `each` times every row of one count of pairs of one pair of types, in every order and
    /// mode of the run.
    fn each<K: PairKey, const N: usize>(&self, element: &str) {
        for &order in &self.settings.orders {
            for &mode in &self.settings.modes {
                for &row in &self.settings.rows {
                    let stands = match row {
                        Row::KvDropin | Row::Rust => true,
                        // Intel's key-value sort answers the ascending order alone.
                        Row::Xss => order == Order::Ascending,
                        // The largest listing of the family declines a longer pair, and the
                        // rounds answer for no pair a narrower listing still holds, so neither
                        // candidate has a row of the other's counts.
                        Row::Listing => N <= LARGEST_LISTING,
                        Row::Split => N > NARROWEST_LARGEST,
                        // A call of two pairs runs one compare-exchange in the library of both
                        // sides of the window, so the two routes of that count are one call.
                        Row::Before => N > 2,
                    };
                    if stands {
                        self.timed::<K, N>(element, row, order, mode);
                    }
                }
            }
        }
    }

    /// `walk` times one pair of types at every count of the run. The arrays of a count are a
    /// type, so the counts are named here and nowhere else.
    fn walk<K: PairKey>(&self, element: &str) {
        for count in (self.settings.counts.iter()).flat_map(|&(first, last)| first..=last) {
            by_length!(count, "pairs", N => self.each::<K, N>(element);
            2, 3, 4, 5, 8, 16, 17, 32, 64, 100, 127,
            128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140,
            141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156,
            157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172,
            173, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188,
            189, 190, 191, 192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203, 204,
            205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215, 216, 217, 218, 219, 220,
            221, 222, 223, 224, 225, 226, 227, 228, 229, 230, 231, 232, 233, 234, 235, 236,
            237, 238, 239, 240, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250, 251, 252,
            253, 254, 255, 256, 257, 300, 512, 513, 1_000);
        }
    }
}

/// The columns the program prints.
const HEADER: &str = "element,count,order,route,mode,fastest_ns,middle_ns,spread,ns_per_pair,\
                      note";

pub(super) fn start() -> ExitCode {
    let settings = Settings::parse();
    let absent = "the key-value routes need the AVX-512 feature set";
    let table = Table {
        cpu: Avx512::detect().expect(absent),
        xss: Xss::detect().expect(absent),
        settings,
    };
    println!("{HEADER}");
    // The rows of the largest count hold two arrays of 1,000 values of eight bytes each, and the
    // check of a row builds a vector of the pairs beside the arrays.
    run_with_stack(64 << 20, move || {
        for name in &table.settings.types {
            by_type!(name, K => table.walk::<K>(name); u32, i32, f32, u64, i64, f64);
        }
    });
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::HEADER;

    /// The header line names the ten columns a row prints, in the order the row prints the
    /// columns, because a spreadsheet and the reader of a stored table read the line
    /// (rule 9 of `docs/design-rules.md`).
    #[test]
    fn the_header_line_names_the_columns_a_row_prints() {
        assert_eq!(
            HEADER,
            "element,count,order,route,mode,fastest_ns,middle_ns,spread,ns_per_pair,note"
        );
    }
}
