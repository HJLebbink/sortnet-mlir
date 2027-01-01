//! Times the key-value sort of the drop-in above the largest size of the key-value family against
//! the two sorts a caller of two slices would otherwise reach for: Rust's sort of the `(key,
//! value)` pairs, and Intel's `keyvalue_qsort`. The key-value drop-in sort takes a pair from one
//! value past that size (`crates/sort-functions/sortnet-mlir/src/kvdropin.rs`), so every row of the
//! table is above 256 pairs, and the row of the drop-in sort is the library call a program makes,
//! not a copy of the code.
//!
//! One row is one implementation, one pair of types, one count of pairs, one shape of the keys
//! and one order. A row prints the fastest and the middle of `--repetitions` timed blocks, the
//! spread of the blocks, the nanoseconds one pair costs, and a note. A row whose blocks
//! differ by a quarter or more carries the note `not measured`, because a machine that was busy
//! throughout says nothing about the code. Intel's key-value sort answers the ascending order
//! alone, as the rows of `longsort` time the sort, so the sort has no row of the descending order.
//!
//! The value of each place holds the place that the key beside the value entered at, which is
//! the argsort input of design decision D18. The value lets every row be checked before the row
//! is timed: the keys come out as the reference sort leaves the keys, and the key that stands at
//! a place is the key the value there names. The two arrays of a row are the whole call: neither
//! is copied into an aligned array first, and neither starts at a 64-byte boundary, which is what
//! a caller hands the drop-in sort.
//!
//! Three shapes of keys reach the table. `random` draws every key from the whole range of the
//! type. `few` draws every key from a few values of the type, so that equal keys are common.
//! `sorted` leaves the keys already in the order the row asks for, which is the best case of a
//! split that takes the middle of the part as the pivot. The rows of one pair of types, one
//! count, one shape and one order sort equal arrays, because every draw starts from the seed of
//! the run.
//!
//! The check of a row draws the keys as ordinary values rather than as every bit pattern, as
//! `longsort` does: `random` hands a float key every pattern there is, and two sorts that
//! disagree about where a not-a-number belongs are both sorted. The timed fill keeps `random`.
//!
//! Run the program pinned, on the logical processor the timings of the repository always name,
//! three times over, and keep the fastest block of each row:
//!
//! ```text
//! powershell -NoProfile -Command \
//!   "[System.Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity=[IntPtr]524288; \
//!    [System.Diagnostics.Process]::GetCurrentProcess().PriorityClass='High'; \
//!    cargo +<toolchain> run --release --bin kvlongsort -- --repetitions 31"
//! ```
//!
//! `--help` lists the options, each a comma-separated list or one number.

use clap::Parser;

use sortnet_bench::args::positive;
use sortnet_bench::longlist::{ORDERS, Shared, TYPES, one_of, report_columns, run_with_stack};
use sortnet_bench::pair::PairKey;
use sortnet_bench::xss::Xss;
use sortnet_bench::{by_length, by_type};
use sortnet_mlir::{KvKey, Order, sort_kv_unstable_with_order};
use sortnet_testkit::carried::{indices, kept_every_pair, position_of};
use sortnet_testkit::{Rng, expected, sorted, timing};

/// What one row calls.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Row {
    /// The key-value drop-in sort of the library, which is the split rounds above the largest
    /// size of the key-value family.
    KvDropin,
    /// `Row::Rust` is Rust's sort of the `(key, value)` pairs, which is what a caller holding two
    /// slices builds when the caller sorts the pairs with Rust.
    Rust,
    /// Intel's `keyvalue_qsort`, which is timed in the ascending order alone.
    Xss,
}

impl Row {
    /// `word` is the name of the row in the table.
    fn word(self) -> &'static str {
        match self {
            Row::KvDropin => "kvdropin",
            Row::Rust => "rust-sort_pairs",
            Row::Xss => "x86-simd-sort-keyvalue",
        }
    }
}

/// `ROWS` holds the rows of the table, in the order the rows print.
const ROWS: [Row; 3] = [Row::KvDropin, Row::Rust, Row::Xss];

/// The shape of the keys of a run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Shape {
    /// Every key drawn from the whole range of the type.
    Random,
    /// `Shape::Few` draws every key from a few values of the type, so that equal keys are common.
    Few,
    /// The keys already in the order the row asks for.
    Sorted,
}

impl Shape {
    /// `word` is the name of the shape in the `keys` column of the table.
    fn word(self) -> &'static str {
        match self {
            Shape::Random => "random",
            Shape::Few => "few",
            Shape::Sorted => "sorted",
        }
    }
}

/// `SHAPES` holds the shapes of the keys of the table, in the order the shapes print.
const SHAPES: [Shape; 3] = [Shape::Random, Shape::Few, Shape::Sorted];

/// Times the key-value drop-in sort against Rust's sort of pairs and x86-simd-sort.
#[derive(Parser)]
struct Settings {
    /// The counts of pairs, each a count the program holds an array for.
    #[arg(long, value_delimiter = ',', default_values_t = [
        257usize, 300, 384, 512, 513, 1_000, 4_096, 16_384, 65_536, 1_000_000,
    ])]
    sizes: Vec<usize>,
    /// The key types, each beside a value of the width of the key.
    #[arg(long, value_delimiter = ',', value_parser = TYPES, default_values = TYPES)]
    types: Vec<String>,
    /// The shapes of the keys.
    #[arg(long, value_delimiter = ',', value_parser = one_of(&SHAPES, Shape::word),
          default_values = SHAPES.map(Shape::word))]
    keys: Vec<Shape>,
    /// The rows of each count.
    #[arg(long, value_delimiter = ',', value_parser = one_of(&ROWS, Row::word),
          default_values = ROWS.map(Row::word))]
    rows: Vec<Row>,
    /// The timed blocks of one row.
    #[arg(long, default_value_t = 31, value_parser = positive())]
    repetitions: usize,
    #[command(flatten)]
    shared: Shared,
}

/// The two arrays one call of a row takes: the keys the call sorts and, beside each key, the
/// place that key entered at.
type Call<K, const N: usize> = ([K; N], [<K as KvKey>::Value; N]);

/// The program of a run: the token of the baseline and the settings.
struct Table {
    xss: Xss,
    settings: Settings,
}

impl Table {
    /// `call` sorts the two arrays with `row` in `order`. The row of Rust does what a caller of
    /// two slices does: the row builds the pairs, sorts the pairs and writes the arrays back.
    fn call<K: PairKey, const N: usize>(
        &self,
        row: Row,
        order: Order,
        (keys, values): &mut Call<K, N>,
    ) {
        match row {
            Row::KvDropin => sort_kv_unstable_with_order(keys, values, order),
            Row::Rust => K::sort_reference(keys, values, order),
            Row::Xss => K::keyvalue(self.xss, keys, values),
        }
    }

    /// `input` returns the two arrays a row starts from, drawn from the seed every row of one
    /// pair of types, one count of pairs and one shape draws from. `checked` says whether the
    /// draw is the draw of a check, which takes the ordinary values of a type: the edge list of
    /// a float holds two not-a-numbers, which one sort puts beside the infinities and another sort
    /// puts behind the infinities, so no row can be held to a compare the three rows do not share.
    /// The few keys of a check are eight such values, so that a check still runs the case of many
    /// equal keys.
    fn input<K: PairKey, const N: usize>(
        &self,
        shape: Shape,
        order: Order,
        checked: bool,
    ) -> Call<K, N> {
        let mut rng = Rng::new(self.settings.shared.seed);
        let draw: fn(&mut Rng) -> K = if checked { K::ordinary } else { K::random };
        let keys = match shape {
            Shape::Few if checked => {
                let few: [K; 8] = std::array::from_fn(|_| K::ordinary(&mut rng));
                std::array::from_fn(|at| few[at % 8])
            }
            Shape::Few => std::array::from_fn(|_| K::small(&mut rng)),
            Shape::Random => std::array::from_fn(|_| draw(&mut rng)),
            Shape::Sorted => sorted(&mut rng, order, draw),
        };
        (keys, indices())
    }

    /// `timed` checks one row on one input, times the row on another and prints the row. The
    /// fill of the two arrays is untimed, so the row holds the sort alone.
    fn timed<K: PairKey, const N: usize>(
        &self,
        element: &str,
        row: Row,
        order: Order,
        shape: Shape,
    ) {
        let columns = format!("{element},{N},{},{},{order:?}", row.word(), shape.word());
        if self.settings.shared.check {
            let checked = self.input::<K, N>(shape, order, true);
            let mut answer = checked;
            self.call(row, order, &mut answer);
            assert!(
                kept_every_pair(
                    &checked.0,
                    &expected(&checked.0, order),
                    Some(&answer.0),
                    answer.1.iter().map(|&value| position_of(value)),
                ),
                "{columns} does not keep every pair (seed {:#X})",
                self.settings.shared.seed,
            );
        }
        let input = self.input::<K, N>(shape, order, false);
        let mut times = timing::throughput(
            self.settings.repetitions,
            input,
            &mut |call: &mut Call<K, N>, _: &mut Rng| *call = input,
            &mut |call: &mut Call<K, N>| self.call(row, order, call),
        );
        let report = timing::report(&mut times, &columns, "");
        println!("{columns},{}", report_columns(&report, N as u32));
    }

    /// `walk` times every row of one pair of types at every count of the run. The arrays of a
    /// count are a type, so the counts are named here and nowhere else.
    fn walk<K: PairKey>(&self, element: &str) {
        for &size in &self.settings.sizes {
            by_length!(size, "pairs", N => self.sizes::<K, N>(element);
                257, 300, 384, 512, 513, 1_000, 4_096, 16_384, 65_536, 1_000_000);
        }
    }

    /// `sizes` times every row of one count at every shape of the run, in both orders.
    fn sizes<K: PairKey, const N: usize>(&self, element: &str) {
        for order in ORDERS {
            for &shape in &self.settings.keys {
                for &row in &self.settings.rows {
                    // Intel's key-value sort answers the ascending order alone.
                    if row != Row::Xss || order == Order::Ascending {
                        self.timed::<K, N>(element, row, order, shape);
                    }
                }
            }
        }
    }
}

/// The columns the program prints.
const HEADER: &str = "element,pairs,implementation,keys,order,min_ns,median_ns,mean_ns,\
                      sd_ns,spread,ns_per_pair,note";

pub(super) fn start() {
    // The command line comes first, so `--help` prints on every processor.
    let settings = Settings::parse();
    let xss = Xss::detect().expect("the key-value split rounds need the AVX-512 feature set");
    let table = Table { xss, settings };
    println!("{HEADER}");
    // The two arrays of the largest row hold a million pairs of eight bytes each, and the check
    // and the timing of a row hold several such calls in the stack of the thread.
    run_with_stack(256 << 20, move || {
        for name in &table.settings.types {
            by_type!(name, K => table.walk::<K>(name); u32, i32, f32, u64, i64, f64);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::HEADER;

    /// The header line names the twelve columns a row prints, in the order the row prints the
    /// columns, because a spreadsheet and the reader of a stored table read the line
    /// (rule 9 of `docs/design-rules.md`).
    #[test]
    fn the_header_line_names_the_columns_a_row_prints() {
        assert_eq!(
            HEADER,
            "element,pairs,implementation,keys,order,min_ns,median_ns,mean_ns,sd_ns,spread,\
             ns_per_pair,note"
        );
    }
}
